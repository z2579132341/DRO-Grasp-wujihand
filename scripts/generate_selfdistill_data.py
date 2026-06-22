"""
Self-distillation data generation for WujiHand.

Pipeline per object:
    model_3robots zero-shot inference (z ~ N(0,I), random initial_q, random object pc)
    -> multilateration -> link pose SVD -> CVXPY joint optimization -> predict_q
    -> Isaac Gym dynamic validation (subprocess, no memory leak)
    -> save successful (q, object_name, 'wujihand') chunks

Resumable: each object saves to its own chunk file; finished objects are skipped.

Usage:
    python scripts/generate_selfdistill_data.py \
        --objects ycb+lemon --num_per_object 32 --isaac_batch 32
"""
import os
import sys
import json
import time
import argparse
import warnings

import torch
import trimesh
import numpy as np
from types import SimpleNamespace
from termcolor import cprint

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT_DIR)

from model.network import create_network
from utils.hand_model import create_hand_model
from utils.multilateration import multilateration
from utils.se3_transform import compute_link_pose
from utils.optimization import process_transform, create_problem, optimization
from validation.validate_utils import validate_isaac

ROBOT_NAME = 'wujihand'
NUM_POINTS = 512


def load_object_pc_pool(object_name):
    name = object_name.split('+')
    mesh_path = os.path.join(ROOT_DIR, f'data/data_urdf/object/{name[0]}/{name[1]}/{name[1]}.stl')
    mesh = trimesh.load_mesh(mesh_path)
    pc, _ = mesh.sample(65536, return_index=True)
    return torch.tensor(pc, dtype=torch.float32)


def generate_for_object(network, hand, object_name, args, device):
    pc_pool = load_object_pc_pool(object_name)

    candidates_done = 0
    successes = []
    all_records = []  # every candidate q + success flag, for diagnosis
    stats = {'infer': 0.0, 'optim': 0.0, 'isaac': 0.0, 'batches': 0}

    while candidates_done < args.num_per_object:
        isaac_batch = min(args.isaac_batch, args.num_per_object - candidates_done)

        predict_q_list = []
        count = 0
        while count < isaac_batch:
            split_num = min(args.split_batch, isaac_batch - count)

            initial_q_batch = torch.zeros([split_num, hand.dof], dtype=torch.float32)
            robot_pc_batch = torch.zeros([split_num, NUM_POINTS, 3], dtype=torch.float32)
            object_pc_batch = torch.zeros([split_num, NUM_POINTS, 3], dtype=torch.float32)
            for b in range(split_num):
                initial_q = hand.get_initial_q()
                initial_q_batch[b] = initial_q
                robot_pc_batch[b] = hand.get_transformed_links_pc(initial_q)[:, :3]
                indices = torch.randperm(pc_pool.shape[0])[:NUM_POINTS]
                object_pc_batch[b] = pc_pool[indices]

            initial_q_batch = initial_q_batch.to(device)
            robot_pc_batch = robot_pc_batch.to(device)
            object_pc_batch = object_pc_batch.to(device)

            t0 = time.time()
            with torch.no_grad():
                dro = network(robot_pc_batch, object_pc_batch)['dro'].detach()
            mlat_pc = multilateration(dro, object_pc_batch)
            transform, _ = compute_link_pose(hand.links_pc, mlat_pc, is_train=False)
            optim_transform = process_transform(hand.pk_chain, transform)
            t1 = time.time()

            layer = create_problem(hand.pk_chain, optim_transform.keys())
            predict_q = optimization(hand.pk_chain, layer, initial_q_batch, optim_transform)
            t2 = time.time()

            stats['infer'] += t1 - t0
            stats['optim'] += t2 - t1
            predict_q_list.append(predict_q)
            count += split_num

        predict_q_batch = torch.cat(predict_q_list, dim=0)

        t0 = time.time()
        success, _ = validate_isaac(ROBOT_NAME, object_name, predict_q_batch, gpu=args.gpu,
                                    retract_dist=args.retract_dist,
                                    is_refinement=True)  # disable env-0 tactile trigger, filter-style protocol
        t1 = time.time()
        stats['isaac'] += t1 - t0
        stats['batches'] += 1

        if isinstance(success, str):  # 'TRIGGERED'
            success = torch.zeros(predict_q_batch.shape[0], dtype=torch.bool)
        success = success[:predict_q_batch.shape[0]]

        for j in range(predict_q_batch.shape[0]):
            q_cpu = predict_q_batch[j].detach().cpu()
            all_records.append((q_cpu, bool(success[j])))
            if success[j]:
                successes.append((q_cpu, object_name, ROBOT_NAME))

        candidates_done += predict_q_batch.shape[0]
        cprint(f"[{object_name}] {candidates_done}/{args.num_per_object} candidates, "
               f"{len(successes)} passed ({len(successes) / candidates_done * 100:.1f}%) | "
               f"batch times: infer+mlat {stats['infer'] / stats['batches']:.1f}s, "
               f"optim {stats['optim'] / stats['batches']:.1f}s, "
               f"isaac {stats['isaac'] / stats['batches']:.1f}s", 'green')

        # crash-safe partial save
        out_path = os.path.join(args.out_dir, f'{object_name}.pt')
        torch.save({'metadata': successes, 'candidates': candidates_done,
                    'all_records': all_records}, out_path)

    return successes, stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', type=str, default='ckpt/model/model_3robots.pth')
    parser.add_argument('--objects', type=str, nargs='*', default=None,
                        help='object names; default = all train split objects')
    parser.add_argument('--num_per_object', type=int, default=200)
    parser.add_argument('--isaac_batch', type=int, default=32,
                        help='grasps per Isaac Gym subprocess (= parallel envs)')
    parser.add_argument('--split_batch', type=int, default=8,
                        help='network/optimization sub-batch size')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--retract_dist', type=float, default=0.04,
                        help='wrist retraction along palm normal before dynamic closing')
    parser.add_argument('--out_dir', type=str, default='tmp/selfdistill')
    args = parser.parse_args()

    device = torch.device(f'cuda:{args.gpu}')
    args.out_dir = os.path.join(ROOT_DIR, args.out_dir)
    os.makedirs(args.out_dir, exist_ok=True)

    if args.objects is None:
        split = json.load(open(os.path.join(
            ROOT_DIR, 'data/CMapDataset_filtered/split_train_validate_objects.json')))
        args.objects = split['train']
    print(f"Objects: {len(args.objects)}, num_per_object: {args.num_per_object}, "
          f"isaac_batch: {args.isaac_batch}")

    hand = create_hand_model(ROBOT_NAME, device)
    # same config as the proven zero-shot setup (generate_apple_grasp.py)
    net_config = SimpleNamespace(emb_dim=512, latent_dim=64, pretrain=None,
                                 center_pc=True, block_computing=True)
    network = create_network(net_config, mode='validate').to(device)
    network.load_state_dict(torch.load(os.path.join(ROOT_DIR, args.ckpt), map_location=device))
    network.eval()
    cprint(f"Loaded checkpoint: {args.ckpt}", 'cyan')

    total_pass = 0
    total_cand = 0
    t_start = time.time()
    for i, object_name in enumerate(args.objects):
        out_path = os.path.join(args.out_dir, f'{object_name}.pt')
        if os.path.exists(out_path):
            existing = torch.load(out_path, map_location='cpu')
            if existing.get('candidates', 0) >= args.num_per_object:
                cprint(f"[{i + 1}/{len(args.objects)}] {object_name}: already done "
                       f"({len(existing['metadata'])} passed), skip", 'yellow')
                total_pass += len(existing['metadata'])
                total_cand += existing['candidates']
                continue

        cprint(f"\n[{i + 1}/{len(args.objects)}] ===== {object_name} =====", 'magenta')
        successes, stats = generate_for_object(network, hand, object_name, args, device)
        total_pass += len(successes)
        total_cand += args.num_per_object

    elapsed = time.time() - t_start
    cprint(f"\n=== Done ===", 'magenta')
    cprint(f"Total: {total_pass}/{total_cand} passed "
           f"({total_pass / max(total_cand, 1) * 100:.1f}%), "
           f"elapsed {elapsed / 60:.1f} min", 'yellow')


if __name__ == '__main__':
    warnings.simplefilter(action='ignore', category=FutureWarning)
    torch.set_num_threads(8)
    main()
