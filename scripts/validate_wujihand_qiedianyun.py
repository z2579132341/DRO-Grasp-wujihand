import os
import sys
import time
import warnings
import numpy as np
from tqdm import tqdm
from termcolor import cprint
from types import SimpleNamespace
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT_DIR)

from model.network import create_network
from data_utils.CMapDataset import create_dataloader
from utils.multilateration import multilateration
from utils.se3_transform import compute_link_pose
from utils.optimization import process_transform, create_problem, optimization
from utils.hand_model import create_hand_model
from validation.validate_utils import validate_isaac

# === 配置区域 ===
gpu = 0
device = torch.device(f'cuda:{gpu}')
ckpt_name = 'model_shadowhand'
batch_size = 10
# =================


def run_local_refinement(network, hand, robot_pc, local_pc, initial_q, device):
    """
    针对触发点周围的局部点云重新运行推理和 IK 优化。
    robot_pc:   shape [1, N, 3]
    local_pc:   shape [1, 256, 3]
    initial_q:  shape [1, DOF]
    """
    with torch.no_grad():
        if local_pc.shape[1] < 512:
            indices = torch.randint(0, local_pc.shape[1], (1, 512), device=device)
            local_pc_input = torch.gather(
                local_pc, 1,
                indices.unsqueeze(-1).expand(-1, -1, 3)
            )
        else:
            local_pc_input = local_pc[:, :512, :]

        dro = network(robot_pc, local_pc_input)['dro'].detach()

    mlat_pc = multilateration(dro, local_pc_input)
    transform, _ = compute_link_pose(hand.links_pc, mlat_pc, is_train=False)
    optim_transform = process_transform(hand.pk_chain, transform)

    layer = create_problem(hand.pk_chain, optim_transform.keys())
    refined_q = optimization(hand.pk_chain, layer, initial_q, optim_transform)

    return refined_q, optim_transform


def get_partial_point_cloud(pc, ratio=0.5):
    """模拟视觉遮挡，随机裁剪点云"""
    direction = torch.randn(3).to(pc.device)
    direction = direction / torch.norm(direction)
    projections = torch.matmul(pc, direction)

    num_points = pc.shape[0]
    num_keep = int(num_points * (1 - ratio))
    _, indices = torch.topk(projections, k=num_keep)

    partial_pc = pc[indices]
    resample_indices = torch.randint(0, num_keep, (num_points,))
    return partial_pc[resample_indices]


def main():
    # 1. 加载网络
    cprint(f"=> Loading network: {ckpt_name}...", 'cyan')
    network = create_network(
        SimpleNamespace(**{
            'emb_dim': 512, 'latent_dim': 64,
            'pretrain': None, 'center_pc': True, 'block_computing': True
        }),
        mode='validate'
    ).to(device)

    ckpt_path = f"ckpt/model/{ckpt_name}.pth"
    network.load_state_dict(torch.load(ckpt_path, map_location=device))
    network.eval()

    # 2. 准备数据加载器
    dataloader = create_dataloader(
        SimpleNamespace(**{
            'batch_size': batch_size,
            'robot_names': ['wujihand'],
            'debug_object_names': [
                'contactdb+apple',
                'ycb+mustard_bottle',
                'ycb+strawberry',
                'ycb+sugar_box'
            ],
            'object_pc_type': 'random',
            'num_workers': 8
        }),
        is_train=False
    )

    global_robot_name = None
    hand = None
    all_success_q = []
    time_list = []
    success_num = 0
    total_num = 0

    cprint("=> Start validating with Tactile Feedback...", 'cyan')

    for i, data in enumerate(dataloader):
        robot_name  = data['robot_name']
        object_name = data['object_name']

        if robot_name != global_robot_name:
            hand = create_hand_model(robot_name, device)
            global_robot_name = robot_name

        predict_q_list = []

        saved_robot_pc_idx0  = None
        saved_initial_q_idx0 = None
        saved_object_pc_idx0 = None

        # 核心推理循环
        for data_idx in tqdm(range(batch_size), desc=f"{robot_name}/{object_name}", leave=False):
            initial_q             = data['initial_q'][data_idx: data_idx + 1].to(device)
            robot_pc              = data['robot_pc'][data_idx: data_idx + 1].to(device)
            full_object_pc_sample = data['object_pc'][data_idx: data_idx + 1].to(device)

            object_pc = get_partial_point_cloud(
                full_object_pc_sample.squeeze(0)
            ).unsqueeze(0)

            if data_idx == 0:
                saved_robot_pc_idx0  = robot_pc.clone()
                saved_initial_q_idx0 = initial_q.clone()
                saved_object_pc_idx0 = data['object_pc'][0].to(device).clone()

            with torch.no_grad():
                dro = network(robot_pc, object_pc)['dro'].detach()

            mlat_pc = multilateration(dro, object_pc)
            transform, _ = compute_link_pose(hand.links_pc, mlat_pc, is_train=False)
            optim_transform = process_transform(hand.pk_chain, transform)

            layer = create_problem(hand.pk_chain, optim_transform.keys())
            start_time = time.time()
            predict_q = optimization(hand.pk_chain, layer, initial_q, optim_transform)
            time_list.append(time.time() - start_time)
            predict_q_list.append(predict_q)

        predict_q_batch = torch.cat(predict_q_list, dim=0)
        debug_pc = saved_object_pc_idx0

        # F. Isaac Gym 仿真验证（第一次，开启触觉中断）
        success, isaac_ret = validate_isaac(
            robot_name, object_name, predict_q_batch,
            gpu=gpu, debug_pc=debug_pc
        )
        print(f"--- 仿真初始状态: {success} ---")

        # G. 触觉触发精调逻辑
        if isinstance(success, str) and success == "TRIGGERED":
            info = isaac_ret
            cprint(
                f"==> 检测到触碰(Step:{info.get('step')})，启动 Local-DRO 修正...",
                'magenta', attrs=['bold']
            )

            # [改动6] 解析 tip_pos，兼容 dict 和 object 两种格式
            tp = info['tip_pos']
            if isinstance(tp, dict):
                tip_pos_vec = torch.tensor(
                    [tp['x'], tp['y'], tp['z']], device=device)
            elif hasattr(tp, 'x'):
                tip_pos_vec = torch.tensor(
                    [float(tp.x), float(tp.y), float(tp.z)], device=device)
            else:
                # 兜底：直接转 tensor
                tip_pos_vec = torch.as_tensor(tp, dtype=torch.float32, device=device)
                if tip_pos_vec.shape != (3,):
                    cprint("WARN: tip_pos shape unexpected, skip refinement", 'red')
                    total_num += batch_size
                    continue

            # 局部点云裁剪（以触碰点为球心，取最近 256 个点）
            dist = torch.norm(saved_object_pc_idx0 - tip_pos_vec, dim=-1)
            _, local_indices = torch.topk(dist, k=min(256, dist.shape[0]), largest=False)
            local_pc = saved_object_pc_idx0[local_indices].unsqueeze(0)

            print(f"修正前 Q: {predict_q_batch[0, :5].detach().cpu().numpy()}")
            #predict_q_current = predict_q_batch[0:1].clone()
            refined_q, _ = run_local_refinement(
                network, hand,
                saved_robot_pc_idx0,
                local_pc,
                predict_q_batch[0:1].clone(),  # Bug3 fix: use current grasp as IK seed
                device
            )
            print(f"修正后 Q: {refined_q[0, :5].detach().cpu().numpy()}")

            cprint("==> 执行二次验证（单样本）...", 'cyan')
            success_single, _ = validate_isaac(
                robot_name, object_name,
                refined_q,
                gpu=gpu,
                debug_pc=debug_pc,
                is_refinement=True
            )

            if isinstance(success_single, torch.Tensor) and success_single[0].item():
                cprint("   精调样本: ✓ 成功", 'green', attrs=['bold'])
                success_num += 1
                all_success_q.append(refined_q)
            else:
                cprint("   精调样本: ✗ 失败", 'red')

            total_num += 1
            cprint(f"   Running SR: {success_num}/{total_num} "
                   f"({success_num/total_num*100:.1f}%)", 'yellow')
            continue

        # H. 未触发时的正常批次统计
        if isinstance(success, torch.Tensor):
            succ_num = success.sum().item()
            if succ_num > 0:
                all_success_q.append(predict_q_batch[success])
        else:
            succ_num = 0
            cprint(f"警告: 验证未完成，状态为: {success}", 'red')

        cprint(
            f"   Batch Success: {succ_num}/{batch_size}",
            'green' if succ_num > 0 else 'red'
        )
        success_num += succ_num
        total_num   += batch_size

    # 最终汇总
    if total_num > 0:
        success_rate = success_num / total_num * 100
        cprint(
            f"\n[Final Summary] Success Rate: {success_num}/{total_num} "
            f"({success_rate:.2f}%)",
            'yellow', attrs=['bold']
        )
    else:
        cprint("\n[Final Summary] No samples evaluated.", 'red')


if __name__ == "__main__":
    warnings.simplefilter(action='ignore', category=FutureWarning)
    torch.set_num_threads(8)
    main()
