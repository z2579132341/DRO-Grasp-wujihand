"""
Isaac Gym filter for DFC-generated WujiHand grasps.
Filters out grasps that are physically unstable (penetration, no contact, large displacement).
"""
import os, sys, time, json, argparse

# Isaac Gym must be imported BEFORE torch
from isaacgym import gymapi, gymtorch
import torch
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from validation.isaac_validator import IsaacValidator
from utils.hand_model import create_hand_model
from utils.rotation import rot6d_to_euler, q_rot6d_to_q_euler
from collections import defaultdict


def convert_dfc_to_dro(dfc_q):
    """DFC q (29) -> DRO q (26 Euler)"""
    tx, ty, tz = dfc_q[0], dfc_q[1], dfc_q[2]
    rot6d = dfc_q[3:9]
    joints = dfc_q[9:]
    euler = rot6d_to_euler(rot6d.unsqueeze(0)).squeeze(0)
    return torch.cat([
        tx.unsqueeze(0) if tx.dim() == 0 else tx,
        ty.unsqueeze(0) if ty.dim() == 0 else ty,
        tz.unsqueeze(0) if tz.dim() == 0 else tz,
        euler, joints
    ])


def filter_grasps(grasps, robot_name="wujihand", batch_size=8, gpu=0):
    """
    Filter DFC grasps through Isaac Gym.
    Returns: list of (q_dro, object_name, energy, success) tuples
    """
    data_urdf_path = os.path.join(ROOT_DIR, "data/data_urdf")
    urdf_assets_meta = json.load(open(os.path.join(data_urdf_path, "robot/urdf_assets_meta.json")))
    robot_urdf_path = urdf_assets_meta["urdf_path"][robot_name]

    hand = create_hand_model(robot_name)
    joint_orders = hand.get_joint_orders()

    # Group grasps by object
    by_object = defaultdict(list)
    for g in grasps:
        by_object[g["object_name"]].append(g)

    results = []
    total = sum(len(v) for v in by_object.values())
    done = 0

    for object_name, obj_grasps in by_object.items():
        print(f"\n[{object_name}] {len(obj_grasps)} grasps")

        object_split = object_name.split("+")
        object_urdf_path = f"{object_split[0]}/{object_split[1]}/{object_split[1]}.urdf"

        # Process in batches
        for i in range(0, len(obj_grasps), batch_size):
            batch_grasps = obj_grasps[i:i + batch_size]
            actual_batch = len(batch_grasps)

            # Convert all to DRO format
            q_list = []
            for g in batch_grasps:
                dfc_q = g["q_best"].squeeze(0)
                dro_q = convert_dfc_to_dro(dfc_q)
                q_list.append(dro_q)
            q_batch = torch.stack(q_list)

            # Pad if needed
            if actual_batch < batch_size:
                pad = batch_size - actual_batch
                q_pad = q_batch[-1:].repeat(pad, 1)
                q_batch = torch.cat([q_batch, q_pad])

            # Create Isaac validator
            simulator = IsaacValidator(
                robot_name=robot_name,
                joint_orders=joint_orders,
                batch_size=batch_size,
                gpu=gpu,
                is_filter=True,
                use_gui=False
            )
            simulator.set_asset(
                robot_path=os.path.join(data_urdf_path, "robot"),
                robot_file=robot_urdf_path[21:],
                object_path=os.path.join(data_urdf_path, "object"),
                object_file=object_urdf_path
            )
            simulator.create_envs()

            if q_batch.shape[-1] != len(joint_orders):
                q_batch = q_rot6d_to_q_euler(q_batch)

            # Paper-style dynamic grasp controller
            from utils.controller import controller as ctrl_fn
            outer_list, inner_list = [], []
            for k in range(q_batch.shape[0]):
                qp = q_batch[k].clone()
                out_c, in_c = ctrl_fn(robot_name, qp.unsqueeze(0))
                # q_outer: 腕部保持DFC原位，只张开手指
                qo = qp.clone()
                qo[6:] = out_c[0, 6:]
                # q_inner: 腕部保持DFC原位，闭合手指
                qi = qp.clone()
                qi[6:] = in_c[0, 6:]
                outer_list.append(qo)
                inner_list.append(qi)
            outer_q = torch.stack(outer_list)
            inner_q = torch.stack(inner_list)
            simulator.set_actor_pose_dof_split(outer_q, inner_q)

            success, q_isaac = simulator.run_sim(enable_trigger=False)
            simulator.destroy()

            if isinstance(success, str):
                success = torch.zeros(batch_size, dtype=torch.bool)

            # Record results
            for j in range(actual_batch):
                g = batch_grasps[j]
                dro_q = q_list[j]
                results.append({
                    "q_dro": dro_q,
                    "object_name": g["object_name"],
                    "energy": g["energy"],
                    "success": success[j].item()
                })

            succ_count = success[:actual_batch].sum().item()
            done += actual_batch
            print(f"  [{done}/{total}] batch {i//batch_size}: {succ_count}/{actual_batch} passed "
                  f"(total passed: {sum(1 for r in results if r['success'])})", flush=True)

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True, help="DFC grasps .pt file")
    parser.add_argument("--output", type=str, default=None, help="Filtered output .pt file")
    parser.add_argument("--batch_size", type=int, default=4, help="Isaac Gym batch size")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--end_idx", type=int, default=-1)
    args = parser.parse_args()

    print(f"Loading grasps from {args.input}")
    data = torch.load(args.input, map_location="cpu")
    print(f"  Total: {len(data)} grasps")
    end = args.end_idx if args.end_idx != -1 else len(data)
    data = data[args.start_idx:end]
    print(f"  Processing slice: {args.start_idx}-{end} ({len(data)} grasps)")

    # Count per object
    by_obj = defaultdict(list)
    for g in data:
        by_obj[g["object_name"]].append(g)
    print(f"  Objects: {len(by_obj)}")

    print("\n=== Filtering with Isaac Gym ===")
    results = filter_grasps(data, batch_size=args.batch_size, gpu=args.gpu)

    passed = [r for r in results if r["success"]]
    failed = [r for r in results if not r["success"]]
    print(f"\n=== Results ===")
    print(f"  Total: {len(results)}")
    print(f"  Passed: {len(passed)} ({len(passed)/len(results)*100:.1f}%)")
    print(f"  Failed: {len(failed)}")

    # Per-object stats
    by_obj_pass = defaultdict(lambda: {"pass": 0, "total": 0})
    for r in results:
        obj = r["object_name"]
        by_obj_pass[obj]["total"] += 1
        if r["success"]:
            by_obj_pass[obj]["pass"] += 1

    print("\nPer-object pass rate:")
    for obj in sorted(by_obj_pass.keys()):
        stats = by_obj_pass[obj]
        rate = stats["pass"] / stats["total"] * 100
        print(f"  {obj}: {stats['pass']}/{stats['total']} ({rate:.1f}%)")

    # Save filtered
    if args.output:
        out_data = {"metadata": [
            (r["q_dro"], r["object_name"], "wujihand")
            for r in passed
        ]}
        torch.save(out_data, args.output)
        print(f"\nSaved {len(passed)} filtered grasps to {args.output}")

    return passed


if __name__ == "__main__":
    main()
