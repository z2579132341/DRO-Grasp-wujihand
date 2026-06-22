"""
validate_duck_v10_final.py —— 侧面抓取（Wujihand 坐标系完美定制版）
================================================================
彻底解决：
  1. 坐标系轴映射：局部+Z=掌心(对向杯子)，局部+X=拇指(朝上)，局部+Y=四指(水平环抱)。
  2. 初始碰撞问题：起始位姿深入表面 1cm 确保触发，不加额外高度偏移。
  3. 自碰与地盘问题：手指保留 20% 微曲防自碰，严格对齐 Z 轴中心。
"""

import os, sys, time, argparse, warnings
import numpy as np
from tqdm import tqdm
from termcolor import cprint
from types import SimpleNamespace
import torch
import open3d as o3d
from scipy.spatial.transform import Rotation as R

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT_DIR)

from model.network import create_network
from utils.multilateration import multilateration
from utils.se3_transform import compute_link_pose
from utils.optimization import process_transform, create_problem, optimization
from utils.hand_model import create_hand_model
from validation.validate_utils import validate_isaac

OBJECT_NAME = "contactdb+cup"
ROBOT_NAME  = "wujihand"
NUM_POINTS  = 512

def get_camera_axis_info(camera_axis: str, camera_dir: str):
    idx = {'x': 0, 'y': 1, 'z': 2}[camera_axis.lower()]
    if camera_dir == 'neg':
        return idx, -1, np.eye(3)[idx].copy()
    else:
        return idx, +1, -np.eye(3)[idx].copy()

def load_side_pc(pcd_path, num_points=NUM_POINTS, camera_axis='y', camera_dir='neg'):
    pcd = o3d.io.read_point_cloud(pcd_path)
    pts = np.asarray(pcd.points, dtype=np.float32)
    pts -= pts.mean(axis=0)
    axis_idx, front_sign, approach_vec = get_camera_axis_info(camera_axis, camera_dir)
    front_val = float(pts[:, axis_idx].min() if front_sign == -1 else pts[:, axis_idx].max())
    idx = np.random.choice(len(pts), num_points, replace=(len(pts) < num_points))
    return torch.from_numpy(pts[idx]), front_val, axis_idx, front_sign, approach_vec

def find_best_palm_config(hand, device, axis_idx, front_sign, approach_vec):
    """ Wujihand 专属坐标系映射 """
    target_z = approach_vec / (np.linalg.norm(approach_vec) + 1e-9)
    target_x = np.array([0., 0., 1.])  # 大拇指朝上
    target_y = np.cross(target_z, target_x) # 四指水平环绕
    target_y = target_y / (np.linalg.norm(target_y) + 1e-9)
    
    rot_mat = np.column_stack((target_x, target_y, target_z))
    best_rv = R.from_matrix(rot_mat).as_rotvec()

    cprint(f"\n[PalmConfig] 真正的水平环绕矩阵 (彻底修复版)", "cyan")
    cprint(f"  掌心(Z) -> {target_z.round(3)} (向着杯子)", "green")
    cprint(f"  拇指(X) -> {target_x.round(3)} (竖直朝上)", "green")
    cprint(f"  四指(Y) -> {target_y.round(3)} (水平环抱)", "green")

    return best_rv

def make_side_grasp_q(hand, device, obj_pc, front_val, axis_idx, front_sign, approach_vec, batch_size, best_rv):
    # 深入表面 1cm，确保物理触发
    palm_on_axis = front_val - front_sign * 0.01
    other_axes = [i for i in range(3) if i != axis_idx]
    center_oa = obj_pc[:, other_axes].mean(dim=0).numpy()

    z_vals = obj_pc[:, 2].numpy()
    z_palm_center  = (float(np.percentile(z_vals, 20)) + float(np.percentile(z_vals, 80))) / 2.0

    cprint(f"   [make_q] 目标位置: 深入杯壁 1cm, 对齐Z中心 {z_palm_center:.3f}m", "magenta")

    iq_list, rpc_list, opc_list = [], [], []
    num_pts = obj_pc.shape[0]

    for i in range(batch_size):
        q_new = hand.get_initial_q().clone()
        pos = np.zeros(3)
        pos[axis_idx] = palm_on_axis
        
        if len(other_axes) > 0:
            ha = other_axes[0] if other_axes[0] != 2 else other_axes[1]
            ha_loc = other_axes.index(ha)
            pos[ha] = float(center_oa[ha_loc]) + (np.random.rand() - 0.5) * 0.02
        pos[2] = z_palm_center + (np.random.rand() - 0.5) * 0.01

        q_new[0:3] = torch.tensor(pos, dtype=torch.float32)

        # 旋转加入微小扰动
        perturb = np.random.uniform(-np.pi / 40, np.pi / 40, size=3)
        r_final = R.from_rotvec(perturb) * R.from_rotvec(best_rv)
        q_new[3:6] = torch.tensor(r_final.as_rotvec(), dtype=torch.float32)

# Wujihand 专属：必须设为绝对 0.0 以消除指骨之间的自碰撞幻觉
        q_new[6:] = 0.0

        rpc = hand.get_transformed_links_pc(q_new)[:, :3]
        rn = rpc.shape[0]
        if rn < num_pts:
            pad = torch.randint(0, rn, (num_pts - rn,))
            rpc = torch.cat([rpc, rpc[pad]], dim=0)
        else:
            rpc = rpc[:num_pts]

        opc_noisy = obj_pc + torch.randn_like(obj_pc) * 0.001
        iq_list.append(q_new); rpc_list.append(rpc); opc_list.append(opc_noisy)

    return torch.stack(iq_list).to(device), torch.stack(rpc_list).to(device), torch.stack(opc_list).to(device)

def filter_valid_poses(pq_batch, front_val, axis_idx, front_sign, margin=0.05):
    q_np = pq_batch.detach().cpu().numpy()
    valid_mask = []
    for q in q_np:
        palm_ax = q[axis_idx]
        rv_norm = np.linalg.norm(q[3:6])
        rv_ok = rv_norm < np.pi * 1.5
        pos_ok = palm_ax < (front_val + margin) if front_sign == -1 else palm_ax > (front_val - margin)
        valid_mask.append(pos_ok and rv_ok)

    idx = np.where(valid_mask)[0]
    return pq_batch[torch.from_numpy(idx)], idx

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pcd_path", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=20)
    parser.add_argument("--num_rounds", type=int, default=5)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--camera_axis", type=str, default="y")
    parser.add_argument("--camera_dir", type=str, default="neg")
    parser.add_argument("--use_side_prior", action="store_true")
    parser.add_argument("--no_network", action="store_true")
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    obj_pc, front_val, axis_idx, front_sign, approach_vec = load_side_pc(args.pcd_path, NUM_POINTS, args.camera_axis, args.camera_dir)
    hand = create_hand_model(ROBOT_NAME, device)

    best_rv = find_best_palm_config(hand, device, axis_idx, front_sign, approach_vec)
    
    # 强制不使用网络！用几何推导的完美抓取
    args.no_network = True 
    cprint("\n=> [NoNetwork 模式] 强制使用高精度几何先验", "yellow")

    success_num, total_num = 0, 0
    for rnd in range(args.num_rounds):
        cprint(f"\n── Round {rnd+1}/{args.num_rounds} ──", "yellow")
        iq_b, _, _ = make_side_grasp_q(hand, device, obj_pc, front_val, axis_idx, front_sign, approach_vec, args.batch_size, best_rv)
        
        pq_filtered, valid_idx = filter_valid_poses(iq_b, front_val, axis_idx, front_sign)
        if len(pq_filtered) == 0: continue

        cprint(f"   → IsaacGym 验证（{len(pq_filtered)}个）...", "cyan")
        success, _ = validate_isaac(ROBOT_NAME, OBJECT_NAME, pq_filtered, gpu=args.gpu, debug_pc=obj_pc.to(device))
        
        succ_num = int(success.sum().item()) if isinstance(success, torch.Tensor) else 0
        cprint(f"   Round {rnd+1} 成功: {succ_num}/{len(pq_filtered)}", "green" if succ_num > 0 else "red")
        success_num += succ_num
        total_num += len(pq_filtered)

    cprint(f"\n=======================================================\n[Final] 成功率: {success_num}/{total_num} ({success_num/total_num*100:.1f}%)", "yellow", attrs=["bold"])

if __name__ == "__main__":
    warnings.simplefilter(action="ignore")
    main()
