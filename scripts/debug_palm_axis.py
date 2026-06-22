"""
debug_palm_axis.py  —— 独立手掌朝向调试脚本
============================================================
不需要 IsaacGym，不走网络推理，直接：
  1. 加载 wujihand 手部模型
  2. 构造侧面先验初始位姿（hand.get_initial_q()）
  3. 打印手掌局部三个轴在世界坐标系的方向
  4. 对每个候选 palm_forward_axis 计算与 approach_vec 的夹角
  5. 给出推荐的 palm_forward_axis

用法：
    python scripts/debug_palm_axis.py \
        --pcd_path /home/eureka/duck_point/duck_v6.pcd \
        --camera_axis y \
        --camera_dir neg
"""

import os, sys, argparse
import numpy as np
from termcolor import cprint
from scipy.spatial.transform import Rotation as R
import torch
import open3d as o3d

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT_DIR)

from utils.hand_model import create_hand_model

ROBOT_NAME = "wujihand"

PALM_AXIS_MAP = {
    'x':  np.array([ 1.0,  0.0,  0.0]),
    '-x': np.array([-1.0,  0.0,  0.0]),
    'y':  np.array([ 0.0,  1.0,  0.0]),
    '-y': np.array([ 0.0, -1.0,  0.0]),
    'z':  np.array([ 0.0,  0.0,  1.0]),
    '-z': np.array([ 0.0,  0.0, -1.0]),
}


def get_approach_vec(camera_axis, camera_dir):
    axis_map = {'x': 0, 'y': 1, 'z': 2}
    idx = axis_map[camera_axis.lower()]
    vec = np.zeros(3)
    vec[idx] = +1.0 if camera_dir == 'neg' else -1.0
    return vec


def align_rotvec(from_vec, to_vec):
    from_vec = from_vec / (np.linalg.norm(from_vec) + 1e-8)
    to_vec   = to_vec   / (np.linalg.norm(to_vec)   + 1e-8)
    cross    = np.cross(from_vec, to_vec)
    dot      = np.clip(np.dot(from_vec, to_vec), -1.0, 1.0)
    sin_a    = np.linalg.norm(cross)
    if sin_a < 1e-6:
        return np.zeros(3) if dot > 0 else np.array([0., 1., 0.]) * np.pi
    return (cross / sin_a) * np.arctan2(sin_a, dot)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pcd_path",    type=str, required=True)
    parser.add_argument("--camera_axis", type=str, default="y", choices=["x","y","z"])
    parser.add_argument("--camera_dir",  type=str, default="neg", choices=["neg","pos"])
    parser.add_argument("--gpu",         type=int, default=0)
    args = parser.parse_args()

    device       = torch.device(f"cuda:{args.gpu}")
    approach_vec = get_approach_vec(args.camera_axis, args.camera_dir)
    cprint(f"\n接近方向 approach_vec = {approach_vec}", "cyan")

    # ── 加载点云，获取物体尺寸信息 ───────────────────────
    pcd = o3d.io.read_point_cloud(args.pcd_path)
    pts = np.asarray(pcd.points, dtype=np.float32)
    pts = pts - pts.mean(axis=0)
    cprint(f"点云中心化后  X:[{pts[:,0].min():.3f},{pts[:,0].max():.3f}]"
           f"  Y:[{pts[:,1].min():.3f},{pts[:,1].max():.3f}]"
           f"  Z:[{pts[:,2].min():.3f},{pts[:,2].max():.3f}]", "cyan")

    # ── 加载手部模型 ──────────────────────────────────────
    cprint(f"\n加载手部模型: {ROBOT_NAME}", "cyan")
    hand = create_hand_model(ROBOT_NAME, device)

    # ── 获取初始 q，检查手掌旋转 ──────────────────────────
    q0 = hand.get_initial_q().cpu().numpy()
    cprint(f"\n初始 Q[:6] = {q0[:6].round(4)}", "white")

    # 初始状态下的旋转矩阵
    try:
        rot0 = R.from_rotvec(q0[3:6]).as_matrix()
        cprint("\n─── 初始 q 的手掌局部轴（世界方向）───", "yellow")
        cprint(f"  local_X → world: {(rot0 @ [1,0,0]).round(3)}", "white")
        cprint(f"  local_Y → world: {(rot0 @ [0,1,0]).round(3)}", "white")
        cprint(f"  local_Z → world: {(rot0 @ [0,0,1]).round(3)}", "white")
    except Exception as e:
        cprint(f"旋转解析失败: {e}", "red")

    # ── 对每个候选轴计算"对齐到 approach_vec"后的旋转，再验证 ──
    cprint(f"\n─── 各候选 palm_forward_axis 对齐验证 ───", "yellow")
    cprint(f"{'轴':>6}  {'局部轴世界方向(初始)':>28}  {'对齐后与approach_vec夹角':>24}  推荐", "cyan")

    best_axis  = None
    best_angle = 999.0

    for axis_str, local_vec in PALM_AXIS_MAP.items():
        # 1. 初始状态下该局部轴的世界方向
        try:
            world_vec_init = rot0 @ local_vec
        except Exception:
            world_vec_init = local_vec

        # 2. 构造对齐旋转：将 local_vec 旋转到 approach_vec
        base_rv = align_rotvec(local_vec, approach_vec)
        r_base  = R.from_rotvec(base_rv)
        # 最终旋转 = base_rotation（应用到初始手掌方向）
        r_final = r_base
        rot_final = r_final.as_matrix()

        # 3. 对齐后该局部轴的世界方向
        fwd_world = rot_final @ local_vec
        angle     = np.degrees(np.arccos(np.clip(np.dot(fwd_world, approach_vec), -1, 1)))

        # 4. 对齐后手掌"朝上"轴（局部Y或Z）是否合理（朝上=世界Z）
        # 检查 local_z 经对齐旋转后是否接近世界 Z 或 -Z
        up_world  = rot_final @ np.array([0., 0., 1.])
        up_angle  = np.degrees(np.arccos(np.clip(abs(up_world[2]), 0, 1)))

        recommend = ""
        if angle < 5.0:
            recommend = "★ 推荐"
            if angle < best_angle:
                best_angle = angle
                best_axis  = axis_str

        cprint(f"  {axis_str:>4}:  init_world={world_vec_init.round(2)}  "
               f"对齐后夹角={angle:5.1f}°  up_angle={up_angle:4.1f}°  {recommend}",
               "green" if recommend else "white")

    cprint(f"\n══ 结论 ══", "yellow")
    if best_axis is not None:
        cprint(f"推荐使用  --palm_forward_axis {best_axis}  (夹角={best_angle:.1f}°)", 
               "green", attrs=["bold"])
    else:
        # 找夹角最小的
        min_ax, min_ang = None, 999.
        for axis_str, local_vec in PALM_AXIS_MAP.items():
            base_rv   = align_rotvec(local_vec, approach_vec)
            rot_f     = R.from_rotvec(base_rv).as_matrix()
            fwd_world = rot_f @ local_vec
            angle     = np.degrees(np.arccos(np.clip(np.dot(fwd_world, approach_vec), -1, 1)))
            if angle < min_ang:
                min_ang, min_ax = angle, axis_str
        cprint(f"没有轴在对齐后夹角 < 5°，最接近的是 --palm_forward_axis {min_ax} (夹角={min_ang:.1f}°)", 
               "yellow")
        cprint("这说明 wujihand 的手掌朝向可能不是单一轴对齐，需要查看 URDF 手掌 link 的坐标系定义。", "yellow")

    # ── 额外：打印手掌 link 的 pk_chain 信息 ─────────────
    cprint(f"\n─── hand.pk_chain 信息（手掌相关 link）───", "yellow")
    try:
        for name in hand.pk_chain._bodies:
            if any(kw in name.lower() for kw in ['palm', 'base', 'wrist', 'hand']):
                cprint(f"  link: {name}", "white")
    except Exception:
        try:
            cprint(f"  pk_chain type: {type(hand.pk_chain)}", "white")
            cprint(f"  链名称: {[str(x) for x in list(hand.pk_chain.get_joint_parameter_names())[:10]]}", "white")
        except Exception as e2:
            cprint(f"  无法获取链信息: {e2}", "red")

    cprint(f"\n─── hand.links_pc 信息 ───", "yellow")
    try:
        cprint(f"  links_pc.shape = {hand.links_pc.shape}", "white")
        cprint(f"  前3个link点云中心:\n"
               f"    link0: {hand.links_pc[0].mean(0).cpu().numpy().round(3)}\n"
               f"    link1: {hand.links_pc[1].mean(0).cpu().numpy().round(3) if len(hand.links_pc) > 1 else 'N/A'}", 
               "white")
    except Exception as e:
        cprint(f"  {e}", "red")


if __name__ == "__main__":
    main()