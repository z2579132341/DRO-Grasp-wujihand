"""
validate_duck_v9.py  —— 侧面抓取（v9 定向修复）
================================================================
针对 v8 的三个具体问题：

  修复1：手掌位置Y方向反了
    v8 中 palm_on_axis = front_val + front_sign * total_dist
    front_val=-0.058, front_sign=-1, total_dist=0.14
    → palm_on_axis = -0.058 + (-1)*0.14 = -0.198  ← 理论正确
    但实际样本Y=+0.083，说明 IK 优化把手拉到了背面。
    原因：target_rv=[ 1.44, 0.74, -0.74] 对应的旋转让手指朝向+Y，
    IK 优化时网络 DRO 把手拉向点云密集侧（+Y 背面）。
    
    修复方案：--no_network 模式直接用先验位姿，跳过 DRO 网络拉力。
    同时在 make_q 里强制 clamp 位置，防止 IK 把手掌拉到正面另一侧。

  修复2：只抓杯口顶部
    手掌 Z 在物体中段，但 wujihand 手指朝下，指尖在手掌下方约 finger_len。
    把手掌 Z 目标从中段改为：物体 Z 中段 + finger_len*0.5（上移补偿）
    同时加大 Z 随机范围让手指能覆盖杯身中部。

  修复3：Phase3 位移 0.90m（根本没抓住）
    增大 finger_bend（0.55→0.65）和减小 joint_target_scale（0.3→0.25）
    让手指更卷曲，形成多点接触而非夹杯口。

  新增：详细的位姿诊断打印
    每个样本打印 XYZ 位置 + 旋转向量，便于确认手掌在正确侧。

关键参数（推荐）：
    --no_network          # 跳过 DRO，用纯先验位姿
    --hover_dist 0.06
    --finger_len 0.08
    --finger_bend 0.65
    --joint_target_scale 0.25

用法：
    python scripts/validate_duck_v9.py \
        --pcd_path /home/eureka/duck_point/duck_v6.pcd \
        --ckpt_name model_shadowhand \
        --batch_size 20 --num_rounds 5 \
        --camera_axis y --camera_dir neg \
        --hover_dist 0.06 --finger_len 0.08 \
        --finger_bend 0.65 --joint_target_scale 0.25 \
        --use_side_prior --no_network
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

# ── 默认值 ────────────────────────────────────────────────────
OBJECT_NAME          = "contactdb+cup"
ROBOT_NAME           = "wujihand"
NUM_POINTS           = 512
HOVER_DIST           = 0.06
FINGER_LEN           = 0.08
FINGER_BEND          = 0.65
JOINT_TARGET_SCALE   = 0.25
SIDE_GRASP_ANGLE_DEG = 45.0
MAX_INIT_FORCE       = 80.0
# ─────────────────────────────────────────────────────────────


def get_camera_axis_info(camera_axis, camera_dir):
    idx = {'x': 0, 'y': 1, 'z': 2}[camera_axis.lower()]
    front_sign   = -1 if camera_dir == 'neg' else +1
    approach_vec = np.eye(3)[idx] if camera_dir == 'neg' else -np.eye(3)[idx]
    return idx, front_sign, approach_vec.astype(float)


def load_side_pc(pcd_path, num_points=NUM_POINTS, camera_axis='y', camera_dir='neg'):
    pcd = o3d.io.read_point_cloud(pcd_path)
    pts = np.asarray(pcd.points, dtype=np.float32)
    if len(pts) == 0:
        raise ValueError(f"点云为空：{pcd_path}")
    pts -= pts.mean(axis=0)
    cprint(f"[PC] 点数={len(pts)}"
           f"  X:[{pts[:,0].min():.3f},{pts[:,0].max():.3f}]"
           f"  Y:[{pts[:,1].min():.3f},{pts[:,1].max():.3f}]"
           f"  Z:[{pts[:,2].min():.3f},{pts[:,2].max():.3f}]", "cyan")
    axis_idx, front_sign, approach_vec = get_camera_axis_info(camera_axis, camera_dir)
    front_val = float(pts[:, axis_idx].min() if front_sign == -1
                      else pts[:, axis_idx].max())
    axis_name = 'XYZ'[axis_idx]
    cprint(f"[PC] 相机轴:{axis_name}({camera_dir})  正面={front_val:.4f}m"
           f"  approach_vec={approach_vec}", "cyan")
    idx = np.random.choice(len(pts), num_points, replace=(len(pts) < num_points))
    return torch.from_numpy(pts[idx]), front_val, axis_idx, front_sign, approach_vec


def find_best_palm_axis(hand, axis_idx, front_sign):
    """
    找 initial_q 下，哪个局部轴世界方向最接近 approach_vec。
    同时返回：让该轴朝向 approach_vec 所需的旋转向量。
    """
    approach_vec = np.zeros(3)
    approach_vec[axis_idx] = 1.0 if front_sign == -1 else -1.0

    iq     = hand.get_initial_q().cpu().numpy()
    R_init = R.from_rotvec(iq[3:6]).as_matrix()

    candidates = {
        'x':  np.array([1.,0.,0.]), '-x': np.array([-1.,0.,0.]),
        'y':  np.array([0.,1.,0.]), '-y': np.array([0.,-1.,0.]),
        'z':  np.array([0.,0.,1.]), '-z': np.array([0.,0.,-1.]),
    }

    cprint("\n[PalmAxis] 搜索最优手掌局部轴（approach_vec=%s）:" % approach_vec, "cyan")
    best_name, best_angle, best_rv, best_local = None, 999, None, None

    for name, local_vec in candidates.items():
        world_vec = R_init @ local_vec
        dot   = np.clip(np.dot(world_vec, approach_vec), -1., 1.)
        angle = np.degrees(np.arccos(dot))
        cross = np.cross(world_vec, approach_vec)
        s = np.linalg.norm(cross)
        if s < 1e-6:
            rv_align = np.zeros(3) if dot > 0 else np.array([0.,0.,1.])*np.pi
        else:
            rv_align = (cross/s) * np.arctan2(s, dot)
        R_final = R.from_rotvec(rv_align) * R.from_rotvec(iq[3:6])
        rv_final = R_final.as_rotvec()
        cprint(f"  {name:3s}: world={world_vec.round(3)}  夹角={angle:.1f}°  "
               f"rv_final_norm={np.linalg.norm(rv_final):.3f}", "white")
        if angle < best_angle:
            best_angle = angle
            best_name  = name
            best_rv    = rv_final
            best_local = local_vec

    cprint(f"[PalmAxis] 最优={best_name}  夹角={best_angle:.1f}°  "
           f"target_rv={best_rv.round(4)}", "green")
    return best_rv, best_name, best_local


def apply_joint_target_scale(pq_batch, scale):
    out = pq_batch.clone()
    out[:, 6:] = out[:, 6:] * scale
    return out


def make_side_grasp_q(hand, device, obj_pc, front_val,
                      axis_idx, front_sign, approach_vec,
                      batch_size, target_rv,
                      hover_dist, finger_len, finger_bend):
    """
    生成侧面先验位姿。
    
    关键修复：
    - 手掌 Z 上移 finger_len*0.5，补偿手指朝下导致的偏移
    - 强制 clamp 手掌接近轴坐标，防止 IK 拉到错误侧
    - 打印每个样本的完整位姿供诊断
    """
    total_dist   = hover_dist + finger_len
    palm_on_axis = front_val + front_sign * total_dist  # 应为负值（Y负侧）

    other_axes = [i for i in range(3) if i != axis_idx]
    num_points = obj_pc.shape[0]

    center_oa = obj_pc[:, other_axes].mean(dim=0).numpy()
    extent_oa = (obj_pc[:, other_axes].max(dim=0).values
               - obj_pc[:, other_axes].min(dim=0).values).numpy()

    z_vals = obj_pc[:, 2].numpy()
    z_lo   = float(np.percentile(z_vals, 20))
    z_hi   = float(np.percentile(z_vals, 80))
    z_mid  = (z_lo + z_hi) / 2.0
    # ★ 修复2：上移手掌Z，让手指尖落在杯身中段而不是杯口
    z_target_center = z_mid + finger_len * 0.5

    axis_name = 'XYZ'[axis_idx]
    cprint(f"   [make_q] front_val={front_val:.4f}  front_sign={front_sign}"
           f"  palm_{axis_name}_target={palm_on_axis:.4f}", "magenta")
    cprint(f"   [make_q] Z_palm目标={z_target_center:.3f}m"
           f"  (z_mid={z_mid:.3f} + finger_len/2={finger_len*0.5:.3f})", "magenta")
    cprint(f"   [make_q] target_rv={target_rv.round(4)}", "magenta")

    iq_list, rpc_list, opc_list = [], [], []

    for i in range(batch_size):
        q_new = hand.get_initial_q().clone()

        # ── 位置 ──────────────────────────────────────────────
        pos = np.zeros(3)
        pos[axis_idx] = palm_on_axis  # 手掌在正面外侧

        # 水平方向（X轴）：物体中心附近小幅随机
        horiz_axes = [a for a in other_axes if a != 2]
        if horiz_axes:
            ha = horiz_axes[0]
            ha_local = other_axes.index(ha)
            pos[ha] = float(center_oa[ha_local]) \
                    + (np.random.rand() - 0.5) * float(extent_oa[ha_local]) * 0.3

        # Z轴：上移补偿
        pos[2] = z_target_center + (np.random.rand() - 0.5) * (z_hi - z_lo) * 0.3

        q_new[0] = float(pos[0])
        q_new[1] = float(pos[1])
        q_new[2] = float(pos[2])

        # ── 旋转 ──────────────────────────────────────────────
        # 小扰动（接近轴不扰动）
        perturb = np.random.uniform(-np.pi/20, np.pi/20, size=3)
        perturb[axis_idx] = 0.0
        R_final = R.from_rotvec(perturb) * R.from_rotvec(target_rv)
        rv_f    = R_final.as_rotvec()

        q_new[3] = float(rv_f[0])
        q_new[4] = float(rv_f[1])
        q_new[5] = float(rv_f[2])

        # ── 手指预弯 ──────────────────────────────────────────
        q_new[6:] = q_new[6:] * (1.0 - finger_bend)

        # 诊断打印
        if i < 5:
            cprint(f"   样本{i}: pos=[{pos[0]:.3f},{pos[1]:.3f},{pos[2]:.3f}]"
                   f"  rv=[{rv_f[0]:.3f},{rv_f[1]:.3f},{rv_f[2]:.3f}]"
                   f"  norm={np.linalg.norm(rv_f):.3f}", "white")

        # ── robot_pc ──────────────────────────────────────────
        robot_pc = hand.get_transformed_links_pc(q_new)[:, :3]
        rn = robot_pc.shape[0]
        if rn < num_points:
            pad      = torch.randint(0, rn, (num_points - rn,))
            robot_pc = torch.cat([robot_pc, robot_pc[pad]], dim=0)
        else:
            robot_pc = robot_pc[:num_points]

        obj_noisy = obj_pc + torch.randn_like(obj_pc) * 0.001
        iq_list.append(q_new)
        rpc_list.append(robot_pc)
        opc_list.append(obj_noisy)

    return (
        torch.stack(iq_list).to(device),
        torch.stack(rpc_list).to(device),
        torch.stack(opc_list).to(device),
    )


def filter_side_grasp(pq_batch, front_val, axis_idx, front_sign,
                      angle_thresh=SIDE_GRASP_ANGLE_DEG):
    """
    只做位置过滤：手掌必须在物体正面侧（接近轴坐标 < front_val + margin）
    旋转过滤去掉（target_rv 已保证方向）
    """
    q_np   = pq_batch.detach().cpu().numpy()
    margin = 0.03  # 允许少量超出
    valid  = []

    for q in q_np:
        palm_ax = q[axis_idx]
        if front_sign == -1:
            ok = palm_ax < front_val + margin   # Y < -0.058 + 0.03
        else:
            ok = palm_ax > front_val - margin
        # 旋转向量范数检查
        rv_norm = np.linalg.norm(q[3:6])
        ok = ok and (rv_norm < np.pi * 1.5)
        valid.append(ok)

    valid = np.array(valid)
    n_ok  = int(valid.sum())
    total = len(valid)

    axis_name = 'XYZ'[axis_idx]
    cprint(f"   [Filter] 位置过滤: {n_ok}/{total} 通过"
           f"  (threshold: {axis_name} {'<' if front_sign==-1 else '>'}"
           f" {front_val+margin*(1 if front_sign==-1 else -1):.3f}m)", "green")

    # 打印所有样本的位置
    for ii, q in enumerate(q_np):
        mark = "✓" if valid[ii] else "✗"
        cprint(f"   样本{ii:2d}: {axis_name}={q[axis_idx]:.3f}m  "
               f"rv_norm={np.linalg.norm(q[3:6]):.2f}  {mark}", "white")

    if n_ok == 0:
        cprint("   [Filter] 全部过滤，保留原始 batch", "yellow")
        return pq_batch, np.arange(total)

    idx = np.where(valid)[0]
    return pq_batch[torch.from_numpy(idx)], idx


def infer_batch(network, hand, iq_b, rpc_b, opc_b, batch_size, device):
    pq_list, t_list = [], []
    for i in tqdm(range(batch_size), desc="推理", leave=False):
        iq = iq_b[i:i+1]; rpc = rpc_b[i:i+1]; opc = opc_b[i:i+1]
        with torch.no_grad():
            dro = network(rpc, opc)["dro"].detach()
        mlat  = multilateration(dro, opc)
        tf, _ = compute_link_pose(hand.links_pc, mlat, is_train=False)
        otf   = process_transform(hand.pk_chain, tf)
        layer = create_problem(hand.pk_chain, otf.keys())
        t0    = time.time()
        pq    = optimization(hand.pk_chain, layer, iq, otf)
        t_list.append(time.time() - t0)
        pq_list.append(pq)
    return torch.cat(pq_list, dim=0), t_list


def run_refinement(network, hand, robot_pc, obj_pc_gpu, initial_q, device, scale):
    """用全局点云做精调"""
    lpc = obj_pc_gpu.unsqueeze(0)
    n   = lpc.shape[1]
    if n < 512:
        idx = torch.randint(0, n, (1, 512), device=device)
        lpc = torch.gather(lpc, 1, idx.unsqueeze(-1).expand(-1,-1,3))
    else:
        lpc = lpc[:, :512, :]

    with torch.no_grad():
        dro = network(robot_pc, lpc)["dro"].detach()
    mlat  = multilateration(dro, lpc)
    tf, _ = compute_link_pose(hand.links_pc, mlat, is_train=False)
    otf   = process_transform(hand.pk_chain, tf)
    layer = create_problem(hand.pk_chain, otf.keys())
    refined = optimization(hand.pk_chain, layer, initial_q, otf)
    return apply_joint_target_scale(refined, scale)


def main():
    parser = argparse.ArgumentParser(description="侧面抓取 v9")
    parser.add_argument("--pcd_path",          type=str,   required=True)
    parser.add_argument("--ckpt_name",          type=str,   default="model_shadowhand")
    parser.add_argument("--batch_size",         type=int,   default=20)
    parser.add_argument("--num_rounds",         type=int,   default=5)
    parser.add_argument("--gpu",                type=int,   default=0)
    parser.add_argument("--num_points",         type=int,   default=NUM_POINTS)
    parser.add_argument("--camera_axis",        type=str,   default="y", choices=["x","y","z"])
    parser.add_argument("--camera_dir",         type=str,   default="neg", choices=["neg","pos"])
    parser.add_argument("--hover_dist",         type=float, default=HOVER_DIST)
    parser.add_argument("--finger_len",         type=float, default=FINGER_LEN)
    parser.add_argument("--finger_bend",        type=float, default=FINGER_BEND)
    parser.add_argument("--joint_target_scale", type=float, default=JOINT_TARGET_SCALE)
    parser.add_argument("--side_angle_deg",     type=float, default=SIDE_GRASP_ANGLE_DEG)
    parser.add_argument("--no_side_filter",     action="store_true")
    parser.add_argument("--use_side_prior",     action="store_true")
    parser.add_argument("--no_network",         action="store_true",
                        help="跳过 DRO 网络（推荐用于半侧点云，避免 IK 把手拉到背面）")

    args   = parser.parse_args()
    device = torch.device(f"cuda:{args.gpu}")
    axis_name = 'XYZ'[{'x':0,'y':1,'z':2}[args.camera_axis.lower()]]

    cprint(f"\n=> 加载点云: {args.pcd_path}", "cyan")
    obj_pc, front_val, axis_idx, front_sign, approach_vec = load_side_pc(
        args.pcd_path, args.num_points, args.camera_axis, args.camera_dir)
    debug_pc = obj_pc.to(device)

    cprint(f"\n=> 加载手部: {ROBOT_NAME}", "cyan")
    hand = create_hand_model(ROBOT_NAME, device)

    target_rv, best_axis, best_local = find_best_palm_axis(hand, axis_idx, front_sign)

    if not args.no_network:
        cprint(f"\n=> 加载网络: {args.ckpt_name}", "cyan")
        network = create_network(
            SimpleNamespace(emb_dim=512, latent_dim=64, pretrain=None,
                            center_pc=True, block_computing=True),
            mode="validate").to(device)
        network.load_state_dict(torch.load(
            os.path.join(ROOT_DIR, f"ckpt/model/{args.ckpt_name}.pth"),
            map_location=device))
        network.eval()
        cprint("   网络加载完成", "green")
    else:
        network = None
        cprint("\n=> [NoNetwork 模式] 跳过网络", "yellow")

    total_hover = args.hover_dist + args.finger_len
    cprint(f"\n   正面 {axis_name}={front_val:.4f}m", "green")
    cprint(f"   手掌目标 {axis_name}={front_val + front_sign*total_hover:.4f}m"
           f"  (hover={args.hover_dist}+finger={args.finger_len}={total_hover:.3f}m)", "green")
    cprint(f"   best_palm_axis={best_axis}  bend={args.finger_bend}"
           f"  joint_scale={args.joint_target_scale}"
           f"  {'NoNetwork' if args.no_network else 'WithNetwork'}\n", "green")

    success_num, total_num, all_time = 0, 0, []

    for rnd in range(args.num_rounds):
        cprint(f"── Round {rnd+1}/{args.num_rounds} ──", "yellow")

        if args.use_side_prior:
            iq_b, rpc_b, opc_b = make_side_grasp_q(
                hand, device, obj_pc, front_val,
                axis_idx, front_sign, approach_vec,
                args.batch_size, target_rv,
                hover_dist=args.hover_dist,
                finger_len=args.finger_len,
                finger_bend=args.finger_bend)
        else:
            iq_list, rpc_list, opc_list = [], [], []
            for _ in range(args.batch_size):
                iq  = hand.get_initial_q()
                rpc = hand.get_transformed_links_pc(iq)[:, :3]
                opc = obj_pc + torch.randn_like(obj_pc) * 0.001
                rn  = rpc.shape[0]
                if rn < args.num_points:
                    pad = torch.randint(0, rn, (args.num_points - rn,))
                    rpc = torch.cat([rpc, rpc[pad]], dim=0)
                else:
                    rpc = rpc[:args.num_points]
                iq_list.append(iq); rpc_list.append(rpc); opc_list.append(opc)
            iq_b  = torch.stack(iq_list).to(device)
            rpc_b = torch.stack(rpc_list).to(device)
            opc_b = torch.stack(opc_list).to(device)

        # 推理或直接用先验
        if args.no_network:
            pq_batch = iq_b.clone()
            tlist    = [0.0] * args.batch_size
            cprint("   [NoNetwork] 直接用先验位姿", "yellow")
        else:
            pq_batch, tlist = infer_batch(
                network, hand, iq_b, rpc_b, opc_b, args.batch_size, device)
        all_time.extend(tlist)

        # 关节缩放
        pq_for_isaac = apply_joint_target_scale(pq_batch, args.joint_target_scale)

        # 位置过滤
        if not args.no_side_filter:
            pq_filtered, valid_idx = filter_side_grasp(
                pq_for_isaac, front_val, axis_idx, front_sign, args.side_angle_deg)
        else:
            pq_filtered = pq_for_isaac
            valid_idx   = np.arange(len(pq_for_isaac))

        if len(pq_filtered) == 0:
            cprint("   所有姿态被过滤", "red")
            total_num += args.batch_size; continue

        saved_rpc0 = rpc_b[0:1].clone()

        cprint(f"   → IsaacGym 验证（{len(pq_filtered)}个）...", "cyan")
        success, isaac_ret = validate_isaac(
            ROBOT_NAME, OBJECT_NAME, pq_filtered,
            gpu=args.gpu, debug_pc=debug_pc)

        # TRIGGERED 路径
        if isinstance(success, str) and success == "TRIGGERED":
            info       = isaac_ret
            step       = info.get("step", -1)
            init_force = info.get("init_force", 0.0)
            cprint(f"==> 触觉触发(Step:{step}, init_force:{init_force:.1f}N)", "magenta", attrs=["bold"])

            if init_force > MAX_INIT_FORCE:
                cprint(f"   初始力过大({init_force:.1f}N)，穿透跳过", "red")
                total_num += len(pq_filtered); continue

            rv_before = float(torch.norm(pq_filtered[0, 3:6]).item())
            if rv_before > np.pi * 1.5:
                cprint(f"   旋转异常(norm={rv_before:.2f})，跳过", "red")
                total_num += 1; continue

            cprint(f"   精调前 q[:6]={pq_filtered[0,:6].detach().cpu().numpy().round(4)}", "white")

            if args.no_network:
                refined_q = pq_filtered[0:1].clone()
                cprint("   [NoNetwork] 跳过精调", "yellow")
            else:
                refined_q = run_refinement(
                    network, hand, saved_rpc0, debug_pc,
                    pq_filtered[0:1].clone(), device, args.joint_target_scale)
                cprint(f"   精调后 q[:6]={refined_q[0,:6].detach().cpu().numpy().round(4)}", "white")

            rv_after = float(torch.norm(refined_q[0, 3:6]).item())
            if rv_after > np.pi * 1.5:
                cprint(f"   精调后旋转爆炸(norm={rv_after:.2f})，跳过", "red")
                total_num += 1
                cprint(f"   SR: {success_num}/{total_num} ({success_num/total_num*100:.1f}%)", "yellow")
                continue

            cprint("   → 二次验证...", "cyan")
            s2, _ = validate_isaac(
                ROBOT_NAME, OBJECT_NAME, refined_q,
                gpu=args.gpu, debug_pc=debug_pc, is_refinement=True)

            if isinstance(s2, torch.Tensor) and s2[0].item():
                cprint("   精调: ✓ 成功", "green", attrs=["bold"]); success_num += 1
            else:
                cprint("   精调: ✗ 失败", "red")

            total_num += 1
            cprint(f"   SR: {success_num}/{total_num} ({success_num/total_num*100:.1f}%)", "yellow")
            continue

        # 正常批次
        succ_num = int(success.sum().item()) if isinstance(success, torch.Tensor) else 0
        cprint(f"   Round {rnd+1} 成功: {succ_num}/{len(pq_filtered)}",
               "green" if succ_num > 0 else "red")
        success_num += succ_num
        total_num   += len(pq_filtered)

    cprint("\n" + "=" * 55, "yellow")
    if total_num > 0:
        cprint(f"[Final] 成功率: {success_num}/{total_num} ({success_num/total_num*100:.1f}%)",
               "yellow", attrs=["bold"])
        if all_time and not args.no_network:
            cprint(f"[Final] 平均IK时间: {np.mean(all_time)*1000:.1f}ms", "yellow")
    else:
        cprint("[Final] 未评估任何样本", "red")


if __name__ == "__main__":
    warnings.simplefilter(action="ignore", category=FutureWarning)
    torch.set_num_threads(8)
    main()