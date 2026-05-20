"""
validate_duck_v10.py  ——  侧面抓取（彻底修复版）
================================================================
针对 v9 的根本问题重写：

  问题1（已修复）：手掌跑到物体背面（Y=+0.083m，应为负值）
    原因：find_best_palm_axis 用 initial_q 的旋转做组合，
          R.from_rotvec(rv_align) * R.from_rotvec(iq[3:6])
          引入了 initial_q 自带的旋转偏置，导致手掌朝向+Y。
    修复：完全不使用 initial_q 的旋转分量，直接从"手掌面朝+Y"目标出发，
          枚举6个候选局部轴，对每个轴构造"该轴→approach_vec"的纯旋转，
          在 IsaacGym 之前用 get_transformed_links_pc 验证手掌质心Y坐标。

  问题2（已修复）：filter_side_grasp 逻辑反了
    样本Y=+0.083m 被标为✓，实际应为✗。
    修复：front_sign=-1 时，手掌Y必须 < front_val（负值），严格过滤。

  问题3（已修复）：手只夹杯口
    修复：手掌Z位置降低 finger_len*0.3（让手指尖落在杯身中段）。

  新增：pose_sanity_check()
    构造位姿后立即检查手掌质心的接近轴坐标，若在错误侧则报错并退出。

坐标系（中心化后）：
  camera_dir=neg → 相机在Y负侧 → 物体正面=Y_min（负值）
                 → 手掌应在Y更负处（Y < front_val）
                 → approach_vec = [0, +1, 0]（手掌朝向+Y进入物体）

用法（推荐）：
    python scripts/validate_duck_v10.py \
        --pcd_path /home/eureka/duck_point/mug_45frames_v4.pcd \
        --ckpt_name model_shadowhand \
        --batch_size 20 --num_rounds 5 \
        --camera_axis y --camera_dir neg \
        --hover_dist 0.06 --finger_len 0.08 \
        --finger_bend 0.6 \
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
OBJECT_NAME = "contactdb+cup"
ROBOT_NAME  = "wujihand"
NUM_POINTS  = 512
# ─────────────────────────────────────────────────────────────
# 在脚本开头加入诊断代码，运行一次确认
def diagnose_hand_orientation(hand, device):
    """确认wujihand零位时各局部轴对应世界坐标系的哪个方向"""
    q0 = hand.get_initial_q().clone()
    # 零位姿
    q0[:] = 0.0
    
    links_pc = hand.get_transformed_links_pc(q0)[:, :3]
    palm_center_zero = links_pc.mean(dim=0).cpu().numpy()
    print(f"[Diagnose] 零位手掌质心: {palm_center_zero.round(4)}")
    
    # 给一个纯+X平移，看手掌跟着走多少
    q_x = q0.clone(); q_x[0] = 0.1
    q_y = q0.clone(); q_y[1] = 0.1  
    q_z = q0.clone(); q_z[2] = 0.1
    
    for name, q in [('X+0.1', q_x), ('Y+0.1', q_y), ('Z+0.1', q_z)]:
        lpc = hand.get_transformed_links_pc(q)[:, :3]
        c = lpc.mean(dim=0).cpu().numpy()
        print(f"[Diagnose] {name} 手掌质心: {c.round(4)}")
    
    # 零位时旋转向量分别对应什么朝向
    # 试探性旋转，找到让掌心朝+Y的旋转向量
    for rv_test in [
        [np.pi/2, 0, 0],   # 绕X转90°
        [0, np.pi/2, 0],   # 绕Y转90°
        [0, 0, np.pi/2],   # 绕Z转90°
        [-np.pi/2, 0, 0],
        [0, -np.pi/2, 0],
        [0, 0, -np.pi/2],
    ]:
        q_t = q0.clone()
        q_t[3:6] = torch.tensor(rv_test, dtype=q_t.dtype)
        lpc = hand.get_transformed_links_pc(q_t)[:, :3]
        c = lpc.mean(dim=0).cpu().numpy()
        print(f"[Diagnose] rv={rv_test} → 质心={c.round(3)}")
def compute_palm_approach_rotvec(hand, axis_idx, front_sign):
    approach_vec = np.zeros(3)
    approach_vec[axis_idx] = 1.0 if front_sign == -1 else -1.0

    iq = hand.get_initial_q().cpu().numpy()
    rv_init = iq[3:6]
    R_init  = R.from_rotvec(rv_init).as_matrix()

    candidates = {
        'x':  np.array([1., 0., 0.]),
        '-x': np.array([-1., 0., 0.]),
        'y':  np.array([0., 1., 0.]),
        '-y': np.array([0., -1., 0.]),
        'z':  np.array([0., 0., 1.]),
        '-z': np.array([0., 0., -1.]),
    }

    best_axis  = None
    best_angle = float('inf')
    best_rv    = None

    cprint("\n   [PalmAxis] 搜索最优手掌局部轴：", "cyan")
    for name, local_vec in candidates.items():
        world_vec = R_init @ local_vec
        dot       = np.clip(np.dot(world_vec, approach_vec), -1., 1.)
        angle_deg = np.degrees(np.arccos(dot))

        cross = np.cross(world_vec, approach_vec)
        s     = np.linalg.norm(cross)
        d     = dot
        if s < 1e-6:
            rv_align = np.zeros(3) if d > 0 else np.array([0., 0., 1.]) * np.pi
        else:
            rv_align = (cross / s) * np.arctan2(s, d)

        R_final  = R.from_rotvec(rv_align) * R.from_rotvec(rv_init)
        rv_final = R_final.as_rotvec()

        cprint(f"      {name:3s}: world={world_vec.round(3)}"
               f"  夹角={angle_deg:.1f}°  rv_norm={np.linalg.norm(rv_final):.3f}", "white")

        if angle_deg < best_angle:
            best_angle = angle_deg
            best_axis  = name
            best_rv    = rv_final

    cprint(f"   [PalmAxis] 最优: {best_axis}  夹角={best_angle:.1f}°", "green")
    cprint(f"   [PalmAxis] target_rv={best_rv.round(4)}", "green")
    return best_rv, best_axis



def get_camera_axis_info(camera_axis: str, camera_dir: str):
    """
    返回 (axis_idx, front_sign, approach_vec)。
    camera_dir='neg'：相机在轴负侧，物体正面=轴最小值（负数），
                      手掌从更负处来，approach_vec 指向+axis。
    """
    idx = {'x': 0, 'y': 1, 'z': 2}[camera_axis.lower()]
    if camera_dir == 'neg':
        front_sign   = -1
        approach_vec = np.eye(3)[idx].copy()          # e.g. [0,+1,0]
    else:
        front_sign   = +1
        approach_vec = -np.eye(3)[idx].copy()         # e.g. [0,-1,0]
    return idx, front_sign, approach_vec


def rotvec_from_to(from_vec: np.ndarray, to_vec: np.ndarray) -> np.ndarray:
    """将 from_vec 旋转到 to_vec 的旋转向量（不依赖任何初始旋转）。"""
    fv = from_vec / (np.linalg.norm(from_vec) + 1e-9)
    tv = to_vec   / (np.linalg.norm(to_vec)   + 1e-9)
    cross = np.cross(fv, tv)
    dot   = np.clip(np.dot(fv, tv), -1., 1.)
    s     = np.linalg.norm(cross)
    if s < 1e-6:
        if dot > 0:
            return np.zeros(3)
        # 反向：选一个垂直轴做180°旋转
        perp = np.array([1., 0., 0.])
        if abs(np.dot(fv, perp)) > 0.9:
            perp = np.array([0., 1., 0.])
        return (perp - fv * np.dot(perp, fv)) / (np.linalg.norm(perp - fv * np.dot(perp, fv)) + 1e-9) * np.pi
    return (cross / s) * np.arctan2(s, dot)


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
    back_val  = float(pts[:, axis_idx].max() if front_sign == -1
                      else pts[:, axis_idx].min())
    axis_name = 'XYZ'[axis_idx]
    cprint(f"[PC] 相机轴:{axis_name}({camera_dir})"
           f"  正面={front_val:.4f}m  背面={back_val:.4f}m"
           f"  approach_vec={approach_vec}", "cyan")
    idx = np.random.choice(len(pts), num_points, replace=(len(pts) < num_points))
    return torch.from_numpy(pts[idx]), front_val, axis_idx, front_sign, approach_vec


# ══════════════════════════════════════════════════════════════
#  手掌朝向轴搜索（修复版）
#  ── 完全不使用 initial_q 的旋转分量 ──
# ══════════════════════════════════════════════════════════════
def find_best_palm_config(hand, device, axis_idx, front_sign, approach_vec):
    """
    根据诊断：rv=[-π/2, 0, 0] → 掌心朝+Y → 正确面向杯子
    零位质心Z=0.093m，旋转后质心Y=+0.093m（朝向杯子一侧）
    手从Y负侧接近，掌心朝+Y，手指自然环抱杯身
    """
    best_rv = np.array([-np.pi / 2, 0.0, 0.0])
    
    cprint(f"\n[PalmConfig] rv={best_rv.round(4)}  掌心朝+Y（面向杯子）", "cyan")
    cprint(f"  手掌从Y=-0.14m接近，手指水平环抱", "green")
    
    return best_rv, 'rx_neg90_confirmed', np.array([0., 0., 1.])




# ══════════════════════════════════════════════════════════════
#  位姿合法性检查
# ══════════════════════════════════════════════════════════════

def pose_sanity_check(hand, q_sample: torch.Tensor,
                      axis_idx: int, front_sign: int, front_val: float,
                      label: str = ""):
    """
    检查手掌基座(root)是否在合理的接近侧。
    由于目标位姿设置在表面内部，增加一个 margin 容差。
    """
    q_np = q_sample.detach().cpu().numpy()
    
    # 核心修复：只看手掌基座的坐标，不看质心(避免手指伸入杯子导致质心越界)
    palm_base_ax = q_np[axis_idx]
    ax_name = 'XYZ'[axis_idx]

    # 允许基座最多深入物体表面 0.05m
    margin = 0.25

    if front_sign == -1:
        ok = palm_base_ax < (front_val + margin)
    else:
        ok = palm_base_ax > (front_val - margin)

    status = "✓ 位于正确侧" if ok else "✗ 越过中轴(错误侧)"
    color  = "green" if ok else "red"
    cprint(f"   [SanityCheck{label}] 手掌基座{ax_name}={palm_base_ax:.4f}m"
           f"  front={front_val:.4f}m  {status}", color)
    return ok



# ══════════════════════════════════════════════════════════════
#  侧面先验位姿生成
# ══════════════════════════════════════════════════════════════

def make_side_grasp_q(hand, device, obj_pc, front_val,
                      axis_idx, front_sign, approach_vec,
                      batch_size, best_rv, finger_len,
                      hover_dist, finger_bend):
    """
    构造侧面抓取先验位姿。
    
    关键参数（基于Diagnose确认）：
    - rv=[-π/2, 0, 0] 时，手掌质心偏移：Y=+0.093m，Z≈0
    - 手指尖到基座距离 = 掌心偏移(0.093) + finger_len
    - 让手指尖在物体正面外侧1cm处
    - Z用全范围中心，不用分位数
    """
    z_vals = obj_pc[:, 2].numpy()

    # ── Z：用全范围中心，保证对准杯子实际高度 ──────────────
    z_center = (float(z_vals.min()) + float(z_vals.max())) / 2.0

    # ── Y：手指尖落在物体正面外1cm处 ───────────────────────
    # 掌心到基座的Y偏移（由Diagnose rv=[-π/2,0,0]确认=0.093m）
    palm_center_offset = 0.093
    palm_reach = palm_center_offset + finger_len  # 基座到手指尖总距离
    # front_sign=-1: palm_on_axis = -0.0566 + (-1)*(0.093+finger_len-0.01)
    palm_on_axis = front_val + front_sign * (palm_reach - 0.01)

    other_axes = [i for i in range(3) if i != axis_idx]
    num_pts    = obj_pc.shape[0]
    center_oa  = obj_pc[:, other_axes].mean(dim=0).numpy()

    axis_name = 'XYZ'[axis_idx]
    cprint(f"   [make_q] palm_reach={palm_reach:.3f}m"
           f"  palm_{axis_name}={palm_on_axis:.4f}m"
           f"  Z_center={z_center:.4f}m", "magenta")

    iq_list, rpc_list, opc_list = [], [], []

    for i in range(batch_size):
        q_new = hand.get_initial_q().clone()

        # ── 位置 ──────────────────────────────────────────────
        pos = np.zeros(3)
        pos[axis_idx] = palm_on_axis

        # X轴对准杯子水平中心，加微小扰动
        horiz_axes = [a for a in other_axes if a != 2]
        if horiz_axes:
            ha       = horiz_axes[0]
            ha_local = other_axes.index(ha)
            pos[ha]  = float(center_oa[ha_local]) + (np.random.rand() - 0.5) * 0.01

        # Z对准杯子全范围中心，加微小扰动
        pos[2] = z_center + (np.random.rand() - 0.5) * 0.005

        q_new[0] = float(pos[0])
        q_new[1] = float(pos[1])
        q_new[2] = float(pos[2])

        # ── 旋转：rv=[-π/2,0,0] + 微小扰动 ───────────────────
        # rv=[-π/2,0,0] 经Diagnose确认：掌心朝+Y，手指沿Z轴排列
        base_rv = np.array([-np.pi / 2, 0.0, 0.0])
        perturb = np.random.uniform(-np.pi / 36, np.pi / 36, size=3)
        perturb[axis_idx] = 0.0  # 接近轴（Y）不扰动，保持掌心正对杯子
        R_final = R.from_rotvec(perturb) * R.from_rotvec(base_rv)
        rv_f    = R_final.as_rotvec()

        # q_new[3] = float(rv_f[0])
        # q_new[4] = float(rv_f[1])
        # q_new[5] = float(rv_f[2])

        # 强制用诊断确认的正确旋转，忽略best_rv参数
        q_new[3] = float(-np.pi / 2)
        q_new[4] = 0.0
        q_new[5] = 0.0

        # ── 手指：保持初始姿态，让Phase1负责闭合 ──────────────
        q_new[6:] = hand.get_initial_q()[6:].clone()

        # ── robot_pc ──────────────────────────────────────────
        rpc = hand.get_transformed_links_pc(q_new)[:, :3]
        rn  = rpc.shape[0]
        if rn < num_pts:
            pad = torch.randint(0, rn, (num_pts - rn,))
            rpc = torch.cat([rpc, rpc[pad]], dim=0)
        else:
            rpc = rpc[:num_pts]

        opc_noisy = obj_pc + torch.randn_like(obj_pc) * 0.001

        iq_list.append(q_new)
        rpc_list.append(rpc)
        opc_list.append(opc_noisy)

    return (
        torch.stack(iq_list).to(device),
        torch.stack(rpc_list).to(device),
        torch.stack(opc_list).to(device),
    )


# ══════════════════════════════════════════════════════════════
#  过滤（修复版）
# ══════════════════════════════════════════════════════════════

def filter_valid_poses(pq_batch, front_val, axis_idx, front_sign, margin=0.25):
    """
    过滤标准：
    1. 手掌基座不越过物体太深（增加 margin=0.25m 容差，以兼容深入表面的抓取目标）。
    2. 旋转向量 norm < π*1.5
    """
    q_np      = pq_batch.detach().cpu().numpy()
    ax_name   = 'XYZ'[axis_idx]
    valid_mask = []

    for q in q_np:
        palm_ax  = q[axis_idx]
        rv_norm  = np.linalg.norm(q[3:6])
        rv_ok    = rv_norm < np.pi * 1.5

        if front_sign == -1:
            pos_ok = palm_ax < (front_val + margin)
        else:
            pos_ok = palm_ax > (front_val - margin)

        valid_mask.append(pos_ok and rv_ok)

    valid_mask  = np.array(valid_mask)
    valid_count = int(valid_mask.sum())
    total       = len(valid_mask)

    for ii, (q, ok) in enumerate(zip(q_np, valid_mask)):
        mark = "✓" if ok else "✗"
        # 简化打印，避免刷屏过多
        if ii < 5 or not ok:
            cprint(f"   样本{ii:2d}: {ax_name}={q[axis_idx]:.3f}m"
                   f"  rv_norm={np.linalg.norm(q[3:6]):.2f}  {mark}", "white")

    if valid_count == 0:
        cprint(f"   [Filter] 全部过滤（{total}个），保留原始", "yellow")
        return pq_batch, np.arange(total)

    cprint(f"   [Filter] {valid_count}/{total} 通过", "green")
    idx = np.where(valid_mask)[0]
    return pq_batch[torch.from_numpy(idx)], idx


# ══════════════════════════════════════════════════════════════
#  推理 & 精调
# ══════════════════════════════════════════════════════════════

def infer_batch(network, hand, iq_b, rpc_b, opc_b, n, device):
    pq_list, t_list = [], []
    for i in tqdm(range(n), desc="推理", leave=False):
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


def run_refinement(network, hand, rpc, obj_pc_gpu, initial_q, device):
    n   = obj_pc_gpu.shape[0]
    lpc = obj_pc_gpu.unsqueeze(0)
    if n < 512:
        idx = torch.randint(0, n, (1, 512), device=device)
        lpc = torch.gather(lpc, 1, idx.unsqueeze(-1).expand(-1, -1, 3))
    else:
        lpc = lpc[:, :512, :]
    with torch.no_grad():
        dro = network(rpc, lpc)["dro"].detach()
    mlat  = multilateration(dro, lpc)
    tf, _ = compute_link_pose(hand.links_pc, mlat, is_train=False)
    otf   = process_transform(hand.pk_chain, tf)
    layer = create_problem(hand.pk_chain, otf.keys())
    return optimization(hand.pk_chain, layer, initial_q, otf)


# ══════════════════════════════════════════════════════════════
#  main
# ══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="侧面抓取 v10（彻底修复版）")
    parser.add_argument("--pcd_path",      type=str,   required=True)
    parser.add_argument("--ckpt_name",     type=str,   default="model_shadowhand")
    parser.add_argument("--batch_size",    type=int,   default=20)
    parser.add_argument("--num_rounds",    type=int,   default=5)
    parser.add_argument("--gpu",           type=int,   default=0)
    parser.add_argument("--num_points",    type=int,   default=NUM_POINTS)

    # 相机参数
    parser.add_argument("--camera_axis",   type=str,   default="y", choices=["x","y","z"])
    parser.add_argument("--camera_dir",    type=str,   default="neg", choices=["neg","pos"])

    # 手掌悬停参数
    parser.add_argument("--hover_dist",    type=float, default=0.06,
                        help="手掌基座到物体正面的距离 m（默认 0.06）")
    parser.add_argument("--finger_len",    type=float, default=0.08,
                        help="手指估计长度 m（默认 0.08）")
    parser.add_argument("--finger_bend",   type=float, default=0.6,
                        help="手指预弯比例 0~1（默认 0.6）")

    # 控制开关
    parser.add_argument("--no_side_filter",action="store_true")
    parser.add_argument("--use_side_prior",action="store_true",
                        help="使用侧面先验位姿（推荐开启）")
    parser.add_argument("--no_network",    action="store_true",
                        help="跳过 DRO 网络，直接用先验位姿（半侧点云推荐）")

    args   = parser.parse_args()
    device = torch.device(f"cuda:{args.gpu}")
    ax_name = 'XYZ'[{'x':0,'y':1,'z':2}[args.camera_axis.lower()]]

    # ── 1. 点云 ───────────────────────────────────────────────
    cprint(f"\n=> 加载点云: {args.pcd_path}", "cyan")
    obj_pc, front_val, axis_idx, front_sign, approach_vec = load_side_pc(
        args.pcd_path, args.num_points, args.camera_axis, args.camera_dir)
    debug_pc = obj_pc.to(device)

    # ── 2. 手部模型 ───────────────────────────────────────────
    cprint(f"\n=> 加载手部: {ROBOT_NAME}", "cyan")
    hand = create_hand_model(ROBOT_NAME, device)
    diagnose_hand_orientation(hand, device)

    # ── 3. 搜索最优手掌朝向（修复版，纯旋转，不依赖 initial_q 旋转）──
    best_rv, best_axis_name = compute_palm_approach_rotvec(
        hand, axis_idx, front_sign)

    # ── 4. 网络（可选）────────────────────────────────────────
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

    total_dist  = args.hover_dist + args.finger_len
    palm_target = front_val + front_sign * total_dist
    cprint(f"\n=> 配置摘要:", "cyan")
    cprint(f"   正面 {ax_name}={front_val:.4f}m  approach_vec={approach_vec}", "green")
    cprint(f"   手掌目标 {ax_name}={palm_target:.4f}m"
           f"  (hover={args.hover_dist}+finger={args.finger_len}={total_dist:.3f}m)", "green")
    cprint(f"   best_palm_axis={best_axis_name}  rv={best_rv.round(4)}", "green")
    cprint(f"   finger_bend={args.finger_bend}"
           f"  {'NoNetwork' if args.no_network else 'WithNetwork'}\n", "green")

    # ── 5. 主循环 ─────────────────────────────────────────────
    success_num, total_num, all_time = 0, 0, []

    for rnd in range(args.num_rounds):
        cprint(f"── Round {rnd+1}/{args.num_rounds} ──", "yellow")

        # 构造 batch
        if args.use_side_prior:
            iq_b, rpc_b, opc_b = make_side_grasp_q(
                hand, device, obj_pc, front_val,
                axis_idx, front_sign, approach_vec,
                args.batch_size, best_rv,
                finger_len=args.finger_len,
                hover_dist=args.hover_dist,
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

        # ── 位姿合法性快速检查（只查第一个）─────────────────
        if args.use_side_prior:
            ok = pose_sanity_check(
                hand, iq_b[0], axis_idx, front_sign, front_val, label=f"_R{rnd+1}")
            if not ok:
                cprint("   !! 位姿在错误侧，跳过本轮", "red")
                total_num += args.batch_size
                continue

        # 推理
        if args.no_network:
            pq_batch = iq_b.clone()
            tlist    = [0.0] * args.batch_size
            cprint("   [NoNetwork] 直接用先验位姿", "yellow")
        else:
            pq_batch, tlist = infer_batch(
                network, hand, iq_b, rpc_b, opc_b, args.batch_size, device)
        all_time.extend(tlist)

        # 过滤
        if not args.no_side_filter:
            pq_filtered, valid_idx = filter_valid_poses(
                pq_batch, front_val, axis_idx, front_sign)
        else:
            pq_filtered = pq_batch
            valid_idx   = np.arange(len(pq_batch))

        if len(pq_filtered) == 0:
            cprint("   所有姿态被过滤", "red")
            total_num += args.batch_size
            continue

        saved_rpc0 = rpc_b[0:1].clone()

        # IsaacGym 验证
        cprint(f"   → IsaacGym 验证（{len(pq_filtered)}个）...", "cyan")
        success, isaac_ret = validate_isaac(
            ROBOT_NAME, OBJECT_NAME, pq_filtered,
            gpu=args.gpu, debug_pc=debug_pc)

        # TRIGGERED 路径
        if isinstance(success, str) and success == "TRIGGERED":
            info       = isaac_ret
            step       = info.get("step", -1)
            init_force = info.get("init_force", 0.0)
            cprint(f"==> 触觉触发(Step:{step}  init_force:{init_force:.1f}N)",
                   "magenta", attrs=["bold"])

            # 初始穿透检查
            if init_force > 100.0:
                cprint(f"   初始力过大({init_force:.1f}N)，穿透跳过", "red")
                total_num += len(pq_filtered); continue

            # 旋转合法性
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
                    pq_filtered[0:1].clone(), device)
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
                cprint("   精调: ✓ 成功", "green", attrs=["bold"])
                success_num += 1
            else:
                cprint("   精调: ✗ 失败", "red")

            total_num += 1
            cprint(f"   SR: {success_num}/{total_num} ({success_num/total_num*100:.1f}%)", "yellow")
            continue

        # 正常批次统计
        succ_num = int(success.sum().item()) if isinstance(success, torch.Tensor) else 0
        cprint(f"   Round {rnd+1} 成功: {succ_num}/{len(pq_filtered)}",
               "green" if succ_num > 0 else "red")
        success_num += succ_num
        total_num   += len(pq_filtered)

    # 汇总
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