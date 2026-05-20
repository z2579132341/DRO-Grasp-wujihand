# """
# validate_duck.py  (v3 - 上方抓取约束版)
# ========================================
# 核心改动：
#   1. 强制手部从上方接近鸭子（沿点云法向量方向）
#   2. 过滤掉手掌位置明显偏下/偏侧的预测姿态
#   3. 保留完整触觉精调逻辑

# 坐标系说明（Orbbec 俯拍）：
#   - 点云中心化后：XY 是水平面，Z 轴朝上（远离相机 = 朝下）
#   - 点云上表面（最靠近相机）对应 Z 值最小（负值）
#   - "从上方抓" = 手掌位置在 Z 负方向，手掌朝向 Z 正方向（朝下压）

# 使用方法：
#     python scripts/validate_duck.py \
#         --pcd_path /home/eureka/duck_point/duck_v6.pcd \
#         --ckpt_name model_shadowhand \
#         --batch_size 10 \
#         --num_rounds 3
# """

# import os, sys, time, argparse, warnings
# import numpy as np
# from tqdm import tqdm
# from termcolor import cprint
# from types import SimpleNamespace
# import torch
# import open3d as o3d
# from scipy.spatial.transform import Rotation as R

# ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# sys.path.append(ROOT_DIR)

# from model.network import create_network
# from utils.multilateration import multilateration
# from utils.se3_transform import compute_link_pose
# from utils.optimization import process_transform, create_problem, optimization
# from utils.hand_model import create_hand_model
# from validation.validate_utils import validate_isaac

# OBJECT_NAME = "contactdb+water_bottle"
# ROBOT_NAME  = "wujihand"
# NUM_POINTS  = 512

# # ── 上方抓取参数 ───────────────────────────────────────────
# # Orbbec 俯拍后中心化：Z轴朝上（相机方向），上表面 Z 最小
# # 手掌悬停在鸭子上方的高度（相对点云顶部再往上）
# HOVER_HEIGHT   = 0.04   # 手掌中心在点云最高点上方 4cm
# # 判断"从上方抓"的角度容忍度：手掌法向量与-Z夹角 < 这个值才算合格
# TOP_GRASP_ANGLE_DEG = 60.0
# # ─────────────────────────────────────────────────────────


# def load_duck_pc(pcd_path, num_points=NUM_POINTS):
#     """加载点云，坐标系对齐到 Isaac 世界坐标系，采样。"""
#     pcd = o3d.io.read_point_cloud(pcd_path)
#     pts = np.asarray(pcd.points, dtype=np.float32)
#     if len(pts) == 0:
#         raise ValueError(f"点云为空：{pcd_path}")

#     cprint(f"[Duck] 原始点数: {len(pts)}", "cyan")
#     cprint(f"[Duck] 中心化前 Z: [{pts[:,2].min():.4f}, {pts[:,2].max():.4f}] m", "cyan")

#     # 1. 中心化
#     center = pts.mean(axis=0)
#     pts = pts - center

#     # 2. ★ 坐标系对齐：Orbbec俯拍相机系 → Isaac世界系
#     #    相机Z朝下（指向鸭子）→ Isaac Z朝上，取反
#     #    相机Y朝下（图像行方向）→ Isaac Y朝上，取反
#     #    相机X → Isaac X，保持不变
#     pts[:, 1] = -pts[:, 1]
#     pts[:, 2] = -pts[:, 2]

#     # 3. 对齐后上表面应该是 Z 最大（正值）
#     z_top    = pts[:, 2].max()
#     z_bottom = pts[:, 2].min()
#     cprint(f"[Duck] 对齐后: Z_top=+{z_top:.4f}m (上表面), Z_bottom={z_bottom:.4f}m (底部)", "cyan")
#     cprint(f"[Duck] 手掌目标悬停位置: Z = {z_top + HOVER_HEIGHT:.4f}m", "cyan")
#     # 期望: Z_top≈+0.053m，接近STL的+0.058m

#     n = len(pts)
#     idx = np.random.choice(n, num_points, replace=(n < num_points))
#     return torch.from_numpy(pts[idx]), float(z_top)


# def make_top_down_q(hand, device, duck_pc, z_top, batch_size):
#     """
#     构造"从上方抓"的初始 q batch。

#     策略：
#     - 手掌 XY 位置在鸭子点云 XY 重心附近加随机扰动
#     - 手掌 Z 位置固定在点云顶部上方 HOVER_HEIGHT 处
#     - 旋转：手掌朝下（局部Z轴[0,0,1]对齐世界-Z方向）
#       即绕X轴旋转180°，旋转向量 = [π, 0, 0]
#       再加小角度随机扰动（±15°），模拟不同抓取姿态
#     - 手指关节：用 hand.get_initial_q() 的关节部分（张开状态）
#     """
#     iq_list, rpc_list, opc_list = [], [], []
#     num_points = duck_pc.shape[0]

#     # 鸭子点云 XY 中心
#     xy_center = duck_pc[:, :2].mean(dim=0).numpy()  # [2]
#     # 手掌悬停的 Z
#     z_hover = z_top + HOVER_HEIGHT

#     for _ in range(batch_size):
#         # ── 构造手掌位姿 q ────────────────────────────────
#         # 从 hand.get_initial_q() 借用关节角部分（张开）
#         q_ref = hand.get_initial_q()   # [DOF]
#         q_new = q_ref.clone()

#         # q[0:3]: 手掌 XYZ 平移
#         # XY 在鸭子中心附近随机抖动 ±2cm
#         xy_offset = (np.random.rand(2) - 0.5) * 0.04
#         q_new[0] = float(xy_center[0] + xy_offset[0])
#         q_new[1] = float(xy_center[1] + xy_offset[1])
#         q_new[2] = float(z_hover)

#         # q[3:6]: 旋转向量（axis-angle）
#         # 基础姿态：绕X轴旋转180°，让手掌朝下
#         # 旋转向量 = axis * angle = [1,0,0] * π
#         base_rot = np.array([np.pi, 0.0, 0.0])

#         # 叠加随机小扰动（±20°），增加多样性
#         perturb_angle = np.random.uniform(-np.pi/9, np.pi/9, size=3)
#         perturb_angle[0] *= 0.5   # X轴扰动小一点，保持朝下为主

#         r_base    = R.from_rotvec(base_rot)
#         r_perturb = R.from_rotvec(perturb_angle)
#         r_final   = r_perturb * r_base
#         q_new[3]  = float(r_final.as_rotvec()[0])
#         q_new[4]  = float(r_final.as_rotvec()[1])
#         q_new[5]  = float(r_final.as_rotvec()[2])

#         # ── 生成对应的 robot_pc ───────────────────────────
#         robot_pc = hand.get_transformed_links_pc(q_new)[:, :3]
#         rn = robot_pc.shape[0]
#         if rn < num_points:
#             pad = torch.randint(0, rn, (num_points - rn,))
#             robot_pc = torch.cat([robot_pc, robot_pc[pad]], dim=0)
#         else:
#             robot_pc = robot_pc[:num_points]

#         # ── 鸭子点云加噪声 ───────────────────────────────
#         obj_pc = duck_pc + torch.randn_like(duck_pc) * 0.002

#         iq_list.append(q_new)
#         rpc_list.append(robot_pc)
#         opc_list.append(obj_pc)

#     return (
#         torch.stack(iq_list).to(device),
#         torch.stack(rpc_list).to(device),
#         torch.stack(opc_list).to(device),
#     )


# def filter_top_grasp(predict_q_batch, z_top, angle_thresh_deg=TOP_GRASP_ANGLE_DEG):
#     """
#     过滤掉不是从上方抓的预测姿态。

#     判断标准：
#     1. 手掌 Z 坐标 < z_top + 0.08m（手不能在鸭子底部以下）
#     2. 手掌朝向：局部Z轴[0,0,1]经旋转后，与世界-Z=[0,0,-1]夹角 < angle_thresh_deg

#     返回：过滤后的 q_batch（可能比输入少）以及有效的索引
#     """
#     q_np = predict_q_batch.detach().cpu().numpy()
#     valid_mask = []

#     for i in range(q_np.shape[0]):
#         q = q_np[i]

#         # 条件1：手掌高度合理（不能跑到鸭子下面去）
#         hand_z = q[2]
#         if hand_z > z_top - 0.08:   # 超过上表面8cm以下，认为是从下方来的
#             valid_mask.append(False)
#             continue

#         # 条件2：旋转方向朝下
#         try:
#             rot_mat = R.from_rotvec(q[3:6]).as_matrix()   # [3,3]
#             # 手掌局部 Z 轴（接近方向）在世界坐标系中的朝向
#             local_z_world = rot_mat @ np.array([0, 0, 1])
#             # 与世界 -Z 方向的夹角
#             cos_a = np.dot(local_z_world, np.array([0, 0, -1]))
#             cos_a = np.clip(cos_a, -1, 1)
#             angle = np.degrees(np.arccos(cos_a))
#             valid_mask.append(angle < angle_thresh_deg)
#         except Exception:
#             valid_mask.append(False)

#     valid_mask  = np.array(valid_mask)
#     valid_count = valid_mask.sum()
#     total       = len(valid_mask)

#     if valid_count == 0:
#         cprint(f"   [Filter] 无姿态通过上方约束（{total}个全部过滤），保留原始 batch", "yellow")
#         return predict_q_batch, np.arange(total)

#     cprint(f"   [Filter] 上方抓取过滤: {valid_count}/{total} 个通过", "green")
#     indices = np.where(valid_mask)[0]
#     return predict_q_batch[torch.from_numpy(indices)], indices


# def run_local_refinement(network, hand, robot_pc, local_pc, initial_q, device):
#     with torch.no_grad():
#         if local_pc.shape[1] < 512:
#             idx = torch.randint(0, local_pc.shape[1], (1, 512), device=device)
#             lpc = torch.gather(local_pc, 1, idx.unsqueeze(-1).expand(-1,-1,3))
#         else:
#             lpc = local_pc[:, :512, :]
#         dro = network(robot_pc, lpc)["dro"].detach()
#     mlat_pc  = multilateration(dro, lpc)
#     tf, _    = compute_link_pose(hand.links_pc, mlat_pc, is_train=False)
#     otf      = process_transform(hand.pk_chain, tf)
#     layer    = create_problem(hand.pk_chain, otf.keys())
#     refined  = optimization(hand.pk_chain, layer, initial_q, otf)
#     return refined, otf


# def infer_batch(network, hand, iq_batch, rpc_batch, opc_batch, batch_size, device):
#     pq_list, t_list = [], []
#     for i in tqdm(range(batch_size), desc="推理", leave=False):
#         iq  = iq_batch[i:i+1]; rpc = rpc_batch[i:i+1]; opc = opc_batch[i:i+1]
#         with torch.no_grad():
#             dro = network(rpc, opc)["dro"].detach()
#         mlat = multilateration(dro, opc)
#         tf, _ = compute_link_pose(hand.links_pc, mlat, is_train=False)
#         otf   = process_transform(hand.pk_chain, tf)
#         layer = create_problem(hand.pk_chain, otf.keys())
#         t0 = time.time()
#         pq = optimization(hand.pk_chain, layer, iq, otf)
#         t_list.append(time.time()-t0)
#         pq_list.append(pq)
#     return torch.cat(pq_list, dim=0), t_list


# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--pcd_path",          type=str,   required=True)
#     parser.add_argument("--ckpt_name",          type=str,   default="model_shadowhand")
#     parser.add_argument("--batch_size",         type=int,   default=10)
#     parser.add_argument("--num_rounds",         type=int,   default=3)
#     parser.add_argument("--gpu",                type=int,   default=0)
#     parser.add_argument("--num_points",         type=int,   default=NUM_POINTS)
#     parser.add_argument("--no_top_filter",      action="store_true",
#                         help="禁用上方抓取过滤（对比实验用）")
#     parser.add_argument("--use_top_prior",      action="store_true",
#                         help="用手工构造的从上方接近初始位姿替代随机初始位姿")
#     args = parser.parse_args()
#     device = torch.device(f"cuda:{args.gpu}")

#     # 1. 点云
#     cprint(f"=> 加载鸭子点云: {args.pcd_path}", "cyan")
#     duck_pc, z_top = load_duck_pc(args.pcd_path, args.num_points)
#     debug_pc = duck_pc.to(device)
#     cprint(f"   点云上表面 Z = {z_top:.4f}m（中心化后）", "green")

#     # 2. 网络
#     cprint(f"=> 加载网络: {args.ckpt_name}", "cyan")
#     network = create_network(
#         SimpleNamespace(emb_dim=512, latent_dim=64, pretrain=None,
#                         center_pc=True, block_computing=True),
#         mode="validate").to(device)
#     network.load_state_dict(torch.load(
#         os.path.join(ROOT_DIR, f"ckpt/model/{args.ckpt_name}.pth"),
#         map_location=device))
#     network.eval()
#     cprint("   网络加载完成", "green")

#     # 3. 手部
#     cprint(f"=> 加载手部: {ROBOT_NAME}", "cyan")
#     hand = create_hand_model(ROBOT_NAME, device)

#     success_num = 0; total_num = 0; all_time = []
#     mode_str = "上方先验" if args.use_top_prior else "网络预测"
#     filter_str = "无过滤" if args.no_top_filter else "上方过滤"
#     cprint(f"\n=> 验证: {args.num_rounds}轮×{args.batch_size}姿态 | "
#            f"模式:{mode_str} | {filter_str}\n", "cyan")

#     for rnd in range(args.num_rounds):
#         cprint(f"── Round {rnd+1}/{args.num_rounds} ──", "yellow")

#         # ── 构造 batch ────────────────────────────────────
#         if args.use_top_prior:
#             # 用手工构造的从上方接近初始位姿
#             iq_b, rpc_b, opc_b = make_top_down_q(
#                 hand, device, duck_pc, z_top, args.batch_size)
#             cprint(f"   使用上方先验初始位姿，手掌Z={z_top-HOVER_HEIGHT:.4f}m", "magenta")
#         else:
#             # 原版：随机初始位姿
#             iq_list, rpc_list, opc_list = [], [], []
#             for _ in range(args.batch_size):
#                 iq  = hand.get_initial_q()
#                 rpc = hand.get_transformed_links_pc(iq)[:, :3]
#                 opc = duck_pc + torch.randn_like(duck_pc) * 0.002
#                 rn  = rpc.shape[0]
#                 if rn < args.num_points:
#                     pad = torch.randint(0, rn, (args.num_points-rn,))
#                     rpc = torch.cat([rpc, rpc[pad]], dim=0)
#                 else:
#                     rpc = rpc[:args.num_points]
#                 iq_list.append(iq); rpc_list.append(rpc); opc_list.append(opc)
#             iq_b   = torch.stack(iq_list).to(device)
#             rpc_b  = torch.stack(rpc_list).to(device)
#             opc_b  = torch.stack(opc_list).to(device)

#         # ── 网络推理 + IK ─────────────────────────────────
#         pq_batch, tlist = infer_batch(
#             network, hand, iq_b, rpc_b, opc_b, args.batch_size, device)
#         all_time.extend(tlist)

#         # ── 上方抓取过滤 ──────────────────────────────────
#         if not args.no_top_filter:
#             pq_filtered, valid_idx = filter_top_grasp(pq_batch, z_top)
#             # 打印每个样本的手掌位置供调试
#             for ii, qi in enumerate(pq_batch.detach().cpu().numpy()):
#                 try:
#                     rot   = R.from_rotvec(qi[3:6]).as_matrix()
#                     lz    = rot @ np.array([0,0,1])
#                     angle = np.degrees(np.arccos(np.clip(
#                         np.dot(lz, [0,0,-1]), -1, 1)))
#                     mark  = "✓" if ii in valid_idx else "✗"
#                     cprint(f"   样本{ii:2d}: Z={qi[2]:.3f}m, "
#                            f"朝下角={angle:.1f}°  {mark}", "white")
#                 except Exception:
#                     pass
#         else:
#             pq_filtered = pq_batch
#             valid_idx   = np.arange(args.batch_size)

#         if len(pq_filtered) == 0:
#             cprint("   所有姿态被过滤，跳过本轮", "red")
#             total_num += args.batch_size
#             continue

#         saved_rpc0 = rpc_b[0:1].clone()

#         # ── IsaacGym 首次验证 ─────────────────────────────
#         cprint(f"   → IsaacGym 首次验证（{len(pq_filtered)}个姿态）...", "cyan")
#         success, isaac_ret = validate_isaac(
#             ROBOT_NAME, OBJECT_NAME, pq_filtered,
#             gpu=args.gpu, debug_pc=debug_pc)

#         # ── TRIGGERED 处理 ────────────────────────────────
#         if isinstance(success, str) and success == "TRIGGERED":
#             info = isaac_ret
#             cprint(f"==> 触觉触发(Step:{info.get('step')})，启动精调...",
#                    "magenta", attrs=["bold"])

#             tp = info["tip_pos"]
#             if isinstance(tp, dict):
#                 tv = torch.tensor([tp["x"], tp["y"], tp["z"]], device=device)
#             elif hasattr(tp, "x"):
#                 tv = torch.tensor([float(tp.x), float(tp.y), float(tp.z)], device=device)
#             else:
#                 tv = torch.as_tensor(tp, dtype=torch.float32, device=device)
#                 if tv.shape != (3,):
#                     cprint("WARN: tip_pos 异常，跳过", "red")
#                     total_num += len(pq_filtered); continue

#             dist = torch.norm(debug_pc - tv, dim=-1)
#             _, li = torch.topk(dist, k=min(256, debug_pc.shape[0]), largest=False)
#             lpc   = debug_pc[li].unsqueeze(0)
#             cprint(f"   局部点云{lpc.shape[1]}点，触碰@{tv.cpu().numpy().round(4)}", "magenta")

#             print(f"   精调前 Q[:5]: {pq_filtered[0,:5].detach().cpu().numpy()}")
#             refined_q, _ = run_local_refinement(
#                 network, hand, saved_rpc0, lpc,
#                 pq_filtered[0:1].clone(), device)
#             print(f"   精调后 Q[:5]: {refined_q[0,:5].detach().cpu().numpy()}")

#             cprint("   → IsaacGym 二次验证（关闭触觉中断）...", "cyan")
#             s2, _ = validate_isaac(ROBOT_NAME, OBJECT_NAME, refined_q,
#                                    gpu=args.gpu, debug_pc=debug_pc,
#                                    is_refinement=True)
#             if isinstance(s2, torch.Tensor) and s2[0].item():
#                 cprint("   精调: ✓ 成功", "green", attrs=["bold"]); success_num += 1
#             else:
#                 cprint("   精调: ✗ 失败", "red")

#             total_num += 1
#             cprint(f"   SR: {success_num}/{total_num} "
#                    f"({success_num/total_num*100:.1f}%)", "yellow")
#             continue

#         # ── 正常批次统计 ──────────────────────────────────
#         succ_num = success.sum().item() if isinstance(success, torch.Tensor) else 0
#         cprint(f"   Round {rnd+1} 成功: {succ_num}/{len(pq_filtered)}",
#                "green" if succ_num > 0 else "red")
#         success_num += succ_num
#         total_num   += len(pq_filtered)

#     # 汇总
#     cprint("\n" + "="*50, "yellow")
#     if total_num > 0:
#         cprint(f"[Final] 成功率: {success_num}/{total_num} "
#                f"({success_num/total_num*100:.1f}%)",
#                "yellow", attrs=["bold"])
#         if all_time:
#             cprint(f"[Final] 平均IK时间: {np.mean(all_time)*1000:.1f}ms", "yellow")
#     else:
#         cprint("[Final] 未评估任何样本", "red")


# if __name__ == "__main__":
#     warnings.simplefilter(action="ignore", category=FutureWarning)
#     torch.set_num_threads(8)
#     main()


"""
validate_duck.py  (v3 - 上方抓取约束版)
========================================
核心改动：
  1. 强制手部从上方接近鸭子（沿点云法向量方向）
  2. 过滤掉手掌位置明显偏下/偏侧的预测姿态
  3. 保留完整触觉精调逻辑

坐标系说明（Orbbec 俯拍）：
  - 点云中心化后：XY 是水平面，Z 轴朝上（远离相机 = 朝下）
  - 点云上表面（最靠近相机）对应 Z 值最小（负值）
  - "从上方抓" = 手掌位置在 Z 负方向，手掌朝向 Z 正方向（朝下压）

使用方法：
    python scripts/validate_duck.py \
        --pcd_path /home/eureka/duck_point/duck_v6.pcd \
        --ckpt_name model_shadowhand \
        --batch_size 10 \
        --num_rounds 3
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

# ── 上方抓取参数 ───────────────────────────────────────────
# Orbbec 俯拍后中心化：Z轴朝上（相机方向），上表面 Z 最小
# 手掌悬停在鸭子上方的高度（相对点云顶部再往上）
HOVER_HEIGHT   = 0.04   # 手掌中心在点云最高点上方 4cm
# 判断"从上方抓"的角度容忍度：手掌法向量与-Z夹角 < 这个值才算合格
TOP_GRASP_ANGLE_DEG = 60.0
# ─────────────────────────────────────────────────────────


def load_duck_pc(pcd_path, num_points=NUM_POINTS):
    """加载点云，中心化，分析坐标系，采样。"""
    pcd = o3d.io.read_point_cloud(pcd_path)
    pts = np.asarray(pcd.points, dtype=np.float32)
    if len(pts) == 0:
        raise ValueError(f"点云为空：{pcd_path}")

    cprint(f"[Duck] 原始点数: {len(pts)}", "cyan")
    cprint(f"[Duck] 中心化前 Z: [{pts[:,2].min():.4f}, {pts[:,2].max():.4f}] m", "cyan")

    center = pts.mean(axis=0)
    pts = pts - center

    # 中心化后坐标系分析（Orbbec 俯拍）：
    # Z轴 = 相机光轴方向（朝向鸭子），上表面（靠近相机）= Z 最小（负值）
    z_top    = pts[:, 2].min()   # 点云最高点（最靠近相机）
    z_bottom = pts[:, 2].max()   # 点云最低点（最远离相机）
    cprint(f"[Duck] 中心化后: Z_top={z_top:.4f}m (上表面), Z_bottom={z_bottom:.4f}m (底部)", "cyan")
    cprint(f"[Duck] 手掌目标悬停位置: Z = {z_top - HOVER_HEIGHT:.4f}m", "cyan")

    n = len(pts)
    idx = np.random.choice(n, num_points, replace=(n < num_points))
    return torch.from_numpy(pts[idx]), float(z_top)


def make_top_down_q(hand, device, duck_pc, z_top, batch_size):
    """
    构造"从上方抓"的初始 q batch。

    策略：
    - 手掌 XY 位置在鸭子点云 XY 重心附近加随机扰动
    - 手掌 Z 位置固定在点云顶部上方 HOVER_HEIGHT 处
    - 旋转：手掌朝下（局部Z轴[0,0,1]对齐世界-Z方向）
      即绕X轴旋转180°，旋转向量 = [π, 0, 0]
      再加小角度随机扰动（±15°），模拟不同抓取姿态
    - 手指关节：用 hand.get_initial_q() 的关节部分（张开状态）
    """
    iq_list, rpc_list, opc_list = [], [], []
    num_points = duck_pc.shape[0]

    # 鸭子点云 XY 中心
    xy_center = duck_pc[:, :2].mean(dim=0).numpy()  # [2]
    # 手掌悬停的 Z
    z_hover = z_top - HOVER_HEIGHT

    for _ in range(batch_size):
        # ── 构造手掌位姿 q ────────────────────────────────
        # 从 hand.get_initial_q() 借用关节角部分（张开）
        q_ref = hand.get_initial_q()   # [DOF]
        q_new = q_ref.clone()

        # q[0:3]: 手掌 XYZ 平移
        # XY 在鸭子中心附近随机抖动 ±2cm
        xy_offset = (np.random.rand(2) - 0.5) * 0.04
        q_new[0] = float(xy_center[0] + xy_offset[0])
        q_new[1] = float(xy_center[1] + xy_offset[1])
        q_new[2] = float(z_hover)

        # q[3:6]: 旋转向量（axis-angle）
        # 基础姿态：绕X轴旋转180°，让手掌朝下
        # 旋转向量 = axis * angle = [1,0,0] * π
        base_rot = np.array([np.pi, 0.0, 0.0])

        # 叠加随机小扰动（±20°），增加多样性
        perturb_angle = np.random.uniform(-np.pi/9, np.pi/9, size=3)
        perturb_angle[0] *= 0.5   # X轴扰动小一点，保持朝下为主

        r_base    = R.from_rotvec(base_rot)
        r_perturb = R.from_rotvec(perturb_angle)
        r_final   = r_perturb * r_base
        q_new[3]  = float(r_final.as_rotvec()[0])
        q_new[4]  = float(r_final.as_rotvec()[1])
        q_new[5]  = float(r_final.as_rotvec()[2])

        # ── 生成对应的 robot_pc ───────────────────────────
        robot_pc = hand.get_transformed_links_pc(q_new)[:, :3]
        rn = robot_pc.shape[0]
        if rn < num_points:
            pad = torch.randint(0, rn, (num_points - rn,))
            robot_pc = torch.cat([robot_pc, robot_pc[pad]], dim=0)
        else:
            robot_pc = robot_pc[:num_points]

        # ── 鸭子点云加噪声 ───────────────────────────────
        obj_pc = duck_pc + torch.randn_like(duck_pc) * 0.002

        iq_list.append(q_new)
        rpc_list.append(robot_pc)
        opc_list.append(obj_pc)

    return (
        torch.stack(iq_list).to(device),
        torch.stack(rpc_list).to(device),
        torch.stack(opc_list).to(device),
    )


def filter_top_grasp(predict_q_batch, z_top, angle_thresh_deg=TOP_GRASP_ANGLE_DEG):
    """
    过滤掉不是从上方抓的预测姿态。

    判断标准：
    1. 手掌 Z 坐标 < z_top + 0.08m（手不能在鸭子底部以下）
    2. 手掌朝向：局部Z轴[0,0,1]经旋转后，与世界-Z=[0,0,-1]夹角 < angle_thresh_deg

    返回：过滤后的 q_batch（可能比输入少）以及有效的索引
    """
    q_np = predict_q_batch.detach().cpu().numpy()
    valid_mask = []

    for i in range(q_np.shape[0]):
        q = q_np[i]

        # 条件1：手掌高度合理（不能跑到鸭子下面去）
        hand_z = q[2]
        if hand_z > z_top + 0.08:   # 超过上表面8cm以下，认为是从下方来的
            valid_mask.append(False)
            continue

        # 条件2：旋转方向朝下
        try:
            rot_mat = R.from_rotvec(q[3:6]).as_matrix()   # [3,3]
            # 手掌局部 Z 轴（接近方向）在世界坐标系中的朝向
            local_z_world = rot_mat @ np.array([0, 0, 1])
            # 与世界 -Z 方向的夹角
            cos_a = np.dot(local_z_world, np.array([0, 0, -1]))
            cos_a = np.clip(cos_a, -1, 1)
            angle = np.degrees(np.arccos(cos_a))
            valid_mask.append(angle < angle_thresh_deg)
        except Exception:
            valid_mask.append(False)

    valid_mask  = np.array(valid_mask)
    valid_count = valid_mask.sum()
    total       = len(valid_mask)

    if valid_count == 0:
        cprint(f"   [Filter] 无姿态通过上方约束（{total}个全部过滤），保留原始 batch", "yellow")
        return predict_q_batch, np.arange(total)

    cprint(f"   [Filter] 上方抓取过滤: {valid_count}/{total} 个通过", "green")
    indices = np.where(valid_mask)[0]
    return predict_q_batch[torch.from_numpy(indices)], indices


def run_local_refinement(network, hand, robot_pc, local_pc, initial_q, device):
    with torch.no_grad():
        if local_pc.shape[1] < 512:
            idx = torch.randint(0, local_pc.shape[1], (1, 512), device=device)
            lpc = torch.gather(local_pc, 1, idx.unsqueeze(-1).expand(-1,-1,3))
        else:
            lpc = local_pc[:, :512, :]
        dro = network(robot_pc, lpc)["dro"].detach()
    mlat_pc  = multilateration(dro, lpc)
    tf, _    = compute_link_pose(hand.links_pc, mlat_pc, is_train=False)
    otf      = process_transform(hand.pk_chain, tf)
    layer    = create_problem(hand.pk_chain, otf.keys())
    refined  = optimization(hand.pk_chain, layer, initial_q, otf)
    return refined, otf


def infer_batch(network, hand, iq_batch, rpc_batch, opc_batch, batch_size, device):
    pq_list, t_list = [], []
    for i in tqdm(range(batch_size), desc="推理", leave=False):
        iq  = iq_batch[i:i+1]; rpc = rpc_batch[i:i+1]; opc = opc_batch[i:i+1]
        with torch.no_grad():
            dro = network(rpc, opc)["dro"].detach()
        mlat = multilateration(dro, opc)
        tf, _ = compute_link_pose(hand.links_pc, mlat, is_train=False)
        otf   = process_transform(hand.pk_chain, tf)
        layer = create_problem(hand.pk_chain, otf.keys())
        t0 = time.time()
        pq = optimization(hand.pk_chain, layer, iq, otf)
        t_list.append(time.time()-t0)
        pq_list.append(pq)
    return torch.cat(pq_list, dim=0), t_list


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pcd_path",          type=str,   required=True)
    parser.add_argument("--ckpt_name",          type=str,   default="model_shadowhand")
    parser.add_argument("--batch_size",         type=int,   default=10)
    parser.add_argument("--num_rounds",         type=int,   default=3)
    parser.add_argument("--gpu",                type=int,   default=0)
    parser.add_argument("--num_points",         type=int,   default=NUM_POINTS)
    parser.add_argument("--no_top_filter",      action="store_true",
                        help="禁用上方抓取过滤（对比实验用）")
    parser.add_argument("--use_top_prior",      action="store_true",
                        help="用手工构造的从上方接近初始位姿替代随机初始位姿")
    args = parser.parse_args()
    device = torch.device(f"cuda:{args.gpu}")

    # 1. 点云
    cprint(f"=> 加载鸭子点云: {args.pcd_path}", "cyan")
    duck_pc, z_top = load_duck_pc(args.pcd_path, args.num_points)
    debug_pc = duck_pc.to(device)
    cprint(f"   点云上表面 Z = {z_top:.4f}m（中心化后）", "green")

    # 2. 网络
    cprint(f"=> 加载网络: {args.ckpt_name}", "cyan")
    network = create_network(
        SimpleNamespace(emb_dim=512, latent_dim=64, pretrain=None,
                        center_pc=True, block_computing=True),
        mode="validate").to(device)
    network.load_state_dict(torch.load(
        os.path.join(ROOT_DIR, f"ckpt/model/{args.ckpt_name}.pth"),
        map_location=device))
    network.eval()
    cprint("   网络加载完成", "green")

    # 3. 手部
    cprint(f"=> 加载手部: {ROBOT_NAME}", "cyan")
    hand = create_hand_model(ROBOT_NAME, device)

    success_num = 0; total_num = 0; all_time = []
    mode_str = "上方先验" if args.use_top_prior else "网络预测"
    filter_str = "无过滤" if args.no_top_filter else "上方过滤"
    cprint(f"\n=> 验证: {args.num_rounds}轮×{args.batch_size}姿态 | "
           f"模式:{mode_str} | {filter_str}\n", "cyan")

    for rnd in range(args.num_rounds):
        cprint(f"── Round {rnd+1}/{args.num_rounds} ──", "yellow")

        # ── 构造 batch ────────────────────────────────────
        if args.use_top_prior:
            # 用手工构造的从上方接近初始位姿
            iq_b, rpc_b, opc_b = make_top_down_q(
                hand, device, duck_pc, z_top, args.batch_size)
            cprint(f"   使用上方先验初始位姿，手掌Z={z_top-HOVER_HEIGHT:.4f}m", "magenta")
        else:
            # 原版：随机初始位姿
            iq_list, rpc_list, opc_list = [], [], []
            for _ in range(args.batch_size):
                iq  = hand.get_initial_q()
                rpc = hand.get_transformed_links_pc(iq)[:, :3]
                opc = duck_pc + torch.randn_like(duck_pc) * 0.002
                rn  = rpc.shape[0]
                if rn < args.num_points:
                    pad = torch.randint(0, rn, (args.num_points-rn,))
                    rpc = torch.cat([rpc, rpc[pad]], dim=0)
                else:
                    rpc = rpc[:args.num_points]
                iq_list.append(iq); rpc_list.append(rpc); opc_list.append(opc)
            iq_b   = torch.stack(iq_list).to(device)
            rpc_b  = torch.stack(rpc_list).to(device)
            opc_b  = torch.stack(opc_list).to(device)

        # ── 网络推理 + IK ─────────────────────────────────
        pq_batch, tlist = infer_batch(
            network, hand, iq_b, rpc_b, opc_b, args.batch_size, device)
        all_time.extend(tlist)

        # ── 上方抓取过滤 ──────────────────────────────────
        if not args.no_top_filter:
            pq_filtered, valid_idx = filter_top_grasp(pq_batch, z_top)
            # 打印每个样本的手掌位置供调试
            for ii, qi in enumerate(pq_batch.detach().cpu().numpy()):
                try:
                    rot   = R.from_rotvec(qi[3:6]).as_matrix()
                    lz    = rot @ np.array([0,0,1])
                    angle = np.degrees(np.arccos(np.clip(
                        np.dot(lz, [0,0,-1]), -1, 1)))
                    mark  = "✓" if ii in valid_idx else "✗"
                    cprint(f"   样本{ii:2d}: Z={qi[2]:.3f}m, "
                           f"朝下角={angle:.1f}°  {mark}", "white")
                except Exception:
                    pass
        else:
            pq_filtered = pq_batch
            valid_idx   = np.arange(args.batch_size)

        if len(pq_filtered) == 0:
            cprint("   所有姿态被过滤，跳过本轮", "red")
            total_num += args.batch_size
            continue

        saved_rpc0 = rpc_b[0:1].clone()

        # ── IsaacGym 首次验证 ─────────────────────────────
        cprint(f"   → IsaacGym 首次验证（{len(pq_filtered)}个姿态）...", "cyan")
        success, isaac_ret = validate_isaac(
            ROBOT_NAME, OBJECT_NAME, pq_filtered,
            gpu=args.gpu, debug_pc=debug_pc)

        # ── TRIGGERED 处理 ────────────────────────────────
        if isinstance(success, str) and success == "TRIGGERED":
            info = isaac_ret
            cprint(f"==> 触觉触发(Step:{info.get('step')})，启动精调...",
                   "magenta", attrs=["bold"])

            tp = info["tip_pos"]
            if isinstance(tp, dict):
                tv = torch.tensor([tp["x"], tp["y"], tp["z"]], device=device)
            elif hasattr(tp, "x"):
                tv = torch.tensor([float(tp.x), float(tp.y), float(tp.z)], device=device)
            else:
                tv = torch.as_tensor(tp, dtype=torch.float32, device=device)
                if tv.shape != (3,):
                    cprint("WARN: tip_pos 异常，跳过", "red")
                    total_num += len(pq_filtered); continue

            dist = torch.norm(debug_pc - tv, dim=-1)
            _, li = torch.topk(dist, k=min(256, debug_pc.shape[0]), largest=False)
            lpc   = debug_pc[li].unsqueeze(0)
            cprint(f"   局部点云{lpc.shape[1]}点，触碰@{tv.cpu().numpy().round(4)}", "magenta")

            print(f"   精调前 Q[:5]: {pq_filtered[0,:5].detach().cpu().numpy()}")
            refined_q, _ = run_local_refinement(
                network, hand, saved_rpc0, lpc,
                pq_filtered[0:1].clone(), device)
            print(f"   精调后 Q[:5]: {refined_q[0,:5].detach().cpu().numpy()}")

            cprint("   → IsaacGym 二次验证（关闭触觉中断）...", "cyan")
            s2, _ = validate_isaac(ROBOT_NAME, OBJECT_NAME, refined_q,
                                   gpu=args.gpu, debug_pc=debug_pc,
                                   is_refinement=True)
            if isinstance(s2, torch.Tensor) and s2[0].item():
                cprint("   精调: ✓ 成功", "green", attrs=["bold"]); success_num += 1
            else:
                cprint("   精调: ✗ 失败", "red")

            total_num += 1
            cprint(f"   SR: {success_num}/{total_num} "
                   f"({success_num/total_num*100:.1f}%)", "yellow")
            continue

        # ── 正常批次统计 ──────────────────────────────────
        succ_num = success.sum().item() if isinstance(success, torch.Tensor) else 0
        cprint(f"   Round {rnd+1} 成功: {succ_num}/{len(pq_filtered)}",
               "green" if succ_num > 0 else "red")
        success_num += succ_num
        total_num   += len(pq_filtered)

    # 汇总
    cprint("\n" + "="*50, "yellow")
    if total_num > 0:
        cprint(f"[Final] 成功率: {success_num}/{total_num} "
               f"({success_num/total_num*100:.1f}%)",
               "yellow", attrs=["bold"])
        if all_time:
            cprint(f"[Final] 平均IK时间: {np.mean(all_time)*1000:.1f}ms", "yellow")
    else:
        cprint("[Final] 未评估任何样本", "red")


if __name__ == "__main__":
    warnings.simplefilter(action="ignore", category=FutureWarning)
    torch.set_num_threads(8)
    main()