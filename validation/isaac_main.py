import os
import sys
import json
import argparse
import warnings
from termcolor import cprint

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT_DIR)

from validation.isaac_validator import IsaacValidator  # IsaacGym must be imported before PyTorch
from utils.hand_model import create_hand_model
from utils.rotation import q_rot6d_to_q_euler

import torch


def isaac_main(
    mode: str,
    robot_name: str,
    object_name: str,
    batch_size: int,
    q_batch: torch.Tensor = None,
    gpu: int = 0,
    use_gui: bool = False,
    retract_dist: float = 0.04,
    enable_trigger: bool = True
):
    """
    For filtering dataset and validating grasps.

    :param mode: str, 'filter' or 'validation'
    :param robot_name: str
    :param object_name: str
    :param batch_size: int, number of grasps in Isaac Gym simultaneously
    :param q_batch: torch.Tensor (validation only)
    :param gpu: int, specify the GPU device used by Isaac Gym
    :param use_gui: bool, whether to visualize Isaac Gym simulation process
    :return: success: (batch_size,), bool, whether each grasp is successful in Isaac Gym;
             q_isaac: (success_num, DOF), torch.float32, successful joint values after the grasp phase
    """
    if mode == 'filter' and batch_size == 0:  # special judge for num_per_object = 0 in dataset
        return 0, None
    if use_gui:  # for unknown reason otherwise will segmentation fault :(
        gpu = 0

    data_urdf_path = os.path.join(ROOT_DIR, 'data/data_urdf')
    urdf_assets_meta = json.load(open(os.path.join(data_urdf_path, 'robot/urdf_assets_meta.json')))
    robot_urdf_path = urdf_assets_meta['urdf_path'][robot_name]
    object_name_split = object_name.split('+') if object_name is not None else None
    object_urdf_path = f'{object_name_split[0]}/{object_name_split[1]}/{object_name_split[1]}.urdf'
    #object_urdf_path = f'{object_name_split[0]}/{object_name_split[1]}/coacd_decomposed_object_one_link.urdf'

    hand = create_hand_model(robot_name)
    joint_orders = hand.get_joint_orders()

    simulator = IsaacValidator(
        robot_name=robot_name, 
        joint_orders=joint_orders, 
        batch_size=batch_size,
        gpu=gpu, 
        is_filter=(mode == 'filter'),
        use_gui=use_gui
    )
    print("[Isaac] IsaacValidator is created.")

    simulator.set_asset(
        robot_path=os.path.join(data_urdf_path, 'robot'),
        robot_file=robot_urdf_path[21:],  # ignore 'data/data_urdf/robot/'
        object_path=os.path.join(data_urdf_path, 'object'),
        object_file=object_urdf_path
    )
    simulator.create_envs()
    print("[Isaac] IsaacValidator preparation is done.")

    if mode == 'filter':
        dataset_path = os.path.join(ROOT_DIR, f'data/CMapDataset/cmap_dataset.pt')
        metadata = torch.load(dataset_path)['metadata']
        q_batch = [m[1] for m in metadata if m[2] == object_name and m[3] == robot_name]
        q_batch = torch.stack(q_batch, dim=0).to(torch.device('cpu'))
    if q_batch.shape[-1] != len(joint_orders):
        q_batch = q_rot6d_to_q_euler(q_batch)

    # Paper-style dynamic grasp controller with retraction.
    # Retract backwards along the palm normal (local +Z in wrist frame): the
    # hand backs straight off the object and re-approaches along the same line.
    from utils.controller import controller as ctrl_fn
    from utils.rotation import euler_to_matrix

    RETRACT_DIST = retract_dist

    outer_q_list, approach_q_list, inner_q_list = [], [], []
    for i in range(q_batch.shape[0]):
        qp = q_batch[i].clone()

        rot_mat = euler_to_matrix(qp[3:6].unsqueeze(0))[0]
        palm_forward = rot_mat @ torch.tensor([0., 0., 1.])
        qp_ret = qp.clone()
        qp_ret[:3] = qp[:3] - palm_forward * RETRACT_DIST

        out_c, in_c = ctrl_fn(robot_name, qp_ret.unsqueeze(0))
        # q_outer: retracted wrist + open fingers (initial state)
        qo = qp_ret.clone()
        qo[6:] = out_c[0, 6:]
        # q_approach: original wrist + open fingers (Phase0 target — approach without closing)
        qa = qp.clone()
        qa[6:] = out_c[0, 6:]
        # q_inner: original wrist + close fingers (Phase1 target)
        qi = qp.clone()
        qi[6:] = in_c[0, 6:]
        outer_q_list.append(qo)
        approach_q_list.append(qa)
        inner_q_list.append(qi)

    outer_q = torch.stack(outer_q_list)
    approach_q = torch.stack(approach_q_list)
    inner_q = torch.stack(inner_q_list)

    simulator.set_actor_pose_dof_split(outer_q, inner_q, approach_q=approach_q)

    success, q_isaac = simulator.run_sim(enable_trigger=enable_trigger)
    simulator.destroy()

    return success, q_isaac


# for Python scripts subprocess call to avoid Isaac Gym GPU memory leak problem
if __name__ == '__main__':
    warnings.simplefilter(action='ignore', category=FutureWarning)
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, required=True)
    parser.add_argument('--robot_name', type=str, required=True)
    parser.add_argument('--object_name', type=str, required=True)
    parser.add_argument('--batch_size', type=int, required=True)
    parser.add_argument('--q_file', type=str)
    parser.add_argument('--gpu', default=0, type=int)
    parser.add_argument('--use_gui', action='store_true')
    parser.add_argument('--retract_dist', default=0.04, type=float)
    parser.add_argument('--disable_trigger', action='store_true')
    args = parser.parse_args()

    print(f'GPU: {args.gpu}')
    assert args.mode in ['filter', 'validation'], f"Unknown mode: {args.mode}!"
    q_data = torch.load(args.q_file, map_location=f'cpu') if args.q_file is not None else None
    if isinstance(q_data, dict):
        q_batch = q_data['q_batch']
    else:
        q_batch = q_data

    # Paper-style dynamic grasp controller is now inside isaac_main()
    # (computes q_outer/q_inner based on object COM, not hardcoded retraction)
    success, q_isaac = isaac_main(
        mode=args.mode,
        robot_name=args.robot_name,
        object_name=args.object_name,
        batch_size=args.batch_size,
        q_batch=q_batch,
        gpu=args.gpu,
        use_gui=args.use_gui,
        retract_dist=args.retract_dist,
        enable_trigger=(not args.disable_trigger)
    )

    if isinstance(success, str):  # 'TRIGGERED' — all failed due to hard contact
        success_num = 0
        success = torch.zeros(args.batch_size, dtype=torch.bool)
    else:
        success_num = success.sum().item()
    if args.mode == 'filter':
        print(f"<{args.robot_name}/{args.object_name}> before: {args.batch_size}, after: {success_num}")
        if success_num > 0:
            q_filtered = q_isaac[success]
            save_dir = str(os.path.join(ROOT_DIR, 'data/CMapDataset_filtered', args.robot_name))
            os.makedirs(save_dir, exist_ok=True)
            torch.save(q_filtered, os.path.join(save_dir, f'{args.object_name}_{success_num}.pt'))
    elif args.mode == 'validation':
        cprint(f"[{args.robot_name}/{args.object_name}] Result: {success_num}/{args.batch_size}", 'green')
        save_data = {
            'success': success,
            'q_isaac': q_isaac
        }
        os.makedirs(os.path.join(ROOT_DIR, 'tmp'), exist_ok=True)
        torch.save(save_data, os.path.join(ROOT_DIR, f'tmp/isaac_main_ret_{args.gpu}.pt'))


# from isaacgym import gymapi, gymtorch
# import os, sys, json, argparse
# import numpy as np
# import torch
# from termcolor import cprint

# ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# sys.path.append(ROOT_DIR)

# from validation.isaac_validator import IsaacValidator
# from utils.hand_model import create_hand_model
# from utils.controller import controller


# def retract_by_palm_center(q_batch, hand, retract_dist=0.02, object_center=None):
#     """
#     沿"手掌中心远离物体中心"方向退让固定距离。
#     这是粗退让，用于估算起始位置；精退让在仿真内完成。
#     """
#     q_ret = q_batch.clone().float()
#     obj_c = np.zeros(3) if object_center is None else \
#             np.array(object_center, dtype=np.float32).flatten()[:3]

#     for i in range(q_batch.shape[0]):
#         qi = q_batch[i:i+1]
#         try:
#             links_pc    = hand.get_transformed_links_pc(qi)
#             palm_center = links_pc[:, :3].mean(dim=0).cpu().numpy()
#         except Exception as e:
#             palm_center = q_batch[i, 0:3].numpy()
#             print("[Retract] WARN sample %d fallback: %s" % (i, str(e)[:50]))

#         direction = palm_center - obj_c
#         norm = np.linalg.norm(direction)
#         if norm < 1e-4:
#             print("[Retract] WARN sample %d skip (center==object)" % i)
#             continue
#         q_ret[i, 0:3] += torch.tensor(
#             direction / norm * retract_dist, dtype=torch.float32)

#     assert torch.allclose(q_ret[:, 3:], q_batch[:, 3:].float()), \
#         "BUG: q[3:] was modified!"
#     return q_ret


# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--robot_name',      type=str, required=True)
#     parser.add_argument('--object_name',     type=str, required=True)
#     parser.add_argument('--batch_size',      type=int, required=True)
#     parser.add_argument('--q_file',          type=str, required=True)
#     parser.add_argument('--gpu',             type=int, default=0)
#     parser.add_argument('--use_gui',         action='store_true')
#     parser.add_argument('--disable_trigger', action='store_true')
#     # 粗退让固定距离，默认 6cm（足够大，确保先脱离接触）
#     parser.add_argument('--retract_dist',    type=float, default=0.06,
#                         help='Initial retract distance in meters (default: 0.06)')
#     args = parser.parse_args()

#     q_data = torch.load(args.q_file, map_location='cpu')
#     if isinstance(q_data, dict):
#         q_batch  = q_data['q_batch']
#         debug_pc = q_data.get('debug_pc', None)
#     else:
#         q_batch  = q_data
#         debug_pc = None

#     data_urdf_path = os.path.join(ROOT_DIR, 'data/data_urdf')
#     meta = json.load(open(os.path.join(data_urdf_path, 'robot/urdf_assets_meta.json')))
#     robot_file  = meta['urdf_path'][args.robot_name][21:]
#     obj_split   = args.object_name.split('+')
#     object_file = "%s/%s/%s.urdf" % (obj_split[0], obj_split[1], obj_split[1])

#     hand = create_hand_model(args.robot_name)

#     # 估算物体中心
#     if debug_pc is not None and isinstance(debug_pc, torch.Tensor):
#         object_center = debug_pc[:, :3].mean(dim=0).numpy()
#     else:
#         object_center = np.zeros(3)
#     print("[Retract] object_center: %s" % np.round(object_center, 4))

#     q_start = retract_by_palm_center(
#         q_batch, hand,
#         retract_dist=args.retract_dist,
#         object_center=object_center
#     )

#     for i in range(min(3, q_batch.shape[0])):
#         orig_trans  = q_batch[i, 0:3].numpy()
#         start_trans = q_start[i, 0:3].numpy()
#         delta       = start_trans - orig_trans
#         print("[Retract] sample%d: %s -> %s (delta=%.4fm)" % (
#             i, np.round(orig_trans, 4),
#             np.round(start_trans, 4),
#             np.linalg.norm(delta)))

#     sim = IsaacValidator(
#         robot_name   = args.robot_name,
#         joint_orders = hand.get_joint_orders(),
#         batch_size   = args.batch_size,
#         gpu          = args.gpu,
#         use_gui      = args.use_gui,
#     )
#     sim.set_asset(
#         robot_path  = os.path.join(data_urdf_path, 'robot'),
#         robot_file  = robot_file,
#         object_path = os.path.join(data_urdf_path, 'object'),
#         object_file = object_file,
#     )
#     sim.create_envs()

#     outer_start, _       = controller(args.robot_name, q_start)
#     _,      inner_target = controller(args.robot_name, q_batch)

#     sim.set_actor_pose_dof_split(outer_start, inner_target)

#     res = sim.run_sim(
#         enable_trigger = not args.disable_trigger,
#         target_q       = q_batch
#     )
#     sim.destroy()

#     os.makedirs(os.path.join(ROOT_DIR, 'tmp'), exist_ok=True)
#     ret_path = os.path.join(ROOT_DIR, 'tmp/isaac_main_ret_%d.pt' % args.gpu)
#     if isinstance(res, tuple) and isinstance(res[0], str) and res[0] == "TRIGGERED":
#         torch.save({'success': "TRIGGERED", 'q_isaac': res[1]}, ret_path)
#         cprint("[Isaac] TRIGGERED", 'magenta')
#     else:
#         torch.save({'success': res[0], 'q_isaac': res[1]}, ret_path)
#         n = res[0].sum().item() if isinstance(res[0], torch.Tensor) else 0
#         cprint("[Isaac] %d/%d success" % (n, args.batch_size),
#                'green' if n > 0 else 'red')


# if __name__ == '__main__':
#     main()


# from isaacgym import gymapi, gymtorch
# import os, sys, json, argparse
# import numpy as np
# import torch
# from termcolor import cprint
# from scipy.spatial.transform import Rotation as R  # [新增] 用于精确计算法向量

# ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# sys.path.append(ROOT_DIR)

# from validation.isaac_validator import IsaacValidator
# from utils.hand_model import create_hand_model
# from utils.controller import controller


# def retract_by_palm_center(q_batch, hand, retract_dist=0.15, approach_axis=[0, 0, 1]):
#     """
#     [重构]: 沿"手掌法向量"方向反向退让。
#     不再依赖物体中心，而是直接根据当前手部的位姿(姿态矩阵)，计算掌心正对物体的方向。
    
#     参数:
#     - approach_axis: 灵巧手在局部坐标系下，掌心正前方（即伸向物体的方向）的轴。
#                      Wujihand/ShadowHand 通常是 [0, 0, 1] (Z轴) 或 [0, 1, 0] (Y轴)。
#                      如果退让方向变成了侧滑，请在这里尝试切换轴。
#     """
#     q_ret = q_batch.clone().float()
    
#     # 提取 Base 的旋转参数 (通常 q_batch 的 3:6 维度是轴角 Axis-Angle 或 Euler)
#     rot_params = q_batch[:, 3:6].numpy()
    
#     try:
#         # 假设网络输出的旋转是旋转向量 (Axis-Angle)，这是 DRO-Grasp 等大多数库的默认设置。
#         # 如果你的代码是用 Euler 欧拉角 (roll, pitch, yaw)，请改成: 
#         # rot_matrices = R.from_euler('xyz', rot_params).as_matrix()
#         rot_matrices = R.from_rotvec(rot_params).as_matrix() # shape: [B, 3, 3]
#     except Exception as e:
#         print(f"[Retract] WARN: Rotation parsing failed, fallback Error: {e}")
#         return q_batch # 如果解析失败，原样返回，避免崩溃

#     local_forward = np.array(approach_axis, dtype=np.float32)

#     for i in range(q_batch.shape[0]):
#         # 1. 计算当前手掌的全局朝向 (法向量)
#         # 将局部的正前方向量乘上当前手部的旋转矩阵，得到世界坐标系下的真正朝向
#         global_forward = rot_matrices[i] @ local_forward
#         global_forward = global_forward / (np.linalg.norm(global_forward) + 1e-6)

#         # 2. 沿法向量反向退让 (减去 global_forward)
#         orig_trans = q_batch[i, 0:3].numpy()
#         new_trans = orig_trans - (global_forward * retract_dist)
#         q_ret[i, 0:3] = torch.tensor(new_trans, dtype=torch.float32)

#     # 确保只修改了平移的 XYZ，没动旋转和关节角
#     assert torch.allclose(q_ret[:, 3:], q_batch[:, 3:].float()), "BUG: q[3:] was modified!"
    
#     return q_ret


# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--robot_name',      type=str, required=True)
#     parser.add_argument('--object_name',     type=str, required=True)
#     parser.add_argument('--batch_size',      type=int, required=True)
#     parser.add_argument('--q_file',          type=str, required=True)
#     parser.add_argument('--gpu',             type=int, default=0)
#     parser.add_argument('--use_gui',         action='store_true')
#     parser.add_argument('--disable_trigger', action='store_true')
#     # [修改] 粗退让固定距离，默认 8cm，确保彻底脱离物理干涉 (彻底解决 Step 0 2300N 爆炸问题)
#     parser.add_argument('--retract_dist',    type=float, default=0.08,
#                         help='Initial retract distance in meters (default: 0.08)')
#     args = parser.parse_args()

#     q_data = torch.load(args.q_file, map_location='cpu')
#     if isinstance(q_data, dict):
#         q_batch  = q_data['q_batch']
#         debug_pc = q_data.get('debug_pc', None)
#     else:
#         q_batch  = q_data
#         debug_pc = None

#     data_urdf_path = os.path.join(ROOT_DIR, 'data/data_urdf')
#     meta = json.load(open(os.path.join(data_urdf_path, 'robot/urdf_assets_meta.json')))
#     robot_file  = meta['urdf_path'][args.robot_name][21:]
#     obj_split   = args.object_name.split('+')
#     object_file = "%s/%s/%s.urdf" % (obj_split[0], obj_split[1], obj_split[1])

#     hand = create_hand_model(args.robot_name)

#     # 依然可以计算物体中心用于 Debug 打印，但退让逻辑不再强依赖它
#     if debug_pc is not None and isinstance(debug_pc, torch.Tensor):
#         object_center = debug_pc[:, :3].mean(dim=0).numpy()
#     else:
#         object_center = np.zeros(3)
#     print("[Retract] object_center: %s" % np.round(object_center, 4))

#     # 执行法向量反向退让
#     q_start = retract_by_palm_center(
#         q_batch, hand,
#         retract_dist=args.retract_dist
#     )

#     for i in range(min(3, q_batch.shape[0])):
#         orig_trans  = q_batch[i, 0:3].numpy()
#         start_trans = q_start[i, 0:3].numpy()
#         delta       = start_trans - orig_trans
#         print("[Retract] sample%d: %s -> %s (delta=%.4fm)" % (
#             i, np.round(orig_trans, 4),
#             np.round(start_trans, 4),
#             np.linalg.norm(delta)))

#     sim = IsaacValidator(
#         robot_name   = args.robot_name,
#         joint_orders = hand.get_joint_orders(),
#         batch_size   = args.batch_size,
#         gpu          = args.gpu,
#         use_gui      = args.use_gui,
#     )
#     sim.set_asset(
#         robot_path  = os.path.join(data_urdf_path, 'robot'),
#         robot_file  = robot_file,
#         object_path = os.path.join(data_urdf_path, 'object'),
#         object_file = object_file,
#     )
#     sim.create_envs()

#     outer_start, _       = controller(args.robot_name, q_start)
#     _,      inner_target = controller(args.robot_name, q_batch)

#     sim.set_actor_pose_dof_split(outer_start, inner_target)

#     res = sim.run_sim(
#         enable_trigger = not args.disable_trigger,
#         target_q       = q_batch
#     )
#     sim.destroy()

#     os.makedirs(os.path.join(ROOT_DIR, 'tmp'), exist_ok=True)
#     ret_path = os.path.join(ROOT_DIR, 'tmp/isaac_main_ret_%d.pt' % args.gpu)
#     if isinstance(res, tuple) and isinstance(res[0], str) and res[0] == "TRIGGERED":
#         torch.save({'success': "TRIGGERED", 'q_isaac': res[1]}, ret_path)
#         cprint("[Isaac] TRIGGERED", 'magenta')
#     else:
#         torch.save({'success': res[0], 'q_isaac': res[1]}, ret_path)
#         n = res[0].sum().item() if isinstance(res[0], torch.Tensor) else 0
#         cprint("[Isaac] %d/%d success" % (n, args.batch_size),
#                'green' if n > 0 else 'red')

# if __name__ == '__main__':
#     main()