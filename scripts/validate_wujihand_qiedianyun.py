<<<<<<< HEAD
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
=======
import os
import sys
import time
import warnings
import numpy as np
from tqdm import tqdm
from termcolor import cprint
from types import SimpleNamespace
import torch

# 添加项目根目录到路径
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
# 确保你有这个权重文件
ckpt_name = 'model_shadowhand'  # 可选: ‘model_3robots‘, 'model_3robots_partial', 'model_allegro', 'model_barrett', 'model_shadowhand'
batch_size = 10  # 如果显存不够可以调小
# =================


def get_partial_point_cloud(pc, ratio=0.5):
    """
    参考论文附录 C 的方法裁剪点云 [cite: 399-403]
    pc: [N, 3] 形状的张量或数组
    """
    # 1. 随机采样一个方向向量
    direction = torch.randn(3).to(pc.device)
    direction = direction / torch.norm(direction)
    
    # 2. 计算点云在方向上的投影
    # pc: [N, 3], direction: [3] -> projections: [N]
    projections = torch.matmul(pc, direction)
    
    # 3. 按照比例保留投影值较大的点 (模拟可见部分)
    num_points = pc.shape[0]
    num_keep = int(num_points * (1 - ratio))
    _, indices = torch.topk(projections, k=num_keep)
    
    partial_pc = pc[indices]
    
    # 4. 为了保持网络输入尺寸一致 (N=512)，通常需要重新采样
    # 这里可以使用随机重复采样或插值
    resample_indices = torch.randint(0, num_keep, (num_points,))
    return partial_pc[resample_indices]


def main():
    # 1. 创建并加载网络
    cprint(f"=> Loading network checkpoint: {ckpt_name}...", 'cyan')
    network = create_network(
        SimpleNamespace(**{
            'emb_dim': 512,
            'latent_dim': 64,
            'pretrain': None,
            'center_pc': True,
            'block_computing': True
        }),
        mode='validate'
    ).to(device)
    
    ckpt_path = f"ckpt/model/{ckpt_name}.pth"
    if not os.path.exists(ckpt_path):
        cprint(f"Error: Checkpoint not found at {ckpt_path}", 'red')
        return

    network.load_state_dict(torch.load(ckpt_path, map_location=device))
    network.eval()

    # 2. 准备数据加载器 (只包含原始的3个机器人)
    cprint("=> Creating dataloader for [barrett, allegro, shadowhand]...", 'cyan')
    dataloader = create_dataloader(
        SimpleNamespace(**{
            'batch_size': batch_size,
            'robot_names': ['wujihand'], #['barrett', 'allegro', 'shadowhand'], # 这里不包含 omnihand，因为我们测试的是旧模型
            'debug_object_names': ['contactdb+apple'],
            'object_pc_type': 'random' if ckpt_name != 'model_3robots_partial' else 'partial',
            'num_workers': 8 # 可以根据你的CPU核心数调整
        }),
        is_train=False
    )

    global_robot_name = None
    hand = None
    all_success_q = []
    time_list = []
    success_num = 0
    total_num = 0

    cprint("=> Start validating...", 'cyan')
    
    for i, data in enumerate(dataloader):
        robot_name = data['robot_name'] # 当前 batch 是哪个机器人
        object_name = data['object_name']

        # 如果换机器人了，打印上一个机器人的统计结果
        if robot_name != global_robot_name:
            if global_robot_name is not None:
                # 统计逻辑
                if len(all_success_q) > 0:
                    all_success_q_tensor = torch.cat(all_success_q, dim=0)
                    diversity_std = torch.std(all_success_q_tensor, dim=0).mean()
                else:
                    diversity_std = 0.0
                    
                times = np.array(time_list)
                time_mean = np.mean(times) if len(times) > 0 else 0
                time_std = np.std(times) if len(times) > 0 else 0

                success_rate = success_num / total_num * 100 if total_num > 0 else 0
                cprint(f"\n[{global_robot_name} Summary]", 'magenta', attrs=['bold'])
                cprint(f"Success Rate: {success_num}/{total_num} ({success_rate:.2f}%)", 'yellow')
                cprint(f"Diversity Std: {diversity_std:.3f}", 'cyan')
                cprint(f"Optimization Time: {time_mean:.2f} ± {time_std:.2f} s", 'blue')

                # 重置计数器
                all_success_q = []
                time_list = []
                success_num = 0
                total_num = 0
            
            # 初始化新机器人的模型
            hand = create_hand_model(robot_name, device)
            global_robot_name = robot_name

        # === 核心推理循环 ===
        predict_q_list = []
        # 使用 tqdm 显示进度
        for data_idx in tqdm(range(batch_size), desc=f"{robot_name}/{object_name}", leave=False):
            initial_q = data['initial_q'][data_idx: data_idx + 1].to(device)
            robot_pc = data['robot_pc'][data_idx: data_idx + 1].to(device)
            full_object_pc = data['object_pc'][data_idx: data_idx + 1].to(device)


            # === 执行裁剪逻辑 ===
            # 模拟真实场景：裁剪掉 50% 的点云 [cite: 293]
            object_pc = get_partial_point_cloud(full_object_pc.squeeze(0)).unsqueeze(0)

            
            # A. 网络预测
            with torch.no_grad():
                dro = network(robot_pc, object_pc)['dro'].detach()

            # B. 多边定位 & 姿态计算
            mlat_pc = multilateration(dro, object_pc)
            transform, _ = compute_link_pose(hand.links_pc, mlat_pc, is_train=False)
            optim_transform = process_transform(hand.pk_chain, transform)

            # C. 逆运动学优化 (Optimization)
            layer = create_problem(hand.pk_chain, optim_transform.keys())
            start_time = time.time()
            predict_q = optimization(hand.pk_chain, layer, initial_q, optim_transform)
            print(f"Predict Q: {predict_q}")
            end_time = time.time()
            time_list.append(end_time - start_time)

            predict_q_list.append(predict_q)

        predict_q_batch = torch.cat(predict_q_list, dim=0)
        
        # D. Isaac Gym 仿真验证
        # 这一步会调用 Isaac Gym，可能会比较慢，且需要图形界面或 Headless 设置正确
        success, isaac_q = validate_isaac(robot_name, object_name, predict_q_batch, gpu=gpu)
        
        succ_num = success.sum().item() if success is not None else 0
        if success is not None:
            success_q = predict_q_batch[success]
            all_success_q.append(success_q)

        # 实时打印当前 batch 结果
        cprint(f"  Result: {succ_num}/{batch_size} ({succ_num / batch_size * 100:.0f}%)", 'green' if succ_num > 0 else 'red')
        success_num += succ_num
        total_num += batch_size

    # === 打印最后一个机器人的结果 ===
    if global_robot_name is not None:
        if len(all_success_q) > 0:
            all_success_q_tensor = torch.cat(all_success_q, dim=0)
            diversity_std = torch.std(all_success_q_tensor, dim=0).mean()
        else:
            diversity_std = 0.0
        
        times = np.array(time_list)
        time_mean = np.mean(times) if len(times) > 0 else 0
        time_std = np.std(times) if len(times) > 0 else 0

        success_rate = success_num / total_num * 100 if total_num > 0 else 0
        cprint(f"\n[{global_robot_name} Summary]", 'magenta', attrs=['bold'])
        cprint(f"Success Rate: {success_num}/{total_num} ({success_rate:.2f}%)", 'yellow')
        cprint(f"Diversity Std: {diversity_std:.3f}", 'cyan')
        cprint(f"Optimization Time: {time_mean:.2f} ± {time_std:.2f} s", 'blue')


if __name__ == "__main__":
    warnings.simplefilter(action='ignore', category=FutureWarning)
    torch.set_num_threads(8)
    main()
>>>>>>> 9b6842d04ed87d891af50639fd7c9f9215b556bf
