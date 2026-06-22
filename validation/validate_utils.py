import os
import sys
import subprocess
import torch
from termcolor import cprint

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT_DIR)


def validate_isaac(
    robot_name,
    object_name,
    q_batch,
    gpu: int = 0,
    debug_pc=None,
    is_refinement=False,
    retract_dist: float = 0.04
):
    """
    封装 Isaac Gym 子进程调用。

    参数
    ----
    robot_name    : str
    object_name   : str
    q_batch       : Tensor [B, DOF]  待验证位姿
    gpu           : int
    debug_pc      : Tensor | None    可视化点云（可选）
    is_refinement : bool
        True  → 二次精调验证，子进程关闭触觉中断，执行完整抓取+稳定性测试。
        False → 第一次验证，子进程开启触觉中断。

    返回
    ----
    success   : Tensor[bool] | str("TRIGGERED")
    isaac_ret : Tensor[q] | dict(trigger info)
    """
    os.makedirs(os.path.join(ROOT_DIR, 'tmp'), exist_ok=True)
    q_file_path  = os.path.join(ROOT_DIR, f'tmp/q_list_validate_{gpu}.pt')
    ret_file_path = os.path.join(ROOT_DIR, f'tmp/isaac_main_ret_{gpu}.pt')

    # 保存位姿（及可选点云）
    save_data = {'q_batch': q_batch.detach().cpu()}
    if debug_pc is not None:
        save_data['debug_pc'] = debug_pc.detach().cpu()
    torch.save(save_data, q_file_path)

    # 构建子进程命令
    args = [
        'python',
        os.path.join(ROOT_DIR, 'validation/isaac_main.py'),
        '--mode',        'validation',
        '--robot_name',  robot_name,
        '--object_name', object_name,
        '--batch_size',  str(q_batch.shape[0]),
        '--q_file',      q_file_path,
        '--gpu',         str(gpu),
        '--retract_dist', str(retract_dist),
    ]
    if is_refinement:
        args.append('--disable_trigger')
        cprint(">>> [Subprocess] 启动二次验证模式 (No-Trigger)", 'yellow')
    else:
        cprint(">>> [Subprocess] 启动首次验证模式 (With-Trigger)", 'cyan')

    # 执行子进程（不捕获输出，让日志实时打印到终端）
    ret = subprocess.run(args)

    if ret.returncode != 0:
        cprint(f"[错误] 子进程退出码: {ret.returncode}", 'red')

    # 读取结果文件
    if not os.path.exists(ret_file_path):
        raise FileNotFoundError(
            f"仿真结果文件未生成: {ret_file_path}\n"
            f"请检查 isaac_main.py 是否正常运行。"
        )

    save_data_ret = torch.load(ret_file_path, map_location='cpu')
    success  = save_data_ret['success']
    q_isaac  = save_data_ret['q_isaac']

    # 清理临时文件
    for p in [q_file_path, ret_file_path]:
        if os.path.exists(p):
            os.remove(p)

    return success, q_isaac