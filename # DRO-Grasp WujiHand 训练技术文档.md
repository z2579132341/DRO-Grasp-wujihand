# DRO-Grasp WujiHand 训练技术文档

**文档版本**: v1.0  
**最后更新**: 2026-06-04  
**作者**: WujiHand 机器人抓取项目组  
**状态**: 训练进行中（v5 Job 1253941）

---

## 目录

1. [项目背景](#1-项目背景)
2. [技术架构](#2-技术架构)
3. [数据管线](#3-数据管线)
4. [训练版本历史](#4-训练版本历史)
5. [Bug 清单与修复记录](#5-bug-清单与修复记录)
6. [关键代码修改说明](#6-关键代码修改说明)
7. [当前进度](#7-当前进度)
8. [环境配置](#8-环境配置)
9. [进一步优化方向](#9-进一步优化方向)
10. [附录：文件结构](#10-附录文件结构)

---

## 1. 项目背景

### 1.1 论文概述

本项目基于论文 **D(R,O) Grasp: A Unified Representation of Robot and Object Interaction for Cross-Embodiment Dexterous Grasping**（arXiv:2410.01702v4，2025年3月）。

论文提出了一种新的抓取表示方法 D(R,O)——一个编码机器手抓取姿态与物体之间点对点距离的矩阵。该方法的核心优势：

- **跨机器手泛化**：一个模型支持多种机器手（Barrett、Allegro、ShadowHand 等）
- **推理速度快**：小于 1 秒生成一个抓取姿态（对比 DFC 的 >1800 秒）
- **论文验证结果**：三种机器手平均成功率 87.53%，真实机器人实验 89%

### 1.2 本项目目标

将论文方法适配到 **WujiHand**（五指机械手，20个关节），使其能够：

1. 对任意物体生成稳定的抓取姿态
2. 通过 Isaac Gym 仿真验证成功率
3. 最终部署到真实硬件

### 1.3 与论文的主要区别

|
 对比项 
|
 论文 
|
 本项目 
|
|
--------
|
------
|
--------
|
|
 机器手 
|
 Barrett / Allegro / ShadowHand 
|
 WujiHand（新增） 
|
|
 训练数据 
|
 CMapDataset（24,764 抓取） 
|
 自行生成 DFC 数据 
|
|
 数据生成方法 
|
 DFC 优化 + Isaac Gym 过滤 
|
 DFC 生成 → 能量过滤 → Isaac Gym 过滤 
|
|
 验证数据集 
|
 CMapDataset 预置测试集 
|
 自定义 47 物体 split 
|

---

## 2. 技术架构

### 2.1 模型结构

```
输入：物体点云 (512点) + 机器手开手点云 (512点)
         ↓
    配置不变预训练编码器 (Static Graph CNN / DGCNN-based)
         ↓
    CVAE 预测 D(R,O) 矩阵 (512×512)
         ↓
    多边定位 (Multilateration) 重建手部点云
         ↓
    SVD 估计每个连杆的 6D 姿态
         ↓
    CVXPY 关节值优化
         ↓
输出：关节配置 q (26维，包含6个腕部自由度)
```

### 2.2 训练分两阶段

**Stage 1 — 配置不变预训练（Pretraining）**

用对比学习训练机器手编码器，使同一连杆在不同关节配置下的特征向量保持一致。损失函数为加权 InfoNCE。

**Stage 2 — D(R,O) 预测训练**

冻结预训练编码器，训练 CVAE 预测点对点距离矩阵。损失函数包含四项：
- D(R,O) L1 损失
- 连杆 6D 姿态损失
- 穿透惩罚（SDF）
- CVAE KL 散度

### 2.3 Isaac Gym 验证流程

论文使用动态验证（两阶段）：

**Phase 0 — 动态闭合阶段（100步，约1秒）**

- 将手部关节设为 `q_outer`（张开状态），目标设为 `q_inner`（闭合状态）
- 仿真器驱动手指主动向物体闭合
- 监控接触力，等待稳定

**Phase 1 — 接触验证**

- 确认手指有足够接触力（>阈值）
- 记录物体初始位置

**Phase 3 — 扰动测试**

- 沿六个正交方向依次施力 `F = 0.5 m/s² × m_object`
- 判定标准（严格模式）：位移 < 5cm 且保持接触

---

## 3. 数据管线

### 3.1 完整数据流程

```
原始物体网格 (.stl)
        ↓
DFC 优化（每物体生成 N 个抓取）
每个样本约 40秒（含 HandModel 重建）
        ↓
能量过滤（DFC energy < 阈值）
通过率约 82%（395/480）
        ↓
Isaac Gym 动态过滤
通过率约 37%（177/480）
        ↓
训练数据集（写入 CMapDataset_filtered/cmap_dataset.pt）
```

### 3.2 数据格式说明

**DFC 原始数据**（`all_grasps_id_v2.pt`）：

```python
# List of dicts
{
    'object_name': str,      # e.g., 'contactdb+alarm_clock'
    'sample_idx': int,
    'q_best': Tensor[1, 29], # DFC格式：[tx, ty, tz, rot6d(6), joints(20)]
    'energy': float
}
```

**训练数据**（`cmap_dataset.pt`）：

```python
# Dict with metadata list
{
    'metadata': [
        (
            Tensor[26],  # DRO格式：[tx, ty, tz, euler(3), joints(20)]
            str,         # object_name
            str          # robot_name = 'wujihand'
        ),
        ...
    ]
}
```

**DFC → DRO 格式转换**（`convert_dfc_to_dro`）：

```python
# DFC: [tx, ty, tz, rot6d(6), joints(20)] = 29维
# DRO: [tx, ty, tz, euler(3), joints(20)] = 26维
def convert_dfc_to_dro(dfc_q):
    tx, ty, tz = dfc_q[0], dfc_q[1], dfc_q[2]
    rot6d = dfc_q[3:9]
    joints = dfc_q[9:]
    euler = rot6d_to_euler(rot6d.unsqueeze(0)).squeeze(0)
    return torch.cat([tx, ty, tz, euler, joints])
```

### 3.3 Split 划分

论文协议：48 train / 10 test（OOD 测试）

本项目（47个物体）：37 train / 10 test

**10个测试物体（固定，不参与训练）**：

```
contactdb+banana          contactdb+binoculars
contactdb+hammer          contactdb+mouse
contactdb+stanford_bunny  ycb+cracker_box
ycb+mustard_bottle        ycb+power_drill
ycb+rubiks_cube           ycb+toy_airplane
```

Split 文件：`data/CMapDataset_filtered/split_train_validate_objects.json`

---

## 4. 训练版本历史

### v1 — 92 个 OOD 抓取

|
 项目 
|
 详情 
|
|
------
|
------
|
|
 训练数据 
|
 10个测试物体 × ~9样本 = 92 抓取 
|
|
 训练时长 
|
 200 epoch，59分钟，A100 
|
|
 Loss 
|
 0.049 → 0.012 
|
|
 Isaac Gym 验证 
|
**
0/8（完全失败）
**
|

**失败原因**：

1. Isaac Gym 环境从未成功运行（wandb protobuf 冲突）
2. pretrain 路径拼接错误导致预训练权重加载失败
3. `num_workers=6` 多进程死锁
4. split 文件缺失物体导致 DataLoader 为空

**修复**：逐个安装依赖、`WANDB_MODE=offline`、`num_workers=0`、修正 split

---

### v2 — 214 个抓取（92 OOD + 122 ID）

|
 项目 
|
 详情 
|
|
------
|
------
|
|
 训练数据 
|
 56物体、214抓取 
|
|
 训练时长 
|
 200 epoch，2小时23分 
|
|
 Loss 
|
 0.053 → 0.011 
|
|
 Isaac Gym 验证 
|
**
5%（2/40）
**
|

**失败原因**：

1. 9个测试物体不在 split 中，训练时被过滤（关键 bug）
2. 手腕 retraction 硬编码 5cm：苹果穿透、棒球够不着

**修复**：修正 split 为 48 train / 10 test 论文协议；retraction 调为 10cm

---

### v3 — 149 个抓取

|
 项目 
|
 详情 
|
|
------
|
------
|
|
 训练数据 
|
 48训练物体、149抓取（122未过滤 + 27过滤） 
|
|
 训练时长 
|
 200 epoch，1小时37分 
|
|
 Loss 
|
 0.061 → 0.020 
|
|
 Isaac Gym 验证 
|
**
7.5%（3/40）
**
|

**失败原因**：

1. 过滤后仅27个抓取覆盖10个物体，38/48物体零过滤数据
2. 每物体只生成3个 DFC 样本，19% 通过率导致大部分物体无数据
3. 与论文差距：论文每手 5000+ 个 Isaac Gym 过滤抓取，差距约 200 倍

---

### v4 — 636 个抓取（中途取消）

|
 项目 
|
 详情 
|
|
------
|
------
|
|
 数据来源 
|
 新生成 480 个 DFC，395 通过能量过滤，加上旧数据共 636 
|
|
 取消原因 
|
 数据未经 Isaac Gym 过滤，质量无保证；且训练配置指向了错误的数据集 
|

---

### v5 — 177 个 Isaac Gym 过滤抓取（当前）

|
 项目 
|
 详情 
|
|
------
|
------
|
|
 训练数据 
|
 177 个通过 Isaac Gym 动态验证的 wujihand 抓取 
|
|
 物体覆盖 
|
 47 个物体（37 train / 10 test） 
|
|
 Slurm Job 
|
 1253941，集群节点 paraai-n32-h-01-agent-8 
|
|
 状态 
|
**
训练中
**
|

---

## 5. Bug 清单与修复记录

### Bug #1：wandb protobuf 冲突

**现象**：训练启动时报 protobuf 版本错误，wandb 初始化失败导致训练崩溃。

**根因**：wandb 版本与环境中的 protobuf 版本不兼容。

**修复**：

```bash
export WANDB_MODE=offline
```

写入 slurm 脚本，所有版本均沿用此设置。

---

### Bug #2：pretrain 路径拼接错误

**现象**：Stage 2 训练时预训练编码器权重加载失败，模型从随机初始化开始训练。

**根因**：`pretrain_path` 配置中路径拼接逻辑错误，生成了不存在的路径。

**修复**：在 `configs/` 中显式指定预训练权重的绝对路径。

---

### Bug #3：num_workers 多进程死锁

**现象**：DataLoader 启动后程序挂起，无任何输出。

**根因**：Isaac Gym 与 PyTorch 多进程 DataLoader 存在冲突（共享内存竞争）。

**修复**：

```python
# configs/dataset/cmap_dataset.yaml
num_workers: 0
```

---

### Bug #4：split 文件中缺少物体（最关键 bug）

**现象**：v1/v2 中训练数据实际为空或极少，验证率接近 0。

**根因**：`split_train_validate_objects.json` 中的物体名称与实际数据文件中的 `object_name` 字段不匹配（格式为 `dataset+object_name`），导致 `CMapDataset` 过滤后返回空列表。

**修复**：

```python
# 确认数据中的实际格式
data[0]['object_name']  # → 'contactdb+alarm_clock'

# split.json 中使用相同格式
{
    "train": ["contactdb+alarm_clock", "ycb+cracker_box", ...],
    "validate": ["contactdb+banana", ...]
}
```

---

### Bug #5：手腕 retraction 硬编码方向错误（最复杂 bug）

**现象**：Isaac Gym 过滤时 `First contact @ Step 0`（初始位置就穿透），大量抓取被淘汰。

**根因演化**：经过多次排查，发现这个 bug 有三层：

**第一层（v2）**：硬编码 5cm 对不同大小物体不适用。

**第二层（修复过程中）**：将 `approach_dir` 硬编码为 `[1, 0, 0]`，对所有抓取用同一个方向后退，完全错误。

```python
# 错误代码
approach_dir = torch.tensor([1., 0., 0.])  # 对所有物体和姿态用同一方向
qo[:3] = -approach_dir * retract  # 从原点出发，丢弃了DFC预测的位置
```

**第三层（最终根因）**：论文根本不用固定方向后退，而是通过 `controller` 函数动态计算 `q_outer`（张开手型）和 `q_inner`（闭合手型），依赖仿真器的动态闭合过程自然解决穿透问题。

**最终修复**：

```python
# 正确代码 — 移除腕部位移，完全依赖手指张开
for k in range(q_batch.shape[0]):
    qp = q_batch[k].clone()
    out_c, in_c = ctrl_fn(robot_name, qp.unsqueeze(0))
    # q_outer: 腕部保持DFC原位，只张开手指
    qo = qp.clone()
    qo[6:] = out_c[0, 6:]
    # q_inner: 腕部保持DFC原位，闭合手指
    qi = qp.clone()
    qi[6:] = in_c[0, 6:]
```

---

### Bug #6：Isaac Gym 过滤脚本内存泄漏（OOM）

**现象**：过滤脚本跑到约 200/480 批次时被系统 OOM killer 杀死，结果全部丢失。

**根因**：每个 batch 创建新的 `IsaacValidator` 实例，`destroy()` 后 GPU 显存未完全释放，残留显存随批次累积。这是 Isaac Gym Python binding 的已知问题。

**修复**：分块（chunk）运行，每 50 个抓取独立启动一个进程，完成后保存中间结果：

```bash
# 分块跑，chunk_N.pt 独立保存
python scripts/filter_dfc_grasps.py \
    --input all_grasps_id_v2.pt \
    --output chunks/chunk_0.pt \
    --start_idx 0 --end_idx 50 \
    --batch_size 4 --gpu 0
```

为此在 `filter_dfc_grasps.py` 中新增了 `--start_idx` 和 `--end_idx` 参数：

```python
parser.add_argument("--start_idx", type=int, default=0)
parser.add_argument("--end_idx", type=int, default=-1)
# ...
end = args.end_idx if args.end_idx != -1 else len(data)
data = data[args.start_idx:end]
```

---

### Bug #7：wujihand.pt 与 CMapDataset 不对应

**现象**：修改了 `data/MultiDex_filtered/wujihand/wujihand.pt` 并同步到集群，但训练完全没有用到这个文件。

**根因**：`CMapDataset.py` 读取的是 `data/CMapDataset_filtered/cmap_dataset.pt`，而不是 `MultiDex_filtered/wujihand/wujihand.pt`。前者包含的是 barrett/allegro/shadowhand 的数据，完全没有 wujihand。

**修复**：将过滤后的 177 条 wujihand 数据直接写入 `CMapDataset_filtered/cmap_dataset.pt`，同时更新 `split_train_validate_objects.json`，并同步到集群：

```python
torch.save({'metadata': new_items}, 'data/CMapDataset_filtered/cmap_dataset.pt')
```

```bash
rsync -avz data/CMapDataset_filtered/cmap_dataset.pt \
  blsc:~/DRO-Grasp/data/CMapDataset_filtered/cmap_dataset.pt

rsync -avz data/CMapDataset_filtered/split_train_validate_objects.json \
  blsc:~/DRO-Grasp/data/CMapDataset_filtered/split_train_validate_objects.json
```

---

### Bug #8：v5 提交时使用了 v3 的 slurm 脚本，输出目录冲突

**现象**：v5 Job 提交后 16 分钟仍未输出任何训练日志，进程卡住。

**根因**：误用 `run_stage2_v3.sh` 提交，该脚本输出目录硬编码为 `wujihand_stage2_v3`，而该目录已有完整的 200 epoch checkpoint（Jun 3），训练检查已有文件时卡死。

**修复**：创建专用的 `run_stage2_v5.sh`：

```bash
ssh blsc "sed 's/v3/v5/g; s/241 grasps.*/50177 grasps, 177 new filtered/' \
  ~/run_stage2_v3.sh > ~/run_stage2_v5.sh && chmod +x ~/run_stage2_v5.sh"
```

---

## 6. 关键代码修改说明

### 6.1 filter_dfc_grasps.py 完整修改历史

**文件路径**：`scripts/filter_dfc_grasps.py`

**修改 1：新增分片参数**

```python
# 在 argparse 中新增
parser.add_argument("--start_idx", type=int, default=0)
parser.add_argument("--end_idx", type=int, default=-1)

# 在数据加载后新增
end = args.end_idx if args.end_idx != -1 else len(data)
data = data[args.start_idx:end]
```

**修改 2：Grasp Controller 实现（最终版本）**

```python
# Paper-style dynamic grasp controller
from utils.controller import controller as ctrl_fn
outer_list, inner_list = [], []
for k in range(q_batch.shape[0]):
    qp = q_batch[k].clone()
    out_c, in_c = ctrl_fn(robot_name, qp.unsqueeze(0))
    # q_outer: 腕部保持DFC原位，只张开手指（依赖仿真动态闭合）
    qo = qp.clone()
    qo[6:] = out_c[0, 6:]
    # q_inner: 腕部保持DFC原位，闭合手指
    qi = qp.clone()
    qi[6:] = in_c[0, 6:]
    outer_list.append(qo)
    inner_list.append(qi)
```

### 6.2 isaac_main.py 对应修改

**文件路径**：`validation/isaac_main.py`

```python
# 修改前（错误）
retract_dist = max(0.10, wrist_dist + 0.05)
q_outer[:3] = -approach_dir * retract_dist  # 从原点出发，完全错误

# 修改后（正确）
q_outer[:3] = q_pred[:3] - approach_dir * 0.05  # 从预测位置出发
# 最终版本：不做腕部移动，完全依赖 controller
q_outer[6:] = outer_fingers[6:]
```

### 6.3 数据集配置修改

**文件路径**：`configs/dataset/cmap_dataset.yaml`

```yaml
robot_names:
  - 'wujihand'        # 只训练 wujihand，移除其他机器手
debug_object_names: null
batch_size: 3
num_workers: 0        # 必须为0，避免多进程死锁
object_pc_type: 'random'
```

---

## 7. 当前进度

### 7.1 状态总览

|
 组件 
|
 状态 
|
 备注 
|
|
------
|
------
|
------
|
|
 DFC 数据生成 
|
 ✅ 完成 
|
 480 个样本，47 物体 
|
|
 能量过滤 
|
 ✅ 完成 
|
 395/480 通过（82%） 
|
|
 Isaac Gym 动态过滤 
|
 ✅ 完成 
|
 177/480 通过（37%） 
|
|
 分块过滤脚本 
|
 ✅ 修复并验证 
|
 解决 OOM 问题 
|
|
 Grasp Controller 
|
 ✅ 修复 
|
 对齐论文动态闭合方案 
|
|
 数据集同步至集群 
|
 ✅ 完成 
|
 cmap_dataset.pt + split.json 
|
|
 v5 训练 
|
 🔄 进行中 
|
 Job 1253941，集群节点 paraai-n32-h-01-agent-8 
|
|
 v5 验证 
|
 ⏳ 待完成 
|
 训练完成后用新控制器验证 10 个测试物体 
|

### 7.2 监控训练进度

```bash
# 实时日志
ssh blsc "tail -f ~/logs/stage2_v5_1253941.out"

# 查看 job 状态
ssh blsc "sacct -j 1253941 --format=State,Elapsed,NodeList -n"

# 训练完成后查看 checkpoint
ssh blsc "ls -lh ~/DRO-Grasp/output/wujihand_stage2_v5/state_dict/"
```

### 7.3 v5 预期结果

训练数据：177 条，37 个训练物体，200 epoch

由于数据量仍然有限（论文使用 24,764 条），预期验证率：

- 乐观估计：15-25%（相比 v3 的 7.5%，因 controller 修复带来提升）
- 保守估计：10% 左右

### 7.4 数据规模对比

```
论文 (CMapDataset):   24,764 抓取，58 物体
本项目 v5:               177 抓取，47 物体
差距:                   约 140 倍
```

---

## 8. 环境配置

### 8.1 本地环境

```
系统: Ubuntu 24
GPU: 本地 GPU（用于 Isaac Gym 过滤）
conda 环境: isaacgym
Isaac Gym 版本: Preview 4
Python: 3.9
PyTorch: 2.3.0a0+git63d5e92
```

激活环境：

```bash
source ~/anaconda3/etc/profile.d/conda.sh && conda activate isaacgym
```

**注意**：Isaac Gym 必须在 torch 之前导入，否则报错：

```python
# 正确顺序
from isaacgym import gymapi, gymtorch
import torch
```

### 8.2 集群环境

```
集群: blsc (BingXing2)
用户: scx7f06
项目路径: /home/bingxing2/home/scx7f06/DRO-Grasp
conda 环境: dro3
CUDA: 11.8
cuDNN: 8.4.0.27
```

Slurm 脚本模板（`~/run_stage2_v5.sh`）：

```bash
#!/bin/bash
#SBATCH --job-name=dro_s2v5
#SBATCH --gpus=1
#SBATCH --time=48:00:00
#SBATCH --output=/home/bingxing2/home/scx7f06/logs/stage2_v5_%j.out
#SBATCH --error=/home/bingxing2/home/scx7f06/logs/stage2_v5_%j.err
source /etc/profile
module load compilers/cuda/11.8
module load cudnn/8.4.0.27_cuda11.x
cd /home/bingxing2/home/scx7f06/DRO-Grasp
export PYTHONUNBUFFERED=1
export WANDB_MODE=offline
/home/bingxing2/apps/anaconda/2021.11/bin/conda run \
    -p /home/bingxing2/home/scx7f06/dro3 python -u train.py
```

提交训练：

```bash
ssh blsc "cd ~ && sbatch run_stage2_v5.sh"
```

### 8.3 数据同步

本地 → 集群：

```bash
rsync -avz data/CMapDataset_filtered/cmap_dataset.pt \
  blsc:~/DRO-Grasp/data/CMapDataset_filtered/cmap_dataset.pt

rsync -avz data/CMapDataset_filtered/split_train_validate_objects.json \
  blsc:~/DRO-Grasp/data/CMapDataset_filtered/split_train_validate_objects.json
```

---

## 9. 进一步优化方向

### 9.1 数据量（最高优先级）

**问题**：177 条数据距离论文的 24,764 条差距约 140 倍，这是当前验证率低的根本原因。

**方向 A：提高 DFC 生成效率**

每个 DFC 样本耗时 40 秒（含 HandModel 重建），批量生成 5000 个样本需要约 56 小时。

可行方案：
- 预计算并缓存 HandModel 的点云，避免重复重建
- 并行化 DFC 优化（多进程/多 GPU）
- 降低每物体的 DFC 迭代次数，以量换质

**方向 B：提高 Isaac Gym 过滤通过率**

当前通过率 37%，主要损失在 Phase 3（位移 > 5cm）。

可行方案：
- 调整 DFC 能量函数权重，生成更保守（手离物体更远）的初始抓取
- 在能量过滤时增加穿透检测，提前淘汰穿透严重的样本

**方向 C：使用现有高质量数据集**

CMapDataset 包含 24,764 个经过验证的抓取，虽然针对的是 barrett/allegro/shadowhand，但可以尝试：
- 在这些数据上预训练 D(R,O) 网络
- 再用少量 wujihand 数据微调

### 9.2 Isaac Gym 过滤脚本优化

**问题**：内存泄漏导致每次只能处理约 200 个样本。

**方向**：

```python
# 方案1：子进程隔离（推荐）
# 每个 chunk 在独立子进程中运行，结束后 OS 强制释放所有显存
import subprocess
for start in range(0, total, chunk_size):
    subprocess.run([
        'python', 'filter_dfc_grasps.py',
        '--start_idx', str(start),
        '--end_idx', str(start + chunk_size),
        ...
    ])
```

```python
# 方案2：使用 torch.multiprocessing.spawn
# 但需要处理 Isaac Gym 的进程初始化约束
```

### 9.3 Grasp Controller 自适应化

**问题**：当前 `q_outer`（张开手型）的计算基于简单的关节值比例调整，对 WujiHand 各手指方向设置可能不完全准确。

**方向**：

- 可视化每个手指的张开/闭合方向（`vis_controller.py` 已有基础）
- 针对 WujiHand 的关节结构微调 `get_link_dir` 函数中的方向配置
- 在真实物体上验证 controller 效果

### 9.4 验证脚本统一化

**问题**：目前有多个独立的 validate 脚本（`validate_wujihand.py`、`validate_duck.py` 等），缺乏统一的批量验证入口。

**方向**：

- 创建统一的 `validate_all_test_objects.py`，自动遍历 10 个测试物体
- 每个物体生成固定数量（如 40 个）抓取，计算综合成功率
- 输出格式对齐论文 Table II

### 9.5 真实机器人部署

当仿真验证率达到可接受水平（>40%），可以推进：

1. **手眼标定**：使用 ArUco marker + OpenCV 完成外参标定
2. **物体位姿估计**：集成 FoundationPose 或 AR Code
3. **运动规划**：使用 MPLib 完成路径规划
4. **PD 控制器**：实现 `q_outer` → `q_inner` 的关节控制

参考论文 Appendix A 中的真实机器人实验流程。

### 9.6 模型结构优化

- 尝试增大 CVAE latent dimension（当前 d=64）
- 增加训练 epoch（当前 200，可尝试 500）
- 调整 loss 权重（`λ_D, λ_T, λ_P, λ_KL`）

---

## 10. 附录：文件结构

### 10.1 关键文件路径（本地）

```
~/DRO_xin/DRO-Grasp/
├── configs/
│   ├── train.yaml                          # 训练配置（name: wujihand_stage2_v5）
│   └── dataset/
│       └── cmap_dataset.yaml               # 数据集配置（robot_names: [wujihand]）
├── data/
│   ├── CMapDataset_filtered/
│   │   ├── cmap_dataset.pt                 # ⭐ 当前训练数据（177条 wujihand 抓取）
│   │   └── split_train_validate_objects.json  # ⭐ 37 train / 10 test split
│   ├── MultiDex_filtered/wujihand/
│   │   └── wujihand.pt                     # ⚠️ 不被 CMapDataset 读取，仅备份用
│   └── data_urdf/                          # 机器人和物体的 URDF 文件
├── scripts/
│   └── filter_dfc_grasps.py               # ⭐ Isaac Gym 过滤脚本（已修复）
├── tmp/dfc_filter/
│   ├── all_grasps_id_v2.pt                 # DFC 原始数据（480个）
│   ├── id_v2_filtered_final.pt             # 过滤后数据（177个）
│   └── chunks/                             # 分块过滤中间结果
│       ├── chunk_0.pt
│       ├── chunk_50.pt
│       └── ...
├── validation/
│   └── isaac_main.py                       # ⭐ 验证脚本（grasp controller 已修复）
└── utils/
    └── controller.py                       # WujiHand 手指开合控制器
```

### 10.2 关键文件路径（集群）

```
/home/bingxing2/home/scx7f06/
├── run_stage2_v5.sh                        # ⭐ 当前训练提交脚本
├── DRO-Grasp/
│   ├── configs/                            # 同本地
│   ├── data/CMapDataset_filtered/
│   │   ├── cmap_dataset.pt                 # ⭐ 已同步（177条，Jun 4）
│   │   └── split_train_validate_objects.json  # ⭐ 已同步
│   └── output/
│       └── wujihand_stage2_v5/             # v5 训练输出（进行中）
│           └── state_dict/
│               └── epoch_N.pth             # checkpoint
└── logs/
    └── stage2_v5_1253941.out               # 当前训练日志
```

### 10.3 命令速查

```bash
# 查看训练日志
ssh blsc "tail -f ~/logs/stage2_v5_1253941.out"

# 查看 job 状态
ssh blsc "sacct -j 1253941 --format=State,Elapsed -n | head -1"

# 本地运行过滤（单块）
conda activate isaacgym
cd ~/DRO_xin/DRO-Grasp
python scripts/filter_dfc_grasps.py \
    --input tmp/dfc_filter/all_grasps_id_v2.pt \
    --output tmp/dfc_filter/chunks/chunk_0.pt \
    --start_idx 0 --end_idx 50 \
    --batch_size 4 --gpu 0

# 同步数据到集群
rsync -avz data/CMapDataset_filtered/ \
  blsc:~/DRO-Grasp/data/CMapDataset_filtered/

# 提交新训练
ssh blsc "cd ~ && sbatch run_stage2_v5.sh"

# 取消 job
ssh blsc "scancel "
```

---

*文档持续更新中。如有问题请联系项目组。*