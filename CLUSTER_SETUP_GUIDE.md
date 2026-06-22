# DRO-Grasp 集群操作与 WujiHand DFC 数据生成

> 最后一次更新: 2026-05-28  
> 集群: ParaCloud A100 集群 (ARM64)  
> 本地: RTX 5060 开发机

---

## 一、项目背景

基于 D(R,O) Grasp 论文，为 WujiHand（20 DOF 五指针灵巧手）做完整的抓取生成 pipeline：

```
Stage 1: 配置不变预训练 (已完成 ✓)
  → 训练 DGCNN 编码器学习手部几何不变性
  → 产物: epoch_100.pth (mean_order=0.00017, loss=0.28)

Stage 2: 完整 DRO 网络训练 (进行中)
  → 方案B: DFC 生成 WujiHand 抓取数据 → 训练 DRO 网络 → 验证抓取成功率
```

---

## 二、集群访问

### 2.1 SSH 登录

本地已配置好 `~/.ssh/config` 和密钥：

```bash
ssh blsc
# 等价于: ssh -i ~/.ssh/hpc_key scx7f06@BSCC-N32-H@ssh.cn-zhongwei-1.paracloud.com
```

### 2.2 集群概况

| 项目 | 信息 |
|------|------|
| 调度器 | SLURM 22.05（**不能用 `--gres`，必须用 `--gpus`**） |
| GPU | 82 × A100（ARM64 架构，非 x86） |
| 存储 | `/home/bingxing2` 600TB，可用 93TB |
| CPU架构 | **aarch64（ARM）** — 不能用 x86 的 wheel 包 |
| 登录节点 | **禁止运行程序**，只能编辑和编译 |
| 计算节点 | **不能联网**，数据需提前下载好 |
| 查看任务 | `parajobs`（集群专用命令） |
| CUDA | 通过 `module load` 加载 |

### 2.3 关键规则

- 登录节点只能编辑/编译，**严禁跑程序**（管理员会杀进程）
- 计算节点无互联网，需提前下载所有依赖
- pip 源必须使用**默认配置的源**（BFSU 镜像）
- 存储有配额限制

---

## 三、环境配置

### 3.1 当前可用环境

**环境路径**: `/home/bingxing2/home/scx7f06/dro3`  
**Python**: 3.9.25

| 包 | 版本 | 状态 |
|---|------|------|
| torch | 2.0.0+cu118 | ✓（预编译 whl） |
| numpy | 1.24.4 | ✓ |
| pytorch_lightning | 2.0.9 | ✓ |
| hydra-core | 1.3.2 | ✓ |
| pytorch_kinematics | 0.10.0 | ✓ |
| trimesh | 4.4.8 | ✓ |
| scipy | installed | ✓ |
| sympy | installed | ✓ |
| cvxpy | NOT installed | 训练不需要，仅推理用 |
| Isaac Gym | NOT installed | DFC 生成不需要，仅过滤验证用 |

### 3.2 如何加载环境

```bash
# 每次新会话都需要这两步
source /etc/profile
module load compilers/cuda/11.8
module load cudnn/8.4.0.27_cuda11.x

# 然后用 conda run 执行命令
/home/bingxing2/apps/anaconda/2021.11/bin/conda run -p /home/bingxing2/home/scx7f06/dro3 python train.py
```

### 3.3 已上传的文件

```
/home/bingxing2/home/scx7f06/
├── dro3/                        # conda 环境
├── DRO-Grasp/                   # 项目代码（含修改后的配置）
├── GenDexGrasp/                 # DFC 生成代码
├── epoch_100.pth                # Stage 1 预训练权重
├── run_stage2_train.sh          # SLURM 训练提交脚本
├── dro_grasp_stage2.tar.gz      # 项目代码压缩包
├── gendex.tar.gz                # GenDexGrasp 压缩包
├── model.yaml                   # 集群版 configs/model.yaml
├── cmap_dataset.yaml            # 集群版 configs/dataset/cmap_dataset.yaml
├── train.yaml                   # 集群版 configs/train.yaml
└── fix_env.sh, rebuild.sh ...   # 环境修复脚本（可清理）
```

### 3.4 SLURM 提交模板

```bash
#!/bin/bash
#SBATCH --job-name=dro_dfc
#SBATCH --gpus=1
#SBATCH --time=24:00:00

source /etc/profile
module load compilers/cuda/11.8
module load cudnn/8.4.0.27_cuda11.x
/home/bingxing2/apps/anaconda/2021.11/bin/conda run -p /home/bingxing2/home/scx7f06/dro3 python your_script.py
```

提交：`sbatch run.sh`  
查看：`parajobs`  
取消：`scancel JOB_ID`

---

## 四、Stage 1 预训练总结

### 4.1 核心修复

**Bug**: `WujiPretrainDataset.__getitem__` 每次调用对 P^A 和 P^B 分别运行 FPS，破坏了索引一致性。

**修复**: 在 `__init__` 中用标准姿态一次性 FPS，保存固定索引，此后 P^A 和 P^B 始终用同一套索引取点。

### 4.2 最终结果 (epoch_100)

| 指标 | 值 | 含义 |
|------|-----|------|
| mean_order | 0.00017 | 99.98% 的非对角线不如对角线 |
| loss | 0.28 | 从 1.75 下降 84% |
| 训练时间 | ~4 小时 | 20K 样本/epoch × 100 epoch |

### 4.3 修改的文件

- `data_utils/WujiPretrainDataset.py` — 预计算 FPS 索引
- `scripts/train_wujihand_pretrain.py` — batch_size↑, num_samples↓, 混合精度
- `model/module.py` — 添加 mean_order logging
- `configs/pretrain_wujihand.yaml` — 更新超参数
- `visualization/vis_pretrain_html.py` — 交互式 HTML 可视化（新增）

---

## 五、踩坑记录

### 5.1 集群环境搭建

| 问题 | 原因 | 解决 |
|------|------|------|
| pip install 超时 | `conda run -p` 增加了 I/O 开销 | 直接用 `/path/to/env/bin/python -m pip` |
| conda-forge 极慢 | 集群网络到 conda-forge 延迟高 | 优先用默认 conda 源，二进制包快 |
| fsspec 依赖冲突 | pytorch_lightning 需要 `fsspec[http]`，而 `aiohttp` 无 ARM wheel | 先装 bare fsspec，绕过 `[http]` extra |
| numpy 被 conda 覆盖 | conda install scipy 时自动升级 numpy 到 2.x | 手动 force-reinstall numpy==1.24.4 |
| NFS stale file handles | rm -rf 旧环境时网络存储缓存未刷新 | 换新路径名（dro_env → dro3） |
| PyTorch 只到 2.0.0 | 集群预制 whl 只有 cu118 版本 | 接受 2.0.0，确保其他包版本匹配 |
| GitHub clone 失败 | 集群到 GitHub 直连不稳定 | 本地下载后 scp 上传 |
| ARM64 无 cvxpy 包 | cvxpy 无预编译 aarch64 wheel | 训练不需要，推理才用 |

### 5.2 版本兼容

- **torch 2.0.0** 要求 numpy<2、pytorch_lightning<=2.0.9、torchmetrics<1.0
- 集群是 ARM64，不能用 pip 默认的 manylinux x86_64 wheel
- 用 `--no-deps` 逐包安装避免依赖冲突，再手动补装缺失子依赖

### 5.3 环境加载

- **每次新会话都要 `module load compilers/cuda/11.8`**，否则 `libcudnn.so.8` 找不到
- `source /etc/profile` 后才能用 `module` 命令
- 集群 shell 是 zsh，但 `module` 相关要用 bash 执行

---

## 六、方案 B (DFC) 当前进度

### 6.1 已完成

- [x] 集群环境 dro3 搭建完成（torch + lightning + hydra + pk + trimesh）
- [x] GenDexGrasp 代码下载并上传到集群
- [x] DRO-Grasp 项目代码上传到集群（含 wujihand URDF + mesh + **物体 mesh**）
- [x] Stage 1 预训练完成（epoch_100.pth）
- [x] WujiHand URDF 适配 GenDexGrasp（mesh 路径简化版）
- [x] `contact_wujihand.json` 创建（15 个指节接触面，PCA 自动选取顶点）
- [x] HandModel.py / CMapAdam.py patch 准备（wujihand 支持）
- [x] **确认不需要 data.zip**：DRO-Grasp 自带 58 个物体 mesh 在 `data/data_urdf/object/`

### 6.2 待完成

| # | 任务 | 说明 | 优先级 |
|---|------|------|--------|
| 1 | 链接物体 mesh 到 GenDexGrasp | `ln -s DRO-Grasp/data/data_urdf/object GenDexGrasp/data/object` | P0 |
| 2 | 上传 WujiHand DFC 包到集群 | scp wujihand_dfc_package → cluster, 运行 setup_on_cluster.sh | P0 |
| 3 | 运行 CVAE 推理 | `inf_cvae.py` 生成 CMapInfSet（接触图），需 1-2h A100 | P0 |
| 4 | 测试 DFC 生成 | 1 物体 × 32 粒子 × 50 迭代，验证 pipeline 通 | P1 |
| 5 | 全量 DFC 生成 | 50 物体 × 100 粒子 × 300 迭代，A100 6-10h | P1 |
| 6 | Isaac Gym 过滤 | 动态力封闭验证，筛掉不稳定抓取 | P2 |
| 7 | 转成 CMapDataset 格式 | 追加到 DRO-Grasp 训练集 | P2 |
| 8 | DRO Stage 2 训练 | 完整网络训练 | P2 |

### 6.3 DFC 技术路线（修订版：不需要 data.zip）

```
DRO-Grasp 物体 mesh (data/data_urdf/object/)
  ↓ 链接到 GenDexGrasp/data/object/
  ↓
CVAE 推理 (inf_cvae.py, A100 ~1-2h)
  ├── 模型: ckpts/SqrtFullRobots (5 手联合训练)
  ├── 采样: 每物体 2048 表面点 + 法向量
  ├── 输出: cmap_ood.pt (contactdb+apple 等 10 物体, 16 样本/物体)
  └── 输出: cmap_id.pt  (47 训练物体, 4 样本/物体)
  ↓
CMapAdam 优化器 (纯 PyTorch, 无需 Isaac Gym)
  ├── 输入: WujiHand URDF + contact_wujihand.json + CMapInfSet
  ├── 随机初始化: N 个腕部+关节种子 (建议 100)
  ├── 目标函数: align_dist (contact alignment + penetration penalty + joint limit)
  ├── 优化算法: Adam, 300 步梯度下降
  └── 输出: (q_tra, energy, object_name) → tra_dir/*.pt
  ↓
Isaac Gym 过滤 (需要 Isaac Gym + A100)
  ├── 执行抓取 → 手指闭合 → 施加 6 方向力
  └── 位移 < 2cm → 通过
  ↓
追加到 CMapDataset
  └── (target_q, object_name, 'wujihand')
  ↓
训练 DRO Stage 2
```

### 6.4 WujiHand DFC 包内容

位于本地 `tmp/wujihand_dfc_package/`:

```
wujihand_dfc_package/
├── data/urdf/wujihand/
│   ├── wujihand_right.urdf       # 适配版 (mesh 路径简化)
│   └── meshes/                    # 26 STL 文件
├── data/urdf/contact_wujihand.json  # 15 指节接触面顶点索引
├── patches/
│   ├── HandModel.py.patch         # wujihand mesh 路径解析
│   └── CMapAdam.py.patch          # wujihand 手部接近方向 (X+)
├── run_dfc_wujihand.sh            # SLURM DFC 生成脚本
├── run_cvae_inference.sh          # SLURM CVAE 推理脚本
└── setup_on_cluster.sh            # 一键部署脚本
```

### 6.5 集群操作步骤

```bash
# === 步骤 1: 上传 WujiHand DFC 包 ===
cd /home/eureka/DRO_xin/DRO-Grasp/tmp
scp -r wujihand_dfc_package blsc:/home/bingxing2/home/scx7f06/

# === 步骤 2: SSH 到集群，运行 setup ===
ssh blsc
cd /home/bingxing2/home/scx7f06/wujihand_dfc_package
bash setup_on_cluster.sh

# === 步骤 3: 创建物体 mesh 符号链接 ===
cd /home/bingxing2/home/scx7f06/GenDexGrasp
ln -s /home/bingxing2/home/scx7f06/DRO-Grasp/data/data_urdf/object data/object

# === 步骤 4: 提交 CVAE 推理 (生成接触图) ===
sbatch run_cvae_inference.sh
# 监控: parajobs
# 输出: dataset/CMapInfSet/SqrtFullRobots/SharpClamp_A3/

# === 步骤 5: CVAE 完成后，提交 DFC 生成 ===
sbatch run_dfc_wujihand.sh
# 监控: parajobs
# 输出: logs_gen/SqrtFullRobots-SharpClamp_A3/ood-wujihand-wujihand_test/align_dist/tra_dir/

# === 步骤 6: 查看结果 ===
ls logs_gen/SqrtFullRobots-SharpClamp_A3/ood-wujihand-wujihand_test/align_dist/tra_dir/
```

### 6.6 后续 Stage 2 训练配置

DFC 数据生成完成后，修改 DRO-Grasp 配置：

**`configs/model.yaml`**: `pretrain: '/home/bingxing2/home/scx7f06/epoch_100.pth'`

**`configs/dataset/cmap_dataset.yaml`**: `robot_names: ['wujihand']`

**`configs/train.yaml`**: `name: 'wujihand_stage2'`

---


---

## 七、快速命令参考

```bash
# 登录集群
ssh blsc

# 查看可用 GPU
sinfo -p gpu

# 提交任务
sbatch --gpus=1 run.sh

# 查看自己的任务
parajobs

# 取消任务
scancel JOB_ID

# 在 dro3 环境执行 Python
source /etc/profile
module load compilers/cuda/11.8
module load cudnn/8.4.0.27_cuda11.x
/home/bingxing2/apps/anaconda/2021.11/bin/conda run -p /home/bingxing2/home/scx7f06/dro3 python -c "import torch; print('ok')"

# 查看安装的包
/home/bingxing2/home/scx7f06/dro3/bin/pip list
```

---

> **注意**: 本集群为 ARM64 架构，所有手动安装的包都必须确认有 aarch64 版本。  
> 预编译的 PyTorch whl 路径: `/home/bingxing2/apps/package/whl/pytorch/2.0+cu118_cp39/`
