# Stage 2 完整实现总结

> 日期: 2026-05-28
> 任务: 为 WujiHand (20 DOF 五指针灵巧手) 完成 DFC 抓取数据生成 + DRO Stage 2 训练
> 集群: ParaCloud A100 (ARM64, SLURM)

---

## 一、技术路线

```
DRO-Grasp 物体 mesh (58个, 已有)
  ↓ 链接到 GenDexGrasp/data/object/
  ↓
CVAE 推理 (inf_cvae.py)
  ├── 模型: ckpts/SqrtFullRobots (PointNetCVAE, 5手联合训练)
  ├── 输入: 物体 mesh → 采样 2048 表面点 + 法向量
  ├── 输出: cmap_ood.pt (10 unseen 物体 × 16 样本 = 160)
  └── 输出: cmap_id.pt  (48 seen 物体 × 4 样本 = 192)
  ↓
CMapAdam DFC 优化 (run_grasp_gen.py / 自定义脚本)
  ├── 输入: WujiHand URDF + contact_wujihand.json + CMapInfSet
  ├── 优化器: Adam, 32 粒子 × 300 迭代
  ├── 目标函数: contact_align + 100×penetration + joint_limit
  └── 输出: q_best (29维: 平移3 + 6D旋转6 + 指关节20)
  ↓
格式转换 (convert_dfc_to_cmap.py)
  ├── DFC q(29维) → DRO q(26维 Euler)
  ├── 能量过滤 (≤0.35)
  └── 合并到 CMapDataset (92 entries)
  ↓
DRO Stage 2 训练 (train.py)
  ├── 预训练: epoch_100.pth (Stage 1 DGCNN 编码器)
  ├── 网络: DGCNN×2 + Transformer Cross-Attention + CVAE + MLP Kernel
  ├── 损失: loss_r + loss_se3 + loss_kl + loss_depth
  └── 输出: checkpoint 每 5 epoch
```

---

## 二、核心代码与文件

### 2.1 WujiHand 适配 GenDexGrasp

**URDF 适配** (`data/urdf/wujihand/wujihand_right.urdf`)
- 源文件: `DRO-Grasp/data/data_urdf/robot/wujihand/wujihand_right_isaac_fixed.urdf`
- 修改: 将 mesh 路径从 `data/data_urdf/robot/wujihand/meshes/XXX.STL` 简化为 `XXX.STL`
- 原因: GenDexGrasp HandModel 在 `mesh_path` 目录下查找 mesh 文件

**接触面配置** (`data/urdf/contact_wujihand.json`)
- 每手指 link2, link3, link4 共 15 个指节
- 每指节 4 个顶点索引，定义接触四边形
- 生成方法: PCA 分析各 mesh 几何 → 找最短轴方向(厚度方向) → 选取对齐该方向的表面顶点 → FPS 选 4 个分散点

```python
# 核心逻辑 (create_contact_json.py)
centered = verts - verts.mean(axis=0)
_, _, vh = np.linalg.svd(centered, full_matrices=False)
thickness_axis = vh[2]  # 最短维 = 接触面法向
contact_scores = face_areas * np.maximum(face_normals @ thickness_axis, 0)
top_faces = np.argsort(contact_scores)[-200:]
# 从 top_faces 中选 4 个分散顶点
```

**代码 Patch**

HandModel.py — 添加 wujihand mesh 路径解析:
```python
# 修改前: if robot_name == 'shadowhand' or robot_name == 'allegro' or robot_name == 'barrett':
# 修改后:
if robot_name == 'shadowhand' or robot_name == 'allegro' or robot_name == 'barrett' or robot_name == 'wujihand':
    filename = link.visuals[0].geometry.filename.split('/')[-1]
```

CMapAdam.py — 添加 wujihand 手部接近方向:
```python
elif self.robot_name == 'wujihand':
    # 基于 DRO-Grasp get_link_dir() 分析:
    # fingers 2-5 joint1: cross(Y_axis, Z_link) = X+
    # palm 内表面朝向 X+ 方向
    hand_normal = torch.Tensor([[1., 0., 0.]]).to(self.device).T.float()
    hand_normal *= self.distance_init
    hand_normal = torch.einsum('bmn,nk->bmk', random_rot.transpose(2, 1), hand_normal).squeeze(2)
```

### 2.2 CVAE 推理生成接触图

**脚本**: `run_cvae_inference.sh` (SLURM)

**核心函数**: `inf_cvae.py` — `pre_process_sharp_clamp()`
```python
def pre_process_sharp_clamp(contact_map):
    gap_th = min(contact_map.max().item(), 0.5)
    delta_th = (1 - gap_th)
    contact_map[contact_map > 0.4] += delta_th  # 锐化高接触值区域
    contact_map = torch.clamp_max(contact_map, 1.)
    return contact_map
```

**CVAE 模型**: PointNetCVAE
- Encoder: Conv1d layers [4→64→128→512]
- Latent: 128 维
- Decoder: 全局特征 512 + 逐点特征 → 输出 contact value
- 权重: `ckpts/SqrtFullRobots/weights/pointnet_cvae_model.pth` (2.7MB)

**推理流程**:
```python
object_mesh = tm.load(f'data/object/{category}/{name}/{name}.stl')
object_pc, faces = trimesh.sample.sample_surface(mesh, count=2048)
normals = [mesh.face_normals[f] for f in faces]
z = torch.randn(1, 128)  # 随机潜码
contact_value = model.inference(object_pc, z)  # CVAE 前向
contact_map_goal = torch.cat([object_pc, normals, contact_value], dim=1)  # (2048, 7)
```

### 2.3 DFC 抓取姿态优化

**核心类**: `CMapAdam` (`utils_model/CMapAdam.py`)

**能量函数** (`compute_energy_align_dist`):
```python
# 1. 接触对齐能量
object_hand_align_dist = object_hand_dist * exp(2 * (1 - object_hand_align))
contact_value_current = 1 - 2 * (sigmoid(10 * contact_dist) - 0.5)
energy_contact = |contact_value_current - contact_value_goal|.mean()

# 2. 穿透能量
hand_object_signs = ((hand_object_points - hand_surface_points) * object_normals).sum() > 0
energy_penetration = (hand_object_signs * hand_object_dist).mean()

# 3. 关节限制
z_norm = relu(q - q_upper) + relu(q_lower - q)

# 总能量
energy = energy_contact + 100 * energy_penetration + z_norm.sum()
```

**优化循环**:
```python
opt = CMapAdam(robot_name='wujihand', num_particles=32, ...)
for obj in objects:
    opt.reset(contact_map_goal, running_name, 'align_dist')
    for i in range(300):  # Adam 梯度下降
        opt.step()         # forward + backward + optimizer.step()
    q_best = opt.get_opt_q()[opt.energy.argmin()]
```

### 2.4 格式转换

**`convert_dfc_to_cmap.py`**:
```python
def convert_q_dfc_to_dro(dfc_q):
    # DFC: [tx,ty,tz, rot6d(6), joints(20)] = 29维
    # DRO: [vx,vy,vz, vroll,vpitch,vyaw, joints(20)] = 26维 (Euler)
    tx, ty, tz = dfc_q[0:3]
    rot6d = dfc_q[3:9]
    joints = dfc_q[9:]
    euler = rot6d_to_euler(rot6d.unsqueeze(0)).squeeze(0)  # 6D→Euler
    return torch.cat([tx, ty, tz, euler, joints])

# 能量过滤: 只保留 energy ≤ 0.35 的抓取
filtered = [r for r in dfc_data if r['energy'] <= 0.35]
# 100 → 92 entries
```

### 2.5 Stage 2 训练

**配置文件**:

`configs/model.yaml`:
```yaml
model:
  emb_dim: 512
  latent_dim: 64
  pretrain: epoch_100.pth       # Stage 1 预训练权重
  center_pc: True
  block_computing: True
```

`configs/dataset/cmap_dataset.yaml`:
```yaml
robot_names: ['wujihand']       # 仅 WujiHand
batch_size: 3
num_workers: 0                  # 避免 multiprocessing 死锁
object_pc_type: 'random'
```

`configs/train.yaml`:
```yaml
name: 'wujihand_stage2'
training:
  max_epochs: 200
  accumulate_grad_batches: 4    # 有效 batch=12
  lr: 1e-4
  loss_kl: True                 # CVAE KL 散度
  loss_r: True                  # D(R,O) 矩阵 L1 损失
  loss_se3: True                # SE(3) 位姿损失
  loss_depth: True              # 穿透深度损失
```

**训练网络** (`model/network.py` — `Network.forward`):
```python
def forward(self, robot_pc, object_pc, target_pc=None):
    # 1. DGCNN 编码器 (robot + object 各一个)
    robot_emb = self.encoder_robot(robot_pc)    # Stage 1 预训练, detach
    object_emb = self.encoder_object(object_pc)
    
    # 2. Transformer Cross-Attention
    robot_tf = robot_emb + self.transformer_robot(robot_emb, object_emb)
    object_tf = object_emb + self.transformer_object(object_emb, robot_emb)
    
    # 3. CVAE (训练时编码 target, 推理时采样 N(0,1))
    grasp_emb = torch.cat([robot_tf, object_tf], dim=1)
    latent = self.point_encoder(torch.cat([grasp_pc, grasp_emb], -1))
    mu, logvar = self.latent_encoder(latent)
    z = z_dist.rsample()
    
    # 4. D(R,O) 矩阵 (block computing 节省显存)
    Phi_A = torch.cat([robot_tf, z], dim=-1)
    Phi_B = torch.cat([object_tf, z], dim=-1)
    dro = block_compute(self.kernel, Phi_A, Phi_B)  # (B, N, N)
    return {'dro': dro, 'mu': mu, 'logvar': logvar}
```

**损失计算** (`model/module.py` — `TrainingModule.training_step`):
```python
def training_step(self, batch, batch_idx):
    network_output = self.network(robot_pc_initial, object_pc, robot_pc_target)
    dro = network_output['dro']
    
    # loss_r: D(R,O) 矩阵与 ground truth 的 L1 距离
    loss_r = L1Loss(dro, dro_gt)
    
    # loss_se3: 通过 multilateration → FK → 与 target 比较位姿
    mlat_pc = multilateration(dro, object_pc)
    transforms, _ = compute_link_pose(robot_links_pc, mlat_pc)
    loss_se3 = compare_se3(transforms, transforms_gt)  # translation + rotation error
    
    # loss_kl: CVAE KL 散度
    loss_kl = -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
    
    # loss_depth: 手指穿透物体深度
    loss_depth = calculate_depth(transformed_pc, object_name)
```

---

## 三、库与依赖

| 库 | 版本 | 用途 |
|---|------|------|
| PyTorch | 2.0.0+cu118 | 深度学习框架 |
| PyTorch Lightning | 2.0.9 | 训练框架 |
| pytorch_kinematics | 0.10.0 | 正向运动学 (FK) |
| trimesh | 4.4.8 | 3D mesh 加载与采样 |
| hydra-core | 1.3.2 | 配置管理 |
| wandb | 0.17.8 | 训练日志 (offline mode) |
| scipy | latest | Rotation 生成 (as_matrix) |
| numpy | 1.24.4 | 数值计算 |
| open3d | 0.18.0 | 3D 工具 (仅导入, 被 utils_math 依赖) |
| transforms3d | 0.4.2 | 3D 变换 (HandModel 依赖) |
| urdf-parser-py | 0.0.4 | URDF 解析 (HandModel 依赖) |
| plotly | 6.7.0 | CVAE 推理可视化 |
| tensorboard | 2.20.0 | CVAE 推理日志 |
| protobuf | 5.29.6 | wandb 依赖 (需 <6) |
| docker-pycreds | 0.4.0 | wandb 依赖 |
| gitpython | 3.1.50 | wandb 依赖 |
| psutil | 7.2.2 | wandb 依赖 |
| sentry-sdk | 2.60.0 | wandb 依赖 |
| setproctitle | 1.3.7 | wandb 依赖 |

---

## 四、环境与配置问题及解决

### 4.1 安装缺失包

| 问题 | 原因 | 解决 |
|------|------|------|
| `ModuleNotFoundError: No module named 'plotly'` | CVAE 推理需要 plotly 可视化 | `pip install plotly` |
| `ModuleNotFoundError: No module named 'tensorboard'` | inf_cvae.py 导入 SummaryWriter | `pip install tensorboard` |
| `ModuleNotFoundError: No module named 'transforms3d'` | GenDexGrasp HandModel 依赖 | `pip install transforms3d` |
| `ModuleNotFoundError: No module named 'urdf_parser_py'` | HandModel 解析 URDF | `pip install urdf-parser-py` |
| `ModuleNotFoundError: No module named 'open3d'` | utils_math.py 导入 | `pip install open3d` (ARM64 兼容) |

### 4.2 wandb 依赖链

| 问题 | 原因 | 解决 |
|------|------|------|
| `ImportError: cannot import name 'Deprecated' from wandb.proto` | protobuf 6.x 与 wandb 0.17.8 不兼容 | `pip install 'protobuf<6'` → 5.29.6 |
| `ModuleNotFoundError: No module named 'dockerpycreds'` | wandb 缺依赖 | `pip install docker-pycreds gitpython psutil sentry-sdk setproctitle` |
| `wandb.errors.UsageError: api_key not configured (no-tty)` | 计算节点无网络, wandb 需要登录 | `export WANDB_MODE=offline` |

### 4.3 代码兼容性

| 问题 | 原因 | 解决 |
|------|------|------|
| `AttributeError: 'Rotation' object has no attribute 'as_dcm'` | scipy 新版本 API 变更 | `sed -i 's/\.as_dcm()/.as_matrix()/g' CMapAdam.py` |
| `models/` 目录不存在 | inf_cvae.py 从 `models/` 加载权重 | `ln -sf ckpts models` |
| `data/object/` 目录不存在 | GenDexGrasp 需要物体 mesh | `ln -sf DRO-Grasp/data/data_urdf/object data/object` |

### 4.4 训练配置

| 问题 | 原因 | 解决 |
|------|------|------|
| `ValueError: num_samples should be positive, got 0` | DFC 物体不在 split JSON 中 | 添加 10 个 OOD 物体到 train split |
| CUDA OOM (100 particles × 3328 表面点) | WujiHand 26 links 产生大张量 | 减至 32 particles |
| 首 batch 极慢 (17分钟无进度) | `num_workers=6` 多进程死锁 | 改为 `num_workers=0` |
| 首 batch ~60s 延迟 | PyTorch CUDA JIT 编译 | 正常现象, 后续 batch ~0.5s |
| pretrain 路径 `ckpt/pretrain//home/.../epoch_100.pth` | 绝对路径与相对路径拼接错误 | 复制到 `ckpt/pretrain/epoch_100.pth`, 用文件名 |
| SLURM 日志无 Python 输出 | conda run + wandb 捕获 stdout | 用 `strings` 读取 wandb 二进制日志 |

### 4.5 数据格式

| 问题 | 原因 | 解决 |
|------|------|------|
| DFC q (29维) vs DRO q (26维) | DFC 用 6D 旋转, DRO 用 Euler | `rot6d_to_euler()` 转换 |
| 不需要 data.zip | DRO-Grasp 已自带 78 物体 mesh | 直接链接使用 |

---

## 五、DFC 生成结果

| 指标 | 值 |
|------|-----|
| 物体数 | 10 (CVAE unseen/ood) |
| 总抓取 | 100 (经能量过滤后 92) |
| 最优能量 | 0.0873 (camera) |
| 平均能量 | 0.2375 |
| 过滤阈值 | ≤ 0.35 |
| 生成耗时 | 34 分钟 (A100) |
| 输出格式 | `(q_26dim, object_name, 'wujihand')` |

---

## 六、Stage 2 训练状态

| 指标 | 值 |
|------|-----|
| Job ID | 1242381 |
| 状态 | RUNNING |
| 训练数据 | 92 WujiHand 抓取 (10 物体) |
| 预训练权重 | epoch_100.pth (Stage 1) |
| 总 epoch | 200 |
| 速度 | ~1.8 it/s, ~19s/epoch |
| 预计总时长 | ~63 分钟 |
| Loss 起始 | 0.049 |
| Loss 当前 (~epoch 80) | ~0.014 (↓71%) |
| Checkpoint | 每 5 epoch 保存 (56MB/个) |

---

## 七、关键文件清单

```
DRO-Grasp/
├── ckpt/pretrain/epoch_100.pth           # Stage 1 预训练权重
├── configs/
│   ├── model.yaml                         # pretrain: epoch_100.pth
│   ├── dataset/cmap_dataset.yaml          # robot_names: ['wujihand'], num_workers: 0
│   └── train.yaml                         # wujihand_stage2, 200 epochs
├── data/CMapDataset_filtered/
│   ├── cmap_dataset.pt                    # 合并后数据集 (24856 entries, 92 wujihand)
│   └── split_train_validate_objects.json  # 添加了 DFC 物体
├── output/wujihand_stage2/state_dict/     # Stage 2 checkpoints

GenDexGrasp/
├── data/
│   ├── urdf/wujihand/                     # 适配版 URDF + 26 meshes
│   ├── urdf/contact_wujihand.json         # 15 指节接触面
│   ├── urdf/urdf_assets_meta.json        # wujihand 条目
│   └── object -> DRO-Grasp/data/.../object  # 物体 mesh 符号链接
├── models -> ckpts                        # CVAE 权重路径
├── utils_model/
│   ├── HandModel.py                       # 添加 wujihand 支持
│   └── CMapAdam.py                        # 添加 wujihand hand_normal + 修复 as_dcm
├── dataset/CMapInfSet/SqrtFullRobots/SharpClamp_A3/  # CVAE 输出
├── logs_gen/wujihand_full/dfc_results/    # DFC 抓取结果
├── run_cvae_inference.sh                  # SLURM: CVAE 推理
├── run_dfc_wuji_full.py                   # DFC 生成脚本
├── convert_dfc_to_cmap.py                 # 格式转换
└── test_dfc_wuji.py                       # 最小化测试脚本
```
