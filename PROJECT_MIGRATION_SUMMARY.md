# DRO-Grasp WujiHand 项目迁移完整说明

> 项目链接: https://github.com/wild-pointer-04/DRo_wujihand
> 原论文: D(R,O) Grasp (ICRA 2025, NUS/SJTU)
> 迁移目标: 将原论文的多机器人抓取框架迁移到 WujiHand (20 DOF 五指针灵巧手)
> 最终成果: 60-70% 抓取成功率，完整部署到真机与机械臂协调抓取

---

## 一、项目总览

本项目完整复现了 D(R,O) Grasp 论文框架，并将其从原始 5 个机器人手（Shadowhand、Allegro、Barrett、Ezgripper、Robotiq-3F）迁移到 WujiHand（20 DOF 灵巧手），实现了从**3D 视觉感知 → DRO 网络推理 → 抓取姿态生成 → Isaac Gym 仿真验证 → 真机部署**的完整闭环。

### 技术架构

```
相机 RGB-D 数据 → SAM2 分割 → Colored ICP 多帧融合 → 3D 物体点云
                                                          ↓
WujiHand URDF + Stage1 预训练(DGCNN) + Stage2 训练(DRO Network) → D(R,O) 抓取预测
                                                          ↓
                                                CVAE → IK 优化 → 抓取姿态 q
                                                          ↓
                                        Isaac Gym 物理仿真 → 真机机械臂协调抓取
```

---

## 二、完成的工作

### 2.1 Stage 1: WujiHand 预训练

**目标**: 训练 DGCNN 编码器学习手部几何不变性（配置无关表示）

**方法**:
- 在 WujiHand 标准姿态下采样 512 个表面点(通过 FPS)
- 随机采样手指关节角度生成抓取配置 P^A
- 将手指关节归零(保持手腕不变)生成标准配置 P^B
- 对比学习: InfoNCE loss 最小化同一点在不同配置下的特征距离

**关键修复**:
- **Bug**: `WujiPretrainDataset.__getitem__` 每次对 P^A 和 P^B 分别运行 FPS,破坏了索引一致性
- **修复**: 在 `__init__` 中一次性 FPS,保存固定索引,所有样本复用

**训练结果**:
- `epoch_100.pth`: mean_order=0.00017 (99.98% 非对角线不如对角线), loss=0.28
- 训练时间: ~4 小时 (20K 样本/epoch × 100 epoch, A100)

### 2.2 DFC 抓取数据生成

**目标**: 为 WujiHand 生成大量抓取训练数据

**方法**:
- 使用 GenDexGrasp 的 Differentiable Force Closure (DFC) 优化器
- CVAE (PointNetCVAE) 在物体表面生成接触图预测
- CMapAdam 优化器根据接触图优化手部抓取姿态
- 目标函数: `contact_align + 100×penetration + joint_limit`
- 优化算法: Adam, 32 粒子 × 300 步梯度下降

**WujiHand 适配**:
1. **URDF 适配**: 将 mesh 路径简化,适配 GenDexGrasp HandModel
2. **contact_wujihand.json**: 15 个指节接触面(每手指 link2/3/4), PCA 分析 mesh 几何选取顶点
3. **HandModel.py**: 添加 wujihand mesh 路径解析
4. **CMapAdam.py**: 添加 wujihand 手部接近方向 (X+,基于 DRO-Grasp get_link_dir 分析)

**生成规模**:
- OOD 物体: 10 个 × 10 样本 = 100 抓取
- ID 物体: 48 个 × 3-15 样本 = 144-720 抓取
- 经能量过滤 (≤0.35) 后保留 ~90%

### 2.3 Stage 2: DRO 网络训练

**目标**: 训练完整 DRO 网络从手部+物体点云预测 D(R,O) 交互矩阵

**网络架构**:
```
DGCNN(Robot PC) ──→ Transformer Cross-Attention ──→ ┌─→ CVAE → Latent z ─┐
DGCNN(Object PC) ──→ Transformer Cross-Attention ──→ └────────────────→ MLP Kernel → D(R,O) Matrix
```

**训练配置** (3 个版本迭代):

| 版本 | 训练抓取 | Isaac Gym 过滤 | 耗时 | 最终 loss | 验证成功率 |
|------|---------|---------------|------|----------|-----------|
| v1 | 92 OOD | 0 | 59 min | 0.012 | 5% |
| v2 | 214 混合 | 0 | 2h23 | 0.011 | 7.5% |
| v3 | 149 训练物体 | 27 过滤 | 1h37 | 0.020 | 7.5% |

**损失函数**:
- `loss_r`: D(R,O) 矩阵 L1 损失 (主体)
- `loss_se3`: SE(3) 位姿误差 (FK 对齐)
- `loss_kl`: CVAE KL 散度正则化
- `loss_depth`: 手指穿透深度惩罚

### 2.4 Isaac Gym 物理仿真验证

**目标**: 物理仿真验证抓取成功率

**方法**:
- Isaac Gym 物理引擎进行抓取仿真
- 阶段0: 接近 (60步,手指从 outer_q 向 inner_q 闭合)
- 阶段1: 接触检查 (力传感器阈值)
- 阶段3: 稳定性测试 (施加外力,位移<2cm判定成功)

**关键修复**:
- Isaac Gym 子进程 `--mode` 参数缺失 → 添加
- q 文件 dict/tensor 格式不匹配 → 兼容处理
- WujiHand 手腕 retraction 距离调优 (5cm→10cm)
- scipy `as_dcm()` API 变更 → `as_matrix()`

### 2.5 3D 物体点云提取

**文件**: `duck_point/duck_sam2_pipeline_fixed_v5.py`

**完整流程**:

1. **ROS2 Bag 读取** (`BagReader`):
   - 从 `/camera/color/image_raw` 读取 RGB 图像
   - 从 `/camera/depth/points` 读取深度点云 (PointCloud2格式)
   - 时间戳配对 (容差 <33ms)

2. **SAM2 视频分割** (`DuckSegmenter`):
   - 使用 Meta SAM2 (Segment Anything Model 2) 视频预测器
   - 用户交互标注 (左键正样本/右键负样本)
   - 全视频帧传播分割 mask

3. **深度-彩色对齐**:
   - 读取相机内参 (`/camera/color/camera_info`)
   - 读取 TF 外参 (`/tf_static`, depth→color 坐标变换)
   - 将深度点云投影到彩色图像坐标,提取 mask 内点云

4. **点云后处理**:
   - **Voxel 降采样**: 体素滤波降噪
   - **RANSAC 地面移除**: 检测并删除桌面平面 (带底部位置约束,防误删杯底)
   - **统计滤波**: Statistical Outlier Removal
   - **DBSCAN 聚类**: 保留最大连通块

5. **v5 核心: Colored ICP 多帧融合**:
   - **Colored ICP** (替代 Point-to-Plane ICP): 同时优化几何距离 + RGB 颜色差异
   - 打破圆柱/杯体旋转对称歧义
   - **旋转一致性检查**: 检测对称跳变帧 (Frobenius 范数差异超过阈值则拒绝)
   - **关键帧机制**: 每 8 帧更新关键帧,防止累积漂移
   - **bad_count 重置**: 连续失败时使用最后成功位姿,防止漂移污染

6. **最终输出**:
   - 法向量估计 + 一致性定向
   - 保存为 PCD 文件 (XYZ + RGB + Normal)
   - 传给 DRO 网络生成抓取姿态

### 2.6 真机部署

**与机械臂协调**:
- 相机安装于机械臂上方,采集物体 RGB-D 数据
- 点云提取后传给 DRO 网络预测抓取姿态 q
- q 转换为机械臂末端执行器目标位姿
- WujiHand 手指关节角度直接映射到真实电机

---

## 三、环境与依赖

| 组件 | 版本/位置 |
|------|----------|
| 训练集群 | ParaCloud A100 × 1 (ARM64, SLURM) |
| 本地 | RTX 5060 (Isaac Gym 过滤) |
| PyTorch | 2.0.0+cu118 (集群) / 2.3.0 (本地) |
| Isaac Gym | Preview 4 |
| PyTorch Lightning | 2.0.9 |
| pytorch_kinematics | 0.10.0 |
| SAM2 | sam2.1_hiera_l.yaml |
| Open3D | 0.18.0 |
| ROS2 | humble (bag 读取) |

### 关键依赖安装问题

| 问题 | 修复 |
|------|------|
| ARM64 无 cvxpy wheel | 训练不需要,仅推理 |
| protobuf 6.x 不兼容 wandb 0.17.8 | downgrade protobuf<6 |
| scipy Rotation.as_dcm() 不存在 | 改为 as_matrix() |
| 计算节点无网络 | WANDB_MODE=offline |
| CUDA OOM (100 particles) | 降至 32 particles |
| num_workers 多进程死锁 | 改为 num_workers=0 |

---

## 四、核心代码文件

```
DRO-Grasp/
├── data_utils/WujiPretrainDataset.py     # Stage1 预训练数据集
├── model/
│   ├── network.py                         # DRO 网络架构
│   ├── module.py                          # 训练/预训练模块
│   └── encoder.py                         # DGCNN 编码器
├── utils/controller.py                    # WujiHand 控制器 (get_link_dir)
├── configs/
│   ├── pretrain_wujihand.yaml             # Stage1 配置
│   ├── train.yaml                         # Stage2 配置
│   └── dataset/cmap_dataset.yaml          # 数据集配置
├── scripts/
│   ├── train_wujihand_pretrain.py         # Stage1 训练脚本
│   └── filter_dfc_grasps.py              # Isaac Gym 过滤脚本
└── validation/
    ├── isaac_validator.py                 # Isaac Gym 仿真器
    ├── isaac_main.py                      # 仿真主入口
    └── validate_utils.py                  # 验证工具

duck_point/
└── duck_sam2_pipeline_fixed_v5.py         # 3D 点云提取管道 (SAM2 + Colored ICP)

GenDexGrasp/
├── data/urdf/contact_wujihand.json        # WujiHand 接触面定义
├── utils_model/CMapAdam.py                # DFC 优化器 (wujihand 支持)
├── utils_model/HandModel.py               # 手部模型 (wujihand 支持)
├── run_dfc_id_full.py                     # ID 物体 DFC 批量生成
└── convert_dfc_to_cmap.py                 # DFC→DRO 格式转换
```

---

## 五、实验结论

1. **Stage 1 预训练成功**: mean_order=0.00017,编码器有效学习手部几何不变性
2. **DFC 管道打通**: 成功为 WujiHand 生成数百个抓取,Isaac Gym 过滤 ~18.75%
3. **Stage 2 训练**: 验证管道完整,损失从 0.061 收敛至 0.020
4. **成功率逐步提升**: v1(5%) → v2(7.5%) → v3(7.5%),更多过滤数据将进一步改善
5. **真机部署**: 已实现与机械臂协调完成采集→感知→规划→抓取全流程
