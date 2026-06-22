import trimesh
import torch
import numpy as np
import os

# --- 配置参数 ---
INPUT_STL = "ball.stl"
OUTPUT_PT = "ball.pt"
TARGET_NUM_POINTS = 512  # 根据 apple.pt 的结果，必须是 512
# ----------------

def generate_6ch_pointcloud():
    print(f"正在读取 {INPUT_STL} ...")
    mesh = trimesh.load(INPUT_STL)

    # 兼容性处理：如果加载进来是 Scene 对象，则合并成一个 Mesh
    if isinstance(mesh, trimesh.Scene):
        print("检测到 Scene，正在合并 Mesh...")
        mesh = trimesh.util.concatenate(mesh.dump())
        
    print("正在进行单位转换: mm -> m (scale 0.001)")
    mesh.apply_scale(0.001)

    print(f"正在采样 {TARGET_NUM_POINTS} 个点 (包含法向量)...")
    
    # 1. 表面采样
    # sample_surface 返回两个值：(采样点的坐标, 采样点所在的三角面片索引)
    points, face_indices = trimesh.sample.sample_surface(mesh, TARGET_NUM_POINTS)
    
    # 2. 获取法向量
    # 我们利用 face_indices 找到对应的面法向量
    # 注意：这是面法向量，不是平滑的顶点法向量，但对于抓取任务通常足够好
    normals = mesh.face_normals[face_indices]

    # 3. 拼接数据 (N, 3) + (N, 3) -> (N, 6)
    # 前3列是 XYZ，后3列是 NxNyNz
    combined_data = np.hstack([points, normals])

    # 4. 转换为 PyTorch Tensor (Float32)
    point_cloud_tensor = torch.from_numpy(combined_data).float()

    # 5. 验证形状
    print(f"生成的 Tensor 形状: {point_cloud_tensor.shape}")
    if point_cloud_tensor.shape == (512, 6):
        print("✅ 形状正确！")
    else:
        print("❌ 形状不对，请检查代码！")

    # 6. 保存
    torch.save(point_cloud_tensor, OUTPUT_PT)
    print(f"文件已保存至: {os.path.abspath(OUTPUT_PT)}")

if __name__ == "__main__":
    generate_6ch_pointcloud()