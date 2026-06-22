"""
Visualize WujiHand configuration-invariant pretraining results.

Reproduces Fig. 6 from the D(R,O) Grasp paper:
  - P^A (grasp configuration) and P^B (canonical/fully open)
  - Points colored by Z-height on P^A
  - P^B points colored by best-matching P^A index via cosine similarity
  - Good pretraining → same physical point has same color in both clouds

Usage:
    python visualization/vis_pretrain_wujihand.py                          # default: latest checkpoint
    python visualization/vis_pretrain_wujihand.py --epoch 10               # specific epoch
    python visualization/vis_pretrain_wujihand.py --checkpoint path.pth    # specific file
"""

import os
import sys
import argparse
import time
import numpy as np
import viser
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT_DIR)

from model.network import create_encoder_network
from data_utils.WujiPretrainDataset import WujiPretrainDataset
from utils.hand_model import create_hand_model


def find_latest_checkpoint(ckpt_dir):
    """Find the most recently modified epoch checkpoint."""
    if not os.path.isdir(ckpt_dir):
        return None
    files = [
        os.path.join(ckpt_dir, f)
        for f in os.listdir(ckpt_dir)
        if f.startswith('epoch_') and f.endswith('.pth')
    ]
    if not files:
        return None
    # Sort by modification time, newest first
    files.sort(key=lambda x: os.path.getmtime(x), reverse=True)
    return files[0]


def main():
    parser = argparse.ArgumentParser(description='Visualize WujiHand pretraining correspondence')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to encoder checkpoint (.pth). If not specified, uses latest.')
    parser.add_argument('--epoch', type=int, default=None,
                        help='Specific epoch number to load (e.g. 10)')
    parser.add_argument('--port', type=int, default=8080,
                        help='Viser server port (default: 8080)')
    parser.add_argument('--no_mesh', action='store_true',
                        help='Hide hand mesh, show only point clouds')
    parser.add_argument('--emb_dim', type=int, default=512)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # --- Resolve checkpoint ---
    if args.checkpoint:
        ckpt_path = args.checkpoint
    elif args.epoch is not None:
        ckpt_path = os.path.join(
            ROOT_DIR, 'output', 'pretrain_wujihand', 'state_dict',
            f'epoch_{args.epoch}.pth'
        )
    else:
        ckpt_dir = os.path.join(ROOT_DIR, 'output', 'pretrain_wujihand', 'state_dict')
        ckpt_path = find_latest_checkpoint(ckpt_dir)
        if ckpt_path is None:
            print("No checkpoint found. Please specify --checkpoint or --epoch.")
            return

    if not os.path.exists(ckpt_path):
        print(f"Checkpoint not found: {ckpt_path}")
        return
    print(f"Loading checkpoint: {ckpt_path}")

    # --- Load encoder ---
    encoder = create_encoder_network(emb_dim=args.emb_dim, pretrain=None)
    encoder.load_state_dict(torch.load(ckpt_path, map_location=device))
    encoder = encoder.to(device)
    encoder.eval()
    print("Encoder loaded.")

    # --- Load WujiHand model (CPU for mesh rendering) ---
    hand = create_hand_model('wujihand', device=torch.device('cpu'))

    # --- Get sample pair with fixed seed ---
    torch.manual_seed(42)
    dataset = WujiPretrainDataset(
        num_samples=1,
        use_synthetic_data=False,
        num_points=512,
        link_num_points=512,
    )
    sample = dataset[0]
    pc_a = sample['robot_pc_1'].unsqueeze(0).to(device)  # P^A: grasp
    pc_b = sample['robot_pc_2'].unsqueeze(0).to(device)  # P^B: canonical

    print(f"P^A (grasp) range: X[{pc_a[0,:,0].min():.3f},{pc_a[0,:,0].max():.3f}] "
          f"Y[{pc_a[0,:,1].min():.3f},{pc_a[0,:,1].max():.3f}] "
          f"Z[{pc_a[0,:,2].min():.3f},{pc_a[0,:,2].max():.3f}]")

    # --- Encode both point clouds ---
    with torch.no_grad():
        pc_a_centered = pc_a - pc_a.mean(dim=1, keepdim=True)
        pc_b_centered = pc_b - pc_b.mean(dim=1, keepdim=True)
        emb_a = encoder(pc_a_centered)
        emb_b = encoder(pc_b_centered)

    # --- Cosine similarity ---
    emb_a_norm = F.normalize(emb_a, dim=2)
    emb_b_norm = F.normalize(emb_b, dim=2)
    similarity = emb_a_norm @ emb_b_norm.transpose(1, 2)

    best_match = torch.argmax(similarity[0], dim=1)
    diag_sim = similarity[0].diagonal()
    order = (similarity[0] > diag_sim.unsqueeze(1)).sum(dim=1).float()
    mean_order = order.mean() / similarity.shape[-1]

    print(f"Mean order: {mean_order:.4f}  (0=perfect, 0.5=random)")
    print(f"Mean diagonal similarity: {diag_sim.mean():.4f}")

    # --- Color mapping: Z-height on P^A → rainbow ---
    pc_a_np = pc_a[0].cpu().numpy()
    pc_b_np = pc_b[0].cpu().numpy()

    z_values = pc_a_np[:, 2]
    z_norm = (z_values - z_values.min()) / (z_values.max() - z_values.min() + 1e-8)
    cmap = plt.get_cmap('rainbow')
    colors_a_float = cmap(z_norm)[:, :3]

    # Convert to uint8 for viser
    colors_a_uint8 = (colors_a_float * 255).astype(np.uint8)
    colors_b_float = colors_a_float[best_match.cpu().numpy()]
    colors_b_uint8 = (colors_b_float * 255).astype(np.uint8)

    # --- Offset P^B for side-by-side view ---
    offset = np.array([0.0, 0.25, 0.0])
    pc_b_vis = pc_b_np + offset

    # --- Scene bounding box for camera ---
    all_points = np.vstack([pc_a_np, pc_b_vis])
    scene_center = all_points.mean(axis=0)
    scene_extent = np.linalg.norm(all_points.max(axis=0) - all_points.min(axis=0))
    point_size = scene_extent / 200  # adaptive point size

    print(f"Scene center: {scene_center}, extent: {scene_extent:.3f}, point_size: {point_size:.5f}")

    # --- Launch viser server ---
    server = viser.ViserServer(host='127.0.0.1', port=args.port)

    # Set initial camera position
    server.scene.reset()
    server.scene.add_frame(
        '/origin',
        wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        position=np.array([0.0, 0.0, 0.0]),
        axes_length=0.05,
        axes_radius=0.002,
    )

    # P^A point cloud (grasp)
    server.scene.add_point_cloud(
        '/pca_grasp',
        points=pc_a_np,
        point_size=point_size,
        point_shape='circle',
        colors=colors_a_uint8,
    )

    # P^B point cloud (canonical)
    server.scene.add_point_cloud(
        '/pcb_canonical',
        points=pc_b_vis,
        point_size=point_size,
        point_shape='circle',
        colors=colors_b_uint8,
    )

    # Labels
    server.scene.add_label(
        '/label_a', 'P^A (Grasp)',
        position=pc_a_np.mean(axis=0) + np.array([0, 0, 0.06]),
    )
    server.scene.add_label(
        '/label_b', 'P^B (Canonical)',
        position=pc_b_vis.mean(axis=0) + np.array([0, 0, 0.06]),
    )

    if not args.no_mesh:
        # Re-generate same grasps to get q values
        torch.manual_seed(42)
        dataset2 = WujiPretrainDataset(
            num_samples=1,
            use_synthetic_data=False,
            num_points=512,
            link_num_points=512,
        )
        grasp_q = dataset2._sample_grasp_q()
        canonical_q = hand.get_paper_canonical_q(grasp_q)

        canonical_q_offset = canonical_q.clone()
        canonical_q_offset[1] += 0.25

        robot_trimesh = hand.get_trimesh_q(grasp_q)['visual']
        server.scene.add_mesh_simple(
            '/hand_grasp',
            robot_trimesh.vertices,
            robot_trimesh.faces,
            color=(102, 192, 255),
            opacity=0.2,
        )

        robot_trimesh = hand.get_trimesh_q(canonical_q_offset)['visual']
        server.scene.add_mesh_simple(
            '/hand_canonical',
            robot_trimesh.vertices,
            robot_trimesh.faces,
            color=(102, 192, 255),
            opacity=0.2,
        )
        print("Hand meshes added (semi-transparent blue).")

    print(f"\nOpen http://127.0.0.1:{args.port} in your browser")
    print(f"Left  (P^A): Grasp configuration,  colored by Z-height (rainbow)")
    print(f"Right (P^B): Canonical (open) hand, colored by best-matching P^A point")
    print(f"Mean Order = {mean_order:.4f} | Mean Diagonal Sim = {diag_sim.mean():.4f}")
    print(f"GOOD pretraining → same physical point = same color in both clouds")
    print(f"Press Ctrl+C to stop.")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nDone.")


if __name__ == '__main__':
    main()
