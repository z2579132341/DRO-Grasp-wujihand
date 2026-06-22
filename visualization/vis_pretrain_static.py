"""
Static visualization of WujiHand configuration-invariant pretraining results.
Generates PNG files reproducing Fig. 6 from the D(R,O) Grasp paper.

Usage:
    python visualization/vis_pretrain_static.py                          # default: latest checkpoint
    python visualization/vis_pretrain_static.py --epoch 10               # specific epoch
    python visualization/vis_pretrain_static.py --epoch 10 --num_views 4 # multi-angle
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import torch
import torch.nn.functional as F

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT_DIR)

from model.network import create_encoder_network
from data_utils.WujiPretrainDataset import WujiPretrainDataset
from utils.hand_model import create_hand_model


def find_latest_checkpoint(ckpt_dir):
    if not os.path.isdir(ckpt_dir):
        return None
    files = [
        os.path.join(ckpt_dir, f)
        for f in os.listdir(ckpt_dir)
        if f.startswith('epoch_') and f.endswith('.pth')
    ]
    if not files:
        return None
    files.sort(key=lambda x: os.path.getmtime(x), reverse=True)
    return files[0]


def set_axes_equal(ax):
    """Make axes of 3D plot have equal scale."""
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()
    x_range = x_limits[1] - x_limits[0]
    y_range = y_limits[1] - y_limits[0]
    z_range = z_limits[1] - z_limits[0]
    max_range = max(x_range, y_range, z_range) / 2.0
    mid_x = (x_limits[0] + x_limits[1]) / 2.0
    mid_y = (y_limits[0] + y_limits[1]) / 2.0
    mid_z = (z_limits[0] + z_limits[1]) / 2.0
    ax.set_xlim3d([mid_x - max_range, mid_x + max_range])
    ax.set_ylim3d([mid_y - max_range, mid_y + max_range])
    ax.set_zlim3d([mid_z - max_range, mid_z + max_range])


def draw_hand_wireframe(ax, vertices, faces, color='blue', alpha=0.15, linewidth=0.3):
    """Draw hand mesh as wireframe overlay."""
    for face in faces:
        tri = vertices[face]
        poly = plt.Polygon(tri[:, :2], closed=True, facecolor=color, alpha=alpha,
                           edgecolor=color, linewidth=linewidth)
    # Use plot_trisurf for proper 3D rendering
    ax.plot_trisurf(
        vertices[:, 0], vertices[:, 1], vertices[:, 2],
        triangles=faces,
        color=color, alpha=alpha, linewidth=linewidth,
        shade=False,
    )


def render_view(ax, pc_a, pc_b_vis, colors_a, colors_b, elev, azim,
                title_a, title_b, mean_order, diag_mean):
    """Render a single view angle."""
    ax.scatter(
        pc_a[:, 0], pc_a[:, 1], pc_a[:, 2],
        c=colors_a, s=8, marker='o', alpha=0.8, label='P^A (Grasp)'
    )
    ax.scatter(
        pc_b_vis[:, 0], pc_b_vis[:, 1], pc_b_vis[:, 2],
        c=colors_b, s=8, marker='^', alpha=0.8, label='P^B (Canonical)'
    )

    # Connect matched pairs with thin lines (subsample for clarity)
    stride = 8
    for i in range(0, pc_a.shape[0], stride):
        ax.plot(
            [pc_a[i, 0], pc_b_vis[i, 0]],
            [pc_a[i, 1], pc_b_vis[i, 1]],
            [pc_a[i, 2], pc_b_vis[i, 2]],
            color='gray', linewidth=0.15, alpha=0.3,
        )

    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(f'mo={mean_order:.4f}  diag_sim={diag_mean:.3f}  elev={elev}° azim={azim}°',
                 fontsize=9)
    set_axes_equal(ax)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--epoch', type=int, default=None)
    parser.add_argument('--num_views', type=int, default=2,
                        help='Number of view angles')
    parser.add_argument('--output', type=str, default=None,
                        help='Output directory (default: vis_output/)')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # --- Checkpoint ---
    if args.checkpoint:
        ckpt_path = args.checkpoint
    elif args.epoch is not None:
        ckpt_path = os.path.join(ROOT_DIR, 'output', 'pretrain_wujihand',
                                 'state_dict', f'epoch_{args.epoch}.pth')
    else:
        ckpt_dir = os.path.join(ROOT_DIR, 'output', 'pretrain_wujihand', 'state_dict')
        ckpt_path = find_latest_checkpoint(ckpt_dir)
    print(f"Checkpoint: {ckpt_path}")

    # --- Encoder ---
    encoder = create_encoder_network(emb_dim=512, pretrain=None)
    encoder.load_state_dict(torch.load(ckpt_path, map_location=device))
    encoder = encoder.to(device).eval()

    # --- Hand model ---
    hand = create_hand_model('wujihand', device=torch.device('cpu'))

    # --- Sample ---
    torch.manual_seed(args.seed)
    dataset = WujiPretrainDataset(
        num_samples=1, use_synthetic_data=False,
        num_points=512, link_num_points=512,
    )
    sample = dataset[0]
    pc_a = sample['robot_pc_1'].unsqueeze(0).to(device)
    pc_b = sample['robot_pc_2'].unsqueeze(0).to(device)

    # --- Encode ---
    with torch.no_grad():
        emb_a = encoder(pc_a - pc_a.mean(dim=1, keepdim=True))
        emb_b = encoder(pc_b - pc_b.mean(dim=1, keepdim=True))

    emb_a_n = F.normalize(emb_a, dim=2)
    emb_b_n = F.normalize(emb_b, dim=2)
    similarity = emb_a_n @ emb_b_n.transpose(1, 2)

    best_match = torch.argmax(similarity[0], dim=1)
    diag_sim = similarity[0].diagonal()
    order = (similarity[0] > diag_sim.unsqueeze(1)).sum(dim=1).float()
    mean_order = order.mean() / similarity.shape[-1]
    top1 = (best_match == torch.arange(512, device=device)).float().mean()

    print(f"Mean order: {mean_order:.4f}")
    print(f"Mean diagonal sim: {diag_sim.mean():.4f}")
    print(f"Top-1 is diagonal: {top1:.1%}")

    # --- Numpy arrays ---
    pc_a_np = pc_a[0].cpu().numpy()
    pc_b_np = pc_b[0].cpu().numpy()

    # Colors: Z-height on P^A
    z_values = pc_a_np[:, 2]
    z_norm = (z_values - z_values.min()) / (z_values.max() - z_values.min() + 1e-8)
    cmap = plt.get_cmap('rainbow')
    colors_a = cmap(z_norm)[:, :3]
    colors_b = colors_a[best_match.cpu().numpy()]

    # Offset for side-by-side
    offset = np.array([0.0, 0.25, 0.0])
    pc_b_vis = pc_b_np + offset

    # --- Get hand mesh ---
    torch.manual_seed(args.seed)
    dataset2 = WujiPretrainDataset(
        num_samples=1, use_synthetic_data=False,
        num_points=512, link_num_points=512,
    )
    grasp_q = dataset2._sample_grasp_q()
    canonical_q = hand.get_paper_canonical_q(grasp_q)
    canonical_q_offset = canonical_q.clone()
    canonical_q_offset[1] += 0.25

    hand_mesh_a = hand.get_trimesh_q(grasp_q)['visual']
    hand_mesh_b = hand.get_trimesh_q(canonical_q_offset)['visual']

    # --- Render ---
    output_dir = args.output or os.path.join(ROOT_DIR, 'vis_output')
    os.makedirs(output_dir, exist_ok=True)

    view_angles = [(30, -60), (0, -90), (90, -90), (30, 30)][:args.num_views]

    for idx, (elev, azim) in enumerate(view_angles):
        fig = plt.figure(figsize=(14, 8))
        ax = fig.add_subplot(111, projection='3d')

        render_view(ax, pc_a_np, pc_b_vis, colors_a, colors_b,
                     elev, azim, 'P^A (Grasp)', 'P^B (Canonical)',
                     mean_order, diag_sim.mean().item())

        # Add hand meshes
        for mesh, label in [(hand_mesh_a, 'Grasp'), (hand_mesh_b, 'Canonical')]:
            v = mesh.vertices
            f = mesh.faces
            ax.plot_trisurf(
                v[:, 0], v[:, 1], v[:, 2],
                triangles=f, color='lightblue', alpha=0.1,
                linewidth=0.1, shade=True,
            )

        out_path = os.path.join(output_dir, f'pretrain_view_{idx:02d}_elev{elev}_azim{azim}.png')
        fig.savefig(out_path, dpi=200, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        print(f"Saved: {out_path}")

    # --- Summary figure with metrics ---
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axis('off')
    summary_text = (
        f"Configuration-Invariant Pretraining Evaluation\n"
        f"{'=' * 50}\n\n"
        f"Checkpoint: {os.path.basename(ckpt_path)}\n"
        f"Seed: {args.seed}\n\n"
        f"Mean Order:              {mean_order:.4f}  (0 = perfect, 0.5 = random)\n"
        f"Mean Diagonal Sim:       {diag_sim.mean():.4f}\n"
        f"Top-1 Match is Diagonal: {top1:.1%}\n"
        f"Min Diagonal Sim:        {diag_sim.min():.4f}\n"
        f"Max Diagonal Sim:        {diag_sim.max():.4f}\n\n"
        f"Interpretation:\n"
        f"  mean_order < 0.05  →  encoder captures configuration invariance\n"
        f"  mean_order < 0.01  →  near-perfect point-level correspondence\n"
        f"  top1 > 70%         →  strong self-match\n"
    )
    ax.text(0.05, 0.95, summary_text, transform=ax.transAxes,
            fontsize=12, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    summary_path = os.path.join(output_dir, 'summary.png')
    fig.savefig(summary_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"Saved: {summary_path}")
    print(f"\nAll outputs saved to: {output_dir}/")


if __name__ == '__main__':
    main()
