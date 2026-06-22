"""
Interactive HTML visualization of WujiHand pretraining correspondence.
Reproduces Fig. 6 from the D(R,O) Grasp paper using plotly.
Outputs a self-contained HTML file that works in any browser.

Usage:
    python visualization/vis_pretrain_html.py                          # default: latest checkpoint
    python visualization/vis_pretrain_html.py --epoch 10
    python visualization/vis_pretrain_html.py --epoch 10 --port 8080  # auto-open browser
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import plotly.graph_objects as go
from plotly.subplots import make_subplots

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


def get_mesh_trace(vertices, faces, color='lightblue', opacity=0.25, name='hand'):
    """Create a plotly Mesh3d trace from vertices and faces."""
    return go.Mesh3d(
        x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
        i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
        color=color, opacity=opacity,
        flatshading=True,
        name=name,
        showlegend=True,
        hoverinfo='skip',
        lighting=dict(
            ambient=0.5, diffuse=0.5,
            specular=0.2, roughness=0.5,
        ),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--epoch', type=int, default=None)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--no_mesh', action='store_true')
    parser.add_argument('--output', type=str, default=None)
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

    # Colors: Z-height on P^A → rainbow → hex strings
    z_values = pc_a_np[:, 2]
    z_norm = (z_values - z_values.min()) / (z_values.max() - z_values.min() + 1e-8)

    # HSL colormap: hue goes from red (0) through rainbow to violet (270)
    def z_to_rgb(z):
        """Map z in [0,1] to RGB via HSL (hue from 0 to 270)."""
        import colorsys
        hue = (1.0 - z) * 0.75  # [0, 0.75] → violet to red
        return colorsys.hls_to_rgb(hue, 0.5, 0.7)

    colors_a_rgb = np.array([z_to_rgb(z) for z in z_norm])
    colors_b_rgb = colors_a_rgb[best_match.cpu().numpy()]

    # To hex strings for plotly
    def rgb_to_hex(rgb):
        return '#{:02x}{:02x}{:02x}'.format(
            int(np.clip(rgb[0] * 255, 0, 255)),
            int(np.clip(rgb[1] * 255, 0, 255)),
            int(np.clip(rgb[2] * 255, 0, 255)),
        )

    colors_a_hex = np.array([rgb_to_hex(c) for c in colors_a_rgb])
    colors_b_hex = np.array([rgb_to_hex(c) for c in colors_b_rgb])

    # Offset P^B
    offset = np.array([0.0, 0.22, 0.0])
    pc_b_vis = pc_b_np + offset

    # --- Build plotly traces ---
    traces = []

    # P^A point cloud
    traces.append(go.Scatter3d(
        x=pc_a_np[:, 0], y=pc_a_np[:, 1], z=pc_a_np[:, 2],
        mode='markers',
        marker=dict(size=3, color=colors_a_hex, symbol='circle'),
        name="P^A (Grasp)",
        legendgroup='pca',
        showlegend=True,
    ))

    # P^B point cloud
    traces.append(go.Scatter3d(
        x=pc_b_vis[:, 0], y=pc_b_vis[:, 1], z=pc_b_vis[:, 2],
        mode='markers',
        marker=dict(size=3, color=colors_b_hex, symbol='circle'),
        name="P^B (Canonical, matched color)",
        legendgroup='pcb',
        showlegend=True,
    ))

    # Connection lines (subsample)
    stride = 16
    for i in range(0, pc_a_np.shape[0], stride):
        traces.append(go.Scatter3d(
            x=[pc_a_np[i, 0], pc_b_vis[i, 0]],
            y=[pc_a_np[i, 1], pc_b_vis[i, 1]],
            z=[pc_a_np[i, 2], pc_b_vis[i, 2]],
            mode='lines',
            line=dict(color='gray', width=0.5),
            showlegend=False,
            hoverinfo='skip',
        ))

    # Hand meshes
    if not args.no_mesh:
        torch.manual_seed(args.seed)
        dataset2 = WujiPretrainDataset(
            num_samples=1, use_synthetic_data=False,
            num_points=512, link_num_points=512,
        )
        grasp_q = dataset2._sample_grasp_q()
        canonical_q = hand.get_paper_canonical_q(grasp_q)
        canonical_q_offset = canonical_q.clone()
        canonical_q_offset[1] += 0.22

        mesh_a = hand.get_trimesh_q(grasp_q)['visual']
        mesh_b = hand.get_trimesh_q(canonical_q_offset)['visual']

        traces.append(get_mesh_trace(
            mesh_a.vertices, mesh_a.faces,
            color='lightblue', opacity=0.25, name='Hand (Grasp)',
        ))
        traces.append(get_mesh_trace(
            mesh_b.vertices, mesh_b.faces,
            color='lightcoral', opacity=0.25, name='Hand (Canonical)',
        ))

    # --- Figure ---
    fig = go.Figure(data=traces)

    title = (
        f"Configuration-Invariant Pretraining — {os.path.basename(ckpt_path)}"
        f" | mean_order={mean_order:.4f} | diag_sim={diag_sim.mean():.4f} | top1={top1:.1%}"
    )

    fig.update_layout(
        title=dict(text=title, font=dict(size=14)),
        scene=dict(
            xaxis_title='X',
            yaxis_title='Y',
            zaxis_title='Z',
            aspectmode='data',
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.0)),
        ),
        legend=dict(x=0.01, y=0.99, bgcolor='rgba(255,255,255,0.8)'),
        margin=dict(l=0, r=0, b=0, t=40),
        height=700,
    )

    # Add annotation for color meaning
    fig.add_annotation(
        text=(
            "Color source: P^A Z-height (violet=low, red=high)<br>"
            "P^B points colored by best-matching P^A index via cosine similarity<br>"
            "GOOD pretraining: same physical point = same color in both clouds"
        ),
        xref='paper', yref='paper', x=0.5, y=0.01,
        showarrow=False, font=dict(size=10, color='gray'),
        align='center',
    )

    # --- Save ---
    output_dir = args.output or os.path.join(ROOT_DIR, 'vis_output')
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, 'pretrain_wujihand.html')
    fig.write_html(out_path, include_plotlyjs='cdn', full_html=True)
    print(f"\nSaved: {out_path}")
    print(f"Open this file in any browser (no server needed).")


if __name__ == '__main__':
    main()
