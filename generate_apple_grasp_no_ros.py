"""
Run DRO/WujiHand apple grasp prediction without any ROS dependency.

This script keeps the algorithmic path from generate_apple_grasp.py:
load checkpoint -> load/normalize object point cloud -> create WujiHand model
-> DRO inference -> multilateration -> SE(3) link pose -> optimization.

It only prints and saves prediction results. It does not control hardware.
"""

import json
import os
from types import SimpleNamespace

import numpy as np
import torch

from model.network import create_network
from utils.hand_model import create_hand_model
from utils.multilateration import multilateration
from utils.optimization import create_problem, optimization, process_transform
from utils.se3_transform import compute_link_pose


CHECKPOINT_PATH = "ckpt/model/model_3robots.pth"
OBJECT_PC_PATH = "data/PointCloud/object/contactdb/apple.pt"
OUTPUT_PATH = "outputs/grasp_result_apple.json"
DEVICE = "cuda"

FRAME_ID = "object_normalized_or_code_actual_frame"
OBJECT_NAME = "apple"

JOINT_NAMES = [
    "right_finger1_joint1", "right_finger1_joint2", "right_finger1_joint3", "right_finger1_joint4",
    "right_finger2_joint1", "right_finger2_joint2", "right_finger2_joint3", "right_finger2_joint4",
    "right_finger3_joint1", "right_finger3_joint2", "right_finger3_joint3", "right_finger3_joint4",
    "right_finger4_joint1", "right_finger4_joint2", "right_finger4_joint3", "right_finger4_joint4",
    "right_finger5_joint1", "right_finger5_joint2", "right_finger5_joint3", "right_finger5_joint4",
]


def to_float_list(value):
    if value is None:
        return None
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        return value.astype(float).tolist()
    return value


def load_object_pc(device):
    try:
        object_data = torch.load(OBJECT_PC_PATH, map_location=device)
        if isinstance(object_data, dict):
            object_data = object_data["pc"]

        object_pc = object_data[:512, :3]
        centroid = torch.mean(object_pc, dim=0)
        object_pc = object_pc - centroid
        print(f"[object] Loaded point cloud: {OBJECT_PC_PATH}")
        print(f"[object] Centroid: {to_float_list(centroid)}")
        return object_pc, centroid
    except Exception as exc:
        print(f"[warning] Failed to load object point cloud: {exc}")
        print("[warning] Using a virtual random sphere. object_info.centroid will be null.")
        object_pc = torch.randn(512, 3, device=device) * 0.04
        return object_pc, None


def calculate_grasp_pose():
    print("[info] Calculating DRO/WujiHand grasp prediction without hardware output.")
    print(f"[config] checkpoint: {CHECKPOINT_PATH}")
    print(f"[config] object point cloud: {OBJECT_PC_PATH}")
    print(f"[config] device: {DEVICE}")

    device = torch.device(DEVICE)

    hand = create_hand_model("wujihand", device)
    net_config = SimpleNamespace(
        emb_dim=512,
        latent_dim=64,
        pretrain=None,
        center_pc=True,
        block_computing=True,
    )
    network = create_network(net_config, mode="validate").to(device)
    network.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    network.eval()

    object_pc, centroid = load_object_pc(device)

    initial_q = hand.get_initial_q()
    initial_base = torch.tensor([-0.12, 0.0, 0.02, 0.0, 0.0, 0.0], device=device)
    initial_q[:6] = initial_base
    initial_q[6:] = 0.1

    robot_pc = hand.get_transformed_links_pc(initial_q)[:, :3]
    with torch.no_grad():
        dro = network(robot_pc.unsqueeze(0), object_pc.unsqueeze(0))["dro"]

    mlat_pc = multilateration(dro, object_pc.unsqueeze(0))
    transform, _ = compute_link_pose(hand.links_pc, mlat_pc, is_train=False)
    optim_transform = process_transform(hand.pk_chain, transform)
    layer = create_problem(hand.pk_chain, optim_transform.keys())
    final_q = optimization(hand.pk_chain, layer, initial_q.unsqueeze(0), optim_transform)[0]

    final_q_np = final_q.detach().cpu().numpy()
    final_base = final_q_np[:6]
    final_fingers = final_q_np[6:]

    return final_q_np, final_base, final_fingers, centroid


def save_grasp_result(final_q, final_base, final_fingers, centroid):
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

    if centroid is None:
        print("[warning] object_info.centroid is unavailable and will be saved as null.")

    if len(final_fingers) != len(JOINT_NAMES):
        print(
            "[warning] finger target length does not match joint name length: "
            f"{len(final_fingers)} vs {len(JOINT_NAMES)}"
        )

    result = {
        "object_name": OBJECT_NAME,
        "frame_id": FRAME_ID,
        "note": "This pose is not robot-base EE pose yet. It is the DRO/WujiHand internal grasp pose.",
        "final_q": to_float_list(final_q),
        "final_base": {
            "meaning": "first 6 DoF, usually palm/handroot virtual pose",
            "position": to_float_list(final_base[:3]),
            "euler_xyz_rad": to_float_list(final_base[3:6]),
        },
        "final_fingers": {
            "joint_names": JOINT_NAMES,
            "joint_positions_rad": to_float_list(final_fingers),
        },
        "object_info": {
            "centroid": to_float_list(centroid),
            "unit": "m_or_code_actual_unit",
        },
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"[output] Saved grasp result JSON: {OUTPUT_PATH}")


def main():
    final_q, final_base, final_fingers, centroid = calculate_grasp_pose()

    np.set_printoptions(precision=6, suppress=True, linewidth=200)
    print("\n" + "=" * 80)
    print("DRO/WujiHand Apple Grasp Prediction")
    print("=" * 80)
    print("[final_q]")
    print(final_q)
    print("\n[final_base = final_q[:6]]")
    print(final_base)
    print("\n[final_fingers = final_q[6:]]")
    print(final_fingers)
    print("=" * 80)
    print("[note] This is an internal DRO/WujiHand grasp pose, not a robot-base EE target pose.")
    print(f"[note] frame_id: {FRAME_ID}")

    save_grasp_result(final_q, final_base, final_fingers, centroid)


if __name__ == "__main__":
    main()
