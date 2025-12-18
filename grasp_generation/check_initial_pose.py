#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
check_initial_poses.py

用途：
- 仅执行 initialize_convex_hull，不进行任何优化。
- 计算并打印初始状态的能量 (E_pen, E_dis, etc.)。
- 保存结果用于可视化，验证初始位置是否合理。
"""

import os
import argparse
import numpy as np
import torch
import transforms3d

from utils.hand_model import HandModel
from utils.object_model import ObjectModel
from utils.initializations import initialize_convex_hull
from utils.energy import cal_energy
from utils.rot6d import robust_compute_rotation_matrix_from_ortho6d

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--object_code", type=str, default="sem-Bottle-437678d4bc6be981c8724d5673a063a6")
    
    # 这里的参数要和 main_o7.py 保持一致，以复现问题
    parser.add_argument("--n_contact", type=int, default=512)
    parser.add_argument("--distance_lower", type=float, default=0.02)
    parser.add_argument("--distance_upper", type=float, default=0.15)
    parser.add_argument("--theta_lower", type=float, default=-3.14 / 6)
    parser.add_argument("--theta_upper", type=float, default= 3.14 / 6)
    parser.add_argument("--jitter_strength", type=float, default=0.1)

    # 权重 (用于计算能量值供参考)
    parser.add_argument("--w_dis", type=float, default=20.0)
    parser.add_argument("--w_pen", type=float, default=5000.0)
    parser.add_argument("--w_spen", type=float, default=1000.0)
    parser.add_argument("--w_joints", type=float, default=1.0)
    parser.add_argument("--w_fc", type=float, default=0.01)

    args = parser.parse_args()

    # Device
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Seed
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print(f"🚀 正在检查初始化 (Batch Size: {args.batch_size})...")

    # Load Models
    hand_model = HandModel(
        mjcf_path="mjcf/o7_right/o7_right_mjcf.xml",
        mesh_path="mjcf/o7_right/meshes",
        contact_points_path="mjcf/o7_right/contact_points_o7.json",
        penetration_points_path="mjcf/o7_right/penetration_points_o7.json",
        n_surface_points=2000,
        device=device,
    )
    
    object_model = ObjectModel(
        data_root_path="../data/meshdata",
        batch_size_each=args.batch_size,
        num_samples=2000,
        device=device,
    )
    object_model.initialize([args.object_code])

    # ---- 1. 执行初始化 ----
    print("🎲 Calling initialize_convex_hull...")
    initialize_convex_hull(hand_model, object_model, args)

    # ---- 2. 计算初始能量 ----
    print("⚡ Calculating Initial Energy...")
    weight_dict = {
        "w_dis": args.w_dis,
        "w_pen": args.w_pen,
        "w_spen": args.w_spen,
        "w_joints": args.w_joints,
        "w_fc": args.w_fc,
    }
    
    with torch.no_grad():
        energy, E_fc, E_dis, E_pen, E_spen, E_joints = cal_energy(
            hand_model, object_model, verbose=True, **weight_dict
        )

    # ---- 3. 打印详细报告 ----
    print("\n" + "="*60)
    print(f"📊 初始状态报告 (w_pen={args.w_pen}, w_dis={args.w_dis})")
    print("="*60)
    print(f"{'Idx':<4} | {'E_pen (Raw)':<12} | {'E_dis (Raw)':<12} | {'Total Energy':<12} | {'Status'}")
    print("-" * 60)

    E_pen_np = E_pen.cpu().numpy()
    E_dis_np = E_dis.cpu().numpy()
    Energy_np = energy.cpu().numpy()

    for i in range(args.batch_size):
        # 简单的状态判断：E_pen > 0.005 认为穿透较大
        status = "🔴 Deep Pen" if E_pen_np[i] > 0.02 else ("🟠 Some Pen" if E_pen_np[i] > 0.005 else "🟢 OK")
        print(f"{i:<4} | {E_pen_np[i]:<12.6f} | {E_dis_np[i]:<12.6f} | {Energy_np[i]:<12.2f} | {status}")

    print("="*60)
    print(f"平均穿透 E_pen: {E_pen_np.mean():.6f}")
    print(f"平均距离 E_dis: {E_dis_np.mean():.6f}")
    print("="*60)

    # ---- 4. 保存用于可视化 ----
    # 构造兼容 visualize 脚本的格式
    translation_names = ["WRJTx", "WRJTy", "WRJTz"]
    rot_names = ["WRJRx", "WRJRy", "WRJRz"]
    joint_names = [
        "thumb_cmc_roll", "thumb_cmc_yaw", "thumb_cmc_pitch",
        "thumb_mcp", "thumb_ip",
        "index_mcp_pitch", "index_pip", "index_dip",
        "middle_mcp_pitch", "middle_pip", "middle_dip",
        "ring_mcp_pitch", "ring_pip", "ring_dip",
        "pinky_mcp_pitch", "pinky_pip", "pinky_dip",
    ]

    data_list = []
    # 获取 hand_pose
    hand_pose = hand_model.hand_pose.detach().cpu()

    for j in range(args.batch_size):
        idx = j # 这里 batch_size_each 就是 total (因为只有1个物体)
        scale = object_model.object_scale_tensor[0][j].item()
        
        curr_pose = hand_pose[idx]
        
        qpos = dict(zip(joint_names, curr_pose[9:].tolist()))
        rot_mat = robust_compute_rotation_matrix_from_ortho6d(curr_pose[3:9].unsqueeze(0))[0]
        euler = transforms3d.euler.mat2euler(rot_mat, axes="sxyz")
        qpos.update(dict(zip(rot_names, euler)))
        qpos.update(dict(zip(translation_names, curr_pose[:3].tolist())))

        data_list.append(
            dict(
                scale=float(scale),
                qpos=qpos,
                hand_pose=curr_pose.numpy(), 
                energy=float(Energy_np[idx]),
                E_pen=float(E_pen_np[idx]),
                E_dis=float(E_dis_np[idx])
            )
        )

    # 保存路径：直接存在 experiments/o7_init_sync/latest/results/ 下
    # 名字叫 <object_code>_init_check.npy
    save_dir = os.path.join("..", "data", "experiments", "o7_init_sync", "latest", "results")
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"{args.object_code}_init_check.npy")
    
    np.save(save_path, data_list, allow_pickle=True)
    print(f"\n💾 初始状态已保存至: {save_path}")
    print(f"👉 运行可视化: python3 visualize_o7_contacts.py --results_npy {save_path} --idx 0 --show_candidates")

if __name__ == "__main__":
    main()