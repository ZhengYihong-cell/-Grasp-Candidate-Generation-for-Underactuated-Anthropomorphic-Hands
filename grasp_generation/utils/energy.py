"""
Last modified date: 2025.12.17
Author: DexGraspNet Fixer
Description: energy functions (Fixed E_pen using Object SDF)
"""

import torch
import torch.nn.functional as F

def cal_energy(hand_model,
               object_model,
               w_dis=100.0,
               w_pen=100.0,
               w_spen=10.0,
               w_joints=1.0,
               w_fc=1.0,
               verbose=False):

    batch_size, n_contact, _ = hand_model.contact_points.shape
    device = object_model.device

    # -------------------------
    # E_dis: 接触点 -> 物体表面 (吸附)
    # -------------------------
    # 使用 ObjectModel 计算距离
    # ObjectModel 是 外负内正。
    # abs() 确保无论在内部还是外部，梯度都指向表面 (0)。
    distance, contact_normal = object_model.cal_distance(hand_model.contact_points)
    E_dis = distance.abs().mean(dim=-1).to(device)

    # -------------------------
    # E_fc: 力封闭 (保持不变)
    # -------------------------
    contact_normal = F.normalize(contact_normal, dim=-1, eps=1e-6)
    contact_normal_flat = contact_normal.reshape(batch_size, 1, 3 * n_contact)
    
    transformation_matrix = torch.tensor([[0, 0, 0, 0, 0, -1, 0, 1, 0],
                                          [0, 0, 1, 0, 0, 0, -1, 0, 0],
                                          [0, -1, 0, 1, 0, 0, 0, 0, 0]],
                                         dtype=torch.float, device=device)

    g = torch.cat([
        torch.eye(3, dtype=torch.float, device=device)
             .expand(batch_size, n_contact, 3, 3)
             .reshape(batch_size, 3 * n_contact, 3),
        (hand_model.contact_points @ transformation_matrix).view(batch_size, 3 * n_contact, 3),
    ], dim=2).float().to(device)

    wrench = contact_normal_flat @ g
    norm = torch.norm(wrench, dim=[1, 2])
    E_fc = (norm * norm) / float(n_contact * n_contact)

    # -------------------------
    # E_joints: 关节限制 (保持不变)
    # -------------------------
    E_joints = torch.sum((hand_model.hand_pose[:, 9:] > hand_model.joints_upper) *
                         (hand_model.hand_pose[:, 9:] - hand_model.joints_upper), dim=-1) + \
               torch.sum((hand_model.hand_pose[:, 9:] < hand_model.joints_lower) *
                         (hand_model.joints_lower - hand_model.hand_pose[:, 9:]), dim=-1)

    # -------------------------
    # E_pen: 穿透惩罚 (核心修正)
    # -------------------------
    # 逻辑：检测 "手表面点" 是否进入 "物体内部"。
    # 依据：debug_sdf_probe 证明 ObjectModel 在外部是负数(-)，在内部是正数(+)。
    
    # 1. 获取手表面点 (World Frame)
    hand_surface_points = hand_model.get_surface_points() # (B, N_hand, 3)
    
    # 2. 计算这些点到物体表面的 SDF
    dists_hand_to_obj, _ = object_model.cal_distance(hand_surface_points)
    
    # 3. 计算惩罚
    # 外部点 (dist < 0) -> relu -> 0 (无惩罚)
    # 内部点 (dist > 0) -> relu -> 正值 (有惩罚)
    E_pen = torch.relu(dists_hand_to_obj).mean(dim=-1)

    # -------------------------
    # E_spen: 自穿透 (保持不变)
    # -------------------------
    E_spen = hand_model.self_penetration()

    total = w_fc * E_fc + w_dis * E_dis + w_pen * E_pen + w_spen * E_spen + w_joints * E_joints

    if verbose:
        return total, E_fc, E_dis, E_pen, E_spen, E_joints
    else:
        return total