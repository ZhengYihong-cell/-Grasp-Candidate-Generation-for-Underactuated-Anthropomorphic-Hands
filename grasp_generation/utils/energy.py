"""
Last modified date: 2025.12.23
Author: DexGraspNet Fixer
Description: energy functions (Added E_opp for Thumb Opposition + Sum Pen + Strict Limits)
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
               w_opp=1.0,  # [新增] 对指约束权重
               verbose=False):

    batch_size, n_contact, _ = hand_model.contact_points.shape
    device = object_model.device

    # -------------------------
    # E_dis: 接触点 -> 物体表面 (吸附)
    # -------------------------
    distance, contact_normal = object_model.cal_distance(hand_model.contact_points)
    E_dis = distance.abs().mean(dim=-1).to(device)

    # -------------------------
    # E_fc: 力封闭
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
    # E_opp: 对指约束 (Opposition Constraint) - [关键新增]
    # -------------------------
    # 目标：让拇指的接触法线方向 与 其他手指接触法线方向 相反。
    # 拇指法线平均向量 d_thumb, 四指法线平均向量 d_other.
    # cos_sim(d_thumb, d_other) 应该接近 -1.
    # Loss = 1 + cos_sim (范围 0~2, 0最好)
    
    # 1. 确定哪些接触点属于拇指
    # contact_point_indices: (B, N)
    # global_index_to_link_index: (Total_Candidates,)
    link_indices = hand_model.global_index_to_link_index[hand_model.contact_point_indices] # (B, N)
    
    # 判断是否在 thumb_link_indices 中
    # (B, N, 1) == (1, 1, num_thumb_links) -> any dim -1
    is_thumb = (link_indices.unsqueeze(-1) == hand_model.thumb_link_indices.view(1, 1, -1)).any(dim=-1) # (B, N)
    
    # 2. 分离法线
    # 避免除以 0, 加 eps
    thumb_sum = (contact_normal * is_thumb.unsqueeze(-1)).sum(dim=1)
    thumb_count = is_thumb.sum(dim=1, keepdim=True).clamp(min=1.0)
    thumb_dir = F.normalize(thumb_sum / thumb_count, dim=-1) # (B, 3)
    
    other_sum = (contact_normal * (~is_thumb).unsqueeze(-1)).sum(dim=1)
    other_count = (~is_thumb).sum(dim=1, keepdim=True).clamp(min=1.0)
    other_dir = F.normalize(other_sum / other_count, dim=-1) # (B, 3)
    
    # 3. 计算 Cosine 相似度 Loss
    # 我们希望 dot product = -1 (反向)
    # E_opp = 1 + (u . v)
    dot_prod = (thumb_dir * other_dir).sum(dim=-1)
    E_opp = 1.0 + dot_prod # Best: 0, Worst: 2

    # -------------------------
    # E_joints: 关节限制 (Strict Mode)
    # -------------------------
    current_joints = hand_model.current_full_joints 
    lower_limits = hand_model.full_joints_lower
    upper_limits = hand_model.full_joints_upper
    
    E_joints = torch.sum((current_joints > upper_limits) * (current_joints - upper_limits), dim=-1) + \
               torch.sum((current_joints < lower_limits) * (lower_limits - current_joints), dim=-1)

    # -------------------------
    # E_pen: 穿透惩罚 (Sum Mode)
    # -------------------------
    hand_surface_points = hand_model.get_surface_points()
    dists_hand_to_obj, _ = object_model.cal_distance(hand_surface_points)
    E_pen = torch.relu(dists_hand_to_obj).sum(dim=-1)

    # -------------------------
    # E_spen: 自穿透
    # -------------------------
    E_spen = hand_model.self_penetration()

    total = w_fc * E_fc + w_dis * E_dis + w_pen * E_pen + w_spen * E_spen + w_joints * E_joints + w_opp * E_opp

    if verbose:
        return total, E_fc, E_dis, E_pen, E_spen, E_joints, E_opp
    else:
        return total