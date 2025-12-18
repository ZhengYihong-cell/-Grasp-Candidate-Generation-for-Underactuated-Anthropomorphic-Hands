# """
# Last modified date: 2023.02.23 (Modified for O7 Hand)
# Author: Jialiang Zhang, Ruicheng Wang (Modified by Gemini)
# Description: initializations
# """

# import torch
# import transforms3d
# import math
# import pytorch3d.structures
# import pytorch3d.ops
# import trimesh as tm
# import numpy as np
# import torch.nn.functional

# def initialize_convex_hull(hand_model, object_model, args):
#     """
#     Initialize grasp translation, rotation, joint angles, and contact point indices
#     """
#     device = hand_model.device
#     n_objects = len(object_model.object_mesh_list)
#     batch_size_each = object_model.batch_size_each
#     total_batch_size = n_objects * batch_size_each

#     translation = torch.zeros([total_batch_size, 3], dtype=torch.float, device=device)
#     rotation = torch.zeros([total_batch_size, 3, 3], dtype=torch.float, device=device)

#     # --- [关键配置] O7 手腕到手心的偏移量 ---
#     # 因为是手心去贴物体，这个距离是“手腕中心”到“手掌表面”的垂直距离。
#     # O7 手掌较薄，设为 5cm (0.05m) 比较合适。
#     HAND_BASE_OFFSET = 0.09

#     for i in range(n_objects):
        
#         # get inflated convex hull
#         mesh_origin = object_model.object_mesh_list[i].convex_hull
#         vertices = mesh_origin.vertices.copy()
#         faces = mesh_origin.faces
#         vertices *= object_model.object_scale_tensor[i].max().item()
        
#         mesh_origin = tm.Trimesh(vertices, faces, validate=True)
        
#         vertices += 0.2 * vertices / np.linalg.norm(vertices, axis=1, keepdims=True)
#         mesh = tm.Trimesh(vertices=vertices, faces=faces).convex_hull
#         vertices = torch.tensor(mesh.vertices, dtype=torch.float, device=device)
#         faces = torch.tensor(mesh.faces, dtype=torch.float, device=device)
#         mesh_pytorch3d = pytorch3d.structures.Meshes(vertices.unsqueeze(0), faces.unsqueeze(0))

#         # sample points
#         dense_point_cloud = pytorch3d.ops.sample_points_from_meshes(mesh_pytorch3d, num_samples=100 * batch_size_each)
#         p = pytorch3d.ops.sample_farthest_points(dense_point_cloud, K=batch_size_each)[0][0]
#         closest_points, _, _ = mesh_origin.nearest.on_surface(p.detach().cpu().numpy())
#         closest_points = torch.tensor(closest_points, dtype=torch.float, device=device)
#         n = (closest_points - p) / (closest_points - p).norm(dim=1).unsqueeze(1)

#         # sample parameters
#         distance = args.distance_lower + (args.distance_upper - args.distance_lower) * torch.rand([batch_size_each], dtype=torch.float, device=device)
        
#         deviate_theta = (math.pi / 6) * torch.rand([batch_size_each], dtype=torch.float, device=device)
#         process_theta = 2 * math.pi * torch.rand([batch_size_each], dtype=torch.float, device=device)
#         rotate_theta = 2 * math.pi * torch.rand([batch_size_each], dtype=torch.float, device=device)

#         # solve transformation
#         rotation_local = torch.zeros([batch_size_each, 3, 3], dtype=torch.float, device=device)
#         rotation_global = torch.zeros([batch_size_each, 3, 3], dtype=torch.float, device=device)

#         for j in range(batch_size_each):
#             rotation_local[j] = torch.tensor(transforms3d.euler.euler2mat(process_theta[j], deviate_theta[j], rotate_theta[j], axes='rzxz'), dtype=torch.float, device=device)
#             rotation_global[j] = torch.tensor(transforms3d.euler.euler2mat(math.atan2(n[j, 1], n[j, 0]) - math.pi / 2, -math.acos(n[j, 2]), 0, axes='rzxz'), dtype=torch.float, device=device)
        
#         # --- [终极修正] O7 旋转修正 ---
#         # 目标：将手心 (红色 +X) 对准算法的抓取轴 (+Z)。
#         # 操作：绕 Y 轴旋转 -90 度 (-pi/2)。
#         # 结果：X 轴 -> Z 轴 (手心面向物体)
#         rotation_hand = torch.tensor(
#             transforms3d.euler.euler2mat(0, -np.pi / 2, 0, axes='sxyz'), 
#             dtype=torch.float, 
#             device=device
#         )
        
#         final_rotation = rotation_global @ rotation_local @ rotation_hand
#         rotation[i * batch_size_each: (i + 1) * batch_size_each] = final_rotation

#         # O7 平移修正
#         unit_z = torch.tensor([0, 0, 1], dtype=torch.float, device=device).reshape(1, 3, 1)
#         grasp_direction = (final_rotation @ unit_z).squeeze(2)
#         translation[i * batch_size_each: (i + 1) * batch_size_each] = p - (distance.unsqueeze(1) + HAND_BASE_OFFSET) * grasp_direction
    
#     # initialize joint angles
#     joint_angles_mu = torch.zeros(hand_model.n_dofs, dtype=torch.float, device=device) + 0.2
    
#     joint_angles_sigma = args.jitter_strength * (hand_model.joints_upper - hand_model.joints_lower)
#     joint_angles = torch.zeros([total_batch_size, hand_model.n_dofs], dtype=torch.float, device=device)
#     for i in range(hand_model.n_dofs):
#         torch.nn.init.trunc_normal_(joint_angles[:, i], joint_angles_mu[i], joint_angles_sigma[i], hand_model.joints_lower[i] - 1e-6, hand_model.joints_upper[i] + 1e-6)

#     hand_pose = torch.cat([
#         translation,
#         rotation.transpose(1, 2)[:, :2].reshape(-1, 6),
#         joint_angles
#     ], dim=1)
#     hand_pose.requires_grad_()

#     # initialize contact point indices
#     if hand_model.n_contact_candidates > 0:
#         contact_point_indices = torch.randint(hand_model.n_contact_candidates, size=[total_batch_size, args.n_contact], device=device)
#     else:
#         contact_point_indices = None

#     hand_model.set_parameters(hand_pose, contact_point_indices)
"""
Last modified date: 2025.12.17
Author: Jialiang Zhang, Ruicheng Wang (Modified for O7)
Description: initializations (Fixed Finger Uniformity)
"""

import torch
import transforms3d
import math
import pytorch3d.structures
import pytorch3d.ops
import trimesh as tm
import numpy as np
import torch.nn.functional

def initialize_convex_hull(hand_model, object_model, args):
    """
    Initialize grasp translation, rotation, joint angles, and contact point indices
    """
    device = hand_model.device
    n_objects = len(object_model.object_mesh_list)
    batch_size_each = object_model.batch_size_each
    total_batch_size = n_objects * batch_size_each

    translation = torch.zeros([total_batch_size, 3], dtype=torch.float, device=device)
    rotation = torch.zeros([total_batch_size, 3, 3], dtype=torch.float, device=device)

    # --- [关键配置] O7 手腕到手心的偏移量 ---
    # 之前测试 0.09 太远，0.05 太近穿透。
    # 0.06 是比较安全的“软着陆”距离。
    HAND_BASE_OFFSET = 0.06

    for i in range(n_objects):
        
        # get inflated convex hull
        mesh_origin = object_model.object_mesh_list[i].convex_hull
        vertices = mesh_origin.vertices.copy()
        faces = mesh_origin.faces
        vertices *= object_model.object_scale_tensor[i].max().item()
        
        mesh_origin = tm.Trimesh(vertices, faces, validate=True)
        
        vertices += 0.2 * vertices / np.linalg.norm(vertices, axis=1, keepdims=True)
        mesh = tm.Trimesh(vertices=vertices, faces=faces).convex_hull
        vertices = torch.tensor(mesh.vertices, dtype=torch.float, device=device)
        faces = torch.tensor(mesh.faces, dtype=torch.float, device=device)
        mesh_pytorch3d = pytorch3d.structures.Meshes(vertices.unsqueeze(0), faces.unsqueeze(0))

        # sample points
        dense_point_cloud = pytorch3d.ops.sample_points_from_meshes(mesh_pytorch3d, num_samples=100 * batch_size_each)
        p = pytorch3d.ops.sample_farthest_points(dense_point_cloud, K=batch_size_each)[0][0]
        closest_points, _, _ = mesh_origin.nearest.on_surface(p.detach().cpu().numpy())
        closest_points = torch.tensor(closest_points, dtype=torch.float, device=device)
        n = (closest_points - p) / (closest_points - p).norm(dim=1).unsqueeze(1)

        # sample parameters
        distance = args.distance_lower + (args.distance_upper - args.distance_lower) * torch.rand([batch_size_each], dtype=torch.float, device=device)
        
        deviate_theta = (math.pi / 6) * torch.rand([batch_size_each], dtype=torch.float, device=device)
        process_theta = 2 * math.pi * torch.rand([batch_size_each], dtype=torch.float, device=device)
        rotate_theta = 2 * math.pi * torch.rand([batch_size_each], dtype=torch.float, device=device)

        # solve transformation
        rotation_local = torch.zeros([batch_size_each, 3, 3], dtype=torch.float, device=device)
        rotation_global = torch.zeros([batch_size_each, 3, 3], dtype=torch.float, device=device)

        for j in range(batch_size_each):
            rotation_local[j] = torch.tensor(transforms3d.euler.euler2mat(process_theta[j], deviate_theta[j], rotate_theta[j], axes='rzxz'), dtype=torch.float, device=device)
            rotation_global[j] = torch.tensor(transforms3d.euler.euler2mat(math.atan2(n[j, 1], n[j, 0]) - math.pi / 2, -math.acos(n[j, 2]), 0, axes='rzxz'), dtype=torch.float, device=device)
        
        # O7 旋转修正: 手心对准物体
        rotation_hand = torch.tensor(
            transforms3d.euler.euler2mat(0, -np.pi / 2, 0, axes='sxyz'), 
            dtype=torch.float, 
            device=device
        )
        
        final_rotation = rotation_global @ rotation_local @ rotation_hand
        rotation[i * batch_size_each: (i + 1) * batch_size_each] = final_rotation

        # O7 平移修正
        unit_z = torch.tensor([0, 0, 1], dtype=torch.float, device=device).reshape(1, 3, 1)
        grasp_direction = (final_rotation @ unit_z).squeeze(2)
        translation[i * batch_size_each: (i + 1) * batch_size_each] = p - (distance.unsqueeze(1) + HAND_BASE_OFFSET) * grasp_direction
    
    # --- [关键修改] 统一手指初始化 ---
    # 0.2 弧度 ≈ 11度，微屈状态，避免手指太直戳进物体
    joint_angles_mu = torch.zeros(hand_model.n_dofs, dtype=torch.float, device=device) + 0.2
    
    # 针对 O7 手指索引 (0-4: 拇指, 5-7: 食指, 8-10: 中指, 11-13: 无名指, 14-16: 小指)
    if hand_model.n_dofs >= 16:
        # 1. 让拇指 (0-4) 更弯一点，方便对握
        joint_angles_mu[:5] = 0.6 
        
        # 2. 强制统一四指 (食、中、无名、小) 为 0.2
        # 这样中指就不会因为太直而比其他手指先穿透
        joint_angles_mu[5:] = 0.2 

    joint_angles_sigma = args.jitter_strength * (hand_model.joints_upper - hand_model.joints_lower)
    joint_angles = torch.zeros([total_batch_size, hand_model.n_dofs], dtype=torch.float, device=device)
    for i in range(hand_model.n_dofs):
        torch.nn.init.trunc_normal_(joint_angles[:, i], joint_angles_mu[i], joint_angles_sigma[i], hand_model.joints_lower[i] - 1e-6, hand_model.joints_upper[i] + 1e-6)

    hand_pose = torch.cat([
        translation,
        rotation.transpose(1, 2)[:, :2].reshape(-1, 6),
        joint_angles
    ], dim=1)
    hand_pose.requires_grad_()

    # initialize contact point indices
    if hand_model.n_contact_candidates > 0:
        contact_point_indices = torch.randint(hand_model.n_contact_candidates, size=[total_batch_size, args.n_contact], device=device)
    else:
        contact_point_indices = None

    hand_model.set_parameters(hand_pose, contact_point_indices)