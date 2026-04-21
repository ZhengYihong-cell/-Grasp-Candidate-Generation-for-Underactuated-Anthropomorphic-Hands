"""
Last modified date: 2025.12.24
Author: Jialiang Zhang, Ruicheng Wang (Modified for O7: Strict Normal Alignment)
Description: initializations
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
    device = hand_model.device
    n_objects = len(object_model.object_mesh_list)
    batch_size_each = object_model.batch_size_each
    total_batch_size = n_objects * batch_size_each

    translation = torch.zeros([total_batch_size, 3], dtype=torch.float, device=device)
    rotation = torch.zeros([total_batch_size, 3, 3], dtype=torch.float, device=device)

    # 保持 10cm 的笼罩距离
    HAND_BASE_OFFSET = 0.10

    for i in range(n_objects):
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

        dense_point_cloud = pytorch3d.ops.sample_points_from_meshes(mesh_pytorch3d, num_samples=100 * batch_size_each)
        p = pytorch3d.ops.sample_farthest_points(dense_point_cloud, K=batch_size_each)[0][0]
        closest_points, _, _ = mesh_origin.nearest.on_surface(p.detach().cpu().numpy())
        closest_points = torch.tensor(closest_points, dtype=torch.float, device=device)
        n = (closest_points - p) / (closest_points - p).norm(dim=1).unsqueeze(1)

        distance = args.distance_lower + (args.distance_upper - args.distance_lower) * torch.rand([batch_size_each], dtype=torch.float, device=device)
        
        # --- [核心修改 1] 消除法线偏离 ---
        # 之前的 deviate_theta = pi/6 会让手歪 30 度，导致“托盘”现象。
        # 这里改为 0，强制手掌法线与物体表面法线平行（正对）。
        deviate_theta = torch.zeros([batch_size_each], dtype=torch.float, device=device)
        
        process_theta = 2 * math.pi * torch.rand([batch_size_each], dtype=torch.float, device=device)
        rotate_theta = 2 * math.pi * torch.rand([batch_size_each], dtype=torch.float, device=device)

        rotation_local = torch.zeros([batch_size_each, 3, 3], dtype=torch.float, device=device)
        rotation_global = torch.zeros([batch_size_each, 3, 3], dtype=torch.float, device=device)

        for j in range(batch_size_each):
            rotation_local[j] = torch.tensor(transforms3d.euler.euler2mat(process_theta[j], deviate_theta[j], rotate_theta[j], axes='rzxz'), dtype=torch.float, device=device)
            rotation_global[j] = torch.tensor(transforms3d.euler.euler2mat(math.atan2(n[j, 1], n[j, 0]) - math.pi / 2, -math.acos(n[j, 2]), 0, axes='rzxz'), dtype=torch.float, device=device)
        
        rotation_hand = torch.tensor(transforms3d.euler.euler2mat(0, -np.pi / 2, 0, axes='sxyz'), dtype=torch.float, device=device)
        final_rotation = rotation_global @ rotation_local @ rotation_hand
        rotation[i * batch_size_each: (i + 1) * batch_size_each] = final_rotation

        unit_z = torch.tensor([0, 0, 1], dtype=torch.float, device=device).reshape(1, 3, 1)
        grasp_direction = (final_rotation @ unit_z).squeeze(2)
        translation[i * batch_size_each: (i + 1) * batch_size_each] = p - (distance.unsqueeze(1) + HAND_BASE_OFFSET) * grasp_direction
    
    # # --- [保持] 张开手+对握 ---
    # joint_angles_mu = torch.zeros(hand_model.n_dofs, dtype=torch.float, device=device)
    
    # if hand_model.n_dofs >= 7:
    #     joint_angles_mu[0] = 0.5  # Thumb Roll (对握)
    #     joint_angles_mu[1] = 0.8  # Thumb Yaw
    #     joint_angles_mu[2] = 0.0  # Thumb Pitch (伸直)
    #     joint_angles_mu[3:] = 0.1 # Fingers (伸直)

    # joint_angles_sigma = args.jitter_strength * (hand_model.joints_upper - hand_model.joints_lower)
    # joint_angles = torch.zeros([total_batch_size, hand_model.n_dofs], dtype=torch.float, device=device)
    # for i in range(hand_model.n_dofs):
    #     torch.nn.init.trunc_normal_(joint_angles[:, i], joint_angles_mu[i], joint_angles_sigma[i], hand_model.joints_lower[i] - 1e-6, hand_model.joints_upper[i] + 1e-6)

    # hand_pose = torch.cat([
    #     translation,
    #     rotation.transpose(1, 2)[:, :2].reshape(-1, 6),
    #     joint_angles
    # ], dim=1)
        # --- initialize in active space first ---
    active_joint_angles_mu = torch.zeros(hand_model.n_dofs, dtype=torch.float, device=device)

    if hand_model.n_dofs >= 7:
        # active_joint_angles_mu[0] = 0.5  # Thumb Roll
        # active_joint_angles_mu[1] = 0.8  # Thumb Yaw
        # active_joint_angles_mu[2] = 0.0  # Thumb Pitch
        # active_joint_angles_mu[3:] = 0.1 # Fingers
        active_joint_angles_mu[0] = 0.25
        active_joint_angles_mu[1] = 0.45
        active_joint_angles_mu[2] = 0.0
        active_joint_angles_mu[3:] = 0.05

    active_joint_angles_sigma = args.jitter_strength * (hand_model.joints_upper - hand_model.joints_lower)
    active_joint_angles = torch.zeros([total_batch_size, hand_model.n_dofs], dtype=torch.float, device=device)
    for i in range(hand_model.n_dofs):
        torch.nn.init.trunc_normal_(
            active_joint_angles[:, i],
            active_joint_angles_mu[i],
            active_joint_angles_sigma[i],
            hand_model.joints_lower[i] - 1e-6,
            hand_model.joints_upper[i] + 1e-6
        )

    opt_space = getattr(args, "opt_space", "active")
    if opt_space == "full":
        joint_angles = hand_model.expand_active_to_full(active_joint_angles)
    else:
        joint_angles = active_joint_angles

    hand_pose = torch.cat([
        translation,
        rotation.transpose(1, 2)[:, :2].reshape(-1, 6),
        joint_angles
    ], dim=1)
    hand_pose.requires_grad_()

    if hand_model.n_contact_candidates > 0:
        contact_point_indices = torch.randint(hand_model.n_contact_candidates, size=[total_batch_size, args.n_contact], device=device)
    else:
        contact_point_indices = None

    hand_model.set_parameters(hand_pose, contact_point_indices)










"""
Last modified date: 2025.12.24
Author: Jialiang Zhang, Ruicheng Wang (Modified for O7: Strict Normal Alignment)
Description: initializations
"""

import torch
import transforms3d
import math
import pytorch3d.structures
import pytorch3d.ops
import trimesh as tm
import numpy as np


def initialize_convex_hull(hand_model, object_model, args):
    device = hand_model.device
    n_objects = len(object_model.object_mesh_list)
    batch_size_each = object_model.batch_size_each
    total_batch_size = n_objects * batch_size_each

    translation = torch.zeros([total_batch_size, 3], dtype=torch.float, device=device)
    rotation = torch.zeros([total_batch_size, 3, 3], dtype=torch.float, device=device)

    # 保持 10cm 的笼罩距离
    HAND_BASE_OFFSET = 0.10

    for i in range(n_objects):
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

        dense_point_cloud = pytorch3d.ops.sample_points_from_meshes(
            mesh_pytorch3d, num_samples=100 * batch_size_each
        )
        p = pytorch3d.ops.sample_farthest_points(dense_point_cloud, K=batch_size_each)[0][0]
        closest_points, _, _ = mesh_origin.nearest.on_surface(p.detach().cpu().numpy())
        closest_points = torch.tensor(closest_points, dtype=torch.float, device=device)
        n = (closest_points - p) / (closest_points - p).norm(dim=1).unsqueeze(1)

        distance = args.distance_lower + (
            args.distance_upper - args.distance_lower
        ) * torch.rand([batch_size_each], dtype=torch.float, device=device)

        # 保持法线严格对齐
        deviate_theta = torch.zeros([batch_size_each], dtype=torch.float, device=device)

        process_theta = 2 * math.pi * torch.rand([batch_size_each], dtype=torch.float, device=device)
        rotate_theta = 2 * math.pi * torch.rand([batch_size_each], dtype=torch.float, device=device)

        rotation_local = torch.zeros([batch_size_each, 3, 3], dtype=torch.float, device=device)
        rotation_global = torch.zeros([batch_size_each, 3, 3], dtype=torch.float, device=device)

        for j in range(batch_size_each):
            rotation_local[j] = torch.tensor(
                transforms3d.euler.euler2mat(
                    process_theta[j], deviate_theta[j], rotate_theta[j], axes='rzxz'
                ),
                dtype=torch.float,
                device=device
            )
            rotation_global[j] = torch.tensor(
                transforms3d.euler.euler2mat(
                    math.atan2(n[j, 1], n[j, 0]) - math.pi / 2,
                    -math.acos(n[j, 2]),
                    0,
                    axes='rzxz'
                ),
                dtype=torch.float,
                device=device
            )

        rotation_hand = torch.tensor(
            transforms3d.euler.euler2mat(0, -np.pi / 2, 0, axes='sxyz'),
            dtype=torch.float,
            device=device
        )
        final_rotation = rotation_global @ rotation_local @ rotation_hand
        rotation[i * batch_size_each: (i + 1) * batch_size_each] = final_rotation

        unit_z = torch.tensor([0, 0, 1], dtype=torch.float, device=device).reshape(1, 3, 1)
        grasp_direction = (final_rotation @ unit_z).squeeze(2)
        translation[i * batch_size_each: (i + 1) * batch_size_each] = \
            p - (distance.unsqueeze(1) + HAND_BASE_OFFSET) * grasp_direction

    # initialize in active space first
    active_joint_angles_mu = torch.zeros(hand_model.n_dofs, dtype=torch.float, device=device)

    if hand_model.n_dofs >= 7:
        active_joint_angles_mu[0] = 0.5   # Thumb Roll
        active_joint_angles_mu[1] = 0.8   # Thumb Yaw
        active_joint_angles_mu[2] = 0.0   # Thumb Pitch
        active_joint_angles_mu[3:] = 0.1  # Fingers

    active_joint_angles_sigma = args.jitter_strength * (
        hand_model.joints_upper - hand_model.joints_lower
    )
    active_joint_angles = torch.zeros(
        [total_batch_size, hand_model.n_dofs], dtype=torch.float, device=device
    )
    for i in range(hand_model.n_dofs):
        torch.nn.init.trunc_normal_(
            active_joint_angles[:, i],
            active_joint_angles_mu[i],
            active_joint_angles_sigma[i],
            hand_model.joints_lower[i] - 1e-6,
            hand_model.joints_upper[i] + 1e-6
        )

    opt_space = getattr(args, "opt_space", "active")
    if opt_space == "full":
        joint_angles = hand_model.expand_active_to_full(active_joint_angles)
    else:
        joint_angles = active_joint_angles

    hand_pose = torch.cat([
        translation,
        rotation.transpose(1, 2)[:, :2].reshape(-1, 6),
        joint_angles
    ], dim=1)
    hand_pose.requires_grad_()

    if hand_model.n_contact_candidates > 0:
        contact_point_indices = torch.randint(
            hand_model.n_contact_candidates,
            size=[total_batch_size, args.n_contact],
            device=device
        )
    else:
        contact_point_indices = None

    hand_model.set_parameters(hand_pose, contact_point_indices)


# """
# Last modified date: 2026.04.18
# Author: patched for family-mix initialization on top of old best line
# Description:
# - keep old best initialization as main family
# - add three extra families to increase grasp diversity
# - DO NOT change optimizer / validator / energy weights
# """

# import torch
# import transforms3d
# import math
# import pytorch3d.structures
# import pytorch3d.ops
# import trimesh as tm
# import numpy as np


# def _rand_uniform(n, low, high, device):
#     return low + (high - low) * torch.rand([n], dtype=torch.float, device=device)


# def _rand_centered(n, centers, half_width, device):
#     """
#     Sample around several centers uniformly within [center-half_width, center+half_width].
#     """
#     centers_t = torch.tensor(centers, dtype=torch.float, device=device)
#     idx = torch.randint(0, len(centers), (n,), device=device)
#     c = centers_t[idx]
#     return c + (torch.rand([n], dtype=torch.float, device=device) - 0.5) * (2.0 * half_width)


# def _build_family_ids(batch_size_each, device):
#     """
#     Low-risk split:
#       A old baseline      : 75%
#       B face pinch        : 12.5%
#       C edge/corner       : 6.25%
#       D thumb-ready       : 6.25%
#     For batch_size_each=128 -> [96, 16, 8, 8]
#     """
#     ratios = [0.75, 0.125, 0.0625, 0.0625]
#     counts = [int(batch_size_each * r) for r in ratios]
#     counts[-1] = batch_size_each - sum(counts[:-1])

#     fam = []
#     for k, c in enumerate(counts):
#         fam.extend([k] * c)

#     fam = torch.tensor(fam, dtype=torch.long, device=device)
#     perm = torch.randperm(batch_size_each, device=device)
#     fam = fam[perm]
#     return fam


# def _sample_family_pose_params(family_ids, args, device):
#     """
#     Family definitions:
#       0: old baseline random
#       1: face pinch bias
#       2: edge/corner bias
#       3: thumb-ready opposition bias
#     """
#     n = family_ids.shape[0]

#     dist = torch.zeros([n], dtype=torch.float, device=device)
#     process_theta = torch.zeros([n], dtype=torch.float, device=device)
#     rotate_theta = torch.zeros([n], dtype=torch.float, device=device)

#     dl = float(args.distance_lower)
#     du = float(args.distance_upper)

#     # Family 0: old best line, fully random
#     m = (family_ids == 0)
#     c = int(m.sum().item())
#     if c > 0:
#         dist[m] = _rand_uniform(c, dl, du, device)
#         process_theta[m] = 2.0 * math.pi * torch.rand([c], dtype=torch.float, device=device)
#         rotate_theta[m] = 2.0 * math.pi * torch.rand([c], dtype=torch.float, device=device)

#     # Family 1: face pinch
#     # closer starts + narrower in-plane rotation around 0 / pi
#     m = (family_ids == 1)
#     c = int(m.sum().item())
#     if c > 0:
#         dist[m] = _rand_uniform(c, dl, min(du, 0.03), device)
#         process_theta[m] = _rand_centered(c, [0.0, math.pi], math.pi / 8.0, device)
#         rotate_theta[m] = _rand_centered(c, [0.0, math.pi], math.pi / 6.0, device)

#     # Family 2: edge / corner
#     # bias to side-approach families
#     m = (family_ids == 2)
#     c = int(m.sum().item())
#     if c > 0:
#         dist[m] = _rand_uniform(c, dl, du, device)
#         process_theta[m] = _rand_centered(c, [0.5 * math.pi, -0.5 * math.pi], math.pi / 8.0, device)
#         rotate_theta[m] = _rand_centered(c, [0.0, math.pi], math.pi / 4.0, device)

#     # Family 3: thumb-ready opposition
#     # keep broad pose diversity, but slightly favor more compact starts
#     m = (family_ids == 3)
#     c = int(m.sum().item())
#     if c > 0:
#         dist[m] = _rand_uniform(c, dl, min(du, 0.04), device)
#         process_theta[m] = 2.0 * math.pi * torch.rand([c], dtype=torch.float, device=device)
#         rotate_theta[m] = _rand_centered(c, [0.0, math.pi], math.pi / 3.0, device)

#     return dist, process_theta, rotate_theta


# def _sample_active_joints_by_family(hand_model, family_ids, args):
#     device = hand_model.device
#     n = family_ids.shape[0]
#     joint_dim = hand_model.n_dofs

#     joint_range = hand_model.joints_upper - hand_model.joints_lower
#     active_joint_angles = torch.zeros([n, joint_dim], dtype=torch.float, device=device)

#     # Base old-best family
#     mus = {
#         0: (0.50, 0.80, 0.00, 0.10, 1.00),  # old line
#         1: (0.65, 1.00, 0.05, 0.22, 0.85),  # face pinch
#         2: (0.45, 0.75, 0.02, 0.16, 0.90),  # edge / corner
#         3: (0.75, 1.05, 0.10, 0.18, 0.85),  # thumb-ready
#     }

#     for fam_id, (mu0, mu1, mu2, muf, sigma_scale) in mus.items():
#         mask = (family_ids == fam_id)
#         cnt = int(mask.sum().item())
#         if cnt == 0:
#             continue

#         mu = torch.zeros(joint_dim, dtype=torch.float, device=device)
#         if joint_dim >= 7:
#             mu[0] = mu0
#             mu[1] = mu1
#             mu[2] = mu2
#             mu[3:] = muf

#         sigma = sigma_scale * float(args.jitter_strength) * joint_range

#         block = torch.zeros([cnt, joint_dim], dtype=torch.float, device=device)
#         for j in range(joint_dim):
#             torch.nn.init.trunc_normal_(
#                 block[:, j],
#                 mu[j],
#                 sigma[j],
#                 hand_model.joints_lower[j] - 1e-6,
#                 hand_model.joints_upper[j] + 1e-6
#             )

#         active_joint_angles[mask] = block

#     return active_joint_angles


# def initialize_convex_hull(hand_model, object_model, args):
#     device = hand_model.device
#     n_objects = len(object_model.object_mesh_list)
#     batch_size_each = object_model.batch_size_each
#     total_batch_size = n_objects * batch_size_each

#     translation = torch.zeros([total_batch_size, 3], dtype=torch.float, device=device)
#     rotation = torch.zeros([total_batch_size, 3, 3], dtype=torch.float, device=device)
#     family_ids_all = torch.zeros([total_batch_size], dtype=torch.long, device=device)

#     # keep old best line geometry
#     HAND_BASE_OFFSET = 0.10

#     for i in range(n_objects):
#         start = i * batch_size_each
#         end = (i + 1) * batch_size_each

#         family_ids = _build_family_ids(batch_size_each, device)
#         family_ids_all[start:end] = family_ids

#         mesh_origin = object_model.object_mesh_list[i].convex_hull
#         vertices = mesh_origin.vertices.copy()
#         faces = mesh_origin.faces
#         vertices *= object_model.object_scale_tensor[i].max().item()

#         mesh_origin = tm.Trimesh(vertices, faces, validate=True)
#         vertices += 0.2 * vertices / np.linalg.norm(vertices, axis=1, keepdims=True)
#         mesh = tm.Trimesh(vertices=vertices, faces=faces).convex_hull
#         vertices_t = torch.tensor(mesh.vertices, dtype=torch.float, device=device)
#         faces_t = torch.tensor(mesh.faces, dtype=torch.float, device=device)
#         mesh_pytorch3d = pytorch3d.structures.Meshes(vertices_t.unsqueeze(0), faces_t.unsqueeze(0))

#         dense_point_cloud = pytorch3d.ops.sample_points_from_meshes(
#             mesh_pytorch3d, num_samples=100 * batch_size_each
#         )
#         p = pytorch3d.ops.sample_farthest_points(dense_point_cloud, K=batch_size_each)[0][0]
#         closest_points, _, _ = mesh_origin.nearest.on_surface(p.detach().cpu().numpy())
#         closest_points = torch.tensor(closest_points, dtype=torch.float, device=device)
#         n = (closest_points - p) / (closest_points - p).norm(dim=1).unsqueeze(1)

#         distance, process_theta, rotate_theta = _sample_family_pose_params(family_ids, args, device)
#         deviate_theta = torch.zeros([batch_size_each], dtype=torch.float, device=device)

#         rotation_local = torch.zeros([batch_size_each, 3, 3], dtype=torch.float, device=device)
#         rotation_global = torch.zeros([batch_size_each, 3, 3], dtype=torch.float, device=device)

#         for j in range(batch_size_each):
#             rotation_local[j] = torch.tensor(
#                 transforms3d.euler.euler2mat(
#                     process_theta[j], deviate_theta[j], rotate_theta[j], axes='rzxz'
#                 ),
#                 dtype=torch.float,
#                 device=device
#             )
#             rotation_global[j] = torch.tensor(
#                 transforms3d.euler.euler2mat(
#                     math.atan2(n[j, 1], n[j, 0]) - math.pi / 2,
#                     -math.acos(n[j, 2]),
#                     0,
#                     axes='rzxz'
#                 ),
#                 dtype=torch.float,
#                 device=device
#             )

#         rotation_hand = torch.tensor(
#             transforms3d.euler.euler2mat(0, -np.pi / 2, 0, axes='sxyz'),
#             dtype=torch.float,
#             device=device
#         )
#         final_rotation = rotation_global @ rotation_local @ rotation_hand

#         rotation[start:end] = final_rotation

#         unit_z = torch.tensor([0, 0, 1], dtype=torch.float, device=device).reshape(1, 3, 1)
#         grasp_direction = (final_rotation @ unit_z).squeeze(2)
#         translation[start:end] = p - (distance.unsqueeze(1) + HAND_BASE_OFFSET) * grasp_direction

#     # family-dependent active joints
#     active_joint_angles = _sample_active_joints_by_family(hand_model, family_ids_all, args)

#     opt_space = getattr(args, "opt_space", "active")
#     if opt_space == "full":
#         joint_angles = hand_model.expand_active_to_full(active_joint_angles)
#     else:
#         joint_angles = active_joint_angles

#     hand_pose = torch.cat([
#         translation,
#         rotation.transpose(1, 2)[:, :2].reshape(-1, 6),
#         joint_angles
#     ], dim=1)
#     hand_pose.requires_grad_()

#     # keep old best line contact seeding: random
#     if hand_model.n_contact_candidates > 0:
#         contact_point_indices = torch.randint(
#             hand_model.n_contact_candidates,
#             size=[total_batch_size, args.n_contact],
#             device=device
#         )
#     else:
#         contact_point_indices = None

#     hand_model.set_parameters(hand_pose, contact_point_indices)