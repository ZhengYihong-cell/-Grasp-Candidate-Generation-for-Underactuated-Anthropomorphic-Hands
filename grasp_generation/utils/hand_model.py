"""
Last modified date: 2025.12.24
Author: DexGraspNet Fixer (Fixed: Compatibility for Full/Active Joint Inputs)
Description: HandModel for O7 right hand
[Modified: Add Xiong2016 4-finger MCP synergy basis (u1,u2) and projection matrix for soft constraint]
"""

import os
import json
import numpy as np
import torch
from utils.rot6d import robust_compute_rotation_matrix_from_ortho6d
import pytorch_kinematics as pk
import plotly.graph_objects as go
import pytorch3d.structures
import pytorch3d.ops
import trimesh as tm
from torchsdf import index_vertices_by_faces, compute_sdf


class MimicChainWrapper:
    def __init__(self, real_chain, hand_model):
        self.real_chain = real_chain
        self.hand_model = hand_model

    def __getattr__(self, name):
        return getattr(self.real_chain, name)

    def forward_kinematics(self, th, **kwargs):
        # 兼容性处理：如果是 7维，则扩展；如果是 17维，则透传
        if th.shape[-1] == self.hand_model.n_dofs:
             full_th = self.hand_model.expand_active_to_full(th)
             return self.real_chain.forward_kinematics(full_th, **kwargs)
        return self.real_chain.forward_kinematics(th, **kwargs)


class HandModel:
    def __init__(
        self,
        mjcf_path,
        mesh_path,
        contact_points_path,
        penetration_points_path,
        n_surface_points: int = 0,
        device: str = "cpu",
    ):
        self.device = device

        with open(mjcf_path, "r") as f:
            mjcf_text = f.read()
        real_chain = pk.build_chain_from_mjcf(mjcf_text).to(dtype=torch.float, device=device)

        self.full_joint_names = real_chain.get_joint_parameter_names()
        self.n_full_dofs = len(self.full_joint_names)

        # -------------------------
        # O7 欠驱动（mimic）约束
        # -------------------------
        self.mimic_constraints = {
            "thumb_mcp":       {"master": "thumb_cmc_pitch", "multiplier": 1.3898},
            "thumb_ip":        {"master": "thumb_cmc_pitch", "multiplier": 1.5085},
            "index_pip":       {"master": "index_mcp_pitch", "multiplier": 1.3462},
            "index_dip":       {"master": "index_mcp_pitch", "multiplier": 0.4615},
            "middle_pip":      {"master": "middle_mcp_pitch", "multiplier": 1.3462},
            "middle_dip":      {"master": "middle_mcp_pitch", "multiplier": 0.4615},
            "ring_pip":        {"master": "ring_mcp_pitch",  "multiplier": 1.3462},
            "ring_dip":        {"master": "ring_mcp_pitch",  "multiplier": 0.4615},
            "pinky_pip":       {"master": "pinky_mcp_pitch", "multiplier": 1.3462},
            "pinky_dip":       {"master": "pinky_mcp_pitch", "multiplier": 0.4615},
        }

        self.active_joint_names = [name for name in self.full_joint_names if name not in self.mimic_constraints]
        self.n_dofs = len(self.active_joint_names)

        self.active_indices_in_full = [self.full_joint_names.index(name) for name in self.active_joint_names]
        self.mimic_map_list = []
        for passive_name, rule in self.mimic_constraints.items():
            if passive_name in self.full_joint_names:
                p_idx = self.full_joint_names.index(passive_name)
                m_name = rule['master']
                if m_name in self.active_joint_names:
                    a_idx = self.active_joint_names.index(m_name)
                    self.mimic_map_list.append((p_idx, a_idx, rule['multiplier']))

        self.chain = MimicChainWrapper(real_chain, self)

        # --- 安全提取关节限位 ---
        full_lower_list = []
        full_upper_list = []

        name_to_joint = {}
        def build_joint_map(body):
            if body.joint.joint_type != "fixed":
                name_to_joint[body.joint.name] = body.joint
            for child in body.children: build_joint_map(child)
        build_joint_map(real_chain._root)

        for name in self.full_joint_names:
            if name not in name_to_joint:
                raise ValueError(f"Joint {name} not found in chain map!")
            joint = name_to_joint[name]
            lower = joint.range[0].item() if isinstance(joint.range[0], torch.Tensor) else joint.range[0]
            upper = joint.range[1].item() if isinstance(joint.range[1], torch.Tensor) else joint.range[1]
            full_lower_list.append(lower)
            full_upper_list.append(upper)

        self.full_joints_lower = torch.tensor(full_lower_list, dtype=torch.float, device=device)
        self.full_joints_upper = torch.tensor(full_upper_list, dtype=torch.float, device=device)

        self.joints_lower = self.full_joints_lower[self.active_indices_in_full]
        self.joints_upper = self.full_joints_upper[self.active_indices_in_full]
        self.joints_names = self.active_joint_names

        # -------------------------
        # Xiong2016 四指 MCP 协同（软约束要用的投影矩阵）
        # Table I: U = [u1 u2 u3 u4], 行对应 (Index, Middle, Ring, Little)
        # 只取前两列 u1,u2 (贡献率 90%+7%)
        # -------------------------
        self.four_mcp_joint_names = ["index_mcp_pitch", "middle_mcp_pitch", "ring_mcp_pitch", "pinky_mcp_pitch"]
        for n in self.four_mcp_joint_names:
            if n not in self.full_joint_names:
                raise ValueError(f"[Synergy] Joint {n} not found in MJCF joint names!")

        self.four_mcp_full_indices = torch.tensor(
            [self.full_joint_names.index(n) for n in self.four_mcp_joint_names],
            dtype=torch.long, device=device
        )

        # U from Table I (rounded in paper)
        U = torch.tensor([
            [-0.35,  0.76, -0.31, -0.45],
            [-0.44,  0.38,  0.34,  0.74],
            [-0.52, -0.25,  0.66, -0.48],
            [-0.64, -0.46, -0.60,  0.13],
        ], dtype=torch.float, device=device)

        U2_raw = U[:, :2]  # (4,2)
        # 由于论文表格四舍五入会破坏严格正交，这里做一次 QR，得到数值稳定的正交基
        Q, _ = torch.linalg.qr(U2_raw)
        self.synergy_U2 = Q                      # (4,2), orthonormal columns
        self.synergy_P = self.synergy_U2 @ self.synergy_U2.transpose(0, 1)  # (4,4)

        # 初始位姿 q0：你要求“当前 MCP 姿态与初始姿态差”
        # O7 的 MCP 下限就是 0（自然伸展），默认取 0；如需换成别的基准，可在外部覆盖该张量
        self.synergy_q0 = torch.zeros((1, 4), dtype=torch.float, device=device)

        # -------------------------
        # Load Meshes
        # -------------------------
        contact_points = json.load(open(contact_points_path, "r")) if contact_points_path is not None else None
        penetration_points = json.load(open(penetration_points_path, "r")) if penetration_points_path is not None else None

        self.mesh = {}
        areas = {}
        self.is_scaled_down = False

        def build_mesh_recurse(body):
            if len(body.link.visuals) > 0:
                link_name = body.link.name
                link_vertices_list = []
                link_faces_list = []
                n_link_vertices = 0

                for visual in body.link.visuals:
                    if visual.geom_type != "mesh": continue

                    original_filename = visual.geom_param[0]
                    filename = os.path.basename(original_filename)
                    target_path = os.path.join(mesh_path, filename)
                    if not os.path.exists(target_path): target_path = original_filename

                    link_mesh = tm.load_mesh(target_path, process=False)

                    mesh_max = np.max(np.abs(link_mesh.vertices))
                    scale = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float, device=device)
                    if mesh_max > 1.0:
                        self.is_scaled_down = True
                        link_mesh.vertices *= 0.001

                    if visual.geom_param[1] is not None:
                        xml_scale = torch.tensor(visual.geom_param[1], dtype=torch.float, device=device)
                        is_default = torch.allclose(xml_scale, torch.ones(3, device=device))
                        is_mm = torch.allclose(xml_scale, torch.tensor([0.001]*3, device=device))
                        if not is_default:
                            if not (self.is_scaled_down and is_mm):
                                scale = xml_scale

                    vertices = torch.tensor(link_mesh.vertices, dtype=torch.float, device=device)
                    faces = torch.tensor(link_mesh.faces, dtype=torch.long, device=device)
                    pos = visual.offset.to(self.device)
                    vertices = vertices * scale
                    vertices = pos.transform_points(vertices)

                    link_vertices_list.append(vertices)
                    link_faces_list.append(faces + n_link_vertices)
                    n_link_vertices += vertices.shape[0]

                link_vertices = torch.cat(link_vertices_list, dim=0)
                link_faces = torch.cat(link_faces_list, dim=0)

                cp_tensor = None
                if contact_points and link_name in contact_points:
                    cp_tensor = torch.tensor(contact_points[link_name], dtype=torch.float32, device=device).reshape(-1, 3)
                    if self.is_scaled_down and cp_tensor.abs().max() > 1.0: cp_tensor *= 0.001

                pk_tensor = None
                if penetration_points and link_name in penetration_points:
                    pk_tensor = torch.tensor(penetration_points[link_name], dtype=torch.float32, device=device).reshape(-1, 3)
                    if self.is_scaled_down and pk_tensor.abs().max() > 1.0: pk_tensor *= 0.001

                self.mesh[link_name] = {
                    "vertices": link_vertices,
                    "faces": link_faces,
                    "contact_candidates": cp_tensor,
                    "penetration_keypoints": pk_tensor,
                    "face_verts": index_vertices_by_faces(link_vertices, link_faces)
                }
                areas[link_name] = tm.Trimesh(link_vertices.detach().cpu().numpy(), link_faces.detach().cpu().numpy()).area.item()

            for child in body.children:
                build_mesh_recurse(child)

        build_mesh_recurse(self.chain._root)

        total_area = sum(areas.values())
        if n_surface_points > 0 and total_area > 0:
            num_samples = {k: int(areas[k] / total_area * n_surface_points) for k in self.mesh}
            current_sum = sum(num_samples.values())
            if current_sum != n_surface_points and len(num_samples) > 0:
                first_key = list(num_samples.keys())[0]
                num_samples[first_key] += n_surface_points - current_sum

            for link_name in self.mesh:
                if num_samples[link_name] == 0:
                    self.mesh[link_name]["surface_points"] = torch.zeros((0, 3), dtype=torch.float, device=device)
                    continue
                mesh = pytorch3d.structures.Meshes(self.mesh[link_name]["vertices"].unsqueeze(0), self.mesh[link_name]["faces"].unsqueeze(0))
                dense = pytorch3d.ops.sample_points_from_meshes(mesh, num_samples=100 * num_samples[link_name])
                pts = pytorch3d.ops.sample_farthest_points(dense, K=num_samples[link_name])[0][0]
                self.mesh[link_name]["surface_points"] = pts.to(dtype=torch.float, device=device)
        else:
            for k in self.mesh: self.mesh[k]["surface_points"] = torch.zeros((0, 3), dtype=torch.float, device=device)

        self.link_name_to_link_index = {k: i for i, k in enumerate(self.mesh)}

        self.thumb_link_indices = []
        for link_name, idx in self.link_name_to_link_index.items():
            if 'thumb' in link_name.lower():
                self.thumb_link_indices.append(idx)
        self.thumb_link_indices = torch.tensor(self.thumb_link_indices, device=device, dtype=torch.long)

        if len(self.thumb_link_indices) == 0:
            print(f"⚠️  WARNING: No thumb links found in mesh names!")

        if contact_points:
            self.contact_candidates = [self.mesh[k]["contact_candidates"] for k in self.mesh]
            self.global_index_to_link_index = []
            for i, c in enumerate(self.contact_candidates):
                if c is not None: self.global_index_to_link_index.extend([i] * len(c))
            valid = [c for c in self.contact_candidates if c is not None]
            if valid:
                self.contact_candidates = torch.cat(valid, dim=0)
                self.global_index_to_link_index = torch.tensor(self.global_index_to_link_index, dtype=torch.long, device=device)
                self.n_contact_candidates = self.contact_candidates.shape[0]
            else:
                self.n_contact_candidates = 0
                self.contact_candidates = torch.zeros((0, 3), device=device)
                self.global_index_to_link_index = torch.zeros((0,), dtype=torch.long, device=device)
        else:
            self.n_contact_candidates = 0
            self.contact_candidates = torch.zeros((0, 3), device=device)
            self.global_index_to_link_index = torch.zeros((0,), dtype=torch.long, device=device)

        if penetration_points:
            self.penetration_keypoints = [self.mesh[k]["penetration_keypoints"] for k in self.mesh]
            self.global_index_to_link_index_penetration = []
            for i, p in enumerate(self.penetration_keypoints):
                if p is not None: self.global_index_to_link_index_penetration.extend([i] * len(p))
            valid = [p for p in self.penetration_keypoints if p is not None]
            if valid:
                self.penetration_keypoints = torch.cat(valid, dim=0)
                self.global_index_to_link_index_penetration = torch.tensor(self.global_index_to_link_index_penetration, dtype=torch.long, device=device)
                self.n_keypoints = self.penetration_keypoints.shape[0]
            else:
                self.n_keypoints = 0
        else:
            self.n_keypoints = 0

        self.hand_pose = None
        self.contact_point_indices = None
        self.global_translation = None
        self.global_rotation = None
        self.current_status = None
        self.contact_points = None
        self.current_full_joints = None

    # -------------------------
    # Synergy helper: get MCP of 4 fingers (Index/Middle/Ring/Pinky)
    # -------------------------
    def get_four_finger_mcp(self) -> torch.Tensor:
        if self.current_full_joints is None:
            raise RuntimeError("current_full_joints is None. Call set_parameters() first.")
        return self.current_full_joints[:, self.four_mcp_full_indices]

    def expand_active_to_full(self, active_joints):
        active_joints = torch.clamp(active_joints, min=self.joints_lower, max=self.joints_upper)
        batch_size = active_joints.shape[0]
        full_joints = torch.zeros((batch_size, self.n_full_dofs), dtype=torch.float, device=self.device)
        for i, full_idx in enumerate(self.active_indices_in_full):
            full_joints[:, full_idx] = active_joints[:, i]
        for passive_idx, active_idx_in_active, multiplier in self.mimic_map_list:
            full_joints[:, passive_idx] = active_joints[:, active_idx_in_active] * multiplier
        return full_joints
    
    def project_full_to_mimic(self, full_joints: torch.Tensor) -> torch.Tensor:
        """
        Project an unconstrained full joint vector back to the mimic-consistent space.
        Keep the active joints, overwrite passive joints by mimic relations.
        """
        if full_joints.shape[-1] != self.n_full_dofs:
            raise ValueError(
                f"Expected full joint dim = {self.n_full_dofs}, got {full_joints.shape[-1]}"
            )

        full_joints = torch.clamp(
            full_joints,
            min=self.full_joints_lower,
            max=self.full_joints_upper
        )

        active_joints = full_joints[:, self.active_indices_in_full]
        projected_full = self.expand_active_to_full(active_joints)
        return projected_full

    def set_parameters(self, hand_pose: torch.Tensor, contact_point_indices: torch.Tensor = None):
        self.hand_pose = hand_pose
        if self.hand_pose.requires_grad:
            self.hand_pose.retain_grad()

        self.global_translation = self.hand_pose[:, 0:3]
        self.global_rotation = robust_compute_rotation_matrix_from_ortho6d(self.hand_pose[:, 3:9])

        joints_input = self.hand_pose[:, 9:]
        input_dim = joints_input.shape[-1]

        if input_dim == self.n_dofs:  # Active joints -> expand
            self.current_full_joints = self.expand_active_to_full(joints_input)
        elif input_dim == self.n_full_dofs:  # Full joints -> use directly (clamp)
            self.current_full_joints = torch.clamp(joints_input, min=self.full_joints_lower, max=self.full_joints_upper)
        else:
            raise ValueError(f"Joint dimension mismatch! Expected {self.n_dofs} (Active) or {self.n_full_dofs} (Full), but got {input_dim}")

        self.current_status = self.chain.real_chain.forward_kinematics(self.current_full_joints)

        if contact_point_indices is not None and self.n_contact_candidates > 0:
            self.contact_point_indices = contact_point_indices
            batch_size, n_contact = contact_point_indices.shape

            self.contact_points = self.contact_candidates[self.contact_point_indices]
            link_indices = self.global_index_to_link_index[self.contact_point_indices]

            transforms = torch.zeros(batch_size, n_contact, 4, 4, dtype=torch.float, device=self.device)
            for link_name in self.mesh:
                link_id = self.link_name_to_link_index[link_name]
                mask = link_indices == link_id
                if not torch.any(mask): continue
                cur = self.current_status[link_name].get_matrix().unsqueeze(1).expand(batch_size, n_contact, 4, 4)
                transforms[mask] = cur[mask]

            contact_points_h = torch.cat([self.contact_points, torch.ones(batch_size, n_contact, 1, dtype=torch.float, device=self.device)], dim=2)
            contact_points_hand = (transforms @ contact_points_h.unsqueeze(3))[:, :, :3, 0]
            self.contact_points = contact_points_hand @ self.global_rotation.transpose(1, 2) + self.global_translation.unsqueeze(1)

    def get_full_qpos(self):
        if self.hand_pose is None: return None
        if self.hand_pose.shape[-1] - 9 == self.n_full_dofs:
            return self.hand_pose[:, 9:]
        return self.expand_active_to_full(self.hand_pose[:, 9:])

    def cal_distance(self, x: torch.Tensor) -> torch.Tensor:
        dis_list = []
        x_hand = (x - self.global_translation.unsqueeze(1)) @ self.global_rotation
        ignore_links = ["hand_base_link"]

        for link_name, link_data in self.mesh.items():
            if link_name in ignore_links: continue
            matrix = self.current_status[link_name].get_matrix()
            R, t = matrix[:, :3, :3], matrix[:, :3, 3]
            x_local = (x_hand - t.unsqueeze(1)) @ R
            x_local = x_local.reshape(-1, 3)

            face_verts = link_data["face_verts"]
            dis_sq, dis_signs, _, _ = compute_sdf(x_local, face_verts)
            dis_local = torch.sqrt(dis_sq + 1e-8) * (-dis_signs)
            dis_list.append(dis_local.reshape(x.shape[0], x.shape[1]))

        if len(dis_list) > 0:
            dis = torch.max(torch.stack(dis_list, dim=0), dim=0)[0]
        else:
            dis = torch.zeros(x.shape[0], x.shape[1], device=self.device)
        return dis

    def self_penetration(self) -> torch.Tensor:
        batch_size = self.global_translation.shape[0]
        if self.n_keypoints == 0: return torch.zeros(batch_size, device=self.device)

        points = self.penetration_keypoints.clone().repeat(batch_size, 1, 1)
        link_indices = self.global_index_to_link_index_penetration.clone().repeat(batch_size, 1)
        transforms = torch.zeros(batch_size, self.n_keypoints, 4, 4, dtype=torch.float, device=self.device)

        for link_name in self.mesh:
            link_id = self.link_name_to_link_index[link_name]
            mask = link_indices == link_id
            if not torch.any(mask): continue
            cur = self.current_status[link_name].get_matrix().unsqueeze(1).expand(batch_size, self.n_keypoints, 4, 4)
            transforms[mask] = cur[mask]

        points_h = torch.cat([points, torch.ones(batch_size, self.n_keypoints, 1, dtype=torch.float, device=self.device)], dim=2)
        points_world = (transforms @ points_h.unsqueeze(3))[:, :, :3, 0]
        points_world = points_world @ self.global_rotation.transpose(1, 2) + self.global_translation.unsqueeze(1)

        dis = (points_world.unsqueeze(1) - points_world.unsqueeze(2) + 1e-13).square().sum(3).sqrt()
        dis = torch.where(dis < 1e-6, 1e6 * torch.ones_like(dis), dis)

        dis = 0.005 - dis

        E_spen = torch.where(dis > 0, dis, torch.zeros_like(dis))
        return E_spen.sum((1, 2))

    # def get_surface_points(self) -> torch.Tensor:
    #     points = []
    #     batch_size = self.global_translation.shape[0]
    #     for link_name, link_data in self.mesh.items():
    #         pts = link_data["surface_points"]
    #         if pts.shape[0] == 0: continue
    #         pts_link = self.current_status[link_name].transform_points(pts)
    #         if 1 < batch_size != pts_link.shape[0]: pts_link = pts_link.expand(batch_size, pts.shape[0], 3)
    #         points.append(pts_link)
    #     points = torch.cat(points, dim=-2).to(self.device)
    #     return points @ self.global_rotation.transpose(1, 2) + self.global_translation.unsqueeze(1)

    def get_surface_points(self) -> torch.Tensor:
        points = []
        batch_size = self.global_translation.shape[0]

        for link_name, link_data in self.mesh.items():
            pts = link_data["surface_points"]
            if pts.shape[0] == 0:
                continue
            pts_link = self.current_status[link_name].transform_points(pts)
            if 1 < batch_size != pts_link.shape[0]:
                pts_link = pts_link.expand(batch_size, pts.shape[0], 3)
            points.append(pts_link)

        if len(points) > 0:
            points = torch.cat(points, dim=-2).to(self.device)
            points = points @ self.global_rotation.transpose(1, 2) + self.global_translation.unsqueeze(1)
        else:
            points = torch.zeros((batch_size, 0, 3), dtype=torch.float32, device=self.device)

        # 关键：把 red penetration points 也并进 surface points，
        # 这样 E_pen 和 raw pen_depth 都会直接“看见”它们。
        if self.n_keypoints > 0:
            pen_pts = self.get_penetraion_keypoints()
            if pen_pts is not None and pen_pts.shape[1] > 0:
                points = torch.cat([points, pen_pts], dim=1)

        return points

    def get_contact_candidates(self) -> torch.Tensor:
        points = []
        batch_size = self.global_translation.shape[0]
        for link_name, link_data in self.mesh.items():
            if link_data["contact_candidates"] is None or link_data["contact_candidates"].shape[0] == 0: continue
            pts_link = self.current_status[link_name].transform_points(link_data["contact_candidates"])
            if 1 < batch_size != pts_link.shape[0]: pts_link = pts_link.expand(batch_size, pts_link.shape[1], 3)
            points.append(pts_link)
        if len(points) > 0:
            points = torch.cat(points, dim=-2).to(self.device)
            return points @ self.global_rotation.transpose(1, 2) + self.global_translation.unsqueeze(1)
        return torch.zeros((batch_size, 0, 3), device=self.device)

    def get_penetraion_keypoints(self) -> torch.Tensor:
        points = []
        batch_size = self.global_translation.shape[0]
        for link_name, link_data in self.mesh.items():
            if link_data["penetration_keypoints"] is None or link_data["penetration_keypoints"].shape[0] == 0: continue
            pts_link = self.current_status[link_name].transform_points(link_data["penetration_keypoints"])
            if 1 < batch_size != pts_link.shape[0]: pts_link = pts_link.expand(batch_size, pts_link.shape[1], 3)
            points.append(pts_link)
        if len(points) > 0:
            points = torch.cat(points, dim=-2).to(self.device)
            return points @ self.global_rotation.transpose(1, 2) + self.global_translation.unsqueeze(1)
        return torch.zeros((batch_size, 0, 3), device=self.device)

    def get_plotly_data(self, i, opacity=0.5, color='lightblue', with_contact_points=False, pose=None):
        if pose is not None: pose = np.array(pose, dtype=np.float32)
        data = []
        for link_name, link_data in self.mesh.items():
            v = self.current_status[link_name].transform_points(link_data["vertices"])
            if v.ndim == 3: v = v[i]
            v = v @ self.global_rotation[i].T + self.global_translation[i]
            v = v.detach().cpu()
            f = link_data["faces"].detach().cpu()
            if pose is not None: v = v @ pose[:3, :3].T + pose[:3, 3]
            data.append(go.Mesh3d(x=v[:, 0], y=v[:, 1], z=v[:, 2], i=f[:, 0], j=f[:, 1], k=f[:, 2], color=color, opacity=opacity))

        if with_contact_points and self.contact_points is not None:
            contact_points = self.contact_points[i].detach().cpu()
            if pose is not None: contact_points = contact_points @ pose[:3, :3].T + pose[:3, 3]
            data.append(go.Scatter3d(x=contact_points[:, 0], y=contact_points[:, 1], z=contact_points[:, 2], mode='markers', marker=dict(color='red', size=5)))
        return data
