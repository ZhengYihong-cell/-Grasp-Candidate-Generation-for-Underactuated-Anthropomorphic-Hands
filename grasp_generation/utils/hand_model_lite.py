"""
Last modified date: 2025.12.23
Author: Ruicheng Wang (Modified for O7 Mimic Support & Hard Clamp)
Description: Class HandModelMJCFLite, for visualization only
"""

import os
import torch
from utils.rot6d import robust_compute_rotation_matrix_from_ortho6d
import pytorch_kinematics as pk
import trimesh

class MimicChainWrapper:
    """
    包装器：当输入关节角度维度为 Active(7) 时，自动扩展为 Full(17)。
    """
    def __init__(self, real_chain, hand_model):
        self.real_chain = real_chain
        self.hand_model = hand_model

    def __getattr__(self, name):
        return getattr(self.real_chain, name)

    def forward_kinematics(self, th, **kwargs):
        if th.shape[-1] == self.hand_model.n_dofs: 
             full_th = self.hand_model.expand_active_to_full(th)
             return self.real_chain.forward_kinematics(full_th, **kwargs)
        return self.real_chain.forward_kinematics(th, **kwargs)


class HandModelMJCFLite:
    def __init__(self, mjcf_path, mesh_path=None, device='cpu'):
        self.device = device
        
        # 1. Build Chain (Full 17 DoF)
        real_chain = pk.build_chain_from_mjcf(
            open(mjcf_path).read()).to(dtype=torch.float, device=device)
        
        # 2. Mimic Logic
        self.full_joint_names = real_chain.get_joint_parameter_names()
        self.n_full_dofs = len(self.full_joint_names)
        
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
        self.n_dofs = len(self.active_joint_names) # 7

        self.active_indices_in_full = [self.full_joint_names.index(name) for name in self.active_joint_names]
        self.mimic_map_list = []
        for passive_name, rule in self.mimic_constraints.items():
            if passive_name in self.full_joint_names:
                p_idx = self.full_joint_names.index(passive_name)
                m_name = rule['master']
                if m_name in self.active_joint_names:
                    a_idx = self.active_joint_names.index(m_name)
                    self.mimic_map_list.append((p_idx, a_idx, rule['multiplier']))

        # 3. Wrap Chain
        self.chain = MimicChainWrapper(real_chain, self)

        # 4. Extract Limits for Hard Clamp
        full_lower = []
        full_upper = []
        def get_limits_recurse(body):
            if body.joint.joint_type != "fixed":
                full_lower.append(body.joint.range[0])
                full_upper.append(body.joint.range[1])
            for child in body.children: get_limits_recurse(child)
        get_limits_recurse(self.chain._root) # Uses wrapper->real_chain

        self.joints_lower = []
        self.joints_upper = []
        for idx in self.active_indices_in_full:
            self.joints_lower.append(full_lower[idx])
            self.joints_upper.append(full_upper[idx])
        self.joints_lower = torch.tensor(self.joints_lower, dtype=torch.float, device=device)
        self.joints_upper = torch.tensor(self.joints_upper, dtype=torch.float, device=device)

        # 5. Load Meshes (Visual)
        self.mesh = {}
        def build_mesh_recurse(body):
            if (len(body.link.visuals) > 0):
                link_vertices = []
                link_faces = []
                n_link_vertices = 0
                for visual in body.link.visuals:
                    scale = torch.tensor([1, 1, 1], dtype=torch.float, device=device)
                    if visual.geom_type == "box":
                        link_mesh = trimesh.primitives.Box(extents=2*visual.geom_param)
                    elif visual.geom_type == "capsule":
                        link_mesh = trimesh.primitives.Capsule(radius=visual.geom_param[0], height=visual.geom_param[1]*2).apply_translation((0, 0, -visual.geom_param[1]))
                    else:
                        geom0 = visual.geom_param[0]
                        if isinstance(geom0, str):
                            if ":" in geom0: mesh_file = geom0.split(":")[1] + ".obj"
                            else: mesh_file = os.path.basename(geom0)
                        else: raise TypeError(f"Unsupported geom_param: {geom0}")

                        mesh_full_path = os.path.join(mesh_path, mesh_file)
                        link_mesh = trimesh.load_mesh(mesh_full_path, process=False)
                        if len(visual.geom_param) > 1 and visual.geom_param[1] is not None:
                            scale = (visual.geom_param[1]).to(dtype=torch.float, device=device)

                    vertices = torch.tensor(link_mesh.vertices, dtype=torch.float, device=device)
                    faces = torch.tensor(link_mesh.faces, dtype=torch.float, device=device)
                    
                    # Apply XML offset/scale
                    # pos = visual.offset.to(dtype=torch.float, device=device)
                    # vertices = vertices * scale
                    # vertices = pos.transform_points(vertices)
                    
                    link_vertices.append(vertices)
                    link_faces.append(faces + n_link_vertices)
                    n_link_vertices += len(vertices)
                link_vertices = torch.cat(link_vertices, dim=0)
                link_faces = torch.cat(link_faces, dim=0)
                self.mesh[body.link.name] = {'vertices': link_vertices, 'faces': link_faces}
            for children in body.children: build_mesh_recurse(children)
        
        build_mesh_recurse(self.chain._root)

        # Legacy variables
        self.hand_pose = None
        self.global_translation = None
        self.global_rotation = None
        self.current_status = None

    def expand_active_to_full(self, active_joints):
        """Helper to expand 7-DoF -> 17-DoF with Hard Clamp"""
        # --- [关键修复] 硬截断：防止可视化时出现反向扭曲 ---
        active_joints = torch.clamp(active_joints, min=self.joints_lower, max=self.joints_upper)
        # -----------------------------------------------
        
        batch_size = active_joints.shape[0]
        full_joints = torch.zeros((batch_size, self.n_full_dofs), dtype=torch.float, device=self.device)
        for i, full_idx in enumerate(self.active_indices_in_full):
            full_joints[:, full_idx] = active_joints[:, i]
        for passive_idx, active_idx_in_active, multiplier in self.mimic_map_list:
            full_joints[:, passive_idx] = active_joints[:, active_idx_in_active] * multiplier
        return full_joints

    def set_parameters(self, hand_pose):
        self.hand_pose = hand_pose
        if self.hand_pose.requires_grad: self.hand_pose.retain_grad()
        self.global_translation = self.hand_pose[:, 0:3]
        self.global_rotation = robust_compute_rotation_matrix_from_ortho6d(self.hand_pose[:, 3:9])
        
        # Wrapper handles expansion + clamping
        self.current_status = self.chain.forward_kinematics(self.hand_pose[:, 9:])

    def get_trimesh_data(self, i):
        data = trimesh.Trimesh()
        for link_name in self.mesh:
            v = self.current_status[link_name].transform_points(self.mesh[link_name]['vertices'])
            if len(v.shape) == 3: v = v[i]
            v = v @ self.global_rotation[i].T + self.global_translation[i]
            v = v.detach().cpu()
            f = self.mesh[link_name]['faces'].detach().cpu()
            data += trimesh.Trimesh(vertices=v, faces=f)
        return data