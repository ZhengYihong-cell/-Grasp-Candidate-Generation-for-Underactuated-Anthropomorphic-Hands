"""
Last modified date: 2023.02.23
Author: Ruicheng Wang
Description: Class HandModelMJCFLite, for visualization only
"""

import os
import torch
from utils.rot6d import robust_compute_rotation_matrix_from_ortho6d
import pytorch_kinematics as pk
import trimesh


class HandModelMJCFLite:
    def __init__(self, mjcf_path, mesh_path=None, device='cpu'):
        """
        Create a Lite Hand Model for a MJCF robot
        
        Parameters
        ----------
        mjcf_path: str
            path to mjcf file
        mesh_path: str
            path to mesh directory
        device: str | torch.Device
            device for torch tensors
        """

        self.device = device
        self.chain = pk.build_chain_from_mjcf(
            open(mjcf_path).read()).to(dtype=torch.float, device=device)
        self.n_dofs = len(self.chain.get_joint_parameter_names())

        self.mesh = {}

        # def build_mesh_recurse(body):
        #     if (len(body.link.visuals) > 0):
        #         link_vertices = []
        #         link_faces = []
        #         n_link_vertices = 0
        #         for visual in body.link.visuals:
        #             scale = torch.tensor(
        #                 [1, 1, 1], dtype=torch.float, device=device)
        #             if visual.geom_type == "box":
        #                 link_mesh = trimesh.primitives.Box(
        #                     extents=2*visual.geom_param)
        #             elif visual.geom_type == "capsule":
        #                 link_mesh = trimesh.primitives.Capsule(
        #                     radius=visual.geom_param[0], height=visual.geom_param[1]*2).apply_translation((0, 0, -visual.geom_param[1]))
        #             else:
        #                 link_mesh = trimesh.load_mesh(
        #                     os.path.join(mesh_path, visual.geom_param[0].split(":")[1]+".obj"), process=False)
        #                 if visual.geom_param[1] is not None:
        #                     scale = (visual.geom_param[1]).to(dtype=torch.float, device=device)
        #             vertices = torch.tensor(
        #                 link_mesh.vertices, dtype=torch.float, device=device)
        #             faces = torch.tensor(
        #                 link_mesh.faces, dtype=torch.float, device=device)
        #             pos = visual.offset.to(dtype=torch.float, device=device)
        #             vertices = vertices * scale
        #             vertices = pos.transform_points(vertices)
        #             link_vertices.append(vertices)
        #             link_faces.append(faces + n_link_vertices)
        #             n_link_vertices += len(vertices)
        #         link_vertices = torch.cat(link_vertices, dim=0)
        #         link_faces = torch.cat(link_faces, dim=0)
        #         self.mesh[body.link.name] = {'vertices': link_vertices,
        #                                      'faces': link_faces,
        #                                      }
        #     for children in body.children:
        #         build_mesh_recurse(children)
        def build_mesh_recurse(body):
            if (len(body.link.visuals) > 0):
                link_vertices = []
                link_faces = []
                n_link_vertices = 0
                for visual in body.link.visuals:
                    scale = torch.tensor(
                        [1, 1, 1], dtype=torch.float, device=device)
                    if visual.geom_type == "box":
                        link_mesh = trimesh.primitives.Box(
                            extents=2*visual.geom_param)
                    elif visual.geom_type == "capsule":
                        link_mesh = trimesh.primitives.Capsule(
                            radius=visual.geom_param[0],
                            height=visual.geom_param[1]*2
                        ).apply_translation((0, 0, -visual.geom_param[1]))
                    else:
                        # === 这里开始是我们改的部分：兼容 ShadowHand + O7 ===
                        geom0 = visual.geom_param[0]

                        # geom0 可能是：
                        # - "shadow_hand:ffdistal" 这种（原 ShadowHand）
                        # - "index_proximal.STL" 这种（O7）
                        # - "meshes/index_proximal.STL" 这种（带相对路径）
                        if isinstance(geom0, str):
                            if ":" in geom0:
                                # 原来的 ShadowHand 逻辑：取冒号后面，加 .obj
                                mesh_file = geom0.split(":")[1] + ".obj"
                            else:
                                # 没有冒号，就直接当文件名用（兼容 .STL / .stl 等）
                                mesh_file = os.path.basename(geom0)
                        else:
                            raise TypeError(f"Unsupported geom_param[0] type: {type(geom0)}")

                        mesh_full_path = os.path.join(mesh_path, mesh_file)
                        # 调试时可以打开下面一行看实际加载的路径
                        # print("Loading mesh:", mesh_full_path)

                        link_mesh = trimesh.load_mesh(mesh_full_path, process=False)

                        # 有些 MJCF 会在 geom_param[1] 里带一个 scale
                        if len(visual.geom_param) > 1 and visual.geom_param[1] is not None:
                            scale = (visual.geom_param[1]).to(dtype=torch.float, device=device)
                        # === 改动结束 ===

                    vertices = torch.tensor(
                        link_mesh.vertices, dtype=torch.float, device=device)
                    faces = torch.tensor(
                        link_mesh.faces, dtype=torch.float, device=device)
                    # pos = visual.offset.to(dtype=torch.float, device=device)
                    # vertices = vertices * scale
                    # vertices = pos.transform_points(vertices)
                    link_vertices.append(vertices)
                    link_faces.append(faces + n_link_vertices)
                    n_link_vertices += len(vertices)
                link_vertices = torch.cat(link_vertices, dim=0)
                link_faces = torch.cat(link_faces, dim=0)
                self.mesh[body.link.name] = {'vertices': link_vertices,
                                             'faces': link_faces,
                                             }
            for children in body.children:
                build_mesh_recurse(children)
        build_mesh_recurse(self.chain._root)

        self.joints_names = []
        self.joints_lower = []
        self.joints_upper = []

        def set_joint_range_recurse(body):
            if body.joint.joint_type != "fixed":
                self.joints_names.append(body.joint.name)
                self.joints_lower.append(body.joint.range[0])
                self.joints_upper.append(body.joint.range[1])
            for children in body.children:
                set_joint_range_recurse(children)
        set_joint_range_recurse(self.chain._root)
        self.joints_lower = torch.stack(
            self.joints_lower).float().to(device)
        self.joints_upper = torch.stack(
            self.joints_upper).float().to(device)

        self.hand_pose = None
        self.global_translation = None
        self.global_rotation = None
        self.current_status = None

    def set_parameters(self, hand_pose):
        """
        Set translation, rotation, and joint angles of grasps
        
        Parameters
        ----------
        hand_pose: (B, 3+6+`n_dofs`) torch.FloatTensor
            translation, rotation in rot6d, and joint angles
        """
        self.hand_pose = hand_pose
        if self.hand_pose.requires_grad:
            self.hand_pose.retain_grad()
        self.global_translation = self.hand_pose[:, 0:3]
        self.global_rotation = robust_compute_rotation_matrix_from_ortho6d(
            self.hand_pose[:, 3:9])
        self.current_status = self.chain.forward_kinematics(
            self.hand_pose[:, 9:])

    def get_trimesh_data(self, i):
        """
        Get full mesh
        
        Returns
        -------
        data: trimesh.Trimesh
        """
        data = trimesh.Trimesh()
        for link_name in self.mesh:
            v = self.current_status[link_name].transform_points(
                self.mesh[link_name]['vertices'])
            if len(v.shape) == 3:
                v = v[i]
            v = v @ self.global_rotation[i].T + self.global_translation[i]
            v = v.detach().cpu()
            f = self.mesh[link_name]['faces'].detach().cpu()
            data += trimesh.Trimesh(vertices=v, faces=f)
        return data
