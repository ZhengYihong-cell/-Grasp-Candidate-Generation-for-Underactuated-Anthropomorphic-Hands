"""
Last modified date: 2025.12.12
Author: DexGraspNet 灵心巧手
Description: HandModel for O7 right hand (mesh-only, STL, auto unit scaling)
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


class HandModel:
    """
    Hand model for O7 right hand.

    约定：
    - 使用 MJCF + pytorch_kinematics 做前向运动学；
    - 所有 link 都用 STL mesh 做碰撞几何；
    - SDF 符号：在手内部为正，在手外部为负（与 DexGraspNet 原版 energy.py 中 E_pen 的注释保持一致）。
    """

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

        # 从 MJCF 构建 kinematic chain
        with open(mjcf_path, "r") as f:
            mjcf_text = f.read()
        self.chain = pk.build_chain_from_mjcf(mjcf_text).to(dtype=torch.float, device=device)
        self.n_dofs = len(self.chain.get_joint_parameter_names())

        # 读入 JSON 的接触点 / 穿透关键点（在手局部坐标系下）
        contact_points = json.load(open(contact_points_path, "r")) if contact_points_path is not None else None
        penetration_points = json.load(open(penetration_points_path, "r")) if penetration_points_path is not None else None

        # 每个 link 的 mesh / 关键点 / 采样点
        self.mesh = {}
        areas = {}

        # 标志位：如果检测到 STL 是毫米单位，则统一缩放到米
        self.is_scaled_down = False

        def build_mesh_recurse(body):
            """
            递归遍历 kinematic chain，把每个有 visual 的 link 的 mesh、接触点等全部整理进 self.mesh。
            这里只针对 O7：所有视觉几何都应为 mesh (STL)。
            """
            if len(body.link.visuals) > 0:
                link_name = body.link.name
                link_vertices_list = []
                link_faces_list = []
                n_link_vertices = 0

                for visual in body.link.visuals:
                    # 对 O7，只接受 mesh；如果还有 box / capsule，说明 MJCF 和我们假设不一致，直接报错。
                    if visual.geom_type != "mesh":
                        raise ValueError(
                            f"O7 HandModel only supports mesh geometries, but got '{visual.geom_type}' on link '{link_name}'."
                        )

                    # 默认 XML scale
                    scale = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float, device=device)

                    # 1. 解析 mesh 文件名
                    original_filename = visual.geom_param[0]
                    filename = os.path.basename(original_filename)
                    target_path = os.path.join(mesh_path, filename)
                    if not os.path.exists(target_path):
                        # 兼容 MJCF 里直接写绝对路径 / 相对路径的情况
                        target_path = original_filename

                    # 2. 加载 STL 网格
                    link_mesh = tm.load_mesh(target_path, process=False)

                    # 3. 自动单位检测与缩放：若顶点坐标绝对值最大值 > 1.0，则视为毫米，整体缩放到米
                    mesh_max = np.max(np.abs(link_mesh.vertices))
                    if mesh_max > 1.0:
                        # 只要任意一个 link 检测到是 mm，就认为整只手的 JSON 关键点也在 mm 单位
                        self.is_scaled_down = True
                        link_mesh.vertices *= 0.001

                    # 4. 应用 XML 中定义的 scale（避免与 0.001 双重缩放）
                    if visual.geom_param[1] is not None:
                        xml_scale = torch.tensor(visual.geom_param[1], dtype=torch.float, device=device)

                        is_default_scale = torch.allclose(xml_scale, torch.ones(3, device=device))
                        is_mm_scale = torch.allclose(
                            xml_scale,
                            torch.tensor([0.001, 0.001, 0.001], dtype=torch.float, device=device),
                        )

                        if not is_default_scale:
                            # 如果 STL 顶点已经按 0.001 修过，并且 XML 里也写了 0.001，就跳过 XML 的这一步缩放
                            if self.is_scaled_down and is_mm_scale:
                                pass
                            else:
                                scale = xml_scale

                    # 5. 顶点 / 面索引转成 torch，应用 scale 和 link 的 offset 变换
                    vertices = torch.tensor(link_mesh.vertices, dtype=torch.float, device=device)
                    faces = torch.tensor(link_mesh.faces, dtype=torch.long, device=device)

                    # visual.offset 是一个 SE(3) 变换（pytorch_kinematics 的 Transform3d）
                    pos = visual.offset.to(self.device)
                    vertices = vertices * scale
                    vertices = pos.transform_points(vertices)

                    link_vertices_list.append(vertices)
                    link_faces_list.append(faces + n_link_vertices)
                    n_link_vertices += vertices.shape[0]

                # 拼接当前 link 的所有 visual mesh
                link_vertices = torch.cat(link_vertices_list, dim=0)
                link_faces = torch.cat(link_faces_list, dim=0)

                # 处理 JSON 中的接触点 / 穿透关键点（在手局部坐标系）
                cp_tensor = None
                if contact_points is not None and link_name in contact_points:
                    cp_tensor = torch.tensor(contact_points[link_name], dtype=torch.float32, device=device).reshape(-1, 3)
                    # 如果 mesh 做了 mm→m 的缩放，且 JSON 里的坐标明显是 mm，也要同步缩放
                    if self.is_scaled_down and cp_tensor.abs().max() > 1.0:
                        cp_tensor *= 0.001

                pk_tensor = None
                if penetration_points is not None and link_name in penetration_points:
                    pk_tensor = torch.tensor(penetration_points[link_name], dtype=torch.float32, device=device).reshape(-1, 3)
                    if self.is_scaled_down and pk_tensor.abs().max() > 1.0:
                        pk_tensor *= 0.001

                # 保存 mesh 和关键点
                self.mesh[link_name] = {
                    "vertices": link_vertices,
                    "faces": link_faces,
                    "contact_candidates": cp_tensor,
                    "penetration_keypoints": pk_tensor,
                }

                # 生成面片顶点：供 TorchSDF 做 SDF 计算
                link_face_verts = index_vertices_by_faces(link_vertices, link_faces)
                self.mesh[link_name]["face_verts"] = link_face_verts

                # 面积，用于后面 surface_points 采样均匀分配
                areas[link_name] = tm.Trimesh(
                    link_vertices.detach().cpu().numpy(),
                    link_faces.detach().cpu().numpy(),
                ).area.item()

            # 递归处理子节点
            for child in body.children:
                build_mesh_recurse(child)

        # 从根节点开始构建所有 link 的 mesh
        build_mesh_recurse(self.chain._root)

        # 关节名 / 上下界
        self.joints_names = []
        self.joints_lower = []
        self.joints_upper = []

        def set_joint_range_recurse(body):
            if body.joint.joint_type != "fixed":
                self.joints_names.append(body.joint.name)
                self.joints_lower.append(body.joint.range[0])
                self.joints_upper.append(body.joint.range[1])
            for child in body.children:
                set_joint_range_recurse(child)

        set_joint_range_recurse(self.chain._root)
        self.joints_lower = torch.stack(self.joints_lower).float().to(device)
        self.joints_upper = torch.stack(self.joints_upper).float().to(device)

        # 采样手表面点（用于可视化 / 物体→手的 SDF 近似）
        total_area = sum(areas.values())
        if n_surface_points > 0 and total_area > 0:
            num_samples = {
                link_name: int(areas[link_name] / total_area * n_surface_points)
                for link_name in self.mesh
            }
            if len(num_samples) > 0:
                # 把四舍五入造成的误差补到第一个 link 上
                first_key = list(num_samples.keys())[0]
                num_samples[first_key] += n_surface_points - sum(num_samples.values())

            for link_name in self.mesh:
                if num_samples[link_name] == 0:
                    self.mesh[link_name]["surface_points"] = torch.zeros(
                        (0, 3), dtype=torch.float, device=device
                    )
                    continue

                mesh = pytorch3d.structures.Meshes(
                    self.mesh[link_name]["vertices"].unsqueeze(0),
                    self.mesh[link_name]["faces"].unsqueeze(0),
                )
                dense_point_cloud = pytorch3d.ops.sample_points_from_meshes(
                    mesh, num_samples=100 * num_samples[link_name]
                )
                surface_points = pytorch3d.ops.sample_farthest_points(
                    dense_point_cloud, K=num_samples[link_name]
                )[0][0]
                self.mesh[link_name]["surface_points"] = surface_points.to(
                    dtype=torch.float, device=device
                )
        else:
            for link_name in self.mesh:
                self.mesh[link_name]["surface_points"] = torch.zeros(
                    (0, 3), dtype=torch.float, device=device
                )

        # link_name → 索引
        self.link_name_to_link_index = {
            link_name: i for i, link_name in enumerate(self.mesh)
        }

        # ====== 接触点 / 穿透点的全局索引构造（保持与 DexGraspNet 原版逻辑一致）======

        # contact_candidates
        if contact_points is not None:
            # 保留 None，使长度与 self.mesh 一致
            self.contact_candidates = [
                self.mesh[link_name]["contact_candidates"] for link_name in self.mesh
            ]

            # global_index_to_link_index：跳过 None，但记录每个点来自哪个 link
            self.global_index_to_link_index = []
            for i, candidates in enumerate(self.contact_candidates):
                if candidates is not None:
                    self.global_index_to_link_index.extend([i] * len(candidates))

            valid_candidates = [c for c in self.contact_candidates if c is not None]
            if len(valid_candidates) > 0:
                self.contact_candidates = torch.cat(valid_candidates, dim=0)
                self.global_index_to_link_index = torch.tensor(
                    self.global_index_to_link_index, dtype=torch.long, device=device
                )
                self.n_contact_candidates = self.contact_candidates.shape[0]
            else:
                self.n_contact_candidates = 0
                self.contact_candidates = torch.zeros((0, 3), device=device)
                self.global_index_to_link_index = torch.zeros((0,), dtype=torch.long, device=device)
        else:
            self.n_contact_candidates = 0
            self.contact_candidates = torch.zeros((0, 3), device=device)
            self.global_index_to_link_index = torch.zeros((0,), dtype=torch.long, device=device)

        # penetration_keypoints
        if penetration_points is not None:
            self.penetration_keypoints = [
                self.mesh[link_name]["penetration_keypoints"] for link_name in self.mesh
            ]
            self.global_index_to_link_index_penetration = []

            for i, keypoints in enumerate(self.penetration_keypoints):
                if keypoints is not None:
                    self.global_index_to_link_index_penetration.extend([i] * len(keypoints))

            valid_keypoints = [p for p in self.penetration_keypoints if p is not None]
            if len(valid_keypoints) > 0:
                self.penetration_keypoints = torch.cat(valid_keypoints, dim=0)
                self.global_index_to_link_index_penetration = torch.tensor(
                    self.global_index_to_link_index_penetration,
                    dtype=torch.long,
                    device=device,
                )
                self.n_keypoints = self.penetration_keypoints.shape[0]
            else:
                self.n_keypoints = 0
        else:
            self.n_keypoints = 0

        # 运行时状态
        self.hand_pose = None
        self.contact_point_indices = None
        self.global_translation = None
        self.global_rotation = None
        self.current_status = None
        self.contact_points = None

    # ======================================================================
    #  设置手的位姿参数 hand_pose，并根据 contact_point_indices 投影接触点
    # ======================================================================
    def set_parameters(self, hand_pose: torch.Tensor, contact_point_indices: torch.Tensor = None):
        """
        hand_pose: (B, 3 + 6 + n_dofs)
            [0:3]   平移
            [3:9]   6D 旋转
            [9:]    关节角
        contact_point_indices: (B, N_c)
            全局接触点索引（在 self.contact_candidates 中的下标）
        """
        self.hand_pose = hand_pose
        if self.hand_pose.requires_grad:
            self.hand_pose.retain_grad()

        # 手根在世界坐标系下的位姿
        self.global_translation = self.hand_pose[:, 0:3]                                   # (B, 3)
        self.global_rotation = robust_compute_rotation_matrix_from_ortho6d(self.hand_pose[:, 3:9])  # (B, 3, 3)

        # 链式前向运动学：得到每个 link 在手坐标系下的 SE(3) 变换
        self.current_status = self.chain.forward_kinematics(self.hand_pose[:, 9:])

        if contact_point_indices is not None and self.n_contact_candidates > 0:
            self.contact_point_indices = contact_point_indices  # (B, N_c)
            batch_size, n_contact = contact_point_indices.shape

            # 先在手局部坐标系下取出所有接触点的局部坐标
            self.contact_points = self.contact_candidates[self.contact_point_indices]  # (B, N_c, 3)

            # 对应的 link 索引
            link_indices = self.global_index_to_link_index[self.contact_point_indices]  # (B, N_c)

            # 为每个接触点匹配对应 link 的 4x4 变换矩阵
            transforms = torch.zeros(batch_size, n_contact, 4, 4, dtype=torch.float, device=self.device)
            for link_name in self.mesh:
                link_id = self.link_name_to_link_index[link_name]
                mask = link_indices == link_id
                if not torch.any(mask):
                    continue
                cur = self.current_status[link_name].get_matrix().unsqueeze(1).expand(batch_size, n_contact, 4, 4)
                transforms[mask] = cur[mask]

            # 齐次坐标变换到手坐标系，再变到世界坐标系
            contact_points_h = torch.cat(
                [self.contact_points, torch.ones(batch_size, n_contact, 1, dtype=torch.float, device=self.device)],
                dim=2,
            )  # (B, N_c, 4)
            contact_points_hand = (transforms @ contact_points_h.unsqueeze(3))[:, :, :3, 0]  # (B, N_c, 3)
            self.contact_points = (
                contact_points_hand @ self.global_rotation.transpose(1, 2) + self.global_translation.unsqueeze(1)
            )

    # ======================================================================
    #  物体表面点 → 手表面 mesh 的带符号距离（内部为正，外部为负）
    # ======================================================================
    def cal_distance(self, x: torch.Tensor) -> torch.Tensor:
        """
        计算点云 x 到 O7 手表面 mesh 的带符号距离（按 link 聚合，取最大值）。

        参数
        ----
        x: (B, N, 3) torch.Tensor
            物体表面采样点，在世界坐标系下

        返回
        ----
        dis: (B, N) torch.Tensor
            带符号距离。>0：点在手内部（穿透）；<=0：点在手外侧或恰在表面。
        """
        dis_list = []

        # 把点从世界坐标系先变换到“手根坐标系”
        x_hand = (x - self.global_translation.unsqueeze(1)) @ self.global_rotation  # (B, N, 3)

        # 不参与 SDF 的 link（手掌基座）
        ignore_links = ["hand_base_link"]

        for link_name, link_data in self.mesh.items():
            if link_name in ignore_links:
                continue

            # 当前 link 在手坐标系下的 4x4 变换矩阵
            matrix = self.current_status[link_name].get_matrix()  # (B, 4, 4)

            # 把点变换到 link 局部坐标系
            R = matrix[:, :3, :3]           # (B,3,3)
            t = matrix[:, :3, 3]            # (B,3)
            x_local = (x_hand - t.unsqueeze(1)) @ R               # (B,N,3)
            x_local = x_local.reshape(-1, 3)                       # (B*N,3)

            # 所有 link 都使用 mesh SDF
            face_verts = link_data["face_verts"]                   # (F,3,3)
            dis_sq, dis_signs, _, _ = compute_sdf(x_local, face_verts)
            dis_local = torch.sqrt(dis_sq + 1e-8)                  # (B*N,)

            # 按 DexGraspNet 的约定：内部为正，外部为负
            dis_local = dis_local * (-dis_signs)

            dis_list.append(dis_local.reshape(x.shape[0], x.shape[1]))

        if len(dis_list) > 0:
            # 一个点对整只手的距离 = 对所有 link 的距离取 max
            dis = torch.max(torch.stack(dis_list, dim=0), dim=0)[0]
        else:
            dis = torch.zeros(x.shape[0], x.shape[1], device=self.device)

        return dis

    # ======================================================================
    #  手自身的自穿透能量（与 DexGraspNet 原版保持一致）
    # ======================================================================
    def self_penetration(self) -> torch.Tensor:
        batch_size = self.global_translation.shape[0]
        if self.n_keypoints == 0:
            return torch.zeros(batch_size, device=self.device)

        # 把所有穿透关键点复制到每个 batch
        points = self.penetration_keypoints.clone().repeat(batch_size, 1, 1)  # (B, K, 3)
        link_indices = self.global_index_to_link_index_penetration.clone().repeat(batch_size, 1)  # (B, K)

        transforms = torch.zeros(batch_size, self.n_keypoints, 4, 4, dtype=torch.float, device=self.device)

        for link_name in self.mesh:
            link_id = self.link_name_to_link_index[link_name]
            mask = link_indices == link_id
            if not torch.any(mask):
                continue
            cur = self.current_status[link_name].get_matrix().unsqueeze(1).expand(
                batch_size, self.n_keypoints, 4, 4
            )
            transforms[mask] = cur[mask]

        # 关键点从各自 link 局部坐标系 → 手坐标系 → 世界坐标系
        points_h = torch.cat(
            [points, torch.ones(batch_size, self.n_keypoints, 1, dtype=torch.float, device=self.device)], dim=2
        )
        points_world = (transforms @ points_h.unsqueeze(3))[:, :, :3, 0]
        points_world = points_world @ self.global_rotation.transpose(1, 2) + self.global_translation.unsqueeze(1)

        # 两两点之间的距离
        dis = (points_world.unsqueeze(1) - points_world.unsqueeze(2) + 1e-13).square().sum(3).sqrt()
        dis = torch.where(dis < 1e-6, 1e6 * torch.ones_like(dis), dis)  # 避免除 0

        dis = 0.02 - dis
        E_spen = torch.where(dis > 0, dis, torch.zeros_like(dis))
        return E_spen.sum((1, 2))

    # ======================================================================
    #  导出手表面的采样点（世界坐标系）
    # ======================================================================
    def get_surface_points(self) -> torch.Tensor:
        points = []
        batch_size = self.global_translation.shape[0]

        for link_name, link_data in self.mesh.items():
            surface_points = link_data["surface_points"]  # (Ns,3)
            n_surface_points = surface_points.shape[0]
            if n_surface_points == 0:
                continue

            pts_link = self.current_status[link_name].transform_points(surface_points)  # (B or 1, Ns, 3)
            if 1 < batch_size != pts_link.shape[0]:
                pts_link = pts_link.expand(batch_size, n_surface_points, 3)

            points.append(pts_link)

        points = torch.cat(points, dim=-2).to(self.device)  # (B, N_total, 3)
        points = points @ self.global_rotation.transpose(1, 2) + self.global_translation.unsqueeze(1)
        return points

    # ======================================================================
    #  导出接触候选点（世界坐标系）
    # ======================================================================
    def get_contact_candidates(self) -> torch.Tensor:
        points = []
        batch_size = self.global_translation.shape[0]

        for link_name, link_data in self.mesh.items():
            if (
                "contact_candidates" not in link_data
                or link_data["contact_candidates"] is None
                or link_data["contact_candidates"].shape[0] == 0
            ):
                continue

            n_pts = link_data["contact_candidates"].shape[0]
            pts_link = self.current_status[link_name].transform_points(link_data["contact_candidates"])
            if 1 < batch_size != pts_link.shape[0]:
                pts_link = pts_link.expand(batch_size, n_pts, 3)
            points.append(pts_link)

        if len(points) > 0:
            points = torch.cat(points, dim=-2).to(self.device)
            points = points @ self.global_rotation.transpose(1, 2) + self.global_translation.unsqueeze(1)
        else:
            points = torch.zeros((batch_size, 0, 3), device=self.device)
        return points

    # ======================================================================
    #  导出穿透关键点（世界坐标系）
    # ======================================================================
    def get_penetraion_keypoints(self) -> torch.Tensor:
        points = []
        batch_size = self.global_translation.shape[0]

        for link_name, link_data in self.mesh.items():
            if (
                "penetration_keypoints" not in link_data
                or link_data["penetration_keypoints"] is None
                or link_data["penetration_keypoints"].shape[0] == 0
            ):
                continue

            n_pts = link_data["penetration_keypoints"].shape[0]
            pts_link = self.current_status[link_name].transform_points(link_data["penetration_keypoints"])
            if 1 < batch_size != pts_link.shape[0]:
                pts_link = pts_link.expand(batch_size, n_pts, 3)
            points.append(pts_link)

        if len(points) > 0:
            points = torch.cat(points, dim=-2).to(self.device)
            points = points @ self.global_rotation.transpose(1, 2) + self.global_translation.unsqueeze(1)
        else:
            points = torch.zeros((batch_size, 0, 3), device=self.device)
        return points

    # ======================================================================
    #  Plotly 可视化：返回整只手的 Mesh3d / contact points
    # ======================================================================
    def get_plotly_data(
        self,
        i: int,
        opacity: float = 0.5,
        color: str = "lightblue",
        with_contact_points: bool = False,
        pose: np.ndarray = None,
    ):
        """
        i: 第 i 个 batch
        pose: 如果不为 None，则再额外乘一个外部 SE(3) 变换（numpy 4x4）
        """
        if pose is not None:
            pose = np.array(pose, dtype=np.float32)

        data = []

        for link_name, link_data in self.mesh.items():
            v = self.current_status[link_name].transform_points(link_data["vertices"])
            if v.ndim == 3:
                v = v[i]
            v = v @ self.global_rotation[i].T + self.global_translation[i]
            v = v.detach().cpu()
            f = link_data["faces"].detach().cpu()

            if pose is not None:
                v = v @ pose[:3, :3].T + pose[:3, 3]

            data.append(
                go.Mesh3d(
                    x=v[:, 0],
                    y=v[:, 1],
                    z=v[:, 2],
                    i=f[:, 0],
                    j=f[:, 1],
                    k=f[:, 2],
                    color=color,
                    opacity=opacity,
                )
            )

        if with_contact_points and self.contact_points is not None:
            contact_points = self.contact_points[i].detach().cpu()
            if pose is not None:
                contact_points = contact_points @ pose[:3, :3].T + pose[:3, 3]
            data.append(
                go.Scatter3d(
                    x=contact_points[:, 0],
                    y=contact_points[:, 1],
                    z=contact_points[:, 2],
                    mode="markers",
                    marker=dict(color="red", size=5),
                )
            )

        return data
