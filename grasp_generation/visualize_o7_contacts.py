# # #!/usr/bin/env python3
# # # -*- coding: utf-8 -*-

# # """
# # visualize_o7_contacts.py (Synced with o7_init_sync)
# # Fixed: origin_size=0 causing blank screen bug.
# # """

# # import os
# # import argparse
# # import numpy as np
# # import torch
# # import trimesh
# # import transforms3d.euler

# # # ------------------------- 基础工具函数 -------------------------

# # def build_hand_pose_from_qpos(qpos_dict: dict) -> torch.Tensor:
# #     """
# #     根据 qpos 字典构造 26 维 hand_pose。
# #     """
# #     translation_names = ['WRJTx', 'WRJTy', 'WRJTz']
# #     rot_euler_names = ['WRJRx', 'WRJRy', 'WRJRz']
# #     joint_names = [
# #         'thumb_cmc_roll', 'thumb_cmc_yaw', 'thumb_cmc_pitch',
# #         'thumb_mcp', 'thumb_ip',
# #         'index_mcp_pitch', 'index_pip', 'index_dip',
# #         'middle_mcp_pitch', 'middle_pip', 'middle_dip',
# #         'ring_mcp_pitch', 'ring_pip', 'ring_dip',
# #         'pinky_mcp_pitch', 'pinky_pip', 'pinky_dip',
# #     ]

# #     # 1. 平移
# #     trans = np.array([qpos_dict[n] for n in translation_names], dtype=np.float32)

# #     # 2. 旋转
# #     euler = np.array([qpos_dict[n] for n in rot_euler_names], dtype=np.float32)
    
# #     # [DEBUG] 打印欧拉角
# #     print(f"[DEBUG] Raw Euler Angles (rad): {euler}")
    
# #     R = transforms3d.euler.euler2mat(float(euler[0]), float(euler[1]), float(euler[2]), axes='sxyz')
# #     rot6d = R[:, :2].reshape(-1).astype(np.float32)

# #     # 3. 关节
# #     joints = np.array([qpos_dict[n] for n in joint_names], dtype=np.float32)

# #     hand_pose_np = np.concatenate([trans, rot6d, joints], axis=0)  # (26,)
# #     return torch.from_numpy(hand_pose_np)


# # def make_pointcloud(points_xyz: np.ndarray, rgba=(255, 0, 0, 255)) -> trimesh.points.PointCloud:
# #     if points_xyz is None or len(points_xyz) == 0:
# #         return None
# #     pts = np.asarray(points_xyz, dtype=np.float32).reshape(-1, 3)
# #     colors = np.tile(np.array(rgba, dtype=np.uint8)[None, :], (pts.shape[0], 1))
# #     return trimesh.points.PointCloud(pts, colors=colors)


# # def make_segments_path(p0: np.ndarray, p1: np.ndarray, rgba=(0, 255, 255, 255)) -> trimesh.path.Path3D:
# #     p0 = np.asarray(p0, dtype=np.float32).reshape(-1, 3)
# #     p1 = np.asarray(p1, dtype=np.float32).reshape(-1, 3)
# #     if p0.shape[0] == 0:
# #         return None
# #     segs = np.stack([p0, p1], axis=1)
# #     path = trimesh.load_path(segs)
# #     n_ent = len(path.entities) if hasattr(path, "entities") else segs.shape[0]
# #     path.colors = np.tile(np.array(rgba, dtype=np.uint8)[None, :], (n_ent, 1))
# #     return path


# # def rgba_from_cmap(values_0_1: np.ndarray, cmap_name="viridis") -> np.ndarray:
# #     import matplotlib
# #     import matplotlib.cm as cm
# #     try:
# #         cmap = matplotlib.colormaps.get_cmap(cmap_name)
# #     except Exception:
# #         cmap = cm.get_cmap(cmap_name)
# #     v = np.clip(values_0_1, 0.0, 1.0)
# #     rgba = (cmap(v) * 255.0).astype(np.uint8)
# #     return rgba


# # def normalize01(x: np.ndarray, lo=None, hi=None, eps=1e-12) -> np.ndarray:
# #     x = np.asarray(x, dtype=np.float32)
# #     if lo is None:
# #         lo = float(np.min(x)) if x.size > 0 else 0.0
# #     if hi is None:
# #         hi = float(np.max(x)) if x.size > 0 else 1.0
# #     hi = max(hi, lo + eps)
# #     return (x - lo) / (hi - lo)


# # def select_contact_indices_by_object_distance(cand_world, obj_vertices, n_select, device):
# #     if cand_world.shape[0] == 0:
# #         return np.zeros((0,), dtype=np.int64)
# #     n_select = int(max(0, min(n_select, cand_world.shape[0])))

# #     cw = torch.tensor(cand_world, dtype=torch.float32, device=device)
# #     ov = torch.tensor(obj_vertices, dtype=torch.float32, device=device)
    
# #     d2 = (cw[:, None, :] - ov[None, :, :]).pow(2).sum(-1)
# #     dmin = torch.sqrt(d2.min(dim=1)[0] + 1e-12)
# #     idx = torch.argsort(dmin)[:n_select].detach().cpu().numpy().astype(np.int64)
# #     return idx


# # # ------------------------- 主程序 -------------------------

# # def main():
# #     parser = argparse.ArgumentParser()
# #     parser.add_argument("--idx", type=int, default=0, help="查看第几条抓取 (0-based)")
# #     parser.add_argument("--results_npy", type=str, default=None)
# #     parser.add_argument("--object_code", type=str, default=None)
    
# #     # 默认实验名
# #     parser.add_argument("--exp_name", type=str, default="o7_init_sync")
    
# #     parser.add_argument("--use_latest", action="store_true")
# #     parser.add_argument("--device", type=str, default=None)

# #     # show toggles
# #     parser.add_argument("--show_object", action="store_true")
# #     parser.add_argument("--show_hand", action="store_true")
# #     parser.add_argument("--show_candidates", action="store_true")
# #     parser.add_argument("--color_candidates_by_sdf", action="store_true")
# #     parser.add_argument("--cand_cmap", type=str, default="coolwarm")
# #     parser.add_argument("--cand_sdf_clip_mm", type=float, default=6.0)
# #     parser.add_argument("--show_contacts", action="store_true")
# #     parser.add_argument("--n_contacts_vis", type=int, default=512)
# #     parser.add_argument("--show_pen", action="store_true")
# #     parser.add_argument("--show_pen_pairs", action="store_true")
# #     parser.add_argument("--pen_thr", type=float, default=0.02)
# #     parser.add_argument("--show_surface", action="store_true")
# #     parser.add_argument("--n_hand_surface", type=int, default=0)
# #     parser.add_argument("--n_obj_surface", type=int, default=0)
# #     parser.add_argument("--link_to_object", action="store_true")
# #     parser.add_argument("--max_links", type=int, default=200)
# #     parser.add_argument("--link_dist_max", type=float, default=0.08)

# #     # visuals
# #     parser.add_argument("--hand_alpha", type=int, default=80)
# #     parser.add_argument("--obj_alpha", type=int, default=160)
# #     parser.add_argument("--auto_center", action="store_true")

# #     args = parser.parse_args()

# #     # device setup
# #     if args.device is None:
# #         device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# #     else:
# #         device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
# #     print("device:", device)

# #     this_dir = os.path.dirname(os.path.abspath(__file__))
# #     root_dir = os.path.dirname(this_dir)

# #     mjcf_path = os.path.join(this_dir, "mjcf", "o7_right", "o7_right_mjcf.xml")
# #     mesh_dir = os.path.join(this_dir, "mjcf", "o7_right", "meshes")
# #     contact_json = os.path.join(this_dir, "mjcf", "o7_right", "contact_points_o7.json")
# #     penetr_json = os.path.join(this_dir, "mjcf", "o7_right", "penetration_points_o7.json")

# #     # Find results file
# #     if args.results_npy is None:
# #         if args.use_latest:
# #             base = os.path.join(root_dir, "data", "experiments", args.exp_name, "latest", "results")
# #         else:
# #             base = os.path.join(root_dir, "data", "experiments", args.exp_name, "latest", "results")
        
# #         cand = []
# #         if os.path.isdir(base):
# #             for fn in os.listdir(base):
# #                 if fn.endswith("_close.npy"): cand.append(os.path.join(base, fn))
# #             if not cand:
# #                 for fn in os.listdir(base):
# #                     if fn.endswith(".npy"): cand.append(os.path.join(base, fn))
# #         if not cand:
# #             raise FileNotFoundError(f"未找到结果文件：{base}")
# #         cand.sort()
# #         results_npy = cand[0]
# #     else:
# #         results_npy = args.results_npy

# #     if not os.path.exists(results_npy):
# #         raise FileNotFoundError(f"找不到结果文件: {results_npy}")
# #     print("✅ results_npy:", results_npy)
# #     print("🕒 文件修改时间:", __import__("time").strftime("%Y-%m-%d %H:%M:%S", __import__("time").localtime(os.path.getmtime(results_npy))))

# #     # Determine object code
# #     object_code = args.object_code
# #     if object_code is None:
# #         bn = os.path.basename(results_npy)
# #         if bn.endswith("_close.npy"): object_code = bn.replace("_close.npy", "")
# #         elif bn.endswith(".npy"): object_code = bn.replace(".npy", "")
    
# #     print(f"[DEBUG] Object Code: {object_code}")

# #     # Load data
# #     data = np.load(results_npy, allow_pickle=True)
# #     idx = max(0, min(args.idx, len(data) - 1))
# #     grasp = data[idx]
# #     qpos = grasp["qpos"]
# #     scale = float(grasp.get("scale", 1.0))
# #     print(f"[DEBUG] Scale: {scale}")

# #     # Build Pose
# #     print("-" * 30)
# #     print("正在构建 Hand Pose...")
# #     if "hand_pose" in grasp:
# #         print("[INFO] 使用精确的 hand_pose 数据 (绕过 Euler 转换)")
# #         hand_pose = torch.from_numpy(grasp["hand_pose"]).float().unsqueeze(0).to(device)
# #     else:
# #         print("[INFO] 使用 qpos 字典重建 hand_pose")
# #         hand_pose = build_hand_pose_from_qpos(qpos).unsqueeze(0).to(device)

# #     # Load Object Mesh
# #     obj_mesh_path = os.path.join(root_dir, "data", "meshdata", object_code, "coacd", "decomposed.obj")
# #     if not os.path.exists(obj_mesh_path):
# #         raise FileNotFoundError(f"找不到物体 mesh: {obj_mesh_path}")
# #     obj_mesh = trimesh.load(obj_mesh_path, force="mesh", process=False)
# #     obj_mesh.apply_scale(scale)
    
# #     obj_center = obj_mesh.bounds.mean(axis=0)
# #     print(f"[DEBUG] Object Mesh Center (World): {obj_center}")

# #     # Import Models
# #     from utils.hand_model import HandModel
# #     from utils.hand_model_lite import HandModelMJCFLite

# #     # 1. Hand Model (Calculation)
# #     hand_model = HandModel(
# #         mjcf_path=mjcf_path,
# #         mesh_path=mesh_dir,
# #         contact_points_path=contact_json,
# #         penetration_points_path=penetr_json,
# #         n_surface_points=2000,
# #         device=device,
# #     )
# #     hand_model.set_parameters(hand_pose, contact_point_indices=None)

# #     # 2. Hand Lite (Visualization Mesh)
# #     hand_lite = HandModelMJCFLite(mjcf_path=mjcf_path, mesh_path=mesh_dir, device=device)
# #     hand_lite.set_parameters(hand_pose)
# #     hand_mesh = hand_lite.get_trimesh_data(0)

# #     # ------------------------- 对齐检查 -------------------------
# #     print("-" * 30)
# #     print("🛠️  开始对齐诊断 (Alignment Diagnostic)")
    
# #     cand_world_t = hand_model.get_contact_candidates()
# #     cand_world = cand_world_t[0].detach().cpu().numpy()
# #     mesh_verts = np.asarray(hand_mesh.vertices)
# #     points_center = cand_world.mean(axis=0)
# #     mesh_center = mesh_verts.mean(axis=0)
    
# #     print(f"[DEBUG] Hand Points Center: {points_center}")
# #     print(f"[DEBUG] Hand Mesh   Center: {mesh_center}")
# #     diff = np.linalg.norm(points_center - mesh_center)
# #     print(f"[DEBUG] Points vs Mesh Center Distance: {diff:.6f} m")
    
# #     if diff > 0.02:
# #         print("❌ [严重警告] 手部计算模型(点)与可视化模型(Mesh)存在显著偏差！")
# #     else:
# #         print("✅ 手部模型与可视化模型基本对齐。")

# #     dist_hand_obj = np.linalg.norm(mesh_center - obj_center)
# #     print(f"[DEBUG] Hand-Object Center Distance: {dist_hand_obj:.6f} m")
    
# #     # ------------------------- 场景构建 -------------------------
# #     scene = trimesh.Scene()
# #     scene.add_geometry(trimesh.creation.axis(axis_length=0.1, axis_radius=0.002,origin_size=0.0001))

# #     if not args.show_hand and not args.show_object:
# #         args.show_hand = True
# #         args.show_object = True

# #     if args.show_hand:
# #         hand_mesh.visual.face_colors = np.tile(np.array([200, 200, 200, np.clip(args.hand_alpha, 0, 255)], np.uint8), (len(hand_mesh.faces), 1))
# #         scene.add_geometry(hand_mesh, geom_name="hand_mesh")

# #     if args.show_object:
# #         obj_mesh.visual.face_colors = np.tile(np.array([150, 200, 255, np.clip(args.obj_alpha, 0, 255)], np.uint8), (len(obj_mesh.faces), 1))
# #         scene.add_geometry(obj_mesh, geom_name="object_mesh")

# #     contact_points = None
# #     if cand_world.shape[0] > 0:
# #         idx_sel = select_contact_indices_by_object_distance(cand_world, np.asarray(obj_mesh.vertices, np.float32), args.n_contacts_vis, device)
# #         hand_model.set_parameters(hand_pose, contact_point_indices=torch.from_numpy(idx_sel).unsqueeze(0).to(device))
# #         cp_t = hand_model.contact_points
# #         if cp_t is not None:
# #             contact_points = cp_t[0].detach().cpu().numpy()

# #     if args.show_contacts and contact_points is not None:
# #         pc = make_pointcloud(contact_points, rgba=(255, 0, 0, 255))
# #         scene.add_geometry(pc, geom_name="selected_contact_points")

# #     if args.show_candidates:
# #         if args.color_candidates_by_sdf:
# #             with torch.no_grad():
# #                 d = hand_model.cal_distance(torch.tensor(cand_world[None, :, :], dtype=torch.float32, device=device))[0]
# #             d_np = d.detach().cpu().numpy().astype(np.float32)
# #             clip = float(args.cand_sdf_clip_mm) * 1e-3
# #             v01 = normalize01(np.clip(d_np, -clip, clip), lo=-clip, hi=clip)
# #             rgba = rgba_from_cmap(v01, cmap_name=args.cand_cmap)
# #             pc = trimesh.points.PointCloud(cand_world.astype(np.float32), colors=rgba)
# #             scene.add_geometry(pc, geom_name="contact_candidates_sdf")
# #         else:
# #             pc = make_pointcloud(cand_world, rgba=(255, 165, 0, 255))
# #             scene.add_geometry(pc, geom_name="contact_candidates")

# #     if args.show_pen:
# #         pen_world_t = hand_model.get_penetraion_keypoints()
# #         if pen_world_t is not None:
# #             pen_world = pen_world_t[0].detach().cpu().numpy()
# #             pc = make_pointcloud(pen_world, rgba=(180, 0, 255, 255))
# #             scene.add_geometry(pc, geom_name="penetration_keypoints")

# #     if args.link_to_object and cand_world.shape[0] > 0:
# #         ov = np.asarray(obj_mesh.vertices, dtype=np.float32)
# #         cw = torch.tensor(cand_world, dtype=torch.float32, device=device)
# #         ov_t = torch.tensor(ov, dtype=torch.float32, device=device)
# #         with torch.no_grad():
# #             d2 = (cw[:, None, :] - ov_t[None, :, :]).pow(2).sum(-1)
# #             dmin2, idxmin = torch.min(d2, dim=1)
# #             dmin = torch.sqrt(dmin2 + 1e-12).detach().cpu().numpy()
# #             idxmin = idxmin.detach().cpu().numpy().astype(np.int64)

# #         keep = np.where(dmin <= float(args.link_dist_max))[0]
# #         if keep.size > 0:
# #             keep = keep[np.argsort(dmin[keep])][:int(args.max_links)]
# #             p0 = cand_world[keep]
# #             p1 = ov[idxmin[keep]]
# #             path = make_segments_path(p0, p1, rgba=(0, 255, 255, 255))
# #             scene.add_geometry(path, geom_name="cand_to_obj_links")

# #     if args.auto_center:
# #         all_pts = []
# #         if args.show_hand: all_pts.append(np.asarray(hand_mesh.vertices, np.float32))
# #         if args.show_object: all_pts.append(np.asarray(obj_mesh.vertices, np.float32))
# #         if len(all_pts) > 0:
# #             C = np.concatenate(all_pts, axis=0).mean(axis=0)
# #             for name, geom in scene.geometry.items():
# #                 if hasattr(geom, "apply_translation"):
# #                     geom.apply_translation(-C)
# #             print("[auto_center] translated scene by", -C)

# #     # ------------------------- 画出手部的局部坐标系 -------------------------
# #     print("📍 正在绘制手部局部坐标系 (Red=X, Green=Y, Blue=Z)...")
    
# #     hp_np = hand_pose[0].detach().cpu().numpy()
# #     trans = hp_np[:3]
# #     rot6d = hp_np[3:9]

# #     r1 = rot6d[0:3]
# #     r2 = rot6d[3:6]
# #     x_col = r1 / (np.linalg.norm(r1) + 1e-12)
# #     z_col = np.cross(x_col, r2)
# #     z_col = z_col / (np.linalg.norm(z_col) + 1e-12)
# #     y_col = np.cross(z_col, x_col)
    
# #     R_hand = np.stack([x_col, y_col, z_col], axis=1)
# #     T_hand = np.eye(4)
# #     T_hand[:3, :3] = R_hand
# #     T_hand[:3, 3] = trans

# #     # [关键修复] 将 origin_size 设为 0.0001 (极小但非零)
# #     hand_axis = trimesh.creation.axis(axis_length=0.15, axis_radius=0.004, origin_size=0.0001)
# #     hand_axis.apply_transform(T_hand)
# #     scene.add_geometry(hand_axis, geom_name="hand_local_frame")
# #     print(f"✅ 手部坐标原点 (Base) 位于: {trans}")
# #     # ---------------------------------------------------------------------------

# #     print("-" * 30)
# #     print("可视化窗口已打开...")
# #     scene.show()

# # if __name__ == "__main__":
# #     main()


# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-

# """
# visualize_o7_contacts.py (Index-based Selection Support)

# 新功能：
# - 支持 --obj_idx N 参数：直接通过索引 (0, 1, 2...) 选择物体，无需输入长文件名。
# - 自动列出所有可用物体及其编号。
# """

# import os
# import argparse
# import numpy as np
# import torch
# import trimesh
# import transforms3d.euler

# # ------------------------- 基础工具函数 (保持不变) -------------------------

# def build_hand_pose_from_qpos(qpos_dict: dict) -> torch.Tensor:
#     translation_names = ['WRJTx', 'WRJTy', 'WRJTz']
#     rot_euler_names = ['WRJRx', 'WRJRy', 'WRJRz']
#     joint_names = [
#         'thumb_cmc_roll', 'thumb_cmc_yaw', 'thumb_cmc_pitch',
#         'thumb_mcp', 'thumb_ip',
#         'index_mcp_pitch', 'index_pip', 'index_dip',
#         'middle_mcp_pitch', 'middle_pip', 'middle_dip',
#         'ring_mcp_pitch', 'ring_pip', 'ring_dip',
#         'pinky_mcp_pitch', 'pinky_pip', 'pinky_dip',
#     ]
#     trans = np.array([qpos_dict[n] for n in translation_names], dtype=np.float32)
#     euler = np.array([qpos[n] for n in rot_euler_names], dtype=np.float32)
#     # print(f"[DEBUG] Raw Euler Angles (rad): {euler}")
#     R = transforms3d.euler.euler2mat(float(euler[0]), float(euler[1]), float(euler[2]), axes='sxyz')
#     rot6d = R[:, :2].reshape(-1).astype(np.float32)
#     joints = np.array([qpos_dict[n] for n in joint_names], dtype=np.float32)
#     hand_pose_np = np.concatenate([trans, rot6d, joints], axis=0)  # (26,)
#     return torch.from_numpy(hand_pose_np)

# def make_pointcloud(points_xyz: np.ndarray, rgba=(255, 0, 0, 255)) -> trimesh.points.PointCloud:
#     if points_xyz is None or len(points_xyz) == 0: return None
#     pts = np.asarray(points_xyz, dtype=np.float32).reshape(-1, 3)
#     colors = np.tile(np.array(rgba, dtype=np.uint8)[None, :], (pts.shape[0], 1))
#     return trimesh.points.PointCloud(pts, colors=colors)

# def make_segments_path(p0: np.ndarray, p1: np.ndarray, rgba=(0, 255, 255, 255)) -> trimesh.path.Path3D:
#     p0 = np.asarray(p0, dtype=np.float32).reshape(-1, 3)
#     p1 = np.asarray(p1, dtype=np.float32).reshape(-1, 3)
#     if p0.shape[0] == 0: return None
#     segs = np.stack([p0, p1], axis=1)
#     path = trimesh.load_path(segs)
#     n_ent = len(path.entities) if hasattr(path, "entities") else segs.shape[0]
#     path.colors = np.tile(np.array(rgba, dtype=np.uint8)[None, :], (n_ent, 1))
#     return path

# def rgba_from_cmap(values_0_1: np.ndarray, cmap_name="viridis") -> np.ndarray:
#     import matplotlib
#     import matplotlib.cm as cm
#     try: cmap = matplotlib.colormaps.get_cmap(cmap_name)
#     except Exception: cmap = cm.get_cmap(cmap_name)
#     v = np.clip(values_0_1, 0.0, 1.0)
#     rgba = (cmap(v) * 255.0).astype(np.uint8)
#     return rgba

# def normalize01(x: np.ndarray, lo=None, hi=None, eps=1e-12) -> np.ndarray:
#     x = np.asarray(x, dtype=np.float32)
#     if lo is None: lo = float(np.min(x)) if x.size > 0 else 0.0
#     if hi is None: hi = float(np.max(x)) if x.size > 0 else 1.0
#     hi = max(hi, lo + eps)
#     return (x - lo) / (hi - lo)

# def select_contact_indices_by_object_distance(cand_world, obj_vertices, n_select, device):
#     if cand_world.shape[0] == 0: return np.zeros((0,), dtype=np.int64)
#     n_select = int(max(0, min(n_select, cand_world.shape[0])))
#     cw = torch.tensor(cand_world, dtype=torch.float32, device=device)
#     ov = torch.tensor(obj_vertices, dtype=torch.float32, device=device)
#     d2 = (cw[:, None, :] - ov[None, :, :]).pow(2).sum(-1)
#     dmin = torch.sqrt(d2.min(dim=1)[0] + 1e-12)
#     idx = torch.argsort(dmin)[:n_select].detach().cpu().numpy().astype(np.int64)
#     return idx

# # ------------------------- 主程序 -------------------------

# def main():
#     parser = argparse.ArgumentParser()
#     # 核心新参数：物体索引
#     parser.add_argument("--obj_idx", type=int, default=None, help="【推荐】使用索引(0~N)选择物体，无需输入名字")
#     parser.add_argument("--idx", type=int, default=0, help="查看该物体的第几条抓取 (0-based)")
    
#     # 兼容旧参数
#     parser.add_argument("--results_npy", type=str, default=None, help="手动指定npy文件路径")
#     parser.add_argument("--object_code", type=str, default=None, help="手动指定物体名称")
#     parser.add_argument("--exp_name", type=str, default="o7_init_sync")
#     parser.add_argument("--use_latest", action="store_true", default=True) 
#     parser.add_argument("--device", type=str, default=None)

#     # show toggles
#     parser.add_argument("--show_object", action="store_true")
#     parser.add_argument("--show_hand", action="store_true")
#     parser.add_argument("--show_candidates", action="store_true")
#     parser.add_argument("--color_candidates_by_sdf", action="store_true")
#     parser.add_argument("--cand_cmap", type=str, default="coolwarm")
#     parser.add_argument("--cand_sdf_clip_mm", type=float, default=6.0)
#     parser.add_argument("--show_contacts", action="store_true")
#     parser.add_argument("--n_contacts_vis", type=int, default=512)
#     parser.add_argument("--show_pen", action="store_true")
#     parser.add_argument("--show_surface", action="store_true")
#     parser.add_argument("--link_to_object", action="store_true")
#     parser.add_argument("--max_links", type=int, default=200)
#     parser.add_argument("--link_dist_max", type=float, default=0.08)
#     parser.add_argument("--hand_alpha", type=int, default=80)
#     parser.add_argument("--obj_alpha", type=int, default=160)
#     parser.add_argument("--auto_center", action="store_true")

#     args = parser.parse_args()

#     # Device
#     if args.device is None:
#         device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     else:
#         device = torch.device(args.device)
#     print("device:", device)

#     this_dir = os.path.dirname(os.path.abspath(__file__))
#     root_dir = os.path.dirname(this_dir)

#     mjcf_path = os.path.join(this_dir, "mjcf", "o7_right", "o7_right_mjcf.xml")
#     mesh_dir = os.path.join(this_dir, "mjcf", "o7_right", "meshes")
#     contact_json = os.path.join(this_dir, "mjcf", "o7_right", "contact_points_o7.json")
#     penetr_json = os.path.join(this_dir, "mjcf", "o7_right", "penetration_points_o7.json")

#     # ---------------------------------------------------------
#     # 智能查找与索引选择 (Index Selection Logic)
#     # ---------------------------------------------------------
#     # results_base = os.path.join(root_dir, "data", "experiments", args.exp_name, "latest", "results")
#     # if not os.path.exists(results_base):
#     #     raise FileNotFoundError(f"找不到实验结果目录: {results_base}")
#     # ---------------------------------------------------------
#     # 智能查找与索引选择 (支持扫描旧版 runs/ 时间戳海量文件夹)
#     # ---------------------------------------------------------
#     exp_dir = os.path.join(root_dir, "data", "experiments", args.exp_name)
    
#     # 收集所有的 .npy 文件路径，并按 object_code 归类
#     # 字典格式: { "object_code": "path/to/newest/npy/file" }
#     available_objects = {}

#     # 1. 尝试新的大一统目录 (如果您以后跑了新数据)
#     unified_results = os.path.join(exp_dir, "results")
#     if os.path.exists(unified_results):
#         for f in os.listdir(unified_results):
#             if f.endswith(".npy") and "filter_report" not in f:
#                 code = f.replace("_close.npy", "").replace(".npy", "")
#                 available_objects[code] = os.path.join(unified_results, f)

#     # 2. [核心新增] 扫描 runs/ 目录下的海量时间戳文件夹
#     runs_dir = os.path.join(exp_dir, "runs")
#     if os.path.exists(runs_dir):
#         # 获取所有时间戳文件夹并按时间顺序排序
#         timestamp_folders = sorted(os.listdir(runs_dir))
#         for ts_folder in timestamp_folders:
#             # [关键过滤] 只提取 20260121 及之后加入了 Synergy 的数据！
#             if ts_folder >= "20260121":
#                 ts_results = os.path.join(runs_dir, ts_folder, "results")
#                 if os.path.exists(ts_results):
#                     for f in os.listdir(ts_results):
#                         if f.endswith(".npy") and "filter_report" not in f:
#                             code = f.replace("_close.npy", "").replace(".npy", "")
#                             # 按时间顺序覆盖写入，保证字典里存的是该物体最新一次的生成结果
#                             available_objects[code] = os.path.join(ts_results, f)

#     if not available_objects:
#         raise FileNotFoundError(f"❌ 在 {exp_dir} 及其 runs/ 子目录下没有找到 20260121 之后的 .npy 文件！")

#     sorted_codes = sorted(list(available_objects.keys()))
    
#     print("\n" + "="*40)
#     print(f"📂 深度扫描完毕！共发现 {len(sorted_codes)} 个物体的有效抓取结果:")
#     # 如果物体太多，只打印前 10 个和后 10 个，避免刷屏
#     if len(sorted_codes) > 20:
#         for i in range(10): print(f"  [{i}] {sorted_codes[i]}")
#         print("  ... (省略中间部分) ...")
#         for i in range(len(sorted_codes)-10, len(sorted_codes)): print(f"  [{i}] {sorted_codes[i]}")
#     else:
#         for i, code in enumerate(sorted_codes): print(f"  [{i}] {code}")
#     print("="*40 + "\n")

#     target_object_code = args.object_code
    
#     if args.obj_idx is not None:
#         if 0 <= args.obj_idx < len(sorted_codes):
#             target_object_code = sorted_codes[args.obj_idx]
#             print(f"🎯 已通过索引 [{args.obj_idx}] 选择物体: {target_object_code}")
#         else:
#             print(f"❌ 索引 {args.obj_idx} 超出范围 (0 ~ {len(sorted_codes)-1})")
#             return

#     if target_object_code is None:
#         target_object_code = sorted_codes[0]
#         print(f"⚠️ 未指定物体，默认加载列表第一个: {target_object_code}")

#     if target_object_code not in available_objects:
#          raise FileNotFoundError(f"找不到物体 {target_object_code} 的结果文件")

#     results_npy = available_objects[target_object_code]
#     print(f"✅ 成功锁定历史文件: {results_npy}")
#     print(f"🕒 该文件的真实生成时间: {__import__('time').strftime('%Y-%m-%d %H:%M:%S', __import__('time').localtime(os.path.getmtime(results_npy)))}")
#     # ---------------------------------------------------------

#     # 1. 扫描所有可用的物体代码
#     all_files = [f for f in os.listdir(results_base) if f.endswith(".npy")]
#     unique_codes = set()
#     for f in all_files:
#         # 排除掉 filter_report 等非结果文件（虽然 .npy 一般不是 report，防万一）
#         if "filter_report" in f: continue
#         # 提取核心 code：去掉 _close.npy 或 .npy
#         code = f.replace("_close.npy", "").replace(".npy", "")
#         unique_codes.add(code)
    
#     sorted_codes = sorted(list(unique_codes))
    
#     print("\n" + "="*40)
#     print(f"📂 发现 {len(sorted_codes)} 个物体结果:")
#     for i, code in enumerate(sorted_codes):
#         print(f"  [{i}] {code}")
#     print("="*40 + "\n")

#     target_object_code = args.object_code
    
#     # 2. 优先处理 --obj_idx
#     if args.obj_idx is not None:
#         if 0 <= args.obj_idx < len(sorted_codes):
#             target_object_code = sorted_codes[args.obj_idx]
#             print(f"🎯 已通过索引 [{args.obj_idx}] 选择物体: {target_object_code}")
#         else:
#             print(f"❌ 索引 {args.obj_idx} 超出范围 (0 ~ {len(sorted_codes)-1})")
#             return

#     # 3. 如果没指定 idx 也没指定 code，默认选第一个
#     if target_object_code is None:
#         if len(sorted_codes) > 0:
#             target_object_code = sorted_codes[0]
#             print(f"⚠️ 未指定物体，默认加载列表第一个: {target_object_code}")
#         else:
#             print("❌ 目录下没有任何结果文件！")
#             return

#     # 4. 构造最终文件路径 (优先找 _close.npy)
#     cand_1 = os.path.join(results_base, f"{target_object_code}_close.npy")
#     cand_2 = os.path.join(results_base, f"{target_object_code}.npy")
    
#     if os.path.exists(cand_1):
#         results_npy = cand_1
#         print(f"✅ 加载过滤后文件: {os.path.basename(results_npy)}")
#     elif os.path.exists(cand_2):
#         results_npy = cand_2
#         print(f"✅ 加载原始文件: {os.path.basename(results_npy)}")
#     else:
#         raise FileNotFoundError(f"找不到物体 {target_object_code} 的结果文件")

#     print(f"🕒 文件时间: {__import__('time').strftime('%Y-%m-%d %H:%M:%S', __import__('time').localtime(os.path.getmtime(results_npy)))}")

#     # ---------------------------------------------------------
#     # 加载与可视化
#     # ---------------------------------------------------------
#     data = np.load(results_npy, allow_pickle=True)
#     if len(data) == 0:
#         print("❌ 数据为空！")
#         return
        
#     idx = max(0, min(args.idx, len(data) - 1))
#     grasp = data[idx]
#     qpos = grasp["qpos"]
#     scale = float(grasp.get("scale", 1.0))
    
#     print("-" * 30)
#     print(f"📊 当前查看抓取: idx {idx} / {len(data)-1}")
#     if "E_pen" in grasp:
#         print(f"   E_pen: {grasp['E_pen']:.6f} | E_fc: {grasp.get('E_fc', 0):.4f} | E_dis: {grasp.get('E_dis', 0):.4f}")
#     if "weighted_E_pen" in grasp:
#         print(f"   W_Pen: {grasp['weighted_E_pen']:.2f} (排序依据)")

#     # Build Pose
#     print("-" * 30)
#     print("正在构建 Hand Pose...")
#     if "hand_pose" in grasp:
#         hand_pose = torch.from_numpy(grasp["hand_pose"]).float().unsqueeze(0).to(device)
#     else:
#         hand_pose = build_hand_pose_from_qpos(qpos).unsqueeze(0).to(device)

#     # Load Object Mesh
#     obj_mesh_path = os.path.join(root_dir, "data", "meshdata", target_object_code, "coacd", "decomposed.obj")
#     if not os.path.exists(obj_mesh_path):
#         raise FileNotFoundError(f"找不到物体 mesh: {obj_mesh_path}")
#     obj_mesh = trimesh.load(obj_mesh_path, force="mesh", process=False)
#     obj_mesh.apply_scale(scale)
    
#     # Models
#     from utils.hand_model import HandModel
#     from utils.hand_model_lite import HandModelMJCFLite

#     hand_model = HandModel(mjcf_path, mesh_dir, contact_json, penetr_json, n_surface_points=2000, device=device)
#     hand_model.set_parameters(hand_pose, contact_point_indices=None)

#     hand_lite = HandModelMJCFLite(mjcf_path, mesh_dir, device=device)
#     hand_lite.set_parameters(hand_pose)
#     hand_mesh = hand_lite.get_trimesh_data(0)

#     # Scene
#     scene = trimesh.Scene()
#     # 去掉大白球
#     scene.add_geometry(trimesh.creation.axis(axis_length=0.1, axis_radius=0.002, origin_size=0.0001))

#     if not args.show_hand and not args.show_object:
#         args.show_hand = True
#         args.show_object = True

#     if args.show_hand:
#         hand_mesh.visual.face_colors = np.tile(np.array([200, 200, 200, np.clip(args.hand_alpha, 0, 255)], np.uint8), (len(hand_mesh.faces), 1))
#         scene.add_geometry(hand_mesh, geom_name="hand_mesh")

#     if args.show_object:
#         obj_mesh.visual.face_colors = np.tile(np.array([150, 200, 255, np.clip(args.obj_alpha, 0, 255)], np.uint8), (len(obj_mesh.faces), 1))
#         scene.add_geometry(obj_mesh, geom_name="object_mesh")

#     # Contacts
#     cand_world_t = hand_model.get_contact_candidates()
#     cand_world = cand_world_t[0].detach().cpu().numpy()
    
#     contact_points = None
#     if cand_world.shape[0] > 0:
#         idx_sel = select_contact_indices_by_object_distance(cand_world, np.asarray(obj_mesh.vertices, np.float32), args.n_contacts_vis, device)
#         hand_model.set_parameters(hand_pose, contact_point_indices=torch.from_numpy(idx_sel).unsqueeze(0).to(device))
#         cp_t = hand_model.contact_points
#         if cp_t is not None:
#             contact_points = cp_t[0].detach().cpu().numpy()

#     if args.show_contacts and contact_points is not None:
#         pc = make_pointcloud(contact_points, rgba=(255, 0, 0, 255))
#         scene.add_geometry(pc, geom_name="selected_contact_points")

#     if args.show_candidates:
#         pc = make_pointcloud(cand_world, rgba=(255, 165, 0, 255))
#         scene.add_geometry(pc, geom_name="contact_candidates")

#     if args.auto_center:
#         all_pts = []
#         if args.show_hand: all_pts.append(np.asarray(hand_mesh.vertices, np.float32))
#         if args.show_object: all_pts.append(np.asarray(obj_mesh.vertices, np.float32))
#         if len(all_pts) > 0:
#             C = np.concatenate(all_pts, axis=0).mean(axis=0)
#             for name, geom in scene.geometry.items():
#                 if hasattr(geom, "apply_translation"):
#                     geom.apply_translation(-C)
#             print("[auto_center] translated scene by", -C)

#     print("可视化窗口已打开...")
#     scene.show()

# if __name__ == "__main__":
#     main()








#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
visualize_o7_contacts.py (Ultimate Edition with Index Mapping)

功能：
1. 自动扫描指定实验目录下（包括大一统 results/ 以及旧版 runs/ 中 >= 20260121 的时间戳）的所有最新结果。
2. 自动生成 object_index_mapping.txt，方便查阅 160 个物体的对应编号。
3. 支持使用 --obj_idx 0~159 快速切换物体。
4. 渲染接触点 (--show_contacts) 供论文插图使用。
"""

import os
import argparse
import numpy as np
import torch
import trimesh
import transforms3d.euler

# ------------------------- 基础工具函数 -------------------------

def build_hand_pose_from_qpos(qpos_dict: dict) -> torch.Tensor:
    translation_names = ['WRJTx', 'WRJTy', 'WRJTz']
    rot_euler_names = ['WRJRx', 'WRJRy', 'WRJRz']
    joint_names = [
        'thumb_cmc_roll', 'thumb_cmc_yaw', 'thumb_cmc_pitch',
        'thumb_mcp', 'thumb_ip',
        'index_mcp_pitch', 'index_pip', 'index_dip',
        'middle_mcp_pitch', 'middle_pip', 'middle_dip',
        'ring_mcp_pitch', 'ring_pip', 'ring_dip',
        'pinky_mcp_pitch', 'pinky_pip', 'pinky_dip',
    ]
    trans = np.array([qpos_dict[n] for n in translation_names], dtype=np.float32)
    euler = np.array([qpos_dict[n] for n in rot_euler_names], dtype=np.float32)
    R = transforms3d.euler.euler2mat(float(euler[0]), float(euler[1]), float(euler[2]), axes='sxyz')
    rot6d = R[:, :2].reshape(-1).astype(np.float32)
    joints = np.array([qpos_dict[n] for n in joint_names], dtype=np.float32)
    hand_pose_np = np.concatenate([trans, rot6d, joints], axis=0)  # (26,)
    return torch.from_numpy(hand_pose_np)

def make_pointcloud(points_xyz: np.ndarray, rgba=(255, 0, 0, 255)) -> trimesh.points.PointCloud:
    if points_xyz is None or len(points_xyz) == 0: return None
    pts = np.asarray(points_xyz, dtype=np.float32).reshape(-1, 3)
    colors = np.tile(np.array(rgba, dtype=np.uint8)[None, :], (pts.shape[0], 1))
    return trimesh.points.PointCloud(pts, colors=colors)

def select_contact_indices_by_object_distance(cand_world, obj_vertices, n_select, device):
    if cand_world.shape[0] == 0: return np.zeros((0,), dtype=np.int64)
    n_select = int(max(0, min(n_select, cand_world.shape[0])))
    cw = torch.tensor(cand_world, dtype=torch.float32, device=device)
    ov = torch.tensor(obj_vertices, dtype=torch.float32, device=device)
    d2 = (cw[:, None, :] - ov[None, :, :]).pow(2).sum(-1)
    dmin = torch.sqrt(d2.min(dim=1)[0] + 1e-12)
    idx = torch.argsort(dmin)[:n_select].detach().cpu().numpy().astype(np.int64)
    return idx

# ------------------------- 主程序 -------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--obj_idx", type=int, default=None, help="使用索引(0~N)选择物体")
    parser.add_argument("--idx", type=int, default=0, help="查看该物体的第几条抓取姿态 (0-based)")
    parser.add_argument("--object_code", type=str, default=None, help="手动指定物体名称")
    parser.add_argument("--exp_name", type=str, default="o7_init_sync", help="实验文件夹名称")
    parser.add_argument("--device", type=str, default=None)

    # 显示开关
    parser.add_argument("--show_object", action="store_true", default=True)
    parser.add_argument("--show_hand", action="store_true", default=True)
    parser.add_argument("--show_contacts", action="store_true")
    parser.add_argument("--n_contacts_vis", type=int, default=512)
    parser.add_argument("--auto_center", action="store_true")
    parser.add_argument("--hand_alpha", type=int, default=180)
    parser.add_argument("--obj_alpha", type=int, default=160)

    args = parser.parse_args()

    if args.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"✅ Device: {device}")

    this_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.dirname(this_dir)

    mjcf_path = os.path.join(this_dir, "mjcf", "o7_right", "o7_right_mjcf.xml")
    mesh_dir = os.path.join(this_dir, "mjcf", "o7_right", "meshes")
    contact_json = os.path.join(this_dir, "mjcf", "o7_right", "contact_points_o7.json")
    penetr_json = os.path.join(this_dir, "mjcf", "o7_right", "penetration_points_o7.json")

    # ---------------------------------------------------------
    # 智能查找与索引选择 (支持扫描旧版 runs/ 时间戳)
    # ---------------------------------------------------------
    exp_dir = os.path.join(root_dir, "data", "experiments", args.exp_name)
    available_objects = {}

    # 1. 尝试新的大一统目录 (results/)
    unified_results = os.path.join(exp_dir, "results")
    if os.path.exists(unified_results):
        for f in os.listdir(unified_results):
            if f.endswith(".npy") and "filter_report" not in f:
                code = f.replace("_close.npy", "").replace(".npy", "")
                available_objects[code] = os.path.join(unified_results, f)

    # 2. 扫描 runs/ 目录下 20260121 之后的时间戳文件夹
    runs_dir = os.path.join(exp_dir, "runs")
    if os.path.exists(runs_dir):
        timestamp_folders = sorted(os.listdir(runs_dir))
        for ts_folder in timestamp_folders:
            if ts_folder >= "20260121":
                ts_results = os.path.join(runs_dir, ts_folder, "results")
                if os.path.exists(ts_results):
                    for f in os.listdir(ts_results):
                        if f.endswith(".npy") and "filter_report" not in f:
                            code = f.replace("_close.npy", "").replace(".npy", "")
                            available_objects[code] = os.path.join(ts_results, f)

    if not available_objects:
        raise FileNotFoundError(f"❌ 在 {exp_dir} 下没有找到任何 20260121 之后的抓取数据！")

    sorted_codes = sorted(list(available_objects.keys()))
    
    # =========================================================
    # 🌟 自动生成并保存“索引-名称”对照表
    # =========================================================
    mapping_file = os.path.join(exp_dir, "object_index_mapping.txt")
    with open(mapping_file, "w") as f:
        f.write(f"=== {args.exp_name} 物品索引映射表 (共 {len(sorted_codes)} 个) ===\n")
        for i, code in enumerate(sorted_codes):
            parts = code.split('-')
            category = "-".join(parts[:-1]) if len(parts) > 1 else "unknown"
            f.write(f"[{i:3d}] | 类别: {category:<20} | 完整代码: {code}\n")
            
    print("\n" + "="*50)
    print(f"📋 发现 {len(sorted_codes)} 个物体。完整目录已保存至:")
    print(f"👉 {mapping_file}")
    print("="*50 + "\n")
    # =========================================================

    # 根据 obj_idx 或 object_code 选择物体
    target_object_code = args.object_code
    if args.obj_idx is not None:
        if 0 <= args.obj_idx < len(sorted_codes):
            target_object_code = sorted_codes[args.obj_idx]
            print(f"🎯 索引 [{args.obj_idx}] 锁定物体: {target_object_code}")
        else:
            print(f"❌ 索引 {args.obj_idx} 超出范围 (0 ~ {len(sorted_codes)-1})")
            return

    if target_object_code is None:
        target_object_code = sorted_codes[0]
        print(f"⚠️ 未指定物体，加载第一个: {target_object_code}")

    if target_object_code not in available_objects:
         raise FileNotFoundError(f"找不到物体 {target_object_code} 的结果！")

    results_npy = available_objects[target_object_code]
    print(f"✅ 读取文件: {results_npy}")

    # ---------------------------------------------------------
    # 加载与可视化
    # ---------------------------------------------------------
    data = np.load(results_npy, allow_pickle=True)
    if len(data) == 0:
        print("❌ 文件中没有有效抓取！")
        return
        
    idx = max(0, min(args.idx, len(data) - 1))
    grasp = data[idx]
    qpos = grasp["qpos"]
    scale = float(grasp.get("scale", 1.0))
    
    print("-" * 30)
    print(f"📊 当前显示抓取: 排序第 {idx} / 共 {len(data)-1} 种")
    if "E_pen" in grasp:
        print(f"   E_pen: {grasp['E_pen']:.6f} | E_fc: {grasp.get('E_fc', 0):.4f}")
    if "weighted_E_pen" in grasp:
        print(f"   Weighted_Pen: {grasp['weighted_E_pen']:.2f}")

    # 构建 Pose
    if "hand_pose" in grasp:
        hand_pose = torch.from_numpy(grasp["hand_pose"]).float().unsqueeze(0).to(device)
    else:
        hand_pose = build_hand_pose_from_qpos(qpos).unsqueeze(0).to(device)

    # 加载物体 Mesh
    obj_mesh_path = os.path.join(root_dir, "data", "meshdata", target_object_code, "coacd", "decomposed.obj")
    if not os.path.exists(obj_mesh_path):
        raise FileNotFoundError(f"找不到物体 Mesh: {obj_mesh_path}")
    obj_mesh = trimesh.load(obj_mesh_path, force="mesh", process=False)
    obj_mesh.apply_scale(scale)
    
    # 加载手部模型
    from utils.hand_model import HandModel
    from utils.hand_model_lite import HandModelMJCFLite

    hand_model = HandModel(mjcf_path, mesh_dir, contact_json, penetr_json, n_surface_points=2000, device=device)
    hand_model.set_parameters(hand_pose, contact_point_indices=None)

    hand_lite = HandModelMJCFLite(mjcf_path, mesh_dir, device=device)
    hand_lite.set_parameters(hand_pose)
    hand_mesh = hand_lite.get_trimesh_data(0)

    # 组装场景
    scene = trimesh.Scene()
    
    if args.show_hand:
        hand_mesh.visual.face_colors = np.tile(np.array([200, 200, 200, np.clip(args.hand_alpha, 0, 255)], np.uint8), (len(hand_mesh.faces), 1))
        scene.add_geometry(hand_mesh, geom_name="hand_mesh")

    if args.show_object:
        obj_mesh.visual.face_colors = np.tile(np.array([150, 200, 255, np.clip(args.obj_alpha, 0, 255)], np.uint8), (len(obj_mesh.faces), 1))
        scene.add_geometry(obj_mesh, geom_name="object_mesh")

    # 处理接触点
    cand_world_t = hand_model.get_contact_candidates()
    cand_world = cand_world_t[0].detach().cpu().numpy()
    
    contact_points = None
    if cand_world.shape[0] > 0:
        idx_sel = select_contact_indices_by_object_distance(cand_world, np.asarray(obj_mesh.vertices, np.float32), args.n_contacts_vis, device)
        hand_model.set_parameters(hand_pose, contact_point_indices=torch.from_numpy(idx_sel).unsqueeze(0).to(device))
        cp_t = hand_model.contact_points
        if cp_t is not None:
            contact_points = cp_t[0].detach().cpu().numpy()

    if args.show_contacts and contact_points is not None:
        pc = make_pointcloud(contact_points, rgba=(255, 0, 0, 255))  # 红色点云
        scene.add_geometry(pc, geom_name="selected_contact_points")

    if args.auto_center:
        all_pts = []
        if args.show_hand: all_pts.append(np.asarray(hand_mesh.vertices, np.float32))
        if args.show_object: all_pts.append(np.asarray(obj_mesh.vertices, np.float32))
        if len(all_pts) > 0:
            C = np.concatenate(all_pts, axis=0).mean(axis=0)
            for name, geom in scene.geometry.items():
                if hasattr(geom, "apply_translation"):
                    geom.apply_translation(-C)

    print("🚀 正在弹出三维可视化窗口...")
    scene.show()

if __name__ == "__main__":
    main()