# # #!/usr/bin/env python3
# # # -*- coding: utf-8 -*-

# # """
# # visualize_o7_contacts.py (Ultimate Edition with Index Mapping + All-Grasp Overview)

# # 功能：
# # 1. 自动扫描指定实验目录下（包括大一统 results/ 以及旧版 runs/ 中 >= 20260121 的时间戳）的所有最新结果。
# # 2. 自动生成 object_index_mapping.txt，方便查阅 160 个物体的对应编号。
# # 3. 支持使用 --obj_idx 0~159 快速切换物体。
# # 4. 渲染接触点 (--show_contacts) 供论文插图使用。
# # 5. 新增 --show_all_grasps：把同一个物体的所有抓取姿态一次性放到同一个可视化界面中。
# # """

# # import os
# # import math
# # import argparse
# # import numpy as np
# # import torch
# # import trimesh
# # import transforms3d.euler

# # # ------------------------- 基础工具函数 -------------------------

# # def build_hand_pose_from_qpos(qpos_dict: dict) -> torch.Tensor:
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
# #     trans = np.array([qpos_dict[n] for n in translation_names], dtype=np.float32)
# #     euler = np.array([qpos_dict[n] for n in rot_euler_names], dtype=np.float32)
# #     R = transforms3d.euler.euler2mat(
# #         float(euler[0]), float(euler[1]), float(euler[2]), axes='sxyz'
# #     )
# #     rot6d = R[:, :2].reshape(-1).astype(np.float32)
# #     joints = np.array([qpos_dict[n] for n in joint_names], dtype=np.float32)
# #     hand_pose_np = np.concatenate([trans, rot6d, joints], axis=0)  # (26,)
# #     return torch.from_numpy(hand_pose_np)

# # def make_pointcloud(points_xyz: np.ndarray, rgba=(255, 0, 0, 255)) -> trimesh.points.PointCloud:
# #     if points_xyz is None or len(points_xyz) == 0:
# #         return None
# #     pts = np.asarray(points_xyz, dtype=np.float32).reshape(-1, 3)
# #     colors = np.tile(np.array(rgba, dtype=np.uint8)[None, :], (pts.shape[0], 1))
# #     return trimesh.points.PointCloud(pts, colors=colors)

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

# # def grasp_to_hand_pose(grasp, device):
# #     if "hand_pose" in grasp:
# #         return torch.from_numpy(grasp["hand_pose"]).float().unsqueeze(0).to(device)
# #     return build_hand_pose_from_qpos(grasp["qpos"]).unsqueeze(0).to(device)

# # def compute_contact_points(hand_model, hand_pose, obj_vertices, n_contacts_vis, device):
# #     hand_model.set_parameters(hand_pose, contact_point_indices=None)
# #     cand_world_t = hand_model.get_contact_candidates()
# #     cand_world = cand_world_t[0].detach().cpu().numpy()

# #     if cand_world.shape[0] == 0:
# #         return None

# #     idx_sel = select_contact_indices_by_object_distance(
# #         cand_world,
# #         np.asarray(obj_vertices, np.float32),
# #         n_contacts_vis,
# #         device,
# #     )
# #     if len(idx_sel) == 0:
# #         return None

# #     hand_model.set_parameters(
# #         hand_pose,
# #         contact_point_indices=torch.from_numpy(idx_sel).unsqueeze(0).to(device),
# #     )
# #     cp_t = hand_model.contact_points
# #     if cp_t is None:
# #         return None
# #     return cp_t[0].detach().cpu().numpy()

# # def estimate_grid_spacing(obj_mesh, hand_mesh):
# #     obj_extent = float(np.linalg.norm(np.asarray(obj_mesh.extents, dtype=np.float32)))
# #     hand_extent = float(np.linalg.norm(np.asarray(hand_mesh.extents, dtype=np.float32)))
# #     spacing = max(obj_extent, hand_extent) * 2.4
# #     return max(spacing, 0.2)

# # def add_grasp_to_scene(
# #     scene,
# #     grasp,
# #     obj_mesh_template,
# #     hand_model,
# #     hand_lite,
# #     device,
# #     args,
# #     offset=np.zeros(3, dtype=np.float32),
# #     geom_prefix="grasp",
# # ):
# #     hand_pose = grasp_to_hand_pose(grasp, device)

# #     # hand
# #     hand_lite.set_parameters(hand_pose)
# #     hand_mesh = hand_lite.get_trimesh_data(0).copy()

# #     # object
# #     obj_mesh = obj_mesh_template.copy()

# #     if args.show_hand:
# #         hand_mesh.visual.face_colors = np.tile(
# #             np.array([200, 200, 200, np.clip(args.hand_alpha, 0, 255)], np.uint8),
# #             (len(hand_mesh.faces), 1)
# #         )
# #         hand_mesh.apply_translation(offset)
# #         scene.add_geometry(hand_mesh, geom_name=f"{geom_prefix}_hand")

# #     if args.show_object:
# #         obj_mesh.visual.face_colors = np.tile(
# #             np.array([150, 200, 255, np.clip(args.obj_alpha, 0, 255)], np.uint8),
# #             (len(obj_mesh.faces), 1)
# #         )
# #         obj_mesh.apply_translation(offset)
# #         scene.add_geometry(obj_mesh, geom_name=f"{geom_prefix}_object")

# #     if args.show_contacts:
# #         contact_points = compute_contact_points(
# #             hand_model,
# #             hand_pose,
# #             np.asarray(obj_mesh_template.vertices, np.float32),
# #             args.n_contacts_vis,
# #             device,
# #         )
# #         if contact_points is not None:
# #             contact_points = contact_points + offset[None, :]
# #             pc = make_pointcloud(contact_points, rgba=(255, 0, 0, 255))
# #             if pc is not None:
# #                 scene.add_geometry(pc, geom_name=f"{geom_prefix}_contacts")

# # # ------------------------- 主程序 -------------------------

# # def main():
# #     parser = argparse.ArgumentParser()
# #     parser.add_argument("--obj_idx", type=int, default=None, help="使用索引(0~N)选择物体")
# #     parser.add_argument("--idx", type=int, default=0, help="查看该物体的第几条抓取姿态 (0-based)")
# #     parser.add_argument("--object_code", type=str, default=None, help="手动指定物体名称")
# #     parser.add_argument("--exp_name", type=str, default="o7_init_sync", help="实验文件夹名称")
# #     parser.add_argument("--device", type=str, default=None)

# #     # 显示开关
# #     parser.add_argument("--show_object", action="store_true", default=True)
# #     parser.add_argument("--show_hand", action="store_true", default=True)
# #     parser.add_argument("--show_contacts", action="store_true")
# #     parser.add_argument("--n_contacts_vis", type=int, default=512)
# #     parser.add_argument("--auto_center", action="store_true")
# #     parser.add_argument("--hand_alpha", type=int, default=180)
# #     parser.add_argument("--obj_alpha", type=int, default=160)

# #     # 新增：总览模式
# #     parser.add_argument("--show_all_grasps", action="store_true",
# #                         help="将当前物体的所有抓取姿态放到同一个窗口中显示")
# #     parser.add_argument("--grid_cols", type=int, default=0,
# #                         help="总览模式下每行放多少列；0 表示自动")
# #     parser.add_argument("--grid_spacing", type=float, default=0.0,
# #                         help="总览模式下网格间距；0 表示自动估计")
# #     parser.add_argument("--max_grasps_vis", type=int, default=0,
# #                         help="总览模式下最多显示多少个抓取；0 表示全部")

# #     args = parser.parse_args()

# #     if args.device is None:
# #         device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# #     else:
# #         device = torch.device(args.device)
# #     print(f"✅ Device: {device}")

# #     this_dir = os.path.dirname(os.path.abspath(__file__))
# #     root_dir = os.path.dirname(this_dir)

# #     mjcf_path = os.path.join(this_dir, "mjcf", "o7_right", "o7_right_mjcf.xml")
# #     mesh_dir = os.path.join(this_dir, "mjcf", "o7_right", "meshes")
# #     contact_json = os.path.join(this_dir, "mjcf", "o7_right", "contact_points_o7.json")
# #     penetr_json = os.path.join(this_dir, "mjcf", "o7_right", "penetration_points_o7.json")

# #     # ---------------------------------------------------------
# #     # 智能查找与索引选择 (支持扫描旧版 runs/ 时间戳)
# #     # ---------------------------------------------------------
# #     exp_dir = os.path.join(root_dir, "data", "experiments", args.exp_name)
# #     available_objects = {}

# #     # 1. 尝试新的大一统目录 (results/)
# #     unified_results = os.path.join(exp_dir, "results")
# #     if os.path.exists(unified_results):
# #         for f in os.listdir(unified_results):
# #             if f.endswith(".npy") and "filter_report" not in f:
# #                 code = f.replace("_close.npy", "").replace(".npy", "")
# #                 available_objects[code] = os.path.join(unified_results, f)

# #     # 2. 扫描 runs/ 目录下 20260121 之后的时间戳文件夹
# #     runs_dir = os.path.join(exp_dir, "runs")
# #     if os.path.exists(runs_dir):
# #         timestamp_folders = sorted(os.listdir(runs_dir))
# #         for ts_folder in timestamp_folders:
# #             if ts_folder >= "20260121":
# #                 ts_results = os.path.join(runs_dir, ts_folder, "results")
# #                 if os.path.exists(ts_results):
# #                     for f in os.listdir(ts_results):
# #                         if f.endswith(".npy") and "filter_report" not in f:
# #                             code = f.replace("_close.npy", "").replace(".npy", "")
# #                             available_objects[code] = os.path.join(ts_results, f)

# #     if not available_objects:
# #         raise FileNotFoundError(f"❌ 在 {exp_dir} 下没有找到任何 20260121 之后的抓取数据！")

# #     sorted_codes = sorted(list(available_objects.keys()))

# #     # 自动生成“索引-名称”对照表
# #     mapping_file = os.path.join(exp_dir, "object_index_mapping.txt")
# #     with open(mapping_file, "w") as f:
# #         f.write(f"=== {args.exp_name} 物品索引映射表 (共 {len(sorted_codes)} 个) ===\n")
# #         for i, code in enumerate(sorted_codes):
# #             parts = code.split('-')
# #             category = "-".join(parts[:-1]) if len(parts) > 1 else "unknown"
# #             f.write(f"[{i:3d}] | 类别: {category:<20} | 完整代码: {code}\n")

# #     print("\n" + "=" * 50)
# #     print(f"📋 发现 {len(sorted_codes)} 个物体。完整目录已保存至:")
# #     print(f"👉 {mapping_file}")
# #     print("=" * 50 + "\n")

# #     # 根据 obj_idx 或 object_code 选择物体
# #     target_object_code = args.object_code
# #     if args.obj_idx is not None:
# #         if 0 <= args.obj_idx < len(sorted_codes):
# #             target_object_code = sorted_codes[args.obj_idx]
# #             print(f"🎯 索引 [{args.obj_idx}] 锁定物体: {target_object_code}")
# #         else:
# #             print(f"❌ 索引 {args.obj_idx} 超出范围 (0 ~ {len(sorted_codes)-1})")
# #             return

# #     if target_object_code is None:
# #         target_object_code = sorted_codes[0]
# #         print(f"⚠️ 未指定物体，加载第一个: {target_object_code}")

# #     if target_object_code not in available_objects:
# #         raise FileNotFoundError(f"找不到物体 {target_object_code} 的结果！")

# #     results_npy = available_objects[target_object_code]
# #     print(f"✅ 读取文件: {results_npy}")

# #     # ---------------------------------------------------------
# #     # 加载抓取结果
# #     # ---------------------------------------------------------
# #     data = np.load(results_npy, allow_pickle=True)
# #     if len(data) == 0:
# #         print("❌ 文件中没有有效抓取！")
# #         return

# #     # 物体 mesh
# #     scale0 = float(data[0].get("scale", 1.0))
# #     obj_mesh_path = os.path.join(
# #         root_dir, "data", "meshdata", target_object_code, "coacd", "decomposed.obj"
# #     )
# #     if not os.path.exists(obj_mesh_path):
# #         raise FileNotFoundError(f"找不到物体 Mesh: {obj_mesh_path}")

# #     obj_mesh_template = trimesh.load(obj_mesh_path, force="mesh", process=False)
# #     obj_mesh_template.apply_scale(scale0)

# #     # 手部模型
# #     from utils.hand_model import HandModel
# #     from utils.hand_model_lite import HandModelMJCFLite

# #     hand_model = HandModel(
# #         mjcf_path, mesh_dir, contact_json, penetr_json,
# #         n_surface_points=2000, device=device
# #     )
# #     hand_lite = HandModelMJCFLite(mjcf_path, mesh_dir, device=device)

# #     scene = trimesh.Scene()

# #     # ---------------------------------------------------------
# #     # 总览模式：一个窗口显示该物体的全部抓取
# #     # ---------------------------------------------------------
# #     if args.show_all_grasps:
# #         n_total = len(data) if args.max_grasps_vis <= 0 else min(len(data), args.max_grasps_vis)
# #         print(f"🧩 总览模式：准备显示 {n_total} 个抓取姿态")

# #         # 用第一个抓取估计间距
# #         first_pose = grasp_to_hand_pose(data[0], device)
# #         hand_lite.set_parameters(first_pose)
# #         first_hand_mesh = hand_lite.get_trimesh_data(0).copy()

# #         spacing = args.grid_spacing if args.grid_spacing > 0 else estimate_grid_spacing(
# #             obj_mesh_template, first_hand_mesh
# #         )
# #         cols = args.grid_cols if args.grid_cols > 0 else math.ceil(math.sqrt(n_total))
# #         rows = math.ceil(n_total / cols)

# #         print(f"   网格: {rows} x {cols}")
# #         print(f"   间距: {spacing:.4f}")

# #         x0 = (cols - 1) / 2.0
# #         y0 = (rows - 1) / 2.0

# #         for i in range(n_total):
# #             grasp = data[i]
# #             r = i // cols
# #             c = i % cols
# #             offset = np.array(
# #                 [(c - x0) * spacing, -(r - y0) * spacing, 0.0],
# #                 dtype=np.float32
# #             )
# #             add_grasp_to_scene(
# #                 scene=scene,
# #                 grasp=grasp,
# #                 obj_mesh_template=obj_mesh_template,
# #                 hand_model=hand_model,
# #                 hand_lite=hand_lite,
# #                 device=device,
# #                 args=args,
# #                 offset=offset,
# #                 geom_prefix=f"grasp_{i:04d}",
# #             )
# #             if (i + 1) % 20 == 0 or i == n_total - 1:
# #                 print(f"   已加入 {i + 1}/{n_total}")

# #         print("🚀 正在弹出“全部抓取总览”三维窗口...")
# #         scene.show()
# #         return

# #     # ---------------------------------------------------------
# #     # 单抓取模式（原始行为）
# #     # ---------------------------------------------------------
# #     idx = max(0, min(args.idx, len(data) - 1))
# #     grasp = data[idx]
# #     print("-" * 30)
# #     print(f"📊 当前显示抓取: 排序第 {idx} / 共 {len(data)-1} 种")
# #     if "E_pen" in grasp:
# #         print(f"   E_pen: {grasp['E_pen']:.6f} | E_fc: {grasp.get('E_fc', 0):.4f}")
# #     if "weighted_E_pen" in grasp:
# #         print(f"   Weighted_Pen: {grasp['weighted_E_pen']:.2f}")

# #     add_grasp_to_scene(
# #         scene=scene,
# #         grasp=grasp,
# #         obj_mesh_template=obj_mesh_template,
# #         hand_model=hand_model,
# #         hand_lite=hand_lite,
# #         device=device,
# #         args=args,
# #         offset=np.zeros(3, dtype=np.float32),
# #         geom_prefix="single",
# #     )

# #     if args.auto_center:
# #         all_pts = []
# #         for geom in scene.geometry.values():
# #             if hasattr(geom, "vertices"):
# #                 all_pts.append(np.asarray(geom.vertices, np.float32))
# #         if len(all_pts) > 0:
# #             C = np.concatenate(all_pts, axis=0).mean(axis=0)
# #             for geom in scene.geometry.values():
# #                 if hasattr(geom, "apply_translation"):
# #                     geom.apply_translation(-C)

# #     print("🚀 正在弹出三维可视化窗口...")
# #     scene.show()

# # if __name__ == "__main__":
# #     main()

















# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-

# """
# visualize_o7_contacts.py (Stable Paged Overview Edition)

# 功能：
# 1. 自动扫描指定实验目录下（包括 results/ 以及旧版 runs/ 中 >= 20260121 的时间戳）的所有最新结果。
# 2. 自动生成 object_index_mapping.txt，方便查阅物体编号。
# 3. 支持使用 --obj_idx 0~N 快速切换物体。
# 4. 支持单个 grasp 查看（原模式）。
# 5. 支持分页总览模式：--show_all_grasps + --page + --page_size。
# 6. 支持接触点渲染：--show_contacts。
# """

# import os
# import math
# import argparse
# import numpy as np
# import torch
# import trimesh
# import transforms3d.euler


# # ------------------------- 基础工具函数 -------------------------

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
#     euler = np.array([qpos_dict[n] for n in rot_euler_names], dtype=np.float32)
#     R = transforms3d.euler.euler2mat(
#         float(euler[0]), float(euler[1]), float(euler[2]), axes='sxyz'
#     )
#     rot6d = R[:, :2].reshape(-1).astype(np.float32)
#     joints = np.array([qpos_dict[n] for n in joint_names], dtype=np.float32)

#     hand_pose_np = np.concatenate([trans, rot6d, joints], axis=0)  # (26,)
#     return torch.from_numpy(hand_pose_np)


# def make_pointcloud(points_xyz: np.ndarray, rgba=(255, 0, 0, 255)) -> trimesh.points.PointCloud:
#     if points_xyz is None or len(points_xyz) == 0:
#         return None
#     pts = np.asarray(points_xyz, dtype=np.float32).reshape(-1, 3)
#     colors = np.tile(np.array(rgba, dtype=np.uint8)[None, :], (pts.shape[0], 1))
#     return trimesh.points.PointCloud(pts, colors=colors)


# def select_contact_indices_by_object_distance(cand_world, obj_vertices, n_select, device):
#     if cand_world.shape[0] == 0:
#         return np.zeros((0,), dtype=np.int64)

#     n_select = int(max(0, min(n_select, cand_world.shape[0])))

#     cw = torch.tensor(cand_world, dtype=torch.float32, device=device)
#     ov = torch.tensor(obj_vertices, dtype=torch.float32, device=device)

#     d2 = (cw[:, None, :] - ov[None, :, :]).pow(2).sum(-1)
#     dmin = torch.sqrt(d2.min(dim=1)[0] + 1e-12)

#     idx = torch.argsort(dmin)[:n_select].detach().cpu().numpy().astype(np.int64)
#     return idx


# def grasp_to_hand_pose(grasp, device):
#     if "hand_pose" in grasp:
#         return torch.from_numpy(grasp["hand_pose"]).float().unsqueeze(0).to(device)
#     return build_hand_pose_from_qpos(grasp["qpos"]).unsqueeze(0).to(device)


# def compute_contact_points(hand_model, hand_pose, obj_vertices, n_contacts_vis, device):
#     hand_model.set_parameters(hand_pose, contact_point_indices=None)
#     cand_world_t = hand_model.get_contact_candidates()
#     cand_world = cand_world_t[0].detach().cpu().numpy()

#     if cand_world.shape[0] == 0:
#         return None

#     idx_sel = select_contact_indices_by_object_distance(
#         cand_world,
#         np.asarray(obj_vertices, np.float32),
#         n_contacts_vis,
#         device,
#     )

#     if len(idx_sel) == 0:
#         return None

#     hand_model.set_parameters(
#         hand_pose,
#         contact_point_indices=torch.from_numpy(idx_sel).unsqueeze(0).to(device)
#     )

#     cp_t = hand_model.contact_points
#     if cp_t is None:
#         return None

#     return cp_t[0].detach().cpu().numpy()


# def estimate_grid_spacing(obj_mesh, hand_mesh):
#     obj_extent = float(np.linalg.norm(np.asarray(obj_mesh.extents, dtype=np.float32)))
#     hand_extent = float(np.linalg.norm(np.asarray(hand_mesh.extents, dtype=np.float32)))

#     # 比之前保守很多，避免场景铺太大
#     spacing = max(obj_extent, hand_extent) * 1.2
#     return max(spacing, 0.08)


# def collect_scene_vertices(scene):
#     all_pts = []
#     for geom in scene.geometry.values():
#         if hasattr(geom, "vertices"):
#             verts = np.asarray(geom.vertices, dtype=np.float32)
#             if verts.size > 0:
#                 all_pts.append(verts)
#     return all_pts


# def center_scene(scene):
#     all_pts = collect_scene_vertices(scene)
#     if len(all_pts) == 0:
#         return

#     C = np.concatenate(all_pts, axis=0).mean(axis=0)
#     for geom in scene.geometry.values():
#         if hasattr(geom, "apply_translation"):
#             geom.apply_translation(-C)


# def add_grasp_to_scene(
#     scene,
#     grasp,
#     obj_mesh_template,
#     hand_model,
#     hand_lite,
#     device,
#     args,
#     offset=np.zeros(3, dtype=np.float32),
#     geom_prefix="grasp",
# ):
#     hand_pose = grasp_to_hand_pose(grasp, device)

#     # hand mesh
#     hand_lite.set_parameters(hand_pose)
#     hand_mesh = hand_lite.get_trimesh_data(0).copy()

#     # object mesh
#     obj_mesh = obj_mesh_template.copy()

#     if args.show_hand:
#         hand_mesh.visual.face_colors = np.tile(
#             np.array([200, 200, 200, np.clip(args.hand_alpha, 0, 255)], dtype=np.uint8),
#             (len(hand_mesh.faces), 1)
#         )
#         hand_mesh.apply_translation(offset)
#         scene.add_geometry(hand_mesh, geom_name=f"{geom_prefix}_hand")

#     if args.show_object:
#         obj_mesh.visual.face_colors = np.tile(
#             np.array([150, 200, 255, np.clip(args.obj_alpha, 0, 255)], dtype=np.uint8),
#             (len(obj_mesh.faces), 1)
#         )
#         obj_mesh.apply_translation(offset)
#         scene.add_geometry(obj_mesh, geom_name=f"{geom_prefix}_object")

#     if args.show_contacts:
#         contact_points = compute_contact_points(
#             hand_model=hand_model,
#             hand_pose=hand_pose,
#             obj_vertices=np.asarray(obj_mesh_template.vertices, dtype=np.float32),
#             n_contacts_vis=args.n_contacts_vis,
#             device=device,
#         )

#         if contact_points is not None:
#             contact_points = contact_points + offset[None, :]
#             pc = make_pointcloud(contact_points, rgba=(255, 0, 0, 255))
#             if pc is not None:
#                 scene.add_geometry(pc, geom_name=f"{geom_prefix}_contacts")


# # ------------------------- 结果目录扫描 -------------------------

# def scan_available_objects(exp_dir):
#     available_objects = {}

#     # 新版 results/
#     unified_results = os.path.join(exp_dir, "results")
#     if os.path.exists(unified_results):
#         for f in os.listdir(unified_results):
#             if f.endswith(".npy") and "filter_report" not in f:
#                 code = f.replace("_close.npy", "").replace(".npy", "")
#                 available_objects[code] = os.path.join(unified_results, f)

#     # 旧版 runs/20260121+
#     runs_dir = os.path.join(exp_dir, "runs")
#     if os.path.exists(runs_dir):
#         timestamp_folders = sorted(os.listdir(runs_dir))
#         for ts_folder in timestamp_folders:
#             if ts_folder >= "20260121":
#                 ts_results = os.path.join(runs_dir, ts_folder, "results")
#                 if os.path.exists(ts_results):
#                     for f in os.listdir(ts_results):
#                         if f.endswith(".npy") and "filter_report" not in f:
#                             code = f.replace("_close.npy", "").replace(".npy", "")
#                             available_objects[code] = os.path.join(ts_results, f)

#     return available_objects


# def write_object_mapping(exp_dir, exp_name, sorted_codes):
#     mapping_file = os.path.join(exp_dir, "object_index_mapping.txt")
#     with open(mapping_file, "w") as f:
#         f.write(f"=== {exp_name} 物品索引映射表 (共 {len(sorted_codes)} 个) ===\n")
#         for i, code in enumerate(sorted_codes):
#             parts = code.split('-')
#             category = "-".join(parts[:-1]) if len(parts) > 1 else "unknown"
#             f.write(f"[{i:3d}] | 类别: {category:<20} | 完整代码: {code}\n")
#     return mapping_file


# # ------------------------- 主程序 -------------------------

# def main():
#     parser = argparse.ArgumentParser()

#     parser.add_argument("--obj_idx", type=int, default=None, help="使用索引(0~N)选择物体")
#     parser.add_argument("--idx", type=int, default=0, help="单个模式下查看第几条抓取姿态 (0-based)")
#     parser.add_argument("--object_code", type=str, default=None, help="手动指定物体名称")
#     parser.add_argument("--exp_name", type=str, default="o7_init_sync", help="实验文件夹名称")
#     parser.add_argument("--device", type=str, default=None)

#     # 显示开关
#     parser.add_argument("--show_object", action="store_true", default=True)
#     parser.add_argument("--show_hand", action="store_true", default=True)
#     parser.add_argument("--show_contacts", action="store_true")
#     parser.add_argument("--n_contacts_vis", type=int, default=512)
#     parser.add_argument("--auto_center", action="store_true")
#     parser.add_argument("--hand_alpha", type=int, default=180)
#     parser.add_argument("--obj_alpha", type=int, default=160)

#     # 分页总览模式
#     parser.add_argument("--show_all_grasps", action="store_true", help="开启分页总览模式")
#     parser.add_argument("--page", type=int, default=0, help="总览模式页码，从 0 开始")
#     parser.add_argument("--page_size", type=int, default=9, help="总览模式每页显示多少个 grasp")
#     parser.add_argument("--grid_cols", type=int, default=0, help="总览模式每行多少列，0 表示自动")
#     parser.add_argument("--grid_spacing", type=float, default=0.0, help="总览模式网格间距，0 表示自动")
#     parser.add_argument("--max_grasps_vis", type=int, default=0, help="最多允许参与总览的 grasp 数量，0 表示全部")

#     args = parser.parse_args()

#     if args.device is None:
#         device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     else:
#         device = torch.device(args.device)

#     print(f"✅ Device: {device}")

#     this_dir = os.path.dirname(os.path.abspath(__file__))
#     root_dir = os.path.dirname(this_dir)

#     mjcf_path = os.path.join(this_dir, "mjcf", "o7_right", "o7_right_mjcf.xml")
#     mesh_dir = os.path.join(this_dir, "mjcf", "o7_right", "meshes")
#     contact_json = os.path.join(this_dir, "mjcf", "o7_right", "contact_points_o7.json")
#     penetr_json = os.path.join(this_dir, "mjcf", "o7_right", "penetration_points_o7.json")

#     exp_dir = os.path.join(root_dir, "data", "experiments", args.exp_name)
#     available_objects = scan_available_objects(exp_dir)

#     if not available_objects:
#         raise FileNotFoundError(f"❌ 在 {exp_dir} 下没有找到任何 20260121 之后的抓取数据！")

#     sorted_codes = sorted(list(available_objects.keys()))
#     mapping_file = write_object_mapping(exp_dir, args.exp_name, sorted_codes)

#     print("\n" + "=" * 60)
#     print(f"📋 发现 {len(sorted_codes)} 个物体。完整目录已保存至:")
#     print(f"👉 {mapping_file}")
#     print("=" * 60 + "\n")

#     # 选择目标物体
#     target_object_code = args.object_code

#     if args.obj_idx is not None:
#         if 0 <= args.obj_idx < len(sorted_codes):
#             target_object_code = sorted_codes[args.obj_idx]
#             print(f"🎯 索引 [{args.obj_idx}] 锁定物体: {target_object_code}")
#         else:
#             print(f"❌ 索引 {args.obj_idx} 超出范围 (0 ~ {len(sorted_codes) - 1})")
#             return

#     if target_object_code is None:
#         target_object_code = sorted_codes[0]
#         print(f"⚠️ 未指定物体，默认加载第一个: {target_object_code}")

#     if target_object_code not in available_objects:
#         raise FileNotFoundError(f"找不到物体 {target_object_code} 的结果！")

#     results_npy = available_objects[target_object_code]
#     print(f"✅ 读取文件: {results_npy}")

#     # 加载结果
#     data = np.load(results_npy, allow_pickle=True)
#     if len(data) == 0:
#         print("❌ 文件中没有有效抓取！")
#         return

#     print(f"📦 当前物体共有 {len(data)} 个抓取姿态")

#     # 物体 mesh
#     scale0 = float(data[0].get("scale", 1.0))
#     obj_mesh_path = os.path.join(
#         root_dir, "data", "meshdata", target_object_code, "coacd", "decomposed.obj"
#     )
#     if not os.path.exists(obj_mesh_path):
#         raise FileNotFoundError(f"找不到物体 Mesh: {obj_mesh_path}")

#     obj_mesh_template = trimesh.load(obj_mesh_path, force="mesh", process=False)
#     obj_mesh_template.apply_scale(scale0)

#     # 手部模型
#     from utils.hand_model import HandModel
#     from utils.hand_model_lite import HandModelMJCFLite

#     hand_model = HandModel(
#         mjcf_path,
#         mesh_dir,
#         contact_json,
#         penetr_json,
#         n_surface_points=2000,
#         device=device
#     )
#     hand_lite = HandModelMJCFLite(
#         mjcf_path,
#         mesh_dir,
#         device=device
#     )

#     scene = trimesh.Scene()

#     # =========================================================
#     # 分页总览模式
#     # =========================================================
#     if args.show_all_grasps:
#         total_available = len(data)
#         if args.max_grasps_vis > 0:
#             total_available = min(total_available, args.max_grasps_vis)

#         page_size = max(1, int(args.page_size))
#         page = max(0, int(args.page))

#         start = page * page_size
#         end = min(start + page_size, total_available)

#         if start >= total_available:
#             max_page = max(0, (total_available - 1) // page_size)
#             print(f"❌ page={page} 超出范围，当前最大页码为 {max_page}")
#             return

#         vis_data = data[start:end]
#         n_vis = len(vis_data)

#         print("🧩 分页总览模式")
#         print(f"   page      = {page}")
#         print(f"   page_size = {page_size}")
#         print(f"   显示范围  = [{start}, {end - 1}] / 共 {total_available} 个")

#         # 用第一页第一个 grasp 估计 spacing
#         first_pose = grasp_to_hand_pose(vis_data[0], device)
#         hand_lite.set_parameters(first_pose)
#         first_hand_mesh = hand_lite.get_trimesh_data(0).copy()

#         spacing = args.grid_spacing if args.grid_spacing > 0 else estimate_grid_spacing(
#             obj_mesh_template, first_hand_mesh
#         )

#         cols = args.grid_cols if args.grid_cols > 0 else math.ceil(math.sqrt(n_vis))
#         rows = math.ceil(n_vis / cols)

#         print(f"   网格布局  = {rows} x {cols}")
#         print(f"   网格间距  = {spacing:.4f}")

#         x0 = (cols - 1) / 2.0
#         y0 = (rows - 1) / 2.0

#         for local_i, grasp in enumerate(vis_data):
#             global_i = start + local_i
#             r = local_i // cols
#             c = local_i % cols

#             offset = np.array(
#                 [(c - x0) * spacing, -(r - y0) * spacing, 0.0],
#                 dtype=np.float32
#             )

#             add_grasp_to_scene(
#                 scene=scene,
#                 grasp=grasp,
#                 obj_mesh_template=obj_mesh_template,
#                 hand_model=hand_model,
#                 hand_lite=hand_lite,
#                 device=device,
#                 args=args,
#                 offset=offset,
#                 geom_prefix=f"grasp_{global_i:04d}",
#             )

#             # 打印当前 grasp 的基础信息
#             info = f"   已加入 grasp[{global_i}]"
#             if "E_pen" in grasp:
#                 info += f" | E_pen={grasp['E_pen']:.6f}"
#             if "E_fc" in grasp:
#                 info += f" | E_fc={grasp['E_fc']:.6f}"
#             if "weighted_E_pen" in grasp:
#                 info += f" | weighted_E_pen={grasp['weighted_E_pen']:.6f}"
#             print(info)

#         center_scene(scene)

#         print(f"scene geometry count = {len(scene.geometry)}")
#         print("🚀 正在弹出分页总览三维窗口...")
#         scene.show()
#         return

#     # =========================================================
#     # 单个 grasp 模式
#     # =========================================================
#     idx = max(0, min(args.idx, len(data) - 1))
#     grasp = data[idx]

#     print("-" * 40)
#     print(f"📊 当前显示抓取: 排序第 {idx} / 共 {len(data) - 1} 种")
#     if "E_pen" in grasp:
#         print(f"   E_pen        : {grasp['E_pen']:.6f}")
#     if "E_fc" in grasp:
#         print(f"   E_fc         : {grasp['E_fc']:.6f}")
#     if "weighted_E_pen" in grasp:
#         print(f"   weighted_E_pen: {grasp['weighted_E_pen']:.6f}")

#     add_grasp_to_scene(
#         scene=scene,
#         grasp=grasp,
#         obj_mesh_template=obj_mesh_template,
#         hand_model=hand_model,
#         hand_lite=hand_lite,
#         device=device,
#         args=args,
#         offset=np.zeros(3, dtype=np.float32),
#         geom_prefix="single",
#     )

#     if args.auto_center:
#         center_scene(scene)

#     print(f"scene geometry count = {len(scene.geometry)}")
#     print("🚀 正在弹出三维可视化窗口...")
#     scene.show()


# if __name__ == "__main__":
#     main()








#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
visualize_all_pose_fixed.py

修复点：
1. 每个 grasp 都使用自己的 scale 绘制物体，不再错误复用第 0 个 grasp 的 scale。
2. 支持读取原始 results，也支持读取 validate_results。
3. 支持直接指定 --results_npy 读取任意 .npy 文件。
4. 支持单个 grasp 查看，也支持分页批量总览。
5. 如果数据里没有 hand_pose（例如 validate_results 常见），则自动用 qpos 重建 hand pose。
"""

import os
import math
import argparse
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import trimesh
import transforms3d.euler


# ------------------------- 基础工具函数 -------------------------

def build_hand_pose_from_qpos(qpos_dict: dict) -> torch.Tensor:
    translation_names = ["WRJTx", "WRJTy", "WRJTz"]
    rot_euler_names = ["WRJRx", "WRJRy", "WRJRz"]
    joint_names = [
        "thumb_cmc_roll", "thumb_cmc_yaw", "thumb_cmc_pitch",
        "thumb_mcp", "thumb_ip",
        "index_mcp_pitch", "index_pip", "index_dip",
        "middle_mcp_pitch", "middle_pip", "middle_dip",
        "ring_mcp_pitch", "ring_pip", "ring_dip",
        "pinky_mcp_pitch", "pinky_pip", "pinky_dip",
    ]

    trans = np.array([qpos_dict[n] for n in translation_names], dtype=np.float32)
    euler = np.array([qpos_dict[n] for n in rot_euler_names], dtype=np.float32)
    R = transforms3d.euler.euler2mat(
        float(euler[0]), float(euler[1]), float(euler[2]), axes="sxyz"
    )
    rot6d = R[:, :2].reshape(-1).astype(np.float32)
    joints = np.array([qpos_dict[n] for n in joint_names], dtype=np.float32)
    hand_pose_np = np.concatenate([trans, rot6d, joints], axis=0)  # (26,)
    return torch.from_numpy(hand_pose_np)


def grasp_to_hand_pose(grasp: dict, device: torch.device) -> torch.Tensor:
    if "hand_pose" in grasp:
        return torch.from_numpy(np.asarray(grasp["hand_pose"], dtype=np.float32)).unsqueeze(0).to(device)
    if "qpos" in grasp:
        return build_hand_pose_from_qpos(grasp["qpos"]).unsqueeze(0).to(device)
    raise KeyError("grasp 里既没有 hand_pose，也没有 qpos，无法构建手部姿态。")


def infer_object_code_from_filename(path: str) -> str:
    bn = os.path.basename(path)
    if bn.endswith("_close.npy"):
        return bn[:-10]
    if bn.endswith(".npy"):
        return bn[:-4]
    raise ValueError(f"无法从文件名推断 object_code: {path}")


def make_pointcloud(points_xyz: np.ndarray, rgba=(255, 0, 0, 255)) -> Optional[trimesh.points.PointCloud]:
    if points_xyz is None or len(points_xyz) == 0:
        return None
    pts = np.asarray(points_xyz, dtype=np.float32).reshape(-1, 3)
    colors = np.tile(np.array(rgba, dtype=np.uint8)[None, :], (pts.shape[0], 1))
    return trimesh.points.PointCloud(pts, colors=colors)


def select_contact_indices_by_object_distance(cand_world, obj_vertices, n_select, device):
    if cand_world.shape[0] == 0:
        return np.zeros((0,), dtype=np.int64)

    n_select = int(max(0, min(n_select, cand_world.shape[0])))
    cw = torch.tensor(cand_world, dtype=torch.float32, device=device)
    ov = torch.tensor(obj_vertices, dtype=torch.float32, device=device)

    d2 = (cw[:, None, :] - ov[None, :, :]).pow(2).sum(-1)
    dmin = torch.sqrt(d2.min(dim=1)[0] + 1e-12)
    idx = torch.argsort(dmin)[:n_select].detach().cpu().numpy().astype(np.int64)
    return idx


def compute_contact_points(hand_model, hand_pose, obj_vertices, n_contacts_vis, device):
    hand_model.set_parameters(hand_pose, contact_point_indices=None)
    cand_world_t = hand_model.get_contact_candidates()
    cand_world = cand_world_t[0].detach().cpu().numpy()

    if cand_world.shape[0] == 0:
        return None

    idx_sel = select_contact_indices_by_object_distance(
        cand_world,
        np.asarray(obj_vertices, np.float32),
        n_contacts_vis,
        device,
    )
    if len(idx_sel) == 0:
        return None

    hand_model.set_parameters(
        hand_pose,
        contact_point_indices=torch.from_numpy(idx_sel).unsqueeze(0).to(device),
    )
    cp_t = hand_model.contact_points
    if cp_t is None:
        return None
    return cp_t[0].detach().cpu().numpy()


def estimate_grid_spacing_from_page(obj_mesh_base, hand_lite, page_grasps, device) -> float:
    max_extent = 0.0
    n_probe = min(len(page_grasps), 6)
    for i in range(n_probe):
        grasp = page_grasps[i]
        hand_pose = grasp_to_hand_pose(grasp, device)
        hand_lite.set_parameters(hand_pose)
        hand_mesh = hand_lite.get_trimesh_data(0).copy()

        obj_mesh = obj_mesh_base.copy()
        scale = float(grasp.get("scale", 1.0))
        obj_mesh.apply_scale(scale)

        hand_extent = float(np.linalg.norm(np.asarray(hand_mesh.extents, dtype=np.float32)))
        obj_extent = float(np.linalg.norm(np.asarray(obj_mesh.extents, dtype=np.float32)))
        max_extent = max(max_extent, hand_extent, obj_extent)

    spacing = max_extent * 1.25
    return max(spacing, 0.08)


def collect_scene_vertices(scene):
    all_pts = []
    for geom in scene.geometry.values():
        if hasattr(geom, "vertices"):
            verts = np.asarray(geom.vertices, dtype=np.float32)
            if verts.size > 0:
                all_pts.append(verts)
    return all_pts


def center_scene(scene):
    all_pts = collect_scene_vertices(scene)
    if len(all_pts) == 0:
        return
    C = np.concatenate(all_pts, axis=0).mean(axis=0)
    for geom in scene.geometry.values():
        if hasattr(geom, "apply_translation"):
            geom.apply_translation(-C)


def add_grasp_to_scene(
    scene,
    grasp,
    obj_mesh_base,
    hand_model,
    hand_lite,
    device,
    args,
    offset=np.zeros(3, dtype=np.float32),
    geom_prefix="grasp",
):
    hand_pose = grasp_to_hand_pose(grasp, device)

    # hand mesh
    hand_lite.set_parameters(hand_pose)
    hand_mesh = hand_lite.get_trimesh_data(0).copy()

    # object mesh: 每个 grasp 必须用自己的 scale
    obj_mesh = obj_mesh_base.copy()
    grasp_scale = float(grasp.get("scale", 1.0))
    obj_mesh.apply_scale(grasp_scale)

    if args.show_hand:
        hand_mesh.visual.face_colors = np.tile(
            np.array([200, 200, 200, np.clip(args.hand_alpha, 0, 255)], dtype=np.uint8),
            (len(hand_mesh.faces), 1),
        )
        hand_mesh.apply_translation(offset)
        scene.add_geometry(hand_mesh, geom_name=f"{geom_prefix}_hand")

    if args.show_object:
        obj_mesh.visual.face_colors = np.tile(
            np.array([150, 200, 255, np.clip(args.obj_alpha, 0, 255)], dtype=np.uint8),
            (len(obj_mesh.faces), 1),
        )
        obj_mesh.apply_translation(offset)
        scene.add_geometry(obj_mesh, geom_name=f"{geom_prefix}_object")

    if args.show_contacts:
        contact_points = compute_contact_points(
            hand_model=hand_model,
            hand_pose=hand_pose,
            obj_vertices=np.asarray(obj_mesh.vertices, dtype=np.float32),
            n_contacts_vis=args.n_contacts_vis,
            device=device,
        )
        if contact_points is not None:
            contact_points = contact_points + offset[None, :]
            pc = make_pointcloud(contact_points, rgba=(255, 0, 0, 255))
            if pc is not None:
                scene.add_geometry(pc, geom_name=f"{geom_prefix}_contacts")


# ------------------------- 文件扫描 -------------------------

def list_npy_files(folder: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not os.path.isdir(folder):
        return out
    for f in sorted(os.listdir(folder)):
        if not f.endswith(".npy"):
            continue
        if "filter_report" in f or f.endswith("_validation_flags.npy"):
            continue
        code = f[:-4]
        if code.endswith("_close"):
            code = code[:-6]
        out[code] = os.path.join(folder, f)
    return out


def scan_available_objects(exp_dir: str, source: str) -> Dict[str, str]:
    available_objects: Dict[str, str] = {}

    subdirs: List[str]
    if source == "results":
        subdirs = ["results"]
    elif source == "validate_results":
        subdirs = ["validate_results"]
    else:
        subdirs = ["validate_results", "results"]

    # 先扫当前统一目录
    for sub in subdirs:
        available_objects.update(list_npy_files(os.path.join(exp_dir, sub)))

    # 再兼容旧 runs/ 时间戳目录
    runs_dir = os.path.join(exp_dir, "runs")
    if os.path.isdir(runs_dir):
        for ts_folder in sorted(os.listdir(runs_dir)):
            if ts_folder < "20260121":
                continue
            for sub in subdirs:
                ts_sub = os.path.join(runs_dir, ts_folder, sub)
                available_objects.update(list_npy_files(ts_sub))

    return available_objects


def write_object_mapping(exp_dir: str, exp_name: str, sorted_codes: List[str], source: str) -> str:
    mapping_file = os.path.join(exp_dir, f"object_index_mapping_{source}.txt")
    with open(mapping_file, "w", encoding="utf-8") as f:
        f.write(f"=== {exp_name} 物体索引映射表 | source={source} | 共 {len(sorted_codes)} 个 ===\n")
        for i, code in enumerate(sorted_codes):
            parts = code.split("-")
            category = "-".join(parts[:-1]) if len(parts) > 1 else "unknown"
            f.write(f"[{i:3d}] | 类别: {category:<20} | 完整代码: {code}\n")
    return mapping_file


# ------------------------- 主程序 -------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_name", type=str, default="o7_init_sync", help="实验文件夹名称")
    parser.add_argument("--object_code", type=str, default=None, help="手动指定物体名称")
    parser.add_argument("--obj_idx", type=int, default=None, help="使用索引(0~N)选择物体")
    parser.add_argument("--device", type=str, default=None)

    parser.add_argument(
        "--source",
        type=str,
        default="auto",
        choices=["auto", "results", "validate_results"],
        help="从哪个目录读取数据；auto 优先 validate_results，再回退 results",
    )
    parser.add_argument(
        "--results_npy",
        type=str,
        default=None,
        help="直接指定某个 .npy 文件，优先级最高，可用于 results 或 validate_results",
    )

    # 单抓取模式
    parser.add_argument("--idx", type=int, default=0, help="单个模式下查看第几条抓取姿态 (0-based)")

    # 显示开关
    parser.add_argument("--show_object", action="store_true", default=True)
    parser.add_argument("--show_hand", action="store_true", default=True)
    parser.add_argument("--show_contacts", action="store_true")
    parser.add_argument("--n_contacts_vis", type=int, default=512)
    parser.add_argument("--auto_center", action="store_true")
    parser.add_argument("--hand_alpha", type=int, default=180)
    parser.add_argument("--obj_alpha", type=int, default=160)

    # 分页总览模式
    parser.add_argument("--show_all_grasps", action="store_true", help="开启分页总览模式")
    parser.add_argument("--page", type=int, default=0, help="总览模式页码，从 0 开始")
    parser.add_argument("--page_size", type=int, default=9, help="总览模式每页显示多少个 grasp")
    parser.add_argument("--grid_cols", type=int, default=0, help="总览模式每行多少列，0 表示自动")
    parser.add_argument("--grid_spacing", type=float, default=0.0, help="总览模式网格间距，0 表示自动")
    parser.add_argument("--max_grasps_vis", type=int, default=0, help="最多允许参与总览的 grasp 数量，0 表示全部")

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

    # -------------------- 确定结果文件 --------------------
    if args.results_npy is not None:
        results_npy = os.path.abspath(args.results_npy)
        if not os.path.exists(results_npy):
            raise FileNotFoundError(f"找不到指定文件: {results_npy}")
        target_object_code = args.object_code or infer_object_code_from_filename(results_npy)
        exp_dir = os.path.dirname(os.path.dirname(results_npy))
        print(f"✅ 直接读取文件: {results_npy}")
        print(f"🎯 object_code: {target_object_code}")
    else:
        exp_dir = os.path.join(root_dir, "data", "experiments", args.exp_name)
        available_objects = scan_available_objects(exp_dir, args.source)
        if not available_objects:
            raise FileNotFoundError(f"❌ 在 {exp_dir} 下没有找到任何 source={args.source} 的抓取数据！")

        sorted_codes = sorted(list(available_objects.keys()))
        mapping_file = write_object_mapping(exp_dir, args.exp_name, sorted_codes, args.source)
        print("\n" + "=" * 60)
        print(f"📋 发现 {len(sorted_codes)} 个物体。索引映射已保存至:")
        print(f"👉 {mapping_file}")
        print("=" * 60 + "\n")

        target_object_code = args.object_code
        if args.obj_idx is not None:
            if 0 <= args.obj_idx < len(sorted_codes):
                target_object_code = sorted_codes[args.obj_idx]
                print(f"🎯 索引 [{args.obj_idx}] 锁定物体: {target_object_code}")
            else:
                raise ValueError(f"obj_idx={args.obj_idx} 超出范围 (0 ~ {len(sorted_codes)-1})")

        if target_object_code is None:
            target_object_code = sorted_codes[0]
            print(f"⚠️ 未指定物体，默认加载第一个: {target_object_code}")

        if target_object_code not in available_objects:
            raise FileNotFoundError(f"找不到物体 {target_object_code} 的结果！")
        results_npy = available_objects[target_object_code]
        print(f"✅ 读取文件: {results_npy}")

    # -------------------- 数据加载 --------------------
    data = np.load(results_npy, allow_pickle=True)
    if len(data) == 0:
        print("❌ 文件中没有任何 grasp！")
        return

    print(f"📦 当前物体共有 {len(data)} 个 grasp")
    print(f"🕒 文件时间: {__import__('time').strftime('%Y-%m-%d %H:%M:%S', __import__('time').localtime(os.path.getmtime(results_npy)))}")

    # -------------------- 物体 mesh（未缩放 base mesh） --------------------
    obj_mesh_path = os.path.join(root_dir, "data", "meshdata", target_object_code, "coacd", "decomposed.obj")
    if not os.path.exists(obj_mesh_path):
        raise FileNotFoundError(f"找不到物体 Mesh: {obj_mesh_path}")

    obj_mesh_base = trimesh.load(obj_mesh_path, force="mesh", process=False)

    # -------------------- 手模型 --------------------
    from utils.hand_model import HandModel
    from utils.hand_model_lite import HandModelMJCFLite

    hand_model = HandModel(
        mjcf_path,
        mesh_dir,
        contact_json,
        penetr_json,
        n_surface_points=2000,
        device=device,
    )
    hand_lite = HandModelMJCFLite(mjcf_path, mesh_dir, device=device)

    scene = trimesh.Scene()

    # =========================================================
    # 分页总览模式
    # =========================================================
    if args.show_all_grasps:
        total_available = len(data)
        if args.max_grasps_vis > 0:
            total_available = min(total_available, args.max_grasps_vis)

        page_size = max(1, int(args.page_size))
        page = max(0, int(args.page))
        start = page * page_size
        end = min(start + page_size, total_available)

        if start >= total_available:
            max_page = max(0, (total_available - 1) // page_size)
            raise ValueError(f"page={page} 超出范围，当前最大页码为 {max_page}")

        vis_data = data[start:end]
        n_vis = len(vis_data)

        print("🧩 分页总览模式")
        print(f"   page      = {page}")
        print(f"   page_size = {page_size}")
        print(f"   显示范围  = [{start}, {end - 1}] / 共 {total_available} 个")

        spacing = args.grid_spacing if args.grid_spacing > 0 else estimate_grid_spacing_from_page(
            obj_mesh_base, hand_lite, vis_data, device
        )
        cols = args.grid_cols if args.grid_cols > 0 else math.ceil(math.sqrt(n_vis))
        rows = math.ceil(n_vis / cols)

        print(f"   网格布局  = {rows} x {cols}")
        print(f"   网格间距  = {spacing:.4f}")

        x0 = (cols - 1) / 2.0
        y0 = (rows - 1) / 2.0

        for local_i, grasp in enumerate(vis_data):
            global_i = start + local_i
            r = local_i // cols
            c = local_i % cols
            offset = np.array([(c - x0) * spacing, -(r - y0) * spacing, 0.0], dtype=np.float32)

            add_grasp_to_scene(
                scene=scene,
                grasp=grasp,
                obj_mesh_base=obj_mesh_base,
                hand_model=hand_model,
                hand_lite=hand_lite,
                device=device,
                args=args,
                offset=offset,
                geom_prefix=f"grasp_{global_i:04d}",
            )

            info = f"   已加入 grasp[{global_i}] | scale={float(grasp.get('scale', 1.0)):.4f}"
            if "E_pen" in grasp:
                info += f" | E_pen={float(grasp['E_pen']):.6f}"
            if "E_fc" in grasp:
                info += f" | E_fc={float(grasp['E_fc']):.6f}"
            if "weighted_E_pen" in grasp:
                info += f" | weighted_E_pen={float(grasp['weighted_E_pen']):.6f}"
            print(info)

        center_scene(scene)
        print(f"scene geometry count = {len(scene.geometry)}")
        print("🚀 正在弹出分页总览三维窗口...")
        scene.show()
        return

    # =========================================================
    # 单 grasp 模式
    # =========================================================
    idx = max(0, min(args.idx, len(data) - 1))
    grasp = data[idx]

    print("-" * 40)
    print(f"📊 当前显示抓取: idx {idx} / {len(data) - 1}")
    print(f"   scale         : {float(grasp.get('scale', 1.0)):.6f}")
    if "E_pen" in grasp:
        print(f"   E_pen         : {float(grasp['E_pen']):.6f}")
    if "E_fc" in grasp:
        print(f"   E_fc          : {float(grasp['E_fc']):.6f}")
    if "weighted_E_pen" in grasp:
        print(f"   weighted_E_pen: {float(grasp['weighted_E_pen']):.6f}")

    add_grasp_to_scene(
        scene=scene,
        grasp=grasp,
        obj_mesh_base=obj_mesh_base,
        hand_model=hand_model,
        hand_lite=hand_lite,
        device=device,
        args=args,
        offset=np.zeros(3, dtype=np.float32),
        geom_prefix="single",
    )

    if args.auto_center:
        center_scene(scene)

    print(f"scene geometry count = {len(scene.geometry)}")
    print("🚀 正在弹出三维可视化窗口...")
    scene.show()


if __name__ == "__main__":
    main()