# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-

# """
# visualize_o7_contacts.py (Ultimate Edition with Index Mapping + All-Grasp Overview)

# 功能：
# 1. 自动扫描指定实验目录下（包括大一统 results/ 以及旧版 runs/ 中 >= 20260121 的时间戳）的所有最新结果。
# 2. 自动生成 object_index_mapping.txt，方便查阅 160 个物体的对应编号。
# 3. 支持使用 --obj_idx 0~159 快速切换物体。
# 4. 渲染接触点 (--show_contacts) 供论文插图使用。
# 5. 新增 --show_all_grasps：把同一个物体的所有抓取姿态一次性放到同一个可视化界面中。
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
#         contact_point_indices=torch.from_numpy(idx_sel).unsqueeze(0).to(device),
#     )
#     cp_t = hand_model.contact_points
#     if cp_t is None:
#         return None
#     return cp_t[0].detach().cpu().numpy()

# def estimate_grid_spacing(obj_mesh, hand_mesh):
#     obj_extent = float(np.linalg.norm(np.asarray(obj_mesh.extents, dtype=np.float32)))
#     hand_extent = float(np.linalg.norm(np.asarray(hand_mesh.extents, dtype=np.float32)))
#     spacing = max(obj_extent, hand_extent) * 2.4
#     return max(spacing, 0.2)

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

#     # hand
#     hand_lite.set_parameters(hand_pose)
#     hand_mesh = hand_lite.get_trimesh_data(0).copy()

#     # object
#     obj_mesh = obj_mesh_template.copy()

#     if args.show_hand:
#         hand_mesh.visual.face_colors = np.tile(
#             np.array([200, 200, 200, np.clip(args.hand_alpha, 0, 255)], np.uint8),
#             (len(hand_mesh.faces), 1)
#         )
#         hand_mesh.apply_translation(offset)
#         scene.add_geometry(hand_mesh, geom_name=f"{geom_prefix}_hand")

#     if args.show_object:
#         obj_mesh.visual.face_colors = np.tile(
#             np.array([150, 200, 255, np.clip(args.obj_alpha, 0, 255)], np.uint8),
#             (len(obj_mesh.faces), 1)
#         )
#         obj_mesh.apply_translation(offset)
#         scene.add_geometry(obj_mesh, geom_name=f"{geom_prefix}_object")

#     if args.show_contacts:
#         contact_points = compute_contact_points(
#             hand_model,
#             hand_pose,
#             np.asarray(obj_mesh_template.vertices, np.float32),
#             args.n_contacts_vis,
#             device,
#         )
#         if contact_points is not None:
#             contact_points = contact_points + offset[None, :]
#             pc = make_pointcloud(contact_points, rgba=(255, 0, 0, 255))
#             if pc is not None:
#                 scene.add_geometry(pc, geom_name=f"{geom_prefix}_contacts")

# # ------------------------- 主程序 -------------------------

# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--obj_idx", type=int, default=None, help="使用索引(0~N)选择物体")
#     parser.add_argument("--idx", type=int, default=0, help="查看该物体的第几条抓取姿态 (0-based)")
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

#     # 新增：总览模式
#     parser.add_argument("--show_all_grasps", action="store_true",
#                         help="将当前物体的所有抓取姿态放到同一个窗口中显示")
#     parser.add_argument("--grid_cols", type=int, default=0,
#                         help="总览模式下每行放多少列；0 表示自动")
#     parser.add_argument("--grid_spacing", type=float, default=0.0,
#                         help="总览模式下网格间距；0 表示自动估计")
#     parser.add_argument("--max_grasps_vis", type=int, default=0,
#                         help="总览模式下最多显示多少个抓取；0 表示全部")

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

#     # ---------------------------------------------------------
#     # 智能查找与索引选择 (支持扫描旧版 runs/ 时间戳)
#     # ---------------------------------------------------------
#     exp_dir = os.path.join(root_dir, "data", "experiments", args.exp_name)
#     available_objects = {}

#     # 1. 尝试新的大一统目录 (results/)
#     unified_results = os.path.join(exp_dir, "results")
#     if os.path.exists(unified_results):
#         for f in os.listdir(unified_results):
#             if f.endswith(".npy") and "filter_report" not in f:
#                 code = f.replace("_close.npy", "").replace(".npy", "")
#                 available_objects[code] = os.path.join(unified_results, f)

#     # 2. 扫描 runs/ 目录下 20260121 之后的时间戳文件夹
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

#     if not available_objects:
#         raise FileNotFoundError(f"❌ 在 {exp_dir} 下没有找到任何 20260121 之后的抓取数据！")

#     sorted_codes = sorted(list(available_objects.keys()))

#     # 自动生成“索引-名称”对照表
#     mapping_file = os.path.join(exp_dir, "object_index_mapping.txt")
#     with open(mapping_file, "w") as f:
#         f.write(f"=== {args.exp_name} 物品索引映射表 (共 {len(sorted_codes)} 个) ===\n")
#         for i, code in enumerate(sorted_codes):
#             parts = code.split('-')
#             category = "-".join(parts[:-1]) if len(parts) > 1 else "unknown"
#             f.write(f"[{i:3d}] | 类别: {category:<20} | 完整代码: {code}\n")

#     print("\n" + "=" * 50)
#     print(f"📋 发现 {len(sorted_codes)} 个物体。完整目录已保存至:")
#     print(f"👉 {mapping_file}")
#     print("=" * 50 + "\n")

#     # 根据 obj_idx 或 object_code 选择物体
#     target_object_code = args.object_code
#     if args.obj_idx is not None:
#         if 0 <= args.obj_idx < len(sorted_codes):
#             target_object_code = sorted_codes[args.obj_idx]
#             print(f"🎯 索引 [{args.obj_idx}] 锁定物体: {target_object_code}")
#         else:
#             print(f"❌ 索引 {args.obj_idx} 超出范围 (0 ~ {len(sorted_codes)-1})")
#             return

#     if target_object_code is None:
#         target_object_code = sorted_codes[0]
#         print(f"⚠️ 未指定物体，加载第一个: {target_object_code}")

#     if target_object_code not in available_objects:
#         raise FileNotFoundError(f"找不到物体 {target_object_code} 的结果！")

#     results_npy = available_objects[target_object_code]
#     print(f"✅ 读取文件: {results_npy}")

#     # ---------------------------------------------------------
#     # 加载抓取结果
#     # ---------------------------------------------------------
#     data = np.load(results_npy, allow_pickle=True)
#     if len(data) == 0:
#         print("❌ 文件中没有有效抓取！")
#         return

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
#         mjcf_path, mesh_dir, contact_json, penetr_json,
#         n_surface_points=2000, device=device
#     )
#     hand_lite = HandModelMJCFLite(mjcf_path, mesh_dir, device=device)

#     scene = trimesh.Scene()

#     # ---------------------------------------------------------
#     # 总览模式：一个窗口显示该物体的全部抓取
#     # ---------------------------------------------------------
#     if args.show_all_grasps:
#         n_total = len(data) if args.max_grasps_vis <= 0 else min(len(data), args.max_grasps_vis)
#         print(f"🧩 总览模式：准备显示 {n_total} 个抓取姿态")

#         # 用第一个抓取估计间距
#         first_pose = grasp_to_hand_pose(data[0], device)
#         hand_lite.set_parameters(first_pose)
#         first_hand_mesh = hand_lite.get_trimesh_data(0).copy()

#         spacing = args.grid_spacing if args.grid_spacing > 0 else estimate_grid_spacing(
#             obj_mesh_template, first_hand_mesh
#         )
#         cols = args.grid_cols if args.grid_cols > 0 else math.ceil(math.sqrt(n_total))
#         rows = math.ceil(n_total / cols)

#         print(f"   网格: {rows} x {cols}")
#         print(f"   间距: {spacing:.4f}")

#         x0 = (cols - 1) / 2.0
#         y0 = (rows - 1) / 2.0

#         for i in range(n_total):
#             grasp = data[i]
#             r = i // cols
#             c = i % cols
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
#                 geom_prefix=f"grasp_{i:04d}",
#             )
#             if (i + 1) % 20 == 0 or i == n_total - 1:
#                 print(f"   已加入 {i + 1}/{n_total}")

#         print("🚀 正在弹出“全部抓取总览”三维窗口...")
#         scene.show()
#         return

#     # ---------------------------------------------------------
#     # 单抓取模式（原始行为）
#     # ---------------------------------------------------------
#     idx = max(0, min(args.idx, len(data) - 1))
#     grasp = data[idx]
#     print("-" * 30)
#     print(f"📊 当前显示抓取: 排序第 {idx} / 共 {len(data)-1} 种")
#     if "E_pen" in grasp:
#         print(f"   E_pen: {grasp['E_pen']:.6f} | E_fc: {grasp.get('E_fc', 0):.4f}")
#     if "weighted_E_pen" in grasp:
#         print(f"   Weighted_Pen: {grasp['weighted_E_pen']:.2f}")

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
#         all_pts = []
#         for geom in scene.geometry.values():
#             if hasattr(geom, "vertices"):
#                 all_pts.append(np.asarray(geom.vertices, np.float32))
#         if len(all_pts) > 0:
#             C = np.concatenate(all_pts, axis=0).mean(axis=0)
#             for geom in scene.geometry.values():
#                 if hasattr(geom, "apply_translation"):
#                     geom.apply_translation(-C)

#     print("🚀 正在弹出三维可视化窗口...")
#     scene.show()

# if __name__ == "__main__":
#     main()

















#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
visualize_o7_contacts.py (Stable Paged Overview Edition)

功能：
1. 自动扫描指定实验目录下（包括 results/ 以及旧版 runs/ 中 >= 20260121 的时间戳）的所有最新结果。
2. 自动生成 object_index_mapping.txt，方便查阅物体编号。
3. 支持使用 --obj_idx 0~N 快速切换物体。
4. 支持单个 grasp 查看（原模式）。
5. 支持分页总览模式：--show_all_grasps + --page + --page_size。
6. 支持接触点渲染：--show_contacts。
"""

import os
import math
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
    R = transforms3d.euler.euler2mat(
        float(euler[0]), float(euler[1]), float(euler[2]), axes='sxyz'
    )
    rot6d = R[:, :2].reshape(-1).astype(np.float32)
    joints = np.array([qpos_dict[n] for n in joint_names], dtype=np.float32)

    hand_pose_np = np.concatenate([trans, rot6d, joints], axis=0)  # (26,)
    return torch.from_numpy(hand_pose_np)


def make_pointcloud(points_xyz: np.ndarray, rgba=(255, 0, 0, 255)) -> trimesh.points.PointCloud:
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


def grasp_to_hand_pose(grasp, device):
    if "hand_pose" in grasp:
        return torch.from_numpy(grasp["hand_pose"]).float().unsqueeze(0).to(device)
    return build_hand_pose_from_qpos(grasp["qpos"]).unsqueeze(0).to(device)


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
        contact_point_indices=torch.from_numpy(idx_sel).unsqueeze(0).to(device)
    )

    cp_t = hand_model.contact_points
    if cp_t is None:
        return None

    return cp_t[0].detach().cpu().numpy()


def estimate_grid_spacing(obj_mesh, hand_mesh):
    obj_extent = float(np.linalg.norm(np.asarray(obj_mesh.extents, dtype=np.float32)))
    hand_extent = float(np.linalg.norm(np.asarray(hand_mesh.extents, dtype=np.float32)))

    # 比之前保守很多，避免场景铺太大
    spacing = max(obj_extent, hand_extent) * 1.2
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
    obj_mesh_template,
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

    # object mesh
    obj_mesh = obj_mesh_template.copy()

    if args.show_hand:
        hand_mesh.visual.face_colors = np.tile(
            np.array([200, 200, 200, np.clip(args.hand_alpha, 0, 255)], dtype=np.uint8),
            (len(hand_mesh.faces), 1)
        )
        hand_mesh.apply_translation(offset)
        scene.add_geometry(hand_mesh, geom_name=f"{geom_prefix}_hand")

    if args.show_object:
        obj_mesh.visual.face_colors = np.tile(
            np.array([150, 200, 255, np.clip(args.obj_alpha, 0, 255)], dtype=np.uint8),
            (len(obj_mesh.faces), 1)
        )
        obj_mesh.apply_translation(offset)
        scene.add_geometry(obj_mesh, geom_name=f"{geom_prefix}_object")

    if args.show_contacts:
        contact_points = compute_contact_points(
            hand_model=hand_model,
            hand_pose=hand_pose,
            obj_vertices=np.asarray(obj_mesh_template.vertices, dtype=np.float32),
            n_contacts_vis=args.n_contacts_vis,
            device=device,
        )

        if contact_points is not None:
            contact_points = contact_points + offset[None, :]
            pc = make_pointcloud(contact_points, rgba=(255, 0, 0, 255))
            if pc is not None:
                scene.add_geometry(pc, geom_name=f"{geom_prefix}_contacts")


# ------------------------- 结果目录扫描 -------------------------

def scan_available_objects(exp_dir):
    available_objects = {}

    # 新版 results/
    unified_results = os.path.join(exp_dir, "results")
    if os.path.exists(unified_results):
        for f in os.listdir(unified_results):
            if f.endswith(".npy") and "filter_report" not in f:
                code = f.replace("_close.npy", "").replace(".npy", "")
                available_objects[code] = os.path.join(unified_results, f)

    # 旧版 runs/20260121+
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

    return available_objects


def write_object_mapping(exp_dir, exp_name, sorted_codes):
    mapping_file = os.path.join(exp_dir, "object_index_mapping.txt")
    with open(mapping_file, "w") as f:
        f.write(f"=== {exp_name} 物品索引映射表 (共 {len(sorted_codes)} 个) ===\n")
        for i, code in enumerate(sorted_codes):
            parts = code.split('-')
            category = "-".join(parts[:-1]) if len(parts) > 1 else "unknown"
            f.write(f"[{i:3d}] | 类别: {category:<20} | 完整代码: {code}\n")
    return mapping_file


# ------------------------- 主程序 -------------------------

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--obj_idx", type=int, default=None, help="使用索引(0~N)选择物体")
    parser.add_argument("--idx", type=int, default=0, help="单个模式下查看第几条抓取姿态 (0-based)")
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

    exp_dir = os.path.join(root_dir, "data", "experiments", args.exp_name)
    available_objects = scan_available_objects(exp_dir)

    if not available_objects:
        raise FileNotFoundError(f"❌ 在 {exp_dir} 下没有找到任何 20260121 之后的抓取数据！")

    sorted_codes = sorted(list(available_objects.keys()))
    mapping_file = write_object_mapping(exp_dir, args.exp_name, sorted_codes)

    print("\n" + "=" * 60)
    print(f"📋 发现 {len(sorted_codes)} 个物体。完整目录已保存至:")
    print(f"👉 {mapping_file}")
    print("=" * 60 + "\n")

    # 选择目标物体
    target_object_code = args.object_code

    if args.obj_idx is not None:
        if 0 <= args.obj_idx < len(sorted_codes):
            target_object_code = sorted_codes[args.obj_idx]
            print(f"🎯 索引 [{args.obj_idx}] 锁定物体: {target_object_code}")
        else:
            print(f"❌ 索引 {args.obj_idx} 超出范围 (0 ~ {len(sorted_codes) - 1})")
            return

    if target_object_code is None:
        target_object_code = sorted_codes[0]
        print(f"⚠️ 未指定物体，默认加载第一个: {target_object_code}")

    if target_object_code not in available_objects:
        raise FileNotFoundError(f"找不到物体 {target_object_code} 的结果！")

    results_npy = available_objects[target_object_code]
    print(f"✅ 读取文件: {results_npy}")

    # 加载结果
    data = np.load(results_npy, allow_pickle=True)
    if len(data) == 0:
        print("❌ 文件中没有有效抓取！")
        return

    print(f"📦 当前物体共有 {len(data)} 个抓取姿态")

    # 物体 mesh
    scale0 = float(data[0].get("scale", 1.0))
    obj_mesh_path = os.path.join(
        root_dir, "data", "meshdata", target_object_code, "coacd", "decomposed.obj"
    )
    if not os.path.exists(obj_mesh_path):
        raise FileNotFoundError(f"找不到物体 Mesh: {obj_mesh_path}")

    obj_mesh_template = trimesh.load(obj_mesh_path, force="mesh", process=False)
    obj_mesh_template.apply_scale(scale0)

    # 手部模型
    from utils.hand_model import HandModel
    from utils.hand_model_lite import HandModelMJCFLite

    hand_model = HandModel(
        mjcf_path,
        mesh_dir,
        contact_json,
        penetr_json,
        n_surface_points=2000,
        device=device
    )
    hand_lite = HandModelMJCFLite(
        mjcf_path,
        mesh_dir,
        device=device
    )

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
            print(f"❌ page={page} 超出范围，当前最大页码为 {max_page}")
            return

        vis_data = data[start:end]
        n_vis = len(vis_data)

        print("🧩 分页总览模式")
        print(f"   page      = {page}")
        print(f"   page_size = {page_size}")
        print(f"   显示范围  = [{start}, {end - 1}] / 共 {total_available} 个")

        # 用第一页第一个 grasp 估计 spacing
        first_pose = grasp_to_hand_pose(vis_data[0], device)
        hand_lite.set_parameters(first_pose)
        first_hand_mesh = hand_lite.get_trimesh_data(0).copy()

        spacing = args.grid_spacing if args.grid_spacing > 0 else estimate_grid_spacing(
            obj_mesh_template, first_hand_mesh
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

            offset = np.array(
                [(c - x0) * spacing, -(r - y0) * spacing, 0.0],
                dtype=np.float32
            )

            add_grasp_to_scene(
                scene=scene,
                grasp=grasp,
                obj_mesh_template=obj_mesh_template,
                hand_model=hand_model,
                hand_lite=hand_lite,
                device=device,
                args=args,
                offset=offset,
                geom_prefix=f"grasp_{global_i:04d}",
            )

            # 打印当前 grasp 的基础信息
            info = f"   已加入 grasp[{global_i}]"
            if "E_pen" in grasp:
                info += f" | E_pen={grasp['E_pen']:.6f}"
            if "E_fc" in grasp:
                info += f" | E_fc={grasp['E_fc']:.6f}"
            if "weighted_E_pen" in grasp:
                info += f" | weighted_E_pen={grasp['weighted_E_pen']:.6f}"
            print(info)

        center_scene(scene)

        print(f"scene geometry count = {len(scene.geometry)}")
        print("🚀 正在弹出分页总览三维窗口...")
        scene.show()
        return

    # =========================================================
    # 单个 grasp 模式
    # =========================================================
    idx = max(0, min(args.idx, len(data) - 1))
    grasp = data[idx]

    print("-" * 40)
    print(f"📊 当前显示抓取: 排序第 {idx} / 共 {len(data) - 1} 种")
    if "E_pen" in grasp:
        print(f"   E_pen        : {grasp['E_pen']:.6f}")
    if "E_fc" in grasp:
        print(f"   E_fc         : {grasp['E_fc']:.6f}")
    if "weighted_E_pen" in grasp:
        print(f"   weighted_E_pen: {grasp['weighted_E_pen']:.6f}")

    add_grasp_to_scene(
        scene=scene,
        grasp=grasp,
        obj_mesh_template=obj_mesh_template,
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