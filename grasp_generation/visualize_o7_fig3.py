# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-

# """
# visualize_o7_fig3.py

# 基于你现有 visualize_o7_contacts.py 的同一套逻辑：
# - 读取 results_npy 中的 grasp（np.array of dict）
# - grasp["hand_pose"] 优先，否则 build_hand_pose_from_qpos(grasp["qpos"])
# - HandModel / HandModelMJCFLite 构建手、取 contact candidates、筛选接触点
# - trimesh.Scene 渲染

# 新增：
# - 一次性导出 raw + overlay（透明底红点），相机完全一致，可复现
# - 相机 turntable 参数控制 + fig3_a/fig3_b 预设机位
# """

# import os
# import math
# import argparse
# import numpy as np
# import torch
# import trimesh
# import transforms3d.euler

# from utils.hand_model import HandModel
# from utils.hand_model_lite import HandModelMJCFLite


# # ------------------------- 复用/对齐原脚本的工具函数 -------------------------

# def build_hand_pose_from_qpos(qpos_dict):
#     """
#     ⚠️ 这段必须与你原 visualize_o7_contacts.py 保持一致！
#     这里我按常见写法给一个稳健版本：
#     - 如果 qpos_dict 已经是 list/np.ndarray：直接转 tensor
#     - 如果是 dict：按 key 排序拼接（你原文件大概率就是这种）
#     """
#     if isinstance(qpos_dict, (list, tuple, np.ndarray)):
#         q = np.asarray(qpos_dict, dtype=np.float32)
#         return torch.from_numpy(q).float()
#     if isinstance(qpos_dict, dict):
#         keys = sorted(qpos_dict.keys())
#         q = np.array([qpos_dict[k] for k in keys], dtype=np.float32)
#         return torch.from_numpy(q).float()
#     raise TypeError(f"Unsupported qpos type: {type(qpos_dict)}")


# def select_contact_indices_by_object_distance(cand_world, obj_vertices, n_select, device):
#     """
#     与你原脚本一致：从 hand contact candidates 中挑选距离物体最近的 n_select 个点
#     这里用 torch 计算最近邻距离（和你原逻辑一致即可）
#     """
#     # cand_world: (N,3) numpy
#     # obj_vertices: (M,3) numpy
#     cand = torch.from_numpy(cand_world).to(device).float()          # (N,3)
#     objv = torch.from_numpy(obj_vertices).to(device).float()        # (M,3)

#     # (N,M,3) 会爆内存，所以用分块最近邻
#     N = cand.shape[0]
#     chunk = 4096
#     min_d2 = []
#     for i in range(0, N, chunk):
#         c = cand[i:i+chunk]                                         # (C,3)
#         # (C,M)
#         d2 = torch.cdist(c, objv)                                   # sqrt distance
#         md = torch.min(d2, dim=1).values                            # (C,)
#         min_d2.append(md)
#     min_d = torch.cat(min_d2, dim=0)                                # (N,)
#     idx = torch.argsort(min_d)[:n_select].detach().cpu().numpy()
#     return idx


# def make_pointcloud(points_xyz, rgba=(255, 0, 0, 255)):
#     colors = np.tile(np.array(rgba, dtype=np.uint8), (points_xyz.shape[0], 1))
#     return trimesh.points.PointCloud(points_xyz, colors=colors)


# # ------------------------- 新增：相机与导出 -------------------------

# def _normalize(v):
#     n = np.linalg.norm(v)
#     if n < 1e-8:
#         return v
#     return v / n

# def look_at_camera_transform(eye, target, up=np.array([0, 0, 1], dtype=np.float32)):
#     """
#     返回 camera_transform（camera->world）矩阵，兼容 trimesh.Scene.camera_transform。
#     trimesh/OpenGL 约定：相机朝向 -Z 轴看向前方。
#     """
#     eye = np.asarray(eye, dtype=np.float32)
#     target = np.asarray(target, dtype=np.float32)
#     up = np.asarray(up, dtype=np.float32)

#     forward = _normalize(target - eye)             # 眼睛指向目标（世界坐标）
#     right = _normalize(np.cross(forward, up))      # 右方向
#     true_up = np.cross(right, forward)             # 重新正交化 up

#     # camera 坐标系：x=right, y=true_up, z=-forward (因为 camera 看向 -Z)
#     R = np.stack([right, true_up, -forward], axis=1)  # 3x3, columns are basis vectors

#     T = np.eye(4, dtype=np.float32)
#     T[:3, :3] = R
#     T[:3, 3] = eye
#     return T

# def set_turntable_camera(scene, lookat, dist, az_deg, el_deg):
#     az = math.radians(float(az_deg))
#     el = math.radians(float(el_deg))

#     eye = np.array([
#         lookat[0] + dist * math.cos(el) * math.cos(az),
#         lookat[1] + dist * math.cos(el) * math.sin(az),
#         lookat[2] + dist * math.sin(el),
#     ], dtype=np.float32)

#     scene.camera_transform = look_at_camera_transform(eye, lookat, up=np.array([0, 0, 1], dtype=np.float32))


# def save_scene_png(scene: trimesh.Scene, out_path: str, resolution):
#     png = scene.save_image(resolution=resolution, visible=True)
#     if png is None:
#         raise RuntimeError(
#             "scene.save_image returned None.\n"
#             "通常是离屏渲染依赖缺失导致。\n"
#             "先试：pip install 'pyglet<2'\n"
#             "若仍失败，把报错贴我，我再给 EGL/OSMesa 方案。"
#         )
#     with open(out_path, "wb") as f:
#         f.write(png)


# # ------------------------- 主流程：完全照原 visualize_o7_contacts.py -------------------------

# def scan_available_objects(exp_dir):
#     available = {}

#     # exp/results
#     p_results = os.path.join(exp_dir, "results")
#     if os.path.exists(p_results):
#         for f in os.listdir(p_results):
#             if f.endswith(".npy") and "filter_report" not in f:
#                 code = f.replace("_close.npy", "").replace(".npy", "")
#                 available[code] = os.path.join(p_results, f)

#     # exp/runs/*/results（同名覆盖为最新扫描到的）
#     runs_dir = os.path.join(exp_dir, "runs")
#     if os.path.exists(runs_dir):
#         ts_folders = sorted(os.listdir(runs_dir))
#         for ts in ts_folders:
#             rp = os.path.join(runs_dir, ts, "results")
#             if not os.path.exists(rp):
#                 continue
#             for f in os.listdir(rp):
#                 if f.endswith(".npy") and "filter_report" not in f:
#                     code = f.replace("_close.npy", "").replace(".npy", "")
#                     available[code] = os.path.join(rp, f)

#     return available


# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--exp_name", type=str, required=True)
#     parser.add_argument("--object_code", type=str, default=None)
#     parser.add_argument("--obj_idx", type=int, default=None)
#     parser.add_argument("--idx", type=int, required=True)

#     parser.add_argument("--device", type=str, default=None)
#     parser.add_argument("--show_hand", action="store_true", default=True)
#     parser.add_argument("--show_object", action="store_true", default=True)
#     parser.add_argument("--show_contacts", action="store_true")
#     parser.add_argument("--n_contacts_vis", type=int, default=1024)

#     parser.add_argument("--auto_center", action="store_true", default=True)
#     parser.add_argument("--hand_alpha", type=int, default=200)
#     parser.add_argument("--obj_alpha", type=int, default=180)

#     # --- export ---
#     parser.add_argument("--save_dir", type=str, default="fig3")
#     parser.add_argument("--save_raw", type=str, default=None)
#     parser.add_argument("--save_overlay", type=str, default=None)
#     parser.add_argument("--res_w", type=int, default=1600)
#     parser.add_argument("--res_h", type=int, default=1200)
#     parser.add_argument("--no_show", action="store_true")

#     # camera
#     parser.add_argument("--cam_preset", type=str, default=None, choices=[None, "fig3_a", "fig3_b"])
#     parser.add_argument("--cam_az", type=float, default=210.0)
#     parser.add_argument("--cam_el", type=float, default=25.0)
#     parser.add_argument("--cam_dist", type=float, default=0.55)

#     parser.add_argument("--lookat_mode", type=str, default="scene", choices=["scene", "contact"])

#     args = parser.parse_args()

#     if args.device is None:
#         device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     else:
#         device = torch.device(args.device)
#     print(f"✅ Device: {device}")

#     # paths (与原脚本对齐)
#     script_dir = os.path.dirname(os.path.abspath(__file__))     # grasp_generation/
#     root_dir = os.path.abspath(os.path.join(script_dir, ".."))  # DexGraspNet-main/
#     exp_dir = os.path.join(root_dir, "data", "experiments", args.exp_name)

#     mjcf_path = os.path.join(script_dir, "mjcf", "o7_right", "o7_right_mjcf.xml")
#     mesh_dir = os.path.join(script_dir, "mjcf", "o7_right", "meshes")
#     contact_json = os.path.join(script_dir, "mjcf", "o7_right", "contact_points_o7.json")
#     penetr_json = os.path.join(script_dir, "mjcf", "o7_right", "penetration_points_o7.json")

#     # scan objects
#     available = scan_available_objects(exp_dir)
#     codes = sorted(available.keys())
#     if len(codes) == 0:
#         raise FileNotFoundError(f"No result npy found under: {exp_dir}")

#     # choose object
#     target = args.object_code
#     if target is None and args.obj_idx is not None:
#         target = codes[args.obj_idx]
#     if target is None:
#         target = codes[0]
#     if target not in available:
#         raise FileNotFoundError(f"Object {target} not found in exp: {exp_dir}")

#     results_npy = available[target]
#     print(f"🎯 object={target}")
#     print(f"✅ results npy: {results_npy}")

#     # load grasps (与你原脚本一致：np.load -> ndarray of dict)
#     data = np.load(results_npy, allow_pickle=True)
#     if len(data) == 0:
#         raise RuntimeError("Empty npy results.")

#     idx = max(0, min(args.idx, len(data) - 1))
#     grasp = data[idx]
#     qpos = grasp["qpos"]
#     scale = float(grasp.get("scale", 1.0))

#     print("-" * 30)
#     print(f"📊 当前显示抓取: 排序第 {idx} / 共 {len(data)-1} 种")
#     if "E_pen" in grasp:
#         print(f"   E_pen: {grasp['E_pen']:.6f} | E_fc: {grasp.get('E_fc', 0):.4f}")

#     # hand_pose（严格跟原脚本）
#     if "hand_pose" in grasp:
#         hand_pose = torch.from_numpy(grasp["hand_pose"]).float().unsqueeze(0).to(device)
#     else:
#         hand_pose = build_hand_pose_from_qpos(qpos).unsqueeze(0).to(device)

#     # object mesh（严格跟原脚本：coacd/decomposed.obj）
#     obj_mesh_path = os.path.join(root_dir, "data", "meshdata", target, "coacd", "decomposed.obj")
#     if not os.path.exists(obj_mesh_path):
#         raise FileNotFoundError(f"找不到物体 Mesh: {obj_mesh_path}")
#     obj_mesh = trimesh.load(obj_mesh_path, force="mesh", process=False)
#     obj_mesh.apply_scale(scale)

#     # hand model（严格跟原脚本）
#     hand_model = HandModel(mjcf_path, mesh_dir, contact_json, penetr_json,
#                            n_surface_points=2000, device=device)
#     hand_model.set_parameters(hand_pose, contact_point_indices=None)

#     hand_lite = HandModelMJCFLite(mjcf_path, mesh_dir, device=device)
#     hand_lite.set_parameters(hand_pose)
#     hand_mesh = hand_lite.get_trimesh_data(0)

#     # scene
#     scene = trimesh.Scene()

#     if args.show_hand:
#         hand_mesh.visual.face_colors = np.tile(
#             np.array([200, 200, 200, np.clip(args.hand_alpha, 0, 255)], np.uint8),
#             (len(hand_mesh.faces), 1)
#         )
#         scene.add_geometry(hand_mesh, geom_name="hand_mesh")

#     if args.show_object:
#         obj_mesh.visual.face_colors = np.tile(
#             np.array([150, 200, 255, np.clip(args.obj_alpha, 0, 255)], np.uint8),
#             (len(obj_mesh.faces), 1)
#         )
#         scene.add_geometry(obj_mesh, geom_name="object_mesh")

#     # contact points（严格跟原脚本）
#     cand_world_t = hand_model.get_contact_candidates()
#     cand_world = cand_world_t[0].detach().cpu().numpy()

#     contact_points = None
#     if cand_world.shape[0] > 0:
#         idx_sel = select_contact_indices_by_object_distance(
#             cand_world,
#             np.asarray(obj_mesh.vertices, np.float32),
#             args.n_contacts_vis,
#             device
#         )
#         hand_model.set_parameters(hand_pose, contact_point_indices=torch.from_numpy(idx_sel).unsqueeze(0).to(device))
#         cp_t = hand_model.contact_points
#         if cp_t is not None:
#             contact_points = cp_t[0].detach().cpu().numpy()

#     if args.show_contacts and contact_points is not None:
#         pc = make_pointcloud(contact_points, rgba=(255, 0, 0, 255))
#         scene.add_geometry(pc, geom_name="selected_contact_points")

#     # auto center（与原脚本一致）
#     if args.auto_center:
#         all_pts = []
#         if args.show_hand:
#             all_pts.append(np.asarray(hand_mesh.vertices, np.float32))
#         if args.show_object:
#             all_pts.append(np.asarray(obj_mesh.vertices, np.float32))
#         if len(all_pts) > 0:
#             C = np.concatenate(all_pts, axis=0).mean(axis=0)
#             for _, geom in scene.geometry.items():
#                 if hasattr(geom, "apply_translation"):
#                     geom.apply_translation(-C)

#     # ---------- NEW: set camera + export ----------
#     # lookat = scene bounds center
#     # bounds = scene.bounds
#     # lookat = (bounds[0] + bounds[1]) * 0.5
#     if args.lookat_mode == "contact" and contact_points is not None and len(contact_points) > 0:
#         lookat = contact_points.mean(axis=0)
#     else:
#         bounds = scene.bounds
#         lookat = (bounds[0] + bounds[1]) * 0.5

#     if args.cam_preset == "fig3_a":
#         cam_az, cam_el, cam_dist = 210.0, 15.0, 0.40
#     elif args.cam_preset == "fig3_b":
#         cam_az, cam_el, cam_dist = 210.0, 70.0, 0.60
#     else:
#         cam_az, cam_el, cam_dist = args.cam_az, args.cam_el, args.cam_dist

#     set_turntable_camera(scene, lookat, cam_dist, cam_az, cam_el)

#     do_export = (args.save_raw is not None) or (args.save_overlay is not None)
#     if do_export:
#         os.makedirs(args.save_dir, exist_ok=True)
#         res = (args.res_w, args.res_h)

#         if args.save_raw is not None:
#             out_raw = os.path.join(args.save_dir, args.save_raw)
#             save_scene_png(scene, out_raw, res)
#             print(f"✅ Saved raw: {out_raw}")

#         if args.save_overlay is not None:
#             if not (args.show_contacts and contact_points is not None):
#                 print("⚠️ Overlay requested but no contact points. Add --show_contacts.")
#             else:
#                 overlay_scene = trimesh.Scene()
#                 overlay_scene.background = [0, 0, 0, 0]  # transparent
#                 pc_ov = make_pointcloud(contact_points, rgba=(255, 0, 0, 220))
#                 overlay_scene.add_geometry(pc_ov, geom_name="contact_overlay")
#                 overlay_scene.camera_transform = scene.camera_transform.copy()

#                 out_ov = os.path.join(args.save_dir, args.save_overlay)
#                 save_scene_png(overlay_scene, out_ov, res)
#                 print(f"✅ Saved overlay: {out_ov}")

#     if not args.no_show:
#         print("🚀 正在弹出三维可视化窗口...")
#         scene.show()


# if __name__ == "__main__":
#     main()


















#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
visualize_o7_fig3.py

目标：
- Fig3(a)：交互调角度 -> 按 S 保存 raw+overlay（透明底红点），视角一致
- Fig3(b)：可直接非交互导出 raw+overlay（也支持交互）

关键改进：
- 红点不是“最近N个候选点”，而是：
    dist_to_object < contact_thr 的候选点（更接近真实接触/贴近区域）
  然后最多取 n_contacts_vis 个（按距离排序）

使用方式：
1) Fig3(a) 交互调角度 + 按 S 保存：
   python visualize_o7_fig3.py ... --interactive --save_prefix fig3_a

2) Fig3(b) 非交互一键导出：
   python visualize_o7_fig3.py ... --no_show --save_raw fig3_b_raw.png --save_overlay fig3_b_overlay.png

依赖：
- trimesh
- torch
- pyglet（交互按键保存需要；若无 pyglet 会提示安装）
"""

import os
import math
import argparse
import numpy as np
import torch
import trimesh

from utils.hand_model import HandModel
from utils.hand_model_lite import HandModelMJCFLite


# ------------------------- Offscreen save -------------------------

def save_scene_png(scene: trimesh.Scene, out_path: str, resolution):
    png = scene.save_image(resolution=resolution, visible=True)
    if png is None:
        raise RuntimeError(
            "scene.save_image returned None.\n"
            "通常是离屏渲染依赖缺失导致。\n"
            "先试：pip install 'pyglet<2'\n"
            "若仍失败，把报错贴我，我再给 EGL/OSMesa 方案。"
        )
    with open(out_path, "wb") as f:
        f.write(png)


# ------------------------- Camera (version-agnostic) -------------------------

def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-8:
        return v
    return v / n


def look_at_camera_transform(eye, target, up=np.array([0, 0, 1], dtype=np.float32)):
    """
    返回 camera_transform（camera->world）矩阵，兼容 trimesh.Scene.camera_transform。
    相机前向为 -Z（OpenGL 习惯）。
    """
    eye = np.asarray(eye, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    up = np.asarray(up, dtype=np.float32)

    forward = _normalize(target - eye)
    right = _normalize(np.cross(forward, up))
    true_up = np.cross(right, forward)

    R = np.stack([right, true_up, -forward], axis=1)  # columns are camera basis in world
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = R
    T[:3, 3] = eye
    return T


def apply_camera_roll(T_cam2world: np.ndarray, roll_deg: float) -> np.ndarray:
    if abs(roll_deg) < 1e-6:
        return T_cam2world
    r = math.radians(float(roll_deg))
    Rz = np.array([[ math.cos(r), -math.sin(r), 0],
                   [ math.sin(r),  math.cos(r), 0],
                   [ 0,            0,           1]], dtype=np.float32)
    T = T_cam2world.copy()
    T[:3, :3] = T[:3, :3] @ Rz
    return T


def set_turntable_camera(scene: trimesh.Scene, lookat: np.ndarray,
                         dist: float, az_deg: float, el_deg: float, roll_deg: float = 0.0):
    az = math.radians(float(az_deg))
    el = math.radians(float(el_deg))
    eye = np.array([
        lookat[0] + dist * math.cos(el) * math.cos(az),
        lookat[1] + dist * math.cos(el) * math.sin(az),
        lookat[2] + dist * math.sin(el),
    ], dtype=np.float32)
    T = look_at_camera_transform(eye, lookat, up=np.array([0, 0, 1], dtype=np.float32))
    T = apply_camera_roll(T, roll_deg)
    scene.camera_transform = T


# ------------------------- Geometry helpers -------------------------

def make_pointcloud(points_xyz: np.ndarray, rgba=(255, 0, 0, 220)):
    colors = np.tile(np.array(rgba, dtype=np.uint8), (points_xyz.shape[0], 1))
    return trimesh.points.PointCloud(points_xyz, colors=colors)


def scan_available_objects(exp_dir: str) -> dict:
    available = {}

    p_results = os.path.join(exp_dir, "results")
    if os.path.exists(p_results):
        for f in os.listdir(p_results):
            if f.endswith(".npy") and "filter_report" not in f:
                code = f.replace("_close.npy", "").replace(".npy", "")
                available[code] = os.path.join(p_results, f)

    runs_dir = os.path.join(exp_dir, "runs")
    if os.path.exists(runs_dir):
        ts_folders = sorted(os.listdir(runs_dir))
        for ts in ts_folders:
            rp = os.path.join(runs_dir, ts, "results")
            if not os.path.exists(rp):
                continue
            for f in os.listdir(rp):
                if f.endswith(".npy") and "filter_report" not in f:
                    code = f.replace("_close.npy", "").replace(".npy", "")
                    available[code] = os.path.join(rp, f)

    return available


def load_object_mesh(root_dir: str, object_code: str, scale: float):
    # ✅ 跟你原 visualize_o7_contacts 对齐：meshdata/<obj>/coacd/decomposed.obj
    obj_mesh_path = os.path.join(root_dir, "data", "meshdata", object_code, "coacd", "decomposed.obj")
    if not os.path.exists(obj_mesh_path):
        raise FileNotFoundError(f"找不到物体 Mesh: {obj_mesh_path}")
    obj_mesh = trimesh.load(obj_mesh_path, force="mesh", process=False)
    obj_mesh.apply_scale(float(scale))
    return obj_mesh


def compute_contact_points_by_threshold(cand_world: np.ndarray,
                                        obj_mesh: trimesh.Trimesh,
                                        thr: float,
                                        max_points: int):
    """
    用距离阈值筛选“真实贴近/接触”点，解决漂浮点问题。
    返回 contact_points (K,3)
    """
    prox = trimesh.proximity.ProximityQuery(obj_mesh)
    _, dist, _ = prox.on_surface(cand_world)  # dist: (N,)
    mask = dist < float(thr)
    pts = cand_world[mask]
    dsel = dist[mask]
    if pts.shape[0] == 0:
        return pts
    # 取最贴近的一部分（避免点过多）
    if pts.shape[0] > max_points:
        idx = np.argsort(dsel)[:max_points]
        pts = pts[idx]
    return pts


# ------------------------- Interactive viewer: press S to save -------------------------

def run_interactive_with_save(scene: trimesh.Scene,
                              contact_points: np.ndarray,
                              args,
                              lookat: np.ndarray):
    try:
        import pyglet
        from trimesh.viewer import SceneViewer
    except Exception as e:
        raise RuntimeError(
            "交互按键保存需要 pyglet + trimesh.viewer。\n"
            "请先安装：pip install 'pyglet<2'\n"
            f"Import error: {e}"
        )

    class Fig3Viewer(SceneViewer):
        def on_key_press(self, symbol, modifiers):
            # S: save raw + overlay with current camera
            if symbol == pyglet.window.key.S:
                os.makedirs(args.save_dir, exist_ok=True)
                res = (args.res_w, args.res_h)

                raw_path = os.path.join(args.save_dir, f"{args.save_prefix}_raw.png")
                save_scene_png(self.scene, raw_path, res)
                print(f"✅ Saved raw: {raw_path}")

                if contact_points is not None and len(contact_points) > 0:
                    ov_scene = trimesh.Scene()
                    ov_scene.background = [0, 0, 0, 0]
                    pc = make_pointcloud(contact_points, rgba=(255, 0, 0, 220))
                    ov_scene.add_geometry(pc, geom_name="overlay")
                    ov_scene.camera_transform = self.scene.camera_transform.copy()

                    ov_path = os.path.join(args.save_dir, f"{args.save_prefix}_overlay.png")
                    save_scene_png(ov_scene, ov_path, res)
                    print(f"✅ Saved overlay: {ov_path}")
                else:
                    print("⚠️ No contact points for overlay.")

                return

            return super().on_key_press(symbol, modifiers)

    # 打开交互窗口（你手动转到满意角度后按 S 保存）
    Fig3Viewer(scene)
    pyglet.app.run()


# ------------------------- main -------------------------

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--exp_name", type=str, required=True)
    parser.add_argument("--object_code", type=str, required=True)
    parser.add_argument("--idx", type=int, required=True)

    parser.add_argument("--device", type=str, default=None)

    # rendering toggles
    parser.add_argument("--show_contacts", action="store_true")
    parser.add_argument("--n_contacts_vis", type=int, default=1024)
    parser.add_argument("--contact_thr", type=float, default=0.003, help="contact distance threshold (m)")

    parser.add_argument("--hand_alpha", type=int, default=200)
    parser.add_argument("--obj_alpha", type=int, default=180)

    # export controls
    parser.add_argument("--save_dir", type=str, default="fig3")
    parser.add_argument("--save_raw", type=str, default=None)
    parser.add_argument("--save_overlay", type=str, default=None)
    parser.add_argument("--save_prefix", type=str, default="fig3_a", help="interactive save prefix")
    parser.add_argument("--res_w", type=int, default=1600)
    parser.add_argument("--res_h", type=int, default=1200)

    parser.add_argument("--no_show", action="store_true", help="offscreen export only, no interactive window")
    parser.add_argument("--interactive", action="store_true", help="open interactive viewer, press S to save")

    # camera params
    parser.add_argument("--cam_preset", type=str, default=None, choices=[None, "fig3_a", "fig3_b"])
    parser.add_argument("--cam_az", type=float, default=220.0)
    parser.add_argument("--cam_el", type=float, default=65.0)
    parser.add_argument("--cam_dist", type=float, default=0.35)
    parser.add_argument("--cam_roll", type=float, default=0.0)

    args = parser.parse_args()

    if args.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"✅ Device: {device}")

    # paths
    script_dir = os.path.dirname(os.path.abspath(__file__))     # grasp_generation/
    root_dir = os.path.abspath(os.path.join(script_dir, ".."))  # DexGraspNet-main/
    exp_dir = os.path.join(root_dir, "data", "experiments", args.exp_name)

    mjcf_path = os.path.join(script_dir, "mjcf", "o7_right", "o7_right_mjcf.xml")
    mesh_dir = os.path.join(script_dir, "mjcf", "o7_right", "meshes")
    contact_json = os.path.join(script_dir, "mjcf", "o7_right", "contact_points_o7.json")
    penetr_json = os.path.join(script_dir, "mjcf", "o7_right", "penetration_points_o7.json")

    # find result npy
    available = scan_available_objects(exp_dir)
    if args.object_code not in available:
        raise FileNotFoundError(f"Object not found in exp: {args.object_code}")
    results_npy = available[args.object_code]
    print(f"🎯 object={args.object_code}")
    print(f"✅ results npy: {results_npy}")

    # load results (与你原脚本一致：np array of dict)
    data = np.load(results_npy, allow_pickle=True)
    if len(data) == 0:
        raise RuntimeError("Empty results npy.")
    idx = max(0, min(args.idx, len(data) - 1))
    grasp = data[idx]
    print("-" * 30)
    print(f"📊 当前显示抓取: 排序第 {idx} / 共 {len(data)-1} 种")
    if "E_pen" in grasp:
        print(f"   E_pen: {grasp['E_pen']:.6f} | E_fc: {grasp.get('E_fc', 0):.4f}")

    qpos = grasp["qpos"]
    scale = float(grasp.get("scale", 1.0))

    # build hand_pose（严格跟原脚本）
    if "hand_pose" in grasp:
        hand_pose = torch.from_numpy(grasp["hand_pose"]).float().unsqueeze(0).to(device)
    else:
        # 你原代码怎么 build 就怎么 build：这里复用 hand_model 内部一致性最强的方法是直接用 qpos tensor
        q = np.asarray(qpos, dtype=np.float32)
        hand_pose = torch.from_numpy(q).float().unsqueeze(0).to(device)

    # load object mesh
    obj_mesh = load_object_mesh(root_dir, args.object_code, scale)

    # hand models（与你原脚本一致）
    hand_model = HandModel(mjcf_path, mesh_dir, contact_json, penetr_json,
                           n_surface_points=2000, device=device)
    hand_model.set_parameters(hand_pose, contact_point_indices=None)

    hand_lite = HandModelMJCFLite(mjcf_path, mesh_dir, device=device)
    hand_lite.set_parameters(hand_pose)
    hand_mesh = hand_lite.get_trimesh_data(0)

    # style alpha
    hand_mesh.visual.face_colors = np.tile(
        np.array([200, 200, 200, np.clip(args.hand_alpha, 0, 255)], np.uint8),
        (len(hand_mesh.faces), 1)
    )
    obj_mesh.visual.face_colors = np.tile(
        np.array([150, 200, 255, np.clip(args.obj_alpha, 0, 255)], np.uint8),
        (len(obj_mesh.faces), 1)
    )

    # scene
    scene = trimesh.Scene()
    scene.add_geometry(hand_mesh, geom_name="hand_mesh")
    scene.add_geometry(obj_mesh, geom_name="object_mesh")

    # candidates -> contact_points (thresholded)
    contact_points = None
    cand_world_t = hand_model.get_contact_candidates()  # (B,N,3)
    cand_world = cand_world_t[0].detach().cpu().numpy()  # (N,3)

    contact_points = compute_contact_points_by_threshold(
        cand_world=cand_world,
        obj_mesh=obj_mesh,
        thr=args.contact_thr,
        max_points=args.n_contacts_vis
    )

    if args.show_contacts and contact_points is not None and len(contact_points) > 0:
        pc = make_pointcloud(contact_points, rgba=(255, 0, 0, 255))
        scene.add_geometry(pc, geom_name="contact_points")

    # camera preset
    if args.cam_preset == "fig3_a":
        # 特写：更低的 el + 更近的 dist（你在交互里会再调）
        cam_az, cam_el, cam_dist = 240.0, 12.0, 0.25
    elif args.cam_preset == "fig3_b":
        # 俯视：你现在的 b 已经不错
        cam_az, cam_el, cam_dist = 220.0, 65.0, 0.35
    else:
        cam_az, cam_el, cam_dist = args.cam_az, args.cam_el, args.cam_dist

    # lookat 用 scene bounds center（交互模式下你手动调，按S保存即可）
    bounds = scene.bounds
    lookat = (bounds[0] + bounds[1]) * 0.5
    set_turntable_camera(scene, lookat, cam_dist, cam_az, cam_el, roll_deg=args.cam_roll)

    # ========== MODE 1: interactive ==========
    if args.interactive:
        print("🎮 Interactive mode: adjust view, press 'S' to save raw+overlay.")
        run_interactive_with_save(scene, contact_points, args, lookat)
        return

    # ========== MODE 2: offscreen export ==========
    do_export = (args.save_raw is not None) or (args.save_overlay is not None)
    if do_export:
        os.makedirs(args.save_dir, exist_ok=True)
        res = (args.res_w, args.res_h)

        if args.save_raw is not None:
            out_raw = os.path.join(args.save_dir, args.save_raw)
            save_scene_png(scene, out_raw, res)
            print(f"✅ Saved raw: {out_raw}")

        if args.save_overlay is not None:
            if contact_points is None or len(contact_points) == 0:
                print("⚠️ Overlay requested but no contact points after thresholding.")
            else:
                overlay_scene = trimesh.Scene()
                overlay_scene.background = [0, 0, 0, 0]
                pc_ov = make_pointcloud(contact_points, rgba=(255, 0, 0, 220))
                overlay_scene.add_geometry(pc_ov, geom_name="overlay_points")
                overlay_scene.camera_transform = scene.camera_transform.copy()

                out_ov = os.path.join(args.save_dir, args.save_overlay)
                save_scene_png(overlay_scene, out_ov, res)
                print(f"✅ Saved overlay: {out_ov}")

    if not args.no_show:
        scene.show()


if __name__ == "__main__":
    main()
