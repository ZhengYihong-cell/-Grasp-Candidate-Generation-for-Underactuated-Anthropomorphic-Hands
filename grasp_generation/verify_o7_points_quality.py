# import os
# import json
# import argparse
# import numpy as np
# import trimesh
# import xml.etree.ElementTree as ET
# from scipy.spatial.transform import Rotation as R

# def find_mesh_path(xml_path_raw, search_roots):
#     filename = os.path.basename(xml_path_raw)
#     candidates = [filename, filename.replace(".STL", ".stl"), filename.replace(".stl", ".STL")]
#     for root in search_roots:
#         if not os.path.exists(root): continue
#         for f in candidates:
#             full_path = os.path.join(root, f)
#             if os.path.exists(full_path): return full_path
#     return None

# def get_transform(node):
#     pos = np.fromstring(node.get("pos", "0 0 0"), sep=' ')
#     mat_rot = np.eye(3)
#     if node.get("quat"):
#         q = np.fromstring(node.get("quat"), sep=' ')
#         mat_rot = R.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
#     elif node.get("euler"):
#         e = np.fromstring(node.get("euler"), sep=' ')
#         mat_rot = R.from_euler('xyz', e, degrees=False).as_matrix()
#     m = np.eye(4); m[:3, :3] = mat_rot; m[:3, 3] = pos
#     return m

# def build_kinematics(body, mesh_assets, mesh_search_dirs, parent_tf=np.eye(4), results=None):
#     if results is None: results = {}
#     body_name = body.get("name")
#     body_global_tf = parent_tf @ get_transform(body)
#     visual_meshes = []
#     for geom in body.findall("geom"):
#         if geom.get("class") == "collision": continue
#         mesh_name = geom.get("mesh")
#         if not mesh_name: continue
#         mesh_file = mesh_assets.get(mesh_name)
#         if mesh_file:
#             real_path = find_mesh_path(mesh_file, mesh_search_dirs)
#             if real_path:
#                 mesh_global_tf = body_global_tf @ get_transform(geom)
#                 visual_meshes.append({"path": real_path, "tf": mesh_global_tf})
#     if body_name:
#         results[body_name] = {"body_tf": body_global_tf, "meshes": visual_meshes}
#     for child in body.findall("body"):
#         build_kinematics(child, mesh_assets, mesh_search_dirs, body_global_tf, results)
#     return results

# def draw_arrow(scene, origin, vector, color, radius=0.0015, length=0.04):
#     vec_norm = np.linalg.norm(vector)
#     if vec_norm < 1e-6: return
#     vector = vector / vec_norm * length
#     z_axis = np.array([0, 0, 1])
#     axis = np.cross(z_axis, vector)
#     angle = np.arccos(np.clip(np.dot(z_axis, vector) / np.linalg.norm(vector), -1.0, 1.0))
#     cyl = trimesh.creation.cylinder(radius=radius, height=length*0.8)
#     cyl.apply_translation([0,0, length*0.4])
#     cone = trimesh.creation.cone(radius=radius*2.2, height=length*0.2)
#     cone.apply_translation([0,0, length*0.9])
#     arrow = trimesh.util.concatenate([cyl, cone])
#     if np.linalg.norm(axis) > 1e-6:
#         R_mat = trimesh.transformations.rotation_matrix(angle, axis)
#         arrow.apply_transform(R_mat)
#     elif np.dot(z_axis, vector) < 0:
#         arrow.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1,0,0]))
#     arrow.apply_translation(origin)
#     arrow.visual.face_colors = color
#     scene.add_geometry(arrow)

# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--mjcf", default="mjcf/o7_right/o7_right_mjcf.xml")
#     parser.add_argument("--contact", default="mjcf/o7_right/contact_points_o7.json")
#     parser.add_argument("--penetration", default="mjcf/o7_right/penetration_points_o7.json")
#     parser.add_argument("--debug_frames", default="mjcf/o7_right/debug_frames_o7.json")
#     # 点稍微小一点，因为现在数量多了
#     parser.add_argument("--radius_contact", type=float, default=0.0015) 
#     parser.add_argument("--radius_pen", type=float, default=0.0025)
#     args = parser.parse_args()

#     if not os.path.exists(args.mjcf): return
#     tree = ET.parse(args.mjcf); root = tree.getroot()
#     xml_dir = os.path.dirname(os.path.abspath(args.mjcf))
#     mesh_assets = {a.get("name"): a.get("file") for a in root.findall(".//asset/mesh")}
#     search_dirs = [os.path.join(xml_dir, "meshes"), xml_dir]
#     wb = root.find("worldbody") or root.find("body")
#     bodies = {}
#     for b in wb.findall("body"):
#         build_kinematics(b, mesh_assets, search_dirs, np.eye(4), bodies)

#     def load_json(p): return json.load(open(p)) if os.path.exists(p) else {}
#     c_data = load_json(args.contact)
#     p_data = load_json(args.penetration)
#     f_data = load_json(args.debug_frames)

#     scene = trimesh.Scene()
    
#     for name, data in bodies.items():
#         for mesh_info in data["meshes"]:
#             try:
#                 m = trimesh.load(mesh_info["path"])
#                 if np.max(m.extents) > 0.5: m.apply_transform(np.diag([0.001, 0.001, 0.001, 1]))
#                 m.apply_transform(mesh_info["tf"])
#                 m.visual.face_colors = [200, 200, 200, 180] 
#                 scene.add_geometry(m, geom_name=name)
#             except: pass

#         body_tf = data["body_tf"]
#         def get_pts(db):
#             for k in [name, f"{name}_child", name.replace("_child",""), f"robot0:{name}"]:
#                 if k in db: return np.array(db[k])
#             return np.array([])

#         pts_c = get_pts(c_data)
#         if pts_c.size > 0:
#             pts_g = (body_tf @ np.hstack([pts_c, np.ones((len(pts_c), 1))]).T).T[:, :3]
#             base = trimesh.creation.icosphere(subdivisions=1, radius=args.radius_contact)
#             base.visual.face_colors = [0, 255, 0, 255]
#             for p in pts_g:
#                 s = base.copy(); s.apply_translation(p); scene.add_geometry(s)

#         pts_p = get_pts(p_data)
#         if pts_p.size > 0:
#             pts_g = (body_tf @ np.hstack([pts_p, np.ones((len(pts_p), 1))]).T).T[:, :3]
#             base = trimesh.creation.icosphere(subdivisions=1, radius=args.radius_pen)
#             base.visual.face_colors = [255, 0, 0, 255]
#             for p in pts_g:
#                 s = base.copy(); s.apply_translation(p); scene.add_geometry(s)

#     if f_data:
#         for frame_name, frame_data in f_data.items():
#             origin = np.array(frame_data["origin"])
#             x = np.array(frame_data["x"]); y = np.array(frame_data["y"]); z = np.array(frame_data["z"])
#             draw_arrow(scene, origin, x, [255, 0, 0, 255], length=0.05)
#             draw_arrow(scene, origin, y, [0, 255, 0, 255], length=0.05)
#             draw_arrow(scene, origin, z, [0, 0, 255, 255], length=0.05)

#     scene.show()

# if __name__ == "__main__":
#     main()





import os
import json
import argparse
import numpy as np
import torch
import trimesh as tm
import xml.etree.ElementTree as ET
from scipy.spatial.transform import Rotation as R


# =========================================================
# 0. Utility
# =========================================================

def normalize_vec(v):
    v = np.array(v, dtype=np.float32)
    n = np.linalg.norm(v)
    if n < 1e-8:
        return np.array([0, 0, 1], dtype=np.float32)
    return v / n


def build_ortho_frame(origin, target_z_vec, hint_y_vec):
    z_axis = normalize_vec(target_z_vec)
    x_axis = np.cross(hint_y_vec, z_axis)
    if np.linalg.norm(x_axis) < 0.01:
        x_axis = np.array([1, 0, 0], dtype=np.float32)
    x_axis = normalize_vec(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    y_axis = normalize_vec(y_axis)
    return {
        "origin": np.array(origin, dtype=np.float32),
        "x": x_axis.astype(np.float32),
        "y": y_axis.astype(np.float32),
        "z": z_axis.astype(np.float32),
    }


def load_and_scale_mesh(mesh_path):
    mesh = tm.load(mesh_path, process=False)
    if np.max(mesh.extents) > 0.5:
        mesh.apply_transform(np.diag([0.001, 0.001, 0.001, 1]))
    return mesh


def get_transform(node):
    pos = np.fromstring(node.get("pos", "0 0 0"), sep=' ')
    mat_rot = np.eye(3)

    if node.get("quat"):
        q = np.fromstring(node.get("quat"), sep=' ')
        mat_rot = R.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    elif node.get("euler"):
        e = np.fromstring(node.get("euler"), sep=' ')
        mat_rot = R.from_euler('xyz', e, degrees=False).as_matrix()

    m = np.eye(4)
    m[:3, :3] = mat_rot
    m[:3, 3] = pos
    return m


def find_mesh_path(xml_path_raw, search_roots):
    filename = os.path.basename(xml_path_raw)
    candidates = [
        filename,
        filename.replace(".STL", ".stl"),
        filename.replace(".stl", ".STL"),
    ]
    for root in search_roots:
        if not os.path.exists(root):
            continue
        for f in candidates:
            full_path = os.path.join(root, f)
            if os.path.exists(full_path):
                return full_path
    return None


def build_kinematics(body, mesh_assets, mesh_search_dirs, parent_tf=np.eye(4), results=None):
    if results is None:
        results = {}

    body_name = body.get("name")
    body_global_tf = parent_tf @ get_transform(body)

    visual_meshes = []
    for geom in body.findall("geom"):
        if geom.get("class") == "collision":
            continue
        mesh_name = geom.get("mesh")
        if not mesh_name:
            continue
        mesh_file = mesh_assets.get(mesh_name)
        if mesh_file:
            real_path = find_mesh_path(mesh_file, mesh_search_dirs)
            if real_path:
                mesh_global_tf = body_global_tf @ get_transform(geom)
                visual_meshes.append({
                    "path": real_path,
                    "tf": mesh_global_tf
                })

    if body_name:
        results[body_name] = {
            "body_tf": body_global_tf,
            "meshes": visual_meshes
        }

    for child in body.findall("body"):
        build_kinematics(child, mesh_assets, mesh_search_dirs, body_global_tf, results)

    return results


def draw_arrow(scene, origin, vector, color, radius=0.0012, length=0.035):
    vec_norm = np.linalg.norm(vector)
    if vec_norm < 1e-8:
        return

    direction = vector / vec_norm * length
    z_axis = np.array([0.0, 0.0, 1.0])

    cyl = tm.creation.cylinder(radius=radius, height=length * 0.78, sections=16)
    cyl.apply_translation([0, 0, length * 0.39])

    cone = tm.creation.cone(radius=radius * 2.2, height=length * 0.22, sections=16)
    cone.apply_translation([0, 0, length * 0.89])

    arrow = tm.util.concatenate([cyl, cone])

    axis = np.cross(z_axis, direction)
    axis_norm = np.linalg.norm(axis)
    dot_val = np.dot(z_axis, direction) / np.linalg.norm(direction)
    angle = np.arccos(np.clip(dot_val, -1.0, 1.0))

    if axis_norm > 1e-8:
        rot = tm.transformations.rotation_matrix(angle, axis / axis_norm)
        arrow.apply_transform(rot)
    elif dot_val < 0:
        arrow.apply_transform(tm.transformations.rotation_matrix(np.pi, [1, 0, 0]))

    arrow.apply_translation(origin)
    arrow.visual.face_colors = color
    scene.add_geometry(arrow)


def add_points(scene, points, radius, color):
    if len(points) == 0:
        return
    base = tm.creation.icosphere(subdivisions=1, radius=radius)
    base.visual.face_colors = color
    for p in points:
        s = base.copy()
        s.apply_translation(p)
        scene.add_geometry(s)


def subsample_points(points, stride=1, max_points=None):
    if len(points) == 0:
        return points
    pts = points[::max(stride, 1)]
    if max_points is not None and len(pts) > max_points:
        idx = np.linspace(0, len(pts) - 1, max_points).astype(int)
        pts = pts[idx]
    return pts


def set_camera_view(scene, mode="front"):
    if mode == "front":
        camera_tf = np.array([
            [1, 0, 0, 0.0],
            [0, 1, 0, -0.24],
            [0, 0, 1, 0.10],
            [0, 0, 0, 1.0]
        ])
    elif mode == "side":
        camera_tf = np.array([
            [0, 1, 0, 0.20],
            [0, 0, 1, -0.20],
            [1, 0, 0, 0.05],
            [0, 0, 0, 1.0]
        ])
    elif mode == "iso":
        camera_tf = np.array([
            [0.82, 0.45, 0.34, 0.18],
            [-0.56, 0.71, 0.42, -0.16],
            [-0.08, -0.54, 0.83, 0.12],
            [0, 0, 0, 1]
        ])
    else:
        raise ValueError(f"Unknown mode: {mode}")
    scene.camera_transform = camera_tf


def transform_to_root(hand, link_name, pts_local_np):
    pts_local_np = np.array(pts_local_np, dtype=np.float32)
    if pts_local_np.ndim == 1:
        pts_local_np = pts_local_np.reshape(1, 3)
    pts_tensor = torch.tensor(pts_local_np, device=hand.device, dtype=torch.float32).unsqueeze(0)
    pts_root = hand.current_status[link_name].transform_points(pts_tensor)
    return pts_root.cpu().numpy()[0]


def build_neutral_pose(hand, device):
    pose = np.zeros(3 + 6 + hand.n_dofs, dtype=np.float32)
    pose[3] = 1.0
    pose[7] = 1.0
    return torch.from_numpy(pose).to(device).unsqueeze(0)


# =========================================================
# 1. Rebuild frames using your V42 logic
# =========================================================

def rebuild_frames_from_v42_logic(hand, penetration_dict):
    frames = {}

    def root_pt(link_name):
        return transform_to_root(hand, link_name, penetration_dict[link_name][0])[0]

    base_p = transform_to_root(hand, "hand_base_link", [0, 0, 0])[0]
    idx_mcp = root_pt("index_proximal_child")
    mid_mcp = root_pt("middle_proximal_child")
    rng_mcp = root_pt("ring_proximal_child")
    pky_mcp = root_pt("pinky_proximal_child")
    th_mcp = root_pt("thumb_proximal_child")

    idx_mid = root_pt("index_middle_child")
    mid_mid = root_pt("middle_middle_child")
    rng_mid = root_pt("ring_middle_child")
    pky_mid = root_pt("pinky_middle_child")
    th_dst = root_pt("thumb_distal_child")

    vec_across = normalize_vec(idx_mcp - pky_mcp)
    vec_up = normalize_vec(mid_mcp - base_p)

    vec_y_hint = normalize_vec(idx_mcp - pky_mcp)
    vec_z_hint = normalize_vec(mid_mcp - base_p)

    frames["base"] = build_ortho_frame(base_p, vec_z_hint, vec_y_hint)
    frames["index"] = build_ortho_frame(idx_mcp, idx_mid - idx_mcp, vec_y_hint)
    frames["middle"] = build_ortho_frame(mid_mcp, mid_mid - mid_mcp, vec_y_hint)
    frames["ring"] = build_ortho_frame(rng_mcp, rng_mid - rng_mcp, vec_y_hint)
    frames["pinky"] = build_ortho_frame(pky_mcp, pky_mid - pky_mcp, vec_y_hint)

    th_z = normalize_vec(th_dst - th_mcp)
    th_x_hint = normalize_vec(idx_mcp - th_mcp)
    th_y = normalize_vec(np.cross(th_z, th_x_hint))
    th_x = np.cross(th_y, th_z)
    th_x = normalize_vec(th_x)

    frames["thumb"] = {
        "origin": th_mcp.astype(np.float32),
        "x": th_x.astype(np.float32),
        "y": th_y.astype(np.float32),
        "z": th_z.astype(np.float32)
    }

    return frames


# =========================================================
# 2. Per-frame style
# =========================================================

def get_frame_style(key, args, mode):
    # 论文版主次控制：
    # base 更短更细；四指略短；拇指保留稍长
    length = args.arrow_length
    radius = args.arrow_radius

    if key == "base":
        length = args.arrow_length * 0.72
        radius = args.arrow_radius * 0.90
    elif key in ["index", "middle", "ring", "pinky"]:
        length = args.arrow_length * 0.86
        radius = args.arrow_radius * 0.95
    elif key == "thumb":
        length = args.arrow_length * 0.96
        radius = args.arrow_radius

    # 右侧代表图里，如果保留 base，可进一步弱化
    if mode in ["side_rep_softbase", "front_rep_softbase"] and key == "base":
        length = args.arrow_length * 0.58
        radius = args.arrow_radius * 0.78

    return length, radius


# =========================================================
# 3. Main
# =========================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mjcf", default="mjcf/o7_right/o7_right_mjcf.xml")
    parser.add_argument("--mesh_dir", default="mjcf/o7_right/meshes")
    parser.add_argument("--contact", default="mjcf/o7_right/contact_points_o7.json")
    parser.add_argument("--penetration", default="mjcf/o7_right/penetration_points_o7.json")

    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--mode",
        default="front_all",
        choices=[
            "front_all",          # 四指+拇指+base
            "front_rep",          # index+thumb+base
            "front_rep_softbase", # index+thumb+弱化base
            "side_rep",           # index+thumb
            "side_rep_softbase",  # index+thumb+弱化base
            "iso_rep"             # index+thumb+base
        ]
    )

    parser.add_argument("--mesh_alpha", type=int, default=102)
    parser.add_argument("--radius_contact", type=float, default=0.00142)
    parser.add_argument("--radius_pen", type=float, default=0.00165)
    parser.add_argument("--arrow_length", type=float, default=0.036)
    parser.add_argument("--arrow_radius", type=float, default=0.00118)

    parser.add_argument("--contact_stride", type=int, default=1)
    parser.add_argument("--penetration_stride", type=int, default=4)
    parser.add_argument("--max_contact_per_link", type=int, default=48)
    parser.add_argument("--max_pen_per_link", type=int, default=6)

    args = parser.parse_args()

    root = ET.parse(args.mjcf).getroot()
    xml_dir = os.path.dirname(os.path.abspath(args.mjcf))
    mesh_assets = {a.get("name"): a.get("file") for a in root.findall(".//asset/mesh")}
    search_dirs = [args.mesh_dir, os.path.join(xml_dir, "meshes"), xml_dir]

    wb = root.find("worldbody") or root.find("body")
    bodies = {}
    for b in wb.findall("body"):
        build_kinematics(b, mesh_assets, search_dirs, np.eye(4), bodies)

    with open(args.contact, "r") as f:
        c_data = json.load(f)
    with open(args.penetration, "r") as f:
        p_data = json.load(f)

    from utils.hand_model import HandModel
    device = torch.device(args.device)
    hand = HandModel(args.mjcf, args.mesh_dir, None, None, 0, str(device))
    hand.set_parameters(build_neutral_pose(hand, device))

    frames = rebuild_frames_from_v42_logic(hand, p_data)

    scene = tm.Scene()

    mesh_color = [205, 205, 205, args.mesh_alpha]
    contact_color = [0, 210, 0, 255]
    penetration_color = [255, 170, 0, 255]
    x_color = [255, 0, 0, 255]
    y_color = [0, 185, 0, 255]
    z_color = [0, 90, 255, 255]

    # ------------------ Mesh ------------------
    for name, data in bodies.items():
        for mesh_info in data["meshes"]:
            try:
                m = tm.load(mesh_info["path"])
                if np.max(m.extents) > 0.5:
                    m.apply_transform(np.diag([0.001, 0.001, 0.001, 1]))
                m.apply_transform(mesh_info["tf"])
                m.visual.face_colors = mesh_color
                scene.add_geometry(m, geom_name=name)
            except Exception as e:
                print(f"[WARN] Failed to load mesh {name}: {e}")

    def get_pts(db, name):
        for k in [name, f"{name}_child", name.replace("_child", ""), f"robot0:{name}"]:
            if k in db:
                return np.array(db[k], dtype=np.float32)
        return np.empty((0, 3), dtype=np.float32)

    # ------------------ Points ------------------
    for name, data in bodies.items():
        body_tf = data["body_tf"]

        pts_c = get_pts(c_data, name)
        if pts_c.size > 0:
            pts_c = subsample_points(
                pts_c,
                stride=args.contact_stride,
                max_points=args.max_contact_per_link
            )
            pts_g = (body_tf @ np.hstack([pts_c, np.ones((len(pts_c), 1))]).T).T[:, :3]
            add_points(scene, pts_g, args.radius_contact, contact_color)

        pts_p = get_pts(p_data, name)
        if pts_p.size > 0:
            pts_p = subsample_points(
                pts_p,
                stride=args.penetration_stride,
                max_points=args.max_pen_per_link
            )
            pts_g = (body_tf @ np.hstack([pts_p, np.ones((len(pts_p), 1))]).T).T[:, :3]
            add_points(scene, pts_g, args.radius_pen, penetration_color)

    # ------------------ Which frames to show ------------------
    if args.mode == "front_all":
        show_keys = ["base", "index", "middle", "ring", "pinky", "thumb"]
        cam = "front"
    elif args.mode == "front_rep":
        show_keys = ["base", "index", "thumb"]
        cam = "front"
    elif args.mode == "front_rep_softbase":
        show_keys = ["base", "index", "thumb"]
        cam = "front"
    elif args.mode == "side_rep":
        show_keys = ["index", "thumb"]
        cam = "side"
    elif args.mode == "side_rep_softbase":
        show_keys = ["base", "index", "thumb"]
        cam = "side"
    elif args.mode == "iso_rep":
        show_keys = ["base", "index", "thumb"]
        cam = "iso"
    else:
        raise ValueError(args.mode)

    # ------------------ Draw frames ------------------
    for key in show_keys:
        fr = frames[key]
        frame_len, frame_rad = get_frame_style(key, args, args.mode)

        draw_arrow(scene, fr["origin"], fr["x"], x_color,
                   radius=frame_rad, length=frame_len)
        draw_arrow(scene, fr["origin"], fr["y"], y_color,
                   radius=frame_rad, length=frame_len)
        draw_arrow(scene, fr["origin"], fr["z"], z_color,
                   radius=frame_rad, length=frame_len)

    set_camera_view(scene, cam)
    scene.show(smooth=False, line_settings={"point_size": 6})


if __name__ == "__main__":
    main()