# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-

# """
# generate_o7_final_v29.py

# 【V29 手掌碰撞剔除版】
# 1. 新增过滤器: filter_points_in_palm
#    - 计算候选点相对于 hand_base_link 的 SDF。
#    - 剔除所有在手掌内部或距离手掌表面 < 1mm 的点。
# 2. 新增过滤器: filter_proximal_behind_joint
#    - 对于 Proximal (指根)，强制剔除 Z < 0.005 (5mm) 的点。
#    - 防止取到关节转轴深处的点。
# 3. 保持 V28 的精确吸附 (SDF Snap) 和 窄扇区过滤。
# """

# import os
# import json
# import argparse
# import numpy as np
# import torch
# import trimesh as tm
# from torchsdf import compute_sdf

# # ========================= 0. 配置 =========================

# def get_point_counts(link_name):
#     ln = link_name.lower()
#     if "hand_base" in ln or "metacarpals_base" in ln: return 0, 0
#     if "distal" in ln: return 24, 1
#     if "middle" in ln: return 16, 1
#     if "proximal" in ln: return 12, 1
#     if "thumb_metacarpals" in ln: return 10, 1
#     return 0, 0

# LINK_TO_MCP_MAP = {
#     "index": "index_proximal_child",
#     "middle": "middle_proximal_child",
#     "ring": "ring_proximal_child",
#     "pinky": "pinky_proximal_child",
#     "thumb": "thumb"
# }

# KINEMATIC_CHAIN = {
#     "index_proximal_child": "index_middle_child", "index_middle_child": "index_distal_child",
#     "middle_proximal_child": "middle_middle_child", "middle_middle_child": "middle_distal_child",
#     "ring_proximal_child": "ring_middle_child", "ring_middle_child": "ring_distal_child",
#     "pinky_proximal_child": "pinky_middle_child", "pinky_middle_child": "pinky_distal_child",
#     "thumb_metacarpals_child": "thumb_proximal_child", "thumb_proximal_child": "thumb_distal_child",
# }

# # ========================= 1. 工具函数 =========================

# def normalize(v):
#     norm = np.linalg.norm(v, axis=1, keepdims=True)
#     return v / np.maximum(norm, 1e-12)

# def normalize_vec(v):
#     norm = np.linalg.norm(v)
#     if norm < 1e-6: return np.array([0,0,1], dtype=np.float32)
#     return v / norm

# def build_ortho_frame(origin, target_z_vec, hint_y_vec):
#     z_axis = normalize_vec(target_z_vec)
#     x_axis = np.cross(hint_y_vec, z_axis) 
#     if np.linalg.norm(x_axis) < 0.01: x_axis = np.array([1, 0, 0], dtype=np.float32)
#     x_axis = normalize_vec(x_axis)
#     y_axis = np.cross(z_axis, x_axis) 
#     y_axis = normalize_vec(y_axis)
#     return {"origin": origin, "x": x_axis, "y": y_axis, "z": z_axis}

# def fps(points, k, seed=0):
#     if len(points) <= k: return points
#     rng = np.random.RandomState(seed)
#     chosen = [rng.randint(len(points))]
#     dist2 = np.sum((points - points[chosen[0]])**2, axis=1)
#     for _ in range(1, k):
#         idx = np.argmax(dist2)
#         chosen.append(idx)
#         dist2 = np.minimum(dist2, np.sum((points - points[idx])**2, axis=1))
#     return points[chosen]

# def transform_to_root(hand, link_name, pts_local_np):
#     pts_local_np = np.array(pts_local_np, dtype=np.float32)
#     if pts_local_np.ndim == 1: pts_local_np = pts_local_np.reshape(1, 3)
#     pts_tensor = torch.tensor(pts_local_np, device=hand.device, dtype=torch.float32).unsqueeze(0)
#     pts_root = hand.current_status[link_name].transform_points(pts_tensor)
#     return pts_root.cpu().numpy()[0]

# def build_neutral_pose(hand, device):
#     pose = np.zeros(3+6+hand.n_dofs, dtype=np.float32)
#     pose[3] = 1; pose[7] = 1 
#     return torch.from_numpy(pose).to(device).unsqueeze(0)

# def compute_sdf_val(hand, link, pts):
#     x = torch.tensor(pts, dtype=torch.float32, device=hand.device)
#     with torch.no_grad():
#         dq, ds, _, _ = compute_sdf(x, hand.mesh[link]["face_verts"])
#         unsigned = torch.sqrt(dq + 1e-8)
#         signed = unsigned * (-ds) # Inside > 0
#     return signed.cpu().numpy()

# # ========================= 2. 红点生成 =========================

# def gen_penetration(mesh):
#     centroid = mesh.vertices.mean(0)
#     origin = np.array([0, 0, 0], dtype=np.float32)
#     target = centroid * 0.75 + origin * 0.25 
#     return target.reshape(1, 3)

# # ========================= 3. 绿点生成 (V29 过滤增强) =========================

# def snap_points_to_surface(hand, link_name, points_world, normals_world, target_dist=0.0005):
#     """
#     吸附到距离自身表面 target_dist 处
#     """
#     if len(points_world) == 0: return points_world
#     inv_tf = hand.current_status[link_name].inverse()
#     pts_tensor = torch.tensor(points_world, device=hand.device, dtype=torch.float32).unsqueeze(0)
#     pts_local = inv_tf.transform_points(pts_tensor).cpu().numpy()[0]
    
#     current_sdf = compute_sdf_val(hand, link_name, pts_local)
#     shift = current_sdf + target_dist # 正值代表向外推
    
#     return points_world + normals_world * shift[:, None]

# def filter_points_in_palm(hand, points_world):
#     """
#     [新增] 过滤掉陷在手掌(hand_base_link)内部的点
#     """
#     if len(points_world) == 0: return points_world
    
#     # 转到 base link 局部坐标
#     inv_tf = hand.current_status["hand_base_link"].inverse()
#     pts_tensor = torch.tensor(points_world, device=hand.device, dtype=torch.float32).unsqueeze(0)
#     pts_local = inv_tf.transform_points(pts_tensor).cpu().numpy()[0]
    
#     # 计算相对于手掌的 SDF
#     sdf = compute_sdf_val(hand, "hand_base_link", pts_local)
    
#     # 规则: 必须在手掌外侧至少 1mm (sdf < -0.001)
#     # 如果 sdf > -0.001 (在内部或者紧贴表面)，则认为是穿模或太近，剔除
#     keep_mask = sdf < -0.001
    
#     return points_world[keep_mask]

# def filter_proximal_behind_joint(points_world, ref_frame):
#     """
#     [新增] 过滤掉关节后方 (Z < 5mm) 的点
#     """
#     if len(points_world) == 0: return points_world
    
#     # 投影到骨骼轴 Z
#     vec = points_world - ref_frame["origin"]
#     z_val = np.dot(vec, ref_frame["z"])
    
#     # 规则: z > 0.005 (5mm)
#     keep_mask = z_val > 0.005
#     return points_world[keep_mask]

# def gen_contact_v29(hand, link_name, mesh, k, pen_dict, ref_frame, args, is_thumb=False):
#     """
#     V29: 增加手掌碰撞过滤 + 关节截断
#     """
#     valid_candidates = []
#     valid_normals = []
    
#     cut_origin = ref_frame["origin"]
#     if is_thumb: cut_origin = cut_origin + ref_frame["x"] * 0.002
    
#     limit_tan = np.tan(np.deg2rad(18.0))
#     TARGET_POOL = 1500
    
#     for _ in range(20):
#         pool, fids = tm.sample.sample_surface(mesh, 25000)
#         n_local = normalize(mesh.face_normals[fids])
        
#         pool_tensor = torch.tensor(pool, device=hand.device, dtype=torch.float32).unsqueeze(0)
#         pts_root = hand.current_status[link_name].transform_points(pool_tensor).cpu().numpy()[0]
        
#         rot = hand.current_status[link_name].get_matrix()[0, :3, :3].cpu().numpy()
#         n_root = (rot @ n_local.T).T
        
#         # 投影
#         vec_world = pts_root - cut_origin
#         dx = np.dot(vec_world, ref_frame["x"])
#         dy = np.dot(vec_world, ref_frame["y"])
        
#         # 基础几何过滤
#         mask_pos = dx > -0.005 
#         mask_angle = np.abs(dy) < (np.abs(dx + 0.01) * limit_tan)
#         dn = np.dot(n_root, ref_frame["x"])
#         mask_normal = dn > 0.5 
        
#         final_mask = mask_pos & mask_angle & mask_normal
        
#         if np.any(final_mask):
#             valid_candidates.append(pts_root[final_mask])
#             valid_normals.append(n_root[final_mask])
            
#         if sum(len(x) for x in valid_candidates) > TARGET_POOL:
#             break
            
#     if not valid_candidates: return np.zeros((0,3))
    
#     pool_world = np.concatenate(valid_candidates, axis=0)
#     norms_world = np.concatenate(valid_normals, axis=0)
    
#     # 1. 精确吸附 (贴合自身表面)
#     pool_world = snap_points_to_surface(hand, link_name, pool_world, norms_world, target_dist=0.0005)
    
#     # 2. [V29新增] 手掌碰撞剔除 (杀掉陷在 base 里的点)
#     pool_world = filter_points_in_palm(hand, pool_world)
    
#     # 3. [V29新增] Proximal 关节后方截断
#     is_proximal = ("proximal" in link_name) and (not is_thumb)
#     if is_proximal:
#         pool_world = filter_proximal_behind_joint(pool_world, ref_frame)
    
#     # 4. FPS
#     if len(pool_world) == 0: return np.zeros((0,3))
    
#     # 转回 Local
#     inv_tf = hand.current_status[link_name].inverse()
#     pool_final_tensor = torch.tensor(pool_world, device=hand.device, dtype=torch.float32).unsqueeze(0)
#     pool_local = inv_tf.transform_points(pool_final_tensor).cpu().numpy()[0]
    
#     return fps(pool_local, min(k, len(pool_local)), args.seed)

# # ========================= 主程序 =========================

# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--device", default="cuda")
#     parser.add_argument("--seed", type=int, default=1)
#     parser.add_argument("--eps_out", type=float, default=0.0005) 
#     args = parser.parse_args()
    
#     root = os.path.dirname(os.path.abspath(__file__))
#     mjcf = os.path.join(root, "mjcf/o7_right/o7_right_mjcf.xml")
#     mesh_dir = os.path.join(root, "mjcf/o7_right/meshes")
#     out_c = os.path.join(root, "mjcf/o7_right/contact_points_o7.json")
#     out_p = os.path.join(root, "mjcf/o7_right/penetration_points_o7.json")
#     out_debug = os.path.join(root, "mjcf/o7_right/debug_frames_o7.json")
    
#     device = torch.device(args.device)
#     from utils.hand_model import HandModel
#     hand = HandModel(mjcf, mesh_dir, None, None, 0, str(device))
#     hand.set_parameters(build_neutral_pose(hand, device))
    
#     res_p = {}
#     print(">>> Generating Red Points...")
#     for link in hand.mesh.keys():
#         _, kp = get_point_counts(link)
#         if kp > 0:
#             v = hand.mesh[link]["vertices"].cpu().numpy()
#             f = hand.mesh[link]["faces"].cpu().numpy()
#             mesh = tm.Trimesh(v, f, process=False)
#             res_p[link] = gen_penetration(mesh).tolist()

#     print(">>> Building Frames...")
#     frames = {}
#     try:
#         base_p = transform_to_root(hand, "hand_base_link", [0,0,0])[0]
#         idx_mcp = transform_to_root(hand, "index_proximal_child", res_p["index_proximal_child"][0])[0]
#         mid_mcp = transform_to_root(hand, "middle_proximal_child", res_p["middle_proximal_child"][0])[0]
#         rng_mcp = transform_to_root(hand, "ring_proximal_child", res_p["ring_proximal_child"][0])[0]
#         pky_mcp = transform_to_root(hand, "pinky_proximal_child", res_p["pinky_proximal_child"][0])[0]
#         th_mcp = transform_to_root(hand, "thumb_proximal_child", res_p["thumb_proximal_child"][0])[0]
#     except:
#         print("Error: Missing keypoints.")
#         return

#     vec_y_hint = normalize_vec(idx_mcp - pky_mcp)
#     vec_z_hint = normalize_vec(mid_mcp - base_p)
#     base_frame = build_ortho_frame(base_p, vec_z_hint, vec_y_hint)
#     frames["base"] = base_frame
    
#     idx_mid = transform_to_root(hand, "index_middle_child", res_p["index_middle_child"][0])[0]
#     frames["index"] = build_ortho_frame(idx_mcp, idx_mid - idx_mcp, vec_y_hint)
    
#     mid_mid = transform_to_root(hand, "middle_middle_child", res_p["middle_middle_child"][0])[0]
#     frames["middle"] = build_ortho_frame(mid_mcp, mid_mid - mid_mcp, vec_y_hint)
    
#     rng_mid = transform_to_root(hand, "ring_middle_child", res_p["ring_middle_child"][0])[0]
#     frames["ring"] = build_ortho_frame(rng_mcp, rng_mid - rng_mcp, vec_y_hint)
    
#     pky_mid = transform_to_root(hand, "pinky_middle_child", res_p["pinky_middle_child"][0])[0]
#     frames["pinky"] = build_ortho_frame(pky_mcp, pky_mid - pky_mcp, vec_y_hint)
    
#     th_mid = transform_to_root(hand, "thumb_distal_child", res_p["thumb_distal_child"][0])[0]
#     th_z = normalize_vec(th_mid - th_mcp)
#     th_x_hint = normalize_vec(idx_mcp - th_mcp) 
#     th_y = normalize_vec(np.cross(th_z, th_x_hint))
#     th_x = np.cross(th_y, th_z)
#     frames["thumb"] = {"origin": th_mcp, "x": th_x, "y": th_y, "z": th_z}

#     res_c = {}
#     print(">>> Generating Green Points (V29 Palm Filter)...")
    
#     for link in hand.mesh.keys():
#         kc, _ = get_point_counts(link)
#         if kc > 0:
#             v = hand.mesh[link]["vertices"].cpu().numpy()
#             f = hand.mesh[link]["faces"].cpu().numpy()
#             mesh = tm.Trimesh(v, f, process=False)
            
#             finger_key = None
#             for key in LINK_TO_MCP_MAP:
#                 if key in link: finger_key = key
            
#             if finger_key:
#                 ref = frames[finger_key]
#                 is_thumb = (finger_key == "thumb")
#                 pts = gen_contact_v29(hand, link, mesh, kc, res_p, ref, args, is_thumb)
#                 if len(pts) > 0: res_c[link] = pts.tolist()
                
#                 print(f"{link:<30} | Ref:{finger_key:<6} | C:{len(pts)}")

#     with open(out_c, 'w') as f: json.dump(res_c, f, indent=2)
#     with open(out_p, 'w') as f: json.dump(res_p, f, indent=2)
#     with open(out_debug, 'w') as f:
#         sf = {k: {sk: sv.tolist() for sk, sv in v.items()} for k, v in frames.items()}
#         json.dump(sf, f, indent=2)
        
#     print("-" * 60)
#     print("Done. Use visualize_o7_debug_v21.py")

# if __name__ == "__main__":
#     main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
generate_o7_final_v42.py

【V42 分层逻辑修复版】
1. Bug修复: 修复 Index Frame NoneType 报错。
2. 逻辑分层 (Tube Filter Strategy):
   - Proximal/Thumb: 启用圆柱剔除 (R < 4~6mm)，强力去除内部点。
   - Middle: 启用小半径圆柱剔除 (R < 3mm)。
   - Distal (指尖): [禁用] 圆柱剔除，防止把指尖切没。仅依靠 Z轴截断控制。
3. 基础保障:
   - Auto-Scale (单位修正)。
   - Z-Axis Cut (关节头尾截断 2-5mm)。
   - Global Align (食指方向修正)。
"""

import os
import json
import argparse
import numpy as np
import torch
import trimesh as tm
import xml.etree.ElementTree as ET
from torchsdf import compute_sdf

# ========================= 0. 配置 =========================

def get_point_counts(link_name):
    ln = link_name.lower()
    if "hand_base" in ln or "metacarpals_base" in ln: return 0, 0
    if "distal" in ln: return 24, 1
    if "middle" in ln: return 16, 1
    if "proximal" in ln: return 12, 1
    if "thumb_metacarpals" in ln: return 10, 1
    return 0, 0

LINK_TO_MCP_MAP = {
    "index": "index_proximal_child",
    "middle": "middle_proximal_child",
    "ring": "ring_proximal_child",
    "pinky": "pinky_proximal_child",
    "thumb": "thumb"
}

# ========================= 1. 工具函数 =========================

def normalize(v):
    norm = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.maximum(norm, 1e-12)

def normalize_vec(v):
    norm = np.linalg.norm(v)
    if norm < 1e-6: return np.array([0,0,1], dtype=np.float32)
    return v / norm

def build_ortho_frame(origin, target_z_vec, hint_y_vec):
    z_axis = normalize_vec(target_z_vec)
    x_axis = np.cross(hint_y_vec, z_axis) 
    if np.linalg.norm(x_axis) < 0.01: x_axis = np.array([1, 0, 0], dtype=np.float32)
    x_axis = normalize_vec(x_axis)
    y_axis = np.cross(z_axis, x_axis) 
    y_axis = normalize_vec(y_axis)
    return {"origin": origin, "x": x_axis, "y": y_axis, "z": z_axis}

def build_frame_from_normal(origin, bone_vec, palm_normal_vec):
    z_axis = normalize_vec(bone_vec)
    y_axis = np.cross(z_axis, palm_normal_vec)
    if np.linalg.norm(y_axis) < 0.01: y_axis = np.array([1, 0, 0], dtype=np.float32)
    y_axis = normalize_vec(y_axis)
    x_axis = np.cross(y_axis, z_axis)
    x_axis = normalize_vec(x_axis)
    if np.dot(x_axis, palm_normal_vec) < 0:
        x_axis = -x_axis
        y_axis = -y_axis 
    return {"origin": origin, "x": x_axis, "y": y_axis, "z": z_axis}

def fps(points, k, seed=0):
    if len(points) <= k: return points
    rng = np.random.RandomState(seed)
    chosen = [rng.randint(len(points))]
    dist2 = np.sum((points - points[chosen[0]])**2, axis=1)
    for _ in range(1, k):
        idx = np.argmax(dist2)
        chosen.append(idx)
        dist2 = np.minimum(dist2, np.sum((points - points[idx])**2, axis=1))
    return points[chosen]

def transform_to_root(hand, link_name, pts_local_np):
    pts_local_np = np.array(pts_local_np, dtype=np.float32)
    if pts_local_np.ndim == 1: pts_local_np = pts_local_np.reshape(1, 3)
    pts_tensor = torch.tensor(pts_local_np, device=hand.device, dtype=torch.float32).unsqueeze(0)
    pts_root = hand.current_status[link_name].transform_points(pts_tensor)
    return pts_root.cpu().numpy()[0]

def build_neutral_pose(hand, device):
    pose = np.zeros(3+6+hand.n_dofs, dtype=np.float32)
    pose[3] = 1; pose[7] = 1 
    return torch.from_numpy(pose).to(device).unsqueeze(0)

def compute_sdf_val(hand, link, pts):
    x = torch.tensor(pts, dtype=torch.float32, device=hand.device)
    with torch.no_grad():
        dq, ds, _, _ = compute_sdf(x, hand.mesh[link]["face_verts"])
        unsigned = torch.sqrt(dq + 1e-8)
        signed = unsigned * (-ds)
    return signed.cpu().numpy()

def parse_excludes(mjcf_path):
    if not os.path.exists(mjcf_path): return {}
    tree = ET.parse(mjcf_path)
    root = tree.getroot()
    exclusion_map = {}
    for exclude in root.findall(".//contact/exclude"):
        b1 = exclude.get("body1")
        b2 = exclude.get("body2")
        if b1 not in exclusion_map: exclusion_map[b1] = []
        if b2 not in exclusion_map: exclusion_map[b2] = []
        exclusion_map[b1].append(b2)
        exclusion_map[b2].append(b1)
    return exclusion_map

# ========================= 2. Mesh 加载 =========================

def load_and_scale_mesh(mesh_path):
    try:
        mesh = tm.load(mesh_path, process=False)
        if np.max(mesh.extents) > 0.5:
            mesh.apply_transform(np.diag([0.001, 0.001, 0.001, 1]))
        return mesh
    except Exception as e:
        print(f"Error loading {mesh_path}: {e}")
        return None

def analyze_z_bounds(mesh):
    # Local Z bounds
    samples, _ = tm.sample.sample_surface(mesh, 2000)
    z_vals = samples[:, 2]
    return np.min(z_vals), np.max(z_vals)

def gen_penetration(mesh):
    centroid = mesh.vertices.mean(0)
    origin = np.array([0, 0, 0], dtype=np.float32)
    target = centroid * 0.75 + origin * 0.25 
    return target.reshape(1, 3)

# ========================= 3. 绿点生成 (V42) =========================

def filter_inner_tube(points_world, frame_origin, frame_z, min_radius):
    if len(points_world) == 0: return points_world
    vec = points_world - frame_origin
    proj = np.dot(vec, frame_z)
    perp = vec - proj[:, None] * frame_z[None, :]
    dist_sq = np.sum(perp**2, axis=1)
    mask = dist_sq > (min_radius**2)
    return points_world[mask]

def snap_points_to_surface(hand, link_name, points_world, normals_world, target_dist=0.0005):
    if len(points_world) == 0: return points_world
    inv_tf = hand.current_status[link_name].inverse()
    pts_tensor = torch.tensor(points_world, device=hand.device, dtype=torch.float32).unsqueeze(0)
    pts_local = inv_tf.transform_points(pts_tensor).cpu().numpy()[0]
    current_sdf = compute_sdf_val(hand, link_name, pts_local)
    shift = current_sdf + target_dist 
    return points_world + normals_world * shift[:, None]

def filter_by_neighbors(hand, points_world, current_link_name, exclusion_map):
    if len(points_world) == 0: return points_world
    clean_name = current_link_name.replace("_child", "")
    if clean_name not in exclusion_map: return points_world
    neighbors = exclusion_map[clean_name]
    valid_mask = np.ones(len(points_world), dtype=bool)
    for nb in neighbors:
        target_link = None
        if nb in hand.mesh: target_link = nb
        elif f"{nb}_child" in hand.mesh: target_link = f"{nb}_child"
        if not target_link: continue
        inv_tf = hand.current_status[target_link].inverse()
        pts_tensor = torch.tensor(points_world, device=hand.device, dtype=torch.float32).unsqueeze(0)
        pts_local = inv_tf.transform_points(pts_tensor).cpu().numpy()[0]
        sdf = compute_sdf_val(hand, target_link, pts_local)
        is_safe = sdf < -0.002
        valid_mask &= is_safe
    return points_world[valid_mask]

def gen_contact_v42(hand, link_name, mesh, k, pen_dict, ref_frame, exclusion_map, global_palm_normal, args, is_thumb=False):
    
    # 1. 几何分析 Z轴截断
    z_min, z_max = analyze_z_bounds(mesh)
    
    # Margin Config
    margin_head = 0.005 if "proximal" in link_name else 0.002
    margin_tail = 0.002
    safe_z_min = z_min + margin_head
    safe_z_max = z_max - margin_tail
    
    # 2. 坐标系重建 (V40 Logic Fixed)
    local_frame = None
    cut_origin = None
    
    # 获取 Link 自身的关节原点
    link_origin_root = transform_to_root(hand, link_name, np.array([0,0,0]))[0]
    
    if "index" in link_name:
        # Index: Global Align
        pt_local = np.array(pen_dict[link_name][0])
        pt_root = transform_to_root(hand, link_name, pt_local)[0]
        bone_vec = pt_root - link_origin_root
        local_frame = build_frame_from_normal(link_origin_root, bone_vec, global_palm_normal)
        cut_origin = link_origin_root 
    else:
        # Others: Use passed ref_frame
        local_frame = ref_frame
        cut_origin = ref_frame["origin"]
        
        # 如果是四指其他，为了更准，也可以用局部骨骼轴替换 ref_z
        # 但为了简单，沿用 ref_frame (它基于 MCP 和骨架构建)
        # Thumb Offset
        if is_thumb:
            cut_origin = cut_origin + ref_frame["x"] * 0.0020
            
    # 3. [V42] 圆柱体剔除配置 (Dynamic Tube)
    # Distal: 禁用 (Radius=0)
    # Middle: 3mm
    # Proximal: 4mm
    # Thumb: 6mm
    inner_tube_radius = 0.0
    if is_thumb:
        inner_tube_radius = 0.006
    elif "proximal" in link_name:
        inner_tube_radius = 0.004
    elif "middle" in link_name:
        inner_tube_radius = 0.003
    # Distal stays 0.0
    
    # 4. 阈值
    x_threshold = 0.0005
    if is_thumb:
        if "distal" in link_name: x_threshold = 0.0005 
        else: x_threshold = 0.0010 
            
    limit_tan = np.tan(np.deg2rad(18.0))
    TARGET_POOL = 1500
    
    valid_candidates = []
    
    for _ in range(20):
        pool, fids = tm.sample.sample_surface(mesh, 25000)
        n_local = normalize(mesh.face_normals[fids])
        
        # Z轴截断 (Local)
        z_vals = pool[:, 2]
        mask_z = (z_vals > safe_z_min) & (z_vals < safe_z_max)
        if not np.any(mask_z): continue
        pool = pool[mask_z]
        n_local = n_local[mask_z]
        
        # 转 World
        pool_tensor = torch.tensor(pool, device=hand.device, dtype=torch.float32).unsqueeze(0)
        pts_root = hand.current_status[link_name].transform_points(pool_tensor).cpu().numpy()[0]
        rot = hand.current_status[link_name].get_matrix()[0, :3, :3].cpu().numpy()
        n_root = (rot @ n_local.T).T
        
        # [V42] Tube Filter
        if inner_tube_radius > 0:
            # 重新算 mask
            vec_tube = pts_root - local_frame["origin"]
            proj_tube = np.dot(vec_tube, local_frame["z"])
            perp_tube = vec_tube - proj_tube[:, None] * local_frame["z"][None, :]
            dist_sq = np.sum(perp_tube**2, axis=1)
            mask_tube = dist_sq > (inner_tube_radius**2)
            
            if not np.any(mask_tube): continue
            pts_root = pts_root[mask_tube]
            n_root = n_root[mask_tube]
        
        # 投影过滤
        vec_world = pts_root - cut_origin
        dx = np.dot(vec_world, local_frame["x"])
        dy = np.dot(vec_world, local_frame["y"])
        
        mask_pos = dx > x_threshold
        mask_angle = np.abs(dy) < (np.abs(dx + 0.01) * limit_tan)
        dn = np.dot(n_root, local_frame["x"])
        mask_normal = dn > 0.4
        
        final_mask = mask_pos & mask_angle & mask_normal
        
        if np.any(final_mask):
            p_sub = pts_root[final_mask]
            
            # 互斥剔除
            p_sub = filter_by_neighbors(hand, p_sub, link_name, exclusion_map)
            
            if len(p_sub) > 0:
                valid_candidates.append(p_sub)
                
        if sum(len(x) for x in valid_candidates) > TARGET_POOL:
            break
            
    if not valid_candidates: return np.zeros((0,3))
    
    pool_world = np.concatenate(valid_candidates, axis=0)
    
    # 吸附 0.5mm
    # Re-calc normal approximation (since we filtered)
    inv_tf = hand.current_status[link_name].inverse()
    pts_t = torch.tensor(pool_world, device=hand.device, dtype=torch.float32).unsqueeze(0)
    pts_l = inv_tf.transform_points(pts_t).cpu().numpy()[0]
    _, _, face_idx = tm.proximity.closest_point(mesh, pts_l)
    n_l = mesh.face_normals[face_idx]
    rot = hand.current_status[link_name].get_matrix()[0, :3, :3].cpu().numpy()
    n_w = (rot @ n_l.T).T
    
    pool_world = snap_points_to_surface(hand, link_name, pool_world, n_w, target_dist=0.0005)
    
    # 再次互斥
    pool_world = filter_by_neighbors(hand, pool_world, link_name, exclusion_map)
    
    if len(pool_world) == 0: return np.zeros((0,3))
    
    return fps(pool_world, min(k, len(pool_world)), args.seed)

# ========================= 主程序 =========================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eps_out", type=float, default=0.0005) 
    args = parser.parse_args()
    
    root = os.path.dirname(os.path.abspath(__file__))
    mjcf = os.path.join(root, "mjcf/o7_right/o7_right_mjcf.xml")
    mesh_dir = os.path.join(root, "mjcf/o7_right/meshes")
    out_c = os.path.join(root, "mjcf/o7_right/contact_points_o7.json")
    out_p = os.path.join(root, "mjcf/o7_right/penetration_points_o7.json")
    out_debug = os.path.join(root, "mjcf/o7_right/debug_frames_o7.json")
    
    device = torch.device(args.device)
    from utils.hand_model import HandModel
    hand = HandModel(mjcf, mesh_dir, None, None, 0, str(device))
    hand.set_parameters(build_neutral_pose(hand, device))
    
    print(">>> Parsing Excludes...")
    exclusion_map = parse_excludes(mjcf)
    
    # 1. 红点
    res_p = {}
    print(">>> Generating Red Points...")
    for link in hand.mesh.keys():
        _, kp = get_point_counts(link)
        if kp > 0:
            candidates = [f"{link}.STL", f"{link.replace('_child','')}.STL"]
            mesh = None
            for f in candidates:
                p = os.path.join(mesh_dir, f)
                if os.path.exists(p):
                    mesh = load_and_scale_mesh(p)
                    if mesh:
                        res_p[link] = gen_penetration(mesh).tolist()
                        break
            if not mesh: print(f"Warning: Mesh not found for {link}")

    # 2. 坐标系
    print(">>> Building Frames...")
    frames = {}
    global_palm_normal = np.array([0,0,1], dtype=np.float32)
    try:
        base_p = transform_to_root(hand, "hand_base_link", [0,0,0])[0]
        idx_mcp = transform_to_root(hand, "index_proximal_child", res_p["index_proximal_child"][0])[0]
        mid_mcp = transform_to_root(hand, "middle_proximal_child", res_p["middle_proximal_child"][0])[0]
        rng_mcp = transform_to_root(hand, "ring_proximal_child", res_p["ring_proximal_child"][0])[0]
        pky_mcp = transform_to_root(hand, "pinky_proximal_child", res_p["pinky_proximal_child"][0])[0]
        th_mcp = transform_to_root(hand, "thumb_proximal_child", res_p["thumb_proximal_child"][0])[0]
        
        vec_across = normalize_vec(idx_mcp - pky_mcp)
        vec_up = normalize_vec(mid_mcp - base_p)
        global_palm_normal = np.cross(vec_across, vec_up)
        global_palm_normal = normalize_vec(global_palm_normal)
        
        vec_y_hint = normalize_vec(idx_mcp - pky_mcp)
        vec_z_hint = normalize_vec(mid_mcp - base_p)
        base_frame = build_ortho_frame(base_p, vec_z_hint, vec_y_hint)
        frames["base"] = base_frame
        
        idx_mid = transform_to_root(hand, "index_middle_child", res_p["index_middle_child"][0])[0]
        frames["index"] = build_ortho_frame(idx_mcp, idx_mid - idx_mcp, vec_y_hint)
        mid_mid = transform_to_root(hand, "middle_middle_child", res_p["middle_middle_child"][0])[0]
        frames["middle"] = build_ortho_frame(mid_mcp, mid_mid - mid_mcp, vec_y_hint)
        rng_mid = transform_to_root(hand, "ring_middle_child", res_p["ring_middle_child"][0])[0]
        frames["ring"] = build_ortho_frame(rng_mcp, rng_mid - rng_mcp, vec_y_hint)
        pky_mid = transform_to_root(hand, "pinky_middle_child", res_p["pinky_middle_child"][0])[0]
        frames["pinky"] = build_ortho_frame(pky_mcp, pky_mid - pky_mcp, vec_y_hint)
        
        th_mid = transform_to_root(hand, "thumb_distal_child", res_p["thumb_distal_child"][0])[0]
        th_z = normalize_vec(th_mid - th_mcp)
        th_x_hint = normalize_vec(idx_mcp - th_mcp) 
        th_y = normalize_vec(np.cross(th_z, th_x_hint))
        th_x = np.cross(th_y, th_z)
        frames["thumb"] = {"origin": th_mcp, "x": th_x, "y": th_y, "z": th_z}
    except:
        print("Error: Frames init failed.")

    # 3. 绿点
    res_c = {}
    print(">>> Generating Green Points (V42 Split Logic)...")
    
    for link in hand.mesh.keys():
        kc, _ = get_point_counts(link)
        if kc > 0:
            candidates = [f"{link}.STL", f"{link.replace('_child','')}.STL"]
            mesh = None
            for f in candidates:
                p = os.path.join(mesh_dir, f)
                if os.path.exists(p):
                    mesh = load_and_scale_mesh(p)
                    break
            
            if mesh is None: continue
            
            finger_key = None
            for key in LINK_TO_MCP_MAP:
                if key in link: finger_key = key
            
            if finger_key:
                # 拇指/Index 特殊处理
                is_thumb = (finger_key == "thumb")
                if "index" in link:
                    ref = None # Force global align
                else:
                    ref = frames[finger_key]
                
                pts = gen_contact_v42(hand, link, mesh, kc, res_p, ref, exclusion_map, global_palm_normal, args, is_thumb)
                if len(pts) > 0: 
                    inv_tf = hand.current_status[link].inverse()
                    pts_tensor = torch.tensor(pts, device=hand.device, dtype=torch.float32).unsqueeze(0)
                    pts_local = inv_tf.transform_points(pts_tensor).cpu().numpy()[0]
                    res_c[link] = pts_local.tolist()
                
                print(f"{link:<30} | Ref:{finger_key:<6} | C:{len(pts)}")

    with open(out_c, 'w') as f: json.dump(res_c, f, indent=2)
    with open(out_p, 'w') as f: json.dump(res_p, f, indent=2)
    
    print("-" * 60)
    print("Done. Check Distal.")

if __name__ == "__main__":
    main()