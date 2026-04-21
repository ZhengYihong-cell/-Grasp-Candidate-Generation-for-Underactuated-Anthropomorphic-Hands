#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
generate_o7_contact_penetration_v51.py

修复点：
1. 修复 finger name 误判：
   - ring_middle_child / pinky_middle_child 不能再被误判成 middle
2. 修复 thumb frame：
   - thumb 不再使用 global_palm_normal
   - 改为朝向 index+middle 的对握方向来定义功能面
3. 保留 v50 的核心思路：
   - 绿点：功能面 contact candidates
   - 红点：掌侧/指腹功能面 penetration belt
   - 红点先吸附到表面，再沿法线反方向压入少量厚度

用法：
python generate_o7_contact_penetration_v51.py --device cuda --seed 1
"""

import os
import json
import argparse
import numpy as np
import torch
import trimesh as tm
import xml.etree.ElementTree as ET
from torchsdf import compute_sdf


# ============================================================
# 0. 配置
# ============================================================

def get_point_counts(link_name: str):
    """
    返回: (contact_count, penetration_count)
    """
    ln = link_name.lower()
    if "hand_base" in ln or "metacarpals_base" in ln:
        return 0, 0

    # thumb
    if "thumb_metacarp" in ln:
        return 10, 12
    if "thumb_proximal" in ln:
        return 14, 14
    if "thumb_distal" in ln:
        return 18, 16

    # 4 fingers
    if "distal" in ln:
        return 24, 16
    if "middle" in ln:
        return 16, 12
    if "proximal" in ln:
        return 12, 10

    return 0, 0


def infer_finger_name(link_name: str):
    """
    注意判断顺序：
    ring_middle_child / pinky_middle_child 这类名字里包含 "middle"，
    所以必须先判 ring / pinky，最后才判 middle。
    """
    ln = link_name.lower()

    if "thumb" in ln:
        return "thumb"
    if "index" in ln:
        return "index"
    if "ring" in ln:
        return "ring"
    if "pinky" in ln or "little" in ln:
        return "pinky"
    if "middle" in ln:
        return "middle"
    return None


def infer_segment_name(link_name: str):
    ln = link_name.lower()
    if "metacarp" in ln:
        return "metacarpal"
    if "proximal" in ln:
        return "proximal"
    if "middle" in ln:
        return "middle"
    if "distal" in ln:
        return "distal"
    return "other"


# ============================================================
# 1. 工具函数
# ============================================================

def normalize(v):
    norm = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.maximum(norm, 1e-12)


def normalize_vec(v):
    norm = np.linalg.norm(v)
    if norm < 1e-8:
        return np.array([0.0, 0.0, 1.0], dtype=np.float32)
    return v / norm


def fps(points, k, seed=0):
    points = np.asarray(points, dtype=np.float32)
    if len(points) <= k:
        return points
    rng = np.random.RandomState(seed)
    chosen = [rng.randint(len(points))]
    dist2 = np.sum((points - points[chosen[0]]) ** 2, axis=1)
    for _ in range(1, k):
        idx = np.argmax(dist2)
        chosen.append(idx)
        dist2 = np.minimum(dist2, np.sum((points - points[idx]) ** 2, axis=1))
    return points[chosen]


def build_neutral_pose(hand, device):
    pose = np.zeros(3 + 6 + hand.n_dofs, dtype=np.float32)
    pose[3] = 1.0
    pose[7] = 1.0
    return torch.from_numpy(pose).to(device).unsqueeze(0)


def transform_to_root(hand, link_name, pts_local_np):
    pts_local_np = np.asarray(pts_local_np, dtype=np.float32)
    if pts_local_np.ndim == 1:
        pts_local_np = pts_local_np.reshape(1, 3)
    pts_tensor = torch.tensor(pts_local_np, device=hand.device, dtype=torch.float32).unsqueeze(0)
    pts_root = hand.current_status[link_name].transform_points(pts_tensor)
    return pts_root.cpu().numpy()[0]


def compute_sdf_val(hand, link_name, pts_local_np):
    x = torch.tensor(pts_local_np, dtype=torch.float32, device=hand.device)
    with torch.no_grad():
        dq, ds, _, _ = compute_sdf(x, hand.mesh[link_name]["face_verts"])
        unsigned = torch.sqrt(dq + 1e-8)
        signed = unsigned * (-ds)  # inside > 0
    return signed.detach().cpu().numpy()


def parse_excludes(mjcf_path):
    if not os.path.exists(mjcf_path):
        return {}
    tree = ET.parse(mjcf_path)
    root = tree.getroot()
    exclusion_map = {}
    for exclude in root.findall(".//contact/exclude"):
        b1 = exclude.get("body1")
        b2 = exclude.get("body2")
        if b1 not in exclusion_map:
            exclusion_map[b1] = []
        if b2 not in exclusion_map:
            exclusion_map[b2] = []
        exclusion_map[b1].append(b2)
        exclusion_map[b2].append(b1)
    return exclusion_map


def build_frame_from_normal(origin, bone_vec, pad_normal_vec):
    """
    x 轴指向功能面外法向（也就是接触面朝向）
    z 轴沿骨骼
    y 轴补齐
    """
    z_axis = normalize_vec(bone_vec)
    y_axis = np.cross(z_axis, pad_normal_vec)
    if np.linalg.norm(y_axis) < 1e-2:
        y_axis = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    y_axis = normalize_vec(y_axis)
    x_axis = np.cross(y_axis, z_axis)
    x_axis = normalize_vec(x_axis)

    if np.dot(x_axis, pad_normal_vec) < 0:
        x_axis = -x_axis
        y_axis = -y_axis

    return {
        "origin": origin.astype(np.float32),
        "x": x_axis.astype(np.float32),
        "y": y_axis.astype(np.float32),
        "z": z_axis.astype(np.float32),
    }


def build_hand_mesh_from_link(hand, link_name):
    verts = hand.mesh[link_name]["vertices"].detach().cpu().numpy()
    faces = hand.mesh[link_name]["faces"].detach().cpu().numpy()
    return tm.Trimesh(vertices=verts, faces=faces, process=False)


def analyze_z_bounds(mesh):
    if mesh.vertices.shape[0] == 0:
        return 0.0, 0.0
    return float(np.min(mesh.vertices[:, 2])), float(np.max(mesh.vertices[:, 2]))


def snap_points_to_surface(hand, link_name, points_world, normals_world, target_dist=0.0003):
    """
    target_dist > 0 表示点被吸附到表面外侧一点点
    """
    if len(points_world) == 0:
        return points_world
    inv_tf = hand.current_status[link_name].inverse()
    pts_tensor = torch.tensor(points_world, device=hand.device, dtype=torch.float32).unsqueeze(0)
    pts_local = inv_tf.transform_points(pts_tensor).cpu().numpy()[0]
    current_sdf = compute_sdf_val(hand, link_name, pts_local)
    shift = current_sdf + target_dist
    return points_world + normals_world * shift[:, None]


def filter_by_neighbors(hand, points_world, current_link_name, exclusion_map):
    """
    去掉会明显扎进相邻 link 的点
    """
    if len(points_world) == 0:
        return points_world

    clean_name = current_link_name.replace("_child", "")
    if clean_name not in exclusion_map:
        return points_world

    neighbors = exclusion_map[clean_name]
    valid_mask = np.ones(len(points_world), dtype=bool)

    for nb in neighbors:
        target_link = None
        if nb in hand.mesh:
            target_link = nb
        elif f"{nb}_child" in hand.mesh:
            target_link = f"{nb}_child"
        if target_link is None:
            continue

        inv_tf = hand.current_status[target_link].inverse()
        pts_tensor = torch.tensor(points_world, device=hand.device, dtype=torch.float32).unsqueeze(0)
        pts_local = inv_tf.transform_points(pts_tensor).cpu().numpy()[0]
        sdf = compute_sdf_val(hand, target_link, pts_local)
        valid_mask &= (sdf < -0.002)

    return points_world[valid_mask]


# ============================================================
# 2. 坐标系构建
# ============================================================

def find_link(hand, contains):
    contains = contains.lower()
    for name in hand.mesh.keys():
        if contains in name.lower():
            return name
    return None


def build_frames(hand):
    """
    四指使用统一 palm normal
    拇指单独使用朝向 index+middle 的 opposition direction
    """
    base_link = find_link(hand, "hand_base")
    idx_prox = find_link(hand, "index_proximal")
    mid_prox = find_link(hand, "middle_proximal")
    ring_prox = find_link(hand, "ring_proximal")
    pinky_prox = find_link(hand, "pinky_proximal") or find_link(hand, "little_proximal")
    thumb_prox = find_link(hand, "thumb_proximal")
    thumb_dist = find_link(hand, "thumb_distal")

    if any(x is None for x in [base_link, idx_prox, mid_prox, ring_prox, pinky_prox, thumb_prox, thumb_dist]):
        raise RuntimeError("Failed to resolve required link names from hand.mesh")

    base_p = transform_to_root(hand, base_link, [0, 0, 0])[0]
    idx_p = transform_to_root(hand, idx_prox, [0, 0, 0])[0]
    mid_p = transform_to_root(hand, mid_prox, [0, 0, 0])[0]
    ring_p = transform_to_root(hand, ring_prox, [0, 0, 0])[0]
    pinky_p = transform_to_root(hand, pinky_prox, [0, 0, 0])[0]
    thumb_p = transform_to_root(hand, thumb_prox, [0, 0, 0])[0]
    thumb_d = transform_to_root(hand, thumb_dist, [0, 0, 0])[0]

    # 四指用的 palm normal
    across = normalize_vec(idx_p - pinky_p)
    up = normalize_vec(mid_p - base_p)
    palm_normal = normalize_vec(np.cross(across, up))

    # 拇指功能面法向：朝向 index+middle MCP 中心
    index_middle_center = 0.5 * (idx_p + mid_p)
    thumb_pad_normal = normalize_vec(index_middle_center - thumb_p)

    frames = {}

    # index
    idx_mid = find_link(hand, "index_middle")
    idx_o = transform_to_root(hand, idx_prox, [0, 0, 0])[0]
    idx_n = transform_to_root(hand, idx_mid, [0, 0, 0])[0]
    frames["index"] = build_frame_from_normal(idx_o, idx_n - idx_o, palm_normal)

    # middle
    mid_mid = find_link(hand, "middle_middle")
    mid_o = transform_to_root(hand, mid_prox, [0, 0, 0])[0]
    mid_n = transform_to_root(hand, mid_mid, [0, 0, 0])[0]
    frames["middle"] = build_frame_from_normal(mid_o, mid_n - mid_o, palm_normal)

    # ring
    ring_mid = find_link(hand, "ring_middle")
    ring_o = transform_to_root(hand, ring_prox, [0, 0, 0])[0]
    ring_n = transform_to_root(hand, ring_mid, [0, 0, 0])[0]
    frames["ring"] = build_frame_from_normal(ring_o, ring_n - ring_o, palm_normal)

    # pinky
    pinky_mid = find_link(hand, "pinky_middle") or find_link(hand, "little_middle")
    pinky_o = transform_to_root(hand, pinky_prox, [0, 0, 0])[0]
    pinky_n = transform_to_root(hand, pinky_mid, [0, 0, 0])[0]
    frames["pinky"] = build_frame_from_normal(pinky_o, pinky_n - pinky_o, palm_normal)

    # thumb
    thumb_o = thumb_p
    thumb_n = thumb_d
    frames["thumb"] = build_frame_from_normal(thumb_o, thumb_n - thumb_o, thumb_pad_normal)

    return frames, palm_normal, thumb_pad_normal


# ============================================================
# 3. 绿点生成
# ============================================================

def gen_contact_points(hand, link_name, mesh, k, ref_frame, exclusion_map, global_palm_normal, seed, is_thumb=False):
    segment = infer_segment_name(link_name)
    link_origin_root = transform_to_root(hand, link_name, [0, 0, 0])[0]

    # index 自己局部重建一下，其他手指直接用 ref frame
    if ("index" in link_name.lower()) and (not is_thumb):
        bone_tip_local = np.array([0.0, 0.0, np.max(mesh.vertices[:, 2])], dtype=np.float32)
        tip_root = transform_to_root(hand, link_name, bone_tip_local)[0]
        local_frame = build_frame_from_normal(link_origin_root, tip_root - link_origin_root, global_palm_normal)
        cut_origin = link_origin_root
    else:
        local_frame = ref_frame
        cut_origin = ref_frame["origin"].copy()
        if is_thumb:
            # thumb 稍微向功能面方向平移一点
            cut_origin = cut_origin + ref_frame["x"] * 0.0015

    z_min, z_max = analyze_z_bounds(mesh)
    margin_head = 0.005 if segment == "proximal" else 0.002
    margin_tail = 0.002
    safe_z_min = z_min + margin_head
    safe_z_max = z_max - margin_tail

    inner_tube_radius = 0.0
    if is_thumb:
        inner_tube_radius = 0.0045
    elif segment == "proximal":
        inner_tube_radius = 0.0040
    elif segment == "middle":
        inner_tube_radius = 0.0030

    x_threshold = 0.0005
    if is_thumb and segment != "distal":
        x_threshold = 0.0000

    limit_tan = np.tan(np.deg2rad(18.0))
    target_pool = 1800
    valid_candidates = []

    for _ in range(20):
        pool, fids = tm.sample.sample_surface(mesh, 30000)
        n_local = normalize(mesh.face_normals[fids])

        z_vals = pool[:, 2]
        mask_z = (z_vals > safe_z_min) & (z_vals < safe_z_max)
        if not np.any(mask_z):
            continue

        pool = pool[mask_z]
        n_local = n_local[mask_z]

        pts_root = transform_to_root(hand, link_name, pool)
        rot = hand.current_status[link_name].get_matrix()[0, :3, :3].detach().cpu().numpy()
        n_root = (rot @ n_local.T).T

        if inner_tube_radius > 0:
            vec_tube = pts_root - local_frame["origin"]
            proj_tube = np.dot(vec_tube, local_frame["z"])
            perp_tube = vec_tube - proj_tube[:, None] * local_frame["z"][None, :]
            dist_sq = np.sum(perp_tube ** 2, axis=1)
            mask_tube = dist_sq > inner_tube_radius ** 2
            if not np.any(mask_tube):
                continue
            pts_root = pts_root[mask_tube]
            n_root = n_root[mask_tube]

        vec_world = pts_root - cut_origin
        dx = np.dot(vec_world, local_frame["x"])
        dy = np.dot(vec_world, local_frame["y"])
        dn = np.dot(n_root, local_frame["x"])

        mask_pos = dx > x_threshold
        mask_angle = np.abs(dy) < (np.abs(dx + 0.01) * limit_tan)
        mask_normal = dn > 0.40
        final_mask = mask_pos & mask_angle & mask_normal

        if np.any(final_mask):
            pts_sub = pts_root[final_mask]
            pts_sub = filter_by_neighbors(hand, pts_sub, link_name, exclusion_map)
            if len(pts_sub) > 0:
                valid_candidates.append(pts_sub)

        if sum(len(x) for x in valid_candidates) > target_pool:
            break

    if not valid_candidates:
        return np.zeros((0, 3), dtype=np.float32)

    pool_world = np.concatenate(valid_candidates, axis=0)

    inv_tf = hand.current_status[link_name].inverse()
    pts_t = torch.tensor(pool_world, device=hand.device, dtype=torch.float32).unsqueeze(0)
    pts_l = inv_tf.transform_points(pts_t).cpu().numpy()[0]
    _, _, face_idx = tm.proximity.closest_point(mesh, pts_l)
    n_l = mesh.face_normals[face_idx]
    rot = hand.current_status[link_name].get_matrix()[0, :3, :3].detach().cpu().numpy()
    n_w = (rot @ n_l.T).T

    pool_world = snap_points_to_surface(hand, link_name, pool_world, n_w, target_dist=0.0005)
    pool_world = filter_by_neighbors(hand, pool_world, link_name, exclusion_map)

    if len(pool_world) == 0:
        return np.zeros((0, 3), dtype=np.float32)

    pool_world = fps(pool_world, min(k, len(pool_world)), seed)
    pts_t = torch.tensor(pool_world, device=hand.device, dtype=torch.float32).unsqueeze(0)
    pts_local = inv_tf.transform_points(pts_t).cpu().numpy()[0]
    return pts_local.astype(np.float32)


# ============================================================
# 4. 红点生成
# ============================================================

def gen_penetration_points(hand, link_name, mesh, k, ref_frame, exclusion_map, global_palm_normal, seed, is_thumb=False):
    segment = infer_segment_name(link_name)
    link_origin_root = transform_to_root(hand, link_name, [0, 0, 0])[0]

    if ("index" in link_name.lower()) and (not is_thumb):
        bone_tip_local = np.array([0.0, 0.0, np.max(mesh.vertices[:, 2])], dtype=np.float32)
        tip_root = transform_to_root(hand, link_name, bone_tip_local)[0]
        local_frame = build_frame_from_normal(link_origin_root, tip_root - link_origin_root, global_palm_normal)
    else:
        local_frame = ref_frame

    z_min, z_max = analyze_z_bounds(mesh)
    if segment == "proximal":
        head_margin, tail_margin = 0.006, 0.003
    elif segment == "middle":
        head_margin, tail_margin = 0.004, 0.003
    else:
        head_margin, tail_margin = 0.002, 0.002

    safe_z_min = z_min + head_margin
    safe_z_max = z_max - tail_margin

    # if is_thumb:
    #     normal_thr = 0.08
    #     x_thr = -0.0010
    #     lateral_half_width = 0.008
    # else:
    #     if segment == "distal":
    #         normal_thr = 0.10
    #         x_thr = -0.0010
    #         lateral_half_width = 0.0065
    #     elif segment == "middle":
    #         normal_thr = 0.15
    #         x_thr = -0.0005
    #         lateral_half_width = 0.0055
    #     else:
    #         normal_thr = 0.18
    #         x_thr = 0.0000
    #         lateral_half_width = 0.0060
    if is_thumb:
        normal_thr = 0.10
        x_thr = -0.0008
        lateral_half_width = 0.0065
    else:
        if segment == "distal":
            normal_thr = 0.12
            x_thr = -0.0008
            lateral_half_width = 0.0055
        elif segment == "middle":
            normal_thr = 0.16
            x_thr = -0.0003
            lateral_half_width = 0.0048
        else:
            normal_thr = 0.20
            x_thr = 0.0002
            lateral_half_width = 0.0052

    target_pool = max(3000, 16 * k)
    valid_pts = []
    valid_nrm = []

    for _ in range(24):
        pool, fids = tm.sample.sample_surface(mesh, 40000)
        n_local = normalize(mesh.face_normals[fids])

        z_vals = pool[:, 2]
        mask_z = (z_vals > safe_z_min) & (z_vals < safe_z_max)
        if not np.any(mask_z):
            continue

        pool = pool[mask_z]
        n_local = n_local[mask_z]

        pts_root = transform_to_root(hand, link_name, pool)
        rot = hand.current_status[link_name].get_matrix()[0, :3, :3].detach().cpu().numpy()
        n_root = (rot @ n_local.T).T

        vec_world = pts_root - local_frame["origin"]
        dx = np.dot(vec_world, local_frame["x"])
        dy = np.dot(vec_world, local_frame["y"])
        dn = np.dot(n_root, local_frame["x"])

        mask_side = dx > x_thr
        mask_normal = dn > normal_thr
        mask_lateral = np.abs(dy) < lateral_half_width
        mask = mask_side & mask_normal & mask_lateral

        if not np.any(mask):
            continue

        pts_sub = pts_root[mask]
        nrm_sub = n_root[mask]

        pts_sub = filter_by_neighbors(hand, pts_sub, link_name, exclusion_map)
        if len(pts_sub) == 0:
            continue

        inv_tf = hand.current_status[link_name].inverse()
        pts_t = torch.tensor(pts_sub, device=hand.device, dtype=torch.float32).unsqueeze(0)
        pts_l = inv_tf.transform_points(pts_t).cpu().numpy()[0]
        _, _, face_idx = tm.proximity.closest_point(mesh, pts_l)
        n_l2 = mesh.face_normals[face_idx]
        nrm_sub = (rot @ n_l2.T).T

        valid_pts.append(pts_sub)
        valid_nrm.append(nrm_sub)

        if sum(len(x) for x in valid_pts) > target_pool:
            break

    if not valid_pts:
        return np.zeros((0, 3), dtype=np.float32)

    pool_world = np.concatenate(valid_pts, axis=0)
    normals_world = normalize(np.concatenate(valid_nrm, axis=0))

    # 先吸附到表面外侧一点点
    # pool_world = snap_points_to_surface(hand, link_name, pool_world, normals_world, target_dist=0.0003)

    # # 再向里压入形成“皮下功能带”
    # inward_offset = 0.0006 if not is_thumb else 0.0005
    # pool_world = pool_world - normals_world * inward_offset
    # 先吸附到非常靠近表面的地方，但不要再像上一版那样偏外
    pool_world = snap_points_to_surface(
        hand, link_name, pool_world, normals_world, target_dist=0.0001
    )

    # 再更明显地向里压入，和绿点层次拉开
    if is_thumb:
        inward_offset = 0.0008
    else:
        segment = infer_segment_name(link_name)
        if segment == "distal":
            inward_offset = 0.0010
        elif segment == "middle":
            inward_offset = 0.0009
        else:  # proximal / metacarpal
            inward_offset = 0.0008

    pool_world = pool_world - normals_world * inward_offset

    pool_world = filter_by_neighbors(hand, pool_world, link_name, exclusion_map)
    if len(pool_world) == 0:
        return np.zeros((0, 3), dtype=np.float32)

    pool_world = fps(pool_world, min(k, len(pool_world)), seed)

    inv_tf = hand.current_status[link_name].inverse()
    pts_t = torch.tensor(pool_world, device=hand.device, dtype=torch.float32).unsqueeze(0)
    pts_local = inv_tf.transform_points(pts_t).cpu().numpy()[0]
    return pts_local.astype(np.float32)


# ============================================================
# 5. 主程序
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--project_root", type=str, default=None,
                        help="grasp_generation 根目录；默认使用脚本所在目录")
    parser.add_argument("--contact_json_name", type=str, default="contact_points_o7.json")
    parser.add_argument("--penetration_json_name", type=str, default="penetration_points_o7.json")
    parser.add_argument("--debug_json_name", type=str, default="debug_frames_o7.json")
    args = parser.parse_args()

    if args.project_root is None:
        root = os.path.dirname(os.path.abspath(__file__))
    else:
        root = os.path.abspath(args.project_root)

    mjcf = os.path.join(root, "mjcf", "o7_right", "o7_right_mjcf.xml")
    mesh_dir = os.path.join(root, "mjcf", "o7_right", "meshes")
    out_c = os.path.join(root, "mjcf", "o7_right", args.contact_json_name)
    out_p = os.path.join(root, "mjcf", "o7_right", args.penetration_json_name)
    out_debug = os.path.join(root, "mjcf", "o7_right", args.debug_json_name)

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")

    from utils.hand_model import HandModel
    hand = HandModel(mjcf, mesh_dir, None, None, 0, str(device))
    hand.set_parameters(build_neutral_pose(hand, device))

    exclusion_map = parse_excludes(mjcf)
    frames, global_palm_normal, thumb_pad_normal = build_frames(hand)

    debug_frames = {
        "global_palm_normal": global_palm_normal.tolist(),
        "thumb_pad_normal": thumb_pad_normal.tolist(),
        "frames": {k: {kk: vv.tolist() for kk, vv in v.items()} for k, v in frames.items()}
    }

    res_contact = {}
    res_pen = {}

    print(">>> Generating contact / penetration points...")
    for link_name in hand.mesh.keys():
        kc, kp = get_point_counts(link_name)
        if kc <= 0 and kp <= 0:
            continue

        finger = infer_finger_name(link_name)
        if finger is None:
            continue

        is_thumb = (finger == "thumb")
        mesh = build_hand_mesh_from_link(hand, link_name)
        ref = frames[finger]

        if kc > 0:
            pts_c = gen_contact_points(
                hand=hand,
                link_name=link_name,
                mesh=mesh,
                k=kc,
                ref_frame=ref,
                exclusion_map=exclusion_map,
                global_palm_normal=global_palm_normal,
                seed=args.seed,
                is_thumb=is_thumb,
            )
            if len(pts_c) > 0:
                res_contact[link_name] = pts_c.tolist()

        if kp > 0:
            pts_p = gen_penetration_points(
                hand=hand,
                link_name=link_name,
                mesh=mesh,
                k=kp,
                ref_frame=ref,
                exclusion_map=exclusion_map,
                global_palm_normal=global_palm_normal,
                seed=args.seed + 17,
                is_thumb=is_thumb,
            )
            if len(pts_p) > 0:
                res_pen[link_name] = pts_p.tolist()

        print(
            f"{link_name:<28} | "
            f"finger={finger:<6} | "
            f"C={len(res_contact.get(link_name, [])):<3d} | "
            f"P={len(res_pen.get(link_name, [])):<3d}"
        )

    with open(out_c, "w") as f:
        json.dump(res_contact, f, indent=2)
    with open(out_p, "w") as f:
        json.dump(res_pen, f, indent=2)
    with open(out_debug, "w") as f:
        json.dump(debug_frames, f, indent=2)

    print("-" * 70)
    print(f"✅ contact json      : {out_c}")
    print(f"✅ penetration json  : {out_p}")
    print(f"✅ debug frames json : {out_debug}")
    print("Done.")


if __name__ == "__main__":
    main()