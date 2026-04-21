#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
visualize_o7_red_green_points_v1.py

功能：
1. 可视化 O7 手模型 + 绿点(contact candidates) + 红点(penetration points)
2. 支持 neutral pose
3. 支持从 results/*.npy 里读取某个 grasp 的 hand_pose / qpos 后再看点分布
4. 可选显示 surface points（白色）用于对照 E_pen 实际采样面
5. 可选叠加 object mesh

示例：
python visualize_o7_red_green_points_v1.py --device cuda
python visualize_o7_red_green_points_v1.py --results_npy ../data/experiments/xxx/results/core-xxx.npy --idx 0 --auto_center
python visualize_o7_red_green_points_v1.py --exp_name backto_best_oldinit_v2 --object_code core-cellphone-xxx --idx 3 --show_object --auto_center
"""

import os
import argparse
import numpy as np
import torch
import trimesh
import transforms3d.euler


def build_neutral_pose(hand, device):
    pose = np.zeros(3 + 6 + hand.n_dofs, dtype=np.float32)
    pose[3] = 1.0
    pose[7] = 1.0
    return torch.from_numpy(pose).to(device).unsqueeze(0)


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
    R = transforms3d.euler.euler2mat(float(euler[0]), float(euler[1]), float(euler[2]), axes="sxyz")
    rot6d = R[:, :2].reshape(-1).astype(np.float32)
    joints = np.array([qpos_dict[n] for n in joint_names], dtype=np.float32)
    hand_pose_np = np.concatenate([trans, rot6d, joints], axis=0)
    return torch.from_numpy(hand_pose_np)


def make_pointcloud(points_xyz, rgba):
    pts = np.asarray(points_xyz, dtype=np.float32).reshape(-1, 3)
    if pts.shape[0] == 0:
        return None
    colors = np.tile(np.asarray(rgba, dtype=np.uint8)[None, :], (pts.shape[0], 1))
    return trimesh.points.PointCloud(pts, colors=colors)


def build_hand_meshes_from_hand_model(hand_model, batch_index=0, alpha=90):
    geoms = []
    for link_name, link_data in hand_model.mesh.items():
        verts = hand_model.current_status[link_name].transform_points(link_data["vertices"])
        if verts.ndim == 3:
            verts = verts[batch_index]
        verts = verts @ hand_model.global_rotation[batch_index].T + hand_model.global_translation[batch_index]
        verts = verts.detach().cpu().numpy()
        faces = link_data["faces"].detach().cpu().numpy()
        mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        mesh.visual.face_colors = np.tile(
            np.array([190, 190, 190, np.clip(alpha, 0, 255)], dtype=np.uint8),
            (len(mesh.faces), 1)
        )
        geoms.append((link_name, mesh))
    return geoms


def resolve_results_npy(project_root, exp_name=None, object_code=None, results_npy=None):
    if results_npy is not None:
        return os.path.abspath(results_npy)
    if exp_name is None or object_code is None:
        return None
    p = os.path.join(project_root, "..", "data", "experiments", exp_name, "results", f"{object_code}.npy")
    p = os.path.normpath(p)
    return p if os.path.exists(p) else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=None)
    parser.add_argument("--project_root", type=str, default=None)
    parser.add_argument("--contact_json", type=str, default=None)
    parser.add_argument("--penetration_json", type=str, default=None)

    parser.add_argument("--results_npy", type=str, default=None)
    parser.add_argument("--exp_name", type=str, default=None)
    parser.add_argument("--object_code", type=str, default=None)
    parser.add_argument("--idx", type=int, default=0)

    parser.add_argument("--show_hand", action="store_true")
    parser.add_argument("--show_contact", action="store_true")
    parser.add_argument("--show_penetration", action="store_true")
    parser.add_argument("--show_surface", action="store_true")
    parser.add_argument("--show_object", action="store_true")
    parser.add_argument("--surface_stride", type=int, default=4)
    parser.add_argument("--hand_alpha", type=int, default=90)
    parser.add_argument("--obj_alpha", type=int, default=140)
    parser.add_argument("--auto_center", action="store_true")

    args = parser.parse_args()

    if args.project_root is None:
        root = os.getcwd()
    else:
        root = os.path.abspath(args.project_root)

    if args.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")

    mjcf_path = os.path.join(root, "mjcf", "o7_right", "o7_right_mjcf.xml")
    mesh_dir = os.path.join(root, "mjcf", "o7_right", "meshes")
    contact_json = args.contact_json or os.path.join(root, "mjcf", "o7_right", "contact_points_o7.json")
    penetration_json = args.penetration_json or os.path.join(root, "mjcf", "o7_right", "penetration_points_o7.json")

    from utils.hand_model import HandModel
    hand_model = HandModel(
        mjcf_path=mjcf_path,
        mesh_path=mesh_dir,
        contact_points_path=contact_json,
        penetration_points_path=penetration_json,
        n_surface_points=8000,
        device=str(device),
    )

    results_npy = resolve_results_npy(root, args.exp_name, args.object_code, args.results_npy)

    if results_npy is not None:
        data = np.load(results_npy, allow_pickle=True)
        idx = int(np.clip(args.idx, 0, len(data) - 1))
        grasp = data[idx]
        if "hand_pose" in grasp:
            hand_pose = torch.from_numpy(grasp["hand_pose"]).float().unsqueeze(0).to(device)
        else:
            hand_pose = build_hand_pose_from_qpos(grasp["qpos"]).float().unsqueeze(0).to(device)
        obj_scale = float(grasp.get("scale", 1.0))
        object_code = args.object_code if args.object_code is not None else os.path.basename(results_npy).replace(".npy", "")
        print(f"✅ Loaded grasp idx={idx} from {results_npy}")
    else:
        hand_pose = build_neutral_pose(hand_model, device)
        obj_scale = 1.0
        object_code = args.object_code
        print("✅ Using neutral hand pose")

    hand_model.set_parameters(hand_pose, contact_point_indices=None)

    if not args.show_hand and not args.show_contact and not args.show_penetration and not args.show_surface:
        args.show_hand = True
        args.show_contact = True
        args.show_penetration = True

    scene = trimesh.Scene()
    scene.add_geometry(trimesh.creation.axis(axis_length=0.06, axis_radius=0.0018, origin_size=0.0001))

    if args.show_hand:
        for name, geom in build_hand_meshes_from_hand_model(hand_model, 0, alpha=args.hand_alpha):
            scene.add_geometry(geom, geom_name=f"mesh_{name}")

    if args.show_contact:
        cp = hand_model.get_contact_candidates()[0].detach().cpu().numpy()
        pc = make_pointcloud(cp, rgba=(0, 255, 0, 255))
        if pc is not None:
            scene.add_geometry(pc, geom_name="contact_points_green")
        print(f"[INFO] green contact points: {0 if cp is None else len(cp)}")

    if args.show_penetration:
        pp = hand_model.get_penetraion_keypoints()[0].detach().cpu().numpy()
        pc = make_pointcloud(pp, rgba=(255, 0, 0, 255))
        if pc is not None:
            scene.add_geometry(pc, geom_name="penetration_points_red")
        print(f"[INFO] red penetration points: {0 if pp is None else len(pp)}")

    if args.show_surface:
        sp = hand_model.get_surface_points()[0].detach().cpu().numpy()
        if args.surface_stride > 1:
            sp = sp[::args.surface_stride]
        pc = make_pointcloud(sp, rgba=(245, 245, 245, 140))
        if pc is not None:
            scene.add_geometry(pc, geom_name="surface_points_white")
        print(f"[INFO] white surface points: {0 if sp is None else len(sp)}")

    if args.show_object and object_code is not None:
        obj_mesh_path = os.path.normpath(os.path.join(root, "..", "data", "meshdata", object_code, "coacd", "decomposed.obj"))
        if os.path.exists(obj_mesh_path):
            obj_mesh = trimesh.load(obj_mesh_path, force="mesh", process=False)
            obj_mesh.apply_scale(obj_scale)
            obj_mesh.visual.face_colors = np.tile(
                np.array([120, 180, 255, np.clip(args.obj_alpha, 0, 255)], dtype=np.uint8),
                (len(obj_mesh.faces), 1)
            )
            scene.add_geometry(obj_mesh, geom_name="object_mesh")
            print(f"[INFO] object mesh loaded: {object_code}")
        else:
            print(f"[WARN] object mesh not found: {obj_mesh_path}")

    if args.auto_center:
        all_pts = []
        for geom in scene.geometry.values():
            if hasattr(geom, "vertices"):
                all_pts.append(np.asarray(geom.vertices, dtype=np.float32))
            elif isinstance(geom, trimesh.points.PointCloud):
                all_pts.append(np.asarray(geom.vertices, dtype=np.float32))
        if len(all_pts) > 0:
            center = np.concatenate(all_pts, axis=0).mean(axis=0)
            for geom in scene.geometry.values():
                if hasattr(geom, "apply_translation"):
                    geom.apply_translation(-center)
            print(f"[auto_center] translated scene by {-center}")

    print("🚀 opening trimesh viewer...")
    scene.show()


if __name__ == "__main__":
    main()
