# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-

# """
# filter_o7_by_instance.py (Synced with o7_init_sync)

# 用途：
# - 默认实验名更新为 "o7_init_sync"
# """

# import os
# import csv
# import argparse
# import numpy as np
# import torch
# import trimesh
# import transforms3d.euler


# def _min_dist_kdtree(A: np.ndarray, B: np.ndarray) -> float:
#     try:
#         from scipy.spatial import cKDTree
#         tree = cKDTree(B)
#         d, _ = tree.query(A, k=1, workers=-1)
#         return float(np.min(d))
#     except Exception:
#         diff = A[:, None, :] - B[None, :, :]
#         dist = np.linalg.norm(diff, axis=2)
#         return float(dist.min())


# def approximate_min_vertex_distance(hand_mesh: trimesh.Trimesh,
#                                     obj_mesh: trimesh.Trimesh,
#                                     max_samples_hand: int = 6000,
#                                     max_samples_obj: int = 6000) -> float:
#     hv = np.asarray(hand_mesh.vertices, dtype=np.float32)
#     ov = np.asarray(obj_mesh.vertices, dtype=np.float32)
#     if hv.shape[0] == 0 or ov.shape[0] == 0:
#         return float("inf")

#     if hv.shape[0] > max_samples_hand:
#         idx = np.linspace(0, hv.shape[0] - 1, max_samples_hand).astype(int)
#         hv = hv[idx]
#     if ov.shape[0] > max_samples_obj:
#         idx = np.linspace(0, ov.shape[0] - 1, max_samples_obj).astype(int)
#         ov = ov[idx]

#     return _min_dist_kdtree(hv, ov)


# def main():
#     parser = argparse.ArgumentParser()
#     # [修改点] 默认实验名更新为 o7_init_sync
#     parser.add_argument("--exp_name", type=str, default="o7_init_sync")
#     parser.add_argument("--object_code", type=str, default="sem-Bottle-437678d4bc6be981c8724d5673a063a6")

#     parser.add_argument("--max_dist", type=float, default=0.03, help="approx_min_dist 阈值（米）")
#     parser.add_argument("--max_e_pen", type=float, default=0.05, help="E_pen 阈值（建议 0.02~0.08 之间调）")

#     parser.add_argument("--use_e_dis", action="store_true", help="同时使用 E_dis 过滤")
#     parser.add_argument("--max_e_dis", type=float, default=0.012, help="E_dis 阈值（use_e_dis 时生效）")

#     args = parser.parse_args()

#     this_dir = os.path.dirname(os.path.abspath(__file__))          
#     repo_root = os.path.dirname(this_dir)                          
#     device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
#     print("device:", device)

#     # 1) 结果文件
#     in_path = os.path.join(repo_root, "data", "experiments", args.exp_name, "latest", "results",
#                            args.object_code + ".npy")
#     if not os.path.exists(in_path):
#         raise FileNotFoundError(f"找不到结果文件: {in_path}")

#     print("✅ 读取结果文件:", in_path)
#     print("✅ 文件修改时间:", __import__("time").strftime("%Y-%m-%d %H:%M:%S", __import__("time").localtime(os.path.getmtime(in_path))))

#     data_list = np.load(in_path, allow_pickle=True)
#     print("原始抓取数量:", len(data_list))

#     # 2) HandModelMJCFLite
#     from utils.hand_model_lite import HandModelMJCFLite
#     mjcf_path = os.path.join(this_dir, "mjcf", "o7_right", "o7_right_mjcf.xml")
#     mesh_dir = os.path.join(this_dir, "mjcf", "o7_right", "meshes")
#     hand_lite = HandModelMJCFLite(mjcf_path=mjcf_path, mesh_path=mesh_dir, device=device)

#     # 3) 物体 mesh
#     obj_mesh_path = os.path.join(repo_root, "data", "meshdata", args.object_code, "coacd", "decomposed.obj")
#     if not os.path.exists(obj_mesh_path):
#         raise FileNotFoundError(f"找不到物体 mesh: {obj_mesh_path}")
#     obj_mesh_base = trimesh.load(obj_mesh_path, force="mesh", process=False)
#     print("物体 mesh 顶点数:", len(obj_mesh_base.vertices))

#     # 输出
#     out_dir = os.path.join(repo_root, "data", "experiments", args.exp_name, "latest", "results")
#     out_path = os.path.join(out_dir, args.object_code + "_close.npy")
#     report_csv = os.path.join(out_dir, args.object_code + "_filter_report.csv")

#     kept = []
#     rows = []

#     translation_names = ['WRJTx', 'WRJTy', 'WRJTz']
#     rot_names = ['WRJRx', 'WRJRy', 'WRJRz']
#     joint_names = [
#         'thumb_cmc_roll', 'thumb_cmc_yaw', 'thumb_cmc_pitch',
#         'thumb_mcp', 'thumb_ip',
#         'index_mcp_pitch', 'index_pip', 'index_dip',
#         'middle_mcp_pitch', 'middle_pip', 'middle_dip',
#         'ring_mcp_pitch', 'ring_pip', 'ring_dip',
#         'pinky_mcp_pitch', 'pinky_pip', 'pinky_dip'
#     ]

#     for idx, g in enumerate(data_list):
#         qpos = g["qpos"]
#         scale = float(g.get("scale", 1.0))

#         e_pen = float(g.get("E_pen", 0.0))
#         e_dis = float(g.get("E_dis", 0.0)) if ("E_dis" in g) else None

#         # build hand_pose
#         trans = np.array([qpos[n] for n in translation_names], dtype=np.float32)
#         euler = np.array([qpos[n] for n in rot_names], dtype=np.float32)
#         R = transforms3d.euler.euler2mat(float(euler[0]), float(euler[1]), float(euler[2]), axes='sxyz')
#         rot6d = R[:, :2].reshape(-1).astype(np.float32)
#         joints = np.array([qpos[n] for n in joint_names], dtype=np.float32)
#         hand_pose = np.concatenate([trans, rot6d, joints], axis=0).astype(np.float32)

#         hand_pose_t = torch.from_numpy(hand_pose).to(device).unsqueeze(0)
#         hand_lite.set_parameters(hand_pose_t)
#         hand_mesh = hand_lite.get_trimesh_data(0)

#         # object scaled
#         obj_mesh = obj_mesh_base.copy()
#         obj_mesh.apply_scale(scale)

#         approx = approximate_min_vertex_distance(hand_mesh, obj_mesh)

#         keep = (approx <= args.max_dist) and (e_pen <= args.max_e_pen)
#         if args.use_e_dis:
#             keep = keep and (e_dis is not None) and (e_dis <= args.max_e_dis)

#         print(f"idx {idx:2d}: approx_min_dist={approx:8.6f} m, E_pen={e_pen:8.3f}"
#               + (f", E_dis={e_dis:8.3f}" if e_dis is not None else "")
#               + f" -> {'KEEP' if keep else 'DROP'}")

#         rows.append([idx, approx, e_pen, e_dis if e_dis is not None else "", scale, "KEEP" if keep else "DROP"])
#         if keep:
#             kept.append(g)

#     kept = np.array(kept, dtype=object)
#     np.save(out_path, kept)

#     with open(report_csv, "w", newline="") as f:
#         w = csv.writer(f)
#         w.writerow(["idx", "approx_min_dist(m)", "E_pen", "E_dis", "scale", "decision"])
#         w.writerows(rows)

#     print("\n保留下来的抓取数量:", len(kept), "/", len(data_list))
#     print("已保存到:", out_path)
#     print("过滤报告:", report_csv)


# if __name__ == "__main__":
#     main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
filter_o7_by_instance.py (Synced with o7_init_sync)

用途：
- 默认实验名 updated to "o7_init_sync"
- [Update] 放宽 max_dist 到 0.08 (避免误杀)
- [Update] 收紧 max_e_pen 到 0.005 (因为现在 SDF 准了)
- [Update] 默认开启 E_dis 过滤 (0.02)
- [Update] 结果按 E_fc 排序 (质量优先)
"""

import os
import csv
import argparse
import numpy as np
import torch
import trimesh
import transforms3d.euler


def _min_dist_kdtree(A: np.ndarray, B: np.ndarray) -> float:
    try:
        from scipy.spatial import cKDTree
        tree = cKDTree(B)
        d, _ = tree.query(A, k=1, workers=-1)
        return float(np.min(d))
    except Exception:
        diff = A[:, None, :] - B[None, :, :]
        dist = np.linalg.norm(diff, axis=2)
        return float(dist.min())


def approximate_min_vertex_distance(hand_mesh: trimesh.Trimesh,
                                    obj_mesh: trimesh.Trimesh,
                                    max_samples_hand: int = 6000,
                                    max_samples_obj: int = 6000) -> float:
    hv = np.asarray(hand_mesh.vertices, dtype=np.float32)
    ov = np.asarray(obj_mesh.vertices, dtype=np.float32)
    if hv.shape[0] == 0 or ov.shape[0] == 0:
        return float("inf")

    if hv.shape[0] > max_samples_hand:
        idx = np.linspace(0, hv.shape[0] - 1, max_samples_hand).astype(int)
        hv = hv[idx]
    if ov.shape[0] > max_samples_obj:
        idx = np.linspace(0, ov.shape[0] - 1, max_samples_obj).astype(int)
        ov = ov[idx]

    return _min_dist_kdtree(hv, ov)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_name", type=str, default="o7_init_sync")
    parser.add_argument("--object_code", type=str, default="sem-Bottle-437678d4bc6be981c8724d5673a063a6")

    # [优化 1] 放宽距离阈值，不要因为手掌离得远就杀掉好的指尖抓取 (0.03 -> 0.08)
    parser.add_argument("--max_dist", type=float, default=0.08, help="approx_min_dist 阈值（米）")
    
    # [优化 2] 严格卡穿透 (因为现在的 E_pen 很准了) (0.05 -> 0.005)
    parser.add_argument("--max_e_pen", type=float, default=0.005, help="E_pen 阈值")

    # [优化 3] 默认开启 E_dis 过滤，并放宽阈值
    # 使用 --disable_e_dis 来关闭它
    parser.add_argument("--disable_e_dis", action="store_true", help="关闭 E_dis 过滤")
    parser.add_argument("--max_e_dis", type=float, default=0.02, help="E_dis 阈值（默认开启）")

    args = parser.parse_args()

    # 逻辑转换
    use_e_dis = not args.disable_e_dis

    this_dir = os.path.dirname(os.path.abspath(__file__))          
    repo_root = os.path.dirname(this_dir)                          
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    # 1) 结果文件
    in_path = os.path.join(repo_root, "data", "experiments", args.exp_name, "latest", "results",
                           args.object_code + ".npy")
    if not os.path.exists(in_path):
        raise FileNotFoundError(f"找不到结果文件: {in_path}")

    print("✅ 读取结果文件:", in_path)
    print("✅ 文件修改时间:", __import__("time").strftime("%Y-%m-%d %H:%M:%S", __import__("time").localtime(os.path.getmtime(in_path))))

    data_list = np.load(in_path, allow_pickle=True)
    print("原始抓取数量:", len(data_list))

    # 2) HandModelMJCFLite
    from utils.hand_model_lite import HandModelMJCFLite
    mjcf_path = os.path.join(this_dir, "mjcf", "o7_right", "o7_right_mjcf.xml")
    mesh_dir = os.path.join(this_dir, "mjcf", "o7_right", "meshes")
    hand_lite = HandModelMJCFLite(mjcf_path=mjcf_path, mesh_path=mesh_dir, device=device)

    # 3) 物体 mesh
    obj_mesh_path = os.path.join(repo_root, "data", "meshdata", args.object_code, "coacd", "decomposed.obj")
    if not os.path.exists(obj_mesh_path):
        raise FileNotFoundError(f"找不到物体 mesh: {obj_mesh_path}")
    obj_mesh_base = trimesh.load(obj_mesh_path, force="mesh", process=False)
    print("物体 mesh 顶点数:", len(obj_mesh_base.vertices))

    # 输出
    out_dir = os.path.join(repo_root, "data", "experiments", args.exp_name, "latest", "results")
    out_path = os.path.join(out_dir, args.object_code + "_close.npy")
    report_csv = os.path.join(out_dir, args.object_code + "_filter_report.csv")

    kept = []
    rows = []

    translation_names = ['WRJTx', 'WRJTy', 'WRJTz']
    rot_names = ['WRJRx', 'WRJRy', 'WRJRz']
    joint_names = [
        'thumb_cmc_roll', 'thumb_cmc_yaw', 'thumb_cmc_pitch',
        'thumb_mcp', 'thumb_ip',
        'index_mcp_pitch', 'index_pip', 'index_dip',
        'middle_mcp_pitch', 'middle_pip', 'middle_dip',
        'ring_mcp_pitch', 'ring_pip', 'ring_dip',
        'pinky_mcp_pitch', 'pinky_pip', 'pinky_dip'
    ]

    print(f"过滤条件: Dist < {args.max_dist}m, E_pen < {args.max_e_pen}, E_dis < {args.max_e_dis} (Enabled={use_e_dis})")

    for idx, g in enumerate(data_list):
        qpos = g["qpos"]
        scale = float(g.get("scale", 1.0))

        e_pen = float(g.get("E_pen", 0.0))
        e_dis = float(g.get("E_dis", 0.0)) if ("E_dis" in g) else None

        # build hand_pose
        trans = np.array([qpos[n] for n in translation_names], dtype=np.float32)
        euler = np.array([qpos[n] for n in rot_names], dtype=np.float32)
        R = transforms3d.euler.euler2mat(float(euler[0]), float(euler[1]), float(euler[2]), axes='sxyz')
        rot6d = R[:, :2].reshape(-1).astype(np.float32)
        joints = np.array([qpos[n] for n in joint_names], dtype=np.float32)
        hand_pose = np.concatenate([trans, rot6d, joints], axis=0).astype(np.float32)

        hand_pose_t = torch.from_numpy(hand_pose).to(device).unsqueeze(0)
        hand_lite.set_parameters(hand_pose_t)
        hand_mesh = hand_lite.get_trimesh_data(0)

        # object scaled
        obj_mesh = obj_mesh_base.copy()
        obj_mesh.apply_scale(scale)

        approx = approximate_min_vertex_distance(hand_mesh, obj_mesh)

        keep = (approx <= args.max_dist) and (e_pen <= args.max_e_pen)
        if use_e_dis:
            keep = keep and (e_dis is not None) and (e_dis <= args.max_e_dis)

        print(f"idx {idx:2d}: approx_min_dist={approx:8.6f} m, E_pen={e_pen:8.3f}"
              + (f", E_dis={e_dis:8.3f}" if e_dis is not None else "")
              + f" -> {'KEEP' if keep else 'DROP'}")

        rows.append([idx, approx, e_pen, e_dis if e_dis is not None else "", scale, "KEEP" if keep else "DROP"])
        if keep:
            kept.append(g)

    # [优化 4] 按 E_fc 从小到大排序 (抓取质量)
    if len(kept) > 0:
        kept.sort(key=lambda x: float(x.get('E_fc', 1e9)))
        print(f"已按 E_fc 排序，最优抓取在 index 0 (E_fc={float(kept[0].get('E_fc', -1)):.4f})")

    kept_np = np.array(kept, dtype=object)
    np.save(out_path, kept_np)

    with open(report_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "approx_min_dist(m)", "E_pen", "E_dis", "scale", "decision"])
        w.writerows(rows)

    print("\n保留下来的抓取数量:", len(kept), "/", len(data_list))
    print("已保存到:", out_path)
    print("过滤报告:", report_csv)


if __name__ == "__main__":
    main()