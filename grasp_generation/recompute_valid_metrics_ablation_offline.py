#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
recompute_valid_only_metrics_ablation.py

作用：
- 仅基于 validate_results/*.npy 中已经通过验证的 grasp（valid subset）
  离线重算消融实验的辅助指标，不重跑优化，不重跑 Isaac。
- 适用于以下 4 个实验目录：
    Synergy_Full_20260302_100247
    wo_Syn_20260321_095234
    wo_Opp_20260317_155302
    wo_Thumb_20260324_215643

统一口径：
- Success Rate：n_valid / n_raw
- Valid-Q1：只在 validated subset 上计算
- Valid-Thumb Participation：只在 validated subset 上计算
- Valid-Synergy Error：只在 validated subset 上计算
- Valid-Penetration Depth：只在 validated subset 上计算

特别说明：
1) 不再使用 results/*_metrics.json 里的 pre-validation 指标。
2) validate_results/*.npy 没有保存 optimization 时的 contact_point_indices，
   所以 Q1 / thumb 无法精确复原原始 main_o7.py 那套“被选中接触点”定义。
3) 本脚本改为：
   - 对 validated pose
   - 重放 validate_grasps.py 的几何修正（默认开启）
   - 对每个 link 找最近接触 proxy
   - 用 5 mm / 3 mm 阈值重算 valid-only Q1 / thumb
4) 这是一套统一到 valid-only 口径的后处理指标，不与 pre-validation 指标混用。
"""

import os
import csv
import glob
import argparse
from typing import Dict, List, Tuple

import numpy as np
import torch
import transforms3d

from utils.hand_model import HandModel
from utils.object_model import ObjectModel
from utils.metric_calculator import (
    compute_pen_depth,
    compute_ferrari_canny_q1,
)

# ============================================================
# 0. 你只需要改这里
# ============================================================

METHOD_DIRS = {
    "Ours": "Synergy_Full_20260302_100247",
    "w/o Esyn": "wo_Syn_20260321_095234",
    "w/o Eopp": "wo_Opp_20260317_155302",
    "w/o Ethumb": "wo_Thumb_20260324_215643",
}

DEFAULT_DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

# 与 validate_grasps.py 保持一致的离线修正参数
THRES_CONT = 0.001
DIS_MOVE = 0.001
GRAD_MOVE = 500.0

# 与 main_o7.py 保持一致的指标阈值
Q1_DISTANCE_THRESH = 0.005       # 5 mm
THUMB_DISTANCE_THRESH = 0.003    # 3 mm

# Q1 至少需要多少个近接触点
MIN_CONTACTS_FOR_Q1 = 3


# ============================================================
# 1. 通用工具
# ============================================================

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)
    return path


def safe_mean(xs: List[float]) -> float:
    xs = [x for x in xs if x is not None and not np.isnan(x)]
    return float(np.mean(xs)) if len(xs) > 0 else float("nan")


def safe_median(xs: List[float]) -> float:
    xs = [x for x in xs if x is not None and not np.isnan(x)]
    return float(np.median(xs)) if len(xs) > 0 else float("nan")


def build_hand_pose_from_qpos(qpos_dict: dict, device: torch.device) -> torch.Tensor:
    """
    从 validate_results 里保存的 qpos 重建 hand_pose:
    [trans(3), rot6d(6), joints(17)]
    """
    translation_names = ["WRJTx", "WRJTy", "WRJTz"]
    rot_names = ["WRJRx", "WRJRy", "WRJRz"]
    joint_names = [
        "thumb_cmc_roll", "thumb_cmc_yaw", "thumb_cmc_pitch",
        "thumb_mcp", "thumb_ip",
        "index_mcp_pitch", "index_pip", "index_dip",
        "middle_mcp_pitch", "middle_pip", "middle_dip",
        "ring_mcp_pitch", "ring_pip", "ring_dip",
        "pinky_mcp_pitch", "pinky_pip", "pinky_dip",
    ]

    trans = np.array([qpos_dict[n] for n in translation_names], dtype=np.float32)
    euler = np.array([qpos_dict[n] for n in rot_names], dtype=np.float32)
    R = transforms3d.euler.euler2mat(float(euler[0]), float(euler[1]), float(euler[2]), axes="sxyz")
    rot6d = R[:, :2].reshape(-1).astype(np.float32)
    joints = np.array([qpos_dict[n] for n in joint_names], dtype=np.float32)

    hand_pose_np = np.concatenate([trans, rot6d, joints], axis=0)
    return torch.tensor(hand_pose_np, dtype=torch.float32, device=device)


def compute_synergy_error_per_sample(hand_model: HandModel) -> torch.Tensor:
    """
    返回每个 validated grasp 的 residual synergy error，越小越好。
    """
    q_mcp = hand_model.get_four_finger_mcp().float()   # (B, 4)
    q0 = hand_model.synergy_q0.to(device=q_mcp.device, dtype=torch.float32)
    P = hand_model.synergy_P.to(device=q_mcp.device, dtype=torch.float32)

    d = q_mcp - q0
    r = d - d @ P
    syn_err = (r ** 2).mean(dim=1)
    return syn_err


def parse_logged_time(exp_dir: str) -> Dict[str, float]:
    """
    从 pipeline_stats*.txt 里读取每个 object 最后一次出现的 time。
    这是唯一不属于 valid-only 的量，仅作为附带参考。
    若你后面不想在表里放 Time，可以直接不用这列。
    """
    txts = sorted(glob.glob(os.path.join(exp_dir, "pipeline_stats*.txt")))
    if len(txts) == 0:
        return {}

    time_map = {}
    log_file = txts[0]

    with open(log_file, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if "|" not in line or "%" not in line:
                continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) < 8:
                continue
            obj_code = parts[0]
            time_str = parts[7]
            try:
                time_val = float(time_str)
                time_map[obj_code] = time_val
            except Exception:
                pass

    return time_map


# ============================================================
# 2. 离线重放 validate_grasps.py 的 joint correction
# ============================================================

def replay_validate_force_correction(hand_state: torch.Tensor,
                                     scales: List[float],
                                     object_code: str,
                                     mesh_path: str,
                                     device: torch.device,
                                     thres_cont: float = THRES_CONT,
                                     dis_move: float = DIS_MOVE,
                                     grad_move: float = GRAD_MOVE) -> torch.Tensor:
    """
    离线复现 validate_grasps.py 中 not --no_force 的几何修正。
    不跑 Isaac，只重放这一步 joint correction。
    """
    batch_size = hand_state.shape[0]
    scale_tensor = torch.tensor(scales, dtype=torch.float32, device=device).reshape(1, -1)

    hand_model = HandModel(
        mjcf_path="mjcf/o7_right/o7_right_mjcf.xml",
        mesh_path="mjcf/o7_right/meshes",
        contact_points_path="mjcf/o7_right/contact_points_o7.json",
        penetration_points_path="mjcf/o7_right/penetration_points_o7.json",
        n_surface_points=8000,
        device=device,
    )
    hand_model.set_parameters(hand_state)

    object_model = ObjectModel(
        data_root_path=mesh_path,
        batch_size_each=batch_size,
        num_samples=0,
        device=device,
    )
    object_model.initialize(object_code)
    object_model.object_scale_tensor = scale_tensor

    n_links = len(hand_model.mesh)
    contact_points_hand = torch.zeros((batch_size, n_links, 3), dtype=torch.float32, device=device)
    contact_normals = torch.zeros((batch_size, n_links, 3), dtype=torch.float32, device=device)

    i_link = 0
    for link_name in hand_model.mesh:
        if len(hand_model.mesh[link_name]["surface_points"]) == 0:
            continue

        surface_points = hand_model.current_status[link_name].transform_points(
            hand_model.mesh[link_name]["surface_points"]
        )
        if 1 < batch_size != surface_points.shape[0]:
            surface_points = surface_points.expand(batch_size, -1, 3)

        surface_points = surface_points @ hand_model.global_rotation.transpose(1, 2) + hand_model.global_translation.unsqueeze(1)
        distances, normals = object_model.cal_distance(surface_points)

        nearest_point_index = distances.argmax(dim=1)
        nearest_distances = torch.gather(distances, 1, nearest_point_index.unsqueeze(1))
        nearest_points_hand = torch.gather(
            surface_points, 1,
            nearest_point_index.reshape(-1, 1, 1).expand(-1, 1, 3)
        )
        nearest_normals = torch.gather(
            normals, 1,
            nearest_point_index.reshape(-1, 1, 1).expand(-1, 1, 3)
        )

        admitted = (-nearest_distances < thres_cont).reshape(-1, 1, 1).expand(-1, 1, 3)
        contact_points_hand[:, i_link:i_link+1, :] = torch.where(
            admitted, nearest_points_hand, contact_points_hand[:, i_link:i_link+1, :]
        )
        contact_normals[:, i_link:i_link+1, :] = torch.where(
            admitted, nearest_normals, contact_normals[:, i_link:i_link+1, :]
        )
        i_link += 1

    target_points = contact_points_hand + contact_normals * dis_move
    loss = (target_points.detach().clone() - contact_points_hand).square().sum()
    loss.backward()

    with torch.no_grad():
        hand_state[:, 9:] += hand_state.grad[:, 9:] * grad_move
        if hand_state.grad is not None:
            hand_state.grad.zero_()

    return hand_state.detach()


# ============================================================
# 3. valid-only 的 per-link nearest contact proxy
# ============================================================

def build_link_nearest_proxy(hand_model: HandModel,
                             object_model: ObjectModel):
    """
    对每个 validated grasp 的每个 link，找一个 nearest contact proxy。
    不再使用 admitted 1 mm 条件做最终指标，而是把所有 link 的 nearest 距离都保留下来，
    后面分别用 5 mm / 3 mm 阈值计算 Q1 / thumb。
    """
    batch_size = hand_model.global_translation.shape[0]

    valid_link_names = []
    is_thumb_link_flags = []

    for link_name in hand_model.mesh:
        if len(hand_model.mesh[link_name]["surface_points"]) == 0:
            continue
        valid_link_names.append(link_name)
        ln = str(link_name).lower()
        is_thumb_link_flags.append("thumb" in ln)

    L = len(valid_link_names)

    nearest_points_all = [[] for _ in range(batch_size)]
    nearest_normals_all = [[] for _ in range(batch_size)]
    nearest_distances_all = [[] for _ in range(batch_size)]
    nearest_is_thumb_all = [[] for _ in range(batch_size)]

    for link_name, is_thumb_link in zip(valid_link_names, is_thumb_link_flags):
        surface_points = hand_model.current_status[link_name].transform_points(
            hand_model.mesh[link_name]["surface_points"]
        )
        if 1 < batch_size != surface_points.shape[0]:
            surface_points = surface_points.expand(batch_size, -1, 3)

        surface_points = surface_points @ hand_model.global_rotation.transpose(1, 2) + hand_model.global_translation.unsqueeze(1)
        distances, normals = object_model.cal_distance(surface_points)

        nearest_point_index = distances.argmax(dim=1)
        nearest_distances = torch.gather(distances, 1, nearest_point_index.unsqueeze(1)).squeeze(1)
        nearest_points = torch.gather(
            surface_points, 1,
            nearest_point_index.reshape(-1, 1, 1).expand(-1, 1, 3)
        ).squeeze(1)
        nearest_normals = torch.gather(
            normals, 1,
            nearest_point_index.reshape(-1, 1, 1).expand(-1, 1, 3)
        ).squeeze(1)

        for b in range(batch_size):
            nearest_points_all[b].append(nearest_points[b].detach().cpu().numpy())
            nearest_normals_all[b].append(nearest_normals[b].detach().cpu().numpy())
            nearest_distances_all[b].append(float(nearest_distances[b].item()))
            nearest_is_thumb_all[b].append(bool(is_thumb_link))

    for b in range(batch_size):
        nearest_points_all[b] = np.asarray(nearest_points_all[b], dtype=np.float32).reshape(L, 3)
        nearest_normals_all[b] = np.asarray(nearest_normals_all[b], dtype=np.float32).reshape(L, 3)
        nearest_distances_all[b] = np.asarray(nearest_distances_all[b], dtype=np.float32).reshape(L)
        nearest_is_thumb_all[b] = np.asarray(nearest_is_thumb_all[b], dtype=bool).reshape(L)

    return nearest_points_all, nearest_normals_all, nearest_distances_all, nearest_is_thumb_all


def compute_valid_q1_from_proxy(nearest_points: np.ndarray,
                                nearest_normals: np.ndarray,
                                nearest_distances: np.ndarray,
                                q1_thresh: float = Q1_DISTANCE_THRESH) -> float:
    """
    valid-only Q1:
    只使用 |distance| < 5 mm 的 link-nearest proxy points。
    """
    mask = np.abs(nearest_distances) < q1_thresh
    if int(mask.sum()) < MIN_CONTACTS_FOR_Q1:
        return 0.0

    pts = torch.tensor(nearest_points[mask], dtype=torch.float32)
    nrms = torch.tensor(nearest_normals[mask], dtype=torch.float32)
    return float(compute_ferrari_canny_q1(pts, nrms))


def compute_valid_thumb_ratio_from_proxy(nearest_distances: np.ndarray,
                                         nearest_is_thumb: np.ndarray,
                                         thumb_thresh: float = THUMB_DISTANCE_THRESH) -> float:
    """
    valid-only thumb participation:
    thumb links 中，满足 |distance| < 3 mm 的比例。
    """
    thumb_mask = nearest_is_thumb.astype(bool)
    n_thumb = int(thumb_mask.sum())
    if n_thumb == 0:
        return 0.0

    near_thumb = np.abs(nearest_distances[thumb_mask]) < thumb_thresh
    return float(np.mean(near_thumb.astype(np.float32)))


# ============================================================
# 4. 单方法处理
# ============================================================

def process_one_method(method_name: str,
                       exp_dir: str,
                       mesh_path: str,
                       out_rows_per_object: List[dict],
                       out_rows_per_grasp: List[dict],
                       replay_force: bool,
                       device: torch.device):
    results_dir = os.path.join(exp_dir, "results")
    validate_dir = os.path.join(exp_dir, "validate_results")

    if not os.path.isdir(results_dir):
        print(f"⚠️ Skip {method_name}: missing results dir")
        return
    if not os.path.isdir(validate_dir):
        print(f"⚠️ Skip {method_name}: missing validate_results dir")
        return

    logged_time_map = parse_logged_time(exp_dir)
    valid_files = sorted(glob.glob(os.path.join(validate_dir, "*.npy")))

    if len(valid_files) == 0:
        print(f"⚠️ Skip {method_name}: no validated npy")
        return

    print("\n" + "=" * 100)
    print(f"[METHOD] {method_name}")
    print(f"DIR     : {exp_dir}")
    print(f"N_FILES  : {len(valid_files)}")
    print("=" * 100)

    for vf in valid_files:
        obj_code = os.path.splitext(os.path.basename(vf))[0]
        raw_file = os.path.join(results_dir, f"{obj_code}.npy")

        if not os.path.isfile(raw_file):
            print(f"  ⚠️ Missing raw file: {obj_code}")
            continue

        valid_data = np.load(vf, allow_pickle=True)
        raw_data = np.load(raw_file, allow_pickle=True)

        n_raw = len(raw_data)
        n_valid = len(valid_data)
        success_rate = (100.0 * n_valid / n_raw) if n_raw > 0 else float("nan")

        if n_valid == 0:
            out_rows_per_object.append({
                "method": method_name,
                "object_code": obj_code,
                "n_raw": n_raw,
                "n_valid": n_valid,
                "success_rate": success_rate,
                "logged_time": logged_time_map.get(obj_code, float("nan")),
                "valid_q1_mean": float("nan"),
                "valid_q1_median": float("nan"),
                "valid_thumb_mean": float("nan"),
                "valid_thumb_median": float("nan"),
                "valid_syn_mean": float("nan"),
                "valid_syn_median": float("nan"),
                "valid_pen_depth_mean_mm": float("nan"),
                "valid_pen_depth_median_mm": float("nan"),
            })
            continue

        # ----------------------------------------------------
        # 1) validated subset -> hand_state
        # ----------------------------------------------------
        hand_states = []
        scales = []
        for item in valid_data:
            qpos = item["qpos"]
            scale = float(item["scale"])
            hand_pose = build_hand_pose_from_qpos(qpos, device)
            hand_states.append(hand_pose)
            scales.append(scale)

        hand_state = torch.stack(hand_states, dim=0).to(device)
        hand_state.requires_grad_(replay_force)

        # ----------------------------------------------------
        # 2) replay validate force correction (optional, default ON)
        # ----------------------------------------------------
        if replay_force:
            hand_state = replay_validate_force_correction(
                hand_state=hand_state,
                scales=scales,
                object_code=obj_code,
                mesh_path=mesh_path,
                device=device,
                thres_cont=THRES_CONT,
                dis_move=DIS_MOVE,
                grad_move=GRAD_MOVE,
            )

        # ----------------------------------------------------
        # 3) build final validated pose models
        # ----------------------------------------------------
        batch_size = hand_state.shape[0]

        hand_model = HandModel(
            mjcf_path="mjcf/o7_right/o7_right_mjcf.xml",
            mesh_path="mjcf/o7_right/meshes",
            contact_points_path="mjcf/o7_right/contact_points_o7.json",
            penetration_points_path="mjcf/o7_right/penetration_points_o7.json",
            n_surface_points=8000,
            device=device,
        )
        hand_model.set_parameters(hand_state)

        object_model = ObjectModel(
            data_root_path=mesh_path,
            batch_size_each=batch_size,
            num_samples=0,
            device=device,
        )
        object_model.initialize([obj_code])
        object_model.object_scale_tensor = torch.tensor(
            scales, dtype=torch.float32, device=device
        ).reshape(1, -1)

        # ----------------------------------------------------
        # 4) valid-only Q1 / thumb using link-nearest proxy
        # ----------------------------------------------------
        nearest_points_all, nearest_normals_all, nearest_distances_all, nearest_is_thumb_all = build_link_nearest_proxy(
            hand_model=hand_model,
            object_model=object_model,
        )

        q1_list = []
        thumb_list = []

        for b in range(batch_size):
            q1 = compute_valid_q1_from_proxy(
                nearest_points=nearest_points_all[b],
                nearest_normals=nearest_normals_all[b],
                nearest_distances=nearest_distances_all[b],
                q1_thresh=Q1_DISTANCE_THRESH,
            )
            thumb_ratio = compute_valid_thumb_ratio_from_proxy(
                nearest_distances=nearest_distances_all[b],
                nearest_is_thumb=nearest_is_thumb_all[b],
                thumb_thresh=THUMB_DISTANCE_THRESH,
            )
            q1_list.append(q1)
            thumb_list.append(thumb_ratio)

        # ----------------------------------------------------
        # 5) valid-only synergy error
        # ----------------------------------------------------
        syn_vec = compute_synergy_error_per_sample(hand_model).detach().cpu().numpy().tolist()

        # ----------------------------------------------------
        # 6) valid-only penetration depth
        # ----------------------------------------------------
        surf_points = hand_model.get_surface_points()
        d_surf, _ = object_model.cal_distance(surf_points)

        pen_depth_list = []
        for b in range(batch_size):
            pen_depth_list.append(compute_pen_depth(d_surf[b]))

        # ----------------------------------------------------
        # 7) per-grasp
        # ----------------------------------------------------
        for i in range(batch_size):
            out_rows_per_grasp.append({
                "method": method_name,
                "object_code": obj_code,
                "valid_index": i,
                "valid_q1": q1_list[i],
                "valid_thumb_participation": thumb_list[i],
                "valid_synergy_error": syn_vec[i],
                "valid_pen_depth_mm": pen_depth_list[i] * 1000.0,
                "n_near_contacts_q1": int((np.abs(nearest_distances_all[i]) < Q1_DISTANCE_THRESH).sum()),
                "n_near_thumb_links": int(((np.abs(nearest_distances_all[i]) < THUMB_DISTANCE_THRESH) & nearest_is_thumb_all[i]).sum()),
            })

        # ----------------------------------------------------
        # 8) per-object
        # ----------------------------------------------------
        out_rows_per_object.append({
            "method": method_name,
            "object_code": obj_code,
            "n_raw": n_raw,
            "n_valid": n_valid,
            "success_rate": success_rate,
            "logged_time": logged_time_map.get(obj_code, float("nan")),

            "valid_q1_mean": safe_mean(q1_list),
            "valid_q1_median": safe_median(q1_list),

            "valid_thumb_mean": safe_mean(thumb_list),
            "valid_thumb_median": safe_median(thumb_list),

            "valid_syn_mean": safe_mean(syn_vec),
            "valid_syn_median": safe_median(syn_vec),

            "valid_pen_depth_mean_mm": safe_mean([x * 1000.0 for x in pen_depth_list]),
            "valid_pen_depth_median_mm": safe_median([x * 1000.0 for x in pen_depth_list]),
        })

        print(
            f"  ✅ {obj_code:50s} | valid {n_valid:3d}/{n_raw:3d} | "
            f"Q1_med={safe_median(q1_list):.4e} | "
            f"Thumb_med={safe_median(thumb_list)*100:.2f}% | "
            f"Syn_med={safe_median(syn_vec):.4e}"
        )


# ============================================================
# 5. 汇总输出
# ============================================================

def write_csv(path: str, rows: List[dict]):
    if len(rows) == 0:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize_by_method(rows_per_object: List[dict]) -> List[dict]:
    methods = sorted(set(r["method"] for r in rows_per_object))
    summary = []

    for m in methods:
        rows = [r for r in rows_per_object if r["method"] == m]

        summary.append({
            "method": m,
            "n_objects": len(rows),
            "mean_success_rate": safe_mean([r["success_rate"] for r in rows]),
            "mean_logged_time": safe_mean([r["logged_time"] for r in rows]),

            # 推荐优先用这一组：每个 object 内先取 valid subset 的 median，再 across objects 取 mean
            "mean_of_object_valid_q1_median": safe_mean([r["valid_q1_median"] for r in rows]),
            "mean_of_object_valid_thumb_median": safe_mean([r["valid_thumb_median"] for r in rows]),
            "mean_of_object_valid_syn_median": safe_mean([r["valid_syn_median"] for r in rows]),
            "mean_of_object_valid_pen_depth_median_mm": safe_mean([r["valid_pen_depth_median_mm"] for r in rows]),

            # 也保留 mean-based 版本，供你自己比较稳定性
            "mean_of_object_valid_q1_mean": safe_mean([r["valid_q1_mean"] for r in rows]),
            "mean_of_object_valid_thumb_mean": safe_mean([r["valid_thumb_mean"] for r in rows]),
            "mean_of_object_valid_syn_mean": safe_mean([r["valid_syn_mean"] for r in rows]),
            "mean_of_object_valid_pen_depth_mean_mm": safe_mean([r["valid_pen_depth_mean_mm"] for r in rows]),
        })

    return summary


# ============================================================
# 6. 主程序
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_root", type=str, default="../data/experiments")
    parser.add_argument("--mesh_path", type=str, default="../data/meshdata")
    parser.add_argument("--device", type=str, default=DEFAULT_DEVICE)
    parser.add_argument(
        "--no_replay_force_correction",
        action="store_true",
        help="Do NOT replay the offline geometry correction from validate_grasps.py"
    )
    args = parser.parse_args()

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    exp_root = os.path.abspath(args.exp_root)
    mesh_path = os.path.abspath(args.mesh_path)

    out_dir = ensure_dir(os.path.join(exp_root, "offline_recompute_valid_only_metrics_ablation"))
    print(f"Output dir : {out_dir}")
    print(f"Device     : {device}")
    print(f"Exp root   : {exp_root}")
    print(f"Mesh path  : {mesh_path}")
    print(f"Replay force correction: {not args.no_replay_force_correction}")

    rows_per_grasp = []
    rows_per_object = []

    for method_name, exp_name in METHOD_DIRS.items():
        exp_dir = os.path.join(exp_root, exp_name)
        process_one_method(
            method_name=method_name,
            exp_dir=exp_dir,
            mesh_path=mesh_path,
            out_rows_per_object=rows_per_object,
            out_rows_per_grasp=rows_per_grasp,
            replay_force=(not args.no_replay_force_correction),
            device=device,
        )

    write_csv(os.path.join(out_dir, "per_grasp_metrics.csv"), rows_per_grasp)
    write_csv(os.path.join(out_dir, "per_object_metrics.csv"), rows_per_object)

    summary_rows = summarize_by_method(rows_per_object)
    write_csv(os.path.join(out_dir, "method_summary.csv"), summary_rows)

    summary_txt = os.path.join(out_dir, "summary.txt")
    with open(summary_txt, "w", encoding="utf-8") as f:
        f.write("All metrics in this folder are VALID-ONLY metrics.\n")
        f.write("No pre-validation q1/thumb/synergy values are used.\n")
        f.write("Q1 / Thumb are recomputed from validated poses using per-link nearest contact proxy.\n")
        f.write("By default, validate_grasps.py geometry correction is replayed offline.\n\n")

        for row in summary_rows:
            f.write("=" * 90 + "\n")
            f.write(f"Method: {row['method']}\n")
            f.write(f"Objects: {row['n_objects']}\n")
            f.write(f"Mean Success Rate                       : {row['mean_success_rate']:.4f}%\n")
            f.write(f"Mean Logged Time                        : {row['mean_logged_time']:.4f}\n")
            f.write(f"Mean of Object Valid-Q1 Median          : {row['mean_of_object_valid_q1_median']:.6e}\n")
            f.write(f"Mean of Object Valid-Thumb Median       : {row['mean_of_object_valid_thumb_median']*100.0:.4f}%\n")
            f.write(f"Mean of Object Valid-SynErr Median      : {row['mean_of_object_valid_syn_median']:.6e}\n")
            f.write(f"Mean of Object Valid-PenDepth Median mm : {row['mean_of_object_valid_pen_depth_median_mm']:.6f}\n")
            f.write(f"Mean of Object Valid-Q1 Mean            : {row['mean_of_object_valid_q1_mean']:.6e}\n")
            f.write(f"Mean of Object Valid-Thumb Mean         : {row['mean_of_object_valid_thumb_mean']*100.0:.4f}%\n")
            f.write(f"Mean of Object Valid-SynErr Mean        : {row['mean_of_object_valid_syn_mean']:.6e}\n")
            f.write(f"Mean of Object Valid-PenDepth Mean mm   : {row['mean_of_object_valid_pen_depth_mean_mm']:.6f}\n")

    print("\n✅ Done.")
    print(f"Per-grasp CSV : {os.path.join(out_dir, 'per_grasp_metrics.csv')}")
    print(f"Per-object CSV: {os.path.join(out_dir, 'per_object_metrics.csv')}")
    print(f"Method summary: {os.path.join(out_dir, 'method_summary.csv')}")
    print(f"Summary TXT   : {summary_txt}")


if __name__ == "__main__":
    main()