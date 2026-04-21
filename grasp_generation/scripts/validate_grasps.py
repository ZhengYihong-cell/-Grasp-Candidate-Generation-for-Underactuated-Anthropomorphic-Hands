# """
# Last modified date: 2026.01.13 (Fixed by User Request)
# Description: validate grasps on Isaac simulator (O7) - With Relaxed Check Params
# """

# import os
# import sys

# # [CRITICAL] 添加路径以便导入 utils
# sys.path.append(os.path.realpath("."))

# # [CRITICAL] Isaac Gym 必须在 PyTorch 之前导入！
# from utils.isaac_validator import IsaacValidator

# import argparse
# import numpy as np
# import transforms3d
# import torch  # torch 必须在 isaacgym 之后
# import json

# from utils.hand_model import HandModel
# from utils.object_model import ObjectModel

# from tqdm import tqdm
# import time

# from utils.energy import _get_finger_masks
# from utils.metric_calculator import (
#     compute_pen_depth_per_grasp,
#     compute_thumb_contact_ratio_per_grasp,
#     compute_q1_per_grasp,
#     compute_synergy_error_per_grasp,
# )


# def main():
#     parser = argparse.ArgumentParser()

#     # basic
#     parser.add_argument("--gpu", default=0, type=int)
#     parser.add_argument("--val_batch", default=128, type=int)
#     parser.add_argument("--mesh_path", default="../data/meshdata", type=str)
#     parser.add_argument("--grasp_path", default="../data/experiments/o7_init_sync/latest/results", type=str)
#     parser.add_argument("--result_path", default="../data/experiments/o7_init_sync/latest/validate_results", type=str)
#     parser.add_argument("--object_code", required=True, type=str)

#     # debug
#     parser.add_argument("--index", type=int)
#     parser.add_argument("--no_force", action="store_true")

#     # contact optimization (optional, keep compatible)
#     parser.add_argument("--thres_cont", default=0.001, type=float)
#     parser.add_argument("--dis_move", default=0.001, type=float)
#     parser.add_argument("--grad_move", default=500, type=float)

#     # filtering
#     parser.add_argument("--penetration_threshold", default=0.001, type=float)
#     parser.add_argument("--max_pen_depth_thresh_mm", default=5.0, type=float)

#     # ===== new / exposed sim params =====
#     parser.add_argument("--force_scale", default=None, type=float, help="force object scale (e.g. 0.12)")
#     parser.add_argument("--hand_friction", default=3.0, type=float)
#     parser.add_argument("--obj_friction", default=3.0, type=float)
#     parser.add_argument("--sim_step", default=480, type=int)
#     parser.add_argument("--warmup_steps", default=120, type=int, help="steps for settling before measuring drop")
#     parser.add_argument("--threshold_dis", default=0.03, type=float, help="drop threshold after warmup (meters)")
#     parser.add_argument("--obj_density", default=200.0, type=float)

#     # physx contact tuning
#     parser.add_argument("--contact_offset", default=0.003, type=float)
#     parser.add_argument("--rest_offset", default=-0.001, type=float)
#     parser.add_argument("--max_depenetration_velocity", default=0.5, type=float)

#     # hand servo
#     parser.add_argument("--stiffness", default=4000.0, type=float)
#     parser.add_argument("--damping", default=50.0, type=float)
#     parser.add_argument("--effort", default=10000.0, type=float)
    
#     # [FIXED] Added missing relaxed check arguments
#     parser.add_argument("--vel_lin_thresh", default=0.20, type=float)
#     parser.add_argument("--vel_ang_thresh", default=3.0, type=float)
#     parser.add_argument("--min_contact_ratio", default=0.10, type=float)
#     parser.add_argument("--min_contact_bodies", default=3, type=int)
#     parser.add_argument("--max_dist_drift", default=0.05, type=float)

#     # randomized perturbation
#     parser.add_argument("--enable_perturb", action="store_true")
#     parser.add_argument("--perturb_eval_step", default=20, type=int)
#     parser.add_argument("--perturb_linvel", default=0.06, type=float)
#     parser.add_argument("--perturb_angvel", default=0.60, type=float)
#     parser.add_argument("--perturb_seed", default=0, type=int)

#     args = parser.parse_args()

#     # ======== 【抓鬼代码】 ========
#     print("\n" + "!"*40)
#     print(f"🔍 [DEBUG CHECK] 现在的模式: {'单独(Single)' if args.index is not None else '批量(Batch)'}")
#     print(f"🔍 [DEBUG CHECK] 摩擦力 (Friction): {args.hand_friction}")
#     print(f"🔍 [DEBUG CHECK] 弹开速度 (Max Depen Vel): {args.max_depenetration_velocity}")
#     print(f"🔍 [DEBUG CHECK] 仿真步数 (Sim Step) [原始]: {args.sim_step}")

#     print(f"🔍 [DEBUG CHECK] 随机扰动模式: {args.enable_perturb}")
#     if args.enable_perturb:
#         print(f"🔍 [DEBUG CHECK] 扰动注入步: {args.perturb_eval_step}")
#         print(f"🔍 [DEBUG CHECK] 扰动线速度上限: {args.perturb_linvel}")
#         print(f"🔍 [DEBUG CHECK] 扰动角速度上限: {args.perturb_angvel}")
    
#     # 模拟代码里的逻辑看看最终步数是多少
#     # final_sim_step = args.sim_step if args.index is not None else max(args.sim_step, 2000)
#     # print(f"🔍 [DEBUG CHECK] 仿真步数 (Sim Step) [最终执行]: {final_sim_step}")
#     print(f"🔍 [DEBUG CHECK] 仿真步数 (Sim Step) [最终执行]: {args.sim_step}")
#     print("!"*40 + "\n")
#     # ============================

#     translation_names = ["WRJTx", "WRJTy", "WRJTz"]
#     rot_names = ["WRJRx", "WRJRy", "WRJRz"]

#     joint_names = [
#         "thumb_cmc_roll", "thumb_cmc_yaw", "thumb_cmc_pitch",
#         "thumb_mcp", "thumb_ip",
#         "index_mcp_pitch", "index_pip", "index_dip",
#         "middle_mcp_pitch", "middle_pip", "middle_dip",
#         "ring_mcp_pitch", "ring_pip", "ring_dip",
#         "pinky_mcp_pitch", "pinky_pip", "pinky_dip",
#     ]

#     os.environ.pop("CUDA_VISIBLE_DEVICES", None)
#     os.makedirs(args.result_path, exist_ok=True)

#     # ------------------ 数据加载 ------------------
#     data_dict = np.load(os.path.join(args.grasp_path, args.object_code + ".npy"), allow_pickle=True)
#     batch_size = data_dict.shape[0]

#     # Optional: force stage (your existing logic; kept for compatibility)
#     if not args.no_force:
#         device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
#         hand_state = []
#         scale_tensor = []

#         for i in range(batch_size):
#             qpos = data_dict[i]["qpos"]
#             scale = data_dict[i]["scale"]
#             rot = np.array(transforms3d.euler.euler2mat(*[qpos[name] for name in rot_names]))
#             rot = rot[:, :2].T.ravel().tolist()
#             hand_pose = torch.tensor(
#                 [qpos[name] for name in translation_names] + rot + [qpos[name] for name in joint_names],
#                 dtype=torch.float,
#                 device=device,
#             )
#             hand_state.append(hand_pose)
#             scale_tensor.append(scale)

#         hand_state = torch.stack(hand_state).to(device).requires_grad_()
#         scale_tensor = torch.tensor(scale_tensor).reshape(1, -1).to(device)

#         hand_model = HandModel(
#             mjcf_path="mjcf/o7_right/o7_right_mjcf.xml",
#             mesh_path="mjcf/o7_right/meshes",
#             contact_points_path="mjcf/o7_right/contact_points_o7.json",
#             penetration_points_path="mjcf/o7_right/penetration_points_o7.json",
#             n_surface_points=8000,
#             device=device,
#         )
#         hand_model.set_parameters(hand_state)

#         object_model = ObjectModel(
#             data_root_path=args.mesh_path,
#             batch_size_each=batch_size,
#             num_samples=0,
#             device=device,
#         )
#         object_model.initialize(args.object_code)
#         object_model.object_scale_tensor = scale_tensor

#         n_links = len(hand_model.mesh)
#         contact_points_hand = torch.zeros((batch_size, n_links, 3), device=device)
#         contact_normals = torch.zeros((batch_size, n_links, 3), device=device)

#         for i, link_name in enumerate(hand_model.mesh):
#             if len(hand_model.mesh[link_name]["surface_points"]) == 0:
#                 continue
#             surface_points = hand_model.current_status[link_name].transform_points(
#                 hand_model.mesh[link_name]["surface_points"]
#             ).expand(batch_size, -1, 3)
#             surface_points = surface_points @ hand_model.global_rotation.transpose(1, 2) + hand_model.global_translation.unsqueeze(1)

#             distances, normals = object_model.cal_distance(surface_points)
#             nearest_point_index = distances.argmax(dim=1)
#             nearest_distances = torch.gather(distances, 1, nearest_point_index.unsqueeze(1))
#             nearest_points_hand = torch.gather(surface_points, 1, nearest_point_index.reshape(-1, 1, 1).expand(-1, 1, 3))
#             nearest_normals = torch.gather(normals, 1, nearest_point_index.reshape(-1, 1, 1).expand(-1, 1, 3))

#             admited = (-nearest_distances < args.thres_cont).reshape(-1, 1, 1).expand(-1, 1, 3)
#             contact_points_hand[:, i:i+1, :] = torch.where(admited, nearest_points_hand, contact_points_hand[:, i:i+1, :])
#             contact_normals[:, i:i+1, :] = torch.where(admited, nearest_normals, contact_normals[:, i:i+1, :])

#         target_points = contact_points_hand + contact_normals * args.dis_move
#         loss = (target_points.detach().clone() - contact_points_hand).square().sum()
#         loss.backward()

#         with torch.no_grad():
#             hand_state[:, 9:] += hand_state.grad[:, 9:] * args.grad_move
#             hand_state.grad.zero_()

#     # ------------------ assemble arrays for sim ------------------
#     # rotations, translations, hand_poses, scale_array, E_pen_array = [], [], [], [], []
#     rotations, translations, hand_poses, scale_array, E_pen_array, max_pen_depth_mm_array = [], [], [], [], [], []

#     for i in range(batch_size):
#         qpos = data_dict[i]["qpos"]
#         rot = [qpos[name] for name in rot_names]
#         rot = transforms3d.euler.euler2quat(*rot, axes="sxyz")  # wxyz
#         rotations.append(rot)
#         translations.append(np.array([qpos[name] for name in translation_names], dtype=np.float32))
#         hand_poses.append(np.array([qpos[name] for name in joint_names], dtype=np.float32))

#         s = float(data_dict[i]["scale"])
#         if args.force_scale is not None:
#             s = float(args.force_scale)
#         scale_array.append(s)

#         E_pen_array.append(float(data_dict[i].get("E_pen", 0.0)))
#         max_pen_depth_mm_array.append(float(data_dict[i].get("max_pen_depth_mm", 1e9)))

#     rotations = np.asarray(rotations)
#     translations = np.asarray(translations)
#     hand_poses = np.asarray(hand_poses)
#     scale_array = np.asarray(scale_array, dtype=np.float32)
#     E_pen_array = np.asarray(E_pen_array, dtype=np.float32)
#     max_pen_depth_mm_array = np.asarray(max_pen_depth_mm_array, dtype=np.float32)

#     if not args.no_force:
#         # use optimized joint angles (note: validator will enforce URDF mimic)
#         hand_poses = hand_state[:, 9:].detach().cpu().numpy().astype(np.float32)

#     # ------------------ Isaac sim ------------------
#     sim_mode = "headless"
#     if args.index is not None:
#         sim_mode = "gui"

#     # [FIXED] Pass the new relaxed check arguments here
#     sim = IsaacValidator(
#         mode=sim_mode,
#         gpu=args.gpu,
#         # sim_step=args.sim_step if args.index is None else max(args.sim_step, 2000),
#         sim_step = args.sim_step,
#         warmup_steps=args.warmup_steps,
#         threshold_dis=args.threshold_dis,
#         hand_friction=args.hand_friction,
#         obj_friction=args.obj_friction,
#         obj_density=args.obj_density,
#         contact_offset=args.contact_offset,
#         rest_offset=args.rest_offset,
#         max_depenetration_velocity=args.max_depenetration_velocity,
#         stiffness=args.stiffness,
#         damping=args.damping,
#         effort=args.effort,
#         # New params
#         vel_lin_thresh=args.vel_lin_thresh,
#         vel_ang_thresh=args.vel_ang_thresh,
#         min_contact_ratio=args.min_contact_ratio,
#         min_contact_bodies=args.min_contact_bodies,
#         max_dist_drift=args.max_dist_drift,

#         enable_perturb=args.enable_perturb,
#         perturb_eval_step=args.perturb_eval_step,
#         perturb_linvel=args.perturb_linvel,
#         perturb_angvel=args.perturb_angvel,
#         perturb_seed=args.perturb_seed,
#     )

#     # load assets (O7 + object coacd)
#     sim.set_asset(
#         "mjcf/o7_right",
#         "linkerhand_o7v3_right.urdf",
#         os.path.join(args.mesh_path, args.object_code, "coacd"),
#         "coacd.urdf",
#     )

#     if args.index is not None:
#         idx = int(args.index)
#         sim.add_env_single(rotations[idx], translations[idx], hand_poses[idx], scale_array[idx], index=0)
#         res = sim.run_sim()
#         print(f"Single Simulation Result (6 dirs): {res}")
#         sim.destroy()
#         return

#     simulated = np.zeros(batch_size, dtype=np.bool_)
#     result = []

#     print(f"🚀 Starting Batch Validation for {batch_size} grasps...")
#     print(f"   - Mode: {'GUI (Single)' if args.index is not None else 'Headless (Batch)'}")
#     print(f"   - Sim Steps: {args.sim_step}")
#     print(f"   - Batch Size: {args.val_batch}")

#     offset = 0
#     num_batches = (batch_size + args.val_batch - 1) // args.val_batch
#     all_batch_stats = []
    
#     # [修改] 使用 tqdm 包装循环，显示进度条、剩余时间、速度
#     with tqdm(total=batch_size, desc="💎 Validating", unit="grasp") as pbar:
#         for _ in range(num_batches):
#             offset_ = min(offset + args.val_batch, batch_size)
#             current_batch_size = offset_ - offset

#             # 添加环境
#             for k in range(offset, offset_):
#                 sim.add_env(rotations[k], translations[k], hand_poses[k], scale_array[k])

#             # 运行仿真
#             batch_result = sim.run_sim()
#             batch_stats = sim.last_run_stats[:]   # 长度 = current_batch_size * 6

#             result.extend(batch_result)
#             all_batch_stats.extend(batch_stats)
            
#             # 重置仿真器以释放显存/状态
#             sim.reset_simulator()

#             # 重新加载资产 (Isaac Gym 的 reset 机制有时候需要重新绑定 asset，根据你之前的代码逻辑保留)
#             sim.set_asset(
#                 "mjcf/o7_right",
#                 "linkerhand_o7v3_right.urdf",
#                 os.path.join(args.mesh_path, args.object_code, "coacd"),
#                 "coacd.urdf",
#             )

#             # 更新进度条
#             pbar.update(current_batch_size)
            
#             offset = offset_

#     # offset = 0
#     # num_batches = (batch_size + args.val_batch - 1) // args.val_batch
#     # for _ in range(num_batches):
#     #     offset_ = min(offset + args.val_batch, batch_size)

#     #     # [FIXED] Re-instantiate sim for batch loop (needed if envs get reset/destroyed logic differs)
#     #     # OR simply reuse the existing `sim` instance if your logic allows.
#     #     # But based on your original code structure, you instantiate inside the loop or reuse.
#     #     # Your original code instantiated `sim` ONCE before the loop. I kept that.
#     #     # However, inside the loop you call sim.add_env. 
#     #     # CAUTION: If your utils.isaac_validator.py implementation requires re-init, please do so.
#     #     # Assuming standard usage:
        
#     #     for k in range(offset, offset_):
#     #         sim.add_env(rotations[k], translations[k], hand_poses[k], scale_array[k])

#     #     result.extend(sim.run_sim())
#     #     sim.reset_simulator()

#     #     # reload assets after reset
#     #     sim.set_asset(
#     #         "mjcf/o7_right",
#     #         "linkerhand_o7v3_right.urdf",
#     #         os.path.join(args.mesh_path, args.object_code, "coacd"),
#     #         "coacd.urdf",
#     #     )

#     #     offset = offset_

#     # ---- print 6-direction results ----
#     # print("\n" + "=" * 30 + " 6-Direction Gravity Evaluation " + "=" * 30)
#     eval_name = "6-Direction Gravity + Randomized Perturbation" if args.enable_perturb else "6-Direction Gravity Evaluation"
#     print("\n" + "=" * 30 + f" {eval_name} " + "=" * 30)
#     print(f"{'Grasp ID':<10} | {'Status':<10} | {'Details (6 Directions)':<40}")
#     print("-" * 80)

#     for i in range(batch_size):
#         grasp_results = result[i * 6:(i + 1) * 6]
#         is_valid = (sum(bool(x) for x in grasp_results) == 6)
#         simulated[i] = is_valid
#         status_str = "✅ PASS" if is_valid else "❌ FAIL"
#         details_str = str([1 if x else 0 for x in grasp_results]).replace("1", "T").replace("0", "F")
#         print(f"{i:<10} | {status_str:<10} | {details_str:<40}")

#     print("=" * 80 + "\n")

#     # ---- structured geometry audit for all raw grasps ----
#     device_geom = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

#     all_hand_pose = torch.stack([
#         torch.tensor(data_dict[i]["hand_pose"], dtype=torch.float32, device=device_geom)
#         for i in range(batch_size)
#     ], dim=0)

#     all_contact_idx = torch.stack([
#         torch.tensor(data_dict[i]["contact_point_indices"], dtype=torch.long, device=device_geom)
#         for i in range(batch_size)
#     ], dim=0)

#     all_scales = torch.tensor(
#         [float(scale_array[i]) for i in range(batch_size)],
#         dtype=torch.float32,
#         device=device_geom,
#     ).reshape(1, -1)

#     hand_model_geom = HandModel(
#         mjcf_path="mjcf/o7_right/o7_right_mjcf.xml",
#         mesh_path="mjcf/o7_right/meshes",
#         contact_points_path="mjcf/o7_right/contact_points_o7.json",
#         penetration_points_path="mjcf/o7_right/penetration_points_o7.json",
#         n_surface_points=8000,
#         device=device_geom,
#     )
#     hand_model_geom.set_parameters(all_hand_pose, all_contact_idx)

#     object_model_geom = ObjectModel(
#         data_root_path=args.mesh_path,
#         batch_size_each=batch_size,
#         num_samples=0,
#         device=device_geom,
#     )
#     object_model_geom.initialize(args.object_code)
#     object_model_geom.object_scale_tensor = all_scales

#     with torch.no_grad():
#         d_contact_all, _ = object_model_geom.cal_distance(hand_model_geom.contact_points)
#         close_mask_5mm = torch.abs(d_contact_all) < 0.005

#         masks = _get_finger_masks(hand_model_geom)
#         thumb_mask = masks["thumb"]
#         index_mask = masks["index"]
#         middle_mask = masks["middle"]
#         ring_mask = masks["ring"]
#         pinky_mask = masks["pinky"]

#         nonthumb_mask = index_mask | middle_mask | ring_mask | pinky_mask

#         thumb_close_cnt_5mm_array = (
#             (close_mask_5mm & thumb_mask).sum(dim=1).detach().cpu().numpy().astype(np.int32)
#         )

#         nonthumb_close_cnt_5mm_array = (
#             (close_mask_5mm & nonthumb_mask).sum(dim=1).detach().cpu().numpy().astype(np.int32)
#         )

#         engaged_nonthumb_fingers_array = np.stack([
#             ((close_mask_5mm & index_mask).sum(dim=1) > 0).detach().cpu().numpy().astype(np.int32),
#             ((close_mask_5mm & middle_mask).sum(dim=1) > 0).detach().cpu().numpy().astype(np.int32),
#             ((close_mask_5mm & ring_mask).sum(dim=1) > 0).detach().cpu().numpy().astype(np.int32),
#             ((close_mask_5mm & pinky_mask).sum(dim=1) > 0).detach().cpu().numpy().astype(np.int32),
#         ], axis=1).sum(axis=1)

#     # ---- filter by penetration threshold (same as repo logic) ----
#     # ---- filter by penetration + local geometry sanity ----

#     n_close_contacts_5mm_array = np.array(
#         [int(data_dict[i].get("n_close_contacts_5mm", 0)) for i in range(batch_size)],
#         dtype=np.int32,
#     )

#     estimated = (max_pen_depth_mm_array <= float(args.max_pen_depth_thresh_mm))

#     valid = simulated & estimated

#     result_matrix = np.array(result, dtype=np.uint8).reshape(batch_size, 6)

#     flags_path = os.path.join(args.result_path, args.object_code + "_validation_flags.npz")
#     np.savez(
#         flags_path,
#         gravity_pass=result_matrix,
#         simulated=simulated.astype(np.uint8),
#         estimated=estimated.astype(np.uint8),
#         valid=valid.astype(np.uint8),
#         max_pen_depth_mm=max_pen_depth_mm_array.astype(np.float32),
#         max_pen_depth_thresh_mm=np.array([float(args.max_pen_depth_thresh_mm)], dtype=np.float32),
#     )
#     print(f"💾 Validation flags saved to: {flags_path}")

#     print(
#         f"estimated: {int(estimated.sum())}/{batch_size}, "
#         f"simulated: {int(simulated.sum())}/{batch_size}, "
#         f"valid: {int(valid.sum())}/{batch_size}"
#     )

#     # ---- save validated ----
#     # ---- aggregate per-grasp validator stats over 6 directions ----
#     per_grasp_stats = []
#     for i in range(batch_size):
#         stats_6 = all_batch_stats[i * 6:(i + 1) * 6]
#         agg = {
#             "gravity_pass": [bool(s["passed"]) for s in stats_6],
#             "max_drift": float(max(s["drift"] for s in stats_6)),
#             "max_lin_vel": float(max(s["lin_vel"] for s in stats_6)),
#             "max_ang_vel": float(max(s["ang_vel"] for s in stats_6)),
#             "min_contact_bodies": int(min(s["contact_bodies"] for s in stats_6)),
#             "mean_contact_ratio": float(np.mean([s["contact_ratio"] for s in stats_6])),
#             "all_6_pass": bool(all(s["passed"] for s in stats_6)),
#         }
#         per_grasp_stats.append(agg)

#     # ---- save validated enriched results ----
#     result_list = []
#     valid_indices = np.where(valid)[0].tolist()

#     # for i in valid_indices:
#     #     new_data_dict = dict(data_dict[i])   # keep full raw entry
#     #     new_data_dict["src_idx"] = int(i)
#     #     new_data_dict["simulated"] = bool(simulated[i])
#     #     new_data_dict["estimated"] = bool(estimated[i])
#     #     new_data_dict["valid"] = True
#     #     new_data_dict["validator"] = per_grasp_stats[i]
#     #     result_list.append(new_data_dict)

#     for i in valid_indices:
#         new_data_dict = dict(data_dict[i])   # keep full raw entry
#         new_data_dict["src_idx"] = int(i)
#         new_data_dict["simulated"] = bool(simulated[i])
#         new_data_dict["estimated"] = bool(estimated[i])   # 现在语义是 max_pen_depth_mm <= tau_mm
#         new_data_dict["valid"] = True
#         new_data_dict["max_pen_depth_mm"] = float(max_pen_depth_mm_array[i])
#         new_data_dict["max_pen_depth_thresh_mm"] = float(args.max_pen_depth_thresh_mm)
#         new_data_dict["validator"] = per_grasp_stats[i]
#         result_list.append(new_data_dict)

#     # ---- recompute validated-only metrics on successful grasps ----
#     valid_metrics_summary = {
#         "metric_stage": "validated_only",
#         "n_valid": int(len(valid_indices)),
#         "q1_mean": None,
#         "q1_median": None,
#         "thumb_contact_mean": None,
#         "thumb_contact_median": None,
#         "synergy_err_mean": None,
#         "synergy_err_median": None,
#         "pen_depth_mean": None,
#         "pen_depth_median": None,
#     }

#     if len(valid_indices) > 0:
#         device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

#         val_hand_pose = torch.stack([
#             torch.tensor(data_dict[i]["hand_pose"], dtype=torch.float32, device=device)
#             for i in valid_indices
#         ], dim=0)

#         val_contact_idx = torch.stack([
#             torch.tensor(data_dict[i]["contact_point_indices"], dtype=torch.long, device=device)
#             for i in valid_indices
#         ], dim=0)

#         val_scales = torch.tensor(
#             [float(scale_array[i]) for i in valid_indices],
#             dtype=torch.float32,
#             device=device,
#         ).reshape(1, -1)

#         hand_model_val = HandModel(
#             mjcf_path="mjcf/o7_right/o7_right_mjcf.xml",
#             mesh_path="mjcf/o7_right/meshes",
#             contact_points_path="mjcf/o7_right/contact_points_o7.json",
#             penetration_points_path="mjcf/o7_right/penetration_points_o7.json",
#             n_surface_points=8000,
#             device=device,
#         )
#         hand_model_val.set_parameters(val_hand_pose, val_contact_idx)

#         object_model_val = ObjectModel(
#             data_root_path=args.mesh_path,
#             batch_size_each=len(valid_indices),
#             num_samples=0,
#             device=device,
#         )
#         object_model_val.initialize(args.object_code)
#         object_model_val.object_scale_tensor = val_scales

#         with torch.no_grad():
#             surf_points = hand_model_val.get_surface_points()
#             d_surf, _ = object_model_val.cal_distance(surf_points)

#             d_contact, nrm_contact = object_model_val.cal_distance(hand_model_val.contact_points)
#             masks = _get_finger_masks(hand_model_val)
#             thumb_mask = masks["thumb"]

#             valid_pen_list = compute_pen_depth_per_grasp(d_surf).detach().cpu().tolist()
#             valid_thumb_list = compute_thumb_contact_ratio_per_grasp(
#                 d_contact, thumb_mask, threshold=0.003
#             ).detach().cpu().tolist()

#             contact_mask_5mm = torch.abs(d_contact) < 0.005
#             valid_q1_list = compute_q1_per_grasp(
#                 hand_model_val.contact_points,
#                 nrm_contact,
#                 contact_mask_5mm,
#             )
#             valid_syn_list = compute_synergy_error_per_grasp(hand_model_val)

#         for k, src_i in enumerate(valid_indices):
#             result_list[k]["q1_valid"] = float(valid_q1_list[k])
#             result_list[k]["thumb_contact_valid"] = float(valid_thumb_list[k])
#             result_list[k]["synergy_err_valid"] = float(valid_syn_list[k]) if len(valid_syn_list) > 0 else 0.0
#             result_list[k]["pen_depth_valid"] = float(valid_pen_list[k])

#         valid_metrics_summary.update(
#             {
#                 "q1_mean": float(np.mean(valid_q1_list)),
#                 "q1_median": float(np.median(valid_q1_list)),
#                 "thumb_contact_mean": float(np.mean(valid_thumb_list)),
#                 "thumb_contact_median": float(np.median(valid_thumb_list)),
#                 "synergy_err_mean": float(np.mean(valid_syn_list)) if len(valid_syn_list) > 0 else 0.0,
#                 "synergy_err_median": float(np.median(valid_syn_list)) if len(valid_syn_list) > 0 else 0.0,
#                 "pen_depth_mean": float(np.mean(valid_pen_list)),
#                 "pen_depth_median": float(np.median(valid_pen_list)),
#             }
#         )

#     save_path = os.path.join(args.result_path, args.object_code + ".npy")
#     np.save(save_path, result_list, allow_pickle=True)
#     print(f"💾 Validated results saved to: {save_path}")

#     valid_metrics_path = os.path.join(args.result_path, args.object_code + "_valid_metrics.json")
#     with open(valid_metrics_path, "w") as f:
#         json.dump(valid_metrics_summary, f, indent=4)
#     print(f"💾 Validated metrics saved to: {valid_metrics_path}")

#     sim.destroy()


# if __name__ == "__main__":
#     main()











#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
validate_grasps.py

O7 validator script with switchable validation modes:
- strict       : current project validator
- dexgraspnet  : DexGraspNet-style original validator

Important behavior:
1) Keep the current O7 force stage and O7 assets.
2) Keep the same penetration filter logic after simulation.
3) Preserve the original generated fields when saving validated grasps.
4) Additionally save validation flags / mode metadata for later analysis.
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import json
import argparse

# Isaac Gym must be imported before torch
sys.path.append(os.path.realpath("."))
from utils.isaac_validator import IsaacValidator

import numpy as np
import transforms3d
import torch
from tqdm import tqdm

from utils.hand_model import HandModel
from utils.object_model import ObjectModel


TRANSLATION_NAMES = ["WRJTx", "WRJTy", "WRJTz"]
ROT_NAMES = ["WRJRx", "WRJRy", "WRJRz"]
JOINT_NAMES = [
    "thumb_cmc_roll", "thumb_cmc_yaw", "thumb_cmc_pitch",
    "thumb_mcp", "thumb_ip",
    "index_mcp_pitch", "index_pip", "index_dip",
    "middle_mcp_pitch", "middle_pip", "middle_dip",
    "ring_mcp_pitch", "ring_pip", "ring_dip",
    "pinky_mcp_pitch", "pinky_pip", "pinky_dip",
]


def parse_args():
    parser = argparse.ArgumentParser()

    # basic
    parser.add_argument("--gpu", default=0, type=int)
    parser.add_argument("--val_batch", default=128, type=int)
    parser.add_argument("--mesh_path", default="../data/meshdata", type=str)
    parser.add_argument("--grasp_path", default="../data/experiments/o7_init_sync/results", type=str)
    parser.add_argument("--result_path", default="../data/experiments/o7_init_sync/validate_results", type=str)
    parser.add_argument("--object_code", required=True, type=str)

    # mode switch
    parser.add_argument(
        "--validation_mode",
        default="strict",
        choices=["strict", "dexgraspnet"],
        help="strict = current project validator, dexgraspnet = DexGraspNet-style original validator",
    )

    # debug
    parser.add_argument("--index", type=int)
    parser.add_argument("--no_force", action="store_true")

    # optional force stage
    parser.add_argument("--thres_cont", default=0.001, type=float)
    parser.add_argument("--dis_move", default=0.001, type=float)
    parser.add_argument("--grad_move", default=500.0, type=float)

    # penetration filter after simulation
    parser.add_argument("--penetration_threshold", default=0.001, type=float)

    # optional runtime overrides (left as None => preset comes from validation_mode)
    parser.add_argument("--force_scale", default=None, type=float)
    parser.add_argument("--hand_friction", default=None, type=float)
    parser.add_argument("--obj_friction", default=None, type=float)
    parser.add_argument("--sim_step", default=None, type=int)
    parser.add_argument("--warmup_steps", default=None, type=int)
    parser.add_argument("--threshold_dis", default=None, type=float)
    parser.add_argument("--obj_density", default=None, type=float)
    parser.add_argument("--contact_offset", default=None, type=float)
    parser.add_argument("--rest_offset", default=None, type=float)
    parser.add_argument("--max_depenetration_velocity", default=None, type=float)
    parser.add_argument("--stiffness", default=None, type=float)
    parser.add_argument("--damping", default=None, type=float)
    parser.add_argument("--effort", default=None, type=float)
    parser.add_argument("--vel_lin_thresh", default=None, type=float)
    parser.add_argument("--vel_ang_thresh", default=None, type=float)
    parser.add_argument("--min_contact_ratio", default=None, type=float)
    parser.add_argument("--min_contact_bodies", default=None, type=int)
    parser.add_argument("--max_dist_drift", default=None, type=float)

    # randomized perturbation (only meaningful for strict mode)
    parser.add_argument("--enable_perturb", action="store_true")
    parser.add_argument("--perturb_eval_step", default=20, type=int)
    parser.add_argument("--perturb_linvel", default=0.06, type=float)
    parser.add_argument("--perturb_angvel", default=0.60, type=float)
    parser.add_argument("--perturb_seed", default=0, type=int)

    return parser.parse_args()


def to_plain_dict(item):
    if isinstance(item, dict):
        return dict(item)
    if hasattr(item, "item"):
        maybe = item.item()
        if isinstance(maybe, dict):
            return dict(maybe)
    raise TypeError(f"Unsupported grasp item type: {type(item)}")


def build_force_stage(data_dict, args):
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    batch_size = data_dict.shape[0]

    hand_state = []
    scale_tensor = []

    for i in range(batch_size):
        grasp_i = to_plain_dict(data_dict[i])
        qpos = grasp_i["qpos"]
        scale = grasp_i["scale"]

        rot = np.array(transforms3d.euler.euler2mat(*[qpos[name] for name in ROT_NAMES]))
        rot = rot[:, :2].T.ravel().tolist()

        hand_pose = torch.tensor(
            [qpos[name] for name in TRANSLATION_NAMES] + rot + [qpos[name] for name in JOINT_NAMES],
            dtype=torch.float,
            device=device,
        )
        hand_state.append(hand_pose)
        scale_tensor.append(scale)

    hand_state = torch.stack(hand_state).to(device).requires_grad_()
    scale_tensor = torch.tensor(scale_tensor).reshape(1, -1).to(device)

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
        data_root_path=args.mesh_path,
        batch_size_each=batch_size,
        num_samples=0,
        device=device,
    )
    object_model.initialize(args.object_code)
    object_model.object_scale_tensor = scale_tensor

    n_links = len(hand_model.mesh)
    contact_points_hand = torch.zeros((batch_size, n_links, 3), device=device)
    contact_normals = torch.zeros((batch_size, n_links, 3), device=device)

    for i, link_name in enumerate(hand_model.mesh):
        if len(hand_model.mesh[link_name]["surface_points"]) == 0:
            continue

        surface_points = hand_model.current_status[link_name].transform_points(
            hand_model.mesh[link_name]["surface_points"]
        ).expand(batch_size, -1, 3)
        surface_points = surface_points @ hand_model.global_rotation.transpose(1, 2) + hand_model.global_translation.unsqueeze(1)

        distances, normals = object_model.cal_distance(surface_points)
        nearest_point_index = distances.argmax(dim=1)
        nearest_distances = torch.gather(distances, 1, nearest_point_index.unsqueeze(1))
        nearest_points_hand = torch.gather(
            surface_points, 1, nearest_point_index.reshape(-1, 1, 1).expand(-1, 1, 3)
        )
        nearest_normals = torch.gather(
            normals, 1, nearest_point_index.reshape(-1, 1, 1).expand(-1, 1, 3)
        )

        admited = (-nearest_distances < args.thres_cont).reshape(-1, 1, 1).expand(-1, 1, 3)
        contact_points_hand[:, i:i + 1, :] = torch.where(
            admited, nearest_points_hand, contact_points_hand[:, i:i + 1, :]
        )
        contact_normals[:, i:i + 1, :] = torch.where(
            admited, nearest_normals, contact_normals[:, i:i + 1, :]
        )

    target_points = contact_points_hand + contact_normals * args.dis_move
    loss = (target_points.detach().clone() - contact_points_hand).square().sum()
    loss.backward()

    with torch.no_grad():
        hand_state[:, 9:] += hand_state.grad[:, 9:] * args.grad_move
        hand_state.grad.zero_()

    return hand_state[:, 9:].detach().cpu().numpy().astype(np.float32)


def assemble_sim_inputs(data_dict, args):
    batch_size = data_dict.shape[0]
    rotations, translations, hand_poses, scale_array, e_pen_array = [], [], [], [], []

    for i in range(batch_size):
        grasp_i = to_plain_dict(data_dict[i])
        qpos = grasp_i["qpos"]

        rot = [qpos[name] for name in ROT_NAMES]
        rot = transforms3d.euler.euler2quat(*rot, axes="sxyz")
        rotations.append(rot)
        translations.append(np.array([qpos[name] for name in TRANSLATION_NAMES], dtype=np.float32))
        hand_poses.append(np.array([qpos[name] for name in JOINT_NAMES], dtype=np.float32))

        scale = float(grasp_i["scale"])
        if args.force_scale is not None:
            scale = float(args.force_scale)
        scale_array.append(scale)

        e_pen_array.append(float(grasp_i.get("E_pen", 0.0)))

    return (
        np.asarray(rotations),
        np.asarray(translations),
        np.asarray(hand_poses),
        np.asarray(scale_array, dtype=np.float32),
        np.asarray(e_pen_array, dtype=np.float32),
    )


def print_runtime_summary(args, sim):
    print("\n" + "=" * 72)
    print(f"Validation mode      : {args.validation_mode}")
    print(f"Run mode             : {'gui(single)' if args.index is not None else 'headless(batch)'}")
    print(f"sim_step             : {sim.sim_step}")
    print(f"warmup_steps         : {sim.warmup_steps}")
    print(f"hand_friction        : {sim.hand_friction}")
    print(f"obj_friction         : {sim.obj_friction}")
    print(f"contact_offset       : {sim.contact_offset}")
    print(f"rest_offset          : {sim.rest_offset}")
    print(f"max_depen_vel        : {sim.max_depenetration_velocity}")
    print(f"stiffness            : {sim.stiffness}")
    print(f"damping              : {sim.damping}")
    print(f"obj_density          : {sim.obj_density}")
    print(f"enable_perturb       : {args.enable_perturb}")
    print("=" * 72 + "\n")


def save_validation_flags(
    result_path,
    object_code,
    args,
    gravity_results,
    simulated,
    estimated,
    valid,
    scale_array,
):
    out_path = os.path.join(result_path, f"{object_code}_validation_flags.npz")
    np.savez(
        out_path,
        validation_mode=np.array(args.validation_mode),
        gravity_results=gravity_results.astype(np.bool_),
        simulated=simulated.astype(np.bool_),
        estimated=estimated.astype(np.bool_),
        valid=valid.astype(np.bool_),
        penetration_threshold=np.array(float(args.penetration_threshold), dtype=np.float32),
        scale_array=scale_array.astype(np.float32),
    )
    return out_path


def main():
    args = parse_args()

    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    os.makedirs(args.result_path, exist_ok=True)

    grasp_file = os.path.join(args.grasp_path, args.object_code + ".npy")
    if not os.path.exists(grasp_file):
        raise FileNotFoundError(f"Grasp file not found: {grasp_file}")

    data_dict = np.load(grasp_file, allow_pickle=True)
    batch_size = data_dict.shape[0]
    if batch_size == 0:
        print("⚠️ Empty grasp file. Saving empty validated result.")
        np.save(os.path.join(args.result_path, args.object_code + ".npy"), [], allow_pickle=True)
        return

    # optional force stage
    forced_hand_poses = None
    if not args.no_force:
        forced_hand_poses = build_force_stage(data_dict, args)

    rotations, translations, hand_poses, scale_array, e_pen_array = assemble_sim_inputs(data_dict, args)
    if forced_hand_poses is not None:
        hand_poses = forced_hand_poses

    sim_mode = "gui" if args.index is not None else "headless"
    sim = IsaacValidator(
        mode=sim_mode,
        validator_mode=args.validation_mode,
        gpu=args.gpu,
        sim_step=args.sim_step,
        warmup_steps=args.warmup_steps,
        threshold_dis=args.threshold_dis,
        hand_friction=args.hand_friction,
        obj_friction=args.obj_friction,
        obj_density=args.obj_density,
        contact_offset=args.contact_offset,
        rest_offset=args.rest_offset,
        max_depenetration_velocity=args.max_depenetration_velocity,
        stiffness=args.stiffness,
        damping=args.damping,
        effort=args.effort,
        vel_lin_thresh=args.vel_lin_thresh,
        vel_ang_thresh=args.vel_ang_thresh,
        min_contact_ratio=args.min_contact_ratio,
        min_contact_bodies=args.min_contact_bodies,
        max_dist_drift=args.max_dist_drift,
        enable_perturb=args.enable_perturb,
        perturb_eval_step=args.perturb_eval_step,
        perturb_linvel=args.perturb_linvel,
        perturb_angvel=args.perturb_angvel,
        perturb_seed=args.perturb_seed,
    )

    print_runtime_summary(args, sim)

    sim.set_asset(
        "mjcf/o7_right",
        "linkerhand_o7v3_right.urdf",
        os.path.join(args.mesh_path, args.object_code, "coacd"),
        "coacd.urdf",
    )

    if args.index is not None:
        idx = int(args.index)
        if idx < 0 or idx >= batch_size:
            raise IndexError(f"index out of range: {idx}, batch_size={batch_size}")
        sim.add_env_single(rotations[idx], translations[idx], hand_poses[idx], scale_array[idx], index=0)
        res = sim.run_sim()
        print(f"Single Simulation Result (6 dirs): {res}")
        sim.destroy()
        return

    result = []
    offset = 0
    num_batches = (batch_size + args.val_batch - 1) // args.val_batch

    print(f"🚀 Starting validation for {batch_size} grasps")
    with tqdm(total=batch_size, desc="💎 Validating", unit="grasp") as pbar:
        for _ in range(num_batches):
            offset_ = min(offset + args.val_batch, batch_size)
            current_batch_size = offset_ - offset

            for k in range(offset, offset_):
                sim.add_env(rotations[k], translations[k], hand_poses[k], scale_array[k])

            batch_result = sim.run_sim()
            result.extend(batch_result)

            sim.reset_simulator()
            sim.set_asset(
                "mjcf/o7_right",
                "linkerhand_o7v3_right.urdf",
                os.path.join(args.mesh_path, args.object_code, "coacd"),
                "coacd.urdf",
            )

            pbar.update(current_batch_size)
            offset = offset_

    gravity_results = np.asarray(result, dtype=np.bool_).reshape(batch_size, 6)
    simulated = gravity_results.all(axis=1)
    estimated = e_pen_array < float(args.penetration_threshold)
    valid = simulated & estimated

    eval_name = (
        "6-Direction Gravity + Randomized Perturbation"
        if args.enable_perturb and args.validation_mode == "strict"
        else "6-Direction Gravity Evaluation"
    )
    print("\n" + "=" * 30 + f" {eval_name} ({args.validation_mode}) " + "=" * 30)
    print(f"{'Grasp ID':<10} | {'Status':<10} | {'Details (6 Directions)':<40}")
    print("-" * 80)
    for i in range(batch_size):
        status_str = "✅ PASS" if simulated[i] else "❌ FAIL"
        details_str = str([1 if x else 0 for x in gravity_results[i]]).replace("1", "T").replace("0", "F")
        print(f"{i:<10} | {status_str:<10} | {details_str:<40}")
    print("=" * 80 + "\n")

    print(
        f"estimated: {int(estimated.sum())}/{batch_size}, "
        f"simulated: {int(simulated.sum())}/{batch_size}, "
        f"valid: {int(valid.sum())}/{batch_size}"
    )

    result_list = []
    for i in range(batch_size):
        if not valid[i]:
            continue
        grasp_i = to_plain_dict(data_dict[i])
        # Preserve the original fields written by main_o7.py.
        # Only overwrite scale if a forced scale is explicitly requested.
        if args.force_scale is not None:
            grasp_i["scale"] = float(scale_array[i])
        result_list.append(grasp_i)

    save_path = os.path.join(args.result_path, args.object_code + ".npy")
    np.save(save_path, result_list, allow_pickle=True)

    flags_path = save_validation_flags(
        args.result_path,
        args.object_code,
        args,
        gravity_results,
        simulated,
        estimated,
        valid,
        scale_array,
    )

    # Save a tiny readable metadata json too.
    meta_path = os.path.join(args.result_path, f"{args.object_code}_validation_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "validation_mode": args.validation_mode,
                "batch_size": int(batch_size),
                "num_valid": int(valid.sum()),
                "num_simulated": int(simulated.sum()),
                "num_estimated": int(estimated.sum()),
                "penetration_threshold": float(args.penetration_threshold),
                "grasp_path": args.grasp_path,
                "result_path": args.result_path,
                "object_code": args.object_code,
            },
            f,
            indent=2,
        )

    print(f"💾 Validated results saved to: {save_path}")
    print(f"💾 Validation flags saved to: {flags_path}")
    print(f"💾 Validation meta saved to:  {meta_path}")

    sim.destroy()


if __name__ == "__main__":
    main()