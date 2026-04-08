"""
Last modified date: 2026.01.13 (Fixed by User Request)
Description: validate grasps on Isaac simulator (O7) - With Relaxed Check Params
"""

import os
import sys

# [CRITICAL] 添加路径以便导入 utils
sys.path.append(os.path.realpath("."))

# [CRITICAL] Isaac Gym 必须在 PyTorch 之前导入！
from utils.isaac_validator import IsaacValidator

import argparse
import numpy as np
import transforms3d
import torch  # torch 必须在 isaacgym 之后

from utils.hand_model import HandModel
from utils.object_model import ObjectModel

from tqdm import tqdm
import time


def main():
    parser = argparse.ArgumentParser()

    # basic
    parser.add_argument("--gpu", default=0, type=int)
    parser.add_argument("--val_batch", default=128, type=int)
    parser.add_argument("--mesh_path", default="../data/meshdata", type=str)
    parser.add_argument("--grasp_path", default="../data/experiments/o7_init_sync/latest/results", type=str)
    parser.add_argument("--result_path", default="../data/experiments/o7_init_sync/latest/validate_results", type=str)
    parser.add_argument("--object_code", required=True, type=str)

    # debug
    parser.add_argument("--index", type=int)
    parser.add_argument("--no_force", action="store_true")

    # contact optimization (optional, keep compatible)
    parser.add_argument("--thres_cont", default=0.001, type=float)
    parser.add_argument("--dis_move", default=0.001, type=float)
    parser.add_argument("--grad_move", default=500, type=float)

    # filtering
    parser.add_argument("--penetration_threshold", default=0.001, type=float)

    # ===== new / exposed sim params =====
    parser.add_argument("--force_scale", default=None, type=float, help="force object scale (e.g. 0.12)")
    parser.add_argument("--hand_friction", default=3.0, type=float)
    parser.add_argument("--obj_friction", default=3.0, type=float)
    parser.add_argument("--sim_step", default=360, type=int)
    parser.add_argument("--warmup_steps", default=60, type=int, help="steps for settling before measuring drop")
    parser.add_argument("--threshold_dis", default=0.05, type=float, help="drop threshold after warmup (meters)")
    parser.add_argument("--obj_density", default=200.0, type=float)

    # physx contact tuning
    parser.add_argument("--contact_offset", default=0.003, type=float)
    parser.add_argument("--rest_offset", default=-0.001, type=float)
    parser.add_argument("--max_depenetration_velocity", default=0.5, type=float)

    # hand servo
    parser.add_argument("--stiffness", default=4000.0, type=float)
    parser.add_argument("--damping", default=50.0, type=float)
    parser.add_argument("--effort", default=10000.0, type=float)
    
    # [FIXED] Added missing relaxed check arguments
    parser.add_argument("--vel_lin_thresh", default=0.50, type=float)
    parser.add_argument("--vel_ang_thresh", default=15.0, type=float)
    parser.add_argument("--min_contact_ratio", default=0.0, type=float)
    parser.add_argument("--min_contact_bodies", default=2, type=int)
    parser.add_argument("--max_dist_drift", default=0.20, type=float)

    # randomized perturbation
    parser.add_argument("--enable_perturb", action="store_true")
    parser.add_argument("--perturb_eval_step", default=20, type=int)
    parser.add_argument("--perturb_linvel", default=0.06, type=float)
    parser.add_argument("--perturb_angvel", default=0.60, type=float)
    parser.add_argument("--perturb_seed", default=0, type=int)

    args = parser.parse_args()

    # ======== 【抓鬼代码】 ========
    print("\n" + "!"*40)
    print(f"🔍 [DEBUG CHECK] 现在的模式: {'单独(Single)' if args.index is not None else '批量(Batch)'}")
    print(f"🔍 [DEBUG CHECK] 摩擦力 (Friction): {args.hand_friction}")
    print(f"🔍 [DEBUG CHECK] 弹开速度 (Max Depen Vel): {args.max_depenetration_velocity}")
    print(f"🔍 [DEBUG CHECK] 仿真步数 (Sim Step) [原始]: {args.sim_step}")

    print(f"🔍 [DEBUG CHECK] 随机扰动模式: {args.enable_perturb}")
    if args.enable_perturb:
        print(f"🔍 [DEBUG CHECK] 扰动注入步: {args.perturb_eval_step}")
        print(f"🔍 [DEBUG CHECK] 扰动线速度上限: {args.perturb_linvel}")
        print(f"🔍 [DEBUG CHECK] 扰动角速度上限: {args.perturb_angvel}")
    
    # 模拟代码里的逻辑看看最终步数是多少
    # final_sim_step = args.sim_step if args.index is not None else max(args.sim_step, 2000)
    # print(f"🔍 [DEBUG CHECK] 仿真步数 (Sim Step) [最终执行]: {final_sim_step}")
    print(f"🔍 [DEBUG CHECK] 仿真步数 (Sim Step) [最终执行]: {args.sim_step}")
    print("!"*40 + "\n")
    # ============================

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

    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    os.makedirs(args.result_path, exist_ok=True)

    # ------------------ 数据加载 ------------------
    data_dict = np.load(os.path.join(args.grasp_path, args.object_code + ".npy"), allow_pickle=True)
    batch_size = data_dict.shape[0]

    # Optional: force stage (your existing logic; kept for compatibility)
    if not args.no_force:
        device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
        hand_state = []
        scale_tensor = []

        for i in range(batch_size):
            qpos = data_dict[i]["qpos"]
            scale = data_dict[i]["scale"]
            rot = np.array(transforms3d.euler.euler2mat(*[qpos[name] for name in rot_names]))
            rot = rot[:, :2].T.ravel().tolist()
            hand_pose = torch.tensor(
                [qpos[name] for name in translation_names] + rot + [qpos[name] for name in joint_names],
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
            nearest_points_hand = torch.gather(surface_points, 1, nearest_point_index.reshape(-1, 1, 1).expand(-1, 1, 3))
            nearest_normals = torch.gather(normals, 1, nearest_point_index.reshape(-1, 1, 1).expand(-1, 1, 3))

            admited = (-nearest_distances < args.thres_cont).reshape(-1, 1, 1).expand(-1, 1, 3)
            contact_points_hand[:, i:i+1, :] = torch.where(admited, nearest_points_hand, contact_points_hand[:, i:i+1, :])
            contact_normals[:, i:i+1, :] = torch.where(admited, nearest_normals, contact_normals[:, i:i+1, :])

        target_points = contact_points_hand + contact_normals * args.dis_move
        loss = (target_points.detach().clone() - contact_points_hand).square().sum()
        loss.backward()

        with torch.no_grad():
            hand_state[:, 9:] += hand_state.grad[:, 9:] * args.grad_move
            hand_state.grad.zero_()

    # ------------------ assemble arrays for sim ------------------
    rotations, translations, hand_poses, scale_array, E_pen_array = [], [], [], [], []

    for i in range(batch_size):
        qpos = data_dict[i]["qpos"]
        rot = [qpos[name] for name in rot_names]
        rot = transforms3d.euler.euler2quat(*rot, axes="sxyz")  # wxyz
        rotations.append(rot)
        translations.append(np.array([qpos[name] for name in translation_names], dtype=np.float32))
        hand_poses.append(np.array([qpos[name] for name in joint_names], dtype=np.float32))

        s = float(data_dict[i]["scale"])
        if args.force_scale is not None:
            s = float(args.force_scale)
        scale_array.append(s)

        E_pen_array.append(float(data_dict[i].get("E_pen", 0.0)))

    rotations = np.asarray(rotations)
    translations = np.asarray(translations)
    hand_poses = np.asarray(hand_poses)
    scale_array = np.asarray(scale_array, dtype=np.float32)
    E_pen_array = np.asarray(E_pen_array, dtype=np.float32)

    if not args.no_force:
        # use optimized joint angles (note: validator will enforce URDF mimic)
        hand_poses = hand_state[:, 9:].detach().cpu().numpy().astype(np.float32)

    # ------------------ Isaac sim ------------------
    sim_mode = "headless"
    if args.index is not None:
        sim_mode = "gui"

    # [FIXED] Pass the new relaxed check arguments here
    sim = IsaacValidator(
        mode=sim_mode,
        gpu=args.gpu,
        # sim_step=args.sim_step if args.index is None else max(args.sim_step, 2000),
        sim_step = args.sim_step,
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
        # New params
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

    # load assets (O7 + object coacd)
    sim.set_asset(
        "mjcf/o7_right",
        "linkerhand_o7v3_right.urdf",
        os.path.join(args.mesh_path, args.object_code, "coacd"),
        "coacd.urdf",
    )

    if args.index is not None:
        idx = int(args.index)
        sim.add_env_single(rotations[idx], translations[idx], hand_poses[idx], scale_array[idx], index=0)
        res = sim.run_sim()
        print(f"Single Simulation Result (6 dirs): {res}")
        sim.destroy()
        return

    simulated = np.zeros(batch_size, dtype=np.bool_)
    result = []

    print(f"🚀 Starting Batch Validation for {batch_size} grasps...")
    print(f"   - Mode: {'GUI (Single)' if args.index is not None else 'Headless (Batch)'}")
    print(f"   - Sim Steps: {args.sim_step}")
    print(f"   - Batch Size: {args.val_batch}")

    offset = 0
    num_batches = (batch_size + args.val_batch - 1) // args.val_batch
    
    # [修改] 使用 tqdm 包装循环，显示进度条、剩余时间、速度
    with tqdm(total=batch_size, desc="💎 Validating", unit="grasp") as pbar:
        for _ in range(num_batches):
            offset_ = min(offset + args.val_batch, batch_size)
            current_batch_size = offset_ - offset

            # 添加环境
            for k in range(offset, offset_):
                sim.add_env(rotations[k], translations[k], hand_poses[k], scale_array[k])

            # 运行仿真
            batch_result = sim.run_sim()
            result.extend(batch_result)
            
            # 重置仿真器以释放显存/状态
            sim.reset_simulator()

            # 重新加载资产 (Isaac Gym 的 reset 机制有时候需要重新绑定 asset，根据你之前的代码逻辑保留)
            sim.set_asset(
                "mjcf/o7_right",
                "linkerhand_o7v3_right.urdf",
                os.path.join(args.mesh_path, args.object_code, "coacd"),
                "coacd.urdf",
            )

            # 更新进度条
            pbar.update(current_batch_size)
            
            offset = offset_

    # offset = 0
    # num_batches = (batch_size + args.val_batch - 1) // args.val_batch
    # for _ in range(num_batches):
    #     offset_ = min(offset + args.val_batch, batch_size)

    #     # [FIXED] Re-instantiate sim for batch loop (needed if envs get reset/destroyed logic differs)
    #     # OR simply reuse the existing `sim` instance if your logic allows.
    #     # But based on your original code structure, you instantiate inside the loop or reuse.
    #     # Your original code instantiated `sim` ONCE before the loop. I kept that.
    #     # However, inside the loop you call sim.add_env. 
    #     # CAUTION: If your utils.isaac_validator.py implementation requires re-init, please do so.
    #     # Assuming standard usage:
        
    #     for k in range(offset, offset_):
    #         sim.add_env(rotations[k], translations[k], hand_poses[k], scale_array[k])

    #     result.extend(sim.run_sim())
    #     sim.reset_simulator()

    #     # reload assets after reset
    #     sim.set_asset(
    #         "mjcf/o7_right",
    #         "linkerhand_o7v3_right.urdf",
    #         os.path.join(args.mesh_path, args.object_code, "coacd"),
    #         "coacd.urdf",
    #     )

    #     offset = offset_

    # ---- print 6-direction results ----
    # print("\n" + "=" * 30 + " 6-Direction Gravity Evaluation " + "=" * 30)
    eval_name = "6-Direction Gravity + Randomized Perturbation" if args.enable_perturb else "6-Direction Gravity Evaluation"
    print("\n" + "=" * 30 + f" {eval_name} " + "=" * 30)
    print(f"{'Grasp ID':<10} | {'Status':<10} | {'Details (6 Directions)':<40}")
    print("-" * 80)

    for i in range(batch_size):
        grasp_results = result[i * 6:(i + 1) * 6]
        is_valid = (sum(bool(x) for x in grasp_results) == 6)
        simulated[i] = is_valid
        status_str = "✅ PASS" if is_valid else "❌ FAIL"
        details_str = str([1 if x else 0 for x in grasp_results]).replace("1", "T").replace("0", "F")
        print(f"{i:<10} | {status_str:<10} | {details_str:<40}")

    print("=" * 80 + "\n")

    # ---- filter by penetration threshold (same as repo logic) ----
    estimated = E_pen_array < float(args.penetration_threshold)
    valid = simulated & estimated

    print(
        f"estimated: {int(estimated.sum())}/{batch_size}, "
        f"simulated: {int(simulated.sum())}/{batch_size}, "
        f"valid: {int(valid.sum())}/{batch_size}"
    )

    # ---- save validated ----
    result_list = []
    for i in range(batch_size):
        if valid[i]:
            new_data_dict = {"qpos": data_dict[i]["qpos"], "scale": float(scale_array[i])}
            if "E_pen" in data_dict[i]:
                new_data_dict["E_pen"] = float(data_dict[i]["E_pen"])
            result_list.append(new_data_dict)

    save_path = os.path.join(args.result_path, args.object_code + ".npy")
    np.save(save_path, result_list, allow_pickle=True)
    print(f"💾 Validated results saved to: {save_path}")

    sim.destroy()


if __name__ == "__main__":
    main()