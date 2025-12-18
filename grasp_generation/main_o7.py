# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-

# """
# main_o7.py (O7-only, fixed weights)

# - 固定权重，不做分阶段权重调度
# - 每次运行单独 runs/<timestamp>，并同步更新 experiments/<name>/latest
# - 保存 full batch 的能量轨迹 energy_trace_<timestamp>.npz (含 weights 一次)
# - 输出 results/<object_code>.npy (含 E_fc/E_dis/E_pen/E_spen/E_joints)
# """

# import os
# import time
# import argparse
# import shutil
# import numpy as np
# import torch
# from tqdm import tqdm
# import math
# import transforms3d

# from utils.hand_model import HandModel
# from utils.object_model import ObjectModel
# from utils.initializations import initialize_convex_hull
# from utils.energy import cal_energy
# from utils.optimizer import Annealing
# from utils.rot6d import robust_compute_rotation_matrix_from_ortho6d


# def ensure_dir(p: str):
#     os.makedirs(p, exist_ok=True)
#     return p


# def main():
#     # 保证相对路径以 grasp_generation 为基准
#     os.chdir(os.path.dirname(os.path.abspath(__file__)))

#     parser = argparse.ArgumentParser()

#     # basic
#     parser.add_argument("--seed", type=int, default=1)
#     parser.add_argument("--gpu", type=str, default="0")
#     parser.add_argument("--name", type=str, default="o7_debug")
#     parser.add_argument("--batch_size", type=int, default=16)
#     parser.add_argument("--n_iter", type=int, default=500)

#     # object list（更稳：nargs）
#     parser.add_argument(
#         "--object_code_list",
#         nargs="+",
#         default=["sem-Bottle-437678d4bc6be981c8724d5673a063a6"],
#     )

#     # annealing hyper
#     parser.add_argument("--switch_possibility", type=float, default=0.5)
#     parser.add_argument("--mu", type=float, default=0.98)
#     parser.add_argument("--step_size", type=float, default=0.01)
#     parser.add_argument("--stepsize_period", type=int, default=50)
#     parser.add_argument("--starting_temperature", type=float, default=18.0)
#     parser.add_argument("--annealing_period", type=int, default=30)
#     parser.add_argument("--temperature_decay", type=float, default=0.98)

#     # ===== init / sampling params needed by utils/initializations.py =====
#     parser.add_argument("--n_contact", type=int, default=512)
#     parser.add_argument("--jitter_strength", type=float, default=0.00)
#     parser.add_argument("--distance_lower", type=float, default=0.02)
#     parser.add_argument("--distance_upper", type=float, default=0.15)
#     parser.add_argument("--theta_lower", type=float, default=-math.pi / 18)
#     parser.add_argument("--theta_upper", type=float, default= math.pi / 18)

#     # ===== fixed weights (只用这一套) =====
#     parser.add_argument("--w_dis", type=float, default=100.0)
#     parser.add_argument("--w_pen", type=float, default=10.0)
#     parser.add_argument("--w_spen", type=float, default=10.0)
#     parser.add_argument("--w_joints", type=float, default=10.0)
#     parser.add_argument("--w_fc", type=float, default=1.0)

#     args = parser.parse_args()

#     os.environ["KMP_DUPLICATE_LIB_OK"] = "True"
#     np.random.seed(args.seed)
#     torch.manual_seed(args.seed)

#     # ---- per-run dir ----
#     timestamp = time.strftime("%Y%m%d_%H%M%S")
#     print(f"🕒 本次运行时间戳: {timestamp}")

#     exp_root = os.path.join("..", "data", "experiments", args.name)
#     run_dir = ensure_dir(os.path.join(exp_root, "runs", timestamp))
#     log_dir = ensure_dir(os.path.join(run_dir, "logs"))
#     result_dir = ensure_dir(os.path.join(run_dir, "results"))

#     # latest 指针目录
#     latest_dir = os.path.join(exp_root, "latest")
#     if os.path.exists(latest_dir):
#         shutil.rmtree(latest_dir)
#     ensure_dir(latest_dir)
#     ensure_dir(os.path.join(latest_dir, "logs"))
#     ensure_dir(os.path.join(latest_dir, "results"))

#     # ---- device ----
#     os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     print("running on", device)

#     # ---- models ----
#     hand_model = HandModel(
#         mjcf_path="mjcf/o7_right/o7_right_mjcf.xml",
#         mesh_path="mjcf/o7_right/meshes",
#         contact_points_path="mjcf/o7_right/contact_points_o7.json",
#         penetration_points_path="mjcf/o7_right/penetration_points_o7.json",
#         n_surface_points=2000,
#         device=device,
#     )
#     print("Loaded hand links:", list(hand_model.mesh.keys()))

#     object_model = ObjectModel(
#         data_root_path="../data/meshdata",
#         batch_size_each=args.batch_size,
#         num_samples=2000,
#         device=device,
#     )
#     object_model.initialize(args.object_code_list)

#     # ---- initialization ----
#     initialize_convex_hull(hand_model, object_model, args)

#     total_batch_size = len(args.object_code_list) * args.batch_size
#     print("n_contact_candidates", hand_model.n_contact_candidates)
#     print("total batch size", total_batch_size)

#     hand_pose_st = hand_model.hand_pose.detach().clone()

#     # ---- fixed weights dict (只构建一次) ----
#     weight_dict = dict(
#         w_dis=args.w_dis,
#         w_pen=args.w_pen,
#         w_spen=args.w_spen,
#         w_joints=args.w_joints,
#         w_fc=args.w_fc,
#     )
#     print("📌 Fixed weights:", weight_dict)

#     # ---- optimizer ----
#     optim_config = {
#         "switch_possibility": args.switch_possibility,
#         "starting_temperature": args.starting_temperature,
#         "temperature_decay": args.temperature_decay,
#         "annealing_period": args.annealing_period,
#         "step_size": args.step_size,
#         "stepsize_period": args.stepsize_period,
#         "mu": args.mu,
#         "device": device,
#     }
#     optimizer = Annealing(hand_model, **optim_config)

#     # ---- save args ----
#     with open(os.path.join(run_dir, "output_args.txt"), "w") as f:
#         f.write(str(args) + "\n")
#         f.write("fixed_weights=" + str(weight_dict) + "\n")
#     shutil.copy2(os.path.join(run_dir, "output_args.txt"), os.path.join(latest_dir, "output_args.txt"))

#     # ---- initial energy (必须 verbose=True，适配你 energy.py 返回 6 个) ----
#     energy, E_fc, E_dis, E_pen, E_spen, E_joints = cal_energy(
#         hand_model, object_model, verbose=True, **weight_dict
#     )
#     energy.sum().backward(retain_graph=True)

#     # ---- history (T,B) ----
#     history = {k: [] for k in ["step", "energy", "E_fc", "E_dis", "E_pen", "E_spen", "E_joints"]}
#     history["step"].append(0)
#     history["energy"].append(energy.detach().cpu().numpy())
#     history["E_fc"].append(E_fc.detach().cpu().numpy())
#     history["E_dis"].append(E_dis.detach().cpu().numpy())
#     history["E_pen"].append(E_pen.detach().cpu().numpy())
#     history["E_spen"].append(E_spen.detach().cpu().numpy())
#     history["E_joints"].append(E_joints.detach().cpu().numpy())

#     # ---- optimize loop ----
#     for step in tqdm(range(1, args.n_iter + 1), desc="optimizing"):
#         _ = optimizer.try_step()
#         optimizer.zero_grad()

#         # 这里同样必须 verbose=True，且解包 6 个
#         new_energy, new_E_fc, new_E_dis, new_E_pen, new_E_spen, new_E_joints = cal_energy(
#             hand_model, object_model, verbose=True, **weight_dict
#         )
#         new_energy.sum().backward(retain_graph=True)

#         with torch.no_grad():
#             accept, _t = optimizer.accept_step(energy, new_energy)

#             energy[accept] = new_energy[accept]
#             E_fc[accept] = new_E_fc[accept]
#             E_dis[accept] = new_E_dis[accept]
#             E_pen[accept] = new_E_pen[accept]
#             E_spen[accept] = new_E_spen[accept]
#             E_joints[accept] = new_E_joints[accept]

#             history["step"].append(step)
#             history["energy"].append(energy.detach().cpu().numpy())
#             history["E_fc"].append(E_fc.detach().cpu().numpy())
#             history["E_dis"].append(E_dis.detach().cpu().numpy())
#             history["E_pen"].append(E_pen.detach().cpu().numpy())
#             history["E_spen"].append(E_spen.detach().cpu().numpy())
#             history["E_joints"].append(E_joints.detach().cpu().numpy())

#     # ---- save trace ----
#     trace_path = os.path.join(log_dir, f"energy_trace_{timestamp}.npz")
#     np.savez(
#         trace_path,
#         weights=weight_dict,  # 固定权重只记录一次给 plot 用
#         step=np.array(history["step"], dtype=np.int32),
#         energy=np.stack(history["energy"], axis=0),
#         E_fc=np.stack(history["E_fc"], axis=0),
#         E_dis=np.stack(history["E_dis"], axis=0),
#         E_pen=np.stack(history["E_pen"], axis=0),
#         E_spen=np.stack(history["E_spen"], axis=0),
#         E_joints=np.stack(history["E_joints"], axis=0),
#     )
#     shutil.copy2(trace_path, os.path.join(latest_dir, "logs", os.path.basename(trace_path)))
#     print(f"📊 能量数据已保存至: {trace_path}")

#     # ---- save results ----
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

#     for i, obj_code in enumerate(args.object_code_list):
#         data_list = []
#         for j in range(args.batch_size):
#             idx = i * args.batch_size + j
#             scale = object_model.object_scale_tensor[i][j].item()
#             hand_pose = hand_model.hand_pose[idx].detach().cpu()

#             qpos = dict(zip(joint_names, hand_pose[9:].tolist()))
#             rot = robust_compute_rotation_matrix_from_ortho6d(hand_pose[3:9].unsqueeze(0))[0]
#             euler = transforms3d.euler.mat2euler(rot, axes="sxyz")
#             qpos.update(dict(zip(rot_names, euler)))
#             qpos.update(dict(zip(translation_names, hand_pose[:3].tolist())))

#             hand_pose0 = hand_pose_st[idx].detach().cpu()
#             qpos_st = dict(zip(joint_names, hand_pose0[9:].tolist()))
#             rot0 = robust_compute_rotation_matrix_from_ortho6d(hand_pose0[3:9].unsqueeze(0))[0]
#             euler0 = transforms3d.euler.mat2euler(rot0, axes="sxyz")
#             qpos_st.update(dict(zip(rot_names, euler0)))
#             qpos_st.update(dict(zip(translation_names, hand_pose0[:3].tolist())))

#             data_list.append(
#                 dict(
#                     scale=float(scale),
#                     qpos=qpos,
#                     qpos_st=qpos_st,
#                     energy=float(energy[idx].item()),
#                     E_fc=float(E_fc[idx].item()),
#                     E_dis=float(E_dis[idx].item()),
#                     E_pen=float(E_pen[idx].item()),
#                     E_spen=float(E_spen[idx].item()),
#                     E_joints=float(E_joints[idx].item()),
#                 )
#             )

#         out_npy = os.path.join(result_dir, obj_code + ".npy")
#         np.save(out_npy, data_list, allow_pickle=True)
#         shutil.copy2(out_npy, os.path.join(latest_dir, "results", os.path.basename(out_npy)))

#     # ---- quick sanity check ----
#     with torch.no_grad():
#         hand_surface_points = hand_model.get_surface_points()
#         distances_h2o, _ = object_model.cal_distance(hand_surface_points)
#         print("hand→object min, mean:", distances_h2o.min().item(), distances_h2o.mean().item())

#         object_surface_points = (
#             object_model.surface_points_tensor
#             * object_model.object_scale_tensor.flatten().unsqueeze(1).unsqueeze(2)
#         )
#         distances_o2h = hand_model.cal_distance(object_surface_points)
#         print("object→hand min, mean:", distances_o2h.min().item(), distances_o2h.mean().item())

#     print("✅ 本次输出目录(run_dir):", os.path.abspath(run_dir))
#     print("✅ 最新输出目录(latest):", os.path.abspath(latest_dir))


# if __name__ == "__main__":
#     main()






#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
main_o7.py (Final Fixed: Energy Trace + Stronger Penetration Penalty)

- [修复] 找回了 energy_trace_*.npz 的保存逻辑
- [优化] 默认增大了 w_pen 和 w_spen 以防止穿透
- [保持] 兼容最新的 initializations.py
"""

import os
import time
import argparse
import shutil
import numpy as np
import torch
from tqdm import tqdm
import math
import transforms3d

from utils.hand_model import HandModel
from utils.object_model import ObjectModel
from utils.initializations import initialize_convex_hull
from utils.energy import cal_energy
from utils.optimizer import Annealing
from utils.rot6d import robust_compute_rotation_matrix_from_ortho6d

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)
    return p

def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--name", type=str, default="o7_init_sync")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--n_iter", type=int, default=1000)

    # object list
    parser.add_argument(
        "--object_code_list",
        nargs="+",
        default=["sem-Bottle-437678d4bc6be981c8724d5673a063a6"],
    )

    # annealing params
    parser.add_argument("--switch_possibility", type=float, default=0.5)
    parser.add_argument("--mu", type=float, default=0.98)
    parser.add_argument("--step_size", type=float, default=0.01)
    parser.add_argument("--stepsize_period", type=int, default=50)
    parser.add_argument("--starting_temperature", type=float, default=18.0)
    parser.add_argument("--annealing_period", type=int, default=30)
    parser.add_argument("--temperature_decay", type=float, default=0.98)

    # init params
    parser.add_argument("--n_contact", type=int, default=512)
    parser.add_argument("--jitter_strength", type=float, default=0.1) 
    parser.add_argument("--distance_lower", type=float, default=0.02)
    parser.add_argument("--distance_upper", type=float, default=0.15)
    parser.add_argument("--theta_lower", type=float, default=-math.pi / 6)
    parser.add_argument("--theta_upper", type=float, default= math.pi / 6)

    # ===== [关键修改] 增强抗穿透权重 =====
    # 增加 w_dis (保持吸附力)
    parser.add_argument("--w_dis", type=float, default=50.0)
    # 大幅增加 w_pen (从500->2000) 强力防止穿透
    parser.add_argument("--w_pen", type=float, default=5000.0) 
    # 增加 w_spen (从10->500) 防止表面穿透
    parser.add_argument("--w_spen", type=float, default=1000.0)
    
    parser.add_argument("--w_joints", type=float, default=1.0)
    parser.add_argument("--w_fc", type=float, default=0.5)

    args = parser.parse_args()

    os.environ["KMP_DUPLICATE_LIB_OK"] = "True"
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ---- setup dirs ----
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    print(f"🕒 Timestamp: {timestamp}")

    exp_root = os.path.join("..", "data", "experiments", args.name)
    run_dir = ensure_dir(os.path.join(exp_root, "runs", timestamp))
    log_dir = ensure_dir(os.path.join(run_dir, "logs"))
    result_dir = ensure_dir(os.path.join(run_dir, "results"))
    
    latest_dir = os.path.join(exp_root, "latest")
    if os.path.exists(latest_dir): shutil.rmtree(latest_dir)
    ensure_dir(latest_dir)
    ensure_dir(os.path.join(latest_dir, "logs"))
    ensure_dir(os.path.join(latest_dir, "results"))

    # ---- device ----
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- models ----
    print("⏳ Loading Models...")
    hand_model = HandModel(
        mjcf_path="mjcf/o7_right/o7_right_mjcf.xml",
        mesh_path="mjcf/o7_right/meshes",
        contact_points_path="mjcf/o7_right/contact_points_o7.json",
        penetration_points_path="mjcf/o7_right/penetration_points_o7.json",
        n_surface_points=2000,
        device=device,
    )
    
    object_model = ObjectModel(
        data_root_path="../data/meshdata",
        batch_size_each=args.batch_size,
        num_samples=2000,
        device=device,
    )
    object_model.initialize(args.object_code_list)

    # ---- Initialization ----
    print("🎲 Initializing using custom initializations.py...")
    initialize_convex_hull(hand_model, object_model, args)

    with torch.no_grad():
        obj_center = object_model.surface_points_tensor.mean(dim=1)
        hand_pos = hand_model.hand_pose[:, :3]
        dist = torch.norm(hand_pos - obj_center, dim=1).mean()
        print(f"✅ Initial Hand-Object Distance: {dist.item():.4f} m (Should be ~0.10 - 0.15)")

    # ---- optimization setup ----
    weight_dict = dict(
        w_dis=args.w_dis,
        w_pen=args.w_pen,
        w_spen=args.w_spen,
        w_joints=args.w_joints,
        w_fc=args.w_fc,
    )
    print(f"📌 Weights: {weight_dict}")

    optimizer = Annealing(hand_model, **{
        "switch_possibility": args.switch_possibility,
        "starting_temperature": args.starting_temperature,
        "temperature_decay": args.temperature_decay,
        "annealing_period": args.annealing_period,
        "step_size": args.step_size,
        "stepsize_period": args.stepsize_period,
        "mu": args.mu,
        "device": device,
    })

    # Save args
    with open(os.path.join(run_dir, "output_args.txt"), "w") as f:
        f.write(str(args) + "\nweights=" + str(weight_dict) + "\n")
    shutil.copy2(os.path.join(run_dir, "output_args.txt"), os.path.join(latest_dir, "output_args.txt"))

    # Initial Energy (需要 verbose=True 以返回所有分项)
    energy, E_fc, E_dis, E_pen, E_spen, E_joints = cal_energy(hand_model, object_model, verbose=True, **weight_dict)
    energy.sum().backward(retain_graph=True)

    # History 记录
    history = {k: [] for k in ["step", "energy", "E_fc", "E_dis", "E_pen", "E_spen", "E_joints"]}
    
    # ---- Optimization Loop ----
    print(f"🚀 Starting Optimization ({args.n_iter} iterations)...")
    for step in tqdm(range(1, args.n_iter + 1), desc="Optimizing"):
        _ = optimizer.try_step()
        optimizer.zero_grad()

        new_energy, new_E_fc, new_E_dis, new_E_pen, new_E_spen, new_E_joints = cal_energy(
            hand_model, object_model, verbose=True, **weight_dict
        )
        new_energy.sum().backward(retain_graph=True)

        with torch.no_grad():
            accept, _ = optimizer.accept_step(energy, new_energy)
            
            energy[accept] = new_energy[accept]
            E_fc[accept] = new_E_fc[accept]
            E_dis[accept] = new_E_dis[accept]
            E_pen[accept] = new_E_pen[accept]
            E_spen[accept] = new_E_spen[accept]
            E_joints[accept] = new_E_joints[accept]

            # 每 10 步记录一次数据 (更频繁一点以便画图平滑)
            if step % 10 == 0:
                history["step"].append(step)
                history["energy"].append(energy.detach().cpu().numpy())
                history["E_fc"].append(E_fc.detach().cpu().numpy())
                history["E_dis"].append(E_dis.detach().cpu().numpy())
                history["E_pen"].append(E_pen.detach().cpu().numpy())
                history["E_spen"].append(E_spen.detach().cpu().numpy())
                history["E_joints"].append(E_joints.detach().cpu().numpy())

    # ---- [关键修复] Save Energy Trace ----
    print("💾 Saving energy trace...")
    trace_path = os.path.join(log_dir, f"energy_trace_{timestamp}.npz")
    np.savez(
        trace_path,
        weights=weight_dict,
        step=np.array(history["step"], dtype=np.int32),
        energy=np.stack(history["energy"], axis=0),
        E_fc=np.stack(history["E_fc"], axis=0),
        E_dis=np.stack(history["E_dis"], axis=0),
        E_pen=np.stack(history["E_pen"], axis=0),
        E_spen=np.stack(history["E_spen"], axis=0),
        E_joints=np.stack(history["E_joints"], axis=0),
    )
    shutil.copy2(trace_path, os.path.join(latest_dir, "logs", os.path.basename(trace_path)))

    # ---- Save Results (Robust Format) ----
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

    print("💾 Saving grasp results...")
    for i, obj_code in enumerate(args.object_code_list):
        data_list = []
        for j in range(args.batch_size):
            idx = i * args.batch_size + j
            scale = object_model.object_scale_tensor[i][j].item()
            curr_hand_pose = hand_model.hand_pose[idx].detach().cpu() 

            qpos = dict(zip(joint_names, curr_hand_pose[9:].tolist()))
            rot_mat = robust_compute_rotation_matrix_from_ortho6d(curr_hand_pose[3:9].unsqueeze(0))[0]
            euler = transforms3d.euler.mat2euler(rot_mat, axes="sxyz")
            qpos.update(dict(zip(rot_names, euler)))
            qpos.update(dict(zip(translation_names, curr_hand_pose[:3].tolist())))

            data_list.append(
                dict(
                    scale=float(scale),
                    qpos=qpos,
                    hand_pose=curr_hand_pose.numpy(), 
                    energy=float(energy[idx].item()),
                    E_fc=float(E_fc[idx].item()),
                    E_dis=float(E_dis[idx].item()),
                    E_pen=float(E_pen[idx].item()),
                    E_spen=float(E_spen[idx].item())
                )
            )

        out_npy = os.path.join(result_dir, obj_code + ".npy")
        np.save(out_npy, data_list, allow_pickle=True)
        shutil.copy2(out_npy, os.path.join(latest_dir, "results", os.path.basename(out_npy)))

    print(f"✅ 全部完成。")
    print(f"1. 请运行 python3 plot_energy.py 查看能量曲线")
    print(f"2. 请运行 visualize_o7_contacts.py --use_latest 查看抓取效果")

if __name__ == "__main__":
    main()