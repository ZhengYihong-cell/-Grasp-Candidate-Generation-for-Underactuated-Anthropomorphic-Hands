
# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-

# """
# main_o7.py (Final Fixed: Energy Trace + Stronger Penetration Penalty)

# - [修复] 找回了 energy_trace_*.npz 的保存逻辑
# - [优化] 默认增大了 w_pen 和 w_spen 以防止穿透
# - [保持] 兼容最新的 initializations.py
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
#     os.chdir(os.path.dirname(os.path.abspath(__file__)))

#     parser = argparse.ArgumentParser()
#     parser.add_argument("--seed", type=int, default=1)
#     parser.add_argument("--gpu", type=str, default="0")
#     parser.add_argument("--name", type=str, default="o7_init_sync")
#     parser.add_argument("--batch_size", type=int, default=128)
#     parser.add_argument("--n_iter", type=int, default=1200)

#     # object list
#     parser.add_argument(
#         "--object_code_list",
#         nargs="+",
#         default=["sem-Bottle-437678d4bc6be981c8724d5673a063a6"],
#     )

#     # annealing params
#     parser.add_argument("--switch_possibility", type=float, default=0.5)
#     parser.add_argument("--mu", type=float, default=0.98)
#     parser.add_argument("--step_size", type=float, default=0.005)    # 0.01
#     parser.add_argument("--stepsize_period", type=int, default=50)
#     parser.add_argument("--starting_temperature", type=float, default=18.0)
#     parser.add_argument("--annealing_period", type=int, default=30)
#     parser.add_argument("--temperature_decay", type=float, default=0.98)

#     # init params
#     parser.add_argument("--n_contact", type=int, default=512)
#     parser.add_argument("--jitter_strength", type=float, default=0.1) 
#     parser.add_argument("--distance_lower", type=float, default=0.02)
#     parser.add_argument("--distance_upper", type=float, default=0.15)
#     parser.add_argument("--theta_lower", type=float, default=-math.pi / 6)
#     parser.add_argument("--theta_upper", type=float, default= math.pi / 6)

#     # ===== [关键修改] 增强抗穿透权重 =====
#     # 增加 w_dis (保持吸附力)
#     parser.add_argument("--w_dis", type=float, default=100.0)
#     # 大幅增加 w_pen (从500->2000) 强力防止穿透
#     parser.add_argument("--w_pen", type=float, default=5000.0) 
#     # 增加 w_spen (从10->500) 防止表面穿透
#     parser.add_argument("--w_spen", type=float, default=1000.0)
    
#     parser.add_argument("--w_joints", type=float, default=1.0)
#     parser.add_argument("--w_fc", type=float, default=1.0)

#     args = parser.parse_args()

#     os.environ["KMP_DUPLICATE_LIB_OK"] = "True"
#     np.random.seed(args.seed)
#     torch.manual_seed(args.seed)

#     # ---- setup dirs ----
#     timestamp = time.strftime("%Y%m%d_%H%M%S")
#     print(f"🕒 Timestamp: {timestamp}")

#     exp_root = os.path.join("..", "data", "experiments", args.name)
#     run_dir = ensure_dir(os.path.join(exp_root, "runs", timestamp))
#     log_dir = ensure_dir(os.path.join(run_dir, "logs"))
#     result_dir = ensure_dir(os.path.join(run_dir, "results"))
    
#     latest_dir = os.path.join(exp_root, "latest")
#     if os.path.exists(latest_dir): shutil.rmtree(latest_dir)
#     ensure_dir(latest_dir)
#     ensure_dir(os.path.join(latest_dir, "logs"))
#     ensure_dir(os.path.join(latest_dir, "results"))

#     # ---- device ----
#     os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#     # ---- models ----
#     print("⏳ Loading Models...")
#     hand_model = HandModel(
#         mjcf_path="mjcf/o7_right/o7_right_mjcf.xml",
#         mesh_path="mjcf/o7_right/meshes",
#         contact_points_path="mjcf/o7_right/contact_points_o7.json",
#         penetration_points_path="mjcf/o7_right/penetration_points_o7.json",
#         n_surface_points=8000,
#         device=device,
#     )
    
#     object_model = ObjectModel(
#         data_root_path="../data/meshdata",
#         batch_size_each=args.batch_size,
#         num_samples=2000,
#         device=device,
#     )
#     object_model.initialize(args.object_code_list)

#     # ---- Initialization ----
#     print("🎲 Initializing using custom initializations.py...")
#     initialize_convex_hull(hand_model, object_model, args)

#     with torch.no_grad():
#         obj_center = object_model.surface_points_tensor.mean(dim=1)
#         hand_pos = hand_model.hand_pose[:, :3]
#         dist = torch.norm(hand_pos - obj_center, dim=1).mean()
#         print(f"✅ Initial Hand-Object Distance: {dist.item():.4f} m (Should be ~0.10 - 0.15)")

#     # ---- optimization setup ----
#     weight_dict = dict(
#         w_dis=args.w_dis,
#         w_pen=args.w_pen,
#         w_spen=args.w_spen,
#         w_joints=args.w_joints,
#         w_fc=args.w_fc,
#     )
#     print(f"📌 Weights: {weight_dict}")

#     optimizer = Annealing(hand_model, **{
#         "switch_possibility": args.switch_possibility,
#         "starting_temperature": args.starting_temperature,
#         "temperature_decay": args.temperature_decay,
#         "annealing_period": args.annealing_period,
#         "step_size": args.step_size,
#         "stepsize_period": args.stepsize_period,
#         "mu": args.mu,
#         "device": device,
#     })

#     # Save args
#     with open(os.path.join(run_dir, "output_args.txt"), "w") as f:
#         f.write(str(args) + "\nweights=" + str(weight_dict) + "\n")
#     shutil.copy2(os.path.join(run_dir, "output_args.txt"), os.path.join(latest_dir, "output_args.txt"))

#     # Initial Energy (需要 verbose=True 以返回所有分项)
#     energy, E_fc, E_dis, E_pen, E_spen, E_joints = cal_energy(hand_model, object_model, verbose=True, **weight_dict)
#     energy.sum().backward(retain_graph=True)

#     # History 记录
#     history = {k: [] for k in ["step", "energy", "E_fc", "E_dis", "E_pen", "E_spen", "E_joints"]}
    
#     # ---- Optimization Loop ----
#     print(f"🚀 Starting Optimization ({args.n_iter} iterations)...")
#     for step in tqdm(range(1, args.n_iter + 1), desc="Optimizing"):
#         _ = optimizer.try_step()
#         optimizer.zero_grad()

#         new_energy, new_E_fc, new_E_dis, new_E_pen, new_E_spen, new_E_joints = cal_energy(
#             hand_model, object_model, verbose=True, **weight_dict
#         )
#         new_energy.sum().backward(retain_graph=True)

#         with torch.no_grad():
#             accept, _ = optimizer.accept_step(energy, new_energy)
            
#             energy[accept] = new_energy[accept]
#             E_fc[accept] = new_E_fc[accept]
#             E_dis[accept] = new_E_dis[accept]
#             E_pen[accept] = new_E_pen[accept]
#             E_spen[accept] = new_E_spen[accept]
#             E_joints[accept] = new_E_joints[accept]

#             # 每 10 步记录一次数据 (更频繁一点以便画图平滑)
#             if step % 10 == 0:
#                 history["step"].append(step)
#                 history["energy"].append(energy.detach().cpu().numpy())
#                 history["E_fc"].append(E_fc.detach().cpu().numpy())
#                 history["E_dis"].append(E_dis.detach().cpu().numpy())
#                 history["E_pen"].append(E_pen.detach().cpu().numpy())
#                 history["E_spen"].append(E_spen.detach().cpu().numpy())
#                 history["E_joints"].append(E_joints.detach().cpu().numpy())

#     # ---- [关键修复] Save Energy Trace ----
#     print("💾 Saving energy trace...")
#     trace_path = os.path.join(log_dir, f"energy_trace_{timestamp}.npz")
#     np.savez(
#         trace_path,
#         weights=weight_dict,
#         step=np.array(history["step"], dtype=np.int32),
#         energy=np.stack(history["energy"], axis=0),
#         E_fc=np.stack(history["E_fc"], axis=0),
#         E_dis=np.stack(history["E_dis"], axis=0),
#         E_pen=np.stack(history["E_pen"], axis=0),
#         E_spen=np.stack(history["E_spen"], axis=0),
#         E_joints=np.stack(history["E_joints"], axis=0),
#     )
#     shutil.copy2(trace_path, os.path.join(latest_dir, "logs", os.path.basename(trace_path)))

#     # ---- Save Results (Robust Format) ----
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

#     print("💾 Saving grasp results...")
#     for i, obj_code in enumerate(args.object_code_list):
#         data_list = []
#         for j in range(args.batch_size):
#             idx = i * args.batch_size + j
#             scale = object_model.object_scale_tensor[i][j].item()
#             curr_hand_pose = hand_model.hand_pose[idx].detach().cpu() 

#             qpos = dict(zip(joint_names, curr_hand_pose[9:].tolist()))
#             rot_mat = robust_compute_rotation_matrix_from_ortho6d(curr_hand_pose[3:9].unsqueeze(0))[0]
#             euler = transforms3d.euler.mat2euler(rot_mat, axes="sxyz")
#             qpos.update(dict(zip(rot_names, euler)))
#             qpos.update(dict(zip(translation_names, curr_hand_pose[:3].tolist())))

#             data_list.append(
#                 dict(
#                     scale=float(scale),
#                     qpos=qpos,
#                     hand_pose=curr_hand_pose.numpy(), 
#                     energy=float(energy[idx].item()),
#                     E_fc=float(E_fc[idx].item()),
#                     E_dis=float(E_dis[idx].item()),
#                     E_pen=float(E_pen[idx].item()),
#                     E_spen=float(E_spen[idx].item())
#                 )
#             )

#         out_npy = os.path.join(result_dir, obj_code + ".npy")
#         np.save(out_npy, data_list, allow_pickle=True)
#         shutil.copy2(out_npy, os.path.join(latest_dir, "results", os.path.basename(out_npy)))

#     print(f"✅ 全部完成。")
#     print(f"1. 请运行 python3 plot_energy.py 查看能量曲线")
#     print(f"2. 请运行 visualize_o7_contacts.py --use_latest 查看抓取效果")

# if __name__ == "__main__":
#     main()









#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
main_o7.py (Fixed: NPZ Saving & Copying)

修复点：
1. [修复] 将 energy_trace 复制到 latest/logs，确保 plot_energy.py 能找到。
2. [修复] np.savez 补全了 E_spen 和 E_joints 字段，防止画图报错。
3. [保持] 支持批量物体处理、随机乱序、参数精调。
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
import random
import glob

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
    # 切换工作目录
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--name", type=str, default="o7_init_sync")
    parser.add_argument("--batch_size", type=int, default=16, help="每个物体生成的抓取数量")
    parser.add_argument("--n_iter", type=int, default=1000)

    # 物体选择
    parser.add_argument("--object_code_list", nargs="+", default=["sem-Bottle-437678d4bc6be981c8724d5673a063a6"])
    parser.add_argument("--use_all_objects", action="store_true")
    parser.add_argument("--shuffle_objects", action="store_true")
    parser.add_argument("--max_objects", type=int, default=None)

    # Annealing (精调参数)
    parser.add_argument("--switch_possibility", type=float, default=0.5)
    parser.add_argument("--mu", type=float, default=0.98)
    parser.add_argument("--step_size", type=float, default=0.005) # 0.005 保持细腻度
    parser.add_argument("--stepsize_period", type=int, default=50)
    parser.add_argument("--starting_temperature", type=float, default=18.0)
    parser.add_argument("--annealing_period", type=int, default=30)
    parser.add_argument("--temperature_decay", type=float, default=0.98)

    # Init
    parser.add_argument("--n_contact", type=int, default=512)
    parser.add_argument("--jitter_strength", type=float, default=0.1) 
    parser.add_argument("--distance_lower", type=float, default=0.02)
    parser.add_argument("--distance_upper", type=float, default=0.15)
    parser.add_argument("--theta_lower", type=float, default=-math.pi / 6)
    parser.add_argument("--theta_upper", type=float, default= math.pi / 6)

    # Weights (精调参数)
    parser.add_argument("--w_dis", type=float, default=100.0)
    parser.add_argument("--w_pen", type=float, default=5000.0)
    parser.add_argument("--w_spen", type=float, default=1000.0)
    parser.add_argument("--w_joints", type=float, default=1.0)
    parser.add_argument("--w_fc", type=float, default=1.0)

    args = parser.parse_args()

    os.environ["KMP_DUPLICATE_LIB_OK"] = "True"
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- 1. 确定物体列表 ----
    target_object_codes = []
    if args.use_all_objects:
        meshdata_root = "../data/meshdata"
        if os.path.exists(meshdata_root):
            all_dirs = os.listdir(meshdata_root)
            target_object_codes = [d for d in all_dirs if os.path.isdir(os.path.join(meshdata_root, d))]
            print(f"📂 扫描到 {len(target_object_codes)} 个物体。")
        else:
            print(f"❌ 找不到数据目录: {meshdata_root}")
            return
    else:
        target_object_codes = args.object_code_list

    if args.shuffle_objects:
        random.shuffle(target_object_codes)
        print("🔀 已打乱物体顺序。")

    if args.max_objects is not None and args.max_objects > 0:
        target_object_codes = target_object_codes[:args.max_objects]
        print(f"✂️ 限制处理数量为: {len(target_object_codes)} 个")

    if len(target_object_codes) == 0:
        print("❌ 没有要处理的物体！")
        return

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

    # Save args
    weight_dict = dict(w_dis=args.w_dis, w_pen=args.w_pen, w_spen=args.w_spen, w_joints=args.w_joints, w_fc=args.w_fc)
    with open(os.path.join(run_dir, "output_args.txt"), "w") as f:
        f.write(str(args) + "\nweights=" + str(weight_dict) + "\n")
    shutil.copy2(os.path.join(run_dir, "output_args.txt"), os.path.join(latest_dir, "output_args.txt"))

    # ---- models ----
    print("⏳ Loading Hand Model...")
    hand_model = HandModel(
        mjcf_path="mjcf/o7_right/o7_right_mjcf.xml",
        mesh_path="mjcf/o7_right/meshes",
        contact_points_path="mjcf/o7_right/contact_points_o7.json",
        penetration_points_path="mjcf/o7_right/penetration_points_o7.json",
        n_surface_points=8000,
        device=device,
    )
    
    object_model = ObjectModel(
        data_root_path="../data/meshdata",
        batch_size_each=args.batch_size,
        num_samples=2000,
        device=device,
    )

    # ==========================
    #      主循环
    # ==========================
    print(f"🚀 开始批量处理 {len(target_object_codes)} 个物体...")
    
    for obj_idx, obj_code in enumerate(target_object_codes):
        print("\n" + "="*50)
        print(f"📦 [{obj_idx+1}/{len(target_object_codes)}] Processing Object: {obj_code}")
        print("="*50)

        object_model.initialize([obj_code])
        print("🎲 Initializing grasps...")
        initialize_convex_hull(hand_model, object_model, args)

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

        # Init Energy
        energy, E_fc, E_dis, E_pen, E_spen, E_joints = cal_energy(hand_model, object_model, verbose=True, **weight_dict)
        energy.sum().backward(retain_graph=True)

        history = {k: [] for k in ["step", "energy", "E_fc", "E_dis", "E_pen", "E_spen", "E_joints"]}
        
        pbar = tqdm(range(1, args.n_iter + 1), desc=f"Optimizing {obj_code}")
        for step in pbar:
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

                if step % 50 == 0:
                    history["step"].append(step)
                    history["energy"].append(energy.detach().cpu().numpy())
                    history["E_fc"].append(E_fc.detach().cpu().numpy())
                    history["E_dis"].append(E_dis.detach().cpu().numpy())
                    history["E_pen"].append(E_pen.detach().cpu().numpy())
                    history["E_spen"].append(E_spen.detach().cpu().numpy())
                    history["E_joints"].append(E_joints.detach().cpu().numpy())
                    
                    avg_pen = E_pen.mean().item()
                    pbar.set_postfix({"Avg_Pen": f"{avg_pen:.5f}"})

        # [关键修复] 保存能量轨迹 (包含所有字段)
        trace_path = os.path.join(log_dir, f"energy_trace_{obj_code}_{timestamp}.npz")
        np.savez(
            trace_path,
            weights=weight_dict,
            step=np.array(history["step"], dtype=np.int32),
            energy=np.stack(history["energy"], axis=0),
            E_fc=np.stack(history["E_fc"], axis=0),
            E_dis=np.stack(history["E_dis"], axis=0),
            E_pen=np.stack(history["E_pen"], axis=0),
            E_spen=np.stack(history["E_spen"], axis=0),   # 补全
            E_joints=np.stack(history["E_joints"], axis=0) # 补全
        )
        # [关键修复] 复制到 latest，确保 plot_energy.py 能自动扫描到
        shutil.copy2(trace_path, os.path.join(latest_dir, "logs", os.path.basename(trace_path)))

        # Save Results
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

        data_list = []
        for j in range(args.batch_size):
            scale = object_model.object_scale_tensor[0][j].item()
            curr_hand_pose = hand_model.hand_pose[j].detach().cpu() 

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
                    energy=float(energy[j].item()),
                    E_fc=float(E_fc[j].item()),
                    E_dis=float(E_dis[j].item()),
                    E_pen=float(E_pen[j].item()),
                    E_spen=float(E_spen[j].item())
                )
            )

        out_npy = os.path.join(result_dir, obj_code + ".npy")
        np.save(out_npy, data_list, allow_pickle=True)
        shutil.copy2(out_npy, os.path.join(latest_dir, "results", obj_code + ".npy"))
        
        print(f"💾 结果已保存: {obj_code}.npy")

    print(f"\n✅ 全部完成。请运行 plot_energy.py 查看能量图。")

if __name__ == "__main__":
    main()