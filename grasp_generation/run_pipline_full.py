"""
Author: Pipeline Synergy Full (w/ Golden Weights)
Description: 
    1. 注入了 2026 年初最佳的 Synergy 能量项超参数。
    2. 继承 Baseline 的大一统目录结构和验证统计逻辑。
"""

import os
import subprocess
import argparse
import numpy as np
import json
import time
from datetime import datetime

def get_success_count_from_npy(npy_file):
    if os.path.exists(npy_file):
        try:
            data = np.load(npy_file, allow_pickle=True)
            return len(data)
        except:
            return 0
    return 0

def get_extended_metrics(metrics_file):
    if os.path.exists(metrics_file):
        try:
            with open(metrics_file, 'r') as f:
                return json.load(f)
        except:
            pass
    return {"q1": "N/A", "pen_depth": "N/A", "thumb_contact": "N/A", "synergy_err": "N/A"}

def get_completed_history(log_file):
    completed_tasks = set()
    if not os.path.exists(log_file):
        return completed_tasks
    
    print(f"📖 Scanning log history: {log_file} ...")
    with open(log_file, "r") as f:
        for line in f:
            if "|" in line and "%" in line:
                parts = line.split("|")
                if len(parts) >= 2:
                    obj = parts[0].strip()
                    seed_str = parts[1].strip()
                    if obj and seed_str.isdigit():
                        key = f"{obj}_{seed_str}"
                        completed_tasks.add(key)
    return completed_tasks

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', default=0, type=int)
    parser.add_argument('--object_list_file', type=str, default="object_list_165.txt")
    parser.add_argument('--batch_size_gen', default=128, type=int)
    parser.add_argument('--batch_size_val', default=128, type=int)
    parser.add_argument('--seeds', nargs='+', type=int, default=[1, 2, 3])
    # 强行改为 Synergy_Full
    parser.add_argument('--task_type', type=str, default="wo_thumb", help="e.g., Full, Baseline, wo_Syn")
    parser.add_argument('--exp_name', type=str, default=None,
                help='Existing experiment folder name, e.g., wo_Opp_20260317_155302')
    parser.add_argument('--resume', action='store_true',
                    help='Resume from existing pipeline log and skip completed object-seed tasks')
    
    parser.add_argument('--enable_perturb_eval', action='store_true',
                        help='After standard validation, run an additional randomized perturbation validation')
    parser.add_argument('--perturb_eval_step', default=20, type=int)
    parser.add_argument('--perturb_linvel', default=0.06, type=float)
    parser.add_argument('--perturb_angvel', default=0.60, type=float)
    parser.add_argument('--perturb_seed', default=0, type=int)
    args = parser.parse_args()

    if os.path.exists(args.object_list_file):
        with open(args.object_list_file, "r") as f:
            object_codes = [line.strip() for line in f if line.strip()]
    else:
        print(f"❌ Error: List file not found! ({args.object_list_file})")
        return

    # ================= 配置大一统目录 =================
    # unified_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    # EXP_NAME = f"{args.task_type}_{unified_timestamp}"
    if args.resume and args.exp_name is not None:
        EXP_NAME = args.exp_name
    else:
        unified_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        EXP_NAME = f"{args.task_type}_{unified_timestamp}"
    
    BASE_EXP_PATH = f"../data/experiments/{EXP_NAME}"
    GEN_RESULT_PATH = os.path.join(BASE_EXP_PATH, "results")
    VAL_RESULT_PATH = os.path.join(BASE_EXP_PATH, "validate_results")
    PERT_RESULT_PATH = os.path.join(BASE_EXP_PATH, "validate_results_perturb")
    # LOG_FILENAME = f"pipeline_stats_{args.task_type}.txt" 
    LOG_FILENAME = os.path.join(BASE_EXP_PATH, f"pipeline_stats_{args.task_type}.txt")
    # ===============================================

    os.makedirs(GEN_RESULT_PATH, exist_ok=True)
    os.makedirs(VAL_RESULT_PATH, exist_ok=True)
    os.makedirs(PERT_RESULT_PATH, exist_ok=True)
    # completed_db = get_completed_history(LOG_FILENAME)
    completed_db = get_completed_history(LOG_FILENAME) if args.resume else set()
    
    if not os.path.exists(LOG_FILENAME):
        with open(LOG_FILENAME, "w") as f:
            f.write(f"\nRUN START: {args.task_type} (Golden Weights) | Unified Folder: {EXP_NAME}\n")
            # f.write(f"{'Object Code':<45} | {'Seed':<4} | {'SuccRate':<8} | {'Q1':<6} | {'PenDepth':<8} | {'Thumb%':<6} | {'SynErr':<6} | {'Time(s)':<7}\n")
            f.write(f"{'Object Code':<45} | {'Seed':<4} | {'SuccRate':<8} | {'Q1v':<10} | {'PenV(mm)':<10} | {'ThumbV%':<10} | {'SynErrV':<10} | {'Time(s)':<7}\n")
            f.write(f"{'-'*110}\n")

    print("=====================================================")
    print(f"🚀 Starting Unified Mission: {EXP_NAME}")
    print(f"📂 All data will be safely stored in: {BASE_EXP_PATH}")
    print("=====================================================\n")

    for idx, obj_code in enumerate(object_codes):
        print(f"\n📦 [{idx+1}/{len(object_codes)}] {obj_code}")
        
        for seed in args.seeds:
            task_key = f"{obj_code}_{seed}"
            if task_key in completed_db:
                print(f"   ⏩ Seed {seed}: Skipped (Done).", end=' ')
                continue

            print(f"   🌱 Seed {seed}: Running...")
            start_time = time.time()
            
            # --- A. 生成 (替换为黄金权重) ---
            gen_cmd = (
                f"python main_o7.py "
                f"--object_code_list {obj_code} "
                f"--batch_size {args.batch_size_gen} "
                f"--seed {seed} "
                f"--gpu {args.gpu} "
                f"--name {EXP_NAME} "
                # ===== 核心黄金权重区 =====--w_thumb_dis 400.0 --w_thumb_cov 20.0
                f"--w_syn 20.0 --w_dis 200.0 --w_pen 500.0 --w_spen 10.0 "
                f"--w_joints 3.0 --w_fc 10.0 --w_opp 50.0 --w_thumb_dis 0.0 --w_thumb_cov 0.0 "
                # ===== 几何距离与惩罚参数 =====
                f"--edis_topk 4 --thumb_d_target -0.003 --thumb_dis_topk 6 "
                f"--thumb_cov_k 150.0 --thumb_cov_Kmin 3.0 "
                f"--pen_allow 0.003 --pen_pow 2.0 --pen_reduce sum "
                # ===== 模拟退火流程参数 =====
                f"--n_iter 4000 --distance_lower 0.02 --distance_upper 0.15 "
                f"--theta_lower -0.523598 --theta_upper 0.523598 "
                f"--starting_temperature 20.0 --annealing_period 30 "
                f"--temperature_decay 0.998 --step_size 0.005 "
                f"--stepsize_period 50 --mu 0.98 --jitter_strength 0.1 "
                f"--switch_possibility 0.5 "
            )
            
            try:
                subprocess.run(gen_cmd, shell=True, check=True, stdout=subprocess.DEVNULL)
            except subprocess.CalledProcessError:
                print("❌ Gen Crashed!")
                continue

            gen_time = time.time() - start_time

            # --- B. 验证 ---
            val_cmd = (
                f"python scripts/validate_grasps.py "
                f"--object_code {obj_code} "
                f"--grasp_path {GEN_RESULT_PATH} "
                f"--result_path {VAL_RESULT_PATH} "
                f"--mesh_path ../data/meshdata "
                f"--gpu {args.gpu} "
                f"--val_batch {args.batch_size_val} "
                f"--sim_step 480 "
                f"--warmup_steps 120 "
                f"--threshold_dis 0.03 "
                f"--vel_lin_thresh 0.20 "
                f"--vel_ang_thresh 3.0 "
                f"--min_contact_ratio 0.10 "
                f"--min_contact_bodies 3 "
                f"--max_dist_drift 0.05 "
            )
            
            try:
                subprocess.run(val_cmd, shell=True, check=True, stdout=subprocess.DEVNULL)
                
                # --- C. 统计 ---
                npy_file = os.path.join(VAL_RESULT_PATH, f"{obj_code}.npy")
                success_n = get_success_count_from_npy(npy_file)
                rate = (success_n / args.batch_size_gen) * 100

                # --- B2. 随机扰动鲁棒性验证（可选） ---
                perturb_rate_str = "N/A"
                if args.enable_perturb_eval:
                    pert_cmd = (
                        f"python scripts/validate_grasps.py "
                        f"--object_code {obj_code} "
                        f"--grasp_path {GEN_RESULT_PATH} "
                        f"--result_path {PERT_RESULT_PATH} "
                        f"--mesh_path ../data/meshdata "
                        f"--gpu {args.gpu} "
                        f"--val_batch {args.batch_size_val} "
                        f"--hand_friction 3.0 "
                        f"--obj_friction 3.0 "
                        f"--enable_perturb "
                        f"--perturb_eval_step {args.perturb_eval_step} "
                        f"--perturb_linvel {args.perturb_linvel} "
                        f"--perturb_angvel {args.perturb_angvel} "
                        f"--perturb_seed {args.perturb_seed} "
                    )
                    subprocess.run(pert_cmd, shell=True, check=True, stdout=subprocess.DEVNULL)

                    pert_npy_file = os.path.join(PERT_RESULT_PATH, f"{obj_code}.npy")
                    pert_success_n = get_success_count_from_npy(pert_npy_file)
                    pert_rate = (pert_success_n / args.batch_size_gen) * 100.0
                    perturb_rate_str = f"{pert_rate:.1f}%"
                
                # metrics_file = os.path.join(GEN_RESULT_PATH, f"{obj_code}_metrics.json")
                metrics_file = os.path.join(VAL_RESULT_PATH, f"{obj_code}_valid_metrics.json")
                metrics = get_extended_metrics(metrics_file)
                
                q1 = metrics.get('q1_mean', 'N/A')
                pen = metrics.get('pen_depth_mean', 'N/A')
                thumb = metrics.get('thumb_contact_mean', 'N/A')
                syn = metrics.get('synergy_err_mean', 'N/A')
                
                rate_str = f"{rate:.1f}%"
                time_str = f"{gen_time:.1f}"
                if isinstance(q1, float): q1 = f"{q1:.4e}"
                if isinstance(pen, float): pen = f"{pen*1000:.2f}"
                if isinstance(thumb, float): thumb = f"{thumb*100:.2f}%"
                if isinstance(syn, float): syn = f"{syn:.6f}"

                # print(f" ✅ Rate: {rate_str} | Time: {time_str}s | SynErr: {syn}")
                print(f" ✅ Rate: {rate_str} | Perturb: {perturb_rate_str} | Time: {time_str}s | SynErr: {syn}")
                
                with open(LOG_FILENAME, "a") as f:
                    # f.write(f"{obj_code:<45} | {seed:<4} | {rate_str:<8} | {q1:<6} | {pen:<8} | {thumb:<6} | {syn:<6} | {time_str:<7}\n")
                    f.write(f"{obj_code:<45} | {seed:<4} | {rate_str:<8} | {perturb_rate_str:<8} | {q1:<6} | {pen:<8} | {thumb:<8} | {syn:<8} | {time_str:<7}\n")
                    
            except subprocess.CalledProcessError:
                print("❌ Val Crashed!")

    print("\n🏁 Mission Complete.")

if __name__ == "__main__":
    main()