"""
Author: Pipeline Baseline (Clean, Metrics, Unified Storage)
Description: 
    1. Generates ONE unified folder for the entire run (e.g. Baseline_20260226_1200).
    2. Ends the nightmare of generating hundreds of sub-timestamp folders.
    3. Retains all Q1, Pen Depth, Thumb, Synergy metrics and Time logic.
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
    
    print(f"📖 Scanning baseline log: {log_file} ...")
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
    # [NEW] 允许你定义这次大任务的名称
    parser.add_argument('--task_type', type=str, default="Baseline", help="e.g., Full, Baseline, wo_Syn")
    args = parser.parse_args()

    if os.path.exists(args.object_list_file):
        with open(args.object_list_file, "r") as f:
            object_codes = [line.strip() for line in f if line.strip()]
    else:
        print(f"❌ Error: List file not found!")
        return

    # ================= 配置大一统目录 =================
    # 生成类似 "Baseline_20260226_153000" 的主文件夹名
    unified_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    EXP_NAME = f"{args.task_type}_{unified_timestamp}"
    
    # 设定所有的绝对路径
    BASE_EXP_PATH = f"../data/experiments/{EXP_NAME}"
    GEN_RESULT_PATH = os.path.join(BASE_EXP_PATH, "results")
    VAL_RESULT_PATH = os.path.join(BASE_EXP_PATH, "validate_results")
    LOG_FILENAME = f"pipeline_stats_{args.task_type}.txt" # 统计文件也带上业务名
    # ===============================================

    completed_db = get_completed_history(LOG_FILENAME)
    
    if not os.path.exists(LOG_FILENAME):
        with open(LOG_FILENAME, "w") as f:
            f.write(f"\nRUN START: {args.task_type} | Unified Folder: {EXP_NAME}\n")
            f.write(f"{'Object Code':<45} | {'Seed':<4} | {'SuccRate':<8} | {'Q1':<6} | {'PenDepth':<8} | {'Thumb%':<6} | {'SynErr':<6} | {'Time(s)':<7}\n")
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
            
            # --- A. 生成 ---
            gen_cmd = (
                f"python main_o7.py "
                f"--object_code_list {obj_code} "
                f"--batch_size {args.batch_size_gen} "
                f"--seed {seed} "
                f"--gpu {args.gpu} "
                f"--name {EXP_NAME} " # 强行把这个统一的文件夹名传进去！
                # [注意！这里是 Baseline 的权重配置，如果是 Full 模型请自己修改]
                f"--w_syn 0.0 --w_thumb_dis 0.0 --w_thumb_cov 0.0 --w_opp 0.0 "
                f"--w_dis 100.0 --w_pen 10000.0 --w_fc 0.5 "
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
                f"--grasp_path {GEN_RESULT_PATH} "     # 指定生成的 .npy 目录
                f"--result_path {VAL_RESULT_PATH} "    # 指定验证后的输出目录
                f"--mesh_path ../data/meshdata "
                f"--gpu {args.gpu} "
                f"--val_batch {args.batch_size_val} "
            )
            
            try:
                subprocess.run(val_cmd, shell=True, check=True, stdout=subprocess.DEVNULL)
                
                # --- C. 统计 ---
                npy_file = os.path.join(VAL_RESULT_PATH, f"{obj_code}.npy")
                success_n = get_success_count_from_npy(npy_file)
                rate = (success_n / args.batch_size_gen) * 100
                
                metrics_file = os.path.join(GEN_RESULT_PATH, f"{obj_code}_metrics.json")
                metrics = get_extended_metrics(metrics_file)
                
                q1 = metrics.get('q1', 'N/A')
                pen = metrics.get('pen_depth', 'N/A')
                thumb = metrics.get('thumb_contact', 'N/A')
                syn = metrics.get('synergy_err', 'N/A')
                
                rate_str = f"{rate:.1f}%"
                time_str = f"{gen_time:.1f}"
                if isinstance(q1, float): q1 = f"{q1:.3f}"
                if isinstance(pen, float): pen = f"{pen:.4f}"
                if isinstance(thumb, float): thumb = f"{thumb*100:.1f}%"
                if isinstance(syn, float): syn = f"{syn:.3f}"

                print(f" ✅ Rate: {rate_str} | Time: {time_str}s")
                
                with open(LOG_FILENAME, "a") as f:
                    f.write(f"{obj_code:<45} | {seed:<4} | {rate_str:<8} | {q1:<6} | {pen:<8} | {thumb:<6} | {syn:<6} | {time_str:<7}\n")
                    
            except subprocess.CalledProcessError:
                print("❌ Val Crashed!")

    print("\n🏁 Mission Complete.")

if __name__ == "__main__":
    main()