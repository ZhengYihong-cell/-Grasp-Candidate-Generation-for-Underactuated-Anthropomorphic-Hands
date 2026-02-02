

"""
Author: Pipeline V4 (Smart Retry for Failed Seeds)
Description: 
    1. Single Process (Stability First).
    2. Resume Logic: Only skips if the specific Seed is marked as DONE in logs.
    3. Auto-Retry: If a Seed failed previously (no log entry), it runs it again.
"""

import os
import subprocess
import argparse
import time
import numpy as np
from datetime import datetime

# ================= 路径配置 =================
# EXP_NAME = "o7_init_sync"
# BASE_EXP_PATH = f"../data/experiments/{EXP_NAME}/latest"
EXP_NAME = "baseline_vanilla"
BASE_EXP_PATH = f"../data/experiments/{EXP_NAME}/latest"
GEN_RESULT_PATH = os.path.join(BASE_EXP_PATH, "results")
VAL_RESULT_PATH = os.path.join(BASE_EXP_PATH, "validate_results")
# LOG_FILENAME = "pipeline_full_stats.txt"
LOG_FILENAME = "pipeline_baseline_stats.txt"
# ===========================================

def get_success_count_from_npy(obj_code):
    npy_file = os.path.join(VAL_RESULT_PATH, f"{obj_code}.npy")
    if os.path.exists(npy_file):
        try:
            data = np.load(npy_file, allow_pickle=True)
            return len(data)
        except:
            return 0
    return 0

def get_completed_history(log_file):
    """
    只把那些【真正写入了成功率】的任务算作完成。
    如果之前是 Val Failed 崩溃了，日志里不会有那一行，所以这里就不会收录。
    这样脚本就会自动重跑那些 Failed 的种子。
    """
    completed_tasks = set()
    if not os.path.exists(log_file):
        return completed_tasks
    
    print(f"📖 Scanning log for successful runs...")
    with open(log_file, "r") as f:
        for line in f:
            # 必须包含 '|' 且不能是表头，且必须包含 '%' (说明算出了成功率)
            if "|" in line and "%" in line and "AVG" not in line:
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
    parser.add_argument('--mesh_path', default="../data/meshdata", type=str)
    parser.add_argument('--gpu', default=0, type=int)
    parser.add_argument('--object_list_file', type=str, default="object_list_165.txt")
    parser.add_argument('--batch_size_gen', default=128, type=int)
    parser.add_argument('--batch_size_val', default=512, type=int) # 单进程可以开大Batch
    parser.add_argument('--seeds', nargs='+', type=int, default=[1, 2, 3])

    args = parser.parse_args()

    # 1. Load List
    if os.path.exists(args.object_list_file):
        with open(args.object_list_file, "r") as f:
            object_codes = [line.strip() for line in f if line.strip()]
    else:
        print("Error: List file missing.")
        return

    # 2. Get History
    completed_db = get_completed_history(LOG_FILENAME)
    print(f"📚 Identified {len(completed_db)} successfully completed tasks. (Failed ones will be retried)")

    # 3. Init Log
    if not os.path.exists(LOG_FILENAME):
        with open(LOG_FILENAME, "w") as f:
            f.write(f"{'Object Code':<50} | {'Seed':<5} | {'Succ/Total':<12} | {'Rate':<8}\n")
            f.write(f"{'-'*80}\n")

    print(f"🚀 Pipeline V4 Start. Processing {len(object_codes)} objects...")

    for idx, obj_code in enumerate(object_codes):
        print(f"\n📦 [{idx+1}/{len(object_codes)}] {obj_code}")
        
        obj_success_counts = []
        
        for seed in args.seeds:
            task_key = f"{obj_code}_{seed}"
            
            # === 核心逻辑：只有记录在案的才跳过 ===
            if task_key in completed_db:
                print(f"   ⏩ Seed {seed}: Done.", end=' ')
                # 依然尝试读取数据用于本次统计显示（可选）
                continue

            # === 只要没记录（包括之前的 Failed），统统重跑 ===
            print(f"   🌱 Seed {seed}: Running...", end='', flush=True)
            
            # Gen
            # gen_cmd = (f"python main_o7.py --object_code_list {obj_code} --batch_size {args.batch_size_gen} "
            #            f"--seed {seed} --gpu {args.gpu} > /dev/null 2>&1")
            gen_cmd = (f"python main_o7.py --object_code_list {obj_code} --batch_size {args.batch_size_gen} "
                        f"--seed {seed} --gpu {args.gpu} "
                        f"--name baseline_vanilla "      # 区分实验名称
                        f"--w_syn 0.0 "                  # 关掉协同
                        f"--w_thumb_dis 0.0 "            # 关掉拇指距离
                        f"--w_thumb_cov 0.0 "            # 关掉拇指包络
                        f"--w_opp 0.0 "                  # 关掉对握约束
                        f"> /dev/null 2>&1")
            try:
                subprocess.run(gen_cmd, shell=True, check=True)
            except:
                print("❌ Gen Fail!")
                continue

            # Val
            val_cmd = (f"python scripts/validate_grasps.py --object_code {obj_code} --grasp_path {GEN_RESULT_PATH} "
                       f"--mesh_path {args.mesh_path} --gpu {args.gpu} --val_batch {args.batch_size_val} > /dev/null 2>&1")
            try:
                subprocess.run(val_cmd, shell=True, check=True)
                
                # Log
                success_n = get_success_count_from_npy(obj_code)
                total_n = args.batch_size_gen
                rate = (success_n / total_n) * 100
                print(f" ✅ {rate:.1f}%")
                
                with open(LOG_FILENAME, "a") as f:
                    f.write(f"{obj_code:<50} | {seed:<5} | {success_n}/{total_n:<9} | {rate:6.2f}%\n")
                    
            except:
                print("❌ Val Fail (Again)!") 
                # 如果单进程还 Fail，那可能真就是物体坏了，或者 Isaac Gym 抽风

    print("\n🏁 Mission Complete.")

if __name__ == "__main__":
    main()