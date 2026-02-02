# """
# Author: Pipeline V2 (Multi-Seed & Full Stats)
# Description: 
#     1. Iterates through Object List.
#     2. For each object, runs multiple Random Seeds (e.g., 1, 2, 3).
#     3. Logs RAW COUNTS (Success/Total) and Success Rate.
#     4. Calculates Mean & Std Dev for robustness.
# """

# import os
# import subprocess
# import argparse
# import time
# import numpy as np
# from datetime import datetime

# # ================= 路径配置 =================
# # 必须与 main_o7.py 中的默认配置一致
# EXP_NAME = "o7_init_sync"
# BASE_EXP_PATH = f"../data/experiments/{EXP_NAME}/latest"
# # 生成结果通常在 results，验证结果在 validate_results
# GEN_RESULT_PATH = os.path.join(BASE_EXP_PATH, "results")
# VAL_RESULT_PATH = os.path.join(BASE_EXP_PATH, "validate_results")
# # ===========================================

# def get_success_count_from_npy(obj_code):
#     """
#     读取验证后的 .npy 文件，返回成功的抓取数量。
#     Validate 脚本输出的 npy 文件里存的是成功的 index 列表。
#     """
#     npy_file = os.path.join(VAL_RESULT_PATH, f"{obj_code}.npy")
#     if os.path.exists(npy_file):
#         try:
#             data = np.load(npy_file, allow_pickle=True)
#             return len(data) # 列表长度即为成功数量
#         except Exception as e:
#             print(f"   ⚠️ Error reading npy: {e}")
#             return 0
#     return 0

# def main():
#     parser = argparse.ArgumentParser()
    
#     # 基础配置
#     parser.add_argument('--mesh_path', default="../data/meshdata", type=str)
#     parser.add_argument('--gpu', default=0, type=int)
#     parser.add_argument('--object_list_file', type=str, default="object_list_165.txt", help="File containing list of objects")
    
#     # 核心参数
#     parser.add_argument('--batch_size_gen', default=128, type=int, help="Total attempts per seed")
#     parser.add_argument('--batch_size_val', default=128, type=int, help="Simulation batch size")
    
#     # [升级] 多种子支持: 默认跑 1, 2, 3
#     parser.add_argument('--seeds', nargs='+', type=int, default=[1, 2, 3], help="List of seeds to run per object")

#     args = parser.parse_args()

#     # 1. 获取物体列表
#     if args.object_list_file and os.path.exists(args.object_list_file):
#         print(f"📂 Loading object list from: {args.object_list_file}")
#         with open(args.object_list_file, "r") as f:
#             object_codes = [line.strip() for line in f if line.strip()]
#     else:
#         print("⚠️ No list file provided, scanning directory...")
#         object_codes = [d for d in os.listdir(args.mesh_path) if os.path.isdir(os.path.join(args.mesh_path, d))]
#         object_codes.sort()

#     # 2. 初始化日志
#     log_filename = "pipeline_full_stats.txt"
#     with open(log_filename, "a") as f:
#         f.write(f"\n\n{'='*80}\n")
#         f.write(f"RUN START: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
#         f.write(f"Seeds: {args.seeds} | Batch Gen: {args.batch_size_gen}\n")
#         f.write(f"{'-'*80}\n")
#         f.write(f"{'Object Code':<50} | {'Seed':<5} | {'Succ/Total':<12} | {'Rate':<8}\n")
#         f.write(f"{'-'*80}\n")

#     print(f"🚀 Start Pipeline V2. Targets: {len(object_codes)} objects. Seeds: {args.seeds}")
    
#     # 3. 全局统计变量
#     global_total_gen = 0
#     global_total_success = 0
    
#     # 开始循环物体
#     for idx, obj_code in enumerate(object_codes):
#         print(f"\n📦 [{idx+1}/{len(object_codes)}] {obj_code}")
        
#         obj_success_counts = [] # 记录该物体每个种子的成功数
        
#         # 开始循环种子
#         for seed in args.seeds:
#             print(f"   🌱 Seed {seed}: ", end='', flush=True)
            
#             # --- A. 生成 (Gen) ---
#             # 这里的 --seed 传入 main_o7.py
#             gen_cmd = (
#                 f"python main_o7.py "
#                 f"--object_code_list {obj_code} "
#                 f"--batch_size {args.batch_size_gen} "
#                 f"--seed {seed} "  # [关键] 传入当前种子
#                 f"--gpu {args.gpu} "
#                 f"> /dev/null 2>&1"
#             )
            
#             try:
#                 subprocess.run(gen_cmd, shell=True, check=True)
#             except subprocess.CalledProcessError:
#                 print("❌ Gen Failed!", end=' ')
#                 continue # 跳过这个种子

#             # --- B. 验证 (Val) ---
#             val_cmd = (
#                 f"python scripts/validate_grasps.py "
#                 f"--object_code {obj_code} "
#                 f"--grasp_path {GEN_RESULT_PATH} "
#                 f"--mesh_path {args.mesh_path} "
#                 f"--gpu {args.gpu} "
#                 f"--val_batch {args.batch_size_val} "
#                 f"> /dev/null 2>&1"
#             )
            
#             try:
#                 subprocess.run(val_cmd, shell=True, check=True)
                
#                 # --- C. 立即记录数据 (防止被下一个种子覆盖) ---
#                 success_n = get_success_count_from_npy(obj_code)
#                 total_n = args.batch_size_gen
#                 rate = (success_n / total_n) * 100
                
#                 obj_success_counts.append(success_n)
                
#                 # 更新全局计数
#                 global_total_gen += total_n
#                 global_total_success += success_n

#                 print(f"✅ {success_n}/{total_n} ({rate:.1f}%)", end='  ')
                
#                 # 写入日志 (实时写入)
#                 with open(log_filename, "a") as f:
#                     f.write(f"{obj_code:<50} | {seed:<5} | {success_n}/{total_n:<9} | {rate:6.2f}%\n")
                    
#             except subprocess.CalledProcessError:
#                 print("❌ Val Failed!", end=' ')
        
#         # --- D. 物体级统计 (Mean & Std) ---
#         if obj_success_counts:
#             avg_count = np.mean(obj_success_counts)
#             std_count = np.std(obj_success_counts)
#             avg_rate = (avg_count / args.batch_size_gen) * 100
            
#             print(f"\n   📊 Stats: Mean={avg_rate:.2f}% (±{std_count:.1f} grasps)")
            
#             with open(log_filename, "a") as f:
#                  f.write(f"{'   >>> AVG':<50} | All   | {avg_count:.1f}/{args.batch_size_gen:<7} | {avg_rate:6.2f}% (Std: {std_count:.1f})\n")
#         else:
#             print("\n   ⚠️ No successful runs for this object.")

#     # 4. 最终汇总
#     print("\n" + "="*60)
#     print("🏆 GRAND SUMMARY")
#     print(f"Total Objects Processed: {len(object_codes)}")
#     print(f"Total Grasps Generated : {global_total_gen}")
#     print(f"Total Grasps Succeeded : {global_total_success}")
    
#     grand_rate = 0
#     if global_total_gen > 0:
#         grand_rate = (global_total_success / global_total_gen) * 100
#     print(f"Global Success Rate    : {grand_rate:.2f}%")
    
#     with open(log_filename, "a") as f:
#         f.write("="*80 + "\n")
#         f.write(f"GRAND SUMMARY:\n")
#         f.write(f"Total Generated: {global_total_gen}\n")
#         f.write(f"Total Success  : {global_total_success}\n")
#         f.write(f"Global Rate    : {grand_rate:.2f}%\n")
#         f.write("="*80 + "\n")

#     print(f"📝 Full detailed log saved to: {log_filename}")

# if __name__ == "__main__":
#     main()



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
EXP_NAME = "o7_init_sync"
BASE_EXP_PATH = f"../data/experiments/{EXP_NAME}/latest"
GEN_RESULT_PATH = os.path.join(BASE_EXP_PATH, "results")
VAL_RESULT_PATH = os.path.join(BASE_EXP_PATH, "validate_results")
LOG_FILENAME = "pipeline_full_stats.txt"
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
            gen_cmd = (f"python main_o7.py --object_code_list {obj_code} --batch_size {args.batch_size_gen} "
                       f"--seed {seed} --gpu {args.gpu} > /dev/null 2>&1")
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