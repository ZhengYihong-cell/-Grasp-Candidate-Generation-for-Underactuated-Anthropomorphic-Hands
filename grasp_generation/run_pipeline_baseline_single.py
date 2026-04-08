"""
Author: Baseline Debugger (Single Object)
Description: 
    1. Runs ONLY for one specific object (core-cellphone...).
    2. Modified weights to force contact (High w_dis) since synergy is 0.
    3. Saves logs to a separate file.
"""

import os
import subprocess
import argparse
import time
import numpy as np
from datetime import datetime

# ================= 路径配置 =================
# 使用 baseline 专用的文件夹，避免覆盖主实验数据
EXP_NAME = "baseline_vanilla"
BASE_EXP_PATH = f"../data/experiments/{EXP_NAME}/latest"
GEN_RESULT_PATH = os.path.join(BASE_EXP_PATH, "results")
VAL_RESULT_PATH = os.path.join(BASE_EXP_PATH, "validate_results")

# [修改 3] 独立的日志文件，方便调试
LOG_FILENAME = "baseline_single_test_log.txt"

# [修改 2] 指定要调试的单一物体
TARGET_OBJECT = "core-cellphone-1105c21040f11b4aec5c418afd946fad"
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

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mesh_path', default="../data/meshdata", type=str)
    parser.add_argument('--gpu', default=0, type=int)
    # 调试模式下，Batch size 保持默认即可
    parser.add_argument('--batch_size_gen', default=128, type=int)
    parser.add_argument('--batch_size_val', default=512, type=int) 
    parser.add_argument('--seeds', nargs='+', type=int, default=[1, 2, 3])

    args = parser.parse_args()

    # 1. 强制设定物体列表为单一个体
    object_codes = [TARGET_OBJECT]

    # 2. 初始化日志 (如果不存在则写入表头)
    # 注意：调试模式下，我们希望每次都能看到新结果，所以这里用 "a" 追加，
    # 但您可以在运行前手动删掉这个 log 文件
    if not os.path.exists(LOG_FILENAME):
        with open(LOG_FILENAME, "w") as f:
            f.write(f"{'Object Code':<50} | {'Seed':<5} | {'Succ/Total':<12} | {'Rate':<8}\n")
            f.write(f"{'-'*80}\n")

    print(f"🚀 Baseline Single Debug. Target: {TARGET_OBJECT}")
    print(f"📂 Log file: {LOG_FILENAME}")

    for idx, obj_code in enumerate(object_codes):
        print(f"\n📦 [{idx+1}/{len(object_codes)}] {obj_code}")
        
        for seed in args.seeds:
            print(f"   🌱 Seed {seed}: Running...", end='', flush=True)
            
            # [修改 1] 核心：Baseline 权重调整
            # 策略：Synergy=0 (无脑), 所以必须加大 Distance (吸附) 和 FC (接触)
            gen_cmd = (
                f"python main_o7.py "
                f"--object_code_list {obj_code} "
                f"--batch_size {args.batch_size_gen} "
                f"--seed {seed} "
                f"--gpu {args.gpu} "
                f"--name {EXP_NAME} "            # 实验文件夹名
                # --- Baseline 削弱项 ---
                f"--w_syn 0.0 "                  # 关掉协同 (手指独立)
                f"--w_thumb_dis 0.0 "            # 关掉拇指引导
                f"--w_thumb_cov 0.0 "            # 关掉拇指包络
                f"--w_opp 0.0 "                  # 关掉对握
                # --- Baseline 增强项 (为了破 0) ---
                f"--w_dis 100.0 "                # [关键] 强吸附！(默认约20)
                f"--w_pen 1000.0 "               # [关键] 强防穿透！(默认约100-500)
                f"--w_fc 0.5 "                   # [关键] 稍微放宽一点接触要求(默认约1.0-2.0)
                f"> /dev/null 2>&1"
            )
            
            try:
                # 运行生成
                subprocess.run(gen_cmd, shell=True, check=True)
            except subprocess.CalledProcessError:
                print("❌ Gen Fail!")
                continue

            # 运行验证
            val_cmd = (
                f"python scripts/validate_grasps.py "
                f"--object_code {obj_code} "
                f"--grasp_path {GEN_RESULT_PATH} "
                f"--mesh_path {args.mesh_path} "
                f"--gpu {args.gpu} "
                f"--val_batch {args.batch_size_val} "
                f"> /dev/null 2>&1"
            )
            
            try:
                subprocess.run(val_cmd, shell=True, check=True)
                
                # 记录结果
                success_n = get_success_count_from_npy(obj_code)
                total_n = args.batch_size_gen
                rate = (success_n / total_n) * 100
                print(f" ✅ {rate:.1f}%")
                
                with open(LOG_FILENAME, "a") as f:
                    f.write(f"{obj_code:<50} | {seed:<5} | {success_n}/{total_n:<9} | {rate:6.2f}%\n")
                    
            except subprocess.CalledProcessError:
                print("❌ Val Fail!") 

    print("\n🏁 Single Test Complete.")

if __name__ == "__main__":
    main()