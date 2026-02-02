"""
Author: User & Gemini
Description: 
    Zero-Config Orchestrator.
    It simply calls main_o7.py and validate_grasps.py relying COMPLETELY on their internal defaults.
    No hardcoded params here -> No conflicts.
"""

import os
import subprocess
import argparse
import time
import numpy as np
from datetime import datetime

# ================= 路径配置 (仅需确认路径) =================
# 您的实验名称 (main_o7.py 中的 default="o7_init_sync")
EXP_NAME = "o7_init_sync"
BASE_EXP_PATH = f"../data/experiments/{EXP_NAME}/latest"
GEN_RESULT_PATH = os.path.join(BASE_EXP_PATH, "results")
VAL_RESULT_PATH = os.path.join(BASE_EXP_PATH, "validate_results")
# ========================================================

def get_success_count(obj_code):
    """直接读取npy文件获取验证通过的数量"""
    npy_path = os.path.join(VAL_RESULT_PATH, f"{obj_code}.npy")
    if os.path.exists(npy_path):
        try:
            return len(np.load(npy_path, allow_pickle=True))
        except:
            return 0
    return 0

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mesh_path', default="../data/meshdata", type=str)
    parser.add_argument('--gpu', default=0, type=int)
    parser.add_argument('--num_objects', default=1000, type=int, help="Max objects to run") 
    
    # 允许在这里覆盖 batch_size，因为显存大小可能变
    parser.add_argument('--batch_size_gen', default=128, type=int)
    parser.add_argument('--batch_size_val', default=128, type=int) 
    
    args = parser.parse_args()

    if not os.path.exists(args.mesh_path):
        print(f"Error: Mesh path {args.mesh_path} does not exist.")
        return

    log_filename = "pipeline_clean_log.txt"
    with open(log_filename, "a") as f:
        f.write(f"\n{'='*60}\nRUN: Zero-Config Pipeline\n{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n{'='*60}\n")
    
    print(f"📝 Logs: {os.path.abspath(log_filename)}")
    print(f"🏭 Strategy: Relying on internal defaults of main_o7.py & validate_grasps.py")

    # 获取物体列表
    all_objects = [d for d in os.listdir(args.mesh_path) if os.path.isdir(os.path.join(args.mesh_path, d))]
    all_objects.sort()
    
    selected_objects = all_objects[:args.num_objects] if len(all_objects) > args.num_objects else all_objects
    print(f"🎯 Targets: {len(selected_objects)} objects")

    results_summary = {}

    for idx, obj_code in enumerate(selected_objects):
        start_time = time.time()
        print(f"\n📦 [{idx+1}/{len(selected_objects)}] {obj_code}")
        
        # ---------------------------------------------------------
        # A. 生成 (调用 main_o7.py)
        # ---------------------------------------------------------
        print(f"   ⚙️  Gen... ", end='', flush=True)
        
        # 只传递必要的基础参数，权重全靠内部 default
        gen_cmd = (
            f"python main_o7.py "
            f"--object_code_list {obj_code} "  # 注意 main_o7 用的是 list 参数
            f"--batch_size {args.batch_size_gen} "
            f"--gpu {args.gpu} "
            f"> /dev/null 2>&1"  # 静默运行
        )
        
        try:
            subprocess.run(gen_cmd, shell=True, check=True)
            print("Done.", end='', flush=True)
        except subprocess.CalledProcessError:
            print("❌ Failed!")
            results_summary[obj_code] = -1.0
            continue

        # ---------------------------------------------------------
        # B. 验证 (调用 validate_grasps.py)
        # ---------------------------------------------------------
        print(f"  🔍 Val... ", end='', flush=True)
        
        # 只传递必要参数，物理参数全靠内部 default
        val_cmd = (
            f"python scripts/validate_grasps.py "
            f"--object_code {obj_code} "
            f"--grasp_path {GEN_RESULT_PATH} "
            f"--mesh_path {args.mesh_path} "
            f"--gpu {args.gpu} "
            f"--val_batch {args.batch_size_val} "
            f"> /dev/null 2>&1"  # 静默运行
        )

        try:
            subprocess.run(val_cmd, shell=True, check=True)
            
            # 统计
            success_count = get_success_count(obj_code)
            total_count = args.batch_size_gen
            rate = (success_count / total_count) * 100
            elapsed = time.time() - start_time
            
            print(f"✅ {rate:.2f}% ({success_count}/{total_count}) [{elapsed:.1f}s]")
            results_summary[obj_code] = rate
            
            with open(log_filename, "a") as f:
                f.write(f"{obj_code:<50} | Rate: {rate:6.2f}%\n")
                    
        except subprocess.CalledProcessError:
            print("❌ Failed!")
            results_summary[obj_code] = 0.0
            continue

    # ---------------------------------------------------------
    # C. 总结
    # ---------------------------------------------------------
    print("\n" + "="*50)
    print("📊 FINAL SUMMARY")
    total_rate = sum(r for r in results_summary.values() if r >= 0)
    valid_n = len([r for r in results_summary.values() if r >= 0])
    avg = total_rate / valid_n if valid_n else 0
    print(f"🏆 AVERAGE SUCCESS RATE: {avg:.2f}%")
    print(f"📝 Full log: {log_filename}")

if __name__ == "__main__":
    main()