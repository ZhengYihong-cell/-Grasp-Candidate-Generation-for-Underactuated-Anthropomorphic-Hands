# """
# Author: Gemini & User
# Description: 
# Batch experiment using "EDGE SEEKER" Strategy.
# Logic: 
# - HIGH Penetration Penalty (50.0): Disallow "lazy" penetration through the object face.
# - HIGH Force Closure (500.0): Drive fingers to slide along the surface to find edges.
# - HIGH Suction (1000.0): Keep palm grounded.
# """

# import os
# import random
# import subprocess
# import numpy as np
# import argparse
# import sys
# import time

# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--mesh_path', default="../data/meshdata", type=str)
#     parser.add_argument('--gpu', default=0, type=int)
#     parser.add_argument('--num_objects', default=10, type=int, help="Number of objects to test")
#     args = parser.parse_args()

#     # 1. 获取所有物体列表
#     if not os.path.exists(args.mesh_path):
#         print(f"Error: Mesh path {args.mesh_path} does not exist.")
#         return

#     all_objects = [d for d in os.listdir(args.mesh_path) if os.path.isdir(os.path.join(args.mesh_path, d))]
    
#     if len(all_objects) < args.num_objects:
#         selected_objects = all_objects
#     else:
#         selected_objects = random.sample(all_objects, args.num_objects)

#     print(f"\n🎯 Selected {len(selected_objects)} objects for Batch Experiment.")
#     print("Strategy: EDGE SEEKER (Hard Surface + Strong Slide)")
#     print("="*60)

#     results_summary = {}

#     # 2. 循环处理
#     for idx, obj_code in enumerate(selected_objects):
#         print(f"\n📦 [{idx+1}/{len(selected_objects)}] Processing: {obj_code}")
        
#         # --- A. 生成抓取 (Generation) ---
#         gen_cmd = (
#             f"python main_o7.py "
#             f"--object_code {obj_code} "
#             f"--batch_size 256 "   
#             f"--n_iter 1000 "      # [增加] 给手指滑动寻找边缘的时间
#             f"--step_size 0.005 "  
#             f"--w_dis 50.0 "     # [基线] 强吸力，贴地飞行
#             f"--w_pen 5.0 "       # [核心] 拒绝穿透！逼迫手指找边缘
#             f"--w_spen 10.0 "      # [标准]
#             f"--w_fc 500.0 "       # [强力] 驱动滑动
#             f"--w_opp 200.0 "       # [标准]
#             f"--w_joints 1.0 "
#             f"--starting_temperature 20.0 "
#             f"--temperature_decay 0.998" 
#         )
        
#         try:
#             subprocess.run(gen_cmd, shell=True, check=True)
#         except subprocess.CalledProcessError:
#             print(f"❌ Generation failed for {obj_code}")
#             results_summary[obj_code] = -1.0
#             continue

#         # --- B. 验证抓取 (Validation) ---
#         print(f"   🔍 Validating in Isaac Gym...", end='', flush=True)
        
#         val_cmd = (
#             f"python scripts/validate_grasps.py "
#             f"--object_code {obj_code} "
#             f"--grasp_path ../data/experiments/o7_init_sync/latest/results "
#             f"--mesh_path {args.mesh_path} "
#             f"--gpu {args.gpu} "
#             f"--val_batch 32 "
#             f"--penetration_threshold 20.0" 
#         )

#         try:
#             # subprocess.run(val_cmd, shell=True, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
#             subprocess.run(val_cmd, shell=True, check=True)
#         except subprocess.CalledProcessError:
#             print(f" -> ❌ Failed (Sim Crash)")
#             results_summary[obj_code] = 0.0
#             continue

#         # --- C. 读取结果 ---
#         res_file = f"../data/experiments/o7_init_sync/latest/validate_results/{obj_code}.npy"
#         if os.path.exists(res_file):
#             data = np.load(res_file, allow_pickle=True)
#             success_count = len(data)
#             total_count = 128
#             success_rate = (success_count / total_count) * 100
#             results_summary[obj_code] = success_rate
#             print(f" -> ✅ Rate: {success_rate:.1f}% ({success_count}/{total_count})")
#         else:
#             print(f" -> ⚠️ No Result File")
#             results_summary[obj_code] = 0.0

#     # 3. 最终报表
#     print("\n\n")
#     print("="*80)
#     print("📊 FINAL BATCH EXPERIMENT REPORT (EDGE SEEKER)")
#     print("="*80)
#     print(f"{'Idx':<4} | {'Object Code':<45} | {'Status':<10} | {'Rate':<8}")
#     print("-" * 80)
    
#     total_rate = 0
    
#     for i, (obj, rate) in enumerate(results_summary.items()):
#         if rate == -1.0:
#             status = "❌ Gen Err"
#             rate_str = "0.0%"
#         elif rate == 0.0:
#             status = "⚠️ Zero/Fail"
#             rate_str = "0.0%"
#         else:
#             status = "✅ Done"
#             rate_str = f"{rate:.1f}%"
#             total_rate += rate
            
#         print(f"{i+1:<4} | {obj:<45} | {status:<10} | {rate_str:<8}")
    
#     avg_rate = total_rate / len(results_summary) if results_summary else 0
#     print("="*80)
#     print(f"🏆 AVERAGE SUCCESS RATE: {avg_rate:.2f}%")
#     print("="*80)

# if __name__ == "__main__":
#     main()



"""
Author: Gemini & User
Description: 
FINE-TUNING: UNIVERSAL-500 STRATEGY.
Goal: Fix 0% on phones/books while keeping high rates on bottles.
Logic:
- w_fc=500: Keep the holding power.
- w_pen=2.5: SOFTEN the surface to allow sliding over edges (Crucial for phones).
- w_dis=200: INCREASE suction to force palm contact on thin objects.
- step_size=0.002: Slow down to stabilize the soft contact.
"""

import os
import random
import subprocess
import numpy as np
import argparse
import sys
import time
from datetime import datetime

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mesh_path', default="../data/meshdata", type=str, help="Path to object meshes")
    parser.add_argument('--gpu', default=0, type=int, help="GPU device ID")
    parser.add_argument('--num_objects', default=50, type=int, help="Number of objects to test") 
    args = parser.parse_args()

    if not os.path.exists(args.mesh_path):
        print(f"Error: Mesh path {args.mesh_path} does not exist.")
        return

    # 初始化日志
    log_filename = "success_log.txt"
    with open(log_filename, "a") as f:
        f.write(f"\n{'='*50}\nRUN: UNIVERSAL-500 (Pen=2.5, Dis=200)\n{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n{'='*50}\n")
    
    print(f"📝 Indices will be parsed and saved to: {os.path.abspath(log_filename)}")

    # 获取物体
    all_objects = [d for d in os.listdir(args.mesh_path) if os.path.isdir(os.path.join(args.mesh_path, d))]
    if len(all_objects) < args.num_objects:
        selected_objects = all_objects
    else:
        selected_objects = random.sample(all_objects, args.num_objects)

    print(f"\n🎯 Selected {len(selected_objects)} objects.")
    print("Strategy: UNIVERSAL-500 (Fc=500, Pen=2.5, Dis=200)")
    print("="*60)

    results_summary = {}

    for idx, obj_code in enumerate(selected_objects):
        print(f"\n📦 [{idx+1}/{len(selected_objects)}] {obj_code}")
        
        # --- A. 生成 (微调核心) ---
        gen_cmd = (
            f"python main_o7.py "
            f"--object_code {obj_code} "
            f"--batch_size 128 "   
            f"--n_iter 6000 "      
            f"--step_size 0.002 "  # [微调] 步长减小，因为表面变软了，需要更细腻的收敛
            f"--w_dis 200.0 "      # [微调] 强吸力！把手按在物体上，解决薄物体够不着的问题
            f"--w_pen 2.5 "        # [微调] 变软！允许大拇指挤过棱角，这是救活手机的关键
            f"--w_spen 5.0 "       # [微调] 稍微允许手指靠得更近
            f"--w_fc 500.0 "       # [保持] 大力，保住瓶子和钢琴
            f"--w_opp 200.0 "      
            f"--w_joints 1.0 "
            f"--starting_temperature 20.0 "
            f"--temperature_decay 0.998" 
        )
        
        try:
            subprocess.run(gen_cmd, shell=True, check=True)
        except subprocess.CalledProcessError:
            print(f"❌ Gen Failed")
            results_summary[obj_code] = -1.0
            continue

        # --- B. 验证 (后台解析) ---
        print(f"   🔍 Validating...", end='', flush=True)
        
        val_cmd = (
            f"python scripts/validate_grasps.py "
            f"--object_code {obj_code} "
            f"--grasp_path ../data/experiments/o7_init_sync/latest/results "
            f"--mesh_path {args.mesh_path} "
            f"--gpu {args.gpu} "
            f"--val_batch 256 "
            f"--penetration_threshold 20.0" 
        )

        try:
            # 捕获输出
            result = subprocess.run(val_cmd, shell=True, check=True, capture_output=True, text=True)
            output_log = result.stdout
            
            # --- C. 解析 ---
            passed_indices = []
            for line in output_log.split('\n'):
                if "PASS" in line and "|" in line:
                    try:
                        idx_part = line.split('|')[0].strip()
                        if idx_part.isdigit():
                            passed_indices.append(int(idx_part))
                    except:
                        pass 
            
            # 统计
            success_count = len(passed_indices)
            success_rate = (success_count / 128) * 100
            results_summary[obj_code] = success_rate
            
            print(f" -> ✅ {success_rate:.1f}%")
            
            # 存日志
            if success_count > 0:
                with open(log_filename, "a") as f:
                    f.write(f"{obj_code} | Rate: {success_rate:.1f}% | Idx: {passed_indices}\n")
                    
        except subprocess.CalledProcessError:
            print(f" -> ❌ Crash (Env/Physics)")
            results_summary[obj_code] = 0.0
            continue

    # 总结
    print("\n" + "="*40)
    print("📊 FINAL SUMMARY (Universal-500)")
    print("="*40)
    total_rate = 0
    valid = 0
    for obj, rate in results_summary.items():
        if rate >= 0:
            total_rate += rate
            valid += 1
            print(f"{obj:<40} : {rate:.1f}%")
    
    avg = total_rate / valid if valid else 0
    print("-" * 40)
    print(f"🏆 AVERAGE: {avg:.2f}%")
    print(f"📝 Indices saved to success_log.txt")

if __name__ == "__main__":
    main()