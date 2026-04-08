"""
Author: Debug Pipeline (Path & Error Check)
Description: 
    1. Runs ONLY 1 object (Bottle).
    2. PRINTS all output (No silence).
    3. CHECKS if .npy file actually exists before validation.
    4. RESOLVES 'latest' symlink to show real path.
"""

import os
import subprocess
import argparse
import sys

# ================= 配置 =================
EXP_NAME = "baseline_wpen10k_debug"  # 改个新名，确保环境干净
BASE_EXP_PATH = f"../data/experiments/{EXP_NAME}/latest"
GEN_RESULT_PATH = os.path.join(BASE_EXP_PATH, "results")
VAL_RESULT_PATH = os.path.join(BASE_EXP_PATH, "validate_results")
# =======================================

def resolve_path(path):
    """解析路径，如果是符号链接，显示真实指向"""
    if os.path.islink(path):
        real_path = os.readlink(path)
        return f"{path} -> {real_path}"
    return os.path.abspath(path)

def main():
    # 强制只跑一个 Bottle，用来测试
    target_obj = "core-bottle-1071fa4cddb2da2fc8724d5673a063a6"
    
    print(f"🔍 DEBUG MODE STARTED")
    print(f"--------------------------------------------------")
    print(f"🎯 Target Object: {target_obj}")
    print(f"📂 Exp Name     : {EXP_NAME}")
    print(f"--------------------------------------------------\n")

    # 1. 运行生成 (Generation)
    print(f"▶️  Step 1: Running Generation (main_o7.py)...")
    
    # 注意：这里去掉了 > /dev/null，报错会直接喷出来
    gen_cmd = (
        f"python main_o7.py "
        f"--object_code_list {target_obj} "
        f"--batch_size 128 "
        f"--seed 1 "
        f"--gpu 0 "
        f"--name {EXP_NAME} "
        f"--w_syn 0.0 "
        f"--w_thumb_dis 0.0 "
        f"--w_thumb_cov 0.0 "
        f"--w_opp 0.0 "
        f"--w_dis 100.0 "
        f"--w_pen 10000.0 "  # 您设定的 10000
        f"--w_fc 0.5 "
    )
    
    try:
        # shell=True 允许我们运行字符串命令
        subprocess.run(gen_cmd, shell=True, check=True)
    except subprocess.CalledProcessError as e:
        print(f"\n❌ [CRITICAL FAIL] Generation crashed! Error code: {e.returncode}")
        print("💡 Check the error message above.")
        return

    # 2. 检查生成结果 (Path Check)
    print(f"\n🕵️  Step 2: Path Inspection")
    
    # 检查 latest 链接是否创建
    exp_root = f"../data/experiments/{EXP_NAME}"
    latest_link = os.path.join(exp_root, "latest")
    
    if os.path.exists(latest_link):
        print(f"   ✅ 'latest' link exists: {resolve_path(latest_link)}")
    else:
        print(f"   ❌ [FAIL] 'latest' link NOT found at: {latest_link}")
        print("   This means main_o7.py failed to create the experiment folder.")
        return

    # 检查 .npy 文件
    expected_npy = os.path.join(GEN_RESULT_PATH, f"{target_obj}.npy")
    print(f"   🔎 Looking for grasp file at: {expected_npy}")
    
    if os.path.exists(expected_npy):
        print(f"   ✅ Grasp file found! Size: {os.path.getsize(expected_npy)} bytes")
    else:
        print(f"   ❌ [FAIL] Grasp file MISSING.")
        print("   main_o7.py ran but didn't save the file. Check arguments?")
        return

    # 3. 运行验证 (Validation)
    print(f"\n▶️  Step 3: Running Validation (validate_grasps.py)...")
    
    val_cmd = (
        f"python scripts/validate_grasps.py "
        f"--object_code {target_obj} "
        f"--grasp_path {GEN_RESULT_PATH} "  # 这里的路径必须指向存在的文件夹
        f"--mesh_path ../data/meshdata "
        f"--gpu 0 "
        f"--val_batch 128 "
    )
    
    try:
        subprocess.run(val_cmd, shell=True, check=True)
    except subprocess.CalledProcessError as e:
        print(f"\n❌ [CRITICAL FAIL] Validation crashed! Error code: {e.returncode}")
        return

    # 4. 检查最终结果
    result_npy = os.path.join(VAL_RESULT_PATH, f"{target_obj}.npy")
    if os.path.exists(result_npy):
        import numpy as np
        data = np.load(result_npy, allow_pickle=True)
        print(f"\n🎉 SUCCESS! Found {len(data)} valid grasps.")
        print(f"📊 Success Rate: {(len(data)/128)*100:.2f}%")
    else:
        print(f"\n⚠️  Validation ran, but no result file found at: {result_npy}")
        print("   This implies 0 success, OR validation script output path mismatch.")

if __name__ == "__main__":
    main()