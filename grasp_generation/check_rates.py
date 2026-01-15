import os
import glob
import numpy as np
from tqdm import tqdm

# ================= 配置区域 =================
# 1. 原始生成的抓取路径 (作为分母 Total)
GRASP_SRC_PATH = "../data/experiments/o7_init_sync/latest/results"
# 2. 验证后的结果路径 (作为分子 Passed)
VALID_RES_PATH = "../data/experiments/o7_init_sync/latest/validate_results"
# ===========================================

def load_count(path):
    """安全加载npy并返回数据行数"""
    try:
        data = np.load(path, allow_pickle=True)
        return len(data)
    except Exception as e:
        return 0

def main():
    # 找到所有验证结果文件
    valid_files = glob.glob(os.path.join(VALID_RES_PATH, "*.npy"))
    if not valid_files:
        print(f"❌ 未找到验证结果文件: {VALID_RES_PATH}")
        return

    print(f"\n{'Object Code':<55} | {'Pass':<6} | {'Total':<6} | {'Rate (%)':<8}")
    print("-" * 85)

    stats = []
    total_passed_global = 0
    total_grasps_global = 0

    for valid_f in sorted(valid_files):
        obj_code = os.path.basename(valid_f).replace(".npy", "")
        
        # 1. 获取成功数 (Pass)
        pass_count = load_count(valid_f)
        
        # 2. 获取总数 (Total) - 去原始目录找同名文件
        src_f = os.path.join(GRASP_SRC_PATH, f"{obj_code}.npy")
        if os.path.exists(src_f):
            total_count = load_count(src_f)
        else:
            # 如果找不到原始文件，假设默认Batch (虽然不准，但这只是兜底)
            total_count = 128 
            print(f"[Warn] Original file not found for {obj_code}, assuming 128.")

        # 计算
        rate = (pass_count / total_count * 100) if total_count > 0 else 0.0
        
        stats.append((obj_code, pass_count, total_count, rate))
        total_passed_global += pass_count
        total_grasps_global += total_count

        # 打印单行
        print(f"{obj_code:<55} | {pass_count:<6} | {total_count:<6} | {rate:6.2f}%")

    print("-" * 85)
    
    # 全局统计
    if total_grasps_global > 0:
        global_rate = total_passed_global / total_grasps_global * 100
        print(f"🏆 Final Summary: {total_passed_global}/{total_grasps_global} passed.")
        print(f"📈 Global Success Rate: {global_rate:.2f}%")
    else:
        print("No grasps found.")

if __name__ == "__main__":
    main()