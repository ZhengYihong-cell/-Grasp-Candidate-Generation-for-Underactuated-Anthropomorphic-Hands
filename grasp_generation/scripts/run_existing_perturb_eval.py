# -*- coding: utf-8 -*-
"""
run_existing_perturb_eval.py

作用：
对“已有实验目录”里的 results/*.npy 重新执行 randomized perturbation validation，
不重新生成抓取。

用法示例：
python scripts/run_existing_perturb_eval.py \
    --exp_root ../data/experiments/Synergy_Full_20260317_155302 \
    --object_list_file object_list_160.txt \
    --gpu 0 \
    --val_batch 128 \
    --hand_friction 3.0 \
    --obj_friction 3.0 \
    --sim_step 360 \
    --perturb_eval_step 20 \
    --perturb_linvel 0.06 \
    --perturb_angvel 0.60 \
    --perturb_seed 0
"""

import os
import subprocess
import argparse
import numpy as np


def get_success_count_from_npy(npy_file):
    if os.path.exists(npy_file):
        try:
            data = np.load(npy_file, allow_pickle=True)
            return len(data)
        except Exception:
            return 0
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp_root', type=str, required=True,
                        help='已有实验目录，例如 ../data/experiments/Synergy_Full_20260317_155302')
    parser.add_argument('--object_list_file', type=str, required=True)
    parser.add_argument('--gpu', default=0, type=int)
    parser.add_argument('--val_batch', default=128, type=int)
    parser.add_argument('--mesh_path', default='../data/meshdata', type=str)

    parser.add_argument('--hand_friction', default=3.0, type=float)
    parser.add_argument('--obj_friction', default=3.0, type=float)
    parser.add_argument('--sim_step', default=360, type=int)

    parser.add_argument('--perturb_eval_step', default=20, type=int)
    parser.add_argument('--perturb_linvel', default=0.06, type=float)
    parser.add_argument('--perturb_angvel', default=0.60, type=float)
    parser.add_argument('--perturb_seed', default=0, type=int)

    args = parser.parse_args()

    grasp_path = os.path.join(args.exp_root, "results")
    result_path = os.path.join(args.exp_root, "validate_results_perturb")
    log_file = os.path.join(args.exp_root, "pipeline_stats_randomized_perturbation.txt")

    os.makedirs(result_path, exist_ok=True)

    if not os.path.exists(args.object_list_file):
        raise FileNotFoundError(f"object list not found: {args.object_list_file}")

    with open(args.object_list_file, "r", encoding="utf-8") as f:
        object_codes = []
        for line in f:
            line = line.strip()
            if not line:
                continue

            # 跳过 mapping 文件表头
            if line.startswith("==="):
                continue

            # mapping 格式：提取 “完整代码:” 后面的 object code
            if "完整代码:" in line:
                code = line.split("完整代码:", 1)[1].strip()
                if code:
                    object_codes.append(code)
                continue

            # 兼容普通 object list（每行一个 object_code）
            if "|" not in line and "类别:" not in line:
                object_codes.append(line)

    with open(log_file, "w", encoding="utf-8") as f:
        f.write("RUN START: Randomized Perturbation Evaluation on Existing Results\n")
        f.write(f"{'Object Code':<45} | {'PerturbSuccRate':<15}\n")
        f.write(f"{'-'*70}\n")

    print("=====================================================")
    print("🚀 Starting randomized perturbation evaluation on existing results")
    print(f"📂 EXP ROOT: {args.exp_root}")
    print(f"📂 GRASP PATH: {grasp_path}")
    print(f"📂 RESULT PATH: {result_path}")
    print("=====================================================")

    for idx, obj_code in enumerate(object_codes):
        print(f"\n📦 [{idx+1}/{len(object_codes)}] {obj_code}")

        grasp_file = os.path.join(grasp_path, f"{obj_code}.npy")
        if not os.path.exists(grasp_file):
            print("   ⚠️ Skip: grasp file not found.")
            continue

        val_cmd = (
            f"python scripts/validate_grasps.py "
            f"--object_code {obj_code} "
            f"--grasp_path {grasp_path} "
            f"--result_path {result_path} "
            f"--mesh_path {args.mesh_path} "
            f"--gpu {args.gpu} "
            f"--val_batch {args.val_batch} "
            f"--hand_friction {args.hand_friction} "
            f"--obj_friction {args.obj_friction} "
            f"--sim_step {args.sim_step} "
            f"--enable_perturb "
            f"--perturb_eval_step {args.perturb_eval_step} "
            f"--perturb_linvel {args.perturb_linvel} "
            f"--perturb_angvel {args.perturb_angvel} "
            f"--perturb_seed {args.perturb_seed}"
        )

        try:
            subprocess.run(val_cmd, shell=True, check=True)
        except subprocess.CalledProcessError:
            print("   ❌ Validation crashed.")
            continue

        npy_file = os.path.join(result_path, f"{obj_code}.npy")
        success_n = get_success_count_from_npy(npy_file)

        # 注意：这里用当前保存 grasp 文件的长度作为分母
        total_n = get_success_count_from_npy(grasp_file)
        if total_n == 0:
            rate = 0.0
        else:
            rate = (success_n / total_n) * 100.0

        rate_str = f"{rate:.1f}%"
        print(f"   ✅ Perturb success rate: {rate_str}")

        with open(log_file, "a", encoding="utf-8") as f:
            f.write(f"{obj_code:<45} | {rate_str:<15}\n")

    print("\n🏁 Randomized perturbation evaluation complete.")
    print(f"📄 Log saved to: {log_file}")


if __name__ == "__main__":
    main()