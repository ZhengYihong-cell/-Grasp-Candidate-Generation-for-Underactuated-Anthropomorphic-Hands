# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-

# """
# run_posthoc_vs_ours.py

# Purpose:
#     Small-scale supporting study for:
#         Ours (active-space optimization)
#         vs
#         Post-hoc mimic enforcement (full-space optimization + posthoc projection)

# How it works:
#     For each object and each seed:
#         1) run main_o7.py for Ours
#         2) run validate_grasps.py with --no_force
#         3) collect metrics
#         4) run main_o7.py for Posthoc
#         5) run validate_grasps.py with --no_force
#         6) collect metrics
#     Finally write a summary CSV + TXT.

# Put this file under:
#     grasp_generation/run_posthoc_vs_ours.py

# Run:
#     python run_posthoc_vs_ours.py
# """

# import os
# import csv
# import json
# import time
# import shutil
# import subprocess
# from datetime import datetime
# from typing import Dict, List, Optional

# import numpy as np


# # ============================================================
# # 0. USER CONFIG: 直接在这里改
# # ============================================================

# GPU = 0

# # 直接在这里写你要跑的 object code
# OBJECT_CODES = [
#     "core-bottle-1071fa4cddb2da2fc8724d5673a063a6",
#     "core-bowl-11547e8d8f143557525b133235812833",
#     "core-can-10c9a321485711a88051229d056d81db",
#     "core-cellphone-1105c21040f11b4aec5c418afd946fad",
# ]

# # 直接在这里写 seed
# SEEDS = [1, 2]

# # 批大小与迭代
# BATCH_SIZE_GEN = 128
# BATCH_SIZE_VAL = 128
# N_ITER = 4000

# # 是否开启 resume：若对应 validate_results 已存在，则跳过
# RESUME = True

# # 统一标签
# STUDY_TAG = f"PosthocSupportingStudy_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

# # ===== 你当前主实验参数 =====
# COMMON_MAIN_ARGS = [
#     "--batch_size", str(BATCH_SIZE_GEN),
#     "--n_iter", str(N_ITER),

#     "--w_dis", "200.0",
#     "--w_pen", "500.0",
#     "--w_spen", "10.0",
#     "--w_joints", "3.0",
#     "--w_fc", "10.0",
#     "--w_opp", "50.0",
#     "--w_syn", "20.0",
#     "--w_thumb_dis", "400.0",
#     "--w_thumb_cov", "20.0",

#     "--edis_topk", "4",
#     "--thumb_d_target", "-0.003",
#     "--thumb_dis_topk", "6",
#     "--thumb_cov_k", "150.0",
#     "--thumb_cov_Kmin", "3.0",

#     "--pen_allow", "0.003",
#     "--pen_pow", "2.0",
#     "--pen_reduce", "sum",

#     "--distance_lower", "0.02",
#     "--distance_upper", "0.15",

#     "--starting_temperature", "20.0",
#     "--annealing_period", "30",
#     "--temperature_decay", "0.998",
#     "--step_size", "0.005",
#     "--stepsize_period", "50",
#     "--mu", "0.98",
#     "--jitter_strength", "0.1",
#     "--switch_possibility", "0.5",
# ]

# # validate_grasps.py 额外参数
# VALIDATE_EXTRA_ARGS = [
#     "--mesh_path", "../data/meshdata",
#     "--val_batch", str(BATCH_SIZE_VAL),
#     "--no_force",   # supporting study 必须加这个
# ]


# # ============================================================
# # 1. PATHS
# # ============================================================

# THIS_DIR = os.path.dirname(os.path.abspath(__file__))
# os.chdir(THIS_DIR)

# DATA_EXP_ROOT = os.path.normpath(os.path.join(THIS_DIR, "..", "data", "experiments"))
# SUMMARY_ROOT = os.path.join(DATA_EXP_ROOT, STUDY_TAG)

# os.makedirs(SUMMARY_ROOT, exist_ok=True)

# SUMMARY_CSV = os.path.join(SUMMARY_ROOT, "summary.csv")
# SUMMARY_TXT = os.path.join(SUMMARY_ROOT, "summary.txt")
# RUN_META_JSON = os.path.join(SUMMARY_ROOT, "run_meta.json")


# # ============================================================
# # 2. HELPERS
# # ============================================================

# def safe_run(cmd: List[str], log_prefix: str = "") -> bool:
#     """Run a subprocess and return True/False."""
#     try:
#         print(f"{log_prefix}▶ Running:")
#         print(" ".join(cmd))
#         subprocess.run(cmd, check=True)
#         return True
#     except subprocess.CalledProcessError as e:
#         print(f"{log_prefix}❌ Command failed with return code {e.returncode}")
#         return False


# def get_exp_name(method: str, seed: int) -> str:
#     return f"{STUDY_TAG}_{method}_s{seed}"


# def get_result_paths(exp_name: str) -> Dict[str, str]:
#     exp_root = os.path.join(DATA_EXP_ROOT, exp_name)
#     return {
#         "exp_root": exp_root,
#         "result_dir": os.path.join(exp_root, "results"),
#         "validate_dir": os.path.join(exp_root, "validate_results"),
#     }


# def validated_npy_path(exp_name: str, obj_code: str) -> str:
#     return os.path.join(DATA_EXP_ROOT, exp_name, "validate_results", f"{obj_code}.npy")


# def raw_result_npy_path(exp_name: str, obj_code: str) -> str:
#     return os.path.join(DATA_EXP_ROOT, exp_name, "results", f"{obj_code}.npy")


# def metrics_json_path(exp_name: str, obj_code: str) -> str:
#     return os.path.join(DATA_EXP_ROOT, exp_name, "results", f"{obj_code}_metrics.json")


# def get_validated_count(npy_file: str) -> int:
#     if not os.path.exists(npy_file):
#         return 0
#     try:
#         data = np.load(npy_file, allow_pickle=True)
#         return len(data)
#     except Exception:
#         return 0


# def get_metrics(metrics_file: str) -> Dict[str, Optional[float]]:
#     out = {
#         "q1": None,
#         "pen_depth": None,
#         "thumb_contact": None,
#         "synergy_err": None,
#     }
#     if not os.path.exists(metrics_file):
#         return out
#     try:
#         with open(metrics_file, "r") as f:
#             d = json.load(f)
#         for k in out.keys():
#             if k in d:
#                 out[k] = d[k]
#     except Exception:
#         pass
#     return out


# def get_estimated_count_from_raw(raw_npy_file: str, penetration_threshold: float = 0.001) -> int:
#     """
#     Validate script uses:
#         estimated = E_pen_array < penetration_threshold
#     """
#     if not os.path.exists(raw_npy_file):
#         return 0
#     try:
#         data = np.load(raw_npy_file, allow_pickle=True)
#         cnt = 0
#         for item in data:
#             e_pen = item.get("E_pen", None)
#             if e_pen is not None and e_pen < penetration_threshold:
#                 cnt += 1
#         return cnt
#     except Exception:
#         return 0


# def append_summary_row(row: Dict):
#     file_exists = os.path.exists(SUMMARY_CSV)
#     with open(SUMMARY_CSV, "a", newline="") as f:
#         writer = csv.DictWriter(f, fieldnames=list(row.keys()))
#         if not file_exists:
#             writer.writeheader()
#         writer.writerow(row)


# def append_summary_text(text: str):
#     with open(SUMMARY_TXT, "a") as f:
#         f.write(text + "\n")


# def method_main_cmd(method: str, exp_name: str, obj_code: str, seed: int) -> List[str]:
#     """
#     method:
#         "ours"
#         "posthoc"
#     """
#     cmd = [
#         "python", "main_o7.py",
#         "--gpu", str(GPU),
#         "--name", exp_name,
#         "--seed", str(seed),
#         "--object_code_list", obj_code,
#     ] + COMMON_MAIN_ARGS

#     if method == "ours":
#         cmd += ["--opt_space", "active"]
#     elif method == "posthoc":
#         cmd += ["--opt_space", "full", "--posthoc_mimic_enforce"]
#     else:
#         raise ValueError(f"Unknown method: {method}")

#     return cmd


# def method_validate_cmd(exp_name: str, obj_code: str) -> List[str]:
#     paths = get_result_paths(exp_name)
#     cmd = [
#         "python", "scripts/validate_grasps.py",
#         "--gpu", str(GPU),
#         "--object_code", obj_code,
#         "--grasp_path", paths["result_dir"],
#         "--result_path", paths["validate_dir"],
#     ] + VALIDATE_EXTRA_ARGS
#     return cmd


# def maybe_skip(exp_name: str, obj_code: str) -> bool:
#     """
#     Resume rule:
#     If validated result already exists, skip this object.
#     """
#     if not RESUME:
#         return False
#     val_file = validated_npy_path(exp_name, obj_code)
#     return os.path.exists(val_file)


# def run_one(method: str, obj_code: str, seed: int):
#     exp_name = get_exp_name(method, seed)
#     paths = get_result_paths(exp_name)

#     os.makedirs(paths["result_dir"], exist_ok=True)
#     os.makedirs(paths["validate_dir"], exist_ok=True)

#     if maybe_skip(exp_name, obj_code):
#         print(f"⏩ Skip existing: method={method}, seed={seed}, obj={obj_code}")
#         return

#     print("\n" + "=" * 90)
#     print(f"🚀 METHOD={method.upper()} | SEED={seed} | OBJECT={obj_code}")
#     print("=" * 90)

#     t0 = time.time()

#     # 1) Generation
#     gen_cmd = method_main_cmd(method, exp_name, obj_code, seed)
#     ok = safe_run(gen_cmd, log_prefix="[GEN] ")
#     if not ok:
#         append_summary_text(f"[FAILED][GEN] method={method}, seed={seed}, obj={obj_code}")
#         return

#     t_gen = time.time() - t0

#     # 2) Validation
#     t1 = time.time()
#     val_cmd = method_validate_cmd(exp_name, obj_code)
#     ok = safe_run(val_cmd, log_prefix="[VAL] ")
#     if not ok:
#         append_summary_text(f"[FAILED][VAL] method={method}, seed={seed}, obj={obj_code}")
#         return

#     t_val = time.time() - t1
#     t_total = time.time() - t0

#     # 3) Collect stats
#     raw_npy = raw_result_npy_path(exp_name, obj_code)
#     val_npy = validated_npy_path(exp_name, obj_code)
#     metrics_json = metrics_json_path(exp_name, obj_code)

#     valid_count = get_validated_count(val_npy)
#     estimated_count = get_estimated_count_from_raw(raw_npy, penetration_threshold=0.001)
#     metrics = get_metrics(metrics_json)

#     row = {
#         "method": method,
#         "seed": seed,
#         "object_code": obj_code,
#         "batch_size": BATCH_SIZE_GEN,
#         "estimated_count": estimated_count,
#         "estimated_rate": round(estimated_count / BATCH_SIZE_GEN * 100.0, 4),
#         "validated_count": valid_count,
#         "validated_rate": round(valid_count / BATCH_SIZE_GEN * 100.0, 4),
#         "q1": metrics["q1"],
#         "pen_depth": metrics["pen_depth"],
#         "thumb_contact": metrics["thumb_contact"],
#         "synergy_err": metrics["synergy_err"],
#         "gen_time_sec": round(t_gen, 3),
#         "val_time_sec": round(t_val, 3),
#         "total_time_sec": round(t_total, 3),
#         "exp_name": exp_name,
#     }
#     append_summary_row(row)

#     msg = (
#         f"[DONE] method={method}, seed={seed}, obj={obj_code}, "
#         f"estimated={estimated_count}/{BATCH_SIZE_GEN}, "
#         f"valid={valid_count}/{BATCH_SIZE_GEN}, "
#         f"rate={valid_count / BATCH_SIZE_GEN * 100.0:.2f}%, "
#         f"q1={metrics['q1']}, thumb={metrics['thumb_contact']}, "
#         f"time={t_total:.1f}s"
#     )
#     print(msg)
#     append_summary_text(msg)


# def summarize_final():
#     if not os.path.exists(SUMMARY_CSV):
#         print("⚠️ No summary.csv found. Nothing to summarize.")
#         return

#     rows = []
#     with open(SUMMARY_CSV, "r") as f:
#         reader = csv.DictReader(f)
#         for row in reader:
#             rows.append(row)

#     if len(rows) == 0:
#         print("⚠️ summary.csv is empty.")
#         return

#     def collect(method_name: str):
#         vals = []
#         for r in rows:
#             if r["method"] == method_name:
#                 try:
#                     vals.append(float(r["validated_rate"]))
#                 except Exception:
#                     pass
#         return vals

#     ours = collect("ours")
#     posthoc = collect("posthoc")

#     append_summary_text("\n" + "#" * 90)
#     append_summary_text("FINAL SUMMARY")
#     append_summary_text("#" * 90)

#     if ours:
#         append_summary_text(f"Ours mean validated rate   : {np.mean(ours):.4f}%")
#     if posthoc:
#         append_summary_text(f"Posthoc mean validated rate: {np.mean(posthoc):.4f}%")
#     if ours and posthoc:
#         append_summary_text(f"Gap (Ours - Posthoc)       : {np.mean(ours) - np.mean(posthoc):.4f} pts")

#     print("\n" + "#" * 90)
#     print("FINAL SUMMARY")
#     print("#" * 90)
#     if ours:
#         print(f"Ours mean validated rate   : {np.mean(ours):.4f}%")
#     if posthoc:
#         print(f"Posthoc mean validated rate: {np.mean(posthoc):.4f}%")
#     if ours and posthoc:
#         print(f"Gap (Ours - Posthoc)       : {np.mean(ours) - np.mean(posthoc):.4f} pts")
#     print("#" * 90 + "\n")


# # ============================================================
# # 3. MAIN
# # ============================================================

# def main():
#     meta = {
#         "study_tag": STUDY_TAG,
#         "gpu": GPU,
#         "object_codes": OBJECT_CODES,
#         "seeds": SEEDS,
#         "batch_size_gen": BATCH_SIZE_GEN,
#         "batch_size_val": BATCH_SIZE_VAL,
#         "n_iter": N_ITER,
#         "resume": RESUME,
#         "common_main_args": COMMON_MAIN_ARGS,
#         "validate_extra_args": VALIDATE_EXTRA_ARGS,
#     }
#     with open(RUN_META_JSON, "w") as f:
#         json.dump(meta, f, indent=2)

#     append_summary_text("=" * 90)
#     append_summary_text(f"RUN START: {STUDY_TAG}")
#     append_summary_text(f"GPU={GPU}, OBJECTS={len(OBJECT_CODES)}, SEEDS={SEEDS}")
#     append_summary_text("=" * 90)

#     print("=" * 90)
#     print(f"RUN START: {STUDY_TAG}")
#     print(f"GPU={GPU}")
#     print(f"OBJECTS={len(OBJECT_CODES)}")
#     print(f"SEEDS={SEEDS}")
#     print(f"SUMMARY ROOT={SUMMARY_ROOT}")
#     print("=" * 90)

#     # 先 ours，再 posthoc；也可以交错，但这样更清晰
#     for seed in SEEDS:
#         for obj_code in OBJECT_CODES:
#             run_one("ours", obj_code, seed)

#     for seed in SEEDS:
#         for obj_code in OBJECT_CODES:
#             run_one("posthoc", obj_code, seed)

#     summarize_final()


# if __name__ == "__main__":
#     main()








































#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
run_posthoc_vs_ours_33cat.py

目标：
1. 从 object_index_mapping.txt 中按“类别”自动分组
2. 每个类别随机抽 1 个物体（共 33 类 -> 33 个物体）
3. 对每个物体、每个 seed，自动运行：
   - Ours (active-space optimization)
   - Post-hoc mimic enforcement (full-space optimization + posthoc projection)
4. 自动执行 validate_grasps.py，并固定使用 --no_force
5. 所有结果放在 experiments 下的一个总目录里，避免 experiments 根目录过乱

目录结构示意：
../data/experiments/PosthocSupportingStudy33_YYYYmmdd_HHMMSS/
    run_meta.json
    selected_objects.txt
    selected_objects_with_category.txt
    summary.csv
    summary.txt
    logs/
        gen_ours_s1_core-bottle-....log
        val_ours_s1_core-bottle-....log
        ...
    ours_s1/
        results/
        validate_results/
    ours_s2/
        ...
    ours_s3/
        ...
    posthoc_s1/
        ...
    posthoc_s2/
        ...
    posthoc_s3/
        ...

运行方式：
    cd ~/Projects/DexGraspNet/DexGraspNet-main/grasp_generation
    python run_posthoc_vs_ours_33cat.py
"""

import os
import re
import csv
import json
import time
import random
import subprocess
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np


# ============================================================
# 0. 你只需要改这里
# ============================================================

GPU = 0
SEEDS = [1, 2, 3]

BATCH_SIZE_GEN = 128
BATCH_SIZE_VAL = 128
N_ITER = 4000

# 用于“每类随机抽 1 个物体”的随机种子
# 固定它，实验可复现
CATEGORY_PICK_SEED = 20260408

# 如果中断后重跑，已完成的 object-seed-method 会自动跳过
RESUME = True

# object_index_mapping.txt 放在 grasp_generation 根目录
MAPPING_FILE = "object_index_mapping.txt"

# 总实验目录名
GROUP_NAME = f"PosthocSupportingStudy33_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

# main_o7.py 共用参数（与你当前主实验一致）
COMMON_MAIN_ARGS = [
    "--batch_size", str(BATCH_SIZE_GEN),
    "--n_iter", str(N_ITER),

    "--w_dis", "200.0",
    "--w_pen", "500.0",
    "--w_spen", "10.0",
    "--w_joints", "3.0",
    "--w_fc", "10.0",
    "--w_opp", "50.0",
    "--w_syn", "20.0",
    "--w_thumb_dis", "400.0",
    "--w_thumb_cov", "20.0",

    "--edis_topk", "4",
    "--thumb_d_target", "-0.003",
    "--thumb_dis_topk", "6",
    "--thumb_cov_k", "150.0",
    "--thumb_cov_Kmin", "3.0",

    "--pen_allow", "0.003",
    "--pen_pow", "2.0",
    "--pen_reduce", "sum",

    "--distance_lower", "0.02",
    "--distance_upper", "0.15",

    "--starting_temperature", "20.0",
    "--annealing_period", "30",
    "--temperature_decay", "0.998",
    "--step_size", "0.005",
    "--stepsize_period", "50",
    "--mu", "0.98",
    "--jitter_strength", "0.1",
    "--switch_possibility", "0.5",
]

VALIDATE_EXTRA_ARGS = [
    "--mesh_path", "../data/meshdata",
    "--val_batch", str(BATCH_SIZE_VAL),
    "--no_force",
    "--sim_step", "480",
    "--warmup_steps", "120",
    "--threshold_dis", "0.03",
    "--vel_lin_thresh", "0.20",
    "--vel_ang_thresh", "3.0",
    "--min_contact_ratio", "0.10",
    "--min_contact_bodies", "3",
    "--max_dist_drift", "0.05",
]


# ============================================================
# 1. 基础路径
# ============================================================

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(THIS_DIR)

EXPERIMENTS_ROOT = os.path.normpath(os.path.join(THIS_DIR, "..", "data", "experiments"))
GROUP_ROOT = os.path.join(EXPERIMENTS_ROOT, GROUP_NAME)
LOG_ROOT = os.path.join(GROUP_ROOT, "logs")

os.makedirs(GROUP_ROOT, exist_ok=True)
os.makedirs(LOG_ROOT, exist_ok=True)

SUMMARY_CSV = os.path.join(GROUP_ROOT, "summary.csv")
SUMMARY_TXT = os.path.join(GROUP_ROOT, "summary.txt")
RUN_META_JSON = os.path.join(GROUP_ROOT, "run_meta.json")
SELECTED_OBJECTS_TXT = os.path.join(GROUP_ROOT, "selected_objects.txt")
SELECTED_OBJECTS_WITH_CAT_TXT = os.path.join(GROUP_ROOT, "selected_objects_with_category.txt")


# ============================================================
# 2. 工具函数
# ============================================================

def append_summary_text(text: str):
    with open(SUMMARY_TXT, "a") as f:
        f.write(text + "\n")


def append_summary_row(row: Dict):
    file_exists = os.path.exists(SUMMARY_CSV)
    with open(SUMMARY_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def safe_run(cmd: List[str], log_file: str) -> bool:
    """
    将子进程 stdout/stderr 全部写入 log 文件，终端只保留简要信息。
    """
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    with open(log_file, "w") as f:
        f.write("COMMAND:\n")
        f.write(" ".join(cmd) + "\n\n")
        f.flush()
        try:
            subprocess.run(cmd, check=True, stdout=f, stderr=subprocess.STDOUT)
            return True
        except subprocess.CalledProcessError as e:
            print(f"❌ FAILED: {' '.join(cmd)}")
            print(f"   log file: {log_file}")
            print(f"   return code: {e.returncode}")
            return False


def get_validated_count(npy_file: str) -> int:
    if not os.path.exists(npy_file):
        return 0
    try:
        data = np.load(npy_file, allow_pickle=True)
        return len(data)
    except Exception:
        return 0


def get_metrics(metrics_file: str) -> Dict[str, float]:
    out = {
        "q1": None,
        "pen_depth": None,
        "thumb_contact": None,
        "synergy_err": None,
    }
    if not os.path.exists(metrics_file):
        return out
    try:
        with open(metrics_file, "r") as f:
            d = json.load(f)
        for k in out.keys():
            if k in d:
                out[k] = d[k]
    except Exception:
        pass
    return out


def get_estimated_count_from_raw(raw_npy_file: str, penetration_threshold: float = 0.001) -> int:
    if not os.path.exists(raw_npy_file):
        return 0
    try:
        data = np.load(raw_npy_file, allow_pickle=True)
        cnt = 0
        for item in data:
            e_pen = item.get("E_pen", None)
            if e_pen is not None and e_pen < penetration_threshold:
                cnt += 1
        return cnt
    except Exception:
        return 0


def method_subdir(method: str, seed: int) -> str:
    return f"{method}_s{seed}"


def nested_name_for_main_o7(method: str, seed: int) -> str:
    """
    main_o7.py 的 --name 最终会被拼到 ../data/experiments/{name}
    这里故意传入带斜杠的 nested path，这样所有结果就进入一个大目录。
    """
    return f"{GROUP_NAME}/{method_subdir(method, seed)}"


def get_paths(method: str, seed: int) -> Dict[str, str]:
    subdir = method_subdir(method, seed)
    base = os.path.join(GROUP_ROOT, subdir)
    return {
        "base": base,
        "result_dir": os.path.join(base, "results"),
        "validate_dir": os.path.join(base, "validate_results"),
    }


def validated_npy_path(method: str, seed: int, obj_code: str) -> str:
    return os.path.join(get_paths(method, seed)["validate_dir"], f"{obj_code}.npy")


def raw_result_npy_path(method: str, seed: int, obj_code: str) -> str:
    return os.path.join(get_paths(method, seed)["result_dir"], f"{obj_code}.npy")


def metrics_json_path(method: str, seed: int, obj_code: str) -> str:
    return os.path.join(get_paths(method, seed)["result_dir"], f"{obj_code}_metrics.json")

def valid_metrics_json_path(method: str, seed: int, obj_code: str) -> str:
    return os.path.join(get_paths(method, seed)["validate_dir"], f"{obj_code}_valid_metrics.json")


def result_exists(method: str, seed: int, obj_code: str) -> bool:
    return os.path.exists(validated_npy_path(method, seed, obj_code))


def has_decomposed_mesh(obj_code: str) -> bool:
    mesh_file = os.path.join(THIS_DIR, "..", "data", "meshdata", obj_code, "coacd", "decomposed.obj")
    return os.path.isfile(mesh_file)


def parse_mapping_file(mapping_file: str) -> Dict[str, List[str]]:
    """
    从 object_index_mapping.txt 里解析:
        [  0] | 类别: core-bottle | 完整代码: core-bottle-...
    返回:
        { category: [code1, code2, ...], ... }
    """
    if not os.path.exists(mapping_file):
        raise FileNotFoundError(f"Mapping file not found: {mapping_file}")

    cat2codes = {}
    pattern = re.compile(r"类别:\s*(.*?)\s*\|\s*完整代码:\s*(.*)$")

    with open(mapping_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            m = pattern.search(line)
            if not m:
                continue
            cat = m.group(1).strip()
            code = m.group(2).strip()

            if len(code) == 0:
                continue

            if not has_decomposed_mesh(code):
                continue

            cat2codes.setdefault(cat, []).append(code)

    if len(cat2codes) == 0:
        raise RuntimeError("No valid category-code pairs parsed from mapping file.")

    return cat2codes


def pick_one_per_category(cat2codes: Dict[str, List[str]], rnd_seed: int) -> List[Tuple[str, str]]:
    """
    每类随机选 1 个，返回 [(category, code), ...]
    """
    rng = random.Random(rnd_seed)
    picked = []
    for cat in sorted(cat2codes.keys()):
        codes = sorted(cat2codes[cat])
        code = rng.choice(codes)
        picked.append((cat, code))
    return picked


def build_main_cmd(method: str, seed: int, obj_code: str) -> List[str]:
    cmd = [
        "python", "main_o7.py",
        "--gpu", str(GPU),
        "--seed", str(seed),
        "--name", nested_name_for_main_o7(method, seed),
        "--object_code_list", obj_code,
    ] + COMMON_MAIN_ARGS

    if method == "ours":
        cmd += ["--opt_space", "active"]
    elif method == "posthoc":
        cmd += ["--opt_space", "full", "--posthoc_mimic_enforce"]
    else:
        raise ValueError(f"Unknown method: {method}")

    return cmd


def build_validate_cmd(method: str, seed: int, obj_code: str) -> List[str]:
    paths = get_paths(method, seed)
    cmd = [
        "python", "scripts/validate_grasps.py",
        "--gpu", str(GPU),
        "--object_code", obj_code,
        "--grasp_path", paths["result_dir"],
        "--result_path", paths["validate_dir"],
    ] + VALIDATE_EXTRA_ARGS
    return cmd


def run_one(method: str, seed: int, category: str, obj_code: str):
    paths = get_paths(method, seed)
    os.makedirs(paths["result_dir"], exist_ok=True)
    os.makedirs(paths["validate_dir"], exist_ok=True)

    if RESUME and result_exists(method, seed, obj_code):
        print(f"⏩ Skip done | {method} | seed={seed} | {category} | {obj_code}")
        return

    print("\n" + "=" * 100)
    print(f"🚀 METHOD={method.upper()} | SEED={seed} | CATEGORY={category} | OBJECT={obj_code}")
    print("=" * 100)

    t0 = time.time()

    gen_log = os.path.join(LOG_ROOT, f"gen_{method}_s{seed}_{obj_code}.log")
    val_log = os.path.join(LOG_ROOT, f"val_{method}_s{seed}_{obj_code}.log")

    gen_cmd = build_main_cmd(method, seed, obj_code)
    ok = safe_run(gen_cmd, gen_log)
    if not ok:
        append_summary_text(f"[FAILED][GEN] method={method}, seed={seed}, category={category}, obj={obj_code}")
        return

    t_gen = time.time() - t0

    t1 = time.time()
    val_cmd = build_validate_cmd(method, seed, obj_code)
    ok = safe_run(val_cmd, val_log)
    if not ok:
        append_summary_text(f"[FAILED][VAL] method={method}, seed={seed}, category={category}, obj={obj_code}")
        return

    t_val = time.time() - t1
    t_total = time.time() - t0

    raw_npy = raw_result_npy_path(method, seed, obj_code)
    val_npy = validated_npy_path(method, seed, obj_code)
    metrics_json = valid_metrics_json_path(method, seed, obj_code)

    estimated_count = get_estimated_count_from_raw(raw_npy, penetration_threshold=0.001)
    validated_count = get_validated_count(val_npy)
    metrics = get_metrics(metrics_json)

    row = {
        "method": method,
        "seed": seed,
        "category": category,
        "object_code": obj_code,
        "batch_size": BATCH_SIZE_GEN,
        "estimated_count": estimated_count,
        "estimated_rate": round(estimated_count / BATCH_SIZE_GEN * 100.0, 4),
        "validated_count": validated_count,
        "validated_rate": round(validated_count / BATCH_SIZE_GEN * 100.0, 4),
        "q1": metrics["q1"],
        "pen_depth": metrics["pen_depth"],
        "thumb_contact": metrics["thumb_contact"],
        "synergy_err": metrics["synergy_err"],
        "gen_time_sec": round(t_gen, 3),
        "val_time_sec": round(t_val, 3),
        "total_time_sec": round(t_total, 3),
        "group_name": GROUP_NAME,
        "subdir": method_subdir(method, seed),
    }
    append_summary_row(row)

    msg = (
        f"[DONE] method={method}, seed={seed}, category={category}, obj={obj_code}, "
        f"estimated={estimated_count}/{BATCH_SIZE_GEN}, "
        f"valid={validated_count}/{BATCH_SIZE_GEN}, "
        f"rate={validated_count / BATCH_SIZE_GEN * 100.0:.2f}%, "
        f"q1={metrics['q1']}, thumb={metrics['thumb_contact']}, "
        f"time={t_total:.1f}s"
    )
    print(msg)
    append_summary_text(msg)


def summarize_final():
    if not os.path.exists(SUMMARY_CSV):
        print("⚠️ No summary.csv found.")
        return

    rows = []
    with open(SUMMARY_CSV, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    if len(rows) == 0:
        print("⚠️ summary.csv is empty.")
        return

    def collect(method_name: str):
        vals = []
        for r in rows:
            if r["method"] == method_name:
                try:
                    vals.append(float(r["validated_rate"]))
                except Exception:
                    pass
        return vals

    ours = collect("ours")
    posthoc = collect("posthoc")

    append_summary_text("\n" + "#" * 100)
    append_summary_text("FINAL SUMMARY")
    append_summary_text("#" * 100)

    print("\n" + "#" * 100)
    print("FINAL SUMMARY")
    print("#" * 100)

    if ours:
        msg = f"Ours mean validated rate   : {np.mean(ours):.4f}%"
        print(msg)
        append_summary_text(msg)

    if posthoc:
        msg = f"Posthoc mean validated rate: {np.mean(posthoc):.4f}%"
        print(msg)
        append_summary_text(msg)

    if ours and posthoc:
        msg = f"Gap (Ours - Posthoc)       : {np.mean(ours) - np.mean(posthoc):.4f} pts"
        print(msg)
        append_summary_text(msg)

    print("#" * 100 + "\n")
    append_summary_text("#" * 100)


# ============================================================
# 3. 主程序
# ============================================================

def main():
    mapping_path = os.path.join(THIS_DIR, MAPPING_FILE)
    cat2codes = parse_mapping_file(mapping_path)
    picked = pick_one_per_category(cat2codes, CATEGORY_PICK_SEED)

    # 保存抽样结果
    with open(SELECTED_OBJECTS_TXT, "w") as f:
        for _, code in picked:
            f.write(code + "\n")

    with open(SELECTED_OBJECTS_WITH_CAT_TXT, "w") as f:
        for cat, code in picked:
            f.write(f"{cat:25s} | {code}\n")

    meta = {
        "group_name": GROUP_NAME,
        "gpu": GPU,
        "seeds": SEEDS,
        "batch_size_gen": BATCH_SIZE_GEN,
        "batch_size_val": BATCH_SIZE_VAL,
        "n_iter": N_ITER,
        "resume": RESUME,
        "mapping_file": mapping_path,
        "category_pick_seed": CATEGORY_PICK_SEED,
        "n_categories_selected": len(picked),
        "selected": [{"category": c, "object_code": o} for c, o in picked],
        "common_main_args": COMMON_MAIN_ARGS,
        "validate_extra_args": VALIDATE_EXTRA_ARGS,
    }
    with open(RUN_META_JSON, "w") as f:
        json.dump(meta, f, indent=2)

    append_summary_text("=" * 100)
    append_summary_text(f"RUN START: {GROUP_NAME}")
    append_summary_text(f"GPU={GPU}, SEEDS={SEEDS}, N_SELECTED={len(picked)}")
    append_summary_text(f"MAPPING_FILE={mapping_path}")
    append_summary_text(f"CATEGORY_PICK_SEED={CATEGORY_PICK_SEED}")
    append_summary_text("=" * 100)

    print("=" * 100)
    print(f"RUN START: {GROUP_NAME}")
    print(f"GPU={GPU}")
    print(f"SEEDS={SEEDS}")
    print(f"N_SELECTED={len(picked)}")
    print(f"GROUP_ROOT={GROUP_ROOT}")
    print(f"MAPPING_FILE={mapping_path}")
    print(f"CATEGORY_PICK_SEED={CATEGORY_PICK_SEED}")
    print("=" * 100)

    print("\nSelected objects (one per category):")
    for cat, code in picked:
        print(f"  - {cat:25s} | {code}")

    # 先 ours，再 posthoc
    for seed in SEEDS:
        for cat, code in picked:
            run_one("ours", seed, cat, code)

    for seed in SEEDS:
        for cat, code in picked:
            run_one("posthoc", seed, cat, code)

    summarize_final()


if __name__ == "__main__":
    main()