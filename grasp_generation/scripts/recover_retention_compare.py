#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import argparse
import numpy as np
from collections import defaultdict

def load_npy_list(path):
    arr = np.load(path, allow_pickle=True)
    return list(arr)

def parse_object_list(path):
    codes = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("==="):
                continue
            if "完整代码:" in line:
                code = line.split("完整代码:", 1)[1].strip()
                if code:
                    codes.append(code)
            else:
                codes.append(line)
    return codes

def normalize_float(x, ndigits=10):
    return round(float(x), ndigits)

def record_signature(item, ndigits=10):
    """
    用 scale + 全 qpos 构造稳定签名。
    """
    scale = normalize_float(item["scale"], ndigits)
    qpos = item["qpos"]
    q_items = tuple((k, normalize_float(qpos[k], ndigits)) for k in sorted(qpos.keys()))
    return (scale, q_items)

def recover_indices(full_list, subset_list, ndigits=10):
    """
    把 subset 中的条目匹配回 full_list 的原始索引。
    支持重复项：同一签名出现多次时按出现顺序一一对应。
    """
    bucket = defaultdict(list)
    for idx, item in enumerate(full_list):
        sig = record_signature(item, ndigits)
        bucket[sig].append(idx)

    ptr = {k: 0 for k in bucket.keys()}

    recovered = []
    unmatched = []

    for j, item in enumerate(subset_list):
        sig = record_signature(item, ndigits)
        if sig not in bucket:
            unmatched.append(j)
            continue
        p = ptr[sig]
        if p >= len(bucket[sig]):
            unmatched.append(j)
            continue
        recovered.append(bucket[sig][p])
        ptr[sig] += 1

    return np.array(recovered, dtype=np.int32), unmatched

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path

def process_one_experiment(exp_root, object_codes):
    results_dir = os.path.join(exp_root, "results")
    std_dir = os.path.join(exp_root, "validate_results")
    pert_dir = os.path.join(exp_root, "validate_results_perturb")

    out_dir = ensure_dir(os.path.join(exp_root, "retention_analysis"))
    rows = []

    total_full = 0
    total_std = 0
    total_pert = 0
    total_retained = 0

    for obj_code in object_codes:
        full_path = os.path.join(results_dir, f"{obj_code}.npy")
        std_path = os.path.join(std_dir, f"{obj_code}.npy")
        pert_path = os.path.join(pert_dir, f"{obj_code}.npy")

        if not os.path.exists(full_path):
            print(f"[WARN] missing full: {full_path}")
            continue
        if not os.path.exists(std_path):
            print(f"[WARN] missing std: {std_path}")
            continue
        if not os.path.exists(pert_path):
            print(f"[WARN] missing pert: {pert_path}")
            continue

        full_list = load_npy_list(full_path)
        std_list = load_npy_list(std_path)
        pert_list = load_npy_list(pert_path)

        std_idx, std_unmatched = recover_indices(full_list, std_list)
        pert_idx, pert_unmatched = recover_indices(full_list, pert_list)

        retained_idx = np.intersect1d(std_idx, pert_idx)

        np.save(os.path.join(out_dir, f"{obj_code}_std_idx.npy"), std_idx)
        np.save(os.path.join(out_dir, f"{obj_code}_pert_idx.npy"), pert_idx)
        np.save(os.path.join(out_dir, f"{obj_code}_retained_idx.npy"), retained_idx)

        full_n = len(full_list)
        std_n = len(std_idx)
        pert_n = len(pert_idx)
        retained_n = len(retained_idx)

        std_rate = 100.0 * std_n / full_n if full_n > 0 else 0.0
        pert_rate = 100.0 * pert_n / full_n if full_n > 0 else 0.0
        retention = 100.0 * retained_n / std_n if std_n > 0 else np.nan

        rows.append({
            "object_code": obj_code,
            "full_n": full_n,
            "std_n": std_n,
            "pert_n": pert_n,
            "retained_n": retained_n,
            "std_rate": std_rate,
            "pert_rate": pert_rate,
            "retention": retention,
            "std_unmatched": len(std_unmatched),
            "pert_unmatched": len(pert_unmatched),
        })

        total_full += full_n
        total_std += std_n
        total_pert += pert_n
        total_retained += retained_n

    # 保存逐物体 CSV
    csv_path = os.path.join(out_dir, "per_object_retention.csv")
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("object_code,full_n,std_n,pert_n,retained_n,std_rate,pert_rate,retention,std_unmatched,pert_unmatched\n")
        for r in rows:
            f.write(
                f"{r['object_code']},{r['full_n']},{r['std_n']},{r['pert_n']},{r['retained_n']},"
                f"{r['std_rate']:.4f},{r['pert_rate']:.4f},{r['retention']:.4f},"
                f"{r['std_unmatched']},{r['pert_unmatched']}\n"
            )

    # 汇总
    valid_retentions = [r["retention"] for r in rows if not np.isnan(r["retention"])]
    summary = {
        "exp_root": exp_root,
        "n_objects": len(rows),
        "mean_object_std_rate": float(np.mean([r["std_rate"] for r in rows])) if rows else 0.0,
        "mean_object_pert_rate": float(np.mean([r["pert_rate"] for r in rows])) if rows else 0.0,
        "mean_object_retention": float(np.mean(valid_retentions)) if valid_retentions else 0.0,
        "global_std_rate": 100.0 * total_std / total_full if total_full > 0 else 0.0,
        "global_pert_rate": 100.0 * total_pert / total_full if total_full > 0 else 0.0,
        "global_retention": 100.0 * total_retained / total_std if total_std > 0 else 0.0,
        "total_full": int(total_full),
        "total_std": int(total_std),
        "total_pert": int(total_pert),
        "total_retained": int(total_retained),
    }

    json_path = os.path.join(out_dir, "retention_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)

    print("\n====================================================")
    print(f"[SUMMARY] {exp_root}")
    print(f"Objects              : {summary['n_objects']}")
    print(f"Mean std rate        : {summary['mean_object_std_rate']:.2f}%")
    print(f"Mean perturb rate    : {summary['mean_object_pert_rate']:.2f}%")
    print(f"Mean object retention: {summary['mean_object_retention']:.2f}%")
    print(f"Global retention     : {summary['global_retention']:.2f}%")
    print("====================================================\n")

    return rows, summary

def write_compare(out_dir, ours_summary, baseline_summary):
    ensure_dir(out_dir)

    compare_csv = os.path.join(out_dir, "retention_compare.csv")
    with open(compare_csv, "w", encoding="utf-8") as f:
        f.write("method,mean_object_std_rate,mean_object_pert_rate,mean_object_retention,global_std_rate,global_pert_rate,global_retention,total_full,total_std,total_pert,total_retained\n")
        for name, s in [("Ours", ours_summary), ("Baseline", baseline_summary)]:
            f.write(
                f"{name},"
                f"{s['mean_object_std_rate']:.4f},"
                f"{s['mean_object_pert_rate']:.4f},"
                f"{s['mean_object_retention']:.4f},"
                f"{s['global_std_rate']:.4f},"
                f"{s['global_pert_rate']:.4f},"
                f"{s['global_retention']:.4f},"
                f"{s['total_full']},{s['total_std']},{s['total_pert']},{s['total_retained']}\n"
            )

    compare_json = os.path.join(out_dir, "retention_compare.json")
    payload = {
        "Ours": ours_summary,
        "Baseline": baseline_summary
    }
    with open(compare_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4, ensure_ascii=False)

    print(f"[OK] saved: {compare_csv}")
    print(f"[OK] saved: {compare_json}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ours_exp_root", type=str, required=True)
    parser.add_argument("--baseline_exp_root", type=str, required=True)
    parser.add_argument("--object_list_file", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="./retention_compare_output")
    args = parser.parse_args()

    object_codes = parse_object_list(args.object_list_file)
    print(f"[INFO] loaded {len(object_codes)} object codes")

    _, ours_summary = process_one_experiment(args.ours_exp_root, object_codes)
    _, baseline_summary = process_one_experiment(args.baseline_exp_root, object_codes)
    write_compare(args.out_dir, ours_summary, baseline_summary)

if __name__ == "__main__":
    main()