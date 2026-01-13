#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
plot_energy.py (Auto Terms + Stable Colors)

特性：
1) 自动扫描 logs 下 energy_trace_*.npz
2) 自动识别所有 E_* 能量项（新增 E_syn / E_thumb_dis / E_thumb_cov 无需改脚本）
3) 自动从 weights 中匹配对应权重 w_*
4) 自动排版子图数量
5) 兼容不规则 array / object dtype / 任意 batch
6) 输出文件名包含物体名称
7) ✅ 不同能量项不同颜色；同一能量项 RAW/WEIGHTED 同色；Total 用黑色
"""

import os
import re
import glob
import argparse
import numpy as np
import matplotlib.pyplot as plt


def find_all_npz(search_dir: str, newest_first=True):
    pattern = os.path.join(search_dir, "**", "energy_trace_*.npz")
    files = glob.glob(pattern, recursive=True)
    if newest_first:
        files.sort(key=os.path.getmtime, reverse=True)
    else:
        files.sort()
    return files


def as_TB(x):
    """把能量数组统一成 (T,B) float32."""
    x = np.array(x, dtype=object) if isinstance(x, list) else np.array(x)
    if x.dtype == object:
        rows = []
        for v in x:
            v = np.asarray(v, dtype=np.float32).reshape(-1)
            rows.append(v)
        try:
            x = np.stack(rows, axis=0)
        except Exception:
            x = np.array([float(np.asarray(v).reshape(-1)[0]) for v in x], dtype=np.float32)[:, None]
    if x.ndim == 1:
        x = x[:, None]
    return x.astype(np.float32)


def safe_weights_item(w):
    if isinstance(w, dict):
        return w
    try:
        return w.item()
    except Exception:
        return {}


def extract_obj_code(filename: str):
    m = re.search(r"energy_trace_(.*?)_(\d{8}_\d{6})", filename)
    if m:
        return m.group(1)
    return filename.replace("energy_trace_", "").replace(".npz", "")


def plot_one_panel(ax, steps, values_TB, title, color,
                   yscale="linear",
                   alpha_all=0.18,
                   lw_all=0.9,
                   lw_mean=2.4):
    ax.set_title(title, fontsize=10)
    ax.grid(True, linewidth=0.6, alpha=0.35)

    if yscale == "log":
        if np.all(values_TB <= 1e-12):
            yscale = "linear"
    ax.set_yscale(yscale)

    ax.plot(steps, values_TB, color=color, linewidth=lw_all, alpha=alpha_all)
    mean_val = values_TB.mean(axis=1)
    ax.plot(steps, mean_val, color=color, linewidth=lw_mean, alpha=0.95, label="Mean")
    ax.legend(loc="upper right", fontsize=8, frameon=False)


def build_color_map(E_keys_sorted):
    cmap = plt.get_cmap("tab20")
    color_map = {}
    for i, k in enumerate(E_keys_sorted):
        color_map[k] = cmap(i % 20)
    return color_map


def process_single_file(file_path, args):
    filename = os.path.basename(file_path)
    print(f"📉 处理: {filename}")

    try:
        data = np.load(file_path, allow_pickle=True)
    except Exception as e:
        print(f"❌ 无法加载 {filename}: {e}")
        return

    if "step" not in data.files:
        print(f"⚠️ 缺少 step，跳过: {filename}")
        return

    steps = data["step"].astype(np.int32)
    obj_code = extract_obj_code(filename)
    weights = safe_weights_item(data["weights"]) if "weights" in data.files else {}

    # 自动识别所有 E_* 项
    E_keys = [k for k in data.files if k.startswith("E_")]
    if not E_keys:
        print(f"⚠️ 未发现任何 E_* 字段，跳过: {filename}")
        return

    E = {}
    for k in E_keys:
        try:
            E[k] = as_TB(data[k])
        except Exception as e:
            print(f"⚠️ 读取 {k} 失败，跳过该项: {e}")
            continue
    if not E:
        print(f"⚠️ 所有 E_* 都无法读取，跳过: {filename}")
        return

    any_key = next(iter(E.keys()))
    batch_size = E[any_key].shape[1]

    priority = [
        "E_fc", "E_dis", "E_pen", "E_spen", "E_joints",
        "E_opp", "E_syn", "E_thumb_dis", "E_thumb_cov"
    ]

    def sort_key(k):
        if k in priority:
            return (0, priority.index(k))
        return (1, k)

    E_sorted = sorted(E.keys(), key=sort_key)

    color_map = build_color_map(E_sorted)
    C_TOTAL_RAW = "black"
    C_TOTAL_W = "black"

    Total_raw = None
    for k in E_sorted:
        Total_raw = E[k] if Total_raw is None else (Total_raw + E[k])

    W = {}
    Total_w = np.zeros_like(Total_raw)
    weight_lines = []
    for k in E_sorted:
        wname = "w_" + k[2:]  # E_pen -> w_pen
        wval = float(weights.get(wname, 1.0))
        W[k] = E[k] * wval
        Total_w += W[k]
        weight_lines.append(f"{wname}={wval:g}")

    panels = []
    panels.append(("Total RAW", Total_raw, args.yscale_total, C_TOTAL_RAW))
    for k in E_sorted:
        panels.append((f"{k} RAW", E[k], args.yscale_raw, color_map[k]))

    panels.append(("Total WEIGHTED", Total_w, args.yscale_total, C_TOTAL_W))
    for k in E_sorted:
        wname = "w_" + k[2:]
        wval = float(weights.get(wname, 1.0))
        panels.append((f"{wname}*{k} (x{wval:g})", W[k], args.yscale_weighted, color_map[k]))

    n = len(panels)
    ncol = args.ncol if args.ncol > 0 else 4
    nrow = int(np.ceil(n / ncol))
    fig_w = args.fig_w
    fig_h = args.fig_h_per_row * nrow
    fig, axes = plt.subplots(nrow, ncol, figsize=(fig_w, fig_h), squeeze=False)

    show_weights = ", ".join(weight_lines[:10]) + (" ..." if len(weight_lines) > 10 else "")
    fig.suptitle(
        f"Object: {obj_code} | Batch={batch_size}\n{filename}\nWeights: {show_weights}",
        fontsize=13, fontweight="bold"
    )

    for i, (title, vTB, yscale, color) in enumerate(panels):
        r = i // ncol
        c = i % ncol
        plot_one_panel(
            axes[r][c], steps, vTB, title=title, color=color, yscale=yscale,
            alpha_all=args.alpha_all, lw_all=args.lw_all, lw_mean=args.lw_mean
        )

    for i in range(n, nrow * ncol):
        r = i // ncol
        c = i % ncol
        axes[r][c].axis("off")

    plt.tight_layout(rect=[0, 0.02, 1, 0.92])

    out_dir = args.out_dir if args.out_dir else os.path.dirname(file_path)
    os.makedirs(out_dir, exist_ok=True)
    out_png = os.path.join(out_dir, "plot_" + filename.replace(".npz", ".png"))
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"   ✅ 已保存: {out_png}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_name", type=str, default="o7_init_sync")
    ap.add_argument("--log_dir", type=str, default=None, help="手动指定 logs 目录")
    ap.add_argument("--out_dir", type=str, default=None, help="输出目录（默认同 logs）")

    ap.add_argument("--yscale_raw", type=str, default="linear", choices=["linear", "log"])
    ap.add_argument("--yscale_weighted", type=str, default="linear", choices=["linear", "log"])
    ap.add_argument("--yscale_total", type=str, default="linear", choices=["linear", "log"])

    ap.add_argument("--alpha_all", type=float, default=0.15)
    ap.add_argument("--lw_all", type=float, default=0.8)
    ap.add_argument("--lw_mean", type=float, default=2.2)

    ap.add_argument("--ncol", type=int, default=4)
    ap.add_argument("--fig_w", type=float, default=22.0)
    ap.add_argument("--fig_h_per_row", type=float, default=3.6)

    ap.add_argument("--max_files", type=int, default=0, help="最多处理多少个 npz（0=全部）")
    ap.add_argument("--oldest_first", action="store_true", help="按时间正序处理（默认最新优先）")

    args = ap.parse_args()

    this_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(this_dir)
    if args.log_dir is None:
        search_root = os.path.join(repo_root, "data", "experiments", args.exp_name, "latest", "logs")
    else:
        search_root = args.log_dir

    if not os.path.exists(search_root):
        print(f"❌ logs 目录不存在: {search_root}")
        return

    print(f"📂 扫描目录: {search_root}")
    files = find_all_npz(search_root, newest_first=(not args.oldest_first))
    if not files:
        print("❌ 未找到 energy_trace_*.npz")
        return

    if args.max_files > 0:
        files = files[:args.max_files]

    print(f"🔍 找到 {len(files)} 个能量记录文件，开始绘图...")

    for f in files:
        process_single_file(f, args)

    print("\n✅ 绘图完成！")


if __name__ == "__main__":
    main()
