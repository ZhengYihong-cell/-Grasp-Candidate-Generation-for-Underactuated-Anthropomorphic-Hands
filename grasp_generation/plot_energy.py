# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-

# """
# plot_energy_grid_fixed.py

# 用途：
# - 读取 experiments/<exp_name>/latest/logs/energy_trace_*.npz
# - 绘制 3x4 网格图 (Raw Energy vs Weighted Energy)
# - 帮助分析权重 (w_pen, w_dis) 是否合理
# """

# import numpy as np
# import matplotlib.pyplot as plt
# import os
# import glob
# import argparse


# def find_latest_npz(search_dir: str):
#     # 递归搜索所有 .npz
#     pattern = os.path.join(search_dir, "**", "energy_trace_*.npz")
#     files = glob.glob(pattern, recursive=True)
#     if not files:
#         return None
#     # 按修改时间取最新的
#     return max(files, key=os.path.getmtime)


# def as_TB(x):
#     x = np.array(x)
#     if x.dtype == object:
#         x = np.stack([np.asarray(v, dtype=np.float32).reshape(-1) for v in x], axis=0)
#     if x.ndim == 1:
#         x = x[:, None]
#     return x.astype(np.float32)


# def safe_path(path: str):
#     if not os.path.exists(path):
#         return path
#     k = 1
#     while True:
#         alt = path.replace(".png", f"_{k}.png")
#         if not os.path.exists(alt):
#             return alt
#         k += 1


# def plot_one_panel(ax, steps, values_TB, title, color,
#                    yscale="linear",
#                    alpha_all=0.18,
#                    lw_all=0.9,
#                    lw_mean=2.4):
#     ax.set_title(title, fontsize=10)
#     ax.grid(True, linewidth=0.6, alpha=0.35)
    
#     # 自动切换 log 坐标 (如果数据包含 <=0，matplotlib 会自动处理或我们需要做一些保护)
#     if yscale == "log":
#         # 简单的保护：只对正数取 log，或者让 matplotlib 自动处理
#         pass
#     ax.set_yscale(yscale)

#     # 绘制所有 batch 的细线
#     ax.plot(steps, values_TB, color=color, linewidth=lw_all, alpha=alpha_all)
    
#     # 绘制均值粗线
#     mean_val = values_TB.mean(axis=1)
#     ax.plot(steps, mean_val, color=color, linewidth=lw_mean, alpha=0.95, label="Mean")
    
#     # 图例
#     ax.legend(loc="upper right", fontsize=8, frameon=False)


# def main():
#     ap = argparse.ArgumentParser()
#     # [修改点] 默认实验名与 main_o7.py 保持一致
#     ap.add_argument("--exp_name", type=str, default="o7_init_sync")
#     ap.add_argument("--log_dir", type=str, default=None,
#                     help="可选：手动指定搜索目录")
#     ap.add_argument("--out_dir", type=str, default=None)

#     ap.add_argument("--yscale_raw", type=str, default="linear", choices=["linear", "log"])
#     ap.add_argument("--yscale_weighted", type=str, default="linear", choices=["linear", "log"])
    
#     ap.add_argument("--alpha_all", type=float, default=0.18)
#     ap.add_argument("--lw_all", type=float, default=0.9)
#     ap.add_argument("--lw_mean", type=float, default=2.4)
#     ap.add_argument("--fig_w", type=float, default=22.0)
#     ap.add_argument("--fig_h", type=float, default=10.5)

#     args = ap.parse_args()

#     # 1. 确定搜索目录
#     this_dir = os.path.dirname(os.path.abspath(__file__)) # grasp_generation
#     repo_root = os.path.dirname(this_dir)                 # DexGraspNet-main
    
#     if args.log_dir is None:
#         # 默认路径: ../data/experiments/o7_init_sync/latest
#         search_root = os.path.join(repo_root, "data", "experiments", args.exp_name, "latest")
#     else:
#         search_root = args.log_dir

#     if not os.path.exists(search_root):
#         print(f"❌ 目录不存在: {search_root}")
#         print(f"   请先运行 main_o7.py 生成数据。")
#         return

#     # 2. 找最新的 npz
#     latest_file = find_latest_npz(search_root)
#     if latest_file is None:
#         print(f"❌ 未找到 energy_trace_*.npz，搜索目录: {search_root}")
#         return

#     print(f"📂 读取分析文件: {latest_file}")
    
#     # 3. 加载数据
#     data = np.load(latest_file, allow_pickle=True)
#     steps = data["step"].astype(np.int32)

#     # 读取权重 (main_o7.py 保存时叫 "weights")
#     if "weights" in data:
#         weights = data["weights"].item()
#     else:
#         weights = {}
#         print("⚠️  文件中未找到 'weights' 字段，将使用默认值 1.0")

#     # 检查字段
#     needed = ["E_pen", "E_dis", "E_fc", "E_spen", "E_joints"]
#     for k in needed:
#         if k not in data.files:
#             raise KeyError(f"NPZ里缺少字段: {k}")

#     # 读取各分项能量 (T, B)
#     E_pen    = as_TB(data["E_pen"])
#     E_dis    = as_TB(data["E_dis"])
#     E_fc     = as_TB(data["E_fc"])
#     E_spen   = as_TB(data["E_spen"])
#     E_joints = as_TB(data["E_joints"])

#     # 计算 Raw Total
#     Total_raw = E_pen + E_dis + E_fc + E_spen + E_joints

#     # 读取具体权重值
#     w_pen    = float(weights.get("w_pen", 1.0))
#     w_dis    = float(weights.get("w_dis", 1.0))
#     w_fc     = float(weights.get("w_fc", 1.0))
#     w_spen   = float(weights.get("w_spen", 1.0))
#     w_joints = float(weights.get("w_joints", 1.0))

#     # 计算 Weighted Total
#     W_pen    = E_pen * w_pen
#     W_dis    = E_dis * w_dis
#     W_fc     = E_fc  * w_fc
#     W_spen   = E_spen * w_spen
#     W_joints = E_joints * w_joints
#     Total_w  = W_pen + W_dis + W_fc + W_spen + W_joints

#     timestamp_str = os.path.basename(latest_file).replace("energy_trace_", "").replace(".npz", "")

#     # 4. 绘图 (3行4列)
#     fig, axes = plt.subplots(3, 4, figsize=(args.fig_w, args.fig_h), squeeze=False)
#     fig.suptitle(
#         f"Energy Grid (FIXED weights) | Batch={E_pen.shape[1]} | time={timestamp_str}\n"
#         f"weights: w_pen={w_pen:g}, w_dis={w_dis:g}, w_fc={w_fc:g}, w_spen={w_spen:g}, w_joints={w_joints:g}",
#         fontsize=13
#     )

#     C_TOTAL = "black"
#     C_PEN   = "red"
#     C_DIS   = "blue"
#     C_FC    = "green"
#     C_SPEN  = "magenta"
#     C_JOINT = "cyan"

#     # 定义子图布局
#     panels = [
#         # 第一行: Raw Values
#         ("Total RAW",    Total_raw, C_TOTAL, "linear"),
#         ("E_pen RAW",    E_pen,     C_PEN,   args.yscale_raw),
#         ("E_dis RAW",    E_dis,     C_DIS,   args.yscale_raw),
#         ("E_fc RAW",     E_fc,      C_FC,    args.yscale_raw),

#         # 第二行: Raw + Weighted Total + Weighted Pen
#         ("E_spen RAW",   E_spen,    C_SPEN,  args.yscale_raw),
#         ("E_joints RAW", E_joints,  C_JOINT, args.yscale_raw),
#         ("Total WEIGHTED", Total_w, C_TOTAL, "linear"),
#         (f"w_pen*E_pen (x{w_pen:g})", W_pen, C_PEN, args.yscale_weighted),

#         # 第三行: Weighted Components
#         (f"w_dis*E_dis (x{w_dis:g})", W_dis, C_DIS, args.yscale_weighted),
#         (f"w_fc*E_fc (x{w_fc:g})",    W_fc,  C_FC,  args.yscale_weighted),
#         (f"w_spen*E_spen (x{w_spen:g})", W_spen, C_SPEN, args.yscale_weighted),
#         (f"w_joints*E_joints (x{w_joints:g})", W_joints, C_JOINT, args.yscale_weighted),
#     ]

#     for idx, (title, vTB, color, yscale) in enumerate(panels):
#         r = idx // 4
#         c = idx % 4
#         plot_one_panel(
#             axes[r][c], steps, vTB, title=title, color=color, yscale=yscale,
#             alpha_all=args.alpha_all, lw_all=args.lw_all, lw_mean=args.lw_mean
#         )

#     plt.tight_layout(rect=[0, 0.02, 1, 0.92])

#     # 5. 保存图片
#     if args.out_dir is None:
#         out_dir = os.path.dirname(latest_file) # 默认存在 logs 目录下
#     else:
#         out_dir = args.out_dir
#     os.makedirs(out_dir, exist_ok=True)
    
#     out_png = os.path.join(out_dir, f"energy_grid_3x4_fixed_{timestamp_str}.png")
#     out_png = safe_path(out_png)
#     fig.savefig(out_png, dpi=200)
#     plt.close(fig)

#     print(f"✅ 能量分析图已保存: {out_png}")


# if __name__ == "__main__":
#     main()







#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
plot_energy.py (Multi-Object Support)

功能升级：
1. 自动扫描 logs 目录下所有的 energy_trace_*.npz 文件。
2. 为每个物体单独生成能量分析图。
3. 自动适配任意 Batch Size。
4. 输出文件名包含物体名称，方便对应。
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import glob
import argparse
import re

def find_all_npz(search_dir: str):
    """
    找到目录下所有的 energy_trace_*.npz 文件
    """
    pattern = os.path.join(search_dir, "**", "energy_trace_*.npz")
    files = glob.glob(pattern, recursive=True)
    files.sort(key=os.path.getmtime, reverse=True) # 按时间倒序，最新的在前
    return files

def as_TB(x):
    x = np.array(x)
    if x.dtype == object:
        # 处理可能的不规则数组
        try:
            x = np.stack([np.asarray(v, dtype=np.float32).reshape(-1) for v in x], axis=0)
        except:
            pass # 尽力而为
    if x.ndim == 1:
        x = x[:, None]
    return x.astype(np.float32)

def safe_path(path: str):
    if not os.path.exists(path):
        return path
    k = 1
    root, ext = os.path.splitext(path)
    while True:
        alt = f"{root}_{k}{ext}"
        if not os.path.exists(alt):
            return alt
        k += 1

def plot_one_panel(ax, steps, values_TB, title, color,
                   yscale="linear",
                   alpha_all=0.18,
                   lw_all=0.9,
                   lw_mean=2.4):
    ax.set_title(title, fontsize=10)
    ax.grid(True, linewidth=0.6, alpha=0.35)
    
    if yscale == "log":
        # 简单的保护：只对正数取 log
        valid_mask = values_TB > 1e-9
        if not valid_mask.any():
            yscale = "linear" # 如果全是0或负，回退到线性
    
    ax.set_yscale(yscale)

    # 绘制所有 batch 的细线
    if values_TB.shape[1] > 0:
        ax.plot(steps, values_TB, color=color, linewidth=lw_all, alpha=alpha_all)
        
        # 绘制均值粗线
        mean_val = values_TB.mean(axis=1)
        ax.plot(steps, mean_val, color=color, linewidth=lw_mean, alpha=0.95, label="Mean")
    
    ax.legend(loc="upper right", fontsize=8, frameon=False)

def process_single_file(file_path, args):
    """
    处理单个 npz 文件并画图
    """
    filename = os.path.basename(file_path)
    print(f"📉 正在处理: {filename}")
    
    try:
        data = np.load(file_path, allow_pickle=True)
    except Exception as e:
        print(f"❌ 无法加载 {filename}: {e}")
        return

    # 提取物体名称 (假设格式 energy_trace_{OBJ_CODE}_{TIMESTAMP}.npz)
    # 如果不是标准格式，就用文件名做 ID
    obj_code = "Unknown"
    # 尝试正则提取
    match = re.search(r"energy_trace_(.*?)_(\d{8}_\d{6})", filename)
    if match:
        obj_code = match.group(1)
    else:
        # 兼容旧格式 energy_trace_{TIMESTAMP}.npz
        obj_code = filename.replace("energy_trace_", "").replace(".npz", "")

    if "step" not in data:
        print(f"⚠️  文件 {filename} 缺少 'step' 数据，跳过。")
        return

    steps = data["step"].astype(np.int32)
    
    # 读取权重
    weights = data["weights"].item() if "weights" in data else {}
    
    # 检查字段
    needed = ["E_pen", "E_dis", "E_fc", "E_spen", "E_joints"]
    for k in needed:
        if k not in data.files:
            print(f"⚠️  文件 {filename} 缺少字段 {k}，跳过。")
            return

    # 读取数据 (T, B)
    E_pen    = as_TB(data["E_pen"])
    E_dis    = as_TB(data["E_dis"])
    E_fc     = as_TB(data["E_fc"])
    E_spen   = as_TB(data["E_spen"])
    E_joints = as_TB(data["E_joints"])

    batch_size = E_pen.shape[1]
    
    # Total Raw
    Total_raw = E_pen + E_dis + E_fc + E_spen + E_joints

    # Weights
    w_pen    = float(weights.get("w_pen", 1.0))
    w_dis    = float(weights.get("w_dis", 1.0))
    w_fc     = float(weights.get("w_fc", 1.0))
    w_spen   = float(weights.get("w_spen", 1.0))
    w_joints = float(weights.get("w_joints", 1.0))

    # Weighted Components
    W_pen    = E_pen * w_pen
    W_dis    = E_dis * w_dis
    W_fc     = E_fc  * w_fc
    W_spen   = E_spen * w_spen
    W_joints = E_joints * w_joints
    Total_w  = W_pen + W_dis + W_fc + W_spen + W_joints

    # --- 绘图 ---
    fig, axes = plt.subplots(3, 4, figsize=(args.fig_w, args.fig_h), squeeze=False)
    
    # 标题包含物体名和 Batch Size
    fig.suptitle(
        f"Object: {obj_code} | Batch={batch_size} | {filename}\n"
        f"Weights: w_pen={w_pen:g}, w_dis={w_dis:g}, w_fc={w_fc:g}",
        fontsize=13, fontweight='bold'
    )

    C_TOTAL = "black"
    C_PEN   = "red"
    C_DIS   = "blue"
    C_FC    = "green"
    C_SPEN  = "magenta"
    C_JOINT = "cyan"

    panels = [
        ("Total RAW",    Total_raw, C_TOTAL, "linear"),
        ("E_pen RAW",    E_pen,     C_PEN,   args.yscale_raw),
        ("E_dis RAW",    E_dis,     C_DIS,   args.yscale_raw),
        ("E_fc RAW",     E_fc,      C_FC,    args.yscale_raw),

        ("E_spen RAW",   E_spen,    C_SPEN,  args.yscale_raw),
        ("E_joints RAW", E_joints,  C_JOINT, args.yscale_raw),
        ("Total WEIGHTED", Total_w, C_TOTAL, "linear"),
        (f"w_pen*E_pen (x{w_pen:g})", W_pen, C_PEN, args.yscale_weighted),

        (f"w_dis*E_dis (x{w_dis:g})", W_dis, C_DIS, args.yscale_weighted),
        (f"w_fc*E_fc (x{w_fc:g})",    W_fc,  C_FC,  args.yscale_weighted),
        (f"w_spen*E_spen (x{w_spen:g})", W_spen, C_SPEN, args.yscale_weighted),
        (f"w_joints*E_joints (x{w_joints:g})", W_joints, C_JOINT, args.yscale_weighted),
    ]

    for idx, (title, vTB, color, yscale) in enumerate(panels):
        r = idx // 4
        c = idx % 4
        plot_one_panel(
            axes[r][c], steps, vTB, title=title, color=color, yscale=yscale,
            alpha_all=args.alpha_all, lw_all=args.lw_all, lw_mean=args.lw_mean
        )

    plt.tight_layout(rect=[0, 0.02, 1, 0.90])

    # 保存图片
    if args.out_dir is None:
        out_dir = os.path.dirname(file_path)
    else:
        out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    
    # 图片名包含物体名
    out_png_name = filename.replace(".npz", ".png")
    if "energy_grid" not in out_png_name:
        out_png_name = "plot_" + out_png_name
        
    out_png = os.path.join(out_dir, out_png_name)
    # out_png = safe_path(out_png) # 覆盖旧的也没关系，或者打开 safe_path
    
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"   ✅ 已保存: {out_png}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_name", type=str, default="o7_init_sync")
    ap.add_argument("--log_dir", type=str, default=None, help="手动指定目录")
    ap.add_argument("--out_dir", type=str, default=None)

    ap.add_argument("--yscale_raw", type=str, default="linear", choices=["linear", "log"])
    ap.add_argument("--yscale_weighted", type=str, default="linear", choices=["linear", "log"])
    
    ap.add_argument("--alpha_all", type=float, default=0.15)
    ap.add_argument("--lw_all", type=float, default=0.8)
    ap.add_argument("--lw_mean", type=float, default=2.0)
    ap.add_argument("--fig_w", type=float, default=22.0)
    ap.add_argument("--fig_h", type=float, default=10.5)

    args = ap.parse_args()

    # 1. 确定目录
    this_dir = os.path.dirname(os.path.abspath(__file__)) 
    repo_root = os.path.dirname(this_dir)                 
    
    if args.log_dir is None:
        search_root = os.path.join(repo_root, "data", "experiments", args.exp_name, "latest", "logs")
    else:
        search_root = args.log_dir

    if not os.path.exists(search_root):
        print(f"❌ 目录不存在: {search_root}")
        return

    # 2. 找所有文件
    print(f"📂 正在扫描目录: {search_root}")
    files = find_all_npz(search_root)
    
    if not files:
        print("❌ 未找到任何 energy_trace_*.npz 文件。")
        return

    print(f"🔍 找到 {len(files)} 个能量记录文件，开始绘图...")

    # 3. 循环处理
    for f in files:
        process_single_file(f, args)

    print("\n✅ 所有绘图任务完成！")

if __name__ == "__main__":
    main()