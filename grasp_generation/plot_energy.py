# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-

# """
# plot_energy.py (Multi-Object Support)

# 功能升级：
# 1. 自动扫描 logs 目录下所有的 energy_trace_*.npz 文件。
# 2. 为每个物体单独生成能量分析图。
# 3. 自动适配任意 Batch Size。
# 4. 输出文件名包含物体名称，方便对应。
# """

# import numpy as np
# import matplotlib.pyplot as plt
# import os
# import glob
# import argparse
# import re

# def find_all_npz(search_dir: str):
#     """
#     找到目录下所有的 energy_trace_*.npz 文件
#     """
#     pattern = os.path.join(search_dir, "**", "energy_trace_*.npz")
#     files = glob.glob(pattern, recursive=True)
#     files.sort(key=os.path.getmtime, reverse=True) # 按时间倒序，最新的在前
#     return files

# def as_TB(x):
#     x = np.array(x)
#     if x.dtype == object:
#         # 处理可能的不规则数组
#         try:
#             x = np.stack([np.asarray(v, dtype=np.float32).reshape(-1) for v in x], axis=0)
#         except:
#             pass # 尽力而为
#     if x.ndim == 1:
#         x = x[:, None]
#     return x.astype(np.float32)

# def safe_path(path: str):
#     if not os.path.exists(path):
#         return path
#     k = 1
#     root, ext = os.path.splitext(path)
#     while True:
#         alt = f"{root}_{k}{ext}"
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
    
#     if yscale == "log":
#         # 简单的保护：只对正数取 log
#         valid_mask = values_TB > 1e-9
#         if not valid_mask.any():
#             yscale = "linear" # 如果全是0或负，回退到线性
    
#     ax.set_yscale(yscale)

#     # 绘制所有 batch 的细线
#     if values_TB.shape[1] > 0:
#         ax.plot(steps, values_TB, color=color, linewidth=lw_all, alpha=alpha_all)
        
#         # 绘制均值粗线
#         mean_val = values_TB.mean(axis=1)
#         ax.plot(steps, mean_val, color=color, linewidth=lw_mean, alpha=0.95, label="Mean")
    
#     ax.legend(loc="upper right", fontsize=8, frameon=False)

# def process_single_file(file_path, args):
#     """
#     处理单个 npz 文件并画图
#     """
#     filename = os.path.basename(file_path)
#     print(f"📉 正在处理: {filename}")
    
#     try:
#         data = np.load(file_path, allow_pickle=True)
#     except Exception as e:
#         print(f"❌ 无法加载 {filename}: {e}")
#         return

#     # 提取物体名称 (假设格式 energy_trace_{OBJ_CODE}_{TIMESTAMP}.npz)
#     # 如果不是标准格式，就用文件名做 ID
#     obj_code = "Unknown"
#     # 尝试正则提取
#     match = re.search(r"energy_trace_(.*?)_(\d{8}_\d{6})", filename)
#     if match:
#         obj_code = match.group(1)
#     else:
#         # 兼容旧格式 energy_trace_{TIMESTAMP}.npz
#         obj_code = filename.replace("energy_trace_", "").replace(".npz", "")

#     if "step" not in data:
#         print(f"⚠️  文件 {filename} 缺少 'step' 数据，跳过。")
#         return

#     steps = data["step"].astype(np.int32)
    
#     # 读取权重
#     weights = data["weights"].item() if "weights" in data else {}
    
#     # 检查字段
#     needed = ["E_pen", "E_dis", "E_fc", "E_spen", "E_joints"]
#     for k in needed:
#         if k not in data.files:
#             print(f"⚠️  文件 {filename} 缺少字段 {k}，跳过。")
#             return

#     # 读取数据 (T, B)
#     E_pen    = as_TB(data["E_pen"])
#     E_dis    = as_TB(data["E_dis"])
#     E_fc     = as_TB(data["E_fc"])
#     E_spen   = as_TB(data["E_spen"])
#     E_joints = as_TB(data["E_joints"])

#     batch_size = E_pen.shape[1]
    
#     # Total Raw
#     Total_raw = E_pen + E_dis + E_fc + E_spen + E_joints

#     # Weights
#     w_pen    = float(weights.get("w_pen", 1.0))
#     w_dis    = float(weights.get("w_dis", 1.0))
#     w_fc     = float(weights.get("w_fc", 1.0))
#     w_spen   = float(weights.get("w_spen", 1.0))
#     w_joints = float(weights.get("w_joints", 1.0))

#     # Weighted Components
#     W_pen    = E_pen * w_pen
#     W_dis    = E_dis * w_dis
#     W_fc     = E_fc  * w_fc
#     W_spen   = E_spen * w_spen
#     W_joints = E_joints * w_joints
#     Total_w  = W_pen + W_dis + W_fc + W_spen + W_joints

#     # --- 绘图 ---
#     fig, axes = plt.subplots(3, 4, figsize=(args.fig_w, args.fig_h), squeeze=False)
    
#     # 标题包含物体名和 Batch Size
#     fig.suptitle(
#         f"Object: {obj_code} | Batch={batch_size} | {filename}\n"
#         f"Weights: w_pen={w_pen:g}, w_dis={w_dis:g}, w_fc={w_fc:g}",
#         fontsize=13, fontweight='bold'
#     )

#     C_TOTAL = "black"
#     C_PEN   = "red"
#     C_DIS   = "blue"
#     C_FC    = "green"
#     C_SPEN  = "magenta"
#     C_JOINT = "cyan"

#     panels = [
#         ("Total RAW",    Total_raw, C_TOTAL, "linear"),
#         ("E_pen RAW",    E_pen,     C_PEN,   args.yscale_raw),
#         ("E_dis RAW",    E_dis,     C_DIS,   args.yscale_raw),
#         ("E_fc RAW",     E_fc,      C_FC,    args.yscale_raw),

#         ("E_spen RAW",   E_spen,    C_SPEN,  args.yscale_raw),
#         ("E_joints RAW", E_joints,  C_JOINT, args.yscale_raw),
#         ("Total WEIGHTED", Total_w, C_TOTAL, "linear"),
#         (f"w_pen*E_pen (x{w_pen:g})", W_pen, C_PEN, args.yscale_weighted),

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

#     plt.tight_layout(rect=[0, 0.02, 1, 0.90])

#     # 保存图片
#     if args.out_dir is None:
#         out_dir = os.path.dirname(file_path)
#     else:
#         out_dir = args.out_dir
#     os.makedirs(out_dir, exist_ok=True)
    
#     # 图片名包含物体名
#     out_png_name = filename.replace(".npz", ".png")
#     if "energy_grid" not in out_png_name:
#         out_png_name = "plot_" + out_png_name
        
#     out_png = os.path.join(out_dir, out_png_name)
#     # out_png = safe_path(out_png) # 覆盖旧的也没关系，或者打开 safe_path
    
#     fig.savefig(out_png, dpi=150)
#     plt.close(fig)
#     print(f"   ✅ 已保存: {out_png}")


# def main():
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--exp_name", type=str, default="o7_init_sync")
#     ap.add_argument("--log_dir", type=str, default=None, help="手动指定目录")
#     ap.add_argument("--out_dir", type=str, default=None)

#     ap.add_argument("--yscale_raw", type=str, default="linear", choices=["linear", "log"])
#     ap.add_argument("--yscale_weighted", type=str, default="linear", choices=["linear", "log"])
    
#     ap.add_argument("--alpha_all", type=float, default=0.15)
#     ap.add_argument("--lw_all", type=float, default=0.8)
#     ap.add_argument("--lw_mean", type=float, default=2.0)
#     ap.add_argument("--fig_w", type=float, default=22.0)
#     ap.add_argument("--fig_h", type=float, default=10.5)

#     args = ap.parse_args()

#     # 1. 确定目录
#     this_dir = os.path.dirname(os.path.abspath(__file__)) 
#     repo_root = os.path.dirname(this_dir)                 
    
#     if args.log_dir is None:
#         search_root = os.path.join(repo_root, "data", "experiments", args.exp_name, "latest", "logs")
#     else:
#         search_root = args.log_dir

#     if not os.path.exists(search_root):
#         print(f"❌ 目录不存在: {search_root}")
#         return

#     # 2. 找所有文件
#     print(f"📂 正在扫描目录: {search_root}")
#     files = find_all_npz(search_root)
    
#     if not files:
#         print("❌ 未找到任何 energy_trace_*.npz 文件。")
#         return

#     print(f"🔍 找到 {len(files)} 个能量记录文件，开始绘图...")

#     # 3. 循环处理
#     for f in files:
#         process_single_file(f, args)

#     print("\n✅ 所有绘图任务完成！")

# if __name__ == "__main__":
#     main()



#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
plot_energy.py (Multi-Object Support + E_opp)

功能升级：
1. 自动扫描 logs 目录下所有的 energy_trace_*.npz 文件。
2. 为每个物体单独生成能量分析图。
3. 自动适配任意 Batch Size。
4. 输出文件名包含物体名称，方便对应。
5. [新增] 支持绘制 E_opp (对指约束能量)。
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

    # 提取物体名称
    obj_code = "Unknown"
    match = re.search(r"energy_trace_(.*?)_(\d{8}_\d{6})", filename)
    if match:
        obj_code = match.group(1)
    else:
        obj_code = filename.replace("energy_trace_", "").replace(".npz", "")

    if "step" not in data:
        print(f"⚠️  文件 {filename} 缺少 'step' 数据，跳过。")
        return

    steps = data["step"].astype(np.int32)
    weights = data["weights"].item() if "weights" in data else {}
    
    # 基本字段检查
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
    
    # [新增] 尝试读取 E_opp，兼容旧文件
    if "E_opp" in data.files:
        E_opp = as_TB(data["E_opp"])
    else:
        E_opp = np.zeros_like(E_pen) # 旧文件没有 E_opp，填 0

    batch_size = E_pen.shape[1]
    
    # Total Raw (包含 E_opp)
    Total_raw = E_pen + E_dis + E_fc + E_spen + E_joints + E_opp

    # Weights
    w_pen    = float(weights.get("w_pen", 1.0))
    w_dis    = float(weights.get("w_dis", 1.0))
    w_fc     = float(weights.get("w_fc", 1.0))
    w_spen   = float(weights.get("w_spen", 1.0))
    w_joints = float(weights.get("w_joints", 1.0))
    w_opp    = float(weights.get("w_opp", 1.0)) # [新增]

    # Weighted Components
    W_pen    = E_pen * w_pen
    W_dis    = E_dis * w_dis
    W_fc     = E_fc  * w_fc
    W_spen   = E_spen * w_spen
    W_joints = E_joints * w_joints
    W_opp    = E_opp * w_opp # [新增]
    
    Total_w  = W_pen + W_dis + W_fc + W_spen + W_joints + W_opp

    # --- 绘图 ---
    # 改为 4行 4列，共 16 个位置，足够放下所有图
    fig, axes = plt.subplots(4, 4, figsize=(args.fig_w, args.fig_h * 1.3), squeeze=False)
    
    fig.suptitle(
        f"Object: {obj_code} | Batch={batch_size} | {filename}\n"
        f"Weights: w_pen={w_pen:g}, w_dis={w_dis:g}, w_fc={w_fc:g}, w_opp={w_opp:g}",
        fontsize=13, fontweight='bold'
    )

    C_TOTAL = "black"
    C_PEN   = "red"
    C_DIS   = "blue"
    C_FC    = "green"
    C_SPEN  = "magenta"
    C_JOINT = "cyan"
    C_OPP   = "orange" # [新增颜色]

    # 定义面板顺序 (Title, Data, Color, Scale)
    panels = [
        # Row 1: Raw Basics
        ("Total RAW",    Total_raw, C_TOTAL, "linear"),
        ("E_pen RAW",    E_pen,     C_PEN,   args.yscale_raw),
        ("E_dis RAW",    E_dis,     C_DIS,   args.yscale_raw),
        ("E_fc RAW",     E_fc,      C_FC,    args.yscale_raw),

        # Row 2: Raw Others
        ("E_spen RAW",   E_spen,    C_SPEN,  args.yscale_raw),
        ("E_joints RAW", E_joints,  C_JOINT, args.yscale_raw),
        ("E_opp RAW",    E_opp,     C_OPP,   args.yscale_raw), # [新增]
        ("Total WEIGHTED", Total_w, C_TOTAL, "linear"),

        # Row 3: Weighted Basics
        (f"w_pen*E_pen (x{w_pen:g})", W_pen, C_PEN, args.yscale_weighted),
        (f"w_dis*E_dis (x{w_dis:g})", W_dis, C_DIS, args.yscale_weighted),
        (f"w_fc*E_fc (x{w_fc:g})",    W_fc,  C_FC,  args.yscale_weighted),
        (f"w_spen*E_spen (x{w_spen:g})", W_spen, C_SPEN, args.yscale_weighted),

        # Row 4: Weighted Others
        (f"w_joints*E_joints (x{w_joints:g})", W_joints, C_JOINT, args.yscale_weighted),
        (f"w_opp*E_opp (x{w_opp:g})",          W_opp,    C_OPP,   args.yscale_weighted), # [新增]
        # 空位预留
    ]

    # 遍历画图
    for idx, (title, vTB, color, yscale) in enumerate(panels):
        r = idx // 4
        c = idx % 4
        plot_one_panel(
            axes[r][c], steps, vTB, title=title, color=color, yscale=yscale,
            alpha_all=args.alpha_all, lw_all=args.lw_all, lw_mean=args.lw_mean
        )

    # 隐藏多余的子图
    total_panels = len(panels)
    for idx in range(total_panels, 16):
        r = idx // 4
        c = idx % 4
        axes[r][c].axis('off')

    plt.tight_layout(rect=[0, 0.02, 1, 0.95])

    # 保存图片
    if args.out_dir is None:
        out_dir = os.path.dirname(file_path)
    else:
        out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    
    out_png_name = filename.replace(".npz", ".png")
    if "energy_grid" not in out_png_name:
        out_png_name = "plot_" + out_png_name
        
    out_png = os.path.join(out_dir, out_png_name)
    
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"   ✅ 已保存: {out_png}")


def main():
    ap = argparse.ArgumentParser()
    # 默认实验名和你当前运行的一致
    ap.add_argument("--exp_name", type=str, default="o7_init_sync")
    ap.add_argument("--log_dir", type=str, default=None, help="手动指定目录")
    ap.add_argument("--out_dir", type=str, default=None)

    ap.add_argument("--yscale_raw", type=str, default="linear", choices=["linear", "log"])
    ap.add_argument("--yscale_weighted", type=str, default="linear", choices=["linear", "log"])
    
    ap.add_argument("--alpha_all", type=float, default=0.15)
    ap.add_argument("--lw_all", type=float, default=0.8)
    ap.add_argument("--lw_mean", type=float, default=2.0)
    ap.add_argument("--fig_w", type=float, default=22.0)
    ap.add_argument("--fig_h", type=float, default=14.0) # 增加高度以适应 4行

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