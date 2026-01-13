#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, json
from collections import defaultdict

def has_mesh(obj_dir: str) -> bool:
    return os.path.exists(os.path.join(obj_dir, "coacd", "decomposed.obj"))

def category_key(folder_name: str) -> str:
    # 适配你截图的命名：core-bottle-<hash> / core-mug-<hash> / core-jar-<hash>
    # 以及 mujoco-XXX（没有 -hash 的）
    parts = folder_name.split("-")
    if len(parts) >= 3 and parts[0] in ("core", "sem"):
        # core-bottle-xxxx -> core-bottle
        return "-".join(parts[:2]).lower()
    if folder_name.startswith("mujoco-"):
        # mujoco-PhosphOmega -> mujoco-PhosphOmega (先整个当类别，后面再用关键词归并)
        return folder_name.split("-")[0].lower()  # 先统一成 "mujoco"
    # 兜底：取前两段
    return "-".join(parts[:2]).lower() if len(parts) >= 2 else folder_name.lower()

def main():
    this_dir = os.path.dirname(os.path.abspath(__file__))
    mesh_root = os.path.normpath(os.path.join(this_dir, "..", "data", "meshdata"))
    assert os.path.isdir(mesh_root), f"找不到目录: {mesh_root}"

    cat2objs = defaultdict(list)
    all_objs = []

    for d in sorted(os.listdir(mesh_root)):
        p = os.path.join(mesh_root, d)
        if not os.path.isdir(p):
            continue
        if not has_mesh(p):
            continue
        all_objs.append(d)
        ck = category_key(d)
        cat2objs[ck].append(d)

    stats = sorted([(k, len(v)) for k, v in cat2objs.items()], key=lambda x: (-x[1], x[0]))

    out = {
        "mesh_root": mesh_root,
        "n_objects_with_mesh": len(all_objs),
        "category_stats": [{"category": k, "count": c} for k, c in stats],
        "category_samples": {k: cat2objs[k][:10] for k, _ in stats},  # 每类最多给10个样例
    }

    out_path = os.path.join(this_dir, "meshdata_scan.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print("✅ 扫描完成:", out_path)
    print("对象总数(含mesh):", len(all_objs))
    print("类别数:", len(stats))
    print("Top 20 类别：")
    for i, (k, c) in enumerate(stats[:20], 1):
        print(f"{i:02d}. {k:20s}  count={c}")

if __name__ == "__main__":
    main()
