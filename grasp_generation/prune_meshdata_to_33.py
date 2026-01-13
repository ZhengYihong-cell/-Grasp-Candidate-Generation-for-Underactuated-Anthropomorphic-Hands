#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, json, shutil, argparse
from collections import defaultdict

def has_mesh(obj_dir: str) -> bool:
    return os.path.exists(os.path.join(obj_dir, "coacd", "decomposed.obj"))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh_root", type=str, default=None, help="默认 ../data/meshdata")
    ap.add_argument("--keep_keywords_json", type=str, default="keep_33_keywords.json",
                    help="你手动写的33个关键词/前缀列表")
    ap.add_argument("--unused_dir", type=str, default="__unused__")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    this_dir = os.path.dirname(os.path.abspath(__file__))
    mesh_root = args.mesh_root or os.path.normpath(os.path.join(this_dir, "..", "data", "meshdata"))
    assert os.path.isdir(mesh_root), f"找不到 mesh_root: {mesh_root}"

    kw_path = os.path.join(this_dir, args.keep_keywords_json) if not os.path.isabs(args.keep_keywords_json) else args.keep_keywords_json
    kws = json.load(open(kw_path, "r", encoding="utf-8"))
    assert isinstance(kws, list) and len(kws) == 33, "keep_33_keywords.json 必须是长度=33的列表"

    # 收集所有对象
    all_objs = []
    for d in sorted(os.listdir(mesh_root)):
        p = os.path.join(mesh_root, d)
        if os.path.isdir(p) and has_mesh(p):
            all_objs.append(d)

    # 关键词匹配：每个关键词选一个“名字排序第一”的代表
    selected = {}
    used = set()
    for kw in kws:
        kw_l = kw.lower()
        matches = [o for o in all_objs if kw_l in o.lower()]
        if len(matches) == 0:
            selected[kw] = None
            continue
        # 选一个没用过的最小名字；如果都用过了，就允许复用（很少发生）
        pick = None
        for m in sorted(matches):
            if m not in used:
                pick = m
                break
        if pick is None:
            pick = sorted(matches)[0]
        selected[kw] = pick
        used.add(pick)

    missing = [k for k, v in selected.items() if v is None]
    if missing:
        print("❌ 这些关键词没有匹配到任何物体，请先修正关键词：")
        for k in missing:
            print("  -", k)
        raise SystemExit(1)

    keep_set = set(selected.values())

    unused_path = os.path.join(mesh_root, args.unused_dir)
    if not args.dry_run:
        os.makedirs(unused_path, exist_ok=True)

    move_list = [o for o in all_objs if o not in keep_set]
    print("✅ 选中的33个代表物体：")
    for k in kws:
        print(f"  {k:20s} -> {selected[k]}")
    print("\n将移动到 unused 的数量:", len(move_list))
    print("unused 目录:", unused_path)
    print("dry_run =", args.dry_run)

    if not args.dry_run:
        for o in move_list:
            src = os.path.join(mesh_root, o)
            dst = os.path.join(unused_path, o)
            if os.path.exists(dst):
                continue
            shutil.move(src, dst)

    # 输出给 main 用的列表
    out = {
        "mesh_root": mesh_root,
        "keep_keywords": kws,
        "selected_33": selected,
        "object_code_list": list(keep_set),
    }
    out_path = os.path.join(this_dir, "selected_33_objects.json")
    json.dump(out, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n✅ 已生成:", out_path)

if __name__ == "__main__":
    main()
