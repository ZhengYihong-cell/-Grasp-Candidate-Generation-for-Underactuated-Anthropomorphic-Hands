#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
convert_o7_contacts.py

把自动生成的 O7 接触点 json 转成 DexGraspNet 原生格式：
  { link_name: [[x, y, z], ...], ... }

在当前目录下运行（即 grasp_generation/mjcf/o7_right）：
  python3 convert_o7_contacts.py
"""

import json
import os
from typing import Any, Dict, List


# 原始文件名
CONTACT_IN = "contact_points_o7.json"
PENET_IN   = "penetration_points_o7.json"

# 输出文件名（如果想直接覆盖原文件，就保持一样）
CONTACT_OUT = "contact_points_o7.json"
PENET_OUT   = "penetration_points_o7.json"


def extract_points(val: Any) -> List[List[float]]:
    """
    尝试从各种可能的结构里提取出 [[x,y,z], ...] 形式的数组。

    支持的情况：
      1) 直接是 [[x,y,z], ...]
      2) dict 里有 "points" / "contact_points" / "penetration_points"
      3) list 里每个元素是 dict，里面有 "pos" / "xyz" / "point" 等字段
    """
    # 情况 1：已经是 list[list[3]]
    if isinstance(val, list):
        if len(val) == 0:
            return []
        # list 中如果是 dict，则走下面的分支
        if isinstance(val[0], dict):
            pts = []
            for item in val:
                # 典型字段名尝试
                for key in ["pos", "xyz", "point"]:
                    if key in item:
                        p = item[key]
                        if isinstance(p, (list, tuple)) and len(p) == 3:
                            pts.append([float(p[0]), float(p[1]), float(p[2])])
                            break
            if pts:
                return pts
            # 如果没弄出来，就直接失败
            raise ValueError(f"列表中是 dict，但没有找到 pos/xyz/point 等字段: {val[:3]}")
        else:
            # list 中是标量，默认就是 [[x,y,z], ...]
            # 这里简单检查一下长度是否为 3 的倍数
            if isinstance(val[0], (list, tuple)) and len(val[0]) == 3:
                return [[float(p[0]), float(p[1]), float(p[2])] for p in val]
            raise ValueError(f"无法识别的 list 结构: {val[:3]}")

    # 情况 2：dict，里面找数组字段
    if isinstance(val, dict):
        # 优先看几个常见字段
        for key in ["points", "contact_points", "penetration_points"]:
            if key in val:
                return extract_points(val[key])

        # 其次尝试所有 value，找第一个“像 [[x,y,z],...]”的
        for v in val.values():
            try:
                pts = extract_points(v)
                if pts is not None:
                    return pts
            except Exception:
                continue

        raise ValueError(f"无法从 dict 中提取点坐标: keys={list(val.keys())}")

    raise ValueError(f"未知的 contact 点结构: type={type(val)}, value={val}")


def convert_one_file(in_path: str, out_path: str) -> None:
    print(f"\n处理文件: {in_path}")
    if not os.path.exists(in_path):
        raise FileNotFoundError(in_path)

    with open(in_path, "r") as f:
        data_raw: Dict[str, Any] = json.load(f)

    data_out: Dict[str, List[List[float]]] = {}

    for link_name, val in data_raw.items():
        try:
            pts = extract_points(val)
        except Exception as e:
            print(f"  [WARN] link `{link_name}` 解析失败: {e}")
            pts = []

        data_out[link_name] = pts
        print(f"  link `{link_name}` -> {len(pts)} points")

    with open(out_path, "w") as f:
        json.dump(data_out, f, indent=2)

    print(f"已写出: {out_path}")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    contact_in  = os.path.join(here, CONTACT_IN)
    penetr_in   = os.path.join(here, PENET_IN)
    contact_out = os.path.join(here, CONTACT_OUT)
    penetr_out  = os.path.join(here, PENET_OUT)

    convert_one_file(contact_in, contact_out)
    convert_one_file(penetr_in, penetr_out)


if __name__ == "__main__":
    main()
