#!/usr/bin/env python3
import os
import random
import numpy as np
from pprint import pprint

# 这里假设脚本放在 DexGraspNet-main 根目录
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(ROOT_DIR, "data", "dataset")

def main():
    # 1. 找到所有 .npy 文件，对应所有物体
    all_files = [f for f in os.listdir(DATA_PATH) if f.endswith(".npy")]
    grasp_codes = [f[:-4] for f in all_files]

    print("总共有物体数量:", len(grasp_codes))

    # 2. 随机选一个物体
    grasp_code = random.choice(grasp_codes)
    print("\n随机选择的物体 grasp_code:", grasp_code)

    npy_path = os.path.join(DATA_PATH, grasp_code + ".npy")
    grasp_data = np.load(npy_path, allow_pickle=True)

    print("该物体的抓取数量:", len(grasp_data))

    # 3. 再从这个物体里随机选一条抓取
    index = random.randint(0, len(grasp_data) - 1)
    print("随机抓取 index:", index)

    g = grasp_data[index]   # 通常是一个 dict
    print("\n这个抓取的数据类型:", type(g))
    print("这个抓取包含的字段 keys:")
    pprint(list(g.keys()))

    # 4. 把每个字段的类型 / 形状打印出来
    print("\n各字段的基本信息:")
    for k, v in g.items():
        shape = getattr(v, "shape", None)
        print(f"  {k:10s}  type={type(v)}  shape={shape}")

    # 5. 专门看一下 qpos 里面的内容
    if "qpos" in g:
        qpos = g["qpos"]
        print("\nqpos 是一个:", type(qpos))
        print("qpos 中前若干个 DOF 的值:")
        for i, (name, val) in enumerate(qpos.items()):
            print(f"  {name:15s} = {float(val): .6f}")
            if i >= 9:   # 只打印前 10 个，太多没必要
                break

    # 6. 如果有 score/scale 等字段，也顺便看一下
    for key in ["score", "scale"]:
        if key in g:
            print(f"\n字段 {key} 的值:", g[key])

if __name__ == "__main__":
    main()
