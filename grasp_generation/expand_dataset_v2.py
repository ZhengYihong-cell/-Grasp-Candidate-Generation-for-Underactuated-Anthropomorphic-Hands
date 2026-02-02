"""
Author: Manual Keyword Map Gap Filler
Description: 
    - Uses a HARDCODED dictionary to map Seed -> Broad Keyword (e.g., "plate", "ball").
    - Strictly limits each category to 5 objects.
    - Searches both meshdata and unused.
"""

import os
import shutil
import random

# ================= 配置区域 =================
MESH_ROOT = "../data/meshdata"
UNUSED_ROOT = os.path.join(MESH_ROOT, "__unused__20260105")

# 33 个种子物体 -> 对应的搜索关键词 (您可以在这里微调)
SEED_MAPPING = {
    # --- Image 1 ---
    "core-bottle-1071fa4cddb2da2fc8724d5673a063a6": "bottle",
    "core-bowl-11547e8d8f143557525b133235812833": "bowl",
    "core-can-10c9a321485711a88051229d056d81db": "can", # 注意：稍后会代码里特殊处理，避免和 SodaCan 撞车
    "core-cellphone-1105c21040f11b4aec5c418afd946fad": "cellphone",
    "core-jar-1168c9e9db2c1c5066639e628d6519b6": "jar",
    "core-mug-1038e4eac0e18dcce02ae6d2a21d494a": "mug",
    "core-pillow-121f2fa5ec7a7db47df4feb40f08ca17": "pillow",
    "core-remote-1941c37c6db30e481ef53acb6e05e27a": "remote",
    
    # --- DDG (手动修正) ---
    "ddg-gd_screwdriver_poisson_006": "screwdriver", # 搜 screwdriver
    "ddg-ycb_036_wood_block": "block",               # 搜 block (包含 wood_block)
    "ddg-ycb_063-a_marbles": "marble",               # 搜 marble
    
    # --- Mujoco (手动修正 - 按照您的指示提取类别) ---
    "mujoco-Ecoforms_Plate_S20Avocado": "plate",     # 搜 plate
    "mujoco-HAMMER_BALL": "ball",                    # 搜 ball
    "mujoco-HP_Card_Invitation_Kit": "card",         # 搜 card
    "mujoco-LADYBUG_BEAD": "bead",                   # 搜 bead (或者 ladybug)
    "mujoco-STACKING_RING": "ring",                  # 搜 ring
    
    # --- Sem ---
    "sem-Battery-1d8fb5872696c64b62fb74d013fec4f1": "battery",
    "sem-Book-11183af410a81c186f525e79a05bbcb3": "book",
    "sem-Calculator-1195f3e9e2d20c31af2bcf0b16fddd8f": "calculator",
    "sem-Candle-187d89b0c436d0edc8ab9067fbd9681d": "candle",
    "sem-Cap-60104a0945f83b063f30fadefd6911f2": "cap",
    "sem-CerealBox-12a565f8aecaafcbce41b639931f9ca1": "cereal", # cereal 或者 box
    "sem-Coin-3114a48018c1b0ba316e398e79bfa21a": "coin",
    "sem-FoodItem-10a4e3c7c20cde9f3480e103b4cacefa": "food",
    "sem-Ipod-197cd6122af749233cd2494a82e84da": "ipod",
    "sem-Key-13ce46c3ba8951bf4fb6842b3610149": "key",
    "sem-Pencil-370867e6cf6f4ef8b5f19880cadbe491": "pencil",
    "sem-SodaCan-16526d147e837c386829bf9ee210f5e7": "sodacan",
    "sem-Stapler-1324cdd76d94a6cec7a3afc566c84174": "stapler",
    "sem-TissueBox-13a913b33fb29f7741f9f28bc4fa9522": "tissue",
    "sem-USBStick-1342351a82465eeef2cdad303f49c9f9": "usb",
    "sem-VideoGameConsole-156b55cd3d9a6757d239d19077185143": "console",
    "sem-VideoGameController-1046b3d5a381a8902e5ae31c6c631a39": "controller"
}
# ===========================================

def main():
    if not os.path.exists(UNUSED_ROOT):
        print(f"Error: Unused folder not found.")
    
    # 1. 扫描所有可用文件 (建立总池子)
    print("🔍 索引所有文件...")
    pool_meshdata = [d for d in os.listdir(MESH_ROOT) if os.path.isdir(os.path.join(MESH_ROOT, d))]
    pool_unused = []
    if os.path.exists(UNUSED_ROOT):
        pool_unused = [d for d in os.listdir(UNUSED_ROOT) if os.path.isdir(os.path.join(UNUSED_ROOT, d))]
    
    # 全局已选集合 (防止 duplicates)
    globally_selected = set()
    final_list = []
    
    print(f"\n{'Target Keyword':<20} | {'Seed':<35} | {'Count':<5} | {'Action'}")
    print("-" * 100)

    for seed, keyword in SEED_MAPPING.items():
        # 确保种子一定在列表里
        current_selection = [seed]
        globally_selected.add(seed)
        
        # --- 搜索策略 ---
        # 1. 在 meshdata 里找 (包含关键词, 且没被选过)
        # 特殊处理: 如果是搜 "can"，不要把 "sodacan" 算进来 (除非它就是 sodacan 类)
        matches_meshdata = [
            f for f in pool_meshdata 
            if keyword.lower() in f.lower() 
            and f not in globally_selected
            and not (keyword == "can" and "sodacan" in f.lower()) 
        ]
        
        # 2. 在 unused 里找
        matches_unused = [
            f for f in pool_unused 
            if keyword.lower() in f.lower() 
            and f not in globally_selected
            and not (keyword == "can" and "sodacan" in f.lower())
        ]
        
        # --- 凑数策略 ---
        needed = 4 # 我们需要额外4个
        
        # 先从 meshdata 里拿 (因为已经在那了，不用复制)
        take_from_mesh = matches_meshdata[:needed]
        current_selection.extend(take_from_mesh)
        for x in take_from_mesh: globally_selected.add(x)
        
        needed -= len(take_from_mesh)
        
        # 如果还不够，去 unused 里拿 (需要复制)
        status = "✅ OK"
        if needed > 0:
            take_from_unused = matches_unused[:needed]
            if len(take_from_unused) > 0:
                status = f"🔄 Copying {len(take_from_unused)}..."
                for obj in take_from_unused:
                    src = os.path.join(UNUSED_ROOT, obj)
                    dst = os.path.join(MESH_ROOT, obj)
                    try:
                        shutil.copytree(src, dst)
                        current_selection.append(obj)
                        globally_selected.add(obj)
                    except Exception as e:
                        if os.path.exists(dst): # 已经存在
                            current_selection.append(obj)
                            globally_selected.add(obj)
            
            if len(current_selection) < 5:
                status = f"⚠️ Only {len(current_selection)} found"
        
        final_list.extend(current_selection)
        
        print(f"{keyword:<20} | {seed[:15]}... | {len(current_selection):<5} | {status}")

    # 保存
    final_list = sorted(list(set(final_list)))
    with open("object_list_165.txt", "w") as f:
        for item in final_list:
            f.write(f"{item}\n")

    print("-" * 100)
    print(f"🎉 最终列表生成: {len(final_list)} 个物体")
    print(f"   (目标: 33类 x 5 = 165)")
    print(f"💾 已保存: object_list_165.txt")

if __name__ == "__main__":
    main()