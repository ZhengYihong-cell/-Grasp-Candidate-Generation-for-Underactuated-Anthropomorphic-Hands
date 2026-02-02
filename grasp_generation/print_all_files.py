"""
Author: Simple Lister
Description: Just list all directories in meshdata and print them.
"""

import os

MESH_ROOT = "../data/meshdata"

def main():
    if not os.path.exists(MESH_ROOT):
        print(f"Error: {MESH_ROOT} not found.")
        return

    # 获取所有文件夹
    all_dirs = [d for d in os.listdir(MESH_ROOT) if os.path.isdir(os.path.join(MESH_ROOT, d))]
    
    # 排除掉 unused 文件夹 (如果有的话)
    all_objects = [d for d in all_dirs if not d.startswith("__unused__")]
    all_objects.sort()

    print(f"📂 Scanning: {os.path.abspath(MESH_ROOT)}")
    print(f"🔢 Total Object Count: {len(all_objects)}")
    print("=" * 60)
    
    for obj in all_objects:
        print(obj)
        
    print("=" * 60)
    print(f"Total: {len(all_objects)}")

if __name__ == "__main__":
    main()