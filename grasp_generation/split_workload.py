"""
Author: Workload Splitter
Description: Splits object_list_165.txt into 3 parts for parallel processing.
"""
import math

def main():
    source_file = "object_list_165.txt"
    num_splits = 3  # 既然是 4070 (12GB)，分3路并行比较稳，4路可能会爆显存
    
    with open(source_file, "r") as f:
        lines = [l.strip() for l in f if l.strip()]
    
    total = len(lines)
    chunk_size = math.ceil(total / num_splits)
    
    print(f"🔪 Cutting {total} objects into {num_splits} parts (approx {chunk_size} each)...")
    
    for i in range(num_splits):
        start = i * chunk_size
        end = start + chunk_size
        chunk = lines[start:end]
        
        filename = f"list_part_{i+1}.txt"
        with open(filename, "w") as f:
            for item in chunk:
                f.write(f"{item}\n")
        print(f"   📄 {filename}: {len(chunk)} objects")

if __name__ == "__main__":
    main()