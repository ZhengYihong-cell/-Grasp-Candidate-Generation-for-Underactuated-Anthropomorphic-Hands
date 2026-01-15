#!/bin/bash

# ================= 配置区域 =================
# 请确保这里指向您生成了 33 个物体的那个结果目录
# (根据之前的记录，可能是 o7_init_sync 或者 o7_batch_all_33，请检查哪个文件夹下有 .npy 文件)
EXP_PATH="../data/experiments/o7_init_sync/latest/results"
MESH_PATH="../data/meshdata"
GPU_ID=0
# ===========================================

echo "📂 Scanning results in: $EXP_PATH"

# 遍历所有生成的抓取结果文件
for file in ${EXP_PATH}/*.npy; do
    # 如果目录为空则跳过
    [ -e "$file" ] || continue

    # 获取 object_code (文件名去掉后缀)
    obj_code=$(basename "$file" .npy)
    
    echo "----------------------------------------------------------------"
    echo "🚀 Validating: $obj_code"
    echo "----------------------------------------------------------------"
    
    # 核心验证指令 (黄金参数版)
    # Friction 3.0 + DepenVel 0.5 + SimStep 1200/2000
    # 这里的参数组合是最稳健的，既不会炸飞，也能过滤掉不稳的抓取
    python scripts/validate_grasps.py \
        --grasp_path $EXP_PATH \
        --object_code "$obj_code" \
        --mesh_path $MESH_PATH \
        --gpu $GPU_ID \
        --val_batch 512 \
        --hand_friction 3.0 \
        --obj_friction 3.0 \
        --obj_density 200 \
        --threshold_dis 0.05 \
        --max_dist_drift 0.20 \
        --vel_lin_thresh 0.50 \
        --max_depenetration_velocity 0.5 \
        --sim_step 1000
        
    # 说明：如果您觉得 2000 步太慢 (每个物体约需 30-40秒)，可以改回 1200
    # 但 2000 步是最保险的“真金”标准。
done

echo "✅ All validations completed!"