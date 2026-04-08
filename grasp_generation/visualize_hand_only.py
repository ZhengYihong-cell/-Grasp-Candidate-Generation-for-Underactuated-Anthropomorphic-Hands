#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import numpy as np
import torch
import trimesh
import transforms3d.euler

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"✅ Using device: {device}")

    this_dir = os.path.dirname(os.path.abspath(__file__))
    mjcf_path = os.path.join(this_dir, "mjcf", "o7_right", "o7_right_mjcf.xml")
    mesh_dir = os.path.join(this_dir, "mjcf", "o7_right", "meshes")

    if not os.path.exists(mjcf_path):
        raise FileNotFoundError(f"❌ Cannot find MJCF file at: {mjcf_path}")

    # 1. 初始化所有关节
    translation_names = ['WRJTx', 'WRJTy', 'WRJTz']
    rot_euler_names = ['WRJRx', 'WRJRy', 'WRJRz']
    joint_names = [
        'thumb_cmc_roll', 'thumb_cmc_yaw', 'thumb_cmc_pitch',
        'thumb_mcp', 'thumb_ip',
        'index_mcp_pitch', 'index_pip', 'index_dip',
        'middle_mcp_pitch', 'middle_pip', 'middle_dip',
        'ring_mcp_pitch', 'ring_pip', 'ring_dip',
        'pinky_mcp_pitch', 'pinky_pip', 'pinky_dip',
    ]
    qpos_dict = {name: 0.0 for name in translation_names + rot_euler_names + joint_names}

    # # =====================================================================
    # # [调整区] 在这里修改关节角度，让手看起来更自然 (单位：弧度)
    # # =====================================================================
    # # 翻转一下手腕，方便从正面/侧面截图
    # qpos_dict['WRJRx'] = -1.57 
    
    # # 让四根手指微微弯曲，显得有灵性（做 Fig.2 最好稍微弯曲）
    # for finger in ['index', 'middle', 'ring', 'pinky']:
    #     qpos_dict[f'{finger}_mcp_pitch'] = 0.2
    #     qpos_dict[f'{finger}_pip'] = 0.2
        
    # # 大拇指微调
    # qpos_dict['thumb_mcp'] = 0.2
    # qpos_dict['thumb_ip'] = 0.2
    # # =====================================================================

    # =====================================================================
    # [调整区] 定制 PPT 专属学术姿态
    # =====================================================================
    # 1. 调整手腕：让手背稍微朝向镜头侧面，立体感更强
    qpos_dict['WRJRx'] = -1.57  # Roll
    qpos_dict['WRJRy'] = 0.2    # Pitch (稍微后仰一点)
    qpos_dict['WRJRz'] = -0.1   # Yaw (稍微侧一点)
    
    # 2. 食指（Index Finger）：作为主要演示对象，给一个明显的弯曲幅度
    qpos_dict['index_mcp_pitch'] = 0.4  # MCP弯曲
    qpos_dict['index_pip'] = 0.5        # PIP弯曲 (模拟联动)
    qpos_dict['index_dip'] = 0.3        # DIP弯曲 (模拟联动)

    # 3. 中指、无名指、小指：呈阶梯状微弯，体现“协同 (Synergy)”美感
    qpos_dict['middle_mcp_pitch'] = 0.35
    qpos_dict['middle_pip'] = 0.45
    
    qpos_dict['ring_mcp_pitch'] = 0.3
    qpos_dict['ring_pip'] = 0.4
    
    qpos_dict['pinky_mcp_pitch'] = 0.25
    qpos_dict['pinky_pip'] = 0.35

    # 4. 大拇指：向掌心稍微收拢，不要太张扬，以免挡住食指的视线
    qpos_dict['thumb_cmc_yaw'] = 0.3
    qpos_dict['thumb_cmc_pitch'] = 0.2
    qpos_dict['thumb_mcp'] = 0.2
    qpos_dict['thumb_ip'] = 0.2
    # =====================================================================

    trans = np.array([qpos_dict[n] for n in translation_names], dtype=np.float32)
    euler = np.array([qpos_dict[n] for n in rot_euler_names], dtype=np.float32)
    R = transforms3d.euler.euler2mat(float(euler[0]), float(euler[1]), float(euler[2]), axes='sxyz')
    rot6d = R[:, :2].reshape(-1).astype(np.float32)
    joints = np.array([qpos_dict[n] for n in joint_names], dtype=np.float32)

    hand_pose_np = np.concatenate([trans, rot6d, joints], axis=0)
    hand_pose = torch.from_numpy(hand_pose_np).unsqueeze(0).to(device)

    # 2. 加载手部模型
    print("⏳ Loading Hand Mesh...")
    from utils.hand_model_lite import HandModelMJCFLite
    hand_lite = HandModelMJCFLite(mjcf_path, mesh_dir, device=device)
    hand_lite.set_parameters(hand_pose)
    hand_mesh = hand_lite.get_trimesh_data(0)

    # 3. 构建场景
    scene = trimesh.Scene()

    # 加入坐标系 (原点)
    # axes = trimesh.creation.axis(axis_length=0.1, axis_radius=0.002, origin_size=0.0001)
    # scene.add_geometry(axes, geom_name="world_axes")

    # 赋予不透明的灰色材质 (最适合作为论文底图)
    alpha = 255  
    hand_mesh.visual.face_colors = np.tile(
        np.array([180, 180, 180, alpha], np.uint8), 
        (len(hand_mesh.faces), 1)
    )
    scene.add_geometry(hand_mesh, geom_name="hand_mesh")

    print("🌟 Visualizer Ready! 🌟")
    scene.show()

if __name__ == "__main__":
    main()