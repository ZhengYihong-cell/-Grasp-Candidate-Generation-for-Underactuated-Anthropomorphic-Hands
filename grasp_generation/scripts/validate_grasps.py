"""
Last modified date: 2025.12.24
Author: Ruicheng Wang (Fixed: Import Order for Isaac Gym)
Description: validate grasps on Isaac simulator
"""

import os
import sys

# [CRITICAL] 添加路径以便导入 utils
sys.path.append(os.path.realpath('.'))

# [CRITICAL] Isaac Gym 必须在 PyTorch 之前导入！
# 必须先导入这个，它里面包含了 import isaacgym
from utils.isaac_validator import IsaacValidator

import argparse
import numpy as np
import transforms3d
import torch  # torch 必须在 isaacgym 之后
from time import sleep

from utils.hand_model import HandModel
from utils.object_model import ObjectModel

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', default=0, type=int)
    parser.add_argument('--val_batch', default=500, type=int)
    parser.add_argument('--mesh_path', default="../data/meshdata", type=str)
    parser.add_argument('--grasp_path', default="../data/experiments/o7_init_sync/latest/results", type=str)
    parser.add_argument('--result_path', default="../data/experiments/o7_init_sync/latest/validate_results", type=str)
    parser.add_argument('--object_code', default="sem-Bottle-437678d4bc6be981c8724d5673a063a6", type=str)
    
    # if index is received, then the debug mode is on
    parser.add_argument('--index', type=int)
    parser.add_argument('--no_force', action='store_true')
    parser.add_argument('--thres_cont', default=0.001, type=float)
    parser.add_argument('--dis_move', default=0.001, type=float)
    parser.add_argument('--grad_move', default=500, type=float)
    parser.add_argument('--penetration_threshold', default=0.001, type=float)

    args = parser.parse_args()

    translation_names = ['WRJTx', 'WRJTy', 'WRJTz']
    rot_names = ['WRJRx', 'WRJRy', 'WRJRz']

    joint_names = [
        "thumb_cmc_roll", "thumb_cmc_yaw", "thumb_cmc_pitch",
        "thumb_mcp", "thumb_ip",
        "index_mcp_pitch", "index_pip", "index_dip",
        "middle_mcp_pitch", "middle_pip", "middle_dip",
        "ring_mcp_pitch", "ring_pip", "ring_dip",
        "pinky_mcp_pitch", "pinky_pip", "pinky_dip",
    ]

    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    os.makedirs(args.result_path, exist_ok=True)

    # ------------------ 数据加载与预处理 ------------------
    if not args.no_force:
        device = torch.device(
            f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
        data_dict = np.load(os.path.join(
            args.grasp_path, args.object_code + '.npy'), allow_pickle=True)
        batch_size = data_dict.shape[0]
        hand_state = []
        scale_tensor = []
        for i in range(batch_size):
            qpos = data_dict[i]['qpos']
            scale = data_dict[i]['scale']
            # 这里是欧拉角转旋转矩阵再转 tensor，用于 HandModel 计算
            rot = np.array(transforms3d.euler.euler2mat(
                *[qpos[name] for name in rot_names]))
            rot = rot[:, :2].T.ravel().tolist()
            hand_pose = torch.tensor([qpos[name] for name in translation_names] + rot + [
                qpos[name] for name in joint_names], dtype=torch.float, device=device)
            hand_state.append(hand_pose)
            scale_tensor.append(scale)
        hand_state = torch.stack(hand_state).to(device).requires_grad_()
        scale_tensor = torch.tensor(scale_tensor).reshape(1, -1).to(device)
        
        # 加载 HandModel 和 ObjectModel 进行接触点优化 (可选)
        hand_model = HandModel(
            mjcf_path="mjcf/o7_right/o7_right_mjcf.xml",
            mesh_path="mjcf/o7_right/meshes",
            contact_points_path="mjcf/o7_right/contact_points_o7.json",
            penetration_points_path="mjcf/o7_right/penetration_points_o7.json",
            n_surface_points=8000,
            device=device,
        )
        hand_model.set_parameters(hand_state)
        object_model = ObjectModel(
            data_root_path=args.mesh_path,
            batch_size_each=batch_size,
            num_samples=0,
            device=device
        )
        object_model.initialize(args.object_code)
        object_model.object_scale_tensor = scale_tensor

        n_links = len(hand_model.mesh)
        contact_points_hand = torch.zeros((batch_size, n_links, 3)).to(device)
        contact_normals = torch.zeros((batch_size, n_links, 3)).to(device)

        for i, link_name in enumerate(hand_model.mesh):
            if len(hand_model.mesh[link_name]['surface_points']) == 0:
                continue
            surface_points = hand_model.current_status[link_name].transform_points(
                hand_model.mesh[link_name]['surface_points']).expand(batch_size, -1, 3)
            surface_points = surface_points @ hand_model.global_rotation.transpose(
                1, 2) + hand_model.global_translation.unsqueeze(1)
            distances, normals = object_model.cal_distance(surface_points)
            nearest_point_index = distances.argmax(dim=1)
            nearest_distances = torch.gather(distances, 1, nearest_point_index.unsqueeze(1))
            nearest_points_hand = torch.gather(surface_points, 1, nearest_point_index.reshape(-1, 1, 1).expand(-1, 1, 3))
            nearest_normals = torch.gather(normals, 1, nearest_point_index.reshape(-1, 1, 1).expand(-1, 1, 3))
            admited = -nearest_distances < args.thres_cont
            admited = admited.reshape(-1, 1, 1).expand(-1, 1, 3)
            contact_points_hand[:, i:i+1, :] = torch.where(admited, nearest_points_hand, contact_points_hand[:, i:i+1, :])
            contact_normals[:, i:i+1, :] = torch.where(admited, nearest_normals, contact_normals[:, i:i+1, :])

        target_points = contact_points_hand + contact_normals * args.dis_move
        loss = (target_points.detach().clone() - contact_points_hand).square().sum()
        loss.backward()
        with torch.no_grad():
            hand_state[:, 9:] += hand_state.grad[:, 9:] * args.grad_move
            hand_state.grad.zero_()

    # ------------------ Isaac 仿真逻辑 ------------------
    sim_mode = "headless"
    sim_step = 100  # 默认步数
    
    if args.index is not None:
        sim_mode = "gui"
        sim_step = 2000 # 慢放模式增加步数

    sim = IsaacValidator(gpu=args.gpu, mode=sim_mode, sim_step=sim_step)

    data_dict = np.load(os.path.join(
        args.grasp_path, args.object_code + '.npy'), allow_pickle=True)
    batch_size = data_dict.shape[0]
    scale_array = []
    hand_poses = []
    rotations = []
    translations = []
    E_pen_array = []
    
    for i in range(batch_size):
        qpos = data_dict[i]['qpos']
        scale = data_dict[i]['scale']
        # 注意：这里需要欧拉角转四元数，供 IsaacValidator 使用
        rot = [qpos[name] for name in rot_names]
        rot = transforms3d.euler.euler2quat(*rot, axes='sxyz') 
        rotations.append(rot)
        translations.append(np.array([qpos[name] for name in translation_names]))
        hand_poses.append(np.array([qpos[name] for name in joint_names]))
        scale_array.append(scale)
        E_pen_array.append(data_dict[i].get("E_pen", 0))
    E_pen_array = np.array(E_pen_array)
    
    if not args.no_force:
        # 使用上面优化过的手部关节角度
        hand_poses = hand_state[:, 9:].detach().cpu().numpy()

    if (args.index is not None):
        # GUI 单个查看模式
        sim.set_asset("mjcf/o7_right", "linkerhand_o7v3_right.urdf", 
              os.path.join(args.mesh_path, args.object_code, "coacd"), "coacd.urdf")
        index = args.index
        sim.add_env_single(rotations[index], translations[index], hand_poses[index],
                           scale_array[index], 0)
        result = sim.run_sim()
        print(f"Single Simulation Result: {result}")
    else:
        # 批量验证模式
        simulated = np.zeros(batch_size, dtype=np.bool8)
        offset = 0
        result = []
        
        print(f"🚀 Starting Batch Validation for {batch_size} grasps...")
        
        for batch in range((batch_size + args.val_batch - 1) // args.val_batch):
            offset_ = min(offset + args.val_batch, batch_size)
            sim.set_asset("mjcf/o7_right", "linkerhand_o7v3_right.urdf", 
                    os.path.join(args.mesh_path, args.object_code, "coacd"), "coacd.urdf")
            for index in range(offset, offset_):
                sim.add_env(rotations[index], translations[index], hand_poses[index],
                            scale_array[index])
            result = [*result, *sim.run_sim()]
            sim.reset_simulator()
            offset = offset_
        
        # --- [新增功能] 打印每个抓取的详细情况 ---
        print("\n" + "="*30 + " 6-Direction Gravity Evaluation " + "="*30)
        print(f"{'Grasp ID':<10} | {'Status':<10} | {'Details (6 Directions)':<40}")
        print("-" * 80)

        for i in range(batch_size):
            # 获取当前抓取在 6 个方向的结果 (result 列表每 6 个对应一个抓取)
            if (i+1)*6 <= len(result):
                grasp_results = result[i * 6:(i + 1) * 6]
                
                # 判断: 必须 6 个方向全不掉落才算 Success
                is_valid = (sum(grasp_results) == 6)
                simulated[i] = np.array(is_valid)
                
                status_str = "✅ PASS" if is_valid else "❌ FAIL"
                # 格式化 Details: [T, T, T, T, T, T]
                details_str = str([1 if x else 0 for x in grasp_results]).replace("1", "T").replace("0", "F")
                
                print(f"{i:<10} | {status_str:<10} | {details_str:<40}")
        
        print("="*80 + "\n")

        # 保存结果
        estimated = E_pen_array < args.penetration_threshold
        valid = simulated * estimated
        print(
            f'estimated: {estimated.sum().item()}/{batch_size}, '
            f'simulated: {simulated.sum().item()}/{batch_size}, '
            f'valid: {valid.sum().item()}/{batch_size}')
        
        result_list = []
        for i in range(batch_size):
            if (valid[i]):
                new_data_dict = {}
                new_data_dict["qpos"] = data_dict[i]["qpos"]
                new_data_dict["scale"] = data_dict[i]["scale"]
                if "E_pen" in data_dict[i]:
                    new_data_dict["E_pen"] = data_dict[i]["E_pen"]
                result_list.append(new_data_dict)
        
        save_path = os.path.join(args.result_path, args.object_code + '.npy')
        np.save(save_path, result_list, allow_pickle=True)
        print(f"💾 Validated results saved to: {save_path}")

    sim.destroy()