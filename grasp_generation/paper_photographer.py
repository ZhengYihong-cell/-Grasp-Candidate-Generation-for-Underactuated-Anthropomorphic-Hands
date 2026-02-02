# """
# Author: RA-L Editor Helper (V12 - Tensor Teleport & Auto Camera)
# Description: 
#     - FIXED VIEW: Auto-focuses camera on the object (Distance: 0.2m).
#     - FIXED WARNINGS: Uses Global Root State Tensor to teleport actors. No more warnings.
#     - CONTROLS: [SPACE] Toggle Pose, [ ] ] Next, [ [ ] Prev, [ESC] Exit.
# """

# import os
# import sys
# import argparse
# import numpy as np
# import transforms3d
# from isaacgym import gymapi, gymtorch
# import torch

# # ================= Configuration =================
# JOINT_NAMES = [
#     "thumb_cmc_roll", "thumb_cmc_yaw", "thumb_cmc_pitch", "thumb_mcp", "thumb_ip",
#     "index_mcp_pitch", "index_pip", "index_dip",
#     "middle_mcp_pitch", "middle_pip", "middle_dip",
#     "ring_mcp_pitch", "ring_pip", "ring_dip",
#     "pinky_mcp_pitch", "pinky_pip", "pinky_dip",
# ]
# # =================================================

# def get_grasp_data(data, idx):
#     if idx >= len(data): idx = 0
#     if idx < 0: idx = len(data) - 1
#     g = data[idx]
#     qpos = g["qpos"]
#     scale = float(g["scale"])
    
#     # Final Pose
#     final_rot_q_temp = transforms3d.euler.euler2quat(
#         float(qpos["WRJRx"]), float(qpos["WRJRy"]), float(qpos["WRJRz"]), axes="sxyz"
#     )
#     # Isaac Gym Quat is (x, y, z, w)
#     final_rot = np.array([final_rot_q_temp[1], final_rot_q_temp[2], final_rot_q_temp[3], final_rot_q_temp[0]], dtype=np.float32)
#     final_pos = np.array([float(qpos["WRJTx"]), float(qpos["WRJTy"]), float(qpos["WRJTz"])], dtype=np.float32)
    
#     # Init Pose
#     init_pos = final_pos.copy()
#     init_rot = final_rot.copy()
    
#     return final_pos, final_rot, init_pos, init_rot, qpos, scale, idx

# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--gpu", default=0, type=int)
#     parser.add_argument("--object_code", type=str, required=True)
#     parser.add_argument("--mesh_path", default="../data/meshdata", type=str)
#     parser.add_argument("--grasp_path", default="../data/experiments/o7_init_sync/latest/results", type=str)
    
#     args = parser.parse_args()

#     # 1. Load Grasp Data
#     npy_file = os.path.join(args.grasp_path, f"{args.object_code}.npy")
#     if not os.path.exists(npy_file):
#         print(f"❌ Error: Result file not found: {npy_file}")
#         return
#     data = np.load(npy_file, allow_pickle=True)
#     print(f"Loaded {len(data)} grasps.")

#     # 2. Init Gym
#     gym = gymapi.acquire_gym()
    
#     sim_params = gymapi.SimParams()
#     sim_params.dt = 1.0 / 60.0
#     sim_params.substeps = 2
#     sim_params.up_axis = gymapi.UP_AXIS_Y 
#     sim_params.gravity = gymapi.Vec3(0.0, 0.0, 0.0) 
#     sim_params.physx.use_gpu = True
    
#     sim = gym.create_sim(args.gpu, args.gpu, gymapi.SIM_PHYSX, sim_params)
#     if sim is None:
#         print("❌ Failed to create sim")
#         return

#     viewer = gym.create_viewer(sim, gymapi.CameraProperties())
#     if viewer is None:
#         print("❌ Failed to create viewer")
#         return

#     # 3. Load Assets
#     asset_options = gymapi.AssetOptions()
#     asset_options.fix_base_link = False  # Floating base for teleport
#     asset_options.flip_visual_attachments = False
#     asset_options.disable_gravity = True
    
#     # Load Hand
#     hand_roots = [
#         "../assets/mjcf/o7_right",
#         "mjcf/o7_right",
#         os.path.join(args.mesh_path, "../assets/mjcf/o7_right")
#     ]
#     hand_file = "linkerhand_o7v3_right.urdf"
    
#     hand_asset = None
#     for root in hand_roots:
#         if os.path.exists(os.path.join(root, hand_file)):
#             print(f"✅ Found Hand URDF at: {root}/{hand_file}")
#             hand_asset = gym.load_asset(sim, root, hand_file, asset_options)
#             break
    
#     if hand_asset is None:
#         print("❌ Could not find hand URDF! Checking current directory...")
#         return

#     # Load Object
#     obj_asset_root = os.path.join(args.mesh_path, args.object_code, "coacd")
#     obj_asset_file = "coacd.urdf"
    
#     obj_opts = gymapi.AssetOptions()
#     obj_opts.fix_base_link = False 
#     obj_opts.disable_gravity = True
#     obj_asset = gym.load_asset(sim, obj_asset_root, obj_asset_file, obj_opts)

#     # 4. Create Env
#     spacing = 2.0
#     env_lower = gymapi.Vec3(-spacing, 0.0, -spacing)
#     env_upper = gymapi.Vec3(spacing, spacing, spacing)
#     env = gym.create_env(sim, env_lower, env_upper, 1)

#     # Create Actors
#     # Hand
#     pose = gymapi.Transform()
#     pose.p = gymapi.Vec3(0, 0, 0)
#     hand_actor = gym.create_actor(env, hand_asset, pose, "hand", 0, 1)

#     # Object
#     obj_pose = gymapi.Transform()
#     obj_pose.p = gymapi.Vec3(0, 0, 0)
#     obj_actor = gym.create_actor(env, obj_asset, obj_pose, "object", 0, 0)

#     # 5. Prepare Tensor Access (The "God Mode" Teleport)
#     gym.prepare_sim(sim)
    
#     # Get Root State Tensor (N_actors x 13) -> [x, y, z, qx, qy, qz, qw, vx, vy, vz, wx, wy, wz]
#     _root_tensor = gym.acquire_actor_root_state_tensor(sim)
#     root_tensor = gymtorch.wrap_tensor(_root_tensor) # Shape: (2, 13) -> 0:Hand, 1:Object

#     # Get DOF Tensor (For fingers)
#     _dof_tensor = gym.acquire_dof_state_tensor(sim)
#     dof_tensor = gymtorch.wrap_tensor(_dof_tensor) # Shape: (N_dofs, 2)
#     dof_pos_tensor = dof_tensor[:, 0] # View of positions

#     # Map Joints
#     dof_count = gym.get_actor_dof_count(env, hand_actor)
#     dof_names = gym.get_actor_dof_names(env, hand_actor)
#     dof_map = {} 
#     for i, name in enumerate(dof_names):
#         dof_map[name] = i
    
#     # Get Initial Data
#     f_p, f_r, i_p, i_r, qpos_data, scale, current_idx = get_grasp_data(data, 0)
#     gym.set_actor_scale(env, obj_actor, scale)

#     # 6. Set Camera (Close-up View)
#     cam_pos = gymapi.Vec3(0.2, 0.2, 0.2) # 20cm away
#     cam_target = gymapi.Vec3(0.0, 0.0, 0.0) # Look at origin
#     gym.viewer_camera_look_at(viewer, None, cam_pos, cam_target)
#     print("🎥 Camera Focused on Object.")

#     print(f"Scene Ready. Actors: {gym.get_actor_count(env)}")

#     # Main Loop
#     is_final_pose = True 
#     print("="*60)
#     print("🎥 RAW PHOTOGRAPHER (V12 - TENSOR MODE)")
#     print("="*60)
#     print("   👉 [SPACE] : Toggle Init / Final Pose")
#     print("   👉 [ ] ]   : Next Grasp")
#     print("   👉 [ [ ]   : Previous Grasp")

#     gym.subscribe_viewer_keyboard_event(viewer, gymapi.KEY_SPACE, "TOGGLE")
#     gym.subscribe_viewer_keyboard_event(viewer, gymapi.KEY_RIGHT_BRACKET, "NEXT")
#     gym.subscribe_viewer_keyboard_event(viewer, gymapi.KEY_LEFT_BRACKET, "PREV")

#     # Indices for Root Tensor (Assuming Hand=0, Obj=1)
#     # Be careful: In a batch, indices shift. But here we have 1 env.
#     # Hand index is 0, Obj index is 1.
#     hand_root_idx = 0
#     obj_root_idx = 1

#     while not gym.query_viewer_has_closed(viewer):
#         for evt in gym.query_viewer_action_events(viewer):
#             if evt.value > 0: 
#                 if evt.action == "TOGGLE":
#                     is_final_pose = not is_final_pose
#                     print(f"Pose: {'FINAL' if is_final_pose else 'INIT'}")
#                 elif evt.action == "NEXT":
#                     current_idx += 1
#                     f_p, f_r, i_p, i_r, qpos_data, scale, current_idx = get_grasp_data(data, current_idx)
#                     print(f"Switched to Grasp ID: {current_idx}")
#                     gym.set_actor_scale(env, obj_actor, scale)
#                 elif evt.action == "PREV":
#                     current_idx -= 1
#                     f_p, f_r, i_p, i_r, qpos_data, scale, current_idx = get_grasp_data(data, current_idx)
#                     print(f"Switched to Grasp ID: {current_idx}")
#                     gym.set_actor_scale(env, obj_actor, scale)

#         # 1. Update Tensors (CPU side numpy view of GPU/CPU tensor)
#         target_pos = f_p if is_final_pose else i_p
#         target_rot = f_r if is_final_pose else i_r # (x,y,z,w)
        
#         # Set Hand Root
#         root_tensor[hand_root_idx, 0:3] = torch.tensor(target_pos)
#         root_tensor[hand_root_idx, 3:7] = torch.tensor(target_rot)
#         root_tensor[hand_root_idx, 7:13] = 0.0 # Zero velocity

#         # Set Object Root (Locked at Origin)
#         root_tensor[obj_root_idx, 0:3] = torch.tensor([0.0, 0.0, 0.0])
#         root_tensor[obj_root_idx, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0])
#         root_tensor[obj_root_idx, 7:13] = 0.0

#         # Set Finger Joints
#         # Create full DOF array
#         dof_values = torch.zeros(dof_count)
#         if is_final_pose:
#             for name in JOINT_NAMES:
#                 if name in qpos_data and name in dof_map:
#                     dof_values[dof_map[name]] = float(qpos_data[name])
#         else:
#             if "thumb_cmc_roll" in dof_map: dof_values[dof_map["thumb_cmc_roll"]] = 0.5
#             if "thumb_cmc_yaw" in dof_map: dof_values[dof_map["thumb_cmc_yaw"]] = 0.5
        
#         # Apply to global DOF tensor (slice for this actor)
#         # Note: Hand is actor 0, so its DOFs start at 0.
#         dof_pos_tensor[0:dof_count] = dof_values

#         # 2. Write Tensors back to Sim (Teleport!)
#         gym.set_actor_root_state_tensor(sim, _root_tensor)
#         gym.set_dof_state_tensor(sim, _dof_tensor)

#         # 3. Step
#         gym.step_graphics(sim)
#         gym.draw_viewer(viewer, sim, True)
#         gym.sync_frame_time(sim)

#     gym.destroy_viewer(viewer)
#     gym.destroy_sim(sim)

# if __name__ == "__main__":
#     main()



"""
Author: RA-L Editor Helper (V14 - Stability First)
Description: 
    - REVERTED to the proven path logic (coacd.urdf) to ensure loading success.
    - VISUAL FIX: Tries to hide collision boxes by forcing mesh materials.
    - SAFETY: Added checks to prevent IndexError if assets fail to load.
    - CONTROLS: [SPACE] Toggle, [ ] ] Next, [ [ ] Prev, [ESC] Exit.
"""

import os
import sys
import argparse
import numpy as np
import transforms3d
from isaacgym import gymapi, gymtorch
import torch

# ================= Configuration =================
JOINT_NAMES = [
    "thumb_cmc_roll", "thumb_cmc_yaw", "thumb_cmc_pitch", "thumb_mcp", "thumb_ip",
    "index_mcp_pitch", "index_pip", "index_dip",
    "middle_mcp_pitch", "middle_pip", "middle_dip",
    "ring_mcp_pitch", "ring_pip", "ring_dip",
    "pinky_mcp_pitch", "pinky_pip", "pinky_dip",
]
# =================================================

def get_grasp_data(data, idx):
    if idx >= len(data): idx = 0
    if idx < 0: idx = len(data) - 1
    g = data[idx]
    qpos = g["qpos"]
    scale = float(g["scale"])
    
    # Final Pose
    final_rot_q_temp = transforms3d.euler.euler2quat(
        float(qpos["WRJRx"]), float(qpos["WRJRy"]), float(qpos["WRJRz"]), axes="sxyz"
    )
    final_rot = np.array([final_rot_q_temp[1], final_rot_q_temp[2], final_rot_q_temp[3], final_rot_q_temp[0]], dtype=np.float32)
    final_pos = np.array([float(qpos["WRJTx"]), float(qpos["WRJTy"]), float(qpos["WRJTz"])], dtype=np.float32)
    
    # Init Pose
    init_pos = final_pos.copy()
    init_rot = final_rot.copy()
    
    return final_pos, final_rot, init_pos, init_rot, qpos, scale, idx

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", default=0, type=int)
    parser.add_argument("--object_code", type=str, required=True)
    parser.add_argument("--mesh_path", default="../data/meshdata", type=str)
    parser.add_argument("--grasp_path", default="../data/experiments/o7_init_sync/latest/results", type=str)
    
    args = parser.parse_args()

    # 1. Load Grasp Data
    npy_file = os.path.join(args.grasp_path, f"{args.object_code}.npy")
    if not os.path.exists(npy_file):
        print(f"❌ Error: Result file not found: {npy_file}")
        return
    data = np.load(npy_file, allow_pickle=True)
    print(f"Loaded {len(data)} grasps.")

    # 2. Init Gym
    gym = gymapi.acquire_gym()
    sim_params = gymapi.SimParams()
    sim_params.dt = 1.0 / 60.0
    sim_params.substeps = 2
    sim_params.up_axis = gymapi.UP_AXIS_Y 
    sim_params.gravity = gymapi.Vec3(0.0, 0.0, 0.0) 
    sim_params.physx.use_gpu = True
    
    sim = gym.create_sim(args.gpu, args.gpu, gymapi.SIM_PHYSX, sim_params)
    if sim is None:
        print("❌ Failed to create sim")
        return

    viewer = gym.create_viewer(sim, gymapi.CameraProperties())
    if viewer is None:
        print("❌ Failed to create viewer")
        return

    # 3. Load Assets
    asset_options = gymapi.AssetOptions()
    asset_options.fix_base_link = False 
    asset_options.flip_visual_attachments = False
    asset_options.disable_gravity = True
    # [VISUAL TWEAK] Force mesh materials to override ugly collision colors
    asset_options.use_mesh_materials = True
    
    # Load Hand
    hand_roots = ["../assets/mjcf/o7_right", "mjcf/o7_right", os.path.join(args.mesh_path, "../assets/mjcf/o7_right")]
    hand_file = "linkerhand_o7v3_right.urdf"
    hand_asset = None
    for root in hand_roots:
        if os.path.exists(os.path.join(root, hand_file)):
            hand_asset = gym.load_asset(sim, root, hand_file, asset_options)
            break
    if hand_asset is None:
        print("❌ Could not find hand URDF! Checking current directory...")
        return

    # Load Object (Standard Proven Path)
    # This path was working in V10/V12, so we stick to it.
    obj_asset_root = os.path.join(args.mesh_path, args.object_code, "coacd")
    obj_asset_file = "coacd.urdf"
    
    print(f"Loading Object from: {obj_asset_root}/{obj_asset_file}")
    
    if not os.path.exists(os.path.join(obj_asset_root, obj_asset_file)):
        print(f"❌ Error: URDF file not found at {os.path.join(obj_asset_root, obj_asset_file)}")
        return

    obj_opts = gymapi.AssetOptions()
    obj_opts.fix_base_link = False
    obj_opts.disable_gravity = True
    # [VISUAL TWEAK] Disable convex decomp generation to avoid extra artifacts
    obj_opts.vhacd_enabled = False 
    
    obj_asset = gym.load_asset(sim, obj_asset_root, obj_asset_file, obj_opts)

    # 4. Create Env
    spacing = 2.0
    env = gym.create_env(sim, gymapi.Vec3(-spacing, 0, -spacing), gymapi.Vec3(spacing, spacing, spacing), 1)

    # Create Actors
    pose = gymapi.Transform()
    pose.p = gymapi.Vec3(0, 0, 0)
    hand_actor = gym.create_actor(env, hand_asset, pose, "hand", 0, 1)

    obj_pose = gymapi.Transform()
    obj_pose.p = gymapi.Vec3(0, 0, 0)
    obj_actor = gym.create_actor(env, obj_asset, obj_pose, "object", 0, 0)

    # Check actors count to prevent IndexError
    num_actors = gym.get_actor_count(env)
    if num_actors < 2:
        print(f"❌ Error: Only {num_actors} actors created. Expected 2 (Hand + Object).")
        return

    # 5. Tensor Setup
    gym.prepare_sim(sim)
    _root_tensor = gym.acquire_actor_root_state_tensor(sim)
    root_tensor = gymtorch.wrap_tensor(_root_tensor)
    _dof_tensor = gym.acquire_dof_state_tensor(sim)
    dof_tensor = gymtorch.wrap_tensor(_dof_tensor)
    dof_pos_tensor = dof_tensor[:, 0]

    dof_count = gym.get_actor_dof_count(env, hand_actor)
    dof_names = gym.get_actor_dof_names(env, hand_actor)
    dof_map = {name: i for i, name in enumerate(dof_names)}
    
    f_p, f_r, i_p, i_r, qpos_data, scale, current_idx = get_grasp_data(data, 0)
    gym.set_actor_scale(env, obj_actor, scale)

    # 6. Camera Setup
    cam_pos = gymapi.Vec3(0.2, 0.2, 0.2)
    cam_target = gymapi.Vec3(0.0, 0.0, 0.0)
    gym.viewer_camera_look_at(viewer, None, cam_pos, cam_target)

    # Main Loop
    is_final_pose = True 
    print("="*60)
    print("🎥 STABLE PHOTOGRAPHER (V14)")
    print("="*60)
    print("   👉 [SPACE] : Toggle Init / Final Pose")
    print("   👉 [ ] ]   : Next Grasp")
    print("   👉 [ [ ]   : Previous Grasp")

    gym.subscribe_viewer_keyboard_event(viewer, gymapi.KEY_SPACE, "TOGGLE")
    gym.subscribe_viewer_keyboard_event(viewer, gymapi.KEY_RIGHT_BRACKET, "NEXT")
    gym.subscribe_viewer_keyboard_event(viewer, gymapi.KEY_LEFT_BRACKET, "PREV")

    # Assuming strict order: Hand=0, Object=1
    hand_root_idx = 0
    obj_root_idx = 1

    while not gym.query_viewer_has_closed(viewer):
        for evt in gym.query_viewer_action_events(viewer):
            if evt.value > 0: 
                if evt.action == "TOGGLE":
                    is_final_pose = not is_final_pose
                    print(f"Pose: {'FINAL' if is_final_pose else 'INIT'}")
                elif evt.action == "NEXT":
                    current_idx += 1
                    f_p, f_r, i_p, i_r, qpos_data, scale, current_idx = get_grasp_data(data, current_idx)
                    print(f"Switched to Grasp ID: {current_idx}")
                    gym.set_actor_scale(env, obj_actor, scale)
                elif evt.action == "PREV":
                    current_idx -= 1
                    f_p, f_r, i_p, i_r, qpos_data, scale, current_idx = get_grasp_data(data, current_idx)
                    print(f"Switched to Grasp ID: {current_idx}")
                    gym.set_actor_scale(env, obj_actor, scale)

        # Update Tensors
        target_pos = f_p if is_final_pose else i_p
        target_rot = f_r if is_final_pose else i_r
        
        root_tensor[hand_root_idx, 0:3] = torch.tensor(target_pos)
        root_tensor[hand_root_idx, 3:7] = torch.tensor(target_rot)
        root_tensor[hand_root_idx, 7:13] = 0.0

        root_tensor[obj_root_idx, 0:3] = torch.tensor([0.0, 0.0, 0.0])
        root_tensor[obj_root_idx, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0])
        root_tensor[obj_root_idx, 7:13] = 0.0

        dof_values = torch.zeros(dof_count)
        if is_final_pose:
            for name in JOINT_NAMES:
                if name in qpos_data and name in dof_map:
                    dof_values[dof_map[name]] = float(qpos_data[name])
        else:
            if "thumb_cmc_roll" in dof_map: dof_values[dof_map["thumb_cmc_roll"]] = 0.5
            if "thumb_cmc_yaw" in dof_map: dof_values[dof_map["thumb_cmc_yaw"]] = 0.5
        
        dof_pos_tensor[0:dof_count] = dof_values

        gym.set_actor_root_state_tensor(sim, _root_tensor)
        gym.set_dof_state_tensor(sim, _dof_tensor)

        gym.step_graphics(sim)
        gym.draw_viewer(viewer, sim, True)
        gym.sync_frame_time(sim)

    gym.destroy_viewer(viewer)
    gym.destroy_sim(sim)

if __name__ == "__main__":
    main()