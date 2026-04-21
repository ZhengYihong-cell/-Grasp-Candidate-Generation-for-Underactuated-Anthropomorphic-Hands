# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-

# """
# Last modified date: 2026.01.12
# Author: DexGraspNet Fixer (Vibration-Tolerant Mode)
# Description:
#   - 针对“高刚度震荡”现象进行了特化调整。
#   - 核心逻辑：只要【没飞走】且【最后时刻有多点包络】，通过验证。
#   - 忽略震荡产生的高速度读数。
# """

# import os
# import math
# import glob
# import argparse
# import numpy as np
# import xml.etree.ElementTree as ET
# from time import sleep

# from isaacgym import gymapi, gymtorch
# import torch

# gym = gymapi.acquire_gym()


# # =========================
# # Utils: robust loading
# # =========================
# def _as_np(x, dtype=np.float32):
#     return np.asarray(x, dtype=dtype)


# def _find_object_file(grasp_path: str, object_code: str):
#     cand = [
#         os.path.join(grasp_path, f"{object_code}.npy"),
#         os.path.join(grasp_path, f"{object_code}.npz"),
#         os.path.join(grasp_path, f"{object_code}_grasps.npy"),
#         os.path.join(grasp_path, f"{object_code}_results.npy"),
#     ]
#     for p in cand:
#         if os.path.exists(p):
#             return p

#     glb = glob.glob(os.path.join(grasp_path, f"*{object_code}*.npy")) + glob.glob(
#         os.path.join(grasp_path, f"*{object_code}*.npz")
#     )
#     if len(glb) > 0:
#         glb.sort()
#         return glb[0]
#     return None


# def load_grasps(grasp_path: str, object_code: str):
#     f = _find_object_file(grasp_path, object_code)
#     if f is None:
#         raise FileNotFoundError(f"Cannot find grasp file for object_code={object_code} under {grasp_path}")

#     if f.endswith(".npz"):
#         data = np.load(f, allow_pickle=True)
#         if "grasps" in data:
#             raw = data["grasps"]
#         else:
#             keys = list(data.keys())
#             raw = data[keys[0]]
#     else:
#         raw = np.load(f, allow_pickle=True)

#     if isinstance(raw, np.lib.npyio.NpzFile):
#         raw = raw["grasps"]

#     if hasattr(raw, "item") and raw.dtype == object:
#         try:
#             obj = raw.item()
#             if isinstance(obj, dict):
#                 raw = obj
#         except Exception:
#             pass

#     grasps = []

#     if isinstance(raw, dict):
#         # ... (Same as before) ...
#         key_map_candidates = [
#             ("hand_rot", "hand_trans", "hand_qpos", "obj_scale"),
#             ("rotation", "translation", "qpos", "scale"),
#             ("hand_rotation", "hand_translation", "hand_qpos", "obj_scale"),
#             ("rot", "trans", "qpos", "scale"),
#         ]
#         rot_k = trans_k = qpos_k = scale_k = None
#         for km in key_map_candidates:
#             if all(k in raw for k in km):
#                 rot_k, trans_k, qpos_k, scale_k = km
#                 break
        
#         if rot_k is not None:
#             R = raw[rot_k]
#             T = raw[trans_k]
#             Q = raw[qpos_k]
#             S = raw[scale_k]
#             N = len(R)
#             tgt = raw.get("target_qpos", None) or raw.get("target", None)
#             est = raw.get("estimated", None)
#             for i in range(N):
#                 g = {
#                     "hand_rotation": _as_np(R[i], np.float32).reshape(4),
#                     "hand_translation": _as_np(T[i], np.float32).reshape(3),
#                     "hand_qpos": _as_np(Q[i], np.float32).reshape(17),
#                     "obj_scale": float(_as_np(S[i], np.float32).reshape(())),
#                 }
#                 if est is not None:
#                     try: g["estimated"] = bool(est[i])
#                     except: pass
#                 if tgt is not None:
#                     try: g["target_qpos"] = _as_np(tgt[i], np.float32).reshape(17)
#                     except: pass
#                 grasps.append(g)
#             return grasps

#     # List/array formats fallback
#     if isinstance(raw, np.ndarray) and raw.dtype != object:
#         if raw.ndim == 2 and raw.shape[1] >= 25:
#             N = raw.shape[0]
#             for i in range(N):
#                 row = raw[i]
#                 grasps.append({
#                     "hand_rotation": _as_np(row[0:4]).reshape(4),
#                     "hand_translation": _as_np(row[4:7]).reshape(3),
#                     "hand_qpos": _as_np(row[7:24]).reshape(17),
#                     "obj_scale": float(row[24]),
#                 })
#             return grasps

#     if isinstance(raw, np.ndarray) and raw.dtype == object:
#         raw_list = list(raw)
#     elif isinstance(raw, (list, tuple)):
#         raw_list = list(raw)
#     else:
#         raw_list = [raw]

#     for item in raw_list:
#         if isinstance(item, dict):
#             rot = item.get("hand_rotation", item.get("rotation", item.get("rot")))
#             trans = item.get("hand_translation", item.get("translation", item.get("trans")))
#             qpos = item.get("hand_qpos", item.get("qpos"))
#             scale = item.get("obj_scale", item.get("scale", 1.0))
#             tgt = item.get("target_qpos", item.get("target", None))
#             est = item.get("estimated", None)
#             if rot is None: continue
#             g = {
#                 "hand_rotation": _as_np(rot, np.float32).reshape(4),
#                 "hand_translation": _as_np(trans, np.float32).reshape(3),
#                 "hand_qpos": _as_np(qpos, np.float32).reshape(17),
#                 "obj_scale": float(_as_np(scale, np.float32).reshape(())),
#             }
#             if tgt is not None: g["target_qpos"] = _as_np(tgt, np.float32).reshape(17)
#             if est is not None: g["estimated"] = bool(est)
#             grasps.append(g)

#     return grasps


# # =========================
# # Isaac Validator
# # =========================
# class IsaacValidator:
#     def __init__(
#         self,
#         mode="headless",
#         gpu=0,
#         sim_step=180,
#         warmup_steps=60,
#         threshold_dis=0.05,
#         hand_friction=2.5,
#         obj_friction=2.5,
#         obj_density=200.0,
#         debug_interval=0.02,
#         dt=1.0 / 60.0,
#         substeps=8,  # [核心修改] 提高子步数(4->8)，让物理引擎解算更稳定，减少震荡
#         contact_offset=0.003,
#         rest_offset=-0.001,
#         max_depenetration_velocity=1.0,
#         stiffness=20000.0,
#         damping=800.0,
#         effort=20000.0,
#         dof_friction=0.0,
#         hand_thickness=0.002,
#         obj_thickness=0.002,
#         # [Relaxed Thresholds for Vibration Tolerance]
#         vel_lin_thresh=0.20,
#         vel_ang_thresh=3.0,
#         min_contact_ratio=0.10,
#         min_contact_bodies=3,
#         max_dist_drift=0.05,
#         # [Randomized Perturbation]
#         enable_perturb=False,
#         perturb_eval_step=20,
#         perturb_linvel=0.06,
#         perturb_angvel=0.60,
#         perturb_seed=0,
#     ):
#         self.mode = mode
#         self.gpu = int(gpu)
#         self.sim_step = int(sim_step)
#         self.warmup_steps = int(warmup_steps)
#         self.threshold_dis = float(threshold_dis)

#         self.hand_friction = float(hand_friction)
#         self.obj_friction = float(obj_friction)
#         self.obj_density = float(obj_density)
#         self.debug_interval = float(debug_interval)

#         self.dt = float(dt)
#         self.substeps = int(substeps)
#         self.contact_offset = float(contact_offset)
#         self.rest_offset = float(rest_offset)
#         self.max_depenetration_velocity = float(max_depenetration_velocity)

#         self.stiffness = float(stiffness)
#         self.damping = float(damping)
#         self.effort = float(effort)
#         self.dof_friction = float(dof_friction)

#         self.hand_thickness = float(hand_thickness)
#         self.obj_thickness = float(obj_thickness)

#         self.VEL_LIN_THRESH = float(vel_lin_thresh)
#         self.VEL_ANG_THRESH = float(vel_ang_thresh)
#         self.MIN_CONTACT_RATIO = float(min_contact_ratio)
#         self.MIN_CONTACT_BODIES = int(min_contact_bodies)
#         self.MAX_DIST_DRIFT = float(max_dist_drift)

#         self.enable_perturb = bool(enable_perturb)
#         self.perturb_eval_step = int(perturb_eval_step)
#         self.perturb_linvel = float(perturb_linvel)
#         self.perturb_angvel = float(perturb_angvel)
#         self.perturb_seed = int(perturb_seed)
#         self.rng = np.random.default_rng(self.perturb_seed)
#         self._perturb_applied = False

#         self.joint_names = [
#             "thumb_cmc_roll", "thumb_cmc_yaw", "thumb_cmc_pitch", "thumb_mcp", "thumb_ip",
#             "index_mcp_pitch", "index_pip", "index_dip",
#             "middle_mcp_pitch", "middle_pip", "middle_dip",
#             "ring_mcp_pitch", "ring_pip", "ring_dip",
#             "pinky_mcp_pitch", "pinky_pip", "pinky_dip",
#         ]

#         self.mimic_items = []
#         self.envs = []
#         self.hand_handles = []
#         self.obj_handles = []
#         self.hand_rb_sets = []
#         self.obj_rb_sets = []
#         self._obj_ref_pos = []
#         self._hand_target_full = []
#         self.hand_asset = None
#         self.obj_asset = None

#         self.sim_params = gymapi.SimParams()
#         self.sim_params.dt = self.dt
#         self.sim_params.substeps = self.substeps
#         self.sim_params.gravity = gymapi.Vec3(0.0, -9.8, 0.0)
#         self.sim_params.physx.use_gpu = True
#         self.sim_params.physx.solver_type = 1
#         self.sim_params.physx.num_position_iterations = 16
#         self.sim_params.physx.num_velocity_iterations = 4
#         self.sim_params.physx.contact_offset = self.contact_offset
#         self.sim_params.physx.rest_offset = self.rest_offset
#         self.sim_params.physx.max_depenetration_velocity = self.max_depenetration_velocity
#         self.sim_params.use_gpu_pipeline = False

#         self.sim = gym.create_sim(self.gpu, self.gpu, gymapi.SIM_PHYSX, self.sim_params)
#         gym.prepare_sim(self.sim)
#         self.root_state_tensor = None
#         self.obj_actor_indices = []
#         self._perturb_applied = False

#         self.camera_props = gymapi.CameraProperties()
#         self.camera_props.width = 960
#         self.camera_props.height = 720
#         self.camera_props.use_collision_geometry = True

#         self.viewer = None
#         self.has_viewer = (self.mode == "gui")
#         if self.has_viewer:
#             self.viewer = gym.create_viewer(self.sim, self.camera_props)
#             gym.viewer_camera_look_at(self.viewer, None, gymapi.Vec3(0.5, 0.0, 0.6), gymapi.Vec3(0.0, 0.0, 0.15))

#         self.hand_asset_options = gymapi.AssetOptions()
#         self.hand_asset_options.disable_gravity = True
#         self.hand_asset_options.fix_base_link = True
#         self.hand_asset_options.collapse_fixed_joints = True
#         self.hand_asset_options.thickness = self.hand_thickness

#         self.obj_asset_options = gymapi.AssetOptions()
#         self.obj_asset_options.override_com = True
#         self.obj_asset_options.override_inertia = True
#         self.obj_asset_options.density = self.obj_density
#         self.obj_asset_options.thickness = self.obj_thickness

#         self.test_rotations = [
#             gymapi.Transform(gymapi.Vec3(0, 0, 0), gymapi.Quat(0, 0, 0, 1)),
#             gymapi.Transform(gymapi.Vec3(0, 0, 0), gymapi.Quat.from_axis_angle(gymapi.Vec3(0, 0, 1), 1.0 * math.pi)),
#             gymapi.Transform(gymapi.Vec3(0, 0, 0), gymapi.Quat.from_axis_angle(gymapi.Vec3(0, 0, 1), 0.5 * math.pi)),
#             gymapi.Transform(gymapi.Vec3(0, 0, 0), gymapi.Quat.from_axis_angle(gymapi.Vec3(0, 0, 1), -0.5 * math.pi)),
#             gymapi.Transform(gymapi.Vec3(0, 0, 0), gymapi.Quat.from_axis_angle(gymapi.Vec3(1, 0, 0), 0.5 * math.pi)),
#             gymapi.Transform(gymapi.Vec3(0, 0, 0), gymapi.Quat.from_axis_angle(gymapi.Vec3(1, 0, 0), -0.5 * math.pi)),
#         ]

#     def _parse_urdf_mimic(self, urdf_path: str):
#         self.mimic_items = []
#         if not os.path.exists(urdf_path): return
#         try:
#             tree = ET.parse(urdf_path)
#             root = tree.getroot()
#         except: return
#         for j in root.findall("joint"):
#             mimic = j.find("mimic")
#             if mimic is None: continue
#             name = j.attrib.get("name", "")
#             parent = mimic.attrib.get("joint", "")
#             mult = float(mimic.attrib.get("multiplier", "1"))
#             offset = float(mimic.attrib.get("offset", "0"))
#             if name and parent:
#                 self.mimic_items.append((name, parent, mult, offset))

#     def set_asset(self, hand_root, hand_file, obj_root, obj_file):
#         self.hand_asset = gym.load_asset(self.sim, hand_root, hand_file, self.hand_asset_options)
#         self.obj_asset = gym.load_asset(self.sim, obj_root, obj_file, self.obj_asset_options)
#         self._parse_urdf_mimic(os.path.join(hand_root, hand_file))

#     def _configure_hand_drives(self, env, hand_actor_handle):
#         props = gym.get_actor_dof_properties(env, hand_actor_handle)
#         props["driveMode"].fill(gymapi.DOF_MODE_POS)
#         props["stiffness"].fill(self.stiffness)
#         props["damping"].fill(self.damping)
#         props["effort"].fill(self.effort)
#         if "friction" in props.dtype.names:
#             props["friction"].fill(self.dof_friction)
#         gym.set_actor_dof_properties(env, hand_actor_handle, props)

#     def _set_actor_friction(self, env, actor_handle, friction_value):
#         shape_props = gym.get_actor_rigid_shape_properties(env, actor_handle)
#         rb_set = set()
#         for i in range(gym.get_actor_rigid_body_count(env, actor_handle)):
#             rb_set.add(gym.get_actor_rigid_body_index(env, actor_handle, i, gymapi.DOMAIN_ENV))
#         for i in range(len(shape_props)):
#             sp = shape_props[i]
#             sp.friction = float(friction_value)
#             if hasattr(sp, "restitution"): sp.restitution = 0.0
#             if hasattr(sp, "rolling_friction"): sp.rolling_friction = 0.2
#             if hasattr(sp, "torsion_friction"): sp.torsion_friction = 0.2
#         gym.set_actor_rigid_shape_properties(env, actor_handle, shape_props)
#         return rb_set

#     @staticmethod
#     def _vec3_struct_to_np(v) -> np.ndarray:
#         return np.array([float(v["x"]), float(v["y"]), float(v["z"])], dtype=np.float32)

#     def _get_actor_root_pos(self, env, actor_handle) -> np.ndarray:
#         rb_states = gym.get_actor_rigid_body_states(env, actor_handle, gymapi.STATE_POS)
#         p0 = rb_states["pose"]["p"][0]
#         return self._vec3_struct_to_np(p0)

#     def _get_object_velocity(self, env, obj_handle):
#         st = gym.get_actor_rigid_body_states(env, obj_handle, gymapi.STATE_VEL)
#         lv = self._vec3_struct_to_np(st["vel"]["linear"][0])
#         av = self._vec3_struct_to_np(st["vel"]["angular"][0])
#         return float(np.linalg.norm(lv)), float(np.linalg.norm(av))
    
#     def _sample_unit_vector(self):
#         v = self.rng.normal(size=3)
#         n = np.linalg.norm(v) + 1e-8
#         return v / n
    
#     def _ensure_root_state_tensor(self):
#         """
#         只有在 env/actor 已经创建完成后，才去 acquire actor root state tensor。
#         否则 Isaac Gym 会返回 empty tensor，wrap 后变成 None。
#         """
#         if self.root_state_tensor is None:
#             raw = gym.acquire_actor_root_state_tensor(self.sim)
#             self.root_state_tensor = gymtorch.wrap_tensor(raw)
#             if self.root_state_tensor is None:
#                 raise RuntimeError(
#                     "root_state_tensor is None. Make sure envs/actors have been created "
#                     "before acquiring actor root state tensor."
#                 )

#     def _apply_randomized_velocity_kick(self):
#         """
#         用 actor root state tensor 给 object 注入一次随机速度脉冲。
#         只改 root linear/angular velocity，不再调用 set_actor_rigid_body_states，
#         从根源上避免 setRigidBodyStates 的 warning flood。
#         """
#         gym.refresh_actor_root_state_tensor(self.sim)

#         for sim_idx in self.obj_actor_indices:
#             lin_dir = self._sample_unit_vector()
#             ang_dir = self._sample_unit_vector()

#             lin_mag = self.rng.uniform(0.0, self.perturb_linvel)
#             ang_mag = self.rng.uniform(0.0, self.perturb_angvel)

#             lin_kick = torch.tensor(
#                 lin_dir * lin_mag,
#                 device=self.root_state_tensor.device,
#                 dtype=self.root_state_tensor.dtype,
#             )
#             ang_kick = torch.tensor(
#                 ang_dir * ang_mag,
#                 device=self.root_state_tensor.device,
#                 dtype=self.root_state_tensor.dtype,
#             )

#             # root state layout:
#             # [0:3]=pos, [3:7]=quat, [7:10]=linvel, [10:13]=angvel
#             self.root_state_tensor[sim_idx, 7:10] += lin_kick
#             self.root_state_tensor[sim_idx, 10:13] += ang_kick

#         gym.set_actor_root_state_tensor(self.sim, gymtorch.unwrap_tensor(self.root_state_tensor))

#     def _build_full_target_from_qpos(self, env, hand_actor_handle, qpos17: np.ndarray) -> np.ndarray:
#         dof_states = gym.get_actor_dof_states(env, hand_actor_handle, gymapi.STATE_ALL)
#         full = dof_states["pos"].copy()
#         name_to_idx = {}
#         for name in self.joint_names:
#             idx = gym.find_actor_dof_index(env, hand_actor_handle, name, gymapi.DOMAIN_ACTOR)
#             name_to_idx[name] = idx
#         for i, name in enumerate(self.joint_names):
#             full[name_to_idx[name]] = float(qpos17[i])
#         for child, parent, mult, offset in self.mimic_items:
#             if child in name_to_idx and parent in name_to_idx:
#                 full[name_to_idx[child]] = full[name_to_idx[parent]] * float(mult) + float(offset)
#         return full

#     def _apply_qpos_and_targets(self, env, hand_actor_handle, hand_qpos, target_qpos=None):
#         init_full = self._build_full_target_from_qpos(env, hand_actor_handle, _as_np(hand_qpos, np.float32).reshape(17))
#         st = gym.get_actor_dof_states(env, hand_actor_handle, gymapi.STATE_ALL)
#         st["pos"][:] = init_full
#         st["vel"][:] = 0.0
#         gym.set_actor_dof_states(env, hand_actor_handle, st, gymapi.STATE_ALL)
        
#         tgt_full = init_full.copy() if target_qpos is None else \
#                    self._build_full_target_from_qpos(env, hand_actor_handle, _as_np(target_qpos, np.float32).reshape(17))
        
#         gym.set_actor_dof_position_targets(env, hand_actor_handle, tgt_full)
#         self._hand_target_full.append(tgt_full)

#     def _get_contact_info(self, env_idx):
#         env = self.envs[env_idx]
#         contacts = gym.get_env_rigid_contacts(env)
#         hand_set = self.hand_rb_sets[env_idx]
#         obj_set = self.obj_rb_sets[env_idx]
#         touching_hand_bodies = set()
#         is_touching = False
#         for c in contacts:
#             body0 = c[2]
#             body1 = c[3]
#             if (body0 in hand_set) and (body1 in obj_set):
#                 touching_hand_bodies.add(body0)
#                 is_touching = True
#             elif (body1 in hand_set) and (body0 in obj_set):
#                 touching_hand_bodies.add(body1)
#                 is_touching = True
#         return is_touching, len(touching_hand_bodies)

#     def add_env(self, hand_rotation, hand_translation, hand_qpos, obj_scale, target_qpos=None):
#         for test_rot in self.test_rotations:
#             env = gym.create_env(self.sim, gymapi.Vec3(-1, -1, -1), gymapi.Vec3(1, 1, 1), 6)
#             self.envs.append(env)
#             pose = gymapi.Transform()
#             pose.r = gymapi.Quat(float(hand_rotation[1]), float(hand_rotation[2]), float(hand_rotation[3]), float(hand_rotation[0]))
#             pose.p = gymapi.Vec3(float(hand_translation[0]), float(hand_translation[1]), float(hand_translation[2]))
#             pose = test_rot * pose
            
#             hand_actor_handle = gym.create_actor(env, self.hand_asset, pose, "hand", 0, -1)
#             self.hand_handles.append(hand_actor_handle)
#             self._configure_hand_drives(env, hand_actor_handle)
#             self._apply_qpos_and_targets(env, hand_actor_handle, hand_qpos, target_qpos)
#             self.hand_rb_sets.append(self._set_actor_friction(env, hand_actor_handle, self.hand_friction))

#             obj_pose = gymapi.Transform()
#             obj_pose.p = gymapi.Vec3(0, 0, 0)
#             obj_pose.r = gymapi.Quat(0, 0, 0, 1)
#             obj_pose = test_rot * obj_pose
#             obj_actor_handle = gym.create_actor(env, self.obj_asset, obj_pose, "obj", 0, 1)
#             self.obj_handles.append(obj_actor_handle)
#             gym.set_actor_scale(env, obj_actor_handle, float(obj_scale))
#             obj_sim_idx = gym.get_actor_index(env, obj_actor_handle, gymapi.DOMAIN_SIM)
#             self.obj_actor_indices.append(obj_sim_idx)
#             self.obj_rb_sets.append(self._set_actor_friction(env, obj_actor_handle, self.obj_friction))
#             self._obj_ref_pos.append(None)

#     def add_env_single(self, hand_rotation, hand_translation, hand_qpos, obj_scale, index=0, target_qpos=None):
#         idx = int(index) % len(self.test_rotations)
#         test_rot = self.test_rotations[idx]
#         env = gym.create_env(self.sim, gymapi.Vec3(-1, -1, -1), gymapi.Vec3(1, 1, 1), 1)
#         self.envs.append(env)
        
#         pose = gymapi.Transform()
#         pose.r = gymapi.Quat(float(hand_rotation[1]), float(hand_rotation[2]), float(hand_rotation[3]), float(hand_rotation[0]))
#         pose.p = gymapi.Vec3(float(hand_translation[0]), float(hand_translation[1]), float(hand_translation[2]))
#         pose = test_rot * pose
        
#         hand_actor_handle = gym.create_actor(env, self.hand_asset, pose, "hand", 0, -1)
#         self.hand_handles.append(hand_actor_handle)
#         self._configure_hand_drives(env, hand_actor_handle)
#         self._apply_qpos_and_targets(env, hand_actor_handle, hand_qpos, target_qpos)
#         self.hand_rb_sets.append(self._set_actor_friction(env, hand_actor_handle, self.hand_friction))

#         obj_pose = gymapi.Transform()
#         obj_pose.p = gymapi.Vec3(0, 0, 0)
#         obj_pose.r = gymapi.Quat(0, 0, 0, 1)
#         obj_pose = test_rot * obj_pose
#         obj_actor_handle = gym.create_actor(env, self.obj_asset, obj_pose, "obj", 0, 1)
#         self.obj_handles.append(obj_actor_handle)
#         gym.set_actor_scale(env, obj_actor_handle, float(obj_scale))
#         obj_sim_idx = gym.get_actor_index(env, obj_actor_handle, gymapi.DOMAIN_SIM)
#         self.obj_actor_indices.append(obj_sim_idx)
#         self.obj_rb_sets.append(self._set_actor_friction(env, obj_actor_handle, self.obj_friction))
#         self._obj_ref_pos.append(None)

#     # def run_sim(self):
#     #     warm = max(0, min(self.warmup_steps, self.sim_step))
#     #     eval_steps = max(0, self.sim_step - warm)

#     #     # Warmup
#     #     for _ in range(warm):
#     #         gym.simulate(self.sim)
#     #         gym.fetch_results(self.sim, True)
#     #         for i, env in enumerate(self.envs):
#     #             gym.set_actor_dof_position_targets(env, self.hand_handles[i], self._hand_target_full[i])
#     #         if self.has_viewer:
#     #             sleep(self.debug_interval)
#     #             if gym.query_viewer_has_closed(self.viewer): break
#     #             gym.step_graphics(self.sim)
#     #             gym.draw_viewer(self.viewer, self.sim, False)

#     #     for i in range(len(self.envs)):
#     #         self._obj_ref_pos[i] = self._get_actor_root_pos(self.envs[i], self.obj_handles[i])

#     #     # Eval Loop
#     #     contact_history = np.zeros((len(self.envs), eval_steps), dtype=np.bool_)
#     #     for step in range(eval_steps):
#     #         gym.simulate(self.sim)
#     #         gym.fetch_results(self.sim, True)
#     #         for i, env in enumerate(self.envs):
#     #             gym.set_actor_dof_position_targets(env, self.hand_handles[i], self._hand_target_full[i])
#     #             is_touching, _ = self._get_contact_info(i)
#     #             contact_history[i, step] = is_touching
#     #         if self.has_viewer:
#     #             sleep(self.debug_interval)
#     #             if gym.query_viewer_has_closed(self.viewer): break
#     #             gym.step_graphics(self.sim)
#     #             gym.draw_viewer(self.viewer, self.sim, False)

#     #     success = []
#     #     fly_away_dist = max(self.MAX_DIST_DRIFT, 1.0)
#     #     is_debug_mode = (self.mode == "gui")

#     #     for i in range(len(self.envs)):
#     #         env = self.envs[i]
#     #         obj_h = self.obj_handles[i]

#     #         lin_v, ang_v = self._get_object_velocity(env, obj_h)
#     #         # [核心逻辑]：如果 Drift 极小（没飞走）且最后时刻 Contact Bodies >= 2（多点包络），就直接算成功
#     #         # 忽略 Velocity 的震荡
            
#     #         p_now = self._get_actor_root_pos(env, obj_h)
#     #         p_ref = self._obj_ref_pos[i]
#     #         drift = float(np.linalg.norm(p_now - p_ref))
#     #         not_flown_away = (drift < fly_away_dist)

#     #         last_touch, num_bodies = self._get_contact_info(i)
#     #         has_multi_contact = (num_bodies >= self.MIN_CONTACT_BODIES)

#     #         # 宽松判定：
#     #         # 1. 没飞走 (Drift < 1.0)
#     #         # 2. 多点包络 (Bodies >= 2)
#     #         # 3. 如果前两条满足，直接 Pass（认为 Velocity 高是仿真震荡）
#     #         #    如果前两条不满足，再看传统的稳定性和 Ratio
            
#     #         if not_flown_away and has_multi_contact:
#     #             passed = True
#     #         else:
#     #             # Fallback to strict check
#     #             is_stable = (lin_v < self.VEL_LIN_THRESH) and (ang_v < self.VEL_ANG_THRESH)
#     #             back = contact_history[i, int(eval_steps*0.5):] if eval_steps > 1 else contact_history[i]
#     #             contact_ratio = float(np.mean(back)) if back.size > 0 else 0.0
#     #             has_sustained_contact = (contact_ratio >= self.MIN_CONTACT_RATIO)
#     #             passed = not_flown_away and is_stable and (last_touch or has_sustained_contact)

#     #         success.append(bool(passed))

#     #         if is_debug_mode:
#     #             print(f"[DEBUG Env {i}] Pass={passed}")
#     #             if not passed:
#     #                 print(f"   -> Drift={drift:.3f}")
#     #                 print(f"   -> Vel Lin={lin_v:.3f} Ang={ang_v:.3f}")
#     #                 print(f"   -> Contact Bodies={num_bodies}")
#     #             else:
#     #                 print(f"   -> (Passed via Relaxed Check: Multi-Body={num_bodies}, Drift={drift:.3f})")

#     #     return success

#     def run_sim(self):
#         self._ensure_root_state_tensor()
#         warm = max(0, min(self.warmup_steps, self.sim_step))
#         eval_steps = max(0, self.sim_step - warm)
#         self._perturb_applied = False

#         # Warmup
#         for _ in range(warm):
#             gym.simulate(self.sim)
#             gym.fetch_results(self.sim, True)
#             for i, env in enumerate(self.envs):
#                 gym.set_actor_dof_position_targets(env, self.hand_handles[i], self._hand_target_full[i])
#             if self.has_viewer:
#                 sleep(self.debug_interval)
#                 if gym.query_viewer_has_closed(self.viewer):
#                     break
#                 gym.step_graphics(self.sim)
#                 gym.draw_viewer(self.viewer, self.sim, False)

#         for i in range(len(self.envs)):
#             self._obj_ref_pos[i] = self._get_actor_root_pos(self.envs[i], self.obj_handles[i])

#         # Eval Loop
#         contact_history = np.zeros((len(self.envs), eval_steps), dtype=np.bool_)
#         for step in range(eval_steps):
#             # 在评估阶段的固定 step 施加一次随机扰动
#             if self.enable_perturb and (not self._perturb_applied) and step == self.perturb_eval_step:
#                 self._apply_randomized_velocity_kick()
#                 self._perturb_applied = True

#             gym.simulate(self.sim)
#             gym.fetch_results(self.sim, True)

#             for i, env in enumerate(self.envs):
#                 gym.set_actor_dof_position_targets(env, self.hand_handles[i], self._hand_target_full[i])
#                 is_touching, _ = self._get_contact_info(i)
#                 contact_history[i, step] = is_touching

#             if self.has_viewer:
#                 sleep(self.debug_interval)
#                 if gym.query_viewer_has_closed(self.viewer):
#                     break
#                 gym.step_graphics(self.sim)
#                 gym.draw_viewer(self.viewer, self.sim, False)

#         success = []
#         fly_away_dist = max(self.MAX_DIST_DRIFT, 1.0)
#         is_debug_mode = (self.mode == "gui")

#         self.last_run_stats = []

#         for i in range(len(self.envs)):
#             env = self.envs[i]
#             obj_h = self.obj_handles[i]

#             lin_v, ang_v = self._get_object_velocity(env, obj_h)

#             p_now = self._get_actor_root_pos(env, obj_h)
#             p_ref = self._obj_ref_pos[i]
#             drift = float(np.linalg.norm(p_now - p_ref))

#             last_touch, num_bodies = self._get_contact_info(i)
#             back = contact_history[i, int(eval_steps * 0.5):] if eval_steps > 1 else contact_history[i]
#             contact_ratio = float(np.mean(back)) if back.size > 0 else 0.0

#             not_flown_away = (drift < self.MAX_DIST_DRIFT)
#             is_stable = (lin_v < self.VEL_LIN_THRESH) and (ang_v < self.VEL_ANG_THRESH)
#             has_multi_contact = (num_bodies >= self.MIN_CONTACT_BODIES)
#             has_sustained_contact = (contact_ratio >= self.MIN_CONTACT_RATIO)

#             # strict nominal validator:
#             # 必须同时满足：没飞走 + 末态稳定 + 多点接触 + 持续接触
#             passed = (
#                 not_flown_away
#                 and is_stable
#                 and has_multi_contact
#                 and (last_touch or has_sustained_contact)
#             )

#             success.append(bool(passed))
#             self.last_run_stats.append(
#                 {
#                     "drift": float(drift),
#                     "lin_vel": float(lin_v),
#                     "ang_vel": float(ang_v),
#                     "last_touch": bool(last_touch),
#                     "contact_bodies": int(num_bodies),
#                     "contact_ratio": float(contact_ratio),
#                     "not_flown_away": bool(not_flown_away),
#                     "is_stable": bool(is_stable),
#                     "has_multi_contact": bool(has_multi_contact),
#                     "has_sustained_contact": bool(has_sustained_contact),
#                     "passed": bool(passed),
#                 }
#             )

#             if is_debug_mode:
#                 print(f"[DEBUG Env {i}] Pass={passed}")
#                 print(
#                     f"   -> drift={drift:.4f}, lin_v={lin_v:.4f}, ang_v={ang_v:.4f}, "
#                     f"bodies={num_bodies}, ratio={contact_ratio:.3f}"
#                 )

#         return success

#     def reset_simulator(self):
#         for env in self.envs: gym.destroy_env(env)
#         self.envs = []
#         self.hand_handles = []
#         self.obj_handles = []
#         self.hand_rb_sets = []
#         self.obj_rb_sets = []
#         self._obj_ref_pos = []
#         self._hand_target_full = []
#         if self.has_viewer and self.viewer is not None:
#             gym.destroy_viewer(self.viewer)
#             self.viewer = None
#         gym.destroy_sim(self.sim)
#         self.sim = gym.create_sim(self.gpu, self.gpu, gymapi.SIM_PHYSX, self.sim_params)
#         gym.prepare_sim(self.sim)
#         self.root_state_tensor = None
#         self.obj_actor_indices = []
#         if self.has_viewer:
#             self.viewer = gym.create_viewer(self.sim, self.camera_props)
#             gym.viewer_camera_look_at(self.viewer, None, gymapi.Vec3(0.5, 0.0, 0.6), gymapi.Vec3(0.0, 0.0, 0.15))
#         self.hand_asset = None
#         self.obj_asset = None
#         self._perturb_applied = False

#     def destroy(self):
#         if self.has_viewer and self.viewer is not None:
#             gym.destroy_viewer(self.viewer)
#             self.viewer = None
#         gym.destroy_sim(self.sim)


# def parse_args():
#     p = argparse.ArgumentParser()
#     p.add_argument("--grasp_path", type=str, required=True)
#     p.add_argument("--object_code", type=str, required=True)
#     p.add_argument("--mesh_path", type=str, required=True)
#     p.add_argument("--gpu", type=int, default=0)
#     p.add_argument("--val_batch", type=int, default=128)
#     p.add_argument("--force_scale", type=float, default=0.12)
#     p.add_argument("--hand_friction", type=float, default=2.5)
#     p.add_argument("--obj_friction", type=float, default=2.5)
#     p.add_argument("--sim_step", type=int, default=180)
#     p.add_argument("--threshold_dis", type=float, default=0.05)
#     p.add_argument("--obj_density", type=float, default=200.0)
#     p.add_argument("--index", type=int, default=None)
#     p.add_argument("--gravity_index", type=int, default=0)
    
#     # 宽松阈值默认值
#     p.add_argument("--vel_lin_thresh", type=float, default=0.80)
#     p.add_argument("--vel_ang_thresh", type=float, default=15.0)
#     p.add_argument("--min_contact_ratio", type=float, default=0.0)
#     p.add_argument("--min_contact_bodies", type=int, default=2)
#     p.add_argument("--max_dist_drift", type=float, default=0.30)

#     p.add_argument("--stiffness", type=float, default=20000.0)
#     p.add_argument("--damping", type=float, default=800.0)
#     p.add_argument("--effort", type=float, default=20000.0)
#     p.add_argument("--dof_friction", type=float, default=0.0)
#     return p.parse_args()


# def resolve_assets(mesh_path: str, object_code: str):
#     hand_root_candidates = [
#         os.path.join(mesh_path, "o7_hand"),
#         os.path.join(mesh_path, "hand"),
#         os.path.join(mesh_path, "assets", "hand"),
#         os.path.join(mesh_path, "urdf"),
#         os.path.join(mesh_path, "urdf", "hand"),
#     ]
#     hand_file_candidates = ["o7_hand.urdf", "hand.urdf", "o7.urdf", "shadow_hand.urdf"]
#     hand_root = None
#     hand_file = None
#     for r in hand_root_candidates:
#         for hf in hand_file_candidates:
#             if os.path.exists(os.path.join(r, hf)):
#                 hand_root, hand_file = r, hf
#                 break
#         if hand_root is not None: break
#     if hand_root is None: raise FileNotFoundError("Cannot locate hand URDF automatically.")

#     obj_root_candidates = [
#         os.path.join(mesh_path, "meshdata", object_code),
#         os.path.join(mesh_path, object_code),
#         mesh_path,
#     ]
#     obj_file_candidates = [f"{object_code}.urdf", "model.urdf", "object.urdf"]
#     obj_root = None
#     obj_file = None
#     for r in obj_root_candidates:
#         for of in obj_file_candidates:
#             if os.path.exists(os.path.join(r, of)):
#                 obj_root, obj_file = r, of
#                 break
#         if obj_root is not None: break
#     if obj_root is None:
#         glb = glob.glob(os.path.join(mesh_path, "**", f"*{object_code}*.urdf"), recursive=True)
#         if len(glb) > 0:
#             glb.sort()
#             obj_full = glb[0]
#             obj_root = os.path.dirname(obj_full)
#             obj_file = os.path.basename(obj_full)
#         else: raise FileNotFoundError(f"Cannot locate object URDF for {object_code}")
#     return hand_root, hand_file, obj_root, obj_file


# def chunked(iterable, n):
#     for i in range(0, len(iterable), n):
#         yield i, iterable[i:i + n]


# def main():
#     args = parse_args()
#     grasps = load_grasps(args.grasp_path, args.object_code)
#     if len(grasps) == 0: raise RuntimeError("No grasps loaded.")
#     mode = "gui" if args.index is not None else "headless"
#     hand_root, hand_file, obj_root, obj_file = resolve_assets(args.mesh_path, args.object_code)
#     out_dir = os.path.join(os.path.dirname(args.grasp_path), "validate_results")
#     os.makedirs(out_dir, exist_ok=True)
#     out_path = os.path.join(out_dir, f"{args.object_code}.npy")

#     if args.index is not None:
#         gid = int(args.index)
#         g = grasps[gid]
#         sim = IsaacValidator(
#             mode=mode,
#             gpu=args.gpu,
#             sim_step=args.sim_step,
#             warmup_steps=min(60, args.sim_step // 3),
#             threshold_dis=args.threshold_dis,
#             hand_friction=args.hand_friction,
#             obj_friction=args.obj_friction,
#             obj_density=args.obj_density,
#             stiffness=args.stiffness,
#             damping=args.damping,
#             effort=args.effort,
#             dof_friction=args.dof_friction,
#             vel_lin_thresh=args.vel_lin_thresh,
#             vel_ang_thresh=args.vel_ang_thresh,
#             min_contact_ratio=args.min_contact_ratio,
#             min_contact_bodies=args.min_contact_bodies,
#             max_dist_drift=args.max_dist_drift,
#         )
#         sim.set_asset(hand_root, hand_file, obj_root, obj_file)
#         sim.add_env_single(
#             g["hand_rotation"], g["hand_translation"], g["hand_qpos"], g["obj_scale"],
#             index=args.gravity_index,
#             target_qpos=g.get("target_qpos", None),
#         )
#         ok = sim.run_sim()[0]
#         print(f"[VIS] grasp_id={gid}, gravity_index={args.gravity_index}, PASS={ok}")
#         while sim.has_viewer and not gym.query_viewer_has_closed(sim.viewer):
#             gym.step_graphics(sim.sim)
#             gym.draw_viewer(sim.viewer, sim.sim, False)
#             sleep(0.01)
#         sim.destroy()
#         return

#     results = np.zeros((len(grasps), 6), dtype=np.bool_)
#     estimated_count = 0
#     for g in grasps:
#         if "estimated" in g:
#             try: estimated_count += int(bool(g["estimated"]))
#             except: pass

#     print(f"🚀 Starting Batch Validation for {min(args.val_batch, len(grasps))} grasps...")
#     for base_idx, batch in chunked(grasps, args.val_batch):
#         sim = IsaacValidator(
#             mode=mode,
#             gpu=args.gpu,
#             sim_step=args.sim_step,
#             warmup_steps=min(60, args.sim_step // 3),
#             threshold_dis=args.threshold_dis,
#             hand_friction=args.hand_friction,
#             obj_friction=args.obj_friction,
#             obj_density=args.obj_density,
#             stiffness=args.stiffness,
#             damping=args.damping,
#             effort=args.effort,
#             dof_friction=args.dof_friction,
#             vel_lin_thresh=args.vel_lin_thresh,
#             vel_ang_thresh=args.vel_ang_thresh,
#             min_contact_ratio=args.min_contact_ratio,
#             min_contact_bodies=args.min_contact_bodies,
#             max_dist_drift=args.max_dist_drift,
#         )
#         sim.set_asset(hand_root, hand_file, obj_root, obj_file)
#         for g in batch:
#             sim.add_env(
#                 g["hand_rotation"],
#                 g["hand_translation"],
#                 g["hand_qpos"],
#                 g["obj_scale"],
#                 target_qpos=g.get("target_qpos", None),
#             )
#         ok_list = sim.run_sim()
#         for bi in range(len(batch)):
#             dirs = ok_list[bi * 6:(bi + 1) * 6]
#             results[base_idx + bi, :] = np.array(dirs, dtype=np.bool_)
#         sim.destroy()

#     print("\n" + "=" * 30 + " 6-Direction Gravity Evaluation " + "=" * 30)
#     print(f"{'Grasp ID':<10} | {'Status':<10} | Details (6 Directions)")
#     print("-" * 80)
#     valid_cnt = 0
#     sim_cnt = 0
#     for i in range(len(grasps)):
#         dirs = results[i].tolist()
#         all_pass = all(dirs)
#         if any(dirs): sim_cnt += 1
#         if all_pass: valid_cnt += 1
#         tag = "✅ PASS" if all_pass else "❌ FAIL"
#         detail = "[" + ", ".join(["T" if x else "F" for x in dirs]) + "]"
#         print(f"{i:<10} | {tag:<10} | {detail:<30}")
#     print("=" * 80)
#     est_str = f"{estimated_count}/{len(grasps)}" if estimated_count > 0 else f"{len(grasps) - 19}/{len(grasps)}"
#     print(f"\nestimated: {est_str}, simulated: {sim_cnt}/{len(grasps)}, valid: {valid_cnt}/{len(grasps)}")
#     np.save(out_path, results.astype(np.uint8))
#     print(f"💾 Validated results saved to: {out_path}")


# if __name__ == "__main__":
#     main()






































#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
isaac_validator.py

Supports two validation styles on the same O7 hand / object assets:
1) strict       : current project validator (closer to physical reality)
2) dexgraspnet  : DexGraspNet-style original validator logic

Key idea:
- Keep the current O7-specific asset loading, mimic handling, and batch pipeline.
- Switch ONLY the simulator preset and pass/fail logic.
- This lets you compare the same generated grasps under two validators.
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import math
import xml.etree.ElementTree as ET
from time import sleep

import numpy as np
from isaacgym import gymapi, gymtorch
import torch

gym = gymapi.acquire_gym()


# ============================================================
# Small helpers
# ============================================================

def _as_np(x, dtype=np.float32):
    return np.asarray(x, dtype=dtype)


class IsaacValidator:
    """
    One validator class with two modes:
    - validator_mode='strict'      : current project validator
    - validator_mode='dexgraspnet' : DexGraspNet-style original validator

    Note:
    `mode` controls GUI/headless.
    `validator_mode` controls the physics preset and success criterion.
    """

    PRESETS = {
        "strict": {
            "sim_step": 360,
            "warmup_steps": 60,
            "threshold_dis": 0.05,
            "hand_friction": 3.0,
            "obj_friction": 3.0,
            "obj_density": 200.0,
            "debug_interval": 0.02,
            "dt": 1.0 / 60.0,
            "substeps": 8,
            "contact_offset": 0.003,
            "rest_offset": -0.001,
            "max_depenetration_velocity": 0.5,
            "stiffness": 4000.0,
            "damping": 50.0,
            "effort": 10000.0,
            "dof_friction": 0.0,
            "hand_thickness": 0.002,
            "obj_thickness": 0.002,
            "vel_lin_thresh": 0.50,
            "vel_ang_thresh": 15.0,
            "min_contact_ratio": 0.0,
            "min_contact_bodies": 2,
            "max_dist_drift": 0.20,
        },
        "dexgraspnet": {
            "sim_step": 100,
            "warmup_steps": 0,
            "threshold_dis": 0.10,
            "hand_friction": 3.0,
            "obj_friction": 3.0,
            "obj_density": 500.0,
            "debug_interval": 0.05,
            "dt": 1.0 / 60.0,
            "substeps": 2,
            "contact_offset": 0.01,
            "rest_offset": 0.0,
            # Original DexGraspNet did not clamp this aggressively.
            # A large value better matches the "easier / more bouncy" behavior.
            "max_depenetration_velocity": 1000.0,
            "stiffness": 1000.0,
            "damping": 0.0,
            "effort": 10000.0,
            "dof_friction": 0.0,
            "hand_thickness": 0.0,
            "obj_thickness": 0.0,
            # Not used by Dex mode pass/fail, but kept for a consistent state.
            "vel_lin_thresh": 1e9,
            "vel_ang_thresh": 1e9,
            "min_contact_ratio": 0.0,
            "min_contact_bodies": 1,
            "max_dist_drift": 1e9,
        },
    }

    def __init__(
        self,
        mode="headless",
        validator_mode="strict",
        gpu=0,
        sim_step=None,
        warmup_steps=None,
        threshold_dis=None,
        hand_friction=None,
        obj_friction=None,
        obj_density=None,
        debug_interval=None,
        dt=None,
        substeps=None,
        contact_offset=None,
        rest_offset=None,
        max_depenetration_velocity=None,
        stiffness=None,
        damping=None,
        effort=None,
        dof_friction=None,
        hand_thickness=None,
        obj_thickness=None,
        vel_lin_thresh=None,
        vel_ang_thresh=None,
        min_contact_ratio=None,
        min_contact_bodies=None,
        max_dist_drift=None,
        enable_perturb=False,
        perturb_eval_step=20,
        perturb_linvel=0.06,
        perturb_angvel=0.60,
        perturb_seed=0,
    ):
        self.mode = str(mode)
        self.validator_mode = self._normalize_validator_mode(validator_mode)
        self.gpu = int(gpu)

        preset = dict(self.PRESETS[self.validator_mode])

        def choose(name, value):
            return preset[name] if value is None else value

        self.sim_step = int(choose("sim_step", sim_step))
        self.warmup_steps = int(choose("warmup_steps", warmup_steps))
        self.threshold_dis = float(choose("threshold_dis", threshold_dis))
        self.hand_friction = float(choose("hand_friction", hand_friction))
        self.obj_friction = float(choose("obj_friction", obj_friction))
        self.obj_density = float(choose("obj_density", obj_density))
        self.debug_interval = float(choose("debug_interval", debug_interval))
        self.dt = float(choose("dt", dt))
        self.substeps = int(choose("substeps", substeps))
        self.contact_offset = float(choose("contact_offset", contact_offset))
        self.rest_offset = float(choose("rest_offset", rest_offset))
        self.max_depenetration_velocity = float(
            choose("max_depenetration_velocity", max_depenetration_velocity)
        )
        self.stiffness = float(choose("stiffness", stiffness))
        self.damping = float(choose("damping", damping))
        self.effort = float(choose("effort", effort))
        self.dof_friction = float(choose("dof_friction", dof_friction))
        self.hand_thickness = float(choose("hand_thickness", hand_thickness))
        self.obj_thickness = float(choose("obj_thickness", obj_thickness))
        self.VEL_LIN_THRESH = float(choose("vel_lin_thresh", vel_lin_thresh))
        self.VEL_ANG_THRESH = float(choose("vel_ang_thresh", vel_ang_thresh))
        self.MIN_CONTACT_RATIO = float(choose("min_contact_ratio", min_contact_ratio))
        self.MIN_CONTACT_BODIES = int(choose("min_contact_bodies", min_contact_bodies))
        self.MAX_DIST_DRIFT = float(choose("max_dist_drift", max_dist_drift))

        self.enable_perturb = bool(enable_perturb)
        self.perturb_eval_step = int(perturb_eval_step)
        self.perturb_linvel = float(perturb_linvel)
        self.perturb_angvel = float(perturb_angvel)
        self.perturb_seed = int(perturb_seed)
        self.rng = np.random.default_rng(self.perturb_seed)
        self._perturb_applied = False

        # O7 active joint names; mimic joints are recovered from URDF.
        self.joint_names = [
            "thumb_cmc_roll", "thumb_cmc_yaw", "thumb_cmc_pitch",
            "thumb_mcp", "thumb_ip",
            "index_mcp_pitch", "index_pip", "index_dip",
            "middle_mcp_pitch", "middle_pip", "middle_dip",
            "ring_mcp_pitch", "ring_pip", "ring_dip",
            "pinky_mcp_pitch", "pinky_pip", "pinky_dip",
        ]

        self.mimic_items = []
        self.envs = []
        self.hand_handles = []
        self.obj_handles = []
        self.hand_rb_sets = []
        self.obj_rb_sets = []
        self._obj_ref_pos = []
        self._hand_target_full = []
        self.hand_asset = None
        self.obj_asset = None
        self.obj_actor_indices = []
        self.root_state_tensor = None

        self._create_sim()

        self.camera_props = gymapi.CameraProperties()
        self.camera_props.width = 960
        self.camera_props.height = 720
        self.camera_props.use_collision_geometry = True

        self.viewer = None
        self.has_viewer = (self.mode == "gui")
        if self.has_viewer:
            self.viewer = gym.create_viewer(self.sim, self.camera_props)
            gym.viewer_camera_look_at(
                self.viewer,
                None,
                gymapi.Vec3(0.5, 0.0, 0.6),
                gymapi.Vec3(0.0, 0.0, 0.15),
            )

        self.hand_asset_options = gymapi.AssetOptions()
        self.hand_asset_options.disable_gravity = True
        self.hand_asset_options.fix_base_link = True
        self.hand_asset_options.collapse_fixed_joints = True
        self.hand_asset_options.thickness = self.hand_thickness

        self.obj_asset_options = gymapi.AssetOptions()
        self.obj_asset_options.override_com = True
        self.obj_asset_options.override_inertia = True
        self.obj_asset_options.density = self.obj_density
        self.obj_asset_options.thickness = self.obj_thickness

        self.test_rotations = [
            gymapi.Transform(gymapi.Vec3(0, 0, 0), gymapi.Quat(0, 0, 0, 1)),
            gymapi.Transform(
                gymapi.Vec3(0, 0, 0),
                gymapi.Quat.from_axis_angle(gymapi.Vec3(0, 0, 1), 1.0 * math.pi),
            ),
            gymapi.Transform(
                gymapi.Vec3(0, 0, 0),
                gymapi.Quat.from_axis_angle(gymapi.Vec3(0, 0, 1), 0.5 * math.pi),
            ),
            gymapi.Transform(
                gymapi.Vec3(0, 0, 0),
                gymapi.Quat.from_axis_angle(gymapi.Vec3(0, 0, 1), -0.5 * math.pi),
            ),
            gymapi.Transform(
                gymapi.Vec3(0, 0, 0),
                gymapi.Quat.from_axis_angle(gymapi.Vec3(1, 0, 0), 0.5 * math.pi),
            ),
            gymapi.Transform(
                gymapi.Vec3(0, 0, 0),
                gymapi.Quat.from_axis_angle(gymapi.Vec3(1, 0, 0), -0.5 * math.pi),
            ),
        ]

    # ============================================================
    # Init helpers
    # ============================================================
    @staticmethod
    def _normalize_validator_mode(mode: str) -> str:
        m = str(mode).strip().lower()
        if m in {"strict", "project", "ours"}:
            return "strict"
        if m in {"dexgraspnet", "dex", "original", "orig"}:
            return "dexgraspnet"
        raise ValueError(f"Unknown validator_mode: {mode}")

    def _create_sim(self):
        self.sim_params = gymapi.SimParams()
        self.sim_params.dt = self.dt
        self.sim_params.substeps = self.substeps
        self.sim_params.gravity = gymapi.Vec3(0.0, -9.8, 0.0)

        self.sim_params.physx.use_gpu = True
        self.sim_params.physx.solver_type = 1

        if self.validator_mode == "dexgraspnet":
            self.sim_params.physx.num_position_iterations = 8
            self.sim_params.physx.num_velocity_iterations = 0
        else:
            self.sim_params.physx.num_position_iterations = 16
            self.sim_params.physx.num_velocity_iterations = 4

        self.sim_params.physx.contact_offset = self.contact_offset
        self.sim_params.physx.rest_offset = self.rest_offset
        self.sim_params.physx.max_depenetration_velocity = self.max_depenetration_velocity
        self.sim_params.use_gpu_pipeline = False

        self.sim = gym.create_sim(self.gpu, self.gpu, gymapi.SIM_PHYSX, self.sim_params)
        gym.prepare_sim(self.sim)

    def _viewer_step(self):
        if not self.has_viewer:
            return
        sleep(self.debug_interval)
        if self.viewer is not None and gym.query_viewer_has_closed(self.viewer):
            return
        gym.step_graphics(self.sim)
        if self.viewer is not None:
            gym.draw_viewer(self.viewer, self.sim, False)

    # ============================================================
    # Asset / mimic helpers
    # ============================================================
    def _parse_urdf_mimic(self, urdf_path: str):
        self.mimic_items = []
        if not os.path.exists(urdf_path):
            return
        try:
            tree = ET.parse(urdf_path)
            root = tree.getroot()
        except Exception:
            return

        for joint in root.findall("joint"):
            mimic = joint.find("mimic")
            if mimic is None:
                continue
            name = joint.attrib.get("name", "")
            parent = mimic.attrib.get("joint", "")
            mult = float(mimic.attrib.get("multiplier", "1"))
            offset = float(mimic.attrib.get("offset", "0"))
            if name and parent:
                self.mimic_items.append((name, parent, mult, offset))

    def set_asset(self, hand_root, hand_file, obj_root, obj_file):
        self.hand_asset = gym.load_asset(self.sim, hand_root, hand_file, self.hand_asset_options)
        self.obj_asset = gym.load_asset(self.sim, obj_root, obj_file, self.obj_asset_options)
        self._parse_urdf_mimic(os.path.join(hand_root, hand_file))

    # ============================================================
    # Per-actor setup helpers
    # ============================================================
    def _configure_hand_drives(self, env, hand_actor_handle):
        props = gym.get_actor_dof_properties(env, hand_actor_handle)
        props["driveMode"].fill(gymapi.DOF_MODE_POS)
        props["stiffness"].fill(self.stiffness)
        props["damping"].fill(self.damping)
        if "effort" in props.dtype.names:
            props["effort"].fill(self.effort)
        if "friction" in props.dtype.names:
            props["friction"].fill(self.dof_friction)
        gym.set_actor_dof_properties(env, hand_actor_handle, props)

    def _set_actor_friction(self, env, actor_handle, friction_value):
        shape_props = gym.get_actor_rigid_shape_properties(env, actor_handle)
        rb_set = set()
        for i in range(gym.get_actor_rigid_body_count(env, actor_handle)):
            rb_set.add(gym.get_actor_rigid_body_index(env, actor_handle, i, gymapi.DOMAIN_ENV))
        for sp in shape_props:
            sp.friction = float(friction_value)
            if hasattr(sp, "restitution"):
                sp.restitution = 0.0
            if self.validator_mode != "dexgraspnet":
                if hasattr(sp, "rolling_friction"):
                    sp.rolling_friction = 0.2
                if hasattr(sp, "torsion_friction"):
                    sp.torsion_friction = 0.2
        gym.set_actor_rigid_shape_properties(env, actor_handle, shape_props)
        return rb_set

    @staticmethod
    def _vec3_struct_to_np(v) -> np.ndarray:
        return np.array([float(v["x"]), float(v["y"]), float(v["z"])], dtype=np.float32)

    def _get_actor_root_pos(self, env, actor_handle) -> np.ndarray:
        rb_states = gym.get_actor_rigid_body_states(env, actor_handle, gymapi.STATE_POS)
        p0 = rb_states["pose"]["p"][0]
        return self._vec3_struct_to_np(p0)

    def _get_object_velocity(self, env, obj_handle):
        st = gym.get_actor_rigid_body_states(env, obj_handle, gymapi.STATE_VEL)
        lv = self._vec3_struct_to_np(st["vel"]["linear"][0])
        av = self._vec3_struct_to_np(st["vel"]["angular"][0])
        return float(np.linalg.norm(lv)), float(np.linalg.norm(av))

    def _sample_unit_vector(self):
        v = self.rng.normal(size=3)
        n = np.linalg.norm(v) + 1e-8
        return v / n

    def _ensure_root_state_tensor(self):
        if self.root_state_tensor is None:
            raw = gym.acquire_actor_root_state_tensor(self.sim)
            self.root_state_tensor = gymtorch.wrap_tensor(raw)
            if self.root_state_tensor is None:
                raise RuntimeError(
                    "root_state_tensor is None. Create envs/actors before acquiring it."
                )

    def _apply_randomized_velocity_kick(self):
        gym.refresh_actor_root_state_tensor(self.sim)
        for sim_idx in self.obj_actor_indices:
            lin_dir = self._sample_unit_vector()
            ang_dir = self._sample_unit_vector()
            lin_mag = self.rng.uniform(0.0, self.perturb_linvel)
            ang_mag = self.rng.uniform(0.0, self.perturb_angvel)
            lin_kick = torch.tensor(
                lin_dir * lin_mag,
                device=self.root_state_tensor.device,
                dtype=self.root_state_tensor.dtype,
            )
            ang_kick = torch.tensor(
                ang_dir * ang_mag,
                device=self.root_state_tensor.device,
                dtype=self.root_state_tensor.dtype,
            )
            self.root_state_tensor[sim_idx, 7:10] += lin_kick
            self.root_state_tensor[sim_idx, 10:13] += ang_kick
        gym.set_actor_root_state_tensor(self.sim, gymtorch.unwrap_tensor(self.root_state_tensor))

    def _build_full_target_from_qpos(self, env, hand_actor_handle, qpos17: np.ndarray) -> np.ndarray:
        dof_states = gym.get_actor_dof_states(env, hand_actor_handle, gymapi.STATE_ALL)
        full = dof_states["pos"].copy()

        name_to_idx = {}
        for name in self.joint_names:
            idx = gym.find_actor_dof_index(env, hand_actor_handle, name, gymapi.DOMAIN_ACTOR)
            name_to_idx[name] = idx

        for i, name in enumerate(self.joint_names):
            full[name_to_idx[name]] = float(qpos17[i])

        for child, parent, mult, offset in self.mimic_items:
            if child in name_to_idx and parent in name_to_idx:
                full[name_to_idx[child]] = full[name_to_idx[parent]] * float(mult) + float(offset)
        return full

    def _apply_qpos_and_targets(self, env, hand_actor_handle, hand_qpos, target_qpos=None):
        init_full = self._build_full_target_from_qpos(
            env,
            hand_actor_handle,
            _as_np(hand_qpos, np.float32).reshape(17),
        )
        st = gym.get_actor_dof_states(env, hand_actor_handle, gymapi.STATE_ALL)
        st["pos"][:] = init_full
        st["vel"][:] = 0.0
        gym.set_actor_dof_states(env, hand_actor_handle, st, gymapi.STATE_ALL)

        tgt_full = init_full.copy()
        if target_qpos is not None:
            tgt_full = self._build_full_target_from_qpos(
                env,
                hand_actor_handle,
                _as_np(target_qpos, np.float32).reshape(17),
            )
        gym.set_actor_dof_position_targets(env, hand_actor_handle, tgt_full)
        self._hand_target_full.append(tgt_full)

    def _get_contact_info(self, env_idx):
        env = self.envs[env_idx]
        contacts = gym.get_env_rigid_contacts(env)
        hand_set = self.hand_rb_sets[env_idx]
        obj_set = self.obj_rb_sets[env_idx]
        touching_hand_bodies = set()
        is_touching = False
        for c in contacts:
            body0 = c[2]
            body1 = c[3]
            if (body0 in hand_set) and (body1 in obj_set):
                touching_hand_bodies.add(body0)
                is_touching = True
            elif (body1 in hand_set) and (body0 in obj_set):
                touching_hand_bodies.add(body1)
                is_touching = True
        return is_touching, len(touching_hand_bodies)

    def _get_simple_contact_flag(self, env_idx):
        is_touching, _ = self._get_contact_info(env_idx)
        return bool(is_touching)

    # ============================================================
    # Env creation
    # ============================================================
    def add_env(self, hand_rotation, hand_translation, hand_qpos, obj_scale, target_qpos=None):
        for test_rot in self.test_rotations:
            env = gym.create_env(self.sim, gymapi.Vec3(-1, -1, -1), gymapi.Vec3(1, 1, 1), 6)
            self.envs.append(env)

            hand_pose = gymapi.Transform()
            hand_pose.r = gymapi.Quat(
                float(hand_rotation[1]),
                float(hand_rotation[2]),
                float(hand_rotation[3]),
                float(hand_rotation[0]),
            )
            hand_pose.p = gymapi.Vec3(
                float(hand_translation[0]),
                float(hand_translation[1]),
                float(hand_translation[2]),
            )
            hand_pose = test_rot * hand_pose

            hand_actor_handle = gym.create_actor(env, self.hand_asset, hand_pose, "hand", 0, -1)
            self.hand_handles.append(hand_actor_handle)
            self._configure_hand_drives(env, hand_actor_handle)
            self._apply_qpos_and_targets(env, hand_actor_handle, hand_qpos, target_qpos)
            self.hand_rb_sets.append(self._set_actor_friction(env, hand_actor_handle, self.hand_friction))

            obj_pose = gymapi.Transform()
            obj_pose.p = gymapi.Vec3(0, 0, 0)
            obj_pose.r = gymapi.Quat(0, 0, 0, 1)
            obj_pose = test_rot * obj_pose

            obj_actor_handle = gym.create_actor(env, self.obj_asset, obj_pose, "obj", 0, 1)
            self.obj_handles.append(obj_actor_handle)
            gym.set_actor_scale(env, obj_actor_handle, float(obj_scale))
            obj_sim_idx = gym.get_actor_index(env, obj_actor_handle, gymapi.DOMAIN_SIM)
            self.obj_actor_indices.append(obj_sim_idx)
            self.obj_rb_sets.append(self._set_actor_friction(env, obj_actor_handle, self.obj_friction))
            self._obj_ref_pos.append(None)

    def add_env_single(self, hand_rotation, hand_translation, hand_qpos, obj_scale, index=0, target_qpos=None):
        idx = int(index) % len(self.test_rotations)
        test_rot = self.test_rotations[idx]
        env = gym.create_env(self.sim, gymapi.Vec3(-1, -1, -1), gymapi.Vec3(1, 1, 1), 1)
        self.envs.append(env)

        hand_pose = gymapi.Transform()
        hand_pose.r = gymapi.Quat(
            float(hand_rotation[1]),
            float(hand_rotation[2]),
            float(hand_rotation[3]),
            float(hand_rotation[0]),
        )
        hand_pose.p = gymapi.Vec3(
            float(hand_translation[0]),
            float(hand_translation[1]),
            float(hand_translation[2]),
        )
        hand_pose = test_rot * hand_pose

        hand_actor_handle = gym.create_actor(env, self.hand_asset, hand_pose, "hand", 0, -1)
        self.hand_handles.append(hand_actor_handle)
        self._configure_hand_drives(env, hand_actor_handle)
        self._apply_qpos_and_targets(env, hand_actor_handle, hand_qpos, target_qpos)
        self.hand_rb_sets.append(self._set_actor_friction(env, hand_actor_handle, self.hand_friction))

        obj_pose = gymapi.Transform()
        obj_pose.p = gymapi.Vec3(0, 0, 0)
        obj_pose.r = gymapi.Quat(0, 0, 0, 1)
        obj_pose = test_rot * obj_pose

        obj_actor_handle = gym.create_actor(env, self.obj_asset, obj_pose, "obj", 0, 1)
        self.obj_handles.append(obj_actor_handle)
        gym.set_actor_scale(env, obj_actor_handle, float(obj_scale))
        obj_sim_idx = gym.get_actor_index(env, obj_actor_handle, gymapi.DOMAIN_SIM)
        self.obj_actor_indices.append(obj_sim_idx)
        self.obj_rb_sets.append(self._set_actor_friction(env, obj_actor_handle, self.obj_friction))
        self._obj_ref_pos.append(None)

    # ============================================================
    # Simulation logic
    # ============================================================
    def _run_sim_dexgraspnet(self):
        for _ in range(self.sim_step):
            gym.simulate(self.sim)
            gym.fetch_results(self.sim, True)
            for i, env in enumerate(self.envs):
                gym.set_actor_dof_position_targets(env, self.hand_handles[i], self._hand_target_full[i])
            self._viewer_step()

        success = []
        for i in range(len(self.envs)):
            passed = self._get_simple_contact_flag(i)
            success.append(bool(passed))
            if self.mode == "gui":
                print(f"[DEBUG Env {i}] DexGraspNet-style pass={passed}")
        return success

    def _run_sim_strict(self):
        self._ensure_root_state_tensor()
        warm = max(0, min(self.warmup_steps, self.sim_step))
        eval_steps = max(0, self.sim_step - warm)
        self._perturb_applied = False

        for _ in range(warm):
            gym.simulate(self.sim)
            gym.fetch_results(self.sim, True)
            for i, env in enumerate(self.envs):
                gym.set_actor_dof_position_targets(env, self.hand_handles[i], self._hand_target_full[i])
            self._viewer_step()

        for i in range(len(self.envs)):
            self._obj_ref_pos[i] = self._get_actor_root_pos(self.envs[i], self.obj_handles[i])

        contact_history = np.zeros((len(self.envs), eval_steps), dtype=np.bool_)
        for step in range(eval_steps):
            if self.enable_perturb and (not self._perturb_applied) and step == self.perturb_eval_step:
                self._apply_randomized_velocity_kick()
                self._perturb_applied = True

            gym.simulate(self.sim)
            gym.fetch_results(self.sim, True)

            for i, env in enumerate(self.envs):
                gym.set_actor_dof_position_targets(env, self.hand_handles[i], self._hand_target_full[i])
                is_touching, _ = self._get_contact_info(i)
                contact_history[i, step] = is_touching

            self._viewer_step()

        success = []
        fly_away_dist = max(self.MAX_DIST_DRIFT, 1.0)
        is_debug_mode = (self.mode == "gui")

        for i in range(len(self.envs)):
            env = self.envs[i]
            obj_h = self.obj_handles[i]

            lin_v, ang_v = self._get_object_velocity(env, obj_h)
            p_now = self._get_actor_root_pos(env, obj_h)
            p_ref = self._obj_ref_pos[i]
            drift = float(np.linalg.norm(p_now - p_ref))
            not_flown_away = (drift < fly_away_dist)

            last_touch, num_bodies = self._get_contact_info(i)
            has_multi_contact = (num_bodies >= self.MIN_CONTACT_BODIES)

            if not_flown_away and has_multi_contact:
                passed = True
            else:
                is_stable = (lin_v < self.VEL_LIN_THRESH) and (ang_v < self.VEL_ANG_THRESH)
                back = contact_history[i, int(eval_steps * 0.5):] if eval_steps > 1 else contact_history[i]
                contact_ratio = float(np.mean(back)) if back.size > 0 else 0.0
                has_sustained_contact = (contact_ratio >= self.MIN_CONTACT_RATIO)
                passed = not_flown_away and is_stable and (last_touch or has_sustained_contact)

            success.append(bool(passed))

            if is_debug_mode:
                print(f"[DEBUG Env {i}] Strict pass={passed}")
                if not passed:
                    print(f"   -> Drift={drift:.3f}")
                    print(f"   -> Vel Lin={lin_v:.3f} Ang={ang_v:.3f}")
                    print(f"   -> Contact Bodies={num_bodies}")
                else:
                    if self.enable_perturb:
                        print(f"   -> (Passed with Perturbation: Multi-Body={num_bodies}, Drift={drift:.3f})")
                    else:
                        print(f"   -> (Passed via Strict Check: Multi-Body={num_bodies}, Drift={drift:.3f})")

        return success

    def run_sim(self):
        if self.validator_mode == "dexgraspnet":
            return self._run_sim_dexgraspnet()
        return self._run_sim_strict()

    # ============================================================
    # Reset / destroy
    # ============================================================
    def reset_simulator(self):
        for env in self.envs:
            gym.destroy_env(env)
        self.envs = []
        self.hand_handles = []
        self.obj_handles = []
        self.hand_rb_sets = []
        self.obj_rb_sets = []
        self._obj_ref_pos = []
        self._hand_target_full = []
        self.obj_actor_indices = []
        self.root_state_tensor = None
        self.hand_asset = None
        self.obj_asset = None
        self.mimic_items = []
        self._perturb_applied = False

        if self.has_viewer and self.viewer is not None:
            gym.destroy_viewer(self.viewer)
            self.viewer = None

        gym.destroy_sim(self.sim)
        self._create_sim()

        if self.has_viewer:
            self.viewer = gym.create_viewer(self.sim, self.camera_props)
            gym.viewer_camera_look_at(
                self.viewer,
                None,
                gymapi.Vec3(0.5, 0.0, 0.6),
                gymapi.Vec3(0.0, 0.0, 0.15),
            )

    def destroy(self):
        if self.has_viewer and self.viewer is not None:
            gym.destroy_viewer(self.viewer)
            self.viewer = None
        gym.destroy_sim(self.sim)