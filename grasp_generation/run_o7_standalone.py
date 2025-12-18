import os
import argparse
import numpy as np
import torch
import transforms3d
import trimesh as tm
import pytorch_kinematics as pk
import pytorch3d.structures
import pytorch3d.ops
from torchsdf import index_vertices_by_faces, compute_sdf
from utils.rot6d import robust_compute_rotation_matrix_from_ortho6d
from utils.object_model import ObjectModel
from utils.initializations import initialize_convex_hull
from utils.optimizer import Annealing
from tqdm import tqdm
import json

# ==============================================================================
# 1. 内置 HandModel (修复变量名冲突 + 修正旋转逻辑)
# ==============================================================================
class HandModelStandalone:
    def __init__(self, mjcf_path, mesh_path, contact_points_path, penetration_points_path, n_surface_points=2000, device='cuda'):
        self.device = device
        print(f"Loading MJCF: {mjcf_path}")
        # [FIX] 此时 pk 是 pytorch_kinematics 模块
        self.chain = pk.build_chain_from_mjcf(open(mjcf_path).read()).to(dtype=torch.float, device=device)
        self.n_dofs = len(self.chain.get_joint_parameter_names())
        
        self.mesh = {}
        contact_dict = json.load(open(contact_points_path)) if contact_points_path else {}
        pen_dict = json.load(open(penetration_points_path)) if penetration_points_path else {}
        
        def build_mesh(body):
            link = getattr(body, "link", None)
            if link and link.visuals:
                for visual in link.visuals:
                    if visual.geom_type == "mesh":
                        # 1. 解析网格名称
                        geom = visual.geom_param[0]
                        if ":" in geom:
                            mesh_name = geom.split(":")[1] 
                        else:
                            mesh_name = os.path.splitext(os.path.basename(geom))[0]
                        
                        # 2. 尝试加载文件 (优先 .obj, 其次原始名称/STL)
                        mesh_file = os.path.join(mesh_path, mesh_name + ".obj")
                        if not os.path.exists(mesh_file):
                            alt_path = os.path.join(mesh_path, geom)
                            if os.path.exists(alt_path):
                                mesh_file = alt_path
                            else:
                                alt_path_2 = os.path.join(mesh_path, os.path.basename(geom))
                                if os.path.exists(alt_path_2):
                                    mesh_file = alt_path_2
                                else:
                                    print(f"[WARN] Mesh not found: {mesh_file}")
                                    continue
                        
                        # 3. 加载网格
                        try:
                            m = tm.load(mesh_file, force='mesh', process=False)
                        except Exception as e:
                            print(f"[ERROR] Failed to load {mesh_file}: {e}")
                            continue

                        verts = torch.tensor(m.vertices, dtype=torch.float, device=device)
                        faces = torch.tensor(m.faces, dtype=torch.long, device=device)
                        
                        # Apply Offset
                        pos = visual.offset.to(dtype=torch.float, device=device)
                        verts = pos.transform_points(verts)
                        
                        # Compute Face Verts for SDF
                        face_verts = index_vertices_by_faces(verts, faces)
                        
                        # Candidates
                        link_name = link.name
                        candidates = verts 
                        if link_name in contact_dict:
                            candidates = torch.tensor(contact_dict[link_name], dtype=torch.float, device=device)
                        else:
                            # 简单随机采样防止空
                            idx = torch.randperm(verts.shape[0])[:100]
                            candidates = verts[idx]
                        
                        pk_pts = torch.empty((0,3), device=device)
                        if link_name in pen_dict:
                            pk_pts = torch.tensor(pen_dict[link_name], dtype=torch.float, device=device).reshape(-1,3)

                        self.mesh[link_name] = {
                            "vertices": verts, "faces": faces, "face_verts": face_verts,
                            "contact_candidates": candidates, "penetration_keypoints": pk_pts
                        }
            for child in body.children: build_mesh(child)
        
        build_mesh(self.chain._root)
        
        if not self.mesh:
            raise RuntimeError("No meshes loaded! Check mesh_path.")

        # Joint Limits
        self.joints_lower = torch.tensor([-3.14]*self.n_dofs, device=device)
        self.joints_upper = torch.tensor([3.14]*self.n_dofs, device=device)
        
        # Indexing
        self.link_name_to_link_index = {name: i for i, name in enumerate(self.mesh)}
        
        all_cc = []
        all_idx = []
        for i, name in enumerate(self.mesh):
            cc = self.mesh[name]["contact_candidates"]
            if cc.shape[0] > 0:
                all_cc.append(cc)
                all_idx.append(torch.full((cc.shape[0],), i, device=device))
        
        if all_cc:
            self.contact_candidates = torch.cat(all_cc, 0)
            self.global_index_to_link_index = torch.cat(all_idx, 0).long()
        else:
            self.contact_candidates = torch.zeros((0,3), device=device)
            self.global_index_to_link_index = torch.zeros((0,), device=device).long()

        self.n_contact_candidates = self.contact_candidates.shape[0]
        
        # Penetration keys
        all_pk = []
        pk_idx_list = []
        for i, name in enumerate(self.mesh):
            # [FIXED] 变量名改为 p_key，避免覆盖全局 pk (pytorch_kinematics)
            p_key = self.mesh[name]["penetration_keypoints"]
            if p_key.shape[0] > 0:
                all_pk.append(p_key)
                pk_idx_list.append(torch.full((p_key.shape[0],), i, device=device))
        
        if all_pk:
            self.penetration_keypoints = torch.cat(all_pk, 0)
            self.global_index_to_link_index_penetration = torch.cat(pk_idx_list, 0).long()
        else:
            self.penetration_keypoints = torch.zeros((0,3), device=device)
            self.global_index_to_link_index_penetration = torch.zeros((0,), device=device).long()

        self.n_keypoints = self.penetration_keypoints.shape[0]
        
        self.hand_pose = None
        self.global_translation = None
        self.global_rotation = None
        self.current_status = None
        self.contact_points = None

    def set_parameters(self, hand_pose, contact_point_indices=None):
        self.hand_pose = hand_pose
        self.global_translation = hand_pose[:, :3]
        self.global_rotation = robust_compute_rotation_matrix_from_ortho6d(hand_pose[:, 3:9])
        self.current_status = self.chain.forward_kinematics(hand_pose[:, 9:])
        
        B = hand_pose.shape[0]
        if contact_point_indices is None:
            if self.n_contact_candidates > 0:
                contact_point_indices = torch.arange(self.n_contact_candidates, device=self.device).expand(B, -1)
            else:
                contact_point_indices = torch.zeros((B, 0), dtype=torch.long, device=self.device)
        
        self.contact_point_indices = contact_point_indices
        
        if self.n_contact_candidates > 0:
            chosen_cc = self.contact_candidates[contact_point_indices]
            chosen_links = self.global_index_to_link_index[contact_point_indices]
            
            # Batch FK
            transforms = torch.zeros(B, contact_point_indices.shape[1], 4, 4, device=self.device)
            for link_name, link_idx in self.link_name_to_link_index.items():
                mask = (chosen_links == link_idx)
                if mask.any():
                    transforms[mask] = self.current_status[link_name].get_matrix().unsqueeze(1).expand(B, contact_point_indices.shape[1], 4, 4)[mask]
            
            cp_h = torch.cat([chosen_cc, torch.ones((*chosen_cc.shape[:2], 1), device=self.device)], dim=2)
            cp_world = (transforms @ cp_h.unsqueeze(-1)).squeeze(-1)[:, :, :3]
            # Forward: v @ R.T + t
            self.contact_points = cp_world @ self.global_rotation.transpose(1, 2) + self.global_translation.unsqueeze(1)
        else:
            self.contact_points = torch.zeros((B, 0, 3), device=self.device)

    def get_surface_points(self):
        return self.contact_points

    def cal_distance(self, x):
        """
        [FIXED LOGIC] Positive = Outside, Negative = Inside.
        Mesh SDF only. No Transpose for Inverse Transform.
        """
        dis_list = []
        # World -> Hand Root
        # Forward: x_w = x_r @ R.T + t
        # Inverse: x_r = (x_w - t) @ R
        # [CRITICAL] NO TRANSPOSE HERE!
        x = (x - self.global_translation.unsqueeze(1)) @ self.global_rotation 

        for link_name in self.mesh:
            if "hand_base_link" in link_name: continue
            
            matrix = self.current_status[link_name].get_matrix()
            # Root -> Link: Inverse
            # [CRITICAL] NO TRANSPOSE HERE!
            x_local = (x - matrix[:, :3, 3].unsqueeze(1)) @ matrix[:, :3, :3] 
            x_local = x_local.reshape(-1, 3)
            
            face_verts = self.mesh[link_name]["face_verts"]
            dis2, dis_signs, _, _ = compute_sdf(x_local, face_verts)
            
            # [SIGN STRATEGY]
            # torchsdf: +1 Outside. We keep it.
            d = torch.sqrt(dis2 + 1e-8) * dis_signs
            dis_list.append(d.reshape(x.shape[0], x.shape[1]))
            
        if not dis_list: return torch.zeros((x.shape[0], x.shape[1]), device=self.device)
        return torch.min(torch.stack(dis_list, 0), 0)[0]

    def self_penetration(self):
        return torch.zeros(self.global_translation.shape[0], device=self.device)

# ==============================================================================
# 2. 内置 Energy Function
# ==============================================================================
def cal_energy_standalone(hand_model, object_model, w_dis, w_pen, w_align):
    device = hand_model.device
    
    # 1. E_dis (Attraction)
    # ObjectModel: verify says Outside = Negative.
    # dist < 0 (outside). abs(dist) is distance.
    dist_h2o, _ = object_model.cal_distance(hand_model.contact_points)
    E_dis = (dist_h2o.abs() - 0.002).clamp(min=0).square().mean(dim=-1)
    
    # 2. E_pen (Penetration)
    # HandModel (Obj->Hand): Outside = Positive. Inside = Negative.
    # We punish Negative (Inside). Formula: clamp(-dist)
    obj_points = object_model.surface_points_tensor * object_model.object_scale_tensor.flatten().unsqueeze(1).unsqueeze(2)
    d_o2h = hand_model.cal_distance(obj_points)
    E_pen_o2h = torch.clamp(-d_o2h, min=0).square().mean(dim=-1)
    
    # ObjectModel (Hand->Obj): Outside = Negative. Inside = Positive.
    # We punish Positive (Inside). Formula: clamp(dist)
    hand_points = hand_model.get_surface_points()
    d_h2o, _ = object_model.cal_distance(hand_points)
    E_pen_h2o = torch.clamp(d_h2o, min=0).square().mean(dim=-1)
    
    E_pen = E_pen_o2h + E_pen_h2o
    E_align = torch.zeros_like(E_pen)
    
    return w_dis * E_dis + w_pen * E_pen + w_align * E_align, E_pen, E_dis

# ==============================================================================
# 3. Main Loop
# ==============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', default="0", type=str)
    args = parser.parse_args()
    
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"Running Standalone Fix on {device}")
    
    # Paths
    mjcf = 'mjcf/o7_right/o7_right_mjcf.xml'
    mesh = 'mjcf/o7_right/meshes'
    cp = 'mjcf/o7_right/contact_points_o7.json'
    pp = 'mjcf/o7_right/penetration_points_o7.json'
    
    # Models
    try:
        hand = HandModelStandalone(mjcf, mesh, cp, pp, device=device)
    except Exception as e:
        print(f"[FATAL ERROR] Could not init HandModel: {e}")
        return

    obj = ObjectModel(data_root_path='../data/meshdata', batch_size_each=1, num_samples=2000, device=device)
    obj_code = 'sem-Bottle-437678d4bc6be981c8724d5673a063a6'
    obj.initialize([obj_code])
    
    # Initialize
    B = 16
    hand_pose = torch.zeros((B, 9+hand.n_dofs), device=device)
    hand_pose[:, 0] = -0.25  # X: Back off 25cm
    hand_pose[:, 3] = 1.0    # Rot: Identity
    hand_pose[:, 7] = 1.0
    
    # Random joints
    hand_pose[:, 9:] = (torch.rand(B, hand.n_dofs, device=device) * 2 - 1) * 0.5
    
    hand_pose.requires_grad_()
    
    hand.set_parameters(hand_pose)
    
    # Optimizer
    optimizer = torch.optim.Adam([hand_pose], lr=0.005)
    
    print("Starting Optimization Loop...")
    for i in tqdm(range(500)):
        optimizer.zero_grad()
        hand.set_parameters(hand_pose)
        
        loss, e_pen, e_dis = cal_energy_standalone(
            hand, obj, 
            w_dis=200.0,
            w_pen=100.0,
            w_align=0.0
        )
        
        loss.sum().backward()
        optimizer.step()
        
        if i % 100 == 0:
            with torch.no_grad():
                # Check distances
                d_h2o, _ = obj.cal_distance(hand.contact_points)
                obj_pts = obj.surface_points_tensor * obj.object_scale_tensor.flatten().unsqueeze(1).unsqueeze(2)
                d_o2h = hand.cal_distance(obj_pts)
                
                print(f"\nStep {i}:")
                print(f"  Hand->Obj Dist (Neg=Out): {d_h2o.mean().item():.4f}")
                print(f"  Obj->Hand Dist (Pos=Out): {d_o2h.mean().item():.4f}")
                print(f"  E_dis: {e_dis.mean().item():.4f}, E_pen: {e_pen.mean().item():.4f}")

    print("Done. Check if distances converged to ~0.")

if __name__ == "__main__":
    main()