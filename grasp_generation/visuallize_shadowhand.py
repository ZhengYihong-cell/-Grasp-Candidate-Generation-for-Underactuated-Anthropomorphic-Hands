# import os
# import json
# import argparse
# import numpy as np
# import trimesh
# import xml.etree.ElementTree as ET
# from scipy.spatial.transform import Rotation as R

# # ============================
# # 1. 强制规则映射
# # ============================
# SHADOW_HAND_RULES = [
#     ("palm", "palm.obj"), ("knuckle", "knuckle.obj"), ("lfmetacarpal", "lfmetacarpal.obj"),
#     ("thbase", "TH1_z.obj"), ("thproximal", "TH2_z.obj"), ("thhub", "TH2_z.obj"),       
#     ("thmiddle", "TH3_z.obj"), ("thdistal", "F3.obj"), ("proximal", "F1.obj"),      
#     ("middle", "F2.obj"), ("distal", "F3.obj"), ("forearm", "forearm.obj"), ("wrist", "wrist.obj"),
# ]

# def guess_mesh_from_name(body_name):
#     name = body_name.lower()
#     for keyword, mesh_file in SHADOW_HAND_RULES:
#         if keyword in name: return mesh_file
#     return None

# def find_file_in_paths(search_dirs, filename):
#     if not filename: return None
#     candidates = [filename, filename.replace(".stl", ".obj"), filename.replace(".obj", ".stl")]
#     for d in search_dirs:
#         if not os.path.exists(d): continue
#         for f in candidates:
#             p = os.path.join(d, f)
#             if os.path.exists(p): return p
#     return None

# # ============================
# # 2. MJCF 解析 (含 Scale)
# # ============================

# def get_transform(node):
#     pos = np.fromstring(node.get("pos", "0 0 0"), sep=' ')
#     mat_rot = np.eye(3)
#     if node.get("quat"):
#         q = np.fromstring(node.get("quat"), sep=' ')
#         mat_rot = R.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
#     elif node.get("euler"):
#         e = np.fromstring(node.get("euler"), sep=' ')
#         mat_rot = R.from_euler('xyz', e, degrees=False).as_matrix()
#     m = np.eye(4)
#     m[:3, :3] = mat_rot
#     m[:3, 3] = pos
#     return m

# def parse_assets_scale(root):
#     """解析 asset 中定义的 scale"""
#     scales = {}
#     for mesh in root.findall(".//asset/mesh"):
#         name = mesh.get("name")
#         scale_str = mesh.get("scale")
#         if name and scale_str:
#             scales[name] = np.fromstring(scale_str, sep=' ')
#     return scales

# def build_kinematics(body, mesh_search_dirs, asset_scales, parent_tf=np.eye(4), results=None):
#     if results is None: results = {}
#     body_name = body.get("name")
    
#     # Body Transform
#     body_global_tf = parent_tf @ get_transform(body)
    
#     # Mesh (Geom) Transform & Scale
#     visual_meshes = [] 
#     geoms = body.findall("geom")
    
#     # Fallback rule
#     if not geoms and body_name:
#         guessed = guess_mesh_from_name(body_name)
#         if guessed:
#             path = find_file_in_paths(mesh_search_dirs, guessed)
#             if path:
#                 # 默认缩放 1.0 (稍后自动检测)
#                 visual_meshes.append({"path": path, "tf": body_global_tf, "scale": None})

#     for geom in geoms:
#         mesh_attr = geom.get("mesh")
#         geom_tf = get_transform(geom)
#         mesh_global_tf = body_global_tf @ geom_tf
        
#         # 获取 Scale: 优先 geom 属性，其次 asset 属性
#         scale = None
#         if geom.get("scale"):
#             scale = np.fromstring(geom.get("scale"), sep=' ')
#         elif mesh_attr and mesh_attr in asset_scales:
#             scale = asset_scales[mesh_attr]

#         found_path = None
#         if mesh_attr:
#             found_path = find_file_in_paths(mesh_search_dirs, mesh_attr)
        
#         if not found_path and body_name:
#              guessed = guess_mesh_from_name(body_name)
#              if guessed: found_path = find_file_in_paths(mesh_search_dirs, guessed)

#         if found_path:
#             visual_meshes.append({"path": found_path, "tf": mesh_global_tf, "scale": scale})
#             break 

#     if body_name:
#         results[body_name] = {"body_tf": body_global_tf, "meshes": visual_meshes}
        
#     for child in body.findall("body"):
#         build_kinematics(child, mesh_search_dirs, asset_scales, body_global_tf, results)
        
#     return results

# # ============================
# # 3. 主程序
# # ============================

# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--mjcf", default="mjcf/shadow_hand_wrist_free.xml")
#     parser.add_argument("--contact", default="mjcf/contact_points.json")
#     parser.add_argument("--penetration", default="mjcf/penetration_points.json")
#     args = parser.parse_args()

#     if not os.path.exists(args.mjcf):
#         print(f"Error: XML {args.mjcf} does not exist!")
#         return

#     xml_dir = os.path.dirname(os.path.abspath(args.mjcf))
#     tree = ET.parse(args.mjcf)
#     root = tree.getroot()
    
#     # 路径 & Scale
#     compiler = root.find("compiler")
#     meshdir_attr = compiler.get("meshdir", "") if compiler is not None else ""
#     search_dirs = [os.path.join(xml_dir, meshdir_attr), os.path.join(xml_dir, "meshes"), xml_dir]
#     asset_scales = parse_assets_scale(root)

#     print(f"[*] Parsing MJCF...")
#     wb = root.find("worldbody") or root.find("body")
#     bodies = {}
#     for b in wb.findall("body"):
#         build_kinematics(b, search_dirs, asset_scales, np.eye(4), bodies)

#     # 加载点
#     def load_pts(path):
#         if not os.path.exists(path): return {}
#         with open(path) as f: return json.load(f)
#     c_data = load_pts(args.contact)
#     p_data = load_pts(args.penetration)

#     # 渲染
#     scene = trimesh.Scene()
#     scene.add_geometry(trimesh.creation.axis(axis_length=0.05)) # 5cm 坐标轴

#     print(f"[*] Loading Meshes (Auto-scaling if > 0.5m)...")
    
#     loaded_meshes = 0
#     for name, data in bodies.items():
#         # A. Mesh
#         for m_info in data["meshes"]:
#             path = m_info["path"]
#             tf = m_info["tf"]
#             scale = m_info["scale"]
            
#             try:
#                 m = trimesh.load(path)
                
#                 # --- 智能缩放逻辑 ---
#                 # 如果 XML 没指定 scale，检查 mesh 尺寸
#                 if scale is None:
#                     extents = m.extents
#                     if np.max(extents) > 0.5: # 如果物体超过 0.5 米 (ShadowHand 不可能这么大)
#                         # print(f"    [Auto-Scale] Scaling {os.path.basename(path)} by 0.001 (mm -> m)")
#                         scale = [0.001, 0.001, 0.001]
#                     else:
#                         scale = [1.0, 1.0, 1.0]
                
#                 # 应用变换顺序: Scale -> Transform
#                 # trimesh apply_transform 是左乘，所以先 apply scale
#                 transform_matrix = np.eye(4)
#                 transform_matrix[:3, :3] *= scale
#                 m.apply_transform(transform_matrix) # 先缩放
#                 m.apply_transform(tf)               # 再位移旋转
                
#                 m.visual.face_colors = [200, 200, 200, 100]
#                 scene.add_geometry(m, geom_name=name)
#                 loaded_meshes += 1
#             except Exception as e:
#                 print(f"Failed {path}: {e}")

#         # B. Points (Green/Red)
#         body_tf = data["body_tf"]
#         def add_points(json_data, color):
#             if name in json_data:
#                 pts = np.array(json_data[name])
#                 if pts.size > 0:
#                     if pts.ndim == 1: pts = pts.reshape(1, 3)
#                     pts_h = np.hstack([pts, np.ones((len(pts), 1))])
#                     pts_g = (body_tf @ pts_h.T).T[:, :3]
                    
#                     # 只有当点是有效数值才显示
#                     if not np.isnan(pts_g).any():
#                         base = trimesh.creation.icosphere(subdivisions=1, radius=0.0025)
#                         base.visual.face_colors = color
#                         for p in pts_g:
#                             s = base.copy()
#                             s.apply_translation(p)
#                             scene.add_geometry(s)

#         add_points(c_data, [0, 255, 0, 255])
#         add_points(p_data, [255, 0, 0, 255])

#     print(f"--> Done. Loaded {loaded_meshes} meshes.")
#     scene.show()

# if __name__ == "__main__":
#     main()

import os
import json
import argparse
import numpy as np
import trimesh
import xml.etree.ElementTree as ET
from scipy.spatial.transform import Rotation as R

# ============================
# 1. 强制规则映射
# ============================
SHADOW_HAND_RULES = [
    ("palm", "palm.obj"), ("knuckle", "knuckle.obj"), ("lfmetacarpal", "lfmetacarpal.obj"),
    ("thbase", "TH1_z.obj"), ("thproximal", "TH2_z.obj"), ("thhub", "TH2_z.obj"),       
    ("thmiddle", "TH3_z.obj"), ("thdistal", "F3.obj"), ("proximal", "F1.obj"),      
    ("middle", "F2.obj"), ("distal", "F3.obj"), ("forearm", "forearm.obj"), ("wrist", "wrist.obj"),
]

def guess_mesh_from_name(body_name):
    name = body_name.lower()
    for keyword, mesh_file in SHADOW_HAND_RULES:
        if keyword in name: return mesh_file
    return None

def find_file_in_paths(search_dirs, filename):
    if not filename: return None
    candidates = [filename, filename.replace(".stl", ".obj"), filename.replace(".obj", ".stl")]
    for d in search_dirs:
        if not os.path.exists(d): continue
        for f in candidates:
            p = os.path.join(d, f)
            if os.path.exists(p): return p
    return None

# ============================
# 2. MJCF 解析
# ============================

def get_transform(node):
    pos = np.fromstring(node.get("pos", "0 0 0"), sep=' ')
    mat_rot = np.eye(3)
    if node.get("quat"):
        q = np.fromstring(node.get("quat"), sep=' ')
        mat_rot = R.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    elif node.get("euler"):
        e = np.fromstring(node.get("euler"), sep=' ')
        mat_rot = R.from_euler('xyz', e, degrees=False).as_matrix()
    m = np.eye(4)
    m[:3, :3] = mat_rot
    m[:3, 3] = pos
    return m

def parse_assets_scale(root):
    scales = {}
    for mesh in root.findall(".//asset/mesh"):
        name = mesh.get("name")
        scale_str = mesh.get("scale")
        if name and scale_str:
            scales[name] = np.fromstring(scale_str, sep=' ')
    return scales

def build_kinematics(body, mesh_search_dirs, asset_scales, parent_tf=np.eye(4), results=None):
    if results is None: results = {}
    body_name = body.get("name")
    
    body_global_tf = parent_tf @ get_transform(body)
    
    visual_meshes = [] 
    geoms = body.findall("geom")
    
    if not geoms and body_name:
        guessed = guess_mesh_from_name(body_name)
        if guessed:
            path = find_file_in_paths(mesh_search_dirs, guessed)
            if path:
                visual_meshes.append({"path": path, "tf": body_global_tf, "scale": None})

    for geom in geoms:
        mesh_attr = geom.get("mesh")
        geom_tf = get_transform(geom)
        mesh_global_tf = body_global_tf @ geom_tf
        
        scale = None
        if geom.get("scale"):
            scale = np.fromstring(geom.get("scale"), sep=' ')
        elif mesh_attr and mesh_attr in asset_scales:
            scale = asset_scales[mesh_attr]

        found_path = None
        if mesh_attr:
            found_path = find_file_in_paths(mesh_search_dirs, mesh_attr)
        
        if not found_path and body_name:
             guessed = guess_mesh_from_name(body_name)
             if guessed: found_path = find_file_in_paths(mesh_search_dirs, guessed)

        if found_path:
            visual_meshes.append({"path": found_path, "tf": mesh_global_tf, "scale": scale})
            break 

    if body_name:
        results[body_name] = {"body_tf": body_global_tf, "meshes": visual_meshes}
        
    for child in body.findall("body"):
        build_kinematics(child, mesh_search_dirs, asset_scales, body_global_tf, results)
        
    return results

# ============================
# 3. 主程序
# ============================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mjcf", default="mjcf/shadow_hand_wrist_free.xml")
    parser.add_argument("--contact", default="mjcf/contact_points.json")
    parser.add_argument("--penetration", default="mjcf/penetration_points.json")
    args = parser.parse_args()

    if not os.path.exists(args.mjcf):
        print(f"Error: XML {args.mjcf} does not exist!")
        return

    xml_dir = os.path.dirname(os.path.abspath(args.mjcf))
    tree = ET.parse(args.mjcf)
    root = tree.getroot()
    
    compiler = root.find("compiler")
    meshdir_attr = compiler.get("meshdir", "") if compiler is not None else ""
    search_dirs = [os.path.join(xml_dir, meshdir_attr), os.path.join(xml_dir, "meshes"), xml_dir]
    asset_scales = parse_assets_scale(root)

    print(f"[*] Parsing MJCF...")
    wb = root.find("worldbody") or root.find("body")
    bodies = {}
    for b in wb.findall("body"):
        build_kinematics(b, search_dirs, asset_scales, np.eye(4), bodies)

    def load_pts(path):
        if not os.path.exists(path): return {}
        with open(path) as f: return json.load(f)
    c_data = load_pts(args.contact)
    p_data = load_pts(args.penetration)

    scene = trimesh.Scene()
    # 移除坐标轴，避免视觉干扰
    # scene.add_geometry(trimesh.creation.axis(axis_length=0.05)) 

    print(f"[*] Loading Meshes...")
    
    loaded_meshes = 0
    total_points = 0
    
    for name, data in bodies.items():
        # A. Mesh
        for m_info in data["meshes"]:
            path = m_info["path"]
            tf = m_info["tf"]
            scale = m_info["scale"]
            
            try:
                m = trimesh.load(path)
                if scale is None:
                    if np.max(m.extents) > 0.5:
                        scale = [0.001, 0.001, 0.001]
                    else:
                        scale = [1.0, 1.0, 1.0]
                
                transform_matrix = np.eye(4)
                transform_matrix[:3, :3] *= scale
                m.apply_transform(transform_matrix)
                m.apply_transform(tf)
                
                # 更透明一点，让点看得清
                m.visual.face_colors = [200, 200, 200, 60] 
                scene.add_geometry(m, geom_name=name)
                loaded_meshes += 1
            except Exception as e:
                pass

        # B. Points (增强名称匹配)
        body_tf = data["body_tf"]
        
        def add_points(json_data, color):
            pts = []
            
            # 尝试1: 直接匹配
            if name in json_data:
                pts = json_data[name]
            # 尝试2: 加上 _child 后缀
            elif f"{name}_child" in json_data:
                pts = json_data[f"{name}_child"]
            # 尝试3: 去掉 _child 后缀 (如果是反过来的)
            elif name.endswith("_child") and name[:-6] in json_data:
                pts = json_data[name[:-6]]

            pts = np.array(pts)
            if pts.size > 0:
                if pts.ndim == 1: pts = pts.reshape(1, 3)
                
                # Transform Points: Local -> Global
                pts_h = np.hstack([pts, np.ones((len(pts), 1))])
                pts_g = (body_tf @ pts_h.T).T[:, :3]
                
                # 增大半径到 4mm，确保可见
                base = trimesh.creation.icosphere(subdivisions=2, radius=0.004)
                base.visual.face_colors = color
                
                count = 0
                for p in pts_g:
                    if not np.isnan(p).any():
                        s = base.copy()
                        s.apply_translation(p)
                        scene.add_geometry(s)
                        count += 1
                return count
            return 0

        n1 = add_points(c_data, [0, 255, 0, 255]) # Green
        n2 = add_points(p_data, [255, 0, 0, 255]) # Red
        total_points += (n1 + n2)

    print(f"--> Done. Loaded {loaded_meshes} meshes and {total_points} points.")
    scene.show()

if __name__ == "__main__":
    main()