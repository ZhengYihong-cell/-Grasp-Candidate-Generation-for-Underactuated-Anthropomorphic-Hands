import os
import json
import argparse
import numpy as np
import trimesh
import xml.etree.ElementTree as ET
from scipy.spatial.transform import Rotation as R

def find_mesh_path(xml_path_raw, search_roots):
    filename = os.path.basename(xml_path_raw)
    candidates = [filename, filename.replace(".STL", ".stl"), filename.replace(".stl", ".STL")]
    for root in search_roots:
        if not os.path.exists(root): continue
        for f in candidates:
            full_path = os.path.join(root, f)
            if os.path.exists(full_path): return full_path
    return None

def get_transform(node):
    pos = np.fromstring(node.get("pos", "0 0 0"), sep=' ')
    mat_rot = np.eye(3)
    if node.get("quat"):
        q = np.fromstring(node.get("quat"), sep=' ')
        mat_rot = R.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    elif node.get("euler"):
        e = np.fromstring(node.get("euler"), sep=' ')
        mat_rot = R.from_euler('xyz', e, degrees=False).as_matrix()
    m = np.eye(4); m[:3, :3] = mat_rot; m[:3, 3] = pos
    return m

def build_kinematics(body, mesh_assets, mesh_search_dirs, parent_tf=np.eye(4), results=None):
    if results is None: results = {}
    body_name = body.get("name")
    body_global_tf = parent_tf @ get_transform(body)
    visual_meshes = []
    for geom in body.findall("geom"):
        if geom.get("class") == "collision": continue
        mesh_name = geom.get("mesh")
        if not mesh_name: continue
        mesh_file = mesh_assets.get(mesh_name)
        if mesh_file:
            real_path = find_mesh_path(mesh_file, mesh_search_dirs)
            if real_path:
                mesh_global_tf = body_global_tf @ get_transform(geom)
                visual_meshes.append({"path": real_path, "tf": mesh_global_tf})
    if body_name:
        results[body_name] = {"body_tf": body_global_tf, "meshes": visual_meshes}
    for child in body.findall("body"):
        build_kinematics(child, mesh_assets, mesh_search_dirs, body_global_tf, results)
    return results

def draw_arrow(scene, origin, vector, color, radius=0.0015, length=0.04):
    vec_norm = np.linalg.norm(vector)
    if vec_norm < 1e-6: return
    vector = vector / vec_norm * length
    z_axis = np.array([0, 0, 1])
    axis = np.cross(z_axis, vector)
    angle = np.arccos(np.clip(np.dot(z_axis, vector) / np.linalg.norm(vector), -1.0, 1.0))
    cyl = trimesh.creation.cylinder(radius=radius, height=length*0.8)
    cyl.apply_translation([0,0, length*0.4])
    cone = trimesh.creation.cone(radius=radius*2.2, height=length*0.2)
    cone.apply_translation([0,0, length*0.9])
    arrow = trimesh.util.concatenate([cyl, cone])
    if np.linalg.norm(axis) > 1e-6:
        R_mat = trimesh.transformations.rotation_matrix(angle, axis)
        arrow.apply_transform(R_mat)
    elif np.dot(z_axis, vector) < 0:
        arrow.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1,0,0]))
    arrow.apply_translation(origin)
    arrow.visual.face_colors = color
    scene.add_geometry(arrow)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mjcf", default="mjcf/o7_right/o7_right_mjcf.xml")
    parser.add_argument("--contact", default="mjcf/o7_right/contact_points_o7.json")
    parser.add_argument("--penetration", default="mjcf/o7_right/penetration_points_o7.json")
    parser.add_argument("--debug_frames", default="mjcf/o7_right/debug_frames_o7.json")
    # 点稍微小一点，因为现在数量多了
    parser.add_argument("--radius_contact", type=float, default=0.0015) 
    parser.add_argument("--radius_pen", type=float, default=0.0025)
    args = parser.parse_args()

    if not os.path.exists(args.mjcf): return
    tree = ET.parse(args.mjcf); root = tree.getroot()
    xml_dir = os.path.dirname(os.path.abspath(args.mjcf))
    mesh_assets = {a.get("name"): a.get("file") for a in root.findall(".//asset/mesh")}
    search_dirs = [os.path.join(xml_dir, "meshes"), xml_dir]
    wb = root.find("worldbody") or root.find("body")
    bodies = {}
    for b in wb.findall("body"):
        build_kinematics(b, mesh_assets, search_dirs, np.eye(4), bodies)

    def load_json(p): return json.load(open(p)) if os.path.exists(p) else {}
    c_data = load_json(args.contact)
    p_data = load_json(args.penetration)
    f_data = load_json(args.debug_frames)

    scene = trimesh.Scene()
    
    for name, data in bodies.items():
        for mesh_info in data["meshes"]:
            try:
                m = trimesh.load(mesh_info["path"])
                if np.max(m.extents) > 0.5: m.apply_transform(np.diag([0.001, 0.001, 0.001, 1]))
                m.apply_transform(mesh_info["tf"])
                m.visual.face_colors = [200, 200, 200, 180] 
                scene.add_geometry(m, geom_name=name)
            except: pass

        body_tf = data["body_tf"]
        def get_pts(db):
            for k in [name, f"{name}_child", name.replace("_child",""), f"robot0:{name}"]:
                if k in db: return np.array(db[k])
            return np.array([])

        pts_c = get_pts(c_data)
        if pts_c.size > 0:
            pts_g = (body_tf @ np.hstack([pts_c, np.ones((len(pts_c), 1))]).T).T[:, :3]
            base = trimesh.creation.icosphere(subdivisions=1, radius=args.radius_contact)
            base.visual.face_colors = [0, 255, 0, 255]
            for p in pts_g:
                s = base.copy(); s.apply_translation(p); scene.add_geometry(s)

        pts_p = get_pts(p_data)
        if pts_p.size > 0:
            pts_g = (body_tf @ np.hstack([pts_p, np.ones((len(pts_p), 1))]).T).T[:, :3]
            base = trimesh.creation.icosphere(subdivisions=1, radius=args.radius_pen)
            base.visual.face_colors = [255, 0, 0, 255]
            for p in pts_g:
                s = base.copy(); s.apply_translation(p); scene.add_geometry(s)

    if f_data:
        for frame_name, frame_data in f_data.items():
            origin = np.array(frame_data["origin"])
            x = np.array(frame_data["x"]); y = np.array(frame_data["y"]); z = np.array(frame_data["z"])
            draw_arrow(scene, origin, x, [255, 0, 0, 255], length=0.05)
            draw_arrow(scene, origin, y, [0, 255, 0, 255], length=0.05)
            draw_arrow(scene, origin, z, [0, 0, 255, 255], length=0.05)

    scene.show()

if __name__ == "__main__":
    main()