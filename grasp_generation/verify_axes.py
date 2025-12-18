import torch
import numpy as np
import plotly.graph_objects as go
import trimesh as tm
import os
import sys

# ================= 路径配置 =================

# 1. 自动获取当前脚本所在目录 (grasp_generation)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 2. 导入路径修复
# 既然你在 grasp_generation 下运行，hand_model 在 utils 下
# 我们尝试从 utils 导入
try:
    from utils.hand_model import HandModel
except ImportError:
    print("❌ 错误: 无法从 utils 导入 HandModel。")
    print(f"请检查文件是否存在: {os.path.join(BASE_DIR, 'utils', 'hand_model.py')}")
    sys.exit(1)

# 3. MJCF 和 Mesh 路径
# 你的描述：grasp_generation/mjcf/o7_right
MJCF_PATH = os.path.join(BASE_DIR, "mjcf/o7_right/o7_right_mjcf.xml")
# 假设 STL 在 mjcf/o7_right/meshes 下 (如果直接在 o7_right 下，请去掉 /meshes)
MESH_PATH = os.path.join(BASE_DIR, "mjcf/o7_right/meshes")

# ===========================================

def get_axis_lines(origin, pose_matrix, length=0.1):
    """
    绘制 RGB 坐标轴: Red=X, Green=Y, Blue=Z
    """
    x_axis = pose_matrix[:3, 0]
    y_axis = pose_matrix[:3, 1]
    z_axis = pose_matrix[:3, 2]
    
    lines = []
    lines.append(go.Scatter3d(
        x=[origin[0], origin[0] + length * x_axis[0]],
        y=[origin[1], origin[1] + length * x_axis[1]],
        z=[origin[2], origin[2] + length * x_axis[2]],
        mode='lines', line=dict(color='red', width=5), name='X (Right)'
    ))
    lines.append(go.Scatter3d(
        x=[origin[0], origin[0] + length * y_axis[0]],
        y=[origin[1], origin[1] + length * y_axis[1]],
        z=[origin[2], origin[2] + length * y_axis[2]],
        mode='lines', line=dict(color='green', width=5), name='Y (Up/Down)'
    ))
    lines.append(go.Scatter3d(
        x=[origin[0], origin[0] + length * z_axis[0]],
        y=[origin[1], origin[1] + length * z_axis[1]],
        z=[origin[2], origin[2] + length * z_axis[2]],
        mode='lines', line=dict(color='blue', width=5), name='Z (Forward)'
    ))
    return lines

def main():
    print(f"当前工作目录: {os.getcwd()}")
    print(f"正在加载 MJCF: {MJCF_PATH}")
    
    if not os.path.exists(MJCF_PATH):
        print(f"\n❌ 找不到文件: {MJCF_PATH}")
        print("请检查你的文件夹名是否确实是 'o7_right' 以及 xml 文件名是否正确。")
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    try:
        # 初始化 HandModel
        # 注意：contact_points_path 等设为 None，因为我们只看几何结构
        hand = HandModel(
            mjcf_path=MJCF_PATH,
            mesh_path=MESH_PATH,
            contact_points_path=None,
            penetration_points_path=None,
            n_surface_points=100,
            device=device
        )
        print("✅ HandModel 初始化成功")
        print(f"检测到自由度 (DOFs): {hand.n_dofs}")
        
    except Exception as e:
        print(f"\n❌ 初始化 HandModel 失败: {e}")
        import traceback
        traceback.print_exc()
        return

    # 设置姿态：原点，无旋转，关节角归零
    batch_size = 1
    hand_pose = torch.zeros((batch_size, 3 + 6 + hand.n_dofs), device=device)
    hand_pose[:, 3] = 1.0 # Rot6d identity
    hand_pose[:, 7] = 1.0 
    
    # 让手指稍微弯曲一点点 (0.1 rad)，方便看清结构
    hand_pose[:, 9:] = 0.1

    try:
        # 模拟 initializations.py 里的旋转
        import transforms3d
        R_hand = torch.tensor(transforms3d.euler.euler2mat(0, -np.pi / 2, 0, axes='sxyz'), dtype=torch.float, device=device)
        # 转成 rot6d (取前两列)
        rot_matrix = R_hand.unsqueeze(0) # (1, 3, 3)
        hand_pose[:, 3:9] = rot_matrix.transpose(1, 2)[:, :2].reshape(-1, 6)
                
        hand.set_parameters(hand_pose)
        
        # 获取绘图数据
        data = hand.get_plotly_data(i=0, opacity=0.9, color='lightblue', pose=np.eye(4))
        
        # 添加坐标轴
        data.extend(get_axis_lines(origin=[0,0,0], pose_matrix=np.eye(4), length=0.15))
        
        # 添加一个参考“抓取目标点” (红色小球)
        # 假设物体在 Z 轴前方 10cm 处
        u = np.linspace(0, 2 * np.pi, 20)
        v = np.linspace(0, np.pi, 20)
        x = 0.03 * np.outer(np.cos(u), np.sin(v))
        y = 0.03 * np.outer(np.sin(u), np.sin(v))
        z = 0.03 * np.outer(np.ones(np.size(u)), np.cos(v)) + 0.1 
        data.append(go.Surface(x=x, y=y, z=z, opacity=0.5, colorscale='Reds', showscale=False, name='Target Reference'))

        # 配置布局
        layout = go.Layout(
            scene=dict(
                xaxis=dict(title='X (Red)'),
                yaxis=dict(title='Y (Green)'),
                zaxis=dict(title='Z (Blue)'),
                aspectmode='data'
            ),
            title=f"O7 Hand Check<br>MJCF: {os.path.basename(MJCF_PATH)}"
        )

        fig = go.Figure(data=data, layout=layout)
        output_file = "verify_o7.html"
        fig.write_html(output_file)
        print(f"\n✅ 可视化结果已保存至: {output_file}")
        print("请在浏览器中打开该文件进行检查。")
        print("-" * 30)
        print("检查重点：")
        print("1. 蓝色线 (Z轴) 是否指向你想抓取的方向？")
        print("2. 红色小球是否在手心前方？")

    except Exception as e:
        print(f"❌ 绘图失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()