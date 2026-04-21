import torch
import numpy as np
try:
    from scipy.spatial import ConvexHull
except ImportError:
    print("Warning: Scipy not installed, Q1 metric will be 0.0")
    ConvexHull = None

def compute_pen_depth(d_surf):
    """
    计算最大穿透深度 (m)。
    在 DexGraspNet/O7 逻辑中，d_surf 为正代表在物体内部 (穿透)。
    """
    penetrating_mask = d_surf > 0
    if penetrating_mask.sum() == 0:
        return 0.0
    # 取全 Batch 中的最大穿透深度
    max_pen = torch.max(d_surf[penetrating_mask]).item()
    return max_pen

def compute_thumb_contact_ratio(d_contact, thumb_mask, threshold=0.003):
    """
    计算大拇指接触率。
    d_contact: (B, N)
    thumb_mask: (B, N) 布尔值
    """
    # 距离绝对值小于 threshold 视为接触
    is_contact = (torch.abs(d_contact) < threshold) & thumb_mask
    
    thumb_pts_count = thumb_mask.sum(dim=1).clamp(min=1)
    contact_pts_count = is_contact.sum(dim=1)
    
    # 计算每个手抓取的大拇指参与率，然后取 Batch 平均
    ratio = (contact_pts_count / thumb_pts_count).mean().item()
    return ratio

def compute_ferrari_canny_q1(contact_points, contact_normals):
    """
    计算单次抓取的 Ferrari-Canny Q1 指标。
    contact_points: (K, 3) 接触点
    contact_normals: (K, 3) 接触法线 (指向外部)
    """
    if len(contact_points) < 3 or ConvexHull is None:
        return 0.0

    forces = contact_normals
    torques = torch.cross(contact_points, forces, dim=1)
    wrenches = torch.cat([forces, torques], dim=1).detach().cpu().numpy()
    
    try:
        # 使用 scipy 计算凸包
        hull = ConvexHull(wrenches, qhull_options='QJ')
        # Q1 是原点到凸包表面的最短距离
        min_dist = np.min(np.abs(hull.equations[:, -1]) / np.linalg.norm(hull.equations[:, :-1], axis=1))
        return float(min_dist)
    except:
        return 0.0
    
def compute_synergy_error(hand_model):
    """
    统一评估四指 MCP 的 residual synergy error。
    这个指标与是否启用 w_syn 无关，只依赖当前最终手型。
    为了与 energy.py 中的 E_syn 定义保持一致，这里返回：
        batch_mean( mean_i( r_i^2 ) )
    其中 r = (q_mcp - q0) - P(q_mcp - q0)
    """
    if not hasattr(hand_model, "get_four_finger_mcp"):
        return 0.0

    with torch.no_grad():
        q_mcp = hand_model.get_four_finger_mcp().float()   # (B, 4)
        q0 = hand_model.synergy_q0.to(device=q_mcp.device, dtype=torch.float32)
        P  = hand_model.synergy_P.to(device=q_mcp.device, dtype=torch.float32)

        d = q_mcp - q0
        r = d - d @ P
        syn_err = (r ** 2).mean(dim=1)   # 与 energy.py 的 E_syn 一致
        return syn_err.mean().item()
    
def compute_pen_depth_per_grasp(d_surf: torch.Tensor) -> torch.Tensor:
    """
    d_surf: (B, M), 正值表示穿透物体内部
    返回: (B,) 每个抓取的最大穿透深度
    """
    pen = torch.clamp(d_surf, min=0.0)
    return pen.max(dim=1).values


def compute_thumb_contact_ratio_per_grasp(
    d_contact: torch.Tensor,
    thumb_mask: torch.Tensor,
    threshold: float = 0.003,
) -> torch.Tensor:
    """
    d_contact: (B, N)
    thumb_mask: (B, N)
    返回: (B,) 每个抓取的 thumb contact ratio
    """
    is_contact = (torch.abs(d_contact) < threshold) & thumb_mask
    thumb_pts_count = thumb_mask.sum(dim=1).clamp(min=1)
    contact_pts_count = is_contact.sum(dim=1)
    return contact_pts_count.float() / thumb_pts_count.float()


def compute_q1_per_grasp(
    contact_points: torch.Tensor,
    contact_normals: torch.Tensor,
    contact_mask: torch.Tensor,
):
    """
    contact_points: (B, N, 3)
    contact_normals: (B, N, 3)
    contact_mask: (B, N)
    返回: list[float], 长度 B
    """
    q1_list = []
    B = contact_points.shape[0]
    for b in range(B):
        pts_b = contact_points[b][contact_mask[b]]
        nrm_b = contact_normals[b][contact_mask[b]]
        q1_list.append(compute_ferrari_canny_q1(pts_b, nrm_b))
    return q1_list


def compute_synergy_error_per_grasp(hand_model):
    """
    返回: list[float], 长度 B
    """
    if not hasattr(hand_model, "get_four_finger_mcp"):
        return []

    with torch.no_grad():
        q_mcp = hand_model.get_four_finger_mcp().float()   # (B, 4)
        q0 = hand_model.synergy_q0.to(device=q_mcp.device, dtype=torch.float32)
        P  = hand_model.synergy_P.to(device=q_mcp.device, dtype=torch.float32)

        d = q_mcp - q0
        r = d - d @ P
        syn_err = (r ** 2).mean(dim=1)   # (B,)
        return syn_err.detach().cpu().tolist()