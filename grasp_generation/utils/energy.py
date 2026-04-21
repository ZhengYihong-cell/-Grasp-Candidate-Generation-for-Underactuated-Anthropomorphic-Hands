"""
energy.py
Compatible with DexGraspNet + O7 HandModel (index-based contact grouping)

Features:
- Correct SDF Sign Logic: Positive = Inside, Negative = Outside.
- Fixed Thumb Coverage Sign: Rewards contact/proximity, not distance.
- Fixed E_pen Sign: Penalizes Positive distance (Inside) > tolerance.
- Supports 'sum' reduction for strong penetration penalty.
- Full helper functions included.

Author: DexGraspNet Fixer
Date: 2026-01-13 (Final Fix)
"""

import torch
import torch.nn.functional as F


# ============================================================
# Finger mask helpers (INDEX-BASED, DEVICE-SAFE)
# ============================================================

def _build_finger_link_indices_cache(hand_model, device):
    """
    Builds a cache mapping finger names to link indices based on urdf naming.
    Exclude 'metacarp' to focus on phalanges.
    """
    finger_rules = {
        "thumb":  {"include": ["thumb"],  "exclude": ["metacarp", "base"]},
        "index":  {"include": ["index"],  "exclude": []},
        "middle": {"include": ["middle"], "exclude": []},
        "ring":   {"include": ["ring"],   "exclude": []},
        "pinky":  {"include": ["pinky", "little"], "exclude": []},
    }

    cache = {}
    for finger, rules in finger_rules.items():
        idxs = []
        for name, idx in hand_model.link_name_to_link_index.items():
            ln = str(name).lower()
            if not any(k in ln for k in rules["include"]):
                continue
            if any(k in ln for k in rules["exclude"]):
                continue
            idxs.append(int(idx))

        if len(idxs) > 0:
            cache[finger] = torch.tensor(idxs, dtype=torch.long, device=device)
        else:
            # Silent handling or minimal warning
            cache[finger] = None

    hand_model._finger_link_indices_cache = cache


def _get_finger_masks(hand_model):
    """
    Returns a dict of boolean masks (B, N) for each finger.
    Handles device mismatches robustly.
    """
    assert hand_model.contact_point_indices is not None
    
    # 1. Truth Device (Anchor)
    cpi = hand_model.contact_point_indices
    device = cpi.device

    # 2. Check Cache
    rebuild = False
    if not hasattr(hand_model, "_finger_link_indices_cache"):
        rebuild = True
    else:
        cache = hand_model._finger_link_indices_cache
        for v in cache.values():
            # If cache tensor exists but is on wrong device, rebuild
            if v is not None and v.device != device:
                rebuild = True
                break
    
    if rebuild:
        _build_finger_link_indices_cache(hand_model, device)

    # 3. Check Index Map (Critical for preventing crash)
    idx_map = hand_model.global_index_to_link_index
    if idx_map.device != device:
        idx_map = idx_map.to(device)
        hand_model.global_index_to_link_index = idx_map

    # 4. Indexing
    link_idx = idx_map[cpi]  # (B, N)

    masks = {}
    for finger, link_ids in hand_model._finger_link_indices_cache.items():
        if link_ids is None:
            masks[finger] = torch.zeros_like(link_idx, dtype=torch.bool)
        else:
            # Double safety check
            if link_ids.device != device:
                link_ids = link_ids.to(device)
                hand_model._finger_link_indices_cache[finger] = link_ids
                
            # Broadcast comparison
            masks[finger] = (
                link_idx.unsqueeze(-1) == link_ids.view(1, 1, -1)
            ).any(dim=-1)

    return masks


# ============================================================
# Top-k utilities
# ============================================================

def _per_group_topk_mean_abs(x, mask, k):
    """
    Calculates mean of top-k smallest absolute values within a masked group.
    Used for E_dis (pulling closest points to surface).
    """
    B, N = x.shape
    if k <= 0:
        return x.new_zeros(B), x.new_zeros(B)

    # Optimization: Scalar fill for broadcast
    fill = x.new_full((), 1e6) 
    x_abs = torch.abs(x)
    x_masked = torch.where(mask, x_abs, fill)

    k = min(k, N)
    # Get smallest k distances
    vals, _ = torch.topk(x_masked, k=k, largest=False)
    
    # Valid check (filter out the huge fill values)
    valid = vals < 5e5

    cnt = valid.sum(dim=1).to(x.dtype)
    vals_clean = torch.where(valid, vals, torch.zeros_like(vals))
    
    # Avoid div by 0
    mean = vals_clean.sum(dim=1) / cnt.clamp(min=1.0)
    
    return mean, cnt


def _topk_mse_to_target(x, mask, target, k):
    """
    Calculates Mean Squared Error of top-k closest points to a specific target value.
    Used for E_thumb_dis.
    """
    B, N = x.shape
    if k <= 0:
        return x.new_zeros(B), x.new_zeros(B)

    fill = x.new_full((), 1e6)
    # x is signed distance. We want x -> target.
    err = torch.abs(x - float(target))
    err_masked = torch.where(mask, err, fill)

    k = min(k, N)
    vals, _ = torch.topk(err_masked, k=k, largest=False)
    valid = vals < 5e5

    cnt = valid.sum(dim=1).to(x.dtype)
    vals_clean = torch.where(valid, vals, torch.zeros_like(vals))
    
    # Square the errors for MSE behavior
    mse = (vals_clean.pow(2)).sum(dim=1) / cnt.clamp(min=1.0)
    
    return mse, cnt


# ============================================================
# Main energy
# ============================================================

def cal_energy(
    hand_model,
    object_model,

    w_dis=100.0,
    w_pen=100.0,
    w_pen_max = 0.0,
    w_spen=10.0,
    w_joints=1.0,
    w_fc=1.0,
    w_opp=1.0,
    w_syn=0.0,

    w_thumb_dis=0.0,
    w_thumb_cov=0.0,

    edis_topk=4,
    thumb_d_target=-0.002,
    thumb_dis_topk=6,
    thumb_cov_k=150.0,
    thumb_cov_Kmin=4.0,

    # Penetration control
    pen_allow=0.001,      
    pen_pow=2.0,          # 1.0 (linear) or 2.0 (squared)
    pen_reduce='mean',    # 'mean' or 'sum'
    w_hover=0.0,          
    hover_margin=0.004,   

    verbose=False,
    strict_device_check=False,
):
    B, N, _ = hand_model.contact_points.shape
    device = hand_model.contact_points.device
    dtype = hand_model.contact_points.dtype

    # --------------------------------------------------------
    # Distance & normals
    # --------------------------------------------------------
    # Convention: Positive = Inside, Negative = Outside
    distance, contact_normal = object_model.cal_distance(
        hand_model.contact_points
    )
    
    if strict_device_check:
        assert distance.device == device and contact_normal.device == device

    # --------------------------------------------------------
    # Finger masks
    # --------------------------------------------------------
    masks = _get_finger_masks(hand_model)
    thumb_mask = masks["thumb"]

    # --------------------------------------------------------
    # Thumb distance energy
    # --------------------------------------------------------
    # Pull thumb points towards 'thumb_d_target'
    E_thumb_dis_raw, cnt_thumb = _topk_mse_to_target(
        distance, thumb_mask, thumb_d_target, int(thumb_dis_topk)
    )
    valid_thumb = cnt_thumb > 0
    E_thumb_dis = torch.where(
        valid_thumb, E_thumb_dis_raw, torch.zeros_like(E_thumb_dis_raw)
    )

    # --------------------------------------------------------
    # Thumb coverage energy (FIXED SIGN)
    # --------------------------------------------------------
    # Positive = Inside. Larger distance (more positive) = Closer/Inside.
    # We want distance >= target.
    # diff = distance - target. 
    # If dist(-0.01) - target(-0.002) = -0.008 -> Sigmoid low -> Bad.
    # If dist(0.01) - target(-0.002) = +0.012 -> Sigmoid high -> Good.
    diff = (distance - float(thumb_d_target)).float() 
    c = torch.sigmoid(float(thumb_cov_k) * diff).to(dtype)
    c = torch.where(thumb_mask, c, torch.zeros_like(c))
    C_thumb = c.sum(dim=1)

    E_thumb_cov_raw = torch.relu(
        C_thumb.new_full(C_thumb.shape, float(thumb_cov_Kmin)) - C_thumb
    ).pow(2)

    E_thumb_cov = torch.where(
        valid_thumb, E_thumb_cov_raw, torch.zeros_like(E_thumb_cov_raw)
    )

    # --------------------------------------------------------
    # E_dis (per finger)
    # --------------------------------------------------------
    per_finger = []
    valid_f = []

    for f in ["thumb", "index", "middle", "ring", "pinky"]:
        m, c = _per_group_topk_mean_abs(distance, masks[f], int(edis_topk))
        per_finger.append(m)
        valid_f.append((c > 0).to(dtype))

    M = torch.stack(per_finger, dim=1)
    V = torch.stack(valid_f, dim=1)

    cnt = V.sum(dim=1)
    E_dis_finger = (M * V).sum(dim=1) / cnt.clamp(min=1.0)
    
    # Global fallback if no fingers are close (rare)
    E_dis_global = torch.abs(distance).mean(dim=1)
    E_dis = torch.where(cnt > 0, E_dis_finger, E_dis_global)

    # --------------------------------------------------------
    # E_fc (force closure, FP32)
    # --------------------------------------------------------
    cn = F.normalize(contact_normal.float(), dim=-1, eps=1e-6)
    cp = hand_model.contact_points.float()

    cn_flat = cn.reshape(B, 1, 3 * N)

    T = torch.tensor(
        [[0, 0, 0, 0, 0, -1, 0, 1, 0],
         [0, 0, 1, 0, 0, 0, -1, 0, 0],
         [0, -1, 0, 1, 0, 0, 0, 0, 0]],
        dtype=torch.float32,
        device=device,
    )

    g = torch.cat([
        torch.eye(3, dtype=torch.float32, device=device).expand(B, N, 3, 3).reshape(B, 3*N, 3),
        (cp @ T).view(B, 3*N, 3),
    ], dim=2)

    wrench = cn_flat @ g
    # Force closure: minimize norm of wrench
    E_fc = (torch.norm(wrench, dim=[1, 2]) ** 2 / (N * N)).to(dtype)

    # --------------------------------------------------------
    # E_opp
    # --------------------------------------------------------
    is_thumb = thumb_mask

    tdir = F.normalize(
        (contact_normal * is_thumb.unsqueeze(-1)).sum(dim=1)
        / is_thumb.sum(dim=1, keepdim=True).clamp(min=1),
        dim=-1,
        eps=1e-6,
    )

    odir = F.normalize(
        (contact_normal * (~is_thumb).unsqueeze(-1)).sum(dim=1)
        / (~is_thumb).sum(dim=1, keepdim=True).clamp(min=1),
        dim=-1,
        eps=1e-6,
    )

    dot_prod = (tdir * odir).sum(dim=-1)
    E_opp_raw = 1.0 + dot_prod

    valid_opp = (is_thumb.sum(dim=1) > 0) & ((~is_thumb).sum(dim=1) > 0)
    E_opp = torch.where(valid_opp, E_opp_raw, torch.zeros_like(E_opp_raw))

    # --------------------------------------------------------
    # E_joints
    # --------------------------------------------------------
    q = hand_model.current_full_joints
    E_joints = (
        torch.relu(q - hand_model.full_joints_upper)
        + torch.relu(hand_model.full_joints_lower - q)
    ).sum(dim=1)

    # --------------------------------------------------------
    # E_pen (FIXED SIGN LOGIC)
    # --------------------------------------------------------
    surf = hand_model.get_surface_points()
    d_surf, _ = object_model.cal_distance(surf)
    
    # Positive = Inside. We want to punish d_surf > pen_allow.
    # Logic: relu(d_surf - pen_allow)
    pen_raw = torch.relu(d_surf - float(pen_allow))

    pen_term = pen_raw
    if float(pen_pow) != 1.0:
        pen_term = pen_term.pow(float(pen_pow))

    if pen_reduce == 'sum':
        E_pen = pen_term.sum(dim=1)
    else:
        E_pen = pen_term.mean(dim=1)

    # New: local maximum penetration depth term (NOT reduced over all surface points)
    E_pen_max_local = pen_raw.max(dim=1).values


    # Optional Hover (Punish being too far outside)
    # Outside is Negative. If d < -margin, punish.
    # Logic: relu(-d - margin) -> relu(positive_dist - margin)
    if w_hover != 0.0:
        hover = torch.relu(-d_surf - float(hover_margin)).sum(dim=1)
    else:
        hover = torch.zeros_like(E_pen)

    E_spen = hand_model.self_penetration()

    # --------------------------------------------------------
    # E_syn
    # --------------------------------------------------------
    if float(w_syn) != 0.0:
        if not hasattr(hand_model, "get_four_finger_mcp"):
             # Fallback
             E_syn = torch.zeros(B, device=device, dtype=dtype)
        else:
            q_mcp = hand_model.get_four_finger_mcp().float()
            # Anchor synergy params to q_mcp device
            q0 = hand_model.synergy_q0.to(device=q_mcp.device, dtype=torch.float32)
            P = hand_model.synergy_P.to(device=q_mcp.device, dtype=torch.float32)
            
            d = q_mcp - q0
            E_syn_val = ((d - d @ P) ** 2).mean(dim=1)
            E_syn = E_syn_val.to(dtype)
    else:
        E_syn = torch.zeros(B, device=device, dtype=dtype)

    # --------------------------------------------------------
    # Total
    # --------------------------------------------------------
    total = (
        w_fc * E_fc
        + w_dis * E_dis
        + w_pen * E_pen
        + w_pen_max * E_pen_max_local
        + w_spen * E_spen
        + w_joints * E_joints
        + w_opp * E_opp
        + w_syn * E_syn
        + w_thumb_dis * E_thumb_dis
        + w_thumb_cov * E_thumb_cov
        + float(w_hover) * hover
    )

    if verbose:
        return (
            total,
            E_fc, E_dis, E_pen, E_spen, E_joints,
            E_opp, E_syn,
            E_thumb_dis, E_thumb_cov
        )
    return total