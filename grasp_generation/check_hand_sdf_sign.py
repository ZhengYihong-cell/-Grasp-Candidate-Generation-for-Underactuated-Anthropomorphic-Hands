# save as: check_hand_sdf_sign.py   (放 grasp_generation 目录运行)
import torch
import numpy as np
from utils.hand_model import HandModel

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    hand = HandModel(
        mjcf_path='mjcf/o7_right/o7_right_mjcf.xml',
        mesh_path='mjcf/o7_right/meshes',
        contact_points_path='mjcf/o7_right/contact_points_o7.json',
        penetration_points_path='mjcf/o7_right/penetration_points_o7.json',
        n_surface_points=2000,
        device=device
    )

    # -----------------------------
    # 关键：先把 global_translation 等初始化出来
    # O7: hand_pose = [t(3), rot6d(6), joints(17)] => 26
    # rot6d 用单位旋转：[[1,0],[0,1],[0,0]] 展平
    # -----------------------------
    trans = torch.zeros(1, 3, device=device)
    rot6d = torch.tensor([[1, 0, 0, 1, 0, 0]], dtype=torch.float32, device=device)  # identity rot
    joints = torch.zeros(1, 17, device=device)
    hand_pose = torch.cat([trans, rot6d, joints], dim=1)  # (1, 26)

    # 大多数实现是这个名字
    if hasattr(hand, "set_parameters"):
        hand.set_parameters(hand_pose)
    else:
        raise RuntimeError("HandModel 没有 set_parameters()，你把 hand_model.py 里更新运动学的函数名发我，我给你对上。")

    # -----------------------------
    # 1) 手表面点：距离应接近 0
    # -----------------------------
    sp = hand.get_surface_points()     # 期望 (B,N,3)
    if sp.dim() == 2:
        sp = sp.unsqueeze(0)
    d_surf = hand.cal_distance(sp).squeeze(0)   # (N,)
    print("surface points: min/mean/max =",
          float(d_surf.min()), float(d_surf.mean()), float(d_surf.max()))

    # -----------------------------
    # 2) 远离手的点：符号判据最强
    #    如果“外部为负”，这里应明显为负
    # -----------------------------
    p_far = torch.tensor([[[10.0, 0.0, 0.0]]], dtype=torch.float32, device=device)  # (1,1,3)
    d_far = hand.cal_distance(p_far).item()
    print("far point distance =", float(d_far),
          " (expect NEGATIVE if outside-negative; POSITIVE if outside-positive)")

    # -----------------------------
    # 3) 再测一个“稍微远一点但没那么夸张”的点，防止数值饱和
    # -----------------------------
    p_mid = torch.tensor([[[0.5, 0.0, 0.0]]], dtype=torch.float32, device=device)
    d_mid = hand.cal_distance(p_mid).item()
    print("mid point distance =", float(d_mid))

    # 4) 梯度验证：从外部点沿梯度方向走一步，SDF 应该变大（更接近 0 / 甚至转正）
    x = torch.tensor([[0.5, 0.0, 0.0]], device=device, dtype=torch.float32, requires_grad=True).unsqueeze(0)  # (1,1,3)
    d = hand.cal_distance(x)  # (1,1)
    g = torch.autograd.grad(d.sum(), x, create_graph=False)[0]  # (1,1,3)
    g = g / (g.norm(dim=-1, keepdim=True) + 1e-12)

    eps = 0.01
    d0 = d.item()
    d_in  = hand.cal_distance((x + eps * g).detach()).item()
    d_out = hand.cal_distance((x - eps * g).detach()).item()

    print("grad check: d0=", d0, " d_in=", d_in, " d_out=", d_out,
        " (expect d_in > d0 > d_out if outside-negative/inside-positive)")


if __name__ == "__main__":
    main()
