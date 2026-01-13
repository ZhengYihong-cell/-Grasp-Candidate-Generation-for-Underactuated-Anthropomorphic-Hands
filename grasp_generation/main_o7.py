#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
main_o7.py
- Multi-object run
- Save trace: energy + all E_* terms (including E_thumb_dis/E_thumb_cov)
- Save results npy per object

Updated (2026-01-12):
- Add penetration controls: pen_allow / pen_pow / pen_reduce
- Defaults: set weights to your commented "baseline" numbers first,
  then auto-tune w_pen/pen_allow to match fixed E_pen (unless disabled).

"""

import os
import time
import argparse
import shutil
import numpy as np
import torch
from tqdm import tqdm
import math
import transforms3d
import random

from utils.hand_model import HandModel
from utils.object_model import ObjectModel
from utils.initializations import initialize_convex_hull
from utils.energy import cal_energy
from utils.optimizer import Annealing
from utils.rot6d import robust_compute_rotation_matrix_from_ortho6d


def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)
    return p


def has_decomposed(mesh_root: str, obj_code: str) -> bool:
    return os.path.isfile(os.path.join(mesh_root, obj_code, "coacd", "decomposed.obj"))


def _auto_tune_energy_args(args):
    """
    After fixing E_pen (mean/squared), the old w_pen=120 (sum-based intuition) is usually too weak.
    Also thumb_d_target (negative) should be consistent with pen_allow to avoid "thumb wants to press in"
    while penetration punishes it.

    Rules:
    - pen_allow >= |thumb_d_target| (plus small margin)
    - if pen_allow not provided: set to max(|thumb_d_target| + 0.5mm, 1.0mm)
    - if pen_reduce=mean and pen_pow>=2 and w_pen is still the old default (120), bump to 500
    """
    # pen_allow
    if args.pen_allow is None:
        args.pen_allow = max(abs(float(args.thumb_d_target)) + 0.0005, 0.0010)  # >=1.0mm
    else:
        args.pen_allow = float(args.pen_allow)

    # hard clamp to avoid conflict with thumb
    args.pen_allow = max(args.pen_allow, abs(float(args.thumb_d_target)))

    # tune w_pen if user didn't override
    # (we detect "still old default" by exact value 120.0)
    if args.pen_reduce == "mean" and float(args.pen_pow) >= 2.0 and float(args.w_pen) == 120.0:
        args.w_pen = 500.0

    return args


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--gpu", type=str, default="0")

    parser.add_argument("--name", type=str, default="o7_init_sync")

    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--n_iter", type=int, default=4000)

    parser.add_argument("--object_code_list", nargs="+", default=["core-cellphone-1105c21040f11b4aec5c418afd946fad"])
    parser.add_argument("--use_all_objects", action="store_true")
    parser.add_argument("--shuffle_objects", action="store_true")
    parser.add_argument("--max_objects", type=int, default=None)

    # Annealing / optimizer
    parser.add_argument("--switch_possibility", type=float, default=0.5)
    parser.add_argument("--mu", type=float, default=0.98)
    parser.add_argument("--step_size", type=float, default=0.005)
    parser.add_argument("--stepsize_period", type=int, default=50)
    parser.add_argument("--starting_temperature", type=float, default=20.0)
    parser.add_argument("--annealing_period", type=int, default=30)
    parser.add_argument("--temperature_decay", type=float, default=0.998)

    # Init sampling
    parser.add_argument("--n_contact", type=int, default=512)
    parser.add_argument("--jitter_strength", type=float, default=0.1)
    parser.add_argument("--distance_lower", type=float, default=0.02)
    parser.add_argument("--distance_upper", type=float, default=0.15)
    parser.add_argument("--theta_lower", type=float, default=-math.pi / 6)
    parser.add_argument("--theta_upper", type=float, default= math.pi / 6)

    # ---------------------------------------------------------
    # Weights (w_*)  —— 按你注释里的“baseline”做默认值
    # ---------------------------------------------------------
    parser.add_argument("--w_dis", type=float, default=50.0)    # was 50.0 in your file
    parser.add_argument("--w_pen", type=float, default=500.0)    # was 2000.0 in your file
    parser.add_argument("--w_spen", type=float, default=10.0)     # was 10.0 in your file
    parser.add_argument("--w_joints", type=float, default=3.0)
    parser.add_argument("--w_fc", type=float, default=10.0)      # was 10.0 in your file
    parser.add_argument("--w_opp", type=float, default=50.0)     # was 60.0 in your file
    parser.add_argument("--w_syn", type=float, default=20.0)      # was 20.0 in your file

    parser.add_argument("--w_thumb_dis", type=float, default=200.0)  # was 200.0 in your file
    parser.add_argument("--w_thumb_cov", type=float, default=20.0)    # was 10.0 in your file

    # Thumb hyper-params
    parser.add_argument("--thumb_d_target", type=float, default=-0.0005)
    parser.add_argument("--thumb_dis_topk", type=int, default=6)
    parser.add_argument("--thumb_cov_k", type=float, default=150.0)
    parser.add_argument("--thumb_cov_Kmin", type=float, default=3.0)

    # E_dis hyper-params
    parser.add_argument("--edis_topk", type=int, default=4)

    # strict device assert
    parser.add_argument("--strict_device_check", action="store_true",
                        help="Assert device match for cal_distance outputs")

    # ---------------------------------------------------------
    # Penetration controls (NEW) for fixed E_pen
    # ---------------------------------------------------------
    parser.add_argument("--pen_allow", type=float, default=0.0005,
                        help="Allowed penetration depth in meters. None => auto based on |thumb_d_target| + margin.")
    parser.add_argument("--pen_pow", type=float, default=2.0,
                        help="Penalty power: 1=linear, 2=squared (recommended).")
    parser.add_argument("--pen_reduce", type=str, default="sum", choices=["mean", "sum"],
                        help="Reduction for E_pen across surface points. mean is scale-stable.")
    parser.add_argument("--no_auto_tune_energy", action="store_true",
                        help="Disable auto-tuning of w_pen/pen_allow consistency.")

    args = parser.parse_args()

    # Apply auto tune (unless disabled)
    if not args.no_auto_tune_energy:
        args = _auto_tune_energy_args(args)

    os.environ["KMP_DUPLICATE_LIB_OK"] = "True"
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Objects
    this_dir = os.path.dirname(os.path.abspath(__file__))
    meshdata_root = os.path.normpath(os.path.join(this_dir, "..", "data", "meshdata"))

    if args.use_all_objects:
        assert os.path.isdir(meshdata_root), f"找不到 meshdata_root: {meshdata_root}"
        all_dirs = sorted(os.listdir(meshdata_root))
        target_object_codes = [
            d for d in all_dirs
            if os.path.isdir(os.path.join(meshdata_root, d))
            and (not d.startswith("__"))
            and has_decomposed(meshdata_root, d)
        ]
    else:
        target_object_codes = list(args.object_code_list)

    if args.shuffle_objects:
        random.shuffle(target_object_codes)
    if args.max_objects is not None and args.max_objects > 0:
        target_object_codes = target_object_codes[:args.max_objects]

    if len(target_object_codes) == 0:
        raise SystemExit(f"❌ 没找到可用物体：请确认 {meshdata_root} 下物体都存在 coacd/decomposed.obj")

    # Dirs
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    exp_root = os.path.join("..", "data", "experiments", args.name)
    run_dir = ensure_dir(os.path.join(exp_root, "runs", timestamp))
    log_dir = ensure_dir(os.path.join(run_dir, "logs"))
    result_dir = ensure_dir(os.path.join(run_dir, "results"))

    latest_dir = os.path.join(exp_root, "latest")
    if os.path.exists(latest_dir):
        shutil.rmtree(latest_dir)
    ensure_dir(latest_dir)
    ensure_dir(os.path.join(latest_dir, "logs"))
    ensure_dir(os.path.join(latest_dir, "results"))

    weight_dict = dict(
        w_dis=args.w_dis,
        w_pen=args.w_pen,
        w_spen=args.w_spen,
        w_joints=args.w_joints,
        w_fc=args.w_fc,
        w_opp=args.w_opp,
        w_syn=args.w_syn,
        w_thumb_dis=args.w_thumb_dis,
        w_thumb_cov=args.w_thumb_cov,
    )

    param_dict = dict(
        edis_topk=int(args.edis_topk),
        thumb_d_target=float(args.thumb_d_target),
        thumb_dis_topk=int(args.thumb_dis_topk),
        thumb_cov_k=float(args.thumb_cov_k),
        thumb_cov_Kmin=float(args.thumb_cov_Kmin),
        strict_device_check=bool(args.strict_device_check),

        # NEW
        pen_allow=None if args.pen_allow is None else float(args.pen_allow),
        pen_pow=float(args.pen_pow),
        pen_reduce=str(args.pen_reduce),
    )

    with open(os.path.join(run_dir, "output_args.txt"), "w") as f:
        f.write(
            str(args)
            + "\nweights=" + str(weight_dict)
            + "\nparams=" + str(param_dict)
            + "\n"
        )
    shutil.copy2(os.path.join(run_dir, "output_args.txt"), os.path.join(latest_dir, "output_args.txt"))

    print("⏳ Loading Hand Model...")
    hand_model = HandModel(
        mjcf_path="mjcf/o7_right/o7_right_mjcf.xml",
        mesh_path="mjcf/o7_right/meshes",
        contact_points_path="mjcf/o7_right/contact_points_o7.json",
        penetration_points_path="mjcf/o7_right/penetration_points_o7.json",
        n_surface_points=8000,
        device=device,
    )

    object_model = ObjectModel(
        data_root_path="../data/meshdata",
        batch_size_each=args.batch_size,
        num_samples=2000,
        device=device,
    )

    print(f"🚀 Processing {len(target_object_codes)} objects...")

    for obj_idx, obj_code in enumerate(target_object_codes):
        print("\n" + "=" * 60)
        print(f"📦 [{obj_idx + 1}/{len(target_object_codes)}] {obj_code}")
        print("=" * 60)

        object_model.initialize([obj_code])
        initialize_convex_hull(hand_model, object_model, args)

        optimizer = Annealing(hand_model, **{
            "switch_possibility": args.switch_possibility,
            "starting_temperature": args.starting_temperature,
            "temperature_decay": args.temperature_decay,
            "annealing_period": args.annealing_period,
            "step_size": args.step_size,
            "stepsize_period": args.stepsize_period,
            "mu": args.mu,
            "device": device,
        })

        # Init Energy
        (energy,
         E_fc, E_dis, E_pen, E_spen, E_joints,
         E_opp, E_syn,
         E_thumb_dis, E_thumb_cov) = cal_energy(
            hand_model, object_model,
            verbose=True,
            **weight_dict,
            **param_dict
        )
        energy.sum().backward()  # retain_graph not needed here

        history = {k: [] for k in [
            "step", "energy",
            "E_fc", "E_dis", "E_pen", "E_spen", "E_joints",
            "E_opp", "E_syn",
            "E_thumb_dis", "E_thumb_cov"
        ]}

        pbar = tqdm(range(1, args.n_iter + 1), desc=f"Optimizing {obj_code}")
        for step in pbar:
            _ = optimizer.try_step()
            optimizer.zero_grad()

            (new_energy,
             new_E_fc, new_E_dis, new_E_pen, new_E_spen, new_E_joints,
             new_E_opp, new_E_syn,
             new_E_thumb_dis, new_E_thumb_cov) = cal_energy(
                hand_model, object_model,
                verbose=True,
                **weight_dict,
                **param_dict
            )
            new_energy.sum().backward()

            with torch.no_grad():
                accept, _ = optimizer.accept_step(energy, new_energy)

                energy[accept] = new_energy[accept]
                E_fc[accept] = new_E_fc[accept]
                E_dis[accept] = new_E_dis[accept]
                E_pen[accept] = new_E_pen[accept]
                E_spen[accept] = new_E_spen[accept]
                E_joints[accept] = new_E_joints[accept]
                E_opp[accept] = new_E_opp[accept]
                E_syn[accept] = new_E_syn[accept]
                E_thumb_dis[accept] = new_E_thumb_dis[accept]
                E_thumb_cov[accept] = new_E_thumb_cov[accept]

                if step % 50 == 0:
                    history["step"].append(step)
                    history["energy"].append(energy.detach().cpu().numpy())

                    history["E_fc"].append(E_fc.detach().cpu().numpy())
                    history["E_dis"].append(E_dis.detach().cpu().numpy())
                    history["E_pen"].append(E_pen.detach().cpu().numpy())
                    history["E_spen"].append(E_spen.detach().cpu().numpy())
                    history["E_joints"].append(E_joints.detach().cpu().numpy())

                    history["E_opp"].append(E_opp.detach().cpu().numpy())
                    history["E_syn"].append(E_syn.detach().cpu().numpy())

                    history["E_thumb_dis"].append(E_thumb_dis.detach().cpu().numpy())
                    history["E_thumb_cov"].append(E_thumb_cov.detach().cpu().numpy())

                    pbar.set_postfix({
                        "AvgE": f"{energy.mean().item():.4f}",
                        "Pen": f"{E_pen.mean().item():.4f}",
                        "Dis": f"{E_dis.mean().item():.4f}",
                        "Tdis": f"{E_thumb_dis.mean().item():.4f}",
                        "Tcov": f"{E_thumb_cov.mean().item():.4f}",
                    })

        # Save Trace
        trace_path = os.path.join(log_dir, f"energy_trace_{obj_code}_{timestamp}.npz")
        np.savez(
            trace_path,
            weights=weight_dict,
            params=param_dict,
            step=np.array(history["step"], dtype=np.int32),

            energy=np.stack(history["energy"]),

            E_fc=np.stack(history["E_fc"]),
            E_dis=np.stack(history["E_dis"]),
            E_pen=np.stack(history["E_pen"]),
            E_spen=np.stack(history["E_spen"]),
            E_joints=np.stack(history["E_joints"]),

            E_opp=np.stack(history["E_opp"]),
            E_syn=np.stack(history["E_syn"]),

            E_thumb_dis=np.stack(history["E_thumb_dis"]),
            E_thumb_cov=np.stack(history["E_thumb_cov"]),
        )
        shutil.copy2(trace_path, os.path.join(latest_dir, "logs", os.path.basename(trace_path)))

        # Save Results
        translation_names = ["WRJTx", "WRJTy", "WRJTz"]
        rot_names = ["WRJRx", "WRJRy", "WRJRz"]
        full_joint_names = hand_model.full_joint_names

        data_list = []
        full_qpos_tensor = hand_model.get_full_qpos().detach().cpu()
        hand_pose_cpu = hand_model.hand_pose.detach().cpu()

        for j in range(args.batch_size):
            scale = object_model.object_scale_tensor[0][j].item()
            qpos = dict(zip(full_joint_names, full_qpos_tensor[j].tolist()))

            rot_mat = robust_compute_rotation_matrix_from_ortho6d(hand_pose_cpu[j, 3:9].unsqueeze(0))[0]
            euler = transforms3d.euler.mat2euler(rot_mat, axes="sxyz")
            qpos.update(dict(zip(rot_names, euler)))
            qpos.update(dict(zip(translation_names, hand_pose_cpu[j, :3].tolist())))

            data_list.append(dict(
                scale=float(scale),
                qpos=qpos,
                hand_pose=hand_pose_cpu[j].numpy(),

                energy=float(energy[j].item()),
                E_fc=float(E_fc[j].item()),
                E_dis=float(E_dis[j].item()),
                E_pen=float(E_pen[j].item()),
                E_spen=float(E_spen[j].item()),
                E_joints=float(E_joints[j].item()),
                E_opp=float(E_opp[j].item()),
                E_syn=float(E_syn[j].item()),
                E_thumb_dis=float(E_thumb_dis[j].item()),
                E_thumb_cov=float(E_thumb_cov[j].item()),
            ))

        out_npy = os.path.join(result_dir, obj_code + ".npy")
        np.save(out_npy, data_list, allow_pickle=True)
        shutil.copy2(out_npy, os.path.join(latest_dir, "results", obj_code + ".npy"))

        print(f"💾 Results saved: {obj_code}.npy")

    print("\n✅ All done.")


if __name__ == "__main__":
    main()
