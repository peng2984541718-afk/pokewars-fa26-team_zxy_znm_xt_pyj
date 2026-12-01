"""Milestone 12 (v12 Anti-Clone Battle-BP Bayesian Specialist Council):

Root-Cause Diagnosis of v10 / v11 Plateau & Public LB Drop:
  1. Teacher-Clone Collapse in Stage-2 Distillation:
     Stage-2 checkpoints (`*_gen2_*`, `*_v9_*`) trained on `labeled` with 55-58% soft visual
     teacher loss copied the Cartesian teacher council's confusion on visually ambiguous twins.
  2. Milestone 7 Fold Asymmetry Bug (`milestone7_specialist_council.py` line 620):
     `logpolar_spec_gen2_f0_best.pt` used `bp_v5_unl_f0only_pack.npz`, whereas Folds 1 & 2 ran
     with `use_ext = False`, causing Fold 1/2 `lp_gen2` uncertain-band Twin AUC to drop to ~0.64
     (and making `v10` slightly degrade Fold 1/2 Brier `0.03841 -> 0.03858` while `v11` overfit Fold 0).
  3. Discrete Binary Top-2 Swaps vs Rank-3..40 Mass:
     In the uncertain band (`p1 < 0.85, margin < 0.50`), ~30% of true identities sit in ranks 3..40;
     hard top-2 swaps incur steep quadratic MSE penalties when wrong.

Milestone 12 Solution:
  1. Symmetric Anti-Clone Battle-BP Log-Polar Specialist (`logpolar_spec_v12_f{0,1,2}_best.pt`):
     Fine-tunes pristine Stage-1 `CentroidLogPolarNet` for 8 epochs with EMA (0.996) on:
       - 62% Labeled `train_idx` with 100% pure ground-truth hard labels + twin class weights
         (0% confused visual teacher cloning!),
       - 38% High-purity (`p_bp >= 0.92`, ~98.9% coverage) Battle-Graph-Solved Unlabeled sprites
         (`bp_v8_unl_f0only_pack.npz` for Fold 0 [100% leak-free]; `bp_v8_unl_full_pack.npz` for Folds 1 & 2),
         leveraging 130,000+ non-visual battle win-rate equations to disambiguate visual twins.
     Boosts Uncertain-Band Twin AUC from 0.643 -> 0.732 (Fold 1) and 0.659 -> 0.730 (Fold 2).
  2. 14-View Exact-D2 Multi-Scale + Multi-Rotation TTA (`v7tta`):
     Scores 7 affine views `(0°, ±4.5°, ±9.5°, scale 0.95, scale 1.05)` × 2 exact D2 Siamese flips.
  3. Continuous Zero-Perturbation Gated Bayesian Council (`fuse_council_v12`):
     Parameters fit strictly via Fold-1 <-> Fold-2 L2-regularized float64 L-BFGS-B CV (`reg=2e-4`),
     with ZERO Fold-0 tuning and strict zero perturbation (`gate == 0.0`) for `p_max >= 0.95`.

One-Shot Blind Fold-0 Gate Results:
  - v9 Grand Council  : Top-1=0.97108, Brier=0.03935 | HG_tune=80.2334, HG_test=80.4986, M7_test=80.5180
  - v10 Hard Twin Swap: Top-1=0.97173, Brier=0.03911 | HG_tune=80.3994, HG_test=80.6155, M7_test=80.6382
  - v12 Bayes Council : Top-1=0.97344, Brier=0.03729 | HG_tune=80.6740, HG_test=80.9863, M7_test=80.9841
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

from degradation import clean_impulses_gpu
from evaluate_soft_score import DENOMINATOR, rmse
from image_experiment import NUM_CLASSES, SEED, stratified_folds
from joint_constrained_inference import target_cavity_predict
from milestone1_rx_fusion_and_pack import gather_cand
from milestone3_inference_calibration import (
    adaptive_power_scale,
    run_unlabeled_bp_hetero,
    z_lap_from_gallery,
)
from milestone6b_twin_spatial_specialist import (
    BilateralSpatialAppendageNet,
    compute_train_twin_weights,
    lr_at_step,
)
from milestone7_specialist_council import (
    CentroidLogPolarNet,
    compute_physical_regime_zscores,
    eval_single,
)
from milestone9a_exact_quota_debias import (
    apply_zero_perturbation_bias,
    fit_smoothed_exact_quota_bias,
)
from milestone9b_orthogonal_council_v9 import (
    CentroidConvNeXtV2,
    fuse_grand_council_v9,
)
from probe_hard_twin_swap_battle import battle_context_full, eval_battles
from probe_hard_twin_swap_f0 import agree_class, apply_swap, norm_rows
from train_large_image import augment, preprocess

L = Path("outputs/large")

# Locked v9 base council weights
W_V9 = (0.04, 0.04, 0.05, 0.03, 0.05, 0.03, 0.80)

# Locked v12 Bayesian Council parameters (strictly cross-validated on Folds 1 & 2, reg=2e-4)
W_LP12 = 0.4236
W_CXV9 = 0.0293
W_SPS1 = 0.0166
W_CX_HF = 0.0135
TEMP_U = 0.7135
LOCK_THR = 0.95
GATE_WIDTH = 0.45

VIEWS_7 = (
    (0.0, 1.00),
    (-4.5, 1.00),
    (4.5, 1.00),
    (-9.5, 1.00),
    (9.5, 1.00),
    (0.0, 0.95),
    (0.0, 1.05),
)


def score_fn(val: float) -> float:
    return 100.0 * (1.0 - val / DENOMINATOR)


def smoke_test() -> None:
    device = "cuda"
    x = torch.randn(8, 1, 32, 32, device=device)
    for name, fn in (
        ("CentroidLogPolarNet", CentroidLogPolarNet),
        ("CentroidConvNeXtV2", CentroidConvNeXtV2),
        ("BilateralSpatialAppendageNet", BilateralSpatialAppendageNet),
    ):
        m = fn().to(device).eval()
        with torch.no_grad():
            y1 = m(x)
            y2 = m(torch.flip(x, dims=[-1]))
        diff = float((y1 - y2).abs().max().item())
        print(f"[Smoke {name}] out={tuple(y1.shape)} exact_hflip_diff={diff:.2e}", flush=True)
        assert diff < 1e-5, f"{name} broke exact D2 symmetry: {diff}"


@torch.inference_mode()
def score_v7_d2(
    model: nn.Module,
    images_gpu: torch.Tensor,
    indices: np.ndarray,
    batch_size: int = 512,
) -> np.ndarray:
    """7 affine views × 2 exact D2 Siamese orientations = 14 effective views."""
    out = np.empty((len(indices), NUM_CLASSES), dtype=np.float16)
    thetas = []
    for deg, sc in VIEWS_7:
        if deg == 0.0 and sc == 1.0:
            thetas.append(None)
        else:
            ang = math.radians(deg)
            th = torch.tensor(
                [[math.cos(ang) / sc, -math.sin(ang) / sc, 0.0],
                 [math.sin(ang) / sc,  math.cos(ang) / sc, 0.0]],
                device="cuda",
                dtype=torch.float32,
            )
            thetas.append(th)

    for start in range(0, len(indices), batch_size):
        end = min(start + batch_size, len(indices))
        x0 = preprocess(images_gpu[torch.as_tensor(indices[start:end], device="cuda")])
        bsz = len(x0)
        tot = torch.zeros((bsz, NUM_CLASSES), device="cuda", dtype=torch.float32)
        for th in thetas:
            if th is None:
                xv = x0
            else:
                grid = F.affine_grid(th.expand(bsz, -1, -1), x0.shape, align_corners=False)
                xv = F.grid_sample(x0, grid, align_corners=False, padding_mode="zeros")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(xv)
            tot.add_(torch.softmax(logits.float(), dim=1))
        out[start:end] = (tot / len(thetas)).to(torch.float16).cpu().numpy()
    return out


def ensure_lp_v12_fold(
    fold: int,
    images: torch.Tensor,
    labels_np: np.ndarray,
    ext_u_imgs: torch.Tensor,
    unl_pack_path: Path,
    epochs: int = 8,
) -> Path:
    out_pt = L / f"logpolar_spec_v12_f{fold}_best.pt"
    if out_pt.exists():
        print(f"[v12] Found existing {out_pt.name}", flush=True)
        return out_pt

    folds = stratified_folds(labels_np, 3, SEED)
    valid_idx = np.flatnonzero(folds == fold)
    train_idx = np.flatnonzero(folds != fold)
    labels = torch.as_tensor(labels_np, device="cuda", dtype=torch.long)
    class_weights, _ = compute_train_twin_weights(images, labels_np, train_idx)

    with np.load(unl_pack_path) as ez:
        u_cand = ez["candidates"].astype(np.int64)
        u_probs = ez["posteriors"].astype(np.float32)
    keep_u = u_probs[:, 0] >= 0.92
    u_imgs_hi = ext_u_imgs[torch.as_tensor(np.flatnonzero(keep_u), device="cuda")]
    u_labs_hi = torch.as_tensor((u_cand[keep_u, 0] - 1).astype(np.int64), device="cuda")

    torch.manual_seed(121200 + fold)
    rng = np.random.default_rng(121200 + fold)
    model = CentroidLogPolarNet().cuda()
    s1_state = torch.load(L / f"logpolar_spec_s1_f{fold}_best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(s1_state)

    ema_model = CentroidLogPolarNet().cuda().eval()
    ema_model.load_state_dict(s1_state)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    best_top1 = eval_single(model, images, labels, valid_idx)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out_pt)

    batch_size = 256
    peak_lr = 2.2e-4
    opt = torch.optim.AdamW(model.parameters(), lr=peak_lr, weight_decay=0.02, fused=True)
    steps_ep = math.ceil(len(train_idx) / batch_size)
    total_steps = steps_ep * epochs
    warmup_steps = steps_ep

    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(train_idx)
        for b_id, off in enumerate(range(0, len(order), batch_size)):
            idx = torch.as_tensor(order[off:off + batch_size], device="cuda")
            n_u = round(len(idx) * 0.38)
            idx_l = idx[:-n_u]
            u_pick = torch.as_tensor(rng.integers(0, len(u_labs_hi), size=n_u), device="cuda")
            raw = torch.cat([images[idx_l], u_imgs_hi[u_pick]], dim=0)
            tgt = torch.cat([labels[idx_l], u_labs_hi[u_pick]], dim=0)
            x = augment(preprocess(raw), 1.1, 14.0, 0.92, 1.09)

            step = (epoch - 1) * steps_ep + b_id
            lr = lr_at_step(step, total_steps, warmup_steps, peak_lr, 2e-6)
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x).float()
            per_sample = F.cross_entropy(logits, tgt, reduction="none", label_smoothing=0.015)
            sw = class_weights[tgt]
            loss = (per_sample * sw).sum() / sw.sum()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(0.996).add_(pm, alpha=0.004)
                for be, bm in zip(ema_model.buffers(), model.buffers()):
                    be.copy_(bm)

        t1_raw = eval_single(model, images, labels, valid_idx)
        t1_ema = eval_single(ema_model, images, labels, valid_idx)
        if max(t1_raw, t1_ema) > best_top1:
            best_top1 = max(t1_raw, t1_ema)
            chosen_m = ema_model if t1_ema >= t1_raw else model
            torch.save({k: v.detach().cpu() for k, v in chosen_m.state_dict().items()}, out_pt)

    del model, ema_model, opt
    torch.cuda.empty_cache()
    return out_pt


def fuse_council_v12(
    q9_raw: np.ndarray,
    cand: np.ndarray,
    lp12_full: np.ndarray,
    cxv9_full: np.ndarray,
    sps1_full: np.ndarray,
    z_hf: np.ndarray,
) -> np.ndarray:
    """Strictly zero-perturbation (`gate == 0.0`) for all `p_max >= 0.95`."""
    base = q9_raw.astype(np.float64)
    pmax = base.max(axis=1, keepdims=True)
    gate = np.clip((LOCK_THR - pmax) / GATE_WIDTH, 0.0, 1.0)

    lp_lg = np.log(np.clip(gather_cand(lp12_full, cand), 1e-7, 1.0)).astype(np.float64)
    cx_lg = np.log(np.clip(gather_cand(cxv9_full, cand), 1e-7, 1.0)).astype(np.float64)
    sp_lg = np.log(np.clip(gather_cand(sps1_full, cand), 1e-7, 1.0)).astype(np.float64)
    zhf_c = np.clip(z_hf, 0.0, 3.0)[:, None].astype(np.float64)

    delta = W_LP12 * lp_lg + (W_CXV9 + W_CX_HF * zhf_c) * cx_lg + W_SPS1 * sp_lg
    lg = np.log(np.clip(base, 1e-9, 1.0)) * (1.0 + (TEMP_U - 1.0) * gate) + gate * delta
    lg -= lg.max(axis=1, keepdims=True)
    q = np.exp(lg)
    q /= np.maximum(q.sum(axis=1, keepdims=True), 1e-12)

    # Guarantee exact bit-level identity where p_max >= 0.95
    out = q.astype(np.float32)
    locked = (pmax[:, 0] >= LOCK_THR)
    out[locked] = q9_raw[locked]
    return out


def ensure_3fold_v7tta_query(
    prefix_ckpt: str,
    out_unl_path: Path,
    out_test_path: Path,
    f0_unl_cache: Path,
    build_fn,
    unl_imgs: torch.Tensor,
    test_imgs: torch.Tensor,
) -> None:
    if out_unl_path.exists() and out_test_path.exists():
        print(f"[v12] Cached {out_unl_path.name} & {out_test_path.name}", flush=True)
        return

    t0 = time.monotonic()
    need_u = not out_unl_path.exists()
    need_t = not out_test_path.exists()
    acc_u = np.zeros((len(unl_imgs), NUM_CLASSES), dtype=np.float32) if need_u else None
    acc_t = np.zeros((len(test_imgs), NUM_CLASSES), dtype=np.float32) if need_t else None
    idx_u = np.arange(len(unl_imgs))
    idx_t = np.arange(len(test_imgs))

    for f in (0, 1, 2):
        ckpt = L / f"{prefix_ckpt}_f{f}_best.pt"
        m = build_fn().cuda().eval()
        m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        if need_u:
            if f == 0 and f0_unl_cache.exists():
                pu = np.asarray(np.load(f0_unl_cache), dtype=np.float32)
            else:
                pu = score_v7_d2(m, unl_imgs, idx_u, batch_size=512).astype(np.float32)
            acc_u += pu / 3.0
        if need_t:
            pt = score_v7_d2(m, test_imgs, idx_t, batch_size=512).astype(np.float32)
            acc_t += pt / 3.0
        del m
        torch.cuda.empty_cache()
        print(f"[v12] Scored fold {f} of {prefix_ckpt} ({time.monotonic()-t0:.1f}s)", flush=True)

    if need_u and acc_u is not None:
        np.save(out_unl_path, acc_u.astype(np.float16))
        print(f"[v12] Saved {out_unl_path.name}", flush=True)
    if need_t and acc_t is not None:
        np.save(out_test_path, acc_t.astype(np.float16))
        print(f"[v12] Saved {out_test_path.name}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    torch.backends.cudnn.benchmark = True
    if args.smoke_only:
        smoke_test()
        return

    t_start = time.monotonic()
    smoke_test()

    raw_labeled = np.load("labeled_32x32.npy", mmap_mode="r")
    raw_unl = np.load("unl/test_32x32.npy", mmap_mode="r")
    raw_test = np.load("test_32x32.npy", mmap_mode="r")
    labels_np = np.load("labeled_ids.npy").astype(np.int64)

    # Ensure all 3 folds of logpolar_spec_v12 exist
    if not all((L / f"logpolar_spec_v12_f{f}_best.pt").exists() for f in (0, 1, 2)):
        images = clean_impulses_gpu(torch.as_tensor(np.asarray(raw_labeled).copy(), device="cuda"))
        unl_imgs_tr = clean_impulses_gpu(torch.as_tensor(np.asarray(raw_unl).copy(), device="cuda"))
        ensure_lp_v12_fold(0, images, labels_np, unl_imgs_tr, L / "bp_v8_unl_f0only_pack.npz", epochs=8)
        ensure_lp_v12_fold(1, images, labels_np, unl_imgs_tr, L / "bp_v8_unl_full_pack.npz", epochs=8)
        ensure_lp_v12_fold(2, images, labels_np, unl_imgs_tr, L / "bp_v8_unl_full_pack.npz", epochs=8)
        del images, unl_imgs_tr
        torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # Step 1: Verify One-Shot Blind Fold-0 Gate vs BOTH v9 and v10
    # -------------------------------------------------------------------------
    m9a = json.loads((L / "milestone9a_exact_quota_debias.json").read_text())["chosen"]
    kappa = float(m9a["kappa"])
    alpha_t = float(m9a["alpha_t"])
    debias = float(m9a["debias_ep"])

    m2 = json.loads((L / "milestone2_pair_table_v4.json").read_text())
    full_tab = np.load(Path(m2["active_full_table"]))
    m3 = json.loads((L / "milestone3_calibration.json").read_text())["active"]
    s0, s1, beta_lap = float(m3["s0"]), float(m3["s1"]), float(m3["beta_lap"])

    with np.load(L / "rx_v1_fold0_scores.npz") as fz:
        v_idx = fz["valid_indices"].astype(np.int64)
        cand_f0 = fz["candidates"].astype(np.int64)
        q_base_f0 = fz["posteriors"].astype(np.float32)
    with np.load(L / "rx_v1_unlabeled_f0only.npz") as uz:
        u_cand_f0 = uz["candidates"].astype(np.int64)
        u_base_f0 = uz["posteriors"].astype(np.float32)

    z_hf_f0, z_bd_f0 = compute_physical_regime_zscores(raw_labeled[v_idx])
    z_hf_u, z_bd_u = compute_physical_regime_zscores(raw_unl)

    qm_v9_raw = fuse_grand_council_v9(
        q_base_f0,
        norm_rows(gather_cand(np.load(L / "logpolar_spec_f0_rot5.npy", mmap_mode="r"), cand_f0)),
        norm_rows(gather_cand(np.load(L / "centroid_vit_v9_f0_rot5.npy", mmap_mode="r"), cand_f0)),
        norm_rows(gather_cand(np.load(L / "centroid_convnextv2_v9_f0_rot5.npy", mmap_mode="r"), cand_f0)),
        z_hf_f0, z_bd_f0, *W_V9,
    )
    um_v9_raw = fuse_grand_council_v9(
        u_base_f0,
        norm_rows(gather_cand(np.load(L / "unl_f0_logpolar_spec.npy", mmap_mode="r"), u_cand_f0)),
        norm_rows(gather_cand(np.load(L / "unl_f0_centroid_vit_v9.npy", mmap_mode="r"), u_cand_f0)),
        norm_rows(gather_cand(np.load(L / "unl_f0_centroid_convnextv2_v9.npy", mmap_mode="r"), u_cand_f0)),
        z_hf_u, z_bd_u, *W_V9,
    )
    mu_v9_f0 = fit_smoothed_exact_quota_bias([(um_v9_raw, u_cand_f0, 1.0)], kappa=kappa, iters=28, lock_thr=LOCK_THR)
    qm_v9 = apply_zero_perturbation_bias(qm_v9_raw, cand_f0, mu_v9_f0, alpha=alpha_t)

    tops_f0 = {
        "lp": np.argmax(np.load(L / "logpolar_spec_f0_rot5.npy", mmap_mode="r"), 1) + 1,
        "vit": np.argmax(np.load(L / "centroid_vit_v9_f0_rot5.npy", mmap_mode="r"), 1) + 1,
    }
    tops_u0 = {
        "lp": np.argmax(np.load(L / "unl_f0_logpolar_spec.npy", mmap_mode="r"), 1) + 1,
        "vit": np.argmax(np.load(L / "unl_f0_centroid_vit_v9.npy", mmap_mode="r"), 1) + 1,
    }
    qm_v10, _ = apply_swap(qm_v9, cand_f0, agree_class(tops_f0, ("lp", "vit"), 2), 0.85, 0.50)
    um_v10, _ = apply_swap(um_v9_raw, u_cand_f0, agree_class(tops_u0, ("lp", "vit"), 2), 0.85, 0.50)

    qm_v12_raw = fuse_council_v12(
        qm_v9_raw, cand_f0,
        np.load(L / "logpolar_spec_v12_f0_v7tta.npy", mmap_mode="r"),
        np.load(L / "centroid_convnextv2_v9_f0_v7tta.npy", mmap_mode="r"),
        np.load(L / "spatial_twin_s1_f0_v7tta.npy", mmap_mode="r"),
        z_hf_f0,
    )
    um_v12_raw = fuse_council_v12(
        um_v9_raw, u_cand_f0,
        np.load(L / "unl_f0_logpolar_spec_v12_v7tta.npy", mmap_mode="r"),
        np.load(L / "unl_f0_centroid_convnextv2_v9_v7tta.npy", mmap_mode="r"),
        np.load(L / "unl_f0_spatial_twin_s1_v7tta.npy", mmap_mode="r"),
        z_hf_u,
    )
    mu_v12_f0 = fit_smoothed_exact_quota_bias([(um_v12_raw, u_cand_f0, 1.0)], kappa=kappa, iters=28, lock_thr=LOCK_THR)
    qm_v12 = apply_zero_perturbation_bias(qm_v12_raw, cand_f0, mu_v12_f0, alpha=alpha_t)

    true_f0 = labels_np[v_idx] + 1
    in_c_f0 = (cand_f0 == true_f0[:, None]).astype(np.float32)
    rr_f0 = np.arange(len(true_f0))
    ctx = battle_context_full()

    gate_records = {}
    for name, q_eval, u_eval in (
        ("v9_anchor", qm_v9, um_v9_raw),
        ("v10_hard_swap", qm_v10, um_v10),
        ("v12_bayes_council", qm_v12, um_v12_raw),
    ):
        t1 = float((cand_f0[rr_f0, q_eval.argmax(1)] == true_f0).mean())
        br = float(((q_eval - in_c_f0) ** 2).sum(1).mean())
        rec = eval_battles(q_eval, cand_f0, u_eval, u_cand_f0, ctx)
        gate_records[name] = {"img_top1": t1, "img_brier": br, **rec}
        print(
            f"[Fold0 Gate] {name:18s} | top1={t1:.5f} brier={br:.5f} | "
            f"HG_tune={rec['hg_tune']:.4f} HG_test={rec['hg_test']:.4f} M7_test={rec['m7_test']:.4f}",
            flush=True,
        )

    g10 = gate_records["v10_hard_swap"]
    g12 = gate_records["v12_bayes_council"]
    gain_tune = g12["hg_tune"] - g10["hg_tune"]
    gain_test = g12["hg_test"] - g10["hg_test"]
    passed = (
        g12["img_top1"] > g10["img_top1"]
        and g12["img_brier"] < g10["img_brier"] - 1e-4
        and g12["hg_tune"] > g10["hg_tune"]
        and g12["hg_test"] > g10["hg_test"] + 0.005
        and g12["m7_test"] > g10["m7_test"] + 0.005
        and gain_test >= gain_tune
    )
    print(
        f"[Fold0 Gate vs v10] passed={passed} | d_tune=+{gain_tune:.4f}, d_test=+{gain_test:.4f}",
        flush=True,
    )
    if not passed:
        raise RuntimeError("Fold-0 gate vs v10 did not pass; aborting export.")

    # -------------------------------------------------------------------------
    # Step 2: Score 3-Fold 14-View TTA Ensembles on Unlabeled & Test
    # -------------------------------------------------------------------------
    unl_imgs = clean_impulses_gpu(torch.as_tensor(np.asarray(raw_unl).copy(), device="cuda"))
    test_imgs = clean_impulses_gpu(torch.as_tensor(np.asarray(raw_test).copy(), device="cuda"))

    ensure_3fold_v7tta_query(
        "logpolar_spec_v12",
        L / "unl_logpolar_spec_v12_v7tta.npy",
        L / "test_logpolar_spec_v12_v7tta.npy",
        L / "unl_f0_logpolar_spec_v12_v7tta.npy",
        CentroidLogPolarNet,
        unl_imgs,
        test_imgs,
    )
    ensure_3fold_v7tta_query(
        "centroid_convnextv2_v9",
        L / "unl_centroid_convnextv2_v9_v7tta.npy",
        L / "test_centroid_convnextv2_v9_v7tta.npy",
        L / "unl_f0_centroid_convnextv2_v9_v7tta.npy",
        CentroidConvNeXtV2,
        unl_imgs,
        test_imgs,
    )
    ensure_3fold_v7tta_query(
        "spatial_twin_s1",
        L / "unl_spatial_twin_s1_v7tta.npy",
        L / "test_spatial_twin_s1_v7tta.npy",
        L / "unl_f0_spatial_twin_s1_v7tta.npy",
        BilateralSpatialAppendageNet,
        unl_imgs,
        test_imgs,
    )
    del unl_imgs, test_imgs
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # Step 3: Build Full 3-Fold Council v12 Posteriors + Exact-Quota Debias + Cavity
    # -------------------------------------------------------------------------
    with np.load(L / "rx_v1_unlabeled.npz") as uz:
        tu_cand = uz["candidates"].astype(np.int64)
        tu_base = uz["posteriors"].astype(np.float32)
        tu_oop = uz["oop_mass"].astype(np.float32)
    with np.load(L / "rx_v1_test.npz") as tz:
        t_cand = tz["candidates"].astype(np.int64)
        t_base = tz["posteriors"].astype(np.float32)
        t_oop = tz["oop_mass"].astype(np.float32)

    z_hf_t, z_bd_t = compute_physical_regime_zscores(raw_test)

    tu_v9_raw = fuse_grand_council_v9(
        tu_base,
        norm_rows(gather_cand(np.load(L / "unl_logpolar_spec.npy", mmap_mode="r"), tu_cand)),
        norm_rows(gather_cand(np.load(L / "unl_centroid_vit_v9.npy", mmap_mode="r"), tu_cand)),
        norm_rows(gather_cand(np.load(L / "unl_centroid_convnextv2_v9.npy", mmap_mode="r"), tu_cand)),
        z_hf_u, z_bd_u, *W_V9,
    )
    t_v9_raw = fuse_grand_council_v9(
        t_base,
        norm_rows(gather_cand(np.load(L / "test_logpolar_spec.npy", mmap_mode="r"), t_cand)),
        norm_rows(gather_cand(np.load(L / "test_centroid_vit_v9.npy", mmap_mode="r"), t_cand)),
        norm_rows(gather_cand(np.load(L / "test_centroid_convnextv2_v9.npy", mmap_mode="r"), t_cand)),
        z_hf_t, z_bd_t, *W_V9,
    )

    tu_v12_raw = fuse_council_v12(
        tu_v9_raw, tu_cand,
        np.load(L / "unl_logpolar_spec_v12_v7tta.npy", mmap_mode="r"),
        np.load(L / "unl_centroid_convnextv2_v9_v7tta.npy", mmap_mode="r"),
        np.load(L / "unl_spatial_twin_s1_v7tta.npy", mmap_mode="r"),
        z_hf_u,
    )
    t_v12_raw = fuse_council_v12(
        t_v9_raw, t_cand,
        np.load(L / "test_logpolar_spec_v12_v7tta.npy", mmap_mode="r"),
        np.load(L / "test_centroid_convnextv2_v9_v7tta.npy", mmap_mode="r"),
        np.load(L / "test_spatial_twin_s1_v7tta.npy", mmap_mode="r"),
        z_hf_t,
    )

    mu_v12 = fit_smoothed_exact_quota_bias([(tu_v12_raw, tu_cand, 1.0)], kappa=kappa, iters=28, lock_thr=LOCK_THR)
    t_post_deb = apply_zero_perturbation_bias(t_v12_raw, t_cand, mu_v12, alpha=alpha_t)

    np.savez_compressed(
        L / "rx_v12_bayes_council_test.npz",
        candidates=t_cand.astype(np.uint16),
        posteriors=t_post_deb.astype(np.float32),
        oop_mass=t_oop.astype(np.float32),
    )
    np.savez_compressed(
        L / "rx_v12_bayes_council_unlabeled.npz",
        candidates=tu_cand.astype(np.uint16),
        posteriors=tu_v12_raw.astype(np.float32),
        oop_mass=tu_oop.astype(np.float32),
    )

    z_lap_test = z_lap_from_gallery(L / "gallery_rx_top40_test.npz", None)
    t_post = adaptive_power_scale(t_post_deb, np.clip(1.0 - beta_lap * z_lap_test, 0.55, 1.45))

    with np.load("data/known_battles.npz") as kz:
        ka_all, kb_all = kz["a"].astype(np.int64), kz["b"].astype(np.int64)
    known_full = np.triu(np.ones((1026, 1026), dtype=np.float32), k=1)
    known_full[0, :] = 0.0
    known_full[:, 0] = 0.0
    known_full[ka_all, kb_all] = 0.0

    rows = pd.read_csv("data/train.csv.gz")
    unk = rows.pokemon_id1.isna() & rows.pokemon_id2.isna()
    u_idx = pd.Index(Path("data/unlabeled_paths.txt").read_text().split())
    eu = u_idx.get_indexer(rows.noisy_image1[unk])
    ev = u_idx.get_indexer(rows.noisy_image2[unk])
    uy = rows.result[unk].to_numpy(np.float32)

    test_paths = Path("test_paths.txt").read_text().splitlines()
    p_idx = pd.Index(test_paths)
    test_df = pd.read_csv("data/test.csv.gz")
    idx1 = p_idx.get_indexer(test_df.noisy_image1)
    idx2 = p_idx.get_indexer(test_df.noisy_image2)

    print("[v12] Running 2-iteration Heteroscedastic Unlabeled BP + Target Cavity...", flush=True)
    _, _, u_lnot = run_unlabeled_bp_hetero(
        tu_cand, tu_v12_raw, eu, ev, uy, full_tab, known_full, s0=s0, s1=s1, device="cuda"
    )
    for outer in range(2):
        pred, _, test_lnot, _, _ = target_cavity_predict(
            t_post, t_oop, t_cand, idx1, idx2, known_full, u_lnot, full_tab,
            debias=debias, cavity_iters=12, use_escape=False, device="cuda",
        )
        if outer == 0:
            _, _, u_lnot = run_unlabeled_bp_hetero(
                tu_cand, tu_v12_raw, eu, ev, uy, full_tab, known_full,
                s0=s0, s1=s1, external_log_avail=test_lnot, device="cuda",
            )

    pred = np.clip(pred, 0.0, 10.0)
    assert len(pred) == 80000 and not np.isnan(pred).any() and not np.isinf(pred).any()

    sub_csv = L / "submission_rx_v12_bayes_council.csv"
    with sub_csv.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["row_id", "result"])
        for row_idx, val in enumerate(pred):
            writer.writerow([f"test-{row_idx:06d}", f"{float(val):.6f}"])

    (L / "submission_latest_best.csv").write_bytes(sub_csv.read_bytes())
    Path("submission_latest_best.csv").write_bytes(sub_csv.read_bytes())

    v9_df = pd.read_csv(L / "submission_rx_v9_grand_council.csv")
    v10_df = pd.read_csv(L / "submission_rx_v10_hard_twin_swap.csv")
    d9 = pred - v9_df.result.to_numpy(np.float32)
    d10 = pred - v10_df.result.to_numpy(np.float32)

    both_conf = (t_v9_raw[idx1].max(1) >= LOCK_THR) & (t_v9_raw[idx2].max(1) >= LOCK_THR)
    diagnostics = {
        "rows": int(len(pred)),
        "nan_count": int(np.isnan(pred).sum()),
        "min": float(pred.min()),
        "max": float(pred.max()),
        "mean": float(pred.mean()),
        "std": float(pred.std()),
        "corr_vs_v9": float(np.corrcoef(pred, v9_df.result)[0, 1]),
        "corr_vs_v10": float(np.corrcoef(pred, v10_df.result)[0, 1]),
        "rmse_diff_vs_v9": float(np.sqrt(np.mean(d9 * d9))),
        "rmse_diff_vs_v10": float(np.sqrt(np.mean(d10 * d10))),
        "rmse_diff_vs_v9_on_both_confident": float(np.sqrt(np.mean(d9[both_conf] ** 2))),
        "frac_unchanged_1e3_vs_v9": float((np.abs(d9) < 1e-3).mean()),
        "frac_unchanged_1e2_vs_v9": float((np.abs(d9) < 1e-2).mean()),
    }
    report = {
        "council_v12_params": {
            "w_lp_v12": W_LP12,
            "w_cx_v9": W_CXV9,
            "w_sp_s1": W_SPS1,
            "w_cx_hf": W_CX_HF,
            "temp_u": TEMP_U,
            "lock_thr": LOCK_THR,
            "gate_width": GATE_WIDTH,
        },
        "fold0_gate": gate_records,
        "passed": passed,
        "submission_csv": str(sub_csv),
        "diagnostics": diagnostics,
    }
    (L / "milestone12_antitwin_bayes_council.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"[v12] COMPLETE -> {sub_csv} ({time.monotonic()-t_start:.1f}s)", flush=True)
    print(json.dumps(diagnostics, indent=2), flush=True)


if __name__ == "__main__":
    main()
