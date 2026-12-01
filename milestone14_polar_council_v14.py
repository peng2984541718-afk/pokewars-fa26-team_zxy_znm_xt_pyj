"""Milestone 14 (v14 Anti-Clone Battle-BP Repaired Specialists + High-Res PolarConvNeXtV2 Council):

Builds directly on Milestone 12 (`81.96181` Public LB), keeping the 100% unchanged v12 battle
inference engine (`1.0 - beta_lap * z_lap`, `debias=0.90`, `s0, s1 = m3`, `outer=2`) and adding
pure orthogonal visual signal along two axes:

  1. Repaired Sorted `bp_v12` Anti-Clone Battle-BP Retraining (`lp_v14`, `cx_v14`, `vit_v14`):
     - Fixes the unsorted-column-0 bug in `bp_v8_unl_*_pack.npz`, which previously discarded
       617 (Fold-0-only) / 569 (Full) visually misranked unlabeled sprites whose true twin
       species was solved to `>= 0.92` certainty by the 79,200 battle win-rate equations.
     - Fine-tunes pristine Stage-1 `CentroidLogPolarNet`, `CentroidConvNeXtV2`, and
       `CentroidRelPosViT` on 62% pure ground-truth `labeled` + 38% sorted `bp_v12` (`0%`
       confused visual teacher cloning!), with `1.5x` sample weight on visually uncertain
       (`p_vis < 0.85`) battle-rescued (`p_bp >= 0.95`) unlabeled sprites.

  2. High-Resolution Orthogonal Polar Specialist (`PolarConvNeXtV2`, `56 x 36` Polar Manifold):
     - Warps 32x32 sprites around their soft foreground centroid onto a `56 x 36` `(theta, log r)`
       manifold (`1.75x` supersampled) with radial derivative `dI / d(log r)` + `log r` channels.
     - Processes with periodic circular-theta `7 x 5` large-kernel ConvNeXt-V2 blocks + `FastGRN2d`.
     - Pools via exact continuous-rotation-invariant Angular Fourier Harmonic Magnitudes
       `|rFFT_theta(h)|(k=0..6)` across radial shells + Exact-D2 Siamese `7 x 9` Polar Grid Head.
     - Follows strict Fold-1 pilot gate: trains Fold 1 first (`26` Stage-1 epochs + `8` Stage-2
       Anti-Clone `bp_v12` epochs); trains Folds 2 & 0 only if Fold-1 Uncertain-Band Twin AUC
       and L-BFGS-B CV confirm positive orthogonal value alongside `lp_v14`.

  3. Zero-Leakage Fold-1 <-> Fold-2 CV Fusion & Strict One-Shot Blind Fold-0 Gate:
     - Fusion parameters fit strictly via Fold-1 <-> Fold-2 L2-regularized float64 L-BFGS-B CV.
     - Strictly `gate == 0.0` (exact bit-level identity) for `p_max >= 0.95`.
     - Requires simultaneous improvement over `v12` on Fold-0 `img_top1`, `img_brier`,
       `HG_tune`, `HG_test` (`+0.005`), and `M7_test` (`+0.005`) before updating `submission_latest_best.csv`.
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
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
import torch
from torch import nn
import torch.nn.functional as F

from degradation import clean_impulses_gpu
from evaluate_soft_score import DENOMINATOR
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
    CentroidRelPosViT,
    DropPath,
    fuse_grand_council_v9,
)
from milestone12_antitwin_bayes_council import (
    GATE_WIDTH,
    LOCK_THR,
    W_V9,
    fuse_council_v12,
    score_v7_d2,
)
from mix_distill_posteriors import fuse_posteriors
from probe_hard_twin_swap_battle import battle_context_full, eval_battles
from probe_hard_twin_swap_f0 import norm_rows
from train_large_image import augment, preprocess

L = Path("outputs/large")


# =============================================================================
# High-Resolution 56x36 PolarConvNeXtV2 + Angular Fourier Harmonic Specialist
# =============================================================================

class FastGRN2d(nn.Module):
    """Memory-bandwidth-optimized Global Response Normalization over (H, W)."""
    def __init__(self, channels: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gx = (x * x).mean(dim=(2, 3), keepdim=True).float().add(1e-6).sqrt()
        nx = (gx / (gx.mean(dim=1, keepdim=True) + 1e-6)).to(x.dtype)
        return x + x * (nx * self.gamma.to(x.dtype)) + self.beta.to(x.dtype)


class CircularPolarConvNeXtBlock(nn.Module):
    """7x5 large-kernel block on (Theta, LogR): exact periodic wrap along Theta,
    replicate boundary along LogR."""
    def __init__(
        self,
        dim: int,
        k_theta: int = 7,
        k_r: int = 5,
        mlp_ratio: int = 3,
        drop_path: float = 0.0,
    ):
        super().__init__()
        self.pt = k_theta // 2
        self.pr = k_r // 2
        self.dw = nn.Conv2d(dim, dim, (k_theta, k_r), padding=0, groups=dim, bias=False)
        self.norm = nn.BatchNorm2d(dim)
        hid = dim * mlp_ratio
        self.pw1 = nn.Conv2d(dim, hid, 1)
        self.grn = FastGRN2d(hid)
        self.pw2 = nn.Conv2d(hid, dim, 1)
        self.dp = DropPath(drop_path)

    def _pad(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.cat([x[:, :, -self.pt :, :], x, x[:, :, : self.pt, :]], dim=2)
        return F.pad(x, (self.pr, self.pr, 0, 0), mode="replicate")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(self.dw(self._pad(x)))
        h = F.gelu(self.pw1(h))
        h = self.grn(h)
        h = self.pw2(h)
        return x + self.dp(h)


class PolarConvNeXtV2(nn.Module):
    """56x36 Centroid Log-Polar ConvNeXt-V2 + Exact Rotation-Invariant Angular Fourier
    Harmonic Magnitudes (k=0..6) + Exact-D2 Siamese Polar Grid Head."""
    def __init__(
        self,
        n_theta: int = 56,
        n_rad: int = 36,
        widths: tuple[int, int, int] = (88, 176, 304),
        depths: tuple[int, int, int] = (2, 4, 4),
        n_harm: int = 6,
    ):
        super().__init__()
        self.n_theta = n_theta
        self.n_rad = n_rad
        self.n_harm = n_harm

        theta = torch.linspace(-math.pi, math.pi * (1.0 - 2.0 / n_theta), n_theta)
        log_r = torch.linspace(math.log(0.045), math.log(1.14), n_rad)
        r = torch.exp(log_r)
        self.register_buffer(
            "dx", torch.cos(theta).view(1, n_theta, 1) * r.view(1, 1, n_rad), persistent=False
        )
        self.register_buffer(
            "dy", torch.sin(theta).view(1, n_theta, 1) * r.view(1, 1, n_rad), persistent=False
        )
        self.register_buffer(
            "r_chan",
            ((log_r - log_r.mean()) / log_r.std())
            .view(1, 1, 1, n_rad)
            .expand(1, 1, n_theta, n_rad),
            persistent=False,
        )
        self.register_buffer(
            "grid_y", torch.linspace(-1.0, 1.0, 32).view(1, 1, 32, 1), persistent=False
        )
        self.register_buffer(
            "grid_x", torch.linspace(-1.0, 1.0, 32).view(1, 1, 1, 32), persistent=False
        )

        self.stem = nn.Sequential(
            nn.Conv2d(3, widths[0], 3, padding=0, bias=False),
            nn.BatchNorm2d(widths[0]),
            nn.GELU(),
        )
        dpr = torch.linspace(0.0, 0.12, sum(depths)).tolist()
        cur = 0
        self.stage1 = nn.Sequential(
            *[CircularPolarConvNeXtBlock(widths[0], 7, 5, 3, dpr[cur + i]) for i in range(depths[0])]
        )
        cur += depths[0]
        self.down2 = nn.Sequential(
            nn.BatchNorm2d(widths[0]),
            nn.Conv2d(widths[0], widths[1], 2, stride=2, bias=False),
        )
        self.stage2 = nn.Sequential(
            *[CircularPolarConvNeXtBlock(widths[1], 7, 5, 3, dpr[cur + i]) for i in range(depths[1])]
        )
        cur += depths[1]
        self.down3 = nn.Sequential(
            nn.BatchNorm2d(widths[1]),
            nn.Conv2d(widths[1], widths[2], 2, stride=2, bias=False),
        )
        self.stage3 = nn.Sequential(
            *[CircularPolarConvNeXtBlock(widths[2], 7, 5, 3, dpr[cur + i]) for i in range(depths[2])]
        )
        self.norm = nn.BatchNorm2d(widths[2])

        self.harm_proj = nn.Sequential(
            nn.Conv1d(widths[2] * (n_harm + 2), 224, 1, bias=False),
            nn.BatchNorm1d(224),
            nn.SiLU(inplace=True),
        )
        self.polar_proj = nn.Sequential(
            nn.Conv2d(widths[2], 28, 1, bias=False),
            nn.BatchNorm2d(28),
            nn.SiLU(inplace=True),
        )
        feat_dim = 224 * 9 + 2 * (28 * 7 * 9)  # 2016 + 3528 = 5544
        self.classifier = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(0.26),
            nn.Linear(feat_dim, 1536, bias=False),
            nn.BatchNorm1d(1536),
            nn.SiLU(inplace=True),
            nn.Dropout(0.18),
            nn.Linear(1536, NUM_CLASSES),
        )

    @staticmethod
    def _pad3x3_polar(x: torch.Tensor) -> torch.Tensor:
        x = torch.cat([x[:, :, -1:, :], x, x[:, :, :1, :]], dim=2)
        return F.pad(x, (1, 1, 0, 0), mode="replicate")

    def _warp_polar(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        lum = x.mean(dim=1, keepdim=True).float()
        bg = (
            torch.cat(
                [lum[:, :, 0, :], lum[:, :, -1, :], lum[:, :, :, 0], lum[:, :, :, -1]], dim=-1
            )
            .median(dim=-1)
            .values.view(b, 1, 1, 1)
        )
        sal = (lum - bg).abs().pow(1.5) + 1e-3
        sal = sal / sal.sum(dim=(2, 3), keepdim=True)
        cx = (sal * self.grid_x).sum(dim=(2, 3)).clamp(-0.22, 0.22)
        cy = (sal * self.grid_y).sum(dim=(2, 3)).clamp(-0.22, 0.22)

        grid = torch.stack([cx.view(b, 1, 1) + self.dx, cy.view(b, 1, 1) + self.dy], dim=-1)
        polar = F.grid_sample(lum, grid, mode="bilinear", padding_mode="border", align_corners=True)
        dr = F.pad(polar[:, :, :, 1:] - polar[:, :, :, :-1], (1, 0, 0, 0), mode="replicate")
        rc = self.r_chan.expand(b, -1, -1, -1)
        return torch.cat([polar, dr, rc], dim=1).to(x.dtype)

    def _encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        p = self._warp_polar(x)
        h = self.stem(self._pad3x3_polar(p))
        h = self.stage1(h)
        h = self.stage2(self.down2(h))
        h = F.gelu(self.norm(self.stage3(self.down3(h))))  # (B, 304, 14, 9)

        hf = h.float()
        spec = torch.fft.rfft(hf, dim=2, norm="ortho")[:, :, : self.n_harm + 1, :]
        harm_mag = torch.sqrt(spec.real.square() + spec.imag.square() + 1e-6)
        r_std = (hf.var(dim=2, unbiased=False) + 1e-5).sqrt().unsqueeze(2)
        ring_in = torch.cat([harm_mag, r_std], dim=2).flatten(1, 2)
        rings = self.harm_proj(ring_in.to(h.dtype)).flatten(1)

        grid7x9 = F.adaptive_avg_pool2d(self.polar_proj(h), (7, 9)).flatten(1)
        return rings, grid7x9

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ra, ga = self._encode(x)
        rb, gb = self._encode(torch.flip(x, dims=[-1]))
        return self.classifier(
            torch.cat([0.5 * (ra + rb), 0.5 * (ga + gb), (ga - gb).abs()], dim=1)
        )


def smoke_test() -> None:
    x = torch.randn(8, 1, 32, 32, device="cuda")
    for name, fn in (
        ("PolarConvNeXtV2", PolarConvNeXtV2),
        ("CentroidLogPolarNet", CentroidLogPolarNet),
        ("CentroidConvNeXtV2", CentroidConvNeXtV2),
        ("CentroidRelPosViT", CentroidRelPosViT),
        ("BilateralSpatialAppendageNet", BilateralSpatialAppendageNet),
    ):
        m = fn().cuda().eval()
        with torch.no_grad():
            y1 = m(x)
            y2 = m(torch.flip(x, dims=[-1]))
        diff = float((y1 - y2).abs().max().item())
        print(f"[Smoke {name}] out={tuple(y1.shape)} exact_hflip_diff={diff:.2e}", flush=True)
        assert diff < 1e-5, f"{name} broke exact D2 symmetry: {diff}"


# =============================================================================
# Anti-Clone Sorted Battle-BP Specialist Trainers & Scorers
# =============================================================================

def ensure_bp_v12_packs() -> tuple[Path, Path]:
    p_f0 = L / "bp_v12_unl_f0only_pack.npz"
    p_fl = L / "bp_v12_unl_full_pack.npz"
    if p_f0.exists() and p_fl.exists():
        with np.load(p_f0) as z0:
            p0 = z0["posteriors"]
            assert int(((p0.max(1) >= 0.92) & (np.argmax(p0, 1) > 0)).sum()) == 0
        print(f"[v14] Verified sorted {p_f0.name} & {p_fl.name}", flush=True)
        return p_f0, p_fl

    raise FileNotFoundError("Sorted bp_v12_unl_*_pack.npz missing; expected in outputs/large/.")


def fine_tune_anticlone_v14_fold(
    out_prefix: str,
    s1_prefix: str,
    build_fn,
    fold: int,
    images: torch.Tensor,
    labels_np: np.ndarray,
    ext_u_imgs: torch.Tensor,
    unl_pack_path: Path,
    vis_unl_pack_path: Path,
    epochs: int = 8,
    peak_lr: float = 2.2e-4,
    rot_deg: float = 14.0,
    seed_base: int = 141400,
) -> Path:
    out_pt = L / f"{out_prefix}_f{fold}_best.pt"
    if out_pt.exists():
        print(f"[v14] Cached {out_pt.name}", flush=True)
        return out_pt

    t0 = time.monotonic()
    folds = stratified_folds(labels_np, 3, SEED)
    valid_idx = np.flatnonzero(folds == fold)
    train_idx = np.flatnonzero(folds != fold)
    labels = torch.as_tensor(labels_np, device="cuda", dtype=torch.long)
    class_weights, _ = compute_train_twin_weights(images, labels_np, train_idx)

    with np.load(unl_pack_path) as ez:
        u_cand = ez["candidates"].astype(np.int64)
        u_probs = ez["posteriors"].astype(np.float32)
    with np.load(vis_unl_pack_path) as vz:
        vis_pmax = vz["posteriors"].astype(np.float32).max(axis=1)

    # Sorted pack guarantees column 0 is argmax(u_probs) -> includes all 664 rescued sprites!
    keep_u = u_probs[:, 0] >= 0.92
    rescued_mask = (vis_pmax[keep_u] < 0.85) & (u_probs[keep_u, 0] >= 0.95)
    u_imgs_hi = ext_u_imgs[torch.as_tensor(np.flatnonzero(keep_u), device="cuda")]
    u_labs_hi = torch.as_tensor((u_cand[keep_u, 0] - 1).astype(np.int64), device="cuda")
    u_mult_hi = torch.as_tensor(
        np.where(rescued_mask, 1.50, 1.00).astype(np.float32), device="cuda"
    )

    torch.manual_seed(seed_base + fold)
    rng = np.random.default_rng(seed_base + fold)
    model = build_fn().cuda()
    s1_state = torch.load(L / f"{s1_prefix}_f{fold}_best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(s1_state)

    ema_model = build_fn().cuda().eval()
    ema_model.load_state_dict(s1_state)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    init_top1 = eval_single(model, images, labels, valid_idx)
    best_top1 = init_top1
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out_pt)

    batch_size = 256
    opt = torch.optim.AdamW(model.parameters(), lr=peak_lr, weight_decay=0.02, fused=True)
    steps_ep = math.ceil(len(train_idx) / batch_size)
    total_steps = steps_ep * epochs
    warmup_steps = steps_ep

    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(train_idx)
        for b_id, off in enumerate(range(0, len(order), batch_size)):
            idx = torch.as_tensor(order[off : off + batch_size], device="cuda")
            n_u = round(len(idx) * 0.38)
            idx_l = idx[:-n_u]
            u_pick = torch.as_tensor(rng.integers(0, len(u_labs_hi), size=n_u), device="cuda")

            raw = torch.cat([images[idx_l], u_imgs_hi[u_pick]], dim=0)
            tgt = torch.cat([labels[idx_l], u_labs_hi[u_pick]], dim=0)
            sample_mult = torch.cat(
                [torch.ones(len(idx_l), device="cuda"), u_mult_hi[u_pick]], dim=0
            )
            x = augment(preprocess(raw), 1.1, rot_deg, 0.92, 1.09)

            step = (epoch - 1) * steps_ep + b_id
            lr = lr_at_step(step, total_steps, warmup_steps, peak_lr, 2e-6)
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x).float()
            per_sample = F.cross_entropy(logits, tgt, reduction="none", label_smoothing=0.015)
            sw = class_weights[tgt] * sample_mult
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

    print(
        f"[v14 {out_prefix}_f{fold}] s1_top1={init_top1:.5f} -> best_top1={best_top1:.5f} "
        f"(+{best_top1 - init_top1:.5f}, rescued_u={int(rescued_mask.sum())}, {time.monotonic()-t0:.1f}s)",
        flush=True,
    )
    del model, ema_model, opt
    torch.cuda.empty_cache()
    return out_pt


def train_polar_convnext_s1_fold(
    fold: int,
    images: torch.Tensor,
    labels_np: np.ndarray,
    s1_epochs: int = 26,
    seed_base: int = 142600,
) -> Path:
    s1_pt = L / f"polar_convnextv2_s1_f{fold}_best.pt"
    if s1_pt.exists():
        print(f"[v14] Cached {s1_pt.name}", flush=True)
        return s1_pt

    t0 = time.monotonic()
    folds = stratified_folds(labels_np, 3, SEED)
    valid_idx = np.flatnonzero(folds == fold)
    train_idx = np.flatnonzero(folds != fold)
    labels = torch.as_tensor(labels_np, device="cuda", dtype=torch.long)
    class_weights, _ = compute_train_twin_weights(images, labels_np, train_idx)

    with np.load(L / f"transductive_bank_f{fold}.npz") as bk:
        ext_imgs = clean_impulses_gpu(torch.as_tensor(bk["images"], device="cuda"))
        ext_labs = torch.as_tensor(bk["labels"].astype(np.int64), device="cuda")

    torch.manual_seed(seed_base + fold)
    rng = np.random.default_rng(seed_base + fold)
    model = PolarConvNeXtV2().cuda()
    batch_size = 256
    peak_lr = 1.15e-3
    opt = torch.optim.AdamW(model.parameters(), lr=peak_lr, weight_decay=0.025, fused=True)
    steps_ep = math.ceil(len(train_idx) / batch_size)
    total_steps = steps_ep * s1_epochs
    warmup_steps = steps_ep * 2
    best_top1 = -1.0

    for epoch in range(1, s1_epochs + 1):
        model.train()
        order = rng.permutation(train_idx)
        for b_id, off in enumerate(range(0, len(order), batch_size)):
            idx = torch.as_tensor(order[off : off + batch_size], device="cuda")
            raw = images[idx]
            tgt = labels[idx]
            n_ext = round(len(raw) * 0.42)
            if n_ext > 0:
                e_pick = torch.as_tensor(rng.integers(0, len(ext_imgs), size=n_ext), device="cuda")
                raw = torch.cat((raw[:-n_ext], ext_imgs[e_pick]))
                tgt = torch.cat((tgt[:-n_ext], ext_labs[e_pick]))
            x = augment(preprocess(raw), 1.2, 16.0, 0.90, 1.11)
            step = (epoch - 1) * steps_ep + b_id
            lr = lr_at_step(step, total_steps, warmup_steps, peak_lr, 1e-6)
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x).float()
            per_sample = F.cross_entropy(logits, tgt, reduction="none", label_smoothing=0.02)
            sw = class_weights[tgt]
            loss = (per_sample * sw).sum() / sw.sum()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if epoch >= 16 or epoch in (1, 6, 12):
            v_top1 = eval_single(model, images, labels, valid_idx)
            if v_top1 > best_top1:
                best_top1 = v_top1
                torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, s1_pt)
            print(
                f"[PolarConvNeXtV2 s1 f{fold}] ep={epoch:02d}/{s1_epochs} "
                f"val_top1={v_top1:.5f} best={best_top1:.5f} ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )

    del model, opt, ext_imgs, ext_labs
    torch.cuda.empty_cache()
    return s1_pt


def ensure_oof_v7tta(
    prefix: str,
    fold: int,
    build_fn,
    images: torch.Tensor,
    labels_np: np.ndarray,
    batch_size: int = 384,
) -> Path:
    out_npy = L / f"{prefix}_f{fold}_v7tta.npy"
    if out_npy.exists():
        return out_npy
    t0 = time.monotonic()
    folds = stratified_folds(labels_np, 3, SEED)
    valid_idx = np.flatnonzero(folds == fold)
    m = build_fn().cuda().eval()
    m.load_state_dict(torch.load(L / f"{prefix}_f{fold}_best.pt", map_location="cpu", weights_only=True))
    arr = score_v7_d2(m, images, valid_idx, batch_size=batch_size)
    np.save(out_npy, arr)
    top1 = float((np.argmax(arr, axis=1) == labels_np[valid_idx]).mean())
    print(f"[Scored OOF] {out_npy.name} v7tta_top1={top1:.5f} ({time.monotonic()-t0:.1f}s)", flush=True)
    del m
    torch.cuda.empty_cache()
    return out_npy


def ensure_unl_f0_v7tta(
    prefix: str,
    build_fn,
    unl_imgs: torch.Tensor,
    batch_size: int = 384,
) -> Path:
    out_npy = L / f"unl_f0_{prefix}_v7tta.npy"
    if out_npy.exists():
        return out_npy
    t0 = time.monotonic()
    m = build_fn().cuda().eval()
    m.load_state_dict(torch.load(L / f"{prefix}_f0_best.pt", map_location="cpu", weights_only=True))
    arr = score_v7_d2(m, unl_imgs, np.arange(len(unl_imgs)), batch_size=batch_size)
    np.save(out_npy, arr)
    print(f"[Scored Unl-F0] {out_npy.name} ({time.monotonic()-t0:.1f}s)", flush=True)
    del m
    torch.cuda.empty_cache()
    return out_npy


def ensure_3fold_v7tta_query(
    prefix_ckpt: str,
    build_fn,
    unl_imgs: torch.Tensor,
    test_imgs: torch.Tensor,
    batch_size: int = 384,
) -> tuple[Path, Path]:
    out_u = L / f"unl_{prefix_ckpt}_v7tta.npy"
    out_t = L / f"test_{prefix_ckpt}_v7tta.npy"
    f0_u_cache = L / f"unl_f0_{prefix_ckpt}_v7tta.npy"
    if out_u.exists() and out_t.exists():
        print(f"[v14] Cached {out_u.name} & {out_t.name}", flush=True)
        return out_u, out_t

    t0 = time.monotonic()
    need_u = not out_u.exists()
    need_t = not out_t.exists()
    acc_u = np.zeros((len(unl_imgs), NUM_CLASSES), dtype=np.float32) if need_u else None
    acc_t = np.zeros((len(test_imgs), NUM_CLASSES), dtype=np.float32) if need_t else None
    idx_u = np.arange(len(unl_imgs))
    idx_t = np.arange(len(test_imgs))

    for f in (0, 1, 2):
        m = build_fn().cuda().eval()
        m.load_state_dict(
            torch.load(L / f"{prefix_ckpt}_f{f}_best.pt", map_location="cpu", weights_only=True)
        )
        if need_u and acc_u is not None:
            if f == 0 and f0_u_cache.exists():
                pu = np.asarray(np.load(f0_u_cache), dtype=np.float32)
            else:
                pu = score_v7_d2(m, unl_imgs, idx_u, batch_size=batch_size).astype(np.float32)
            acc_u += pu / 3.0
        if need_t and acc_t is not None:
            pt = score_v7_d2(m, test_imgs, idx_t, batch_size=batch_size).astype(np.float32)
            acc_t += pt / 3.0
        del m
        torch.cuda.empty_cache()
        print(f"[v14] Scored fold {f} of {prefix_ckpt} ({time.monotonic()-t0:.1f}s)", flush=True)

    if need_u and acc_u is not None:
        np.save(out_u, acc_u.astype(np.float16))
    if need_t and acc_t is not None:
        np.save(out_t, acc_t.astype(np.float16))
    return out_u, out_t


# =============================================================================
# Fold-1 <-> Fold-2 Cross-Validation & Zero-Perturbation Bayesian Fusion
# =============================================================================

def load_fold12_base_data(raw_labeled: np.ndarray, labels_np: np.ndarray) -> dict[int, dict]:
    folds = stratified_folds(labels_np, 3, SEED)
    with np.load(L / "rx_ranker_oof.npz") as z:
        ord_z = np.argsort(z["indices"].astype(np.int64))
        cand_all = z["candidates"][ord_z].astype(np.int64)
        p_rank_all = z["posteriors"][ord_z].astype(np.float32)

    rx_mm = np.load(L / "oof_resnext29_dist.npy", mmap_mode="r")
    dn_mm = np.load(L / "oof_dense_gen2.npy", mmap_mode="r")
    cv_mm = np.load(L / "oof_conv_p2imp.npy", mmap_mode="r")

    base_d: dict[int, dict] = {}
    for f in (1, 2):
        vf = np.flatnonzero(folds == f)
        cf = cand_all[vf]
        tf = labels_np[vf] + 1
        rx = gather_cand(rx_mm, cf, rows=vf)
        dn = gather_cand(dn_mm, cf, rows=vf)
        stu = 0.65 * rx + 0.35 * dn
        stu /= np.maximum(stu.sum(1, keepdims=True), 1e-8)
        qb = fuse_posteriors(p_rank_all[vf], stu, 0.35, "log", 0.75)
        qb = fuse_posteriors(qb, gather_cand(cv_mm, cf, rows=vf), 0.09, "log", 0.85)
        zhf, zbd = compute_physical_regime_zscores(raw_labeled[vf])

        lp2_r5 = np.asarray(np.load(L / f"logpolar_spec_f{f}_rot5.npy"), dtype=np.float32)
        vt2_r5 = np.asarray(np.load(L / f"centroid_vit_v9_f{f}_rot5.npy"), dtype=np.float32)
        cx2_r5 = np.asarray(np.load(L / f"centroid_convnextv2_v9_f{f}_rot5.npy"), dtype=np.float32)

        q9_raw = fuse_grand_council_v9(
            qb,
            norm_rows(gather_cand(lp2_r5, cf)),
            norm_rows(gather_cand(vt2_r5, cf)),
            norm_rows(gather_cand(cx2_r5, cf)),
            zhf,
            zbd,
            *W_V9,
        )
        base_d[f] = {
            "vf": vf,
            "cand": cf,
            "true": tf,
            "in_c": (cf == tf[:, None]).astype(np.float64),
            "q9_raw": q9_raw.astype(np.float64),
            "log_q9": np.log(np.clip(q9_raw.astype(np.float64), 1e-9, 1.0)),
            "pmax": q9_raw.max(1, keepdims=True).astype(np.float64),
            "zhf": np.clip(zhf, 0.0, 3.0)[:, None].astype(np.float64),
            "zbd": np.clip(zbd, 0.0, 3.0)[:, None].astype(np.float64),
        }
    return base_d


def uncertain_twin_auc(q9_raw: np.ndarray, cand: np.ndarray, true: np.ndarray, spec_full: np.ndarray) -> float:
    order = np.argsort(-q9_raw, axis=1)
    rr = np.arange(len(true))
    i1, i2 = order[:, 0], order[:, 1]
    c1, c2 = cand[rr, i1], cand[rr, i2]
    p1, p2 = q9_raw[rr, i1], q9_raw[rr, i2]
    ub = (p1 < 0.85) & ((p1 - p2) < 0.50) & ((true == c1) | (true == c2))
    y_ub = (true[ub] == c2[ub]).astype(np.int32)
    g = np.log(np.clip(spec_full[ub, c2[ub] - 1].astype(np.float64), 1e-7, 1.0)) - np.log(
        np.clip(spec_full[ub, c1[ub] - 1].astype(np.float64), 1e-7, 1.0)
    )
    return float(roc_auc_score(y_ub, g))


def apply_council_v14(
    q9_raw: np.ndarray,
    cand: np.ndarray,
    spec_arrays: list[np.ndarray],
    z_hf: np.ndarray,
    z_bd: np.ndarray,
    params: np.ndarray,
    idx_lp_bd: int,
    idx_cx_hf: int,
    lock_thr: float = LOCK_THR,
    gate_width: float = GATE_WIDTH,
) -> np.ndarray:
    """Strictly zero-perturbation (`gate == 0.0` & exact bit-level copy) for `p_max >= 0.95`."""
    k = len(spec_arrays)
    w = params[:k]
    w_lp_bd = float(params[k])
    w_cx_hf = float(params[k + 1])
    temp_u = float(params[k + 2])

    base = q9_raw.astype(np.float64)
    pmax = base.max(axis=1, keepdims=True)
    gate = np.clip((lock_thr - pmax) / gate_width, 0.0, 1.0)

    delta = np.zeros_like(base)
    zhf_c = np.clip(z_hf, 0.0, 3.0)[:, None].astype(np.float64)
    zbd_c = np.clip(z_bd, 0.0, 3.0)[:, None].astype(np.float64)
    for idx_s, arr in enumerate(spec_arrays):
        wi = float(w[idx_s])
        has_bd = idx_s == idx_lp_bd and abs(w_lp_bd) > 1e-6
        has_hf = idx_s == idx_cx_hf and abs(w_cx_hf) > 1e-6
        if abs(wi) <= 1e-6 and not has_bd and not has_hf:
            continue
        s_lg = np.log(np.clip(gather_cand(arr, cand), 1e-7, 1.0)).astype(np.float64)
        coeff = wi
        if has_bd:
            coeff = coeff + w_lp_bd * zbd_c
        if has_hf:
            coeff = coeff + w_cx_hf * zhf_c
        delta = delta + coeff * s_lg

    lg = np.log(np.clip(base, 1e-9, 1.0)) * (1.0 + (temp_u - 1.0) * gate) + gate * delta
    lg -= lg.max(axis=1, keepdims=True)
    q = np.exp(lg)
    q /= np.maximum(q.sum(axis=1, keepdims=True), 1e-12)

    out = q.astype(np.float32)
    locked = pmax[:, 0] >= lock_thr
    out[locked] = q9_raw[locked]
    return out


def fit_fold12_cv_council(
    base_d: dict[int, dict],
    spec_names: list[str],
    idx_lp_bd: int,
    idx_cx_hf: int,
) -> dict:
    k = len(spec_names)
    fold_specs = {}
    for f in (1, 2):
        cf = base_d[f]["cand"]
        arrs = []
        for s_name in spec_names:
            full_arr = np.asarray(np.load(L / f"{s_name}_f{f}_v7tta.npy"), dtype=np.float32)
            auc_ub = uncertain_twin_auc(base_d[f]["q9_raw"], cf, base_d[f]["true"], full_arr)
            print(f"  [Fold {f} Twin-AUC] {s_name:24s}: {auc_ub:.5f}", flush=True)
            arrs.append(np.log(np.clip(gather_cand(full_arr, cf), 1e-7, 1.0)).astype(np.float64))
        fold_specs[f] = np.stack(arrs, axis=0)

    def eval_f64(f: int, params: np.ndarray) -> np.ndarray:
        d = base_d[f]
        sp = fold_specs[f]
        w = params[:k]
        w_lp_bd, w_cx_hf, temp_u = params[k], params[k + 1], params[k + 2]
        gate = np.clip((LOCK_THR - d["pmax"]) / GATE_WIDTH, 0.0, 1.0)
        delta = np.tensordot(w, sp, axes=(0, 0))
        if w_lp_bd != 0.0:
            delta = delta + (w_lp_bd * d["zbd"]) * sp[idx_lp_bd]
        if w_cx_hf != 0.0:
            delta = delta + (w_cx_hf * d["zhf"]) * sp[idx_cx_hf]
        lg = d["log_q9"] * (1.0 + (temp_u - 1.0) * gate) + gate * delta
        lg -= lg.max(1, keepdims=True)
        q = np.exp(lg)
        q /= q.sum(1, keepdims=True)
        return q

    best_cfg = None
    for reg in (1e-4, 2e-4, 5e-4):
        t1_sum, br_sum = 0.0, 0.0
        p_list = []
        for tr_f, va_f in ((1, 2), (2, 1)):
            dt, dv = base_d[tr_f], base_d[va_f]

            def obj(p: np.ndarray) -> float:
                q = eval_f64(tr_f, p)
                return float(((q - dt["in_c"]) ** 2).sum(1).mean()) + reg * float(np.sum(p[:k] ** 2))

            x0 = np.array([0.20] + [0.04] * (k - 1) + [0.01, 0.01, 0.72], dtype=np.float64)
            bnds = [(0.0, 0.65)] * k + [(0.0, 0.20), (0.0, 0.20), (0.50, 1.15)]
            res = minimize(obj, x0, method="L-BFGS-B", bounds=bnds, options={"ftol": 1e-11, "gtol": 1e-8})
            p_list.append(res.x)
            qv = eval_f64(va_f, res.x)
            rr = np.arange(len(dv["true"]))
            t1_sum += float((dv["cand"][rr, qv.argmax(1)] == dv["true"]).mean())
            br_sum += float(((qv - dv["in_c"]) ** 2).sum(1).mean())

        p_avg = 0.5 * (p_list[0] + p_list[1])
        # Prune negligible weights <= 0.002 so we never waste TTA inference on unused models
        p_clean = p_avg.copy()
        p_clean[:k] = np.where(p_clean[:k] >= 0.0025, p_clean[:k], 0.0)
        if p_clean[k] < 0.0025:
            p_clean[k] = 0.0
        if p_clean[k + 1] < 0.0025:
            p_clean[k + 1] = 0.0

        w_map = {s: round(float(v), 4) for s, v in zip(spec_names, p_clean[:k]) if v > 0.0}
        print(
            f"[F1<->F2 CV] reg={reg:.4f} | top1={t1_sum/2:.5f} brier={br_sum/2:.5f} | "
            f"w={w_map} bd={p_clean[k]:.4f} hf={p_clean[k+1]:.4f} tu={p_clean[k+2]:.4f}",
            flush=True,
        )
        if best_cfg is None or (br_sum / 2.0) < best_cfg["oof_f12_brier"]:
            best_cfg = {
                "reg": reg,
                "oof_f12_top1": t1_sum / 2.0,
                "oof_f12_brier": br_sum / 2.0,
                "spec_names": spec_names,
                "idx_lp_bd": idx_lp_bd,
                "idx_cx_hf": idx_cx_hf,
                "params": p_clean.tolist(),
                "weights_summary": w_map,
            }
    assert best_cfg is not None
    return best_cfg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--skip-polar-convnext", action="store_true")
    args = parser.parse_args()

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    if args.smoke_only:
        smoke_test()
        return

    t_start = time.monotonic()
    smoke_test()
    p_bp_f0, p_bp_full = ensure_bp_v12_packs()

    raw_labeled = np.load("labeled_32x32.npy", mmap_mode="r")
    raw_unl = np.load("unl/test_32x32.npy", mmap_mode="r")
    raw_test = np.load("test_32x32.npy", mmap_mode="r")
    labels_np = np.load("labeled_ids.npy").astype(np.int64)

    images = clean_impulses_gpu(torch.as_tensor(np.asarray(raw_labeled).copy(), device="cuda"))
    unl_imgs = clean_impulses_gpu(torch.as_tensor(np.asarray(raw_unl).copy(), device="cuda"))

    # -------------------------------------------------------------------------
    # Step 1: Retrain Existing Orthogonal Stage-1 Backbones on Sorted bp_v12
    # -------------------------------------------------------------------------
    retrain_specs = [
        ("logpolar_spec_v14", "logpolar_spec_s1", CentroidLogPolarNet, 9, 2.2e-4, 14.0, 141410),
        ("centroid_convnextv2_v14", "centroid_convnextv2_s1", CentroidConvNeXtV2, 8, 1.8e-4, 14.0, 141420),
        ("centroid_vit_v14", "centroid_vit_s1", CentroidRelPosViT, 8, 1.8e-4, 14.0, 141430),
    ]
    for out_p, s1_p, fn, eps, lr, rdeg, sb in retrain_specs:
        # Train Fold 1 & Fold 2 on bp_v12_unl_full_pack, Fold 0 on leak-free bp_v12_unl_f0only_pack
        for f in (1, 2, 0):
            u_pack = p_bp_f0 if f == 0 else p_bp_full
            v_pack = (L / "rx_v1_unlabeled_f0only.npz") if f == 0 else (L / "rx_v1_unlabeled.npz")
            fine_tune_anticlone_v14_fold(
                out_p, s1_p, fn, f, images, labels_np, unl_imgs,
                u_pack, v_pack, epochs=eps, peak_lr=lr, rot_deg=rdeg, seed_base=sb,
            )
            ensure_oof_v7tta(out_p, f, fn, images, labels_np, batch_size=512)

    # -------------------------------------------------------------------------
    # Step 1.5: Intermediate Phase-1 CV Summary (Before PolarConvNeXtV2 Starts)
    # -------------------------------------------------------------------------
    base_d = load_fold12_base_data(raw_labeled, labels_np)
    p1_names = [
        "logpolar_spec_v14",
        "logpolar_spec_v12",
        "centroid_convnextv2_v14",
        "centroid_vit_v14",
        "centroid_convnextv2_v9",
        "spatial_twin_s1",
    ]
    print("\n=== PHASE-1 (REPAIRED BP_V12 SPECIALISTS) FOLD-1 <-> FOLD-2 CV ===", flush=True)
    fit_fold12_cv_council(
        base_d, p1_names, p1_names.index("logpolar_spec_v14"), p1_names.index("centroid_convnextv2_v14")
    )

    # -------------------------------------------------------------------------
    # Step 2: Train Brand-New PolarConvNeXtV2 (Fold 1 Pilot Gate First!)
    # -------------------------------------------------------------------------
    include_pcx = False
    if not args.skip_polar_convnext:
        train_polar_convnext_s1_fold(1, images, labels_np, s1_epochs=26, seed_base=142600)
        fine_tune_anticlone_v14_fold(
            "polar_convnextv2_v14", "polar_convnextv2_s1", PolarConvNeXtV2, 1,
            images, labels_np, unl_imgs, p_bp_full, L / "rx_v1_unlabeled.npz",
            epochs=8, peak_lr=2.0e-4, rot_deg=15.0, seed_base=142700,
        )
        pcx_f1_path = ensure_oof_v7tta(
            "polar_convnextv2_v14", 1, PolarConvNeXtV2, images, labels_np, batch_size=384
        )
        pcx_f1 = np.asarray(np.load(pcx_f1_path), dtype=np.float32)
        pcx_f1_auc = uncertain_twin_auc(base_d[1]["q9_raw"], base_d[1]["cand"], base_d[1]["true"], pcx_f1)
        print(f"[PolarConvNeXtV2 Fold-1 Pilot Gate] Uncertain-Band Twin AUC = {pcx_f1_auc:.5f}", flush=True)

        # Require Fold-1 Twin AUC >= 0.65 (far above Cartesian ~0.55) to invest in Folds 2 & 0
        if pcx_f1_auc >= 0.65:
            include_pcx = True
            for f in (2, 0):
                u_pack = p_bp_f0 if f == 0 else p_bp_full
                v_pack = (L / "rx_v1_unlabeled_f0only.npz") if f == 0 else (L / "rx_v1_unlabeled.npz")
                train_polar_convnext_s1_fold(f, images, labels_np, s1_epochs=26, seed_base=142600)
                fine_tune_anticlone_v14_fold(
                    "polar_convnextv2_v14", "polar_convnextv2_s1", PolarConvNeXtV2, f,
                    images, labels_np, unl_imgs, u_pack, v_pack,
                    epochs=8, peak_lr=2.0e-4, rot_deg=15.0, seed_base=142700,
                )
                ensure_oof_v7tta(
                    "polar_convnextv2_v14", f, PolarConvNeXtV2, images, labels_np, batch_size=384
                )
        else:
            print("[PolarConvNeXtV2 Fold-1 Pilot Gate] Below 0.65 threshold -> skipping Folds 2 & 0.", flush=True)

    del images
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # Step 3: Strict Fold-1 <-> Fold-2 L-BFGS-B CV & One-Shot Blind Fold-0 Gate
    # -------------------------------------------------------------------------
    spec_registry = {
        "logpolar_spec_v14": CentroidLogPolarNet,
        "logpolar_spec_v12": CentroidLogPolarNet,
        "polar_convnextv2_v14": PolarConvNeXtV2,
        "centroid_convnextv2_v14": CentroidConvNeXtV2,
        "centroid_vit_v14": CentroidRelPosViT,
        "centroid_convnextv2_v9": CentroidConvNeXtV2,
        "spatial_twin_s1": BilateralSpatialAppendageNet,
    }
    spec_names = [
        "logpolar_spec_v14",
        "logpolar_spec_v12",
        *(["polar_convnextv2_v14"] if include_pcx else []),
        "centroid_convnextv2_v14",
        "centroid_vit_v14",
        "centroid_convnextv2_v9",
        "spatial_twin_s1",
    ]
    idx_lp_bd = spec_names.index("logpolar_spec_v14")
    idx_cx_hf = spec_names.index("centroid_convnextv2_v14")

    print("\n=== FOLD-1 <-> FOLD-2 CROSS-VALIDATION ===", flush=True)
    cv_cfg = fit_fold12_cv_council(base_d, spec_names, idx_lp_bd, idx_cx_hf)
    params_v14 = np.array(cv_cfg["params"], dtype=np.float64)
    k = len(spec_names)

    # Score Unl-F0 ONLY for specialists that received non-zero CV weight!
    active_indices = [
        i for i in range(k)
        if params_v14[i] > 0.0
        or (i == idx_lp_bd and params_v14[k] > 0.0)
        or (i == idx_cx_hf and params_v14[k + 1] > 0.0)
    ]
    for i in active_indices:
        s_name = spec_names[i]
        ensure_unl_f0_v7tta(s_name, spec_registry[s_name], unl_imgs, batch_size=384)

    # Reconstruct exact locked v12 Fold-0 anchor & evaluate one-shot blind v14 Fold-0 gate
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
    mu_v12_f0 = fit_smoothed_exact_quota_bias(
        [(um_v12_raw, u_cand_f0, 1.0)], kappa=kappa, iters=28, lock_thr=LOCK_THR
    )
    qm_v12 = apply_zero_perturbation_bias(qm_v12_raw, cand_f0, mu_v12_f0, alpha=alpha_t)

    dummy_zero = np.ones((1, 1), dtype=np.float16)
    f0_spec_arrs = [
        np.load(L / f"{spec_names[i]}_f0_v7tta.npy", mmap_mode="r") if i in active_indices else dummy_zero
        for i in range(k)
    ]
    u0_spec_arrs = [
        np.load(L / f"unl_f0_{spec_names[i]}_v7tta.npy", mmap_mode="r") if i in active_indices else dummy_zero
        for i in range(k)
    ]
    qm_v14_raw = apply_council_v14(
        qm_v9_raw, cand_f0, f0_spec_arrs, z_hf_f0, z_bd_f0, params_v14, idx_lp_bd, idx_cx_hf
    )
    um_v14_raw = apply_council_v14(
        um_v9_raw, u_cand_f0, u0_spec_arrs, z_hf_u, z_bd_u, params_v14, idx_lp_bd, idx_cx_hf
    )
    mu_v14_f0 = fit_smoothed_exact_quota_bias(
        [(um_v14_raw, u_cand_f0, 1.0)], kappa=kappa, iters=28, lock_thr=LOCK_THR
    )
    qm_v14 = apply_zero_perturbation_bias(qm_v14_raw, cand_f0, mu_v14_f0, alpha=alpha_t)

    true_f0 = labels_np[v_idx] + 1
    in_c_f0 = (cand_f0 == true_f0[:, None]).astype(np.float32)
    rr_f0 = np.arange(len(true_f0))
    ctx = battle_context_full()

    print("\n=== ONE-SHOT BLIND FOLD-0 BATTLE GATE (v14 vs v12) ===", flush=True)
    gate_records = {}
    for name, q_eval, u_eval in (
        ("v12_anchor", qm_v12, um_v12_raw),
        ("v14_polar_council", qm_v14, um_v14_raw),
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

    g12 = gate_records["v12_anchor"]
    g14 = gate_records["v14_polar_council"]
    d_top1 = g14["img_top1"] - g12["img_top1"]
    d_brier = g14["img_brier"] - g12["img_brier"]
    d_tune = g14["hg_tune"] - g12["hg_tune"]
    d_test = g14["hg_test"] - g12["hg_test"]
    d_m7 = g14["m7_test"] - g12["m7_test"]

    passed = (
        g14["img_top1"] >= g12["img_top1"]
        and g14["img_brier"] < g12["img_brier"] - 5e-5
        and g14["hg_tune"] > g12["hg_tune"]
        and g14["hg_test"] > g12["hg_test"] + 0.005
        and g14["m7_test"] > g12["m7_test"] + 0.005
    )
    print(
        f"[Fold0 Gate vs v12] passed={passed} | d_top1={d_top1:+.5f}, d_brier={d_brier:+.5f} | "
        f"d_HG_tune={d_tune:+.4f}, d_HG_test={d_test:+.4f}, d_M7_test={d_m7:+.4f}",
        flush=True,
    )
    if not passed:
        report_fail = {"cv_council": cv_cfg, "fold0_gate": gate_records, "passed": False}
        (L / "milestone14_polar_council.json").write_text(json.dumps(report_fail, indent=2) + "\n")
        del unl_imgs
        raise RuntimeError("Fold-0 blind gate vs v12 did not pass; keeping v12 untouched.")

    # -------------------------------------------------------------------------
    # Step 4: Score Active 3-Fold 14-View TTA Ensembles & Run Exact v12 Engine
    # -------------------------------------------------------------------------
    test_imgs = clean_impulses_gpu(torch.as_tensor(np.asarray(raw_test).copy(), device="cuda"))
    for i in active_indices:
        s_name = spec_names[i]
        ensure_3fold_v7tta_query(
            s_name, spec_registry[s_name], unl_imgs, test_imgs, batch_size=384
        )
    del unl_imgs, test_imgs
    torch.cuda.empty_cache()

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

    u_spec_arrs = [
        np.load(L / f"unl_{spec_names[i]}_v7tta.npy", mmap_mode="r") if i in active_indices else dummy_zero
        for i in range(k)
    ]
    t_spec_arrs = [
        np.load(L / f"test_{spec_names[i]}_v7tta.npy", mmap_mode="r") if i in active_indices else dummy_zero
        for i in range(k)
    ]

    tu_v14_raw = apply_council_v14(
        tu_v9_raw, tu_cand, u_spec_arrs, z_hf_u, z_bd_u, params_v14, idx_lp_bd, idx_cx_hf
    )
    t_v14_raw = apply_council_v14(
        t_v9_raw, t_cand, t_spec_arrs, z_hf_t, z_bd_t, params_v14, idx_lp_bd, idx_cx_hf
    )

    mu_v14 = fit_smoothed_exact_quota_bias(
        [(tu_v14_raw, tu_cand, 1.0)], kappa=kappa, iters=28, lock_thr=LOCK_THR
    )
    t_post_deb = apply_zero_perturbation_bias(t_v14_raw, t_cand, mu_v14, alpha=alpha_t)

    np.savez_compressed(
        L / "rx_v14_polar_council_test.npz",
        candidates=t_cand.astype(np.uint16),
        posteriors=t_post_deb.astype(np.float32),
        oop_mass=t_oop.astype(np.float32),
    )
    np.savez_compressed(
        L / "rx_v14_polar_council_unlabeled.npz",
        candidates=tu_cand.astype(np.uint16),
        posteriors=tu_v14_raw.astype(np.float32),
        oop_mass=tu_oop.astype(np.float32),
    )

    # 100% Exact Unchanged Milestone 12 (81.96181) Battle Inference Engine!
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

    print("[v14] Running exact v12 2-iteration Unlabeled BP + Target Cavity...", flush=True)
    _, _, u_lnot = run_unlabeled_bp_hetero(
        tu_cand, tu_v14_raw, eu, ev, uy, full_tab, known_full, s0=s0, s1=s1, device="cuda"
    )
    pred = None
    for outer in range(2):
        pred, _, test_lnot, _, _ = target_cavity_predict(
            t_post, t_oop, t_cand, idx1, idx2, known_full, u_lnot, full_tab,
            debias=debias, cavity_iters=12, use_escape=False, device="cuda",
        )
        if outer == 0:
            _, _, u_lnot = run_unlabeled_bp_hetero(
                tu_cand, tu_v14_raw, eu, ev, uy, full_tab, known_full,
                s0=s0, s1=s1, external_log_avail=test_lnot, device="cuda",
            )

    assert pred is not None
    pred = np.clip(pred, 0.0, 10.0)
    assert len(pred) == 80000 and not np.isnan(pred).any() and not np.isinf(pred).any()

    sub_csv = L / "submission_rx_v14_polar_council.csv"
    with sub_csv.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["row_id", "result"])
        for row_idx, val in enumerate(pred):
            writer.writerow([f"test-{row_idx:06d}", f"{float(val):.6f}"])

    (L / "submission_latest_best.csv").write_bytes(sub_csv.read_bytes())
    Path("submission_latest_best.csv").write_bytes(sub_csv.read_bytes())

    v12_df = pd.read_csv(L / "submission_rx_v12_bayes_council.csv")
    d12 = pred - v12_df.result.to_numpy(np.float32)
    both_conf = (t_v9_raw[idx1].max(1) >= LOCK_THR) & (t_v9_raw[idx2].max(1) >= LOCK_THR)
    diagnostics = {
        "rows": int(len(pred)),
        "nan_count": int(np.isnan(pred).sum()),
        "min": float(pred.min()),
        "max": float(pred.max()),
        "mean": float(pred.mean()),
        "std": float(pred.std()),
        "corr_vs_v12": float(np.corrcoef(pred, v12_df.result)[0, 1]),
        "rmse_diff_vs_v12": float(np.sqrt(np.mean(d12 * d12))),
        "rmse_diff_vs_v12_on_both_confident": float(np.sqrt(np.mean(d12[both_conf] ** 2))),
        "frac_unchanged_1e3_vs_v12": float((np.abs(d12) < 1e-3).mean()),
        "frac_unchanged_1e2_vs_v12": float((np.abs(d12) < 1e-2).mean()),
    }
    report = {
        "cv_council": cv_cfg,
        "fold0_gate": gate_records,
        "passed": passed,
        "submission_csv": str(sub_csv),
        "diagnostics": diagnostics,
    }
    (L / "milestone14_polar_council.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"[v14] COMPLETE -> {sub_csv} ({time.monotonic()-t_start:.1f}s)", flush=True)
    print(json.dumps(diagnostics, indent=2), flush=True)


if __name__ == "__main__":
    main()
