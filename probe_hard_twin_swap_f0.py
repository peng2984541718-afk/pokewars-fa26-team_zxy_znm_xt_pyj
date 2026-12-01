"""Training-free hard swap: exchange council top-1 and top-2 probability mass
only when several specialists agree on the runner-up and the council is unsure.

Soft blending cannot flip a wrong top-1 once it holds most of the mass. A swap
keeps every other class untouched and is a no-op unless the gate fires.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from image_experiment import SEED, stratified_folds
from milestone1_rx_fusion_and_pack import gather_cand
from milestone7_specialist_council import compute_physical_regime_zscores
from milestone9a_exact_quota_debias import apply_zero_perturbation_bias, fit_smoothed_exact_quota_bias
from milestone9b_orthogonal_council_v9 import fuse_grand_council_v9

L = Path("outputs/large")
W = (0.04, 0.04, 0.05, 0.03, 0.05, 0.03, 0.80)


def norm_rows(m: np.ndarray) -> np.ndarray:
    return m / np.maximum(m.sum(1, keepdims=True), 1e-8)


def specialist_top(path: Path) -> np.ndarray:
    return np.argmax(np.load(path, mmap_mode="r"), axis=1).astype(np.int64) + 1


def build_fold0_v9():
    m9a = json.loads((L / "milestone9a_exact_quota_debias.json").read_text())["chosen"]
    raw_labeled = np.load("labeled_32x32.npy", mmap_mode="r")
    raw_unl = np.load("unl/test_32x32.npy", mmap_mode="r")
    with np.load(L / "rx_v1_fold0_scores.npz") as fz:
        v_idx = fz["valid_indices"].astype(np.int64)
        cand = fz["candidates"].astype(np.int64)
        q_base = fz["posteriors"].astype(np.float32)
    with np.load(L / "rx_v1_unlabeled_f0only.npz") as uz:
        u_cand = uz["candidates"].astype(np.int64)
        u_base = uz["posteriors"].astype(np.float32)

    z_hf, z_bd = compute_physical_regime_zscores(raw_labeled[v_idx])
    z_hf_u, z_bd_u = compute_physical_regime_zscores(raw_unl)
    q_lp = norm_rows(gather_cand(np.load(L / "logpolar_spec_f0_rot5.npy", mmap_mode="r"), cand))
    u_lp = norm_rows(gather_cand(np.load(L / "unl_f0_logpolar_spec.npy", mmap_mode="r"), u_cand))
    q_vit = norm_rows(gather_cand(np.load(L / "centroid_vit_v9_f0_rot5.npy", mmap_mode="r"), cand))
    u_vit = norm_rows(gather_cand(np.load(L / "unl_f0_centroid_vit_v9.npy", mmap_mode="r"), u_cand))
    q_cnx = norm_rows(gather_cand(np.load(L / "centroid_convnextv2_v9_f0_rot5.npy", mmap_mode="r"), cand))
    u_cnx = norm_rows(gather_cand(np.load(L / "unl_f0_centroid_convnextv2_v9.npy", mmap_mode="r"), u_cand))

    w_lp, w_lp_bd, w_vit, w_vit_bd, w_cnx, w_cnx_hf, temp = W
    qm_raw = fuse_grand_council_v9(
        q_base, q_lp, q_vit, q_cnx, z_hf, z_bd,
        w_lp, w_lp_bd, w_vit, w_vit_bd, w_cnx, w_cnx_hf, temp,
    )
    um_raw = fuse_grand_council_v9(
        u_base, u_lp, u_vit, u_cnx, z_hf_u, z_bd_u,
        w_lp, w_lp_bd, w_vit, w_vit_bd, w_cnx, w_cnx_hf, temp,
    )
    mu = fit_smoothed_exact_quota_bias([(um_raw, u_cand, 1.0)], kappa=float(m9a["kappa"]), iters=28, lock_thr=0.95)
    qm = apply_zero_perturbation_bias(qm_raw, cand, mu, alpha=float(m9a["alpha_t"]))
    labels = np.load("labeled_ids.npy").astype(np.int64)
    true = labels[v_idx] + 1
    tops = {
        "vit": specialist_top(L / "centroid_vit_v9_f0_rot5.npy"),
        "cnx": specialist_top(L / "centroid_convnextv2_v9_f0_rot5.npy"),
        "lp": specialist_top(L / "logpolar_spec_f0_rot5.npy"),
    }
    return qm, cand, true, tops, um_raw, u_cand


def agree_class(tops: dict[str, np.ndarray], which: tuple[str, ...], k: int) -> np.ndarray:
    stack = np.stack([tops[n] for n in which], axis=1)
    n = len(stack)
    agreed = np.zeros(n, dtype=np.int64)
    if k >= stack.shape[1]:
        same = np.all(stack == stack[:, :1], axis=1)
        agreed[same] = stack[same, 0]
        return agreed
    # at least k specialists share a class
    for col in range(stack.shape[1]):
        count = (stack == stack[:, col:col + 1]).sum(axis=1)
        take = (agreed == 0) & (count >= k)
        agreed[take] = stack[take, col]
    return agreed


def apply_swap(q: np.ndarray, cand: np.ndarray, agreed: np.ndarray, pmax_max: float, margin_max: float) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-q, axis=1)
    n = len(q)
    rows = np.arange(n)
    top_i = order[:, 0]
    second_i = order[:, 1]
    p1 = q[rows, top_i]
    margin = p1 - q[rows, second_i]
    council = cand[rows, top_i]
    # agreed class must already sit in the top-2 slots
    second_cls = cand[rows, second_i]
    fire = (agreed != 0) & (agreed != council) & (agreed == second_cls) & (p1 < pmax_max) & (margin < margin_max)
    out = q.copy()
    if np.any(fire):
        a = top_i[fire]
        b = second_i[fire]
        rr = rows[fire]
        out[rr, a], out[rr, b] = q[rr, b], q[rr, a]
    return out, fire


def main() -> None:
    qm, cand, true, tops, _um, _uc = build_fold0_v9()
    rows = np.arange(len(qm))
    base_top = cand[rows, qm.argmax(1)]
    base_ok = base_top == true
    in_c = (cand == true[:, None]).astype(np.float32)
    base_brier = float(((qm - in_c) ** 2).sum(1).mean())
    print(f"reconstructed v9 fold0 top1={base_ok.mean():.5f} brier={base_brier:.5f}", flush=True)

    panels = {
        "all3": ("lp", "vit", "cnx"),
        "vitcnx": ("vit", "cnx"),
        "lpcnx": ("lp", "cnx"),
        "lpvit": ("lp", "vit"),
    }
    print(f"{'rule':22} {'k':>2} {'pmax':>5} {'mgn':>5} {'swap':>6} {'fix':>5} {'brk':>5} {'top1':>8} {'brier':>8}", flush=True)
    for name, members in panels.items():
        for k in (2, 3) if len(members) == 3 else (2,):
            agreed = agree_class(tops, members, k)
            for pmax_max in (0.55, 0.70, 0.85, 0.95):
                for margin_max in (0.08, 0.20, 0.50, 1.01):
                    swapped, fire = apply_swap(qm, cand, agreed, pmax_max, margin_max)
                    new_top = cand[rows, swapped.argmax(1)]
                    ok = new_top == true
                    fix = int((~base_ok & ok).sum())
                    brk = int((base_ok & ~ok).sum())
                    if fire.sum() == 0:
                        continue
                    brier = float(((swapped - in_c) ** 2).sum(1).mean())
                    if fix + brk < 8:
                        continue
                    print(
                        f"{name:22} {k:2d} {pmax_max:5.2f} {margin_max:5.2f} {int(fire.sum()):6d} "
                        f"{fix:5d} {brk:5d} {ok.mean():8.5f} {brier:8.5f}",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
