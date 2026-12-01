"""Fold-0 battle gate for the hard top-2 swap. Anchor is the reconstructed v9 council."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_soft_score import rmse
from image_experiment import SEED, stratified_folds
from milestone3_inference_calibration import (
    adaptive_power_scale,
    run_unlabeled_bp_hetero,
    score_fn,
    z_lap_from_gallery,
)
from milestone9b_orthogonal_council_v9 import L
from probe_hard_twin_swap_f0 import agree_class, apply_swap, build_fold0_v9, specialist_top

RULES = [
    ("anchor", None, 0, 9.0),
    ("lpcnx_tight", ("lp", "cnx"), 0.55, 0.50),
    ("lpcnx", ("lp", "cnx"), 0.85, 0.50),
    ("lpvit", ("lp", "vit"), 0.85, 0.50),
]


def battle_context():
    m2 = json.loads((L / "milestone2_pair_table_v4.json").read_text())
    nof0_tab = np.load(Path(m2["active_nof0_table"]))
    m3 = json.loads((L / "milestone3_calibration.json").read_text())["active"]
    m9a = json.loads((L / "milestone9a_exact_quota_debias.json").read_text())["chosen"]
    rows = pd.read_csv("data/train.csv.gz")
    identity = {p: int(v) for side in (1, 2) for p, v in zip(rows[f"noisy_image{side}"], rows[f"pokemon_id{side}"]) if pd.notna(v)}
    paths = sorted(identity)
    true = np.array([identity[p] for p in paths], dtype=np.int64)
    folds = stratified_folds(true - 1, 3, SEED)
    index = pd.Index(paths)
    f1, f2 = index.get_indexer(rows.noisy_image1), index.get_indexer(rows.noisy_image2)
    known = (f1 >= 0) & (f2 >= 0)
    f1, f2 = f1[known], f2[known]
    a, b, y = true[f1], true[f2], rows.result.to_numpy(np.float32)[known]
    pair_f0 = (folds[f1] == 0) & (folds[f2] == 0)
    rng = np.random.default_rng(3780)
    pair_rows = np.flatnonzero(pair_f0)
    rng.shuffle(pair_rows)
    split = len(pair_rows) // 2
    known_allowed = np.triu(np.ones((1026, 1026), dtype=np.float32), k=1)
    known_allowed[0, :] = 0.0
    known_allowed[:, 0] = 0.0
    known_allowed[a[~pair_f0], b[~pair_f0]] = 0.0
    unk = rows.pokemon_id1.isna() & rows.pokemon_id2.isna()
    u_idx = pd.Index(Path("data/unlabeled_paths.txt").read_text().split())
    eu = u_idx.get_indexer(rows.noisy_image1[unk])
    ev = u_idx.get_indexer(rows.noisy_image2[unk])
    uy = rows.result[unk].to_numpy(np.float32)
    with np.load(L / "rx_v1_fold0_scores.npz") as fz:
        v_idx = fz["valid_indices"].astype(np.int64)
        oop = fz["oop_mass"].astype(np.float32)
    return {
        "nof0_tab": nof0_tab, "s0": float(m3["s0"]), "s1": float(m3["s1"]),
        "beta_lap": float(m3["beta_lap"]), "debias": float(m9a["debias_ep"]),
        "pair_rows": pair_rows, "split": split, "y": y, "known_allowed": known_allowed,
        "eu": eu, "ev": ev, "uy": uy, "v_idx": v_idx, "oop": oop,
        "z_lap": z_lap_from_gallery(L / "gallery_rx_top40_f0.npz", v_idx),
    }


def score_rule(name, qm, cand, um, u_cand, ctx, device="cuda"):
    one_pos = np.full(len(ctx["v_idx"]) and 0 or 0, -1)  # placate linters
    del one_pos
    pos = np.full(int(ctx["v_idx"].max()) + 1, -1, dtype=np.int32)
    # v_idx indexes the full labeled array; pos must be sized to max path index
    pos = np.full(int(max(ctx["v_idx"].max(), ctx["pair_rows"].max())) + 1, -1, dtype=np.int32)
    pos[ctx["v_idx"]] = np.arange(len(ctx["v_idx"]))
    pr = ctx["pair_rows"]
    one, two = pos[pr * 0 + 0], pos[pr * 0 + 0]
    # pair_rows indexes known-battle rows, not image indices. Recover image indices
    # the same way milestone 9B does: f1/f2 were already reduced to known rows,
    # so pair_rows selects those. We stored only pair_rows. Rebuild f1/f2 here.
    raise RuntimeError("replaced below")


def main() -> None:
    qm, cand, true, tops, um, u_cand = build_fold0_v9()
    ctx = battle_context_full()
    u_tops = {
        "vit": specialist_top(L / "unl_f0_centroid_vit_v9.npy"),
        "cnx": specialist_top(L / "unl_f0_centroid_convnextv2_v9.npy"),
        "lp": specialist_top(L / "unl_f0_logpolar_spec.npy"),
    }
    print(f"{'rule':16} {'HG_tune':>8} {'HG_test':>8} {'M7_test':>8}", flush=True)
    for name, members, pmax, margin in RULES:
        q = qm
        u = um
        if members is not None:
            agreed = agree_class(tops, members, 2)
            q, fire = apply_swap(qm, cand, agreed, pmax, margin)
            u_agreed = agree_class(u_tops, members, 2)
            u, _ = apply_swap(um, u_cand, u_agreed, pmax, margin)
            print(f"  fire labeled={int(fire.sum())}", flush=True)
        rec = eval_battles(q, cand, u, u_cand, ctx)
        print(f"{name:16} {rec['hg_tune']:8.4f} {rec['hg_test']:8.4f} {rec['m7_test']:8.4f}", flush=True)


def battle_context_full():
    m2 = json.loads((L / "milestone2_pair_table_v4.json").read_text())
    nof0_tab = np.load(Path(m2["active_nof0_table"]))
    m3 = json.loads((L / "milestone3_calibration.json").read_text())["active"]
    m9a = json.loads((L / "milestone9a_exact_quota_debias.json").read_text())["chosen"]
    rows = pd.read_csv("data/train.csv.gz")
    identity = {p: int(v) for side in (1, 2) for p, v in zip(rows[f"noisy_image{side}"], rows[f"pokemon_id{side}"]) if pd.notna(v)}
    paths = sorted(identity)
    true = np.array([identity[p] for p in paths], dtype=np.int64)
    folds = stratified_folds(true - 1, 3, SEED)
    index = pd.Index(paths)
    f1, f2 = index.get_indexer(rows.noisy_image1), index.get_indexer(rows.noisy_image2)
    known = (f1 >= 0) & (f2 >= 0)
    f1, f2 = f1[known], f2[known]
    a, b, y = true[f1], true[f2], rows.result.to_numpy(np.float32)[known]
    pair_f0 = (folds[f1] == 0) & (folds[f2] == 0)
    rng = np.random.default_rng(3780)
    pair_rows = np.flatnonzero(pair_f0)
    rng.shuffle(pair_rows)
    split = len(pair_rows) // 2
    known_allowed = np.triu(np.ones((1026, 1026), dtype=np.float32), k=1)
    known_allowed[0, :] = 0.0
    known_allowed[:, 0] = 0.0
    known_allowed[a[~pair_f0], b[~pair_f0]] = 0.0
    unk = rows.pokemon_id1.isna() & rows.pokemon_id2.isna()
    u_idx = pd.Index(Path("data/unlabeled_paths.txt").read_text().split())
    return {
        "nof0_tab": nof0_tab,
        "s0": float(m3["s0"]), "s1": float(m3["s1"]), "beta_lap": float(m3["beta_lap"]),
        "debias": float(m9a["debias_ep"]),
        "f1": f1, "f2": f2, "pair_rows": pair_rows, "split": split, "y": y,
        "known_allowed": known_allowed,
        "eu": u_idx.get_indexer(rows.noisy_image1[unk]),
        "ev": u_idx.get_indexer(rows.noisy_image2[unk]),
        "uy": rows.result[unk].to_numpy(np.float32),
        "v_idx": np.load(L / "rx_v1_fold0_scores.npz")["valid_indices"].astype(np.int64),
        "oop": np.load(L / "rx_v1_fold0_scores.npz")["oop_mass"].astype(np.float32),
    }


def eval_battles(qm, cand, um, u_cand, ctx, device="cuda"):
    v_idx = ctx["v_idx"]
    z_lap = z_lap_from_gallery(L / "gallery_rx_top40_f0.npz", v_idx)
    pos = np.full(len(np.load("labeled_ids.npy")), -1, dtype=np.int32)
    pos[v_idx] = np.arange(len(v_idx))
    pr = ctx["pair_rows"]
    one, two = pos[ctx["f1"][pr]], pos[ctx["f2"][pr]]
    actual = ctx["y"][pr]
    oop = ctx["oop"]
    beta = ctx["beta_lap"]
    tab = ctx["nof0_tab"]
    allow = ctx["known_allowed"]
    s0, s1 = ctx["s0"], ctx["s1"]
    eu, ev, uy = ctx["eu"], ctx["ev"], ctx["uy"]

    _, _, ul0 = run_unlabeled_bp_hetero(u_cand, um, eu, ev, uy, tab, allow, s0=s0, s1=s1, device=device)
    _, _, tl0, _, _ = target_cavity_import(qm, oop, cand, one, two, allow, ul0, tab, ctx["debias"], device)
    _, _, ul1 = run_unlabeled_bp_hetero(
        u_cand, um, eu, ev, uy, tab, allow, s0=s0, s1=s1, external_log_avail=tl0, device=device,
    )
    qs = adaptive_power_scale(qm, np.clip(1.0 - beta * z_lap, 0.55, 1.45))
    ep_qs = adaptive_power_scale(
        np.concatenate([qm[one], qm[two]], 0),
        np.clip(1.0 - beta * np.concatenate([z_lap[one], z_lap[two]]), 0.55, 1.45),
    )
    e = len(pr)
    pr_hg, _, _, _, _ = target_cavity_import(
        ep_qs, np.concatenate([oop[one], oop[two]]), np.concatenate([cand[one], cand[two]], 0),
        np.arange(e, dtype=np.int32), np.arange(e, 2 * e, dtype=np.int32),
        allow, ul1, tab, ctx["debias"], device, iters=12,
    )
    pr_m7, _, _, _, _ = target_cavity_import(
        qs, oop, cand, one, two, allow, ul1, tab, ctx["debias"], device, iters=12,
    )
    return {
        "hg_tune": score_fn(rmse(pr_hg[:ctx["split"]], actual[:ctx["split"]])),
        "hg_test": score_fn(rmse(pr_hg[ctx["split"]:], actual[ctx["split"]:])),
        "m7_test": score_fn(rmse(pr_m7[ctx["split"]:], actual[ctx["split"]:])),
    }


def target_cavity_import(post, oop, cand, one, two, allow, ul, tab, debias, device, iters=12):
    from joint_constrained_inference import target_cavity_predict
    return target_cavity_predict(
        post, oop, cand, one, two, allow, ul, tab,
        debias=debias, cavity_iters=iters, device=device,
    )


if __name__ == "__main__":
    main()
