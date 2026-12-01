# Pokéwars

Recorded public leaderboard score: **82.34211** (from the project record; not independently rechecked in this update). The file that scored it is `outputs/large/submission_rx_v14_polar_council.csv`, also copied to `submission_latest_best.csv`.

That submission is the v14 council. It keeps the v12 battle-graph inference unchanged and adds specialists trained on sorted battle-solved unlabeled sprites:

- `PolarConvNeXtV2` — 56×36 centroid log-polar ConvNeXt-V2 with angular Fourier magnitudes. This specialist carries most of the council weight.
- `CentroidLogPolarNet` v14 and v12 — the earlier log-polar specialists, still voting on the uncertain tail.
- `CentroidConvNeXtV2` v14 — a small additional vote. Images with `p_max >= 0.95` are left unchanged.

Fold-0 was scored once, after the fusion weights were fit on folds 1 and 2:

| | v12 anchor | v14 |
|---|---:|---:|
| Image top-1 | 0.97344 | 0.97401 |
| Brier | 0.03729 | 0.03638 |
| HG_test | 80.986 | 81.335 |
| M7_test | 80.984 | 81.345 |

## Run

CUDA PyTorch, plus:

```bash
python -m pip install -r requirements_large.txt
```

`cuda_extra/` is a local CUDA library drop and is not in git. If `libcusparseLt.so.0` is missing:

```bash
export LD_LIBRARY_PATH="$(find "$PWD/cuda_extra" -name '*.so*' -printf '%h\n' | sort -u | paste -sd: -):${LD_LIBRARY_PATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

Symmetry check only:

```bash
python milestone14_polar_council_v14.py --smoke-only
```

The full run trains any missing specialist fold, checks Fold-0 against v12, and writes the submission only if that gate passes:

```bash
python milestone14_polar_council_v14.py
```

Existing `*_best.pt` and `*_v7tta.npy` files are skipped.

## What has to be on disk

Git ignores data, checkpoints, and submissions. A clone runs only after these local caches exist:

- `labeled_32x32.npy`, `labeled_ids.npy`, `test_32x32.npy`, `test_paths.txt`
- `unl/test_32x32.npy`, `data/train.csv.gz`, `data/test.csv.gz`, `data/unlabeled_paths.txt`, `data/known_battles.npz`
- `outputs/large/` pair table (`pair_v4_*_blend_table.npy`), calibration JSON, `rx_v1_*.npz`, `rx_ranker_oof.npz`, the three `oof_*.npy` arrays, `transductive_bank_f{0,1,2}.npz`, `bp_v12_unl_*_pack.npz`, and the specialist score arrays named in `milestone14_polar_council_v14.py`

`build_fold_transductive_banks.py` rebuilds the three transductive banks. `milestone1` through `milestone9b` and `milestone12_antitwin_bayes_council.py` are the programs that produced the earlier caches.

## Layout

| File | Role |
|---|---|
| `milestone14_polar_council_v14.py` | Winning entry. Trains the v14 specialists, gates on Fold-0, writes the submission. |
| `milestone12_antitwin_bayes_council.py` | v12 council fuse and the log-polar anti-clone trainer. |
| `milestone9b_orthogonal_council_v9.py` | ConvNeXt-V2 and ViT specialists used as the v9 base. |
| `milestone9a_exact_quota_debias.py` | Species-bias correction with a zero-perturbation gate. |
| `milestone7_specialist_council.py` | Log-polar specialist. |
| `milestone2_pair_table_v4.py`, `milestone3_inference_calibration.py` | Battle-payoff table and the battle-graph calibration the council reads back. |


## Final submission selection (2026-12-01)

The selected versions are **v14 (primary)** and **v12 (backup)**.
Both share the image ensemble and battle-graph pipeline; they are closely related
models, not independent architectures. No public leaderboard score for v12 was
verified in this update.

- [v14 source archive](submission_code/pokewars_v14_code.zip)
- [v12 source archive](submission_code/pokewars_v12_code.zip)

The two ZIP files total about 0.67 MB. They contain current model source plus
available historical upstream preparation/training scripts, dependency lists,
saved validation reports, and a SHA-256 provenance manifest. They exclude data,
checkpoints, prediction caches, CUDA binaries, and submission CSVs.

Validation completed: Python source syntax, ZIP integrity, GPU model execution
and horizontal-flip symmetry smoke tests for both versions, and both existing
submission CSVs (80,000 ordered row IDs, finite results within [0, 10]).
A complete clean rebuild and end-to-end training were **not** rerun. The final
entry points still need the original data and upstream caches. The archives
preserve available source for review; they are not a certified one-command
reproduction environment. See each archive's `SUBMISSION_README.txt` for details.
