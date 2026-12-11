# Reference: how to run the code for each stage

All commands run from the project root with a Python environment that has numpy, scipy, h5py, torch,
torchvision, matplotlib, Pillow, and opencv-python. Replace `python` with your interpreter.
Status: **reported** = output used in the final report; **superseded** = run, but replaced by a later
protocol; **module** = library code, no standalone output; **not run** = script exists but produced no output.

Data placement (not in git; see README): `nyu_depth_v2_labeled.mat` at the project root;
`data/models/segformer_b0_ade.pth`; `data/models/dformer/NYUv2_DFormer_Base.pth`;
`data/external/DFormer-main` (official DFormer code); `data/raw/sunrgbd/`; `data/raw/ade20k/`.

## Stage 0: DFormer baseline and depth controls (report §4.1)

| Script | Purpose | Command | Inputs | Outputs | Status |
|---|---|---|---|---|---|
| `dformer_eval.py` | Reproduce DFormer-Base on NYU test (654 frames) | `python scripts/dformer_eval.py` | NYU .mat, DFormer weights | `data/results/dformer_baseline.json`, `dformer_eval.out` | reported |
| `dformer_nodepth_control.py` | Flat-depth control, tune split | `python scripts/dformer_nodepth_control.py` | tune ids, DFormer weights | `dformer_nodepth_tune.json` | reported |
| `baseline_tune_subset.py` | Official-depth score on first tune frames | `python scripts/baseline_tune_subset.py` | tune ids | `baseline_tune_first30.json` | reported |
| `depthoff_predict.py` | Depth-off predictions for placement and §4.5 | `python scripts/depthoff_predict.py` | NYU test, DFormer weights | `data/results/depthoff/pred40_test.npy` | reported |
| `label_maps.py` | NYU to 10-class label map | (module) | — | — | module |
| `depth_channel.py` | Depth-channel encoding and window sampling | (module) | — | — | module |

## Stage 1: SegFormer reproduction and zero-shot baseline (report §4.2)

| Script | Purpose | Command | Inputs | Outputs | Status |
|---|---|---|---|---|---|
| `segformer.py` | MiT-B0 + all-MLP decoder in torch | (module) | `data/models/segformer_b0_ade.pth` | — | module |
| `ade_reproduce.py` | ADE20K val mIoU (2,000 images) | `python scripts/ade_reproduce.py` | `data/raw/ade20k` | `ade20k_reproduction.txt` | reported |
| `baseline_fullres.py` | Zero-shot NYU baseline | `python scripts/baseline_fullres.py` | NYU .mat | `baseline_fullres.csv` | superseded |

## Stage 2: SSPOR geometry, NYU and SUN (report §4.3)

| Script | Purpose | Command | Inputs | Outputs | Status |
|---|---|---|---|---|---|
| `build_split.py` | Scene-level NYU split | `python scripts/build_split.py` | NYU .mat | `data/manifests/nyu_split.csv` | reported |
| `fullres_fields.py` | Joint basis from a scene split (overlaps official test; not used for headline numbers) | `python scripts/fullres_fields.py` | NYU .mat | `data/fields/` (not in git) | superseded |
| `geometry_sweep.py` | QR vs random vs CS geometry sweep | `python scripts/geometry_sweep.py` | `data/fields/` | `geometry_sweep.csv`, `geometry_sweep.png` | reported |
| `inventory_sunrgbd.py` | SUN RGB-D frame inventory | `python scripts/inventory_sunrgbd.py` | `data/raw/sunrgbd` | `data/manifests/sunrgbd_frames.csv` | reported |
| `show_sunrgbd_examples.py` | SUN examples with 3D boxes | `python scripts/show_sunrgbd_examples.py` | `data/unpacked/sunrgbd` | `sunrgbd_examples.png` | reported |

## Stage 3: sparse depth into DFormer (report §4.4)

| Script | Purpose | Command | Inputs | Outputs | Status |
|---|---|---|---|---|---|
| `sparse_depth_eval.py` | Reconstructed sparse depth as DFormer input, tune split | `python scripts/sparse_depth_eval.py` | tune ids, `data/fields_official` | `sparse_depth_tune.csv`, `sparse_depth_tune_extra.csv` | reported |

## Stage 4: window glimpses (report §4.5)

| Script | Purpose | Command | Inputs | Outputs | Status |
|---|---|---|---|---|---|
| `depth_channel.py` | Window POD, shot selection, reconstruction | (module) | — | — | module |
| `glimpse_eval.py` | Glimpse sensing sweep (density `--p`, shots `--shots`, window scale `--wscale`) | `python scripts/glimpse_eval.py --p 0.1 --shots 40 --wscale 2 --frames 100 --threads 3 --out data/results/glimpse/p0.1_S40_w2.csv` | tune ids, DFormer | `data/results/glimpse/*.csv` | reported |

## Stage 5: object stage (report §4.6)

| Script | Purpose | Command | Inputs | Outputs | Status |
|---|---|---|---|---|---|
| `object_sweep.py` | Containment detection, localization, sizing (SUN boxes) | `python scripts/object_sweep.py` | SUN manifest, NYU test | `object_sweep.csv` | reported |
| `nyu_instance_detection.py` | Detection against NYU instance masks | `python scripts/nyu_instance_detection.py` | NYU .mat | `nyu_instance_detection.csv` | reported |
| `nyu_localization.py` | Localization, sizing, and size distribution (NYU instances) | `python scripts/nyu_localization.py` | NYU .mat, SUN manifest | `nyu_localization.csv`, `size_distribution_nyu_vs_sun.csv` | reported |

## Stage 6: window depth gate (report §4.7)

| Script | Purpose | Command | Inputs | Outputs | Status |
|---|---|---|---|---|---|
| `window_depth_gate.py` | Depth inside 32 × 32 windows, 1–10 shots, NYU validation | `python scripts/window_depth_gate.py` | NYU .mat, validation split | `window_depth_gate.csv` | reported |

## Stage 7: masking (report §4.8)

| Script | Purpose | Command | Inputs | Outputs | Status |
|---|---|---|---|---|---|
| `build_mask_cache.py` | Low-resolution RGB, depth, and masks per frame | `python scripts/build_mask_cache.py` | NYU .mat | `data/cache/` (not in git) | reported |
| `masking.py` | Shared model, depth-channel inputs, inference | (module) | — | — | module |
| `train_maskrcnn.py` | Train RGB-only (`--in-ch 3`) or RGB+depth (`--in-ch 5`) model | `python scripts/train_maskrcnn.py --in-ch 5 --epochs 6 --bs 4 --lr 0.01 --seed 0 --threads 4` (logs show 6 epochs; the default is 10) | `data/cache/` | `data/models/maskrcnn_*.pt`, `train_*.log` | reported |
| `identify.py` | Identity head on masked crops | (module) | — | — | module |
| `evaluate_pipeline.py` | Masking and identification on NYU test (343 objects) | `python scripts/evaluate_pipeline.py` | models, test cache | `masking_pipeline.csv`, `eval_pipeline.out` | reported |

## Stage 8: depth-only sensing (report §5)

| Script | Purpose | Command | Inputs | Outputs | Status |
|---|---|---|---|---|---|
| `depth_basis_official.py` | POD basis from official train (795 frames) | `python scripts/depth_basis_official.py` | NYU .mat | `data/fields_official/depth_basis.npy` (not in git) | reported |
| `projection_bound.py` | Projection floors, tune and report | `python scripts/projection_bound.py` | basis | `projection_bound.json` | reported |
| `sensing_depth_curve.py` | QR policies (qr, sem_*), budget N = R, chunked | `python scripts/sensing_depth_curve.py --rank 120 --budget 120 --chunk 0 --nchunks 4 --threads 2` | basis, depth-off preds | `data/results/sensing_curves/curves_R*_chunk*.npz` (not in git) | reported |
| `random_sensing_curve.py` | Random placement, M = 100 N pixels, 5 seeds | `python scripts/random_sensing_curve.py --rank 120 --chunk 0 --nchunks 4` | basis | `random_R*_chunk*.npz` (not in git) | reported |
| `run_rank_sweep.sh` | Driver for R = 120, 150, 200, 250, 400 (QR and random) | `bash scripts/run_rank_sweep.sh` | — | as above | reported |
| `run_ranks_40_80.sh` | Driver for R = 40 and 80 (EXPERIMENTS §4.6) | `bash scripts/run_ranks_40_80.sh` | — | as above | reported |
| `aggregate_depth_curves.py` | Aggregate QR curves per rank; variant chosen on tune | `python scripts/aggregate_depth_curves.py 120` (add `400` for the budget-400 extension) | chunk npz | `summary_R*.json`, `depth_error_vs_shots_R*.csv` | reported |
| `aggregate_random.py` | Aggregate random curves per rank | `python scripts/aggregate_random.py 120` | chunk npz, QR summary | `summary_random_R*.json`, `depth_error_vs_shots_random_R*.csv` | reported |
| `headline_sensing.py` | Tune-selected headline rank and figure (EXPERIMENTS §4.3, rule 8) | `python scripts/headline_sensing.py` | summaries | — | not run (no output; headline applied by hand, see §5.1) |
| `ridge_gamma_at_R.py` | Gamma sweep at N = R (EXPERIMENTS §4.4) | `python scripts/ridge_gamma_at_R.py` | saved sequences | `ridge_gamma_sweep.json` | reported |
| `sparse_seg_eval.py` | Segmentation at operating points, report split (EXPERIMENTS §4.5) | `python scripts/sparse_seg_eval.py --chunk 0 --nchunks 4 --threads 3` | DFormer, saved sequences | `data/results/seg_sparse/seg_chunk*.npz` (not in git) | reported |
| `aggregate_seg_sparse.py` | Aggregate §4.5 and check frozen thresholds | `python scripts/aggregate_seg_sparse.py` | seg chunks, depth-off preds | `seg_sparse/summary_report554.json` | reported |
| `final_tables.py` | Tables 1 to 4 and checks for §5 | `python scripts/final_tables.py` | summaries, curves | `data/results/final/*`, `data/figures/final_*.png` | reported |
| `stage_figures.py` | Per-stage figures (Stages 0 to 7) | `python scripts/stage_figures.py` | existing CSVs | `data/figures/stage*.png` | reported |

## Full reproduction order

1. Place the data (README), then run Stage 0 and Stage 1 scripts.
2. Stage 2 to Stage 7 scripts, in any order after their inputs exist.
3. Stage 8 in this order: `depth_basis_official.py`, `projection_bound.py`, the two drivers, the aggregators, `ridge_gamma_at_R.py`, `sparse_seg_eval.py` then `aggregate_seg_sparse.py`, and finally `final_tables.py` and `stage_figures.py`.
