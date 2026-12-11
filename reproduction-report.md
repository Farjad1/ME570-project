# Reproduction Report: Experiments, Implementation, and Results

ME570 project. Scope: part 1 of the session plan, the experiments being reproduced. Each entry gives the source, our implementation, the protocol, and the result against the published number or our frozen threshold. All numbers come from the files named in each section.

## Summary

| # | Experiment | Source | Our result | Reference | Status |
|---|---|---|---|---|---|
| 1 | DFormer-Base, NYUv2 RGB-D segmentation | DFormer (official repo) | 55.44 mIoU (40 cls) | 55.6 (paper, multi-scale + flip) | Reproduced. Passes gate (-0.16) |
| 2 | SegFormer-B0, ADE20K semantic segmentation | Xie et al., SegFormer (MMSeg) | 37.40 mIoU (150 cls) | 37.4 (paper, 512x512) | Reproduced |
| 3 | SSPOR: POD + pivoted QR + ridge, sparse depth | Manohar et al., 2018 | Geometry sweep on NYU and SUN (see section 3) | No NYU target in the paper | Partial. Paper's own examples not run |
| 4 | Sparse depth fed to DFormer (extension of 1 and 3) | This project | Best 0.451 mIoU vs 0.508 threshold | Official-depth DFormer, 0.565 (tune split) | Does not pass |
| 5 | Zero-shot SegFormer as NYU baseline | This project | 0.058 pixel mIoU | n/a | Superseded (not valid) |
| 6 | NYU masking with Mask R-CNN (RGB and RGB+depth) | This project | Best val AP50 0.022 | n/a | Trained, weak |

Frozen thresholds for the report split (`data/results/thresholds_dformer.json`): 90% of the DFormer baseline on both scores. Pixel mIoU (10 classes) at least 0.513, object found-and-labeled at least 0.130.

---

## 1. DFormer-Base, NYUv2 RGB-D segmentation

**Source.** DFormer, RGB-D semantic segmentation (official repo, NYUv2 checkpoint `NYUv2_DFormer_Base.pth`). Published NYUv2 result: 55.6 mIoU (paper Table 10). The published number uses multi-scale testing with flip.

**Implementation** (`scripts/dformer_eval.py`).
- Model: the official `EncoderDecoder` from `data/external/DFormer-main`, config `local_configs/NYUDepthv2/DFormer_Base`, with the official checkpoint loaded with strict key checks.
- Decoder: the HAM head uses random NMF bases at inference. The code patches the `.cuda()` calls so it runs on CPU, and fixes the seed for repeatability.
- Input preprocessing (follows the repo loader):
  - RGB: BGR, scaled to [0, 1], ImageNet mean and std.
  - Depth: 8-bit grayscale PNG scaled to [0, 1], normalized with mean 0.48 and std 0.28, replicated to 3 channels.
- Labels: NYU-40 PNG, value minus 1. Unlabeled pixels are ignored.
- Protocol: single scale, no flip, no sliding window, full 480x640 input.
- Data: official NYUv2 test split, 654 frames.

**Metrics.**
- 40-class mIoU: per-class IoU over classes with a nonzero union, averaged with `nanmean`.
- 10-class mIoU: restricted to bed, chair, table, sofa, desk, cabinet, door, window, pillow, and tv. Other predicted pixels count as background.
- Object found-and-labeled: an NYU instance (from the `.mat` instance map) counts as found if a connected component of the predicted mask for its majority class overlaps it with IoU of at least 0.5.

**Results** (`data/results/dformer_baseline.json`).

| Metric | Value |
|---|---|
| mIoU, 40 classes | 0.5544 (paper 0.556) |
| Pixel accuracy, 40 classes | 0.7907 |
| mIoU, 10 classes | 0.5697 |
| Pixel accuracy, 10 classes | 0.7597 |
| Object found-and-labeled | 0.1441 (1,069 instances) |

Per-class IoU (10 classes): bed 0.730, chair 0.686, table 0.537, sofa 0.675, desk 0.256, cabinet 0.651, door 0.436, window 0.531, pillow 0.508, tv 0.688.

**Gap to published.** -0.16 mIoU. Attributed to single-scale and no-flip testing versus the paper's multi-scale and flip. Treated as within tolerance.

**Derived artifact.** Frozen thresholds (90% of baseline), `data/results/thresholds_dformer.json`. These are used by every later sensing run.

**Controls** (tune split, 100 frames, `data/results/dformer_nodepth_tune.json`, `sparse_depth_tune.csv`).

| Depth input to DFormer | mIoU10 | Object |
|---|---|---|
| Official 8-bit depth PNG | 0.565 | 0.176 |
| Our full-density depth, oracle normalization | 0.567 | 0.189 |
| No depth (constant 128) | 0.371 | 0.142 |

Depth is worth about 0.19 mIoU to this model.

---

## 2. SegFormer-B0, ADE20K semantic segmentation

**Source.** SegFormer (MiT-B0 encoder, all-MLP decoder), OpenMMLab weights `segformer_mit-b0_512x512_160k_ade20k`. Published: 37.4 mIoU.

**Implementation** (`scripts/segformer.py`, `scripts/ade_reproduce.py`).
- Model: our own PyTorch implementation of MiT-B0 and the MLP decoder, using MMSeg parameter names so the official weights load with strict key matching.
- Normalization: ImageNet mean and std on the 0 to 255 scale (MMSeg defaults).
- Protocol: resize the short side to 512 keeping aspect ratio (long side capped at 2048). Predict, upsample logits to original size, argmax.
- Labels: ADE annotation PNG. 0 (unlabeled) is ignored, and 1..150 map to 0..149.
- Metric: mIoU over classes present in the labels, accumulated as intersection over union across the dataset.
- Data: ADE20K validation set, 2,000 images.

**Results** (`data/results/ade20k_reproduction.txt`, `ade_reproduce.out`).

| Metric | Value |
|---|---|
| mIoU | 37.40 (published 37.4) |
| Pixel accuracy | 77.68 |
| Classes present | 150 |

Runtime: 354 s for 2,000 images.

**Status.** Reproduced. This run only validates the segmentation code path. ADE20K is not used in the project's NYU experiments, except as the backbone of the zero-shot baseline in section 5.

---

## 3. SSPOR: POD, pivoted QR, and ridge reconstruction (sparse depth)

**Source.** Manohar, Brunton, Kutz, Brunton (2018), data-driven sparse sensor placement for reconstruction. The paper's examples are cylinder wake and faces. It does not test room depth, so there is no NYU target.

**Implementation** (`scripts/geometry_sweep.py`).
- Grid: depth resampled to 80 x 60 pixels, in meters.
- POD basis: SVD of mean-centered depth from the 1,020 NYU train frames only.
- Rank r and ridge gamma: selected on NYU val at P = 100. Candidates r in {10, 20, 40, 80} and gamma in {1e-6, 1e-4, 1e-2, 1e-1, 1}. Selected r = 80 (top of candidate range) and gamma = 1e-4.
- Sensor placement (QR): column-pivoted QR on the transpose of the basis. The first P pivots are the sensor pixels.
- Random: uniform random pixels, 20 seeds.
- Compressed sensing (CS): random pixels, then orthogonal matching pursuit in a 2D DCT dictionary. Run on a 300-frame sample only.
- Reconstruction (POD methods): ridge regression on sensor readings, then dense depth = mean + Psi a.
- Projection bound: best rank-80 reconstruction from all pixels, about 0.191 m (from the sweep run log; not written to the CSV).
- Sensor counts P: 5, 10, 20, 50, 100, 200, 500.

**Primary results: NYU test, 218 frames, depth RMSE in meters** (`data/results/geometry_sweep.csv`).

| P | QR | Random (mean ± std, 20 seeds) | CS |
|---|---|---|---|
| 5 | 1.089 | 1.078 ± 0.010 | n/a |
| 10 | 1.064 | 1.046 | n/a |
| 20 | 1.007 | 0.972 ± 0.017 | 1.346 |
| 50 | 0.732 | 0.811 ± 0.035 | 0.828 |
| 100 | 0.336 | 0.549 ± 0.040 | 0.658 |
| 200 | 0.305 | 0.283 ± 0.016 | 0.486 |
| 500 | 0.288 | 0.211 ± 0.002 | n/a |

Reference points: predicting the mean depth gives 1.112 m.

**Secondary results: SUN RGB-D test, all sensors, 4,396 frames** (same CSV).

| P | QR | Random |
|---|---|---|
| 5 | 1.225 | 1.218 |
| 20 | 1.128 | 1.107 |
| 50 | 0.832 | 0.948 |
| 100 | 0.359 | 0.635 |
| 200 | 0.358 | 0.301 |
| 500 | 0.362 | 0.227 |

By sensor at P = 100, QR versus random: kv1 0.214 vs 0.491, kv2 0.411 vs 0.696, xtion 0.322 vs 0.590, realsense 0.366 vs 0.640. The pattern matches NYU.

**Interpretation.**
- QR beats random only in the mid-range (about 50 to 100 sensors). At P of 200 and above, random placement matches or beats QR.
- The pivots come from the POD variance ranking, which favors walls and floors. This is the likely cause of the crossover. The session flagged this, and a spatial-clustering check was run, but its result is not written to a file in this report.
- Compressed sensing, with a generic basis, is worse than both at every P tested.

**Not done.**
- PySensors cylinder and faces examples to confirm the SSPOR implementation. The user chose to skip this. A synthetic low-rank check was offered but not run.
- The validity of the POD basis for objects, since the POD basis is dominated by large planar surfaces.

---

## 4. Sparse depth fed to DFormer (extension)

**Purpose.** Test whether reconstructed sparse depth can replace full depth as DFormer's depth input without losing much of the baseline (section 1).

**Implementation** (`scripts/sparse_depth_eval.py`).
- Depth source: filled metric depth from the `.mat` file, the same source as the official PNG.
- Shots: N pixels from the full-resolution depth POD basis, placed by QR (greedy Gram-Schmidt on basis rows) or uniformly at random (seeded per frame).
- Reconstruction: level-corrected ridge fit of POD coefficients, in meters.
- Encoding for DFormer: 8-bit, 255 times (d - min)/(max - min).
  - "est" normalization: min and max taken from the reconstruction. This is what a sensor can know.
  - "oracle" normalization: min and max taken from the true depth. This is an upper bound.
- Evaluation: same forward pass and metrics as section 1, on a 100-frame tune subset of the official test split. The other 554 frames are reserved for the report.

**Results** (`data/results/sparse_depth_tune.csv`, `sparse_depth_tune_extra.csv`).

| Input | Shots | Norm | mIoU10 | Object | Depth RMSE (m) |
|---|---|---|---|---|---|
| Official PNG | n/a | n/a | 0.565 | 0.176 | 0 |
| No depth | n/a | n/a | 0.371 | 0.142 | n/a |
| QR | 1 | est | 0.375 | 0.088 | 1.22 |
| Random | 1 | est | 0.378 | 0.108 | 1.17 |
| QR | 3 | est | 0.384 | 0.101 | 1.02 |
| Random | 3 | est | 0.388 | 0.122 | 0.99 |
| QR | 10 | est | 0.406 | 0.128 | 0.89 |
| Random | 10 | est | 0.391 | 0.108 | 0.82 |
| QR | 40 | est | 0.422 | 0.115 | 0.54 |
| Random | 40 | est | 0.410 | 0.101 | 0.58 |
| QR | 100 | est | 0.444 | 0.122 | 0.41 |
| QR | 200 | est | 0.449 | 0.122 | 0.34 |
| QR | 400 | est | 0.451 | 0.115 | 0.29 |
| QR | 10 | oracle | 0.406 | 0.142 | 0.89 |
| QR | 40 | oracle | 0.429 | 0.128 | 0.54 |

Tune threshold: 90% of 0.565, so mIoU10 at least 0.508. This is the tune-split threshold, not the frozen report threshold of 0.513.

**Result.** Does not pass at any shot count, including 400 shots (0.13% of pixels). Sparse depth recovers about 0.08 of the 0.19 mIoU that depth is worth.

**Findings** (`data/results/SUMMARY.md`).
- Normalization is not the bottleneck. Oracle min/max changes results by at most 0.006 mIoU.
- Reconstruction error is the bottleneck.
- The official 8-bit PNG cannot be reproduced exactly from the `.mat` depth (6 to 20 gray levels off). The full-density control matches the official PNG within 0.002, so this does not change the conclusions.

**Not done.** Report-split evaluation (554 frames) for any sparse configuration, since no tune configuration passed. Glimpse-based (RGB window) sensing on top of the baseline is in progress and is not covered here.

---

## 5. Zero-shot SegFormer as an NYU baseline (superseded)

**What was tried.** The ADE20K SegFormer-B0 from section 2 was applied to NYU RGB images without fine-tuning, with ADE classes mapped to our 10 NYU classes (`scripts/baseline_fullres.py`).

**Result** (`data/results/baseline_fullres.csv`).

| Split | Frames | Pixel mIoU | Object found-and-labeled |
|---|---|---|---|
| val | 211 | 0.058 | 0.000 |
| test | 218 | 0.060 | 0.001 |

**Why it is not used.** The object score is near zero, so 90% of baseline is a meaningless threshold. `data/results/thresholds.json` is marked superseded. It was replaced by the DFormer baseline in section 1, which is a valid NYU reference.

---

## 6. NYU masking with Mask R-CNN (trained, not reproduced)

**Purpose.** Class-aware instance masks for the object stage, with and without a sparse-depth channel from glimpses.

**Implementation** (`scripts/masking.py`, `scripts/train_maskrcnn.py`, `scripts/evaluate_pipeline.py`).
- Model: torchvision `MaskRCNN` with a ResNet-18 FPN backbone (ImageNet weights), 10 classes plus background, low-resolution input.
- RGB-only model: 3 input channels.
- RGB+depth model: 5 input channels (RGB plus two extra channels; the depth channel's conv weights are zero-initialized, and conv1 is kept trainable). The second extra channel's content was not verified.
- Training: SGD, lr 0.01, momentum 0.9, weight decay 1e-4, batch size 4, cosine decay with 100-step warmup, seed 0, CPU (MPS hangs in this torch build).
- Depth training: each frame samples K in {1, 2, 4} glimpses, N in {1, 3, 10} shots, and method in {QR, random}.
- Evaluation: NYU test split, with the metrics in section 6.1.

**Results.**

| Model | Best val mask AP50 |
|---|---|
| RGB only | 0.0219 (epoch 5, `train_rgb.log`) |
| RGB + depth | 0.0224 (`train_depth.log`; epoch not checked) |

These are very low. The RGB log ends at epoch 5, and the epoch count was not verified against the run command.

**Evaluation** (`data/results/masking_pipeline.csv`). Found rate is class-agnostic, IoU at least 0.5. Found-and-identified is found and correctly identified.

| Configuration | Shots/frame | Found rate | ID acc on found | Found and identified |
|---|---|---|---|---|
| RGB only | 0 | 0.155 | 0.415 | 0.064 |
| RGB + depth, K=1, N=1, QR | 1 | 0.166 | 0.351 | 0.058 |
| RGB + depth, K=4, N=10, QR | 40 | 0.169 | 0.414 | 0.070 |
| RGB + depth, K=4, N=10, random | 40 | 0.166 | 0.439 | 0.073 |

Identity reference (identity head on GT masks): 0.548 accuracy on 343 objects.

**Interpretation.** Adding depth changes detection and identification only slightly, and the best sparse setting is still below the RGB-only found rate. This matches section 4.

---

## Caveats and deviations

1. **Protocol deviations.** DFormer is single-scale and no-flip (paper is multi-scale and flip, gap -0.16). SegFormer follows the MMSeg protocol and matches exactly.
2. **Splits.** The DFormer baseline uses the official NYU test split (654 frames). Sparse-depth tuning uses a 100-frame subset. Geometry sweeps use a scene-level NYU split (218 test frames). The SUN-only frames are not scene-split from NYU, so SUN test results may include room overlap.
3. **Depth encoding.** The official PNG cannot be reproduced exactly from the `.mat` depth. Effect on results is at most 0.002 mIoU in the controls.
4. **Object metric.** Object found-and-labeled uses NYU instance masks with an IoU of at least 0.5. It is not the same as the SUN box-containment metric in the object sweep (`data/results/object_sweep.csv`). Those numbers are not directly comparable.
5. **Unverified items.** Whether `scripts/object_sweep.py` uses full-box containment or center-in-window detection. The session showed the center-based check at lines 225 to 226, and the containment change was agreed but not confirmed in the code.
6. **Not reproduced.** The SSPOR paper's own examples. Ma and Karaman (2018) and Salloom et al. (2025) are cited as reference scales only; neither is reproduced.

## Source files

| Experiment | Code | Results |
|---|---|---|
| DFormer | `scripts/dformer_eval.py`, `scripts/baseline_fullres.py`, `scripts/dformer_nodepth_control.py` | `data/results/dformer_baseline.json`, `thresholds_dformer.json` |
| SegFormer | `scripts/segformer.py`, `scripts/ade_reproduce.py` | `data/results/ade20k_reproduction.txt`, `ade_reproduce.out` |
| SSPOR geometry | `scripts/geometry_sweep.py` | `data/results/geometry_sweep.csv`, `data/figures/geometry_sweep.png` |
| Sparse depth into DFormer | `scripts/sparse_depth_eval.py` | `data/results/sparse_depth_tune.csv`, `sparse_depth_tune_extra.csv`, `SUMMARY.md` |
| Zero-shot baseline (superseded) | `scripts/baseline_fullres.py` | `data/results/baseline_fullres.csv`, `thresholds.json` |
| Mask R-CNN masking | `scripts/masking.py`, `train_maskrcnn.py`, `evaluate_pipeline.py` | `data/models/train_*.log`, `data/results/masking_pipeline.csv` |
