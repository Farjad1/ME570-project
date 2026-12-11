---
title: "Sparse Pixel Sensing for Indoor Depth: What Small Budgets Accomplish, and Where Placement Stops Helping"
subtitle: "ME570 final project"
---

## Abstract

We asked how few measurements an indoor RGB-D scene needs, and whether the answer depends on what is recovered. Nine stages (0 to 8) tested sparse sensing for depth, segmentation, object detection, and masking, each against a frozen threshold or a stated criterion.

Positive results:

- A linear proper-orthogonal-decomposition (POD) model with ridge regression reconstructs depth to 10% relative RMSE from 600 to 800 randomly placed pixels (0.2 to 0.3% of a 480 × 640 frame).
- At an equal budget equal to the basis rank, pivoted-QR placement beats random placement: 14.7% vs 19.0% at 200 pixels for rank 200.
- Coarse full-frame capture at a 25% pixel budget detects 94% of NYU instances and 99.7% of SUN boxes.
- Ten QR-placed shots per 32 × 32 window cut depth error from 1.37 m to 0.37 m.

Negative results:

- Pivoted QR never reaches 10% at any budget N ≤ R, for any rank from 40 to 400; its error at N = R is 14.7 to 16.9% for R ≥ 80.
- Sparse depth recovers 40 to 47% of the depth benefit to a segmentation network, below the frozen threshold.
- No glimpse, window-segmentation, or masking configuration passes its threshold.
- The original thesis (120 QR-placed sensors reach 10% RMSE) is not supported: RMSE can be brought down to 15.6% with 120 QR-placed sensors, instead of the 10% in our thesis.

## 1. Question and objective

**Question.** What is the smallest number of depth samples per frame that a linear POD reconstruction needs to reach 10% relative depth RMSE, and does pivoted-QR placement reduce it relative to random placement? Stages 2 to 7 ask whether sparse depth or window sensing helps segmentation, object detection, or masking.

**Metric.** For a frame set S of n frames, each with P = 307,200 pixels, and mean depth d̄_S:

$$
\mathrm{rel}(S) = \frac{\sqrt{\frac{1}{nP}\sum_{f\in S}\lVert e_f\rVert^2}}{\bar d_S}
$$

The target is rel ≤ 0.10. The study moved from segmentation to depth alone after Stages 3 to 7 did not pass their thresholds, because depth reconstruction decides whether any downstream use of sparse depth is viable.

## 2. Data and protocol

NYU Depth V2 (labeled): 795 official-train frames build the POD basis; 654 official-test frames split into a 100-frame tune split (seed 2026) and a 554-frame report split. Tune frames select every free choice; report frames give the reported numbers. Stage 2 uses a scene-level NYU split (1,020 train, 218 test). Object-stage checks use SUN RGB-D (4,396 test frames for Stage 2; 730 boxes on matched NYU-test frames for Stage 5). Every rule was fixed before the runs.

## 3. Method

**Basis.** Depth d is standardized, z = (d − μ_g)/σ_g − m̄, with global μ_g, σ_g and per-pixel mean m̄ from the training frames. A snapshot POD gives an orthonormal basis $V \in \mathbb{R}^{P\times 400}$ (max $|V^{\mathsf{T}} V - I| = 5 \times 10^{-10}$). The rank-R model keeps the first R columns V_R. Training energy is 95.4%, 98.3%, and 99.6% at R = 40, 120, and 300.

**Projection floor.** The best error a rank-R linear model reaches with every pixel known is

$$
\text{floor}_R = \frac{1}{\bar d_S}\sqrt{\frac{1}{nP}\sum_f \lVert (I - V_R V_R^{\mathsf{T}}) z_f\rVert^2}
$$

On the report split the floor is 10.75% (R = 40), 9.06% (80), 8.30% (120), 7.10% (250), and 6.44% (400).

**Placement.** Pivoted QR picks one pixel per shot: at each step it takes the pixel whose basis row has the largest residual norm, then deflates the remaining rows. The order depends only on V_R. Semantic variants restrict candidates to layout pixels (sem_layout), non-layout pixels (sem_object), or alternate between them (sem_mix), using a depth-off segmenter. Random placement draws uniform pixels; following the protocol, the label N means M = 100·N pixels, so the random arm uses 100 times more pixels at the same label.

**Reconstruction.** Ridge regression on the N readings: $c = (V_S^{\mathsf{T}} V_S + \gamma I)^{-1} V_S^{\mathsf{T}} z_S$ with γ = 10$^{-4}$ (plain). The level variant first estimates d₀ = mean(z_S) and fits $z_S - d_0\mathbf{1}$. The variant is chosen on tune frames: level in every run. Since V_R is orthonormal, the squared error has a closed form, $\lVert e\rVert^2 = zz + c^{\mathsf{T}}c + d_0^2 P - 2c^{\mathsf{T}}ct - 2d_0\,zsum + 2d_0\,c^{\mathsf{T}}a$, which was checked against the dense reconstruction.

**Thresholds.** Segmentation thresholds are 90% of the DFormer baseline: mIoU10 ≥ 0.513 (report) and ≥ 0.508 (tune); object ≥ 0.130. An object is correct if its localization error is ≤ 0.5 m and extent error ≤ 25%. Random curves are means over five seeds (seed standard deviations ≤ 0.11 points).

## 4. Stages and results

Table 1 summarizes the nine stages. Each is described below, with its verdict and lesson.

**Table 1. Stage summary.**

| Stage | Question | Budget | Result | Threshold | Verdict |
|---|---|---|---|---|---|
| 0. DFormer baseline | Reproduce; value of depth | full frame | 0.554 mIoU40 (published 0.556); depth adds 0.19 mIoU10 | 0.513 | Reproduced |
| 1. SegFormer zero-shot | NYU baseline | — | 0.060 mIoU10; object 0.001 | — | Superseded |
| 2. SSPOR geometry | Does POD + QR work? | P = 5 to 500 | P = 100: QR 0.336 m vs mean-depth 1.112 m | — | Partial |
| 3. Sparse depth to DFormer | Keep the depth gain | 1 to 400 shots | tune: 0.451 at 400 shots (41% of gain) | 0.508 | Fail |
| 3b. Operating points (report) | Same, at chosen budgets | 150 QR; 600 random px | random 0.470 (47%); QR 0.455 (40%) | 0.513 | Fail |
| 4. Glimpses (tune) | Does progressive sensing help? | p = 1/10, 40 shots × 10 | mIoU 0.392; depth 0.54 to 0.41 m | 0.508 | Fail (depth improves) |
| 5. Object stage | Detect and localize | 25% full frame | detect 94% (NYU), 99.7% (SUN); correct ≤ 22% | 0.5 m, 25% | Detection yes; localization no |
| 6. Window depth gate | Depth in 32 × 32 windows | 10 shots / window | 0.37 m vs 1.37 m (mean image); 2× random | none | Positive |
| 7. Masking | Does depth help masks? | 1 to 4 glimpses × 1 to 10 shots | found-and-identified 0.064 to 0.073; AP50 0.022 | none | Fail |
| 8. Depth-only pivot | Smallest budget for 10% | pixels, N = R | random 600–800 px; QR never ≤ 10% | 10% | Random yes; QR no |

**Stage 0.** DFormer-Base reproduces at 0.554 mIoU40 on the 654 official test frames (single scale; published 0.556). On the tune split, official 8-bit depth gives 0.565 mIoU10, full-density depth 0.567, and constant depth 0.371.

![Stage 0: depth controls on the tune split (100 frames). The dashed line is the 0.508 tune threshold.](data/figures/stage0_controls.png){width=45%}

**Lesson.** Depth is worth 0.19 mIoU10 to this model, so any sparse method has to recover a meaningful share of that gain to help downstream.

**Stage 1 (superseded).** Our PyTorch SegFormer-B0 reproduces 37.40 mIoU on ADE20K (published 37.4). Zero-shot transfer to NYU gives 0.060 mIoU10 and an object score of 0.001, too low for a threshold to mean anything. The study switched to DFormer, which was trained on NYU.

**Stage 2 (SSPOR geometry).** On the NYU scene split (218 test frames), QR and random placement give 0.336 m vs 0.549 m at P = 100, and 0.732 m vs 0.811 m at P = 50. At P = 200 random placement is slightly better (0.283 m vs 0.305 m). Compressed sensing is worse than both. SUN RGB-D (4,396 frames) shows the same pattern.

![Stage 2: SSPOR depth RMSE on the NYU scene split (218 frames) for QR, random (mean ± sd, 20 seeds), and compressed sensing. The dotted line is the rank-80 projection bound (0.191 m).](data/figures/stage2_sspor.png){width=55%}

**Lesson.** 100 QR pixels cut depth error by 70% against the mean predictor. The QR advantage fades as P grows, because the pivots follow POD variance, which concentrates on large planar surfaces.

**Stage 3 (sparse depth into DFormer).** On the tune split, QR shots with estimated normalization give 0.406 mIoU10 at 10 shots and 0.451 at 400, against 0.371 with no depth; random gives 0.410 at 40 shots. Oracle normalization changes the score by at most 0.006. On the report split (§4.5), random 600 px scores 0.470 mIoU10 and QR at N = 150 scores 0.455, against 0.378 (depth-off) and 0.572 (depth-on). Both miss the threshold of 0.513. Random is also better on depth error (0.232 m vs 0.390 m). The 600 px point was chosen after seeing report-split results (a user override), so this comparison is a finding, not a pre-declared test.

![Stage 3: reconstructed sparse depth as DFormer input (tune split). Curves are QR and random with estimated normalization; dashed lines are depth-off, official depth, and the threshold.](data/figures/stage3_sparse.png){width=65%}

**Lesson.** Reconstruction error, not normalization, bounds the recovered gain: sparse depth recovers 40 to 47% of it, and random placement at 600 px does better than QR at 150 shots on both segmentation and depth error.

**Stage 4 (glimpses).** A glimpse is a window rendered at density p with QR shots inside it. At p = 1/10 with ten glimpses, mIoU10 saturates near 0.39 whatever the shot count, but depth RMSE falls from 0.54 m to 0.41 m (24%) (Figure 4). At p = 1/100 the first scan is only 48 × 64 pixels and DFormer collapses to about 0.05 mIoU.

![Glimpses (tune split). Left, segmentation saturates; right, depth error keeps falling.](data/figures/stage4_glimpse.png){width=80%}

**Lesson.** Progressive sensing improves depth while segmentation stays flat, so the depth channel gains from more sensing where the segmenter cannot use it.

**Stage 5 (object stage).** Three arms share one budget: full frame, random windows, and saliency windows. A 25% full-frame budget detects 94% of NYU instances and 99.7% of SUN boxes. Window arms at side 0.5 with four windows detect 13 to 49%. Most objects do not fit in a window: at side 0.35 of the frame width, 42% of NYU instances fit, against 78% of SUN boxes (Figure 5). Localization and sizing fail: at most 22% of NYU instances are placed within 0.5 m and 25% extent error (uncalibrated). A +0.36 m depth offset learned on SUN lowers this to 7% and does not transfer.

![Object stage. Left, detection by arm (NYU instances and SUN boxes); right, fraction of objects that fit inside a window of a given side.](data/figures/stage5_objects.png){width=80%}

**Lesson.** Detection is cheap with coarse full-frame capture. The bottleneck is localization, which needs depth at the object, not more coverage.

**Stage 6 (window depth gate).** Ten shots per 32 × 32 window give 0.373 m, 0.460 m, and 0.555 m RMSE at window sides 0.20, 0.35, and 0.50 (NYU validation), against 0.716, 0.900, and 1.078 m for random placement, about twice as large at every size (Figure 6). The mean image gives 1.37 m. The window basis rank is not recorded, so these values are not placed on the Section 5 rank axis.

![Depth inside windows at 10 shots per window (validation split).](data/figures/stage6_window.png){width=55%}

**Lesson.** QR-placed shots are a strong, cheap depth prior inside a region known to contain the scene. They do not find objects, which are larger than windows.

**Stage 7 (masking).** A Mask R-CNN with an ImageNet ResNet-18 FPN backbone, trained for six epochs with SGD (momentum 0.9, weight decay 10$^{-4}$, learning rate 0.01 with warmup and cosine decay, batch 4, seed 0), reaches validation AP50 of 0.022 with or without depth. On the NYU test split (343 objects), found-and-identified rises from 0.064 (RGB only) to 0.073 (four glimpses, ten shots each, random).

![Masking: found-and-identified rate by configuration, NYU test split (343 objects).](data/figures/stage7_masking.png){width=50%}

**Lesson.** Depth adds little to masking when the mask model is weak. The detector is the bottleneck, not the depth channel.

**Stage 8 (depth-only pivot).** Section 5 gives the results (Figures 8 and 9).


## 5. Depth-only results (Stage 8)

**Protocol.** Ranks $R \in \{40, 80, 120, 150, 200, 250, 400\}$. Ranks 40 and 80 were added under a pre-declared addendum after the main sweep, with the same code and rules. Budget N = R for QR and semantic policies; random uses 100·N pixels, N ≤ R. Report split, level variant.

**Table 2. Error at N = R and shots to 10% (relative RMSE, %).**

| R | Floor | qr | sem_mix | Random at 100R px | Random shots to 10% |
|---|---|---|---|---|---|
| 40 | 10.75 | 20.47 | 20.83 | 10.89 (4,000 px) | not reached |
| 80 | 9.06 | 16.89 | 17.76 | 9.16 (8,000 px) | 800 px |
| 120 | 8.30 | 15.60 | 16.97 | 8.37 (12,000 px) | 600 px |
| 150 | 7.91 | 15.75 | 16.51 | 7.98 (15,000 px) | 600 px |
| 200 | 7.45 | 14.73 | 16.15 | 7.52 (20,000 px) | 600 px |
| 250 | 7.10 | 14.70 | 15.94 | 7.17 (25,000 px) | 800 px |
| 400 | 6.44 | 14.97 | 15.62 | 6.49 (40,000 px) | 1,000 px |

No QR or semantic policy reaches 10% at any rank. The pre-declared headline rule (smallest tune-set shots to 10%, ties to the smaller rank) selects random placement at R = 150: 600 pixels on the report split. Adding ranks 40 and 80 does not change it.

**Equal pixel counts (post hoc).** At 200 pixels, QR at rank 200 gives 14.7% and random 19.0%; at rank 250 QR gives 23.7% and random 21.0%. QR wins at equal pixels only when shots equal the rank. Below the rank, random is better.

![Error versus sensed pixels. QR (solid) against shots; random (dashed) against 100·N pixels; log axis. The R = 40 random curve never crosses 10%, because its floor is above the target.](data/figures/final_pixel_axis.png){width=80%}

**Lesson.** QR wins at equal pixels only when its shots equal the rank. Below the rank, random placement gives lower error, so a small budget is better spent on random pixels unless it is matched to the basis rank.

![Rank sweep at N = R. QR is flat near 15%; random at 100R tracks the floor, which crosses 10% between R = 40 and 80.](data/figures/final_rank_sweep.png){width=55%}

**Lesson.** A larger rank lowers the floor but not QR's error at N = R, so only random placement reaches 10%. The rank-40 floor (10.75%) sits above the target, so no linear reconstruction at that rank can reach it.

**Ridge strength (§4.4).** A γ sweep from 10$^{-7}$ to 10$^{-2}$ at N = R gives a best QR value of 15.2% at γ = 10$^{-5}$ (rank 120) and 14.7% at γ = 10$^{-4}$ (rank 200). The tune-selected γ is 10$^{-4}$. No γ brings QR below 14.7%, so the plateau is a property of placement at N = R, not of ridge strength. The shrinkage hypothesis is rejected.

**Conditioning.** The condition number of $V_S^{\mathsf{T}} V_S$ at N = R is 6.6 (rank 40) to 45 (rank 400). The smallest eigenvalue is 8 to 28 times below γ, so the ridge term dominates the weakest directions. The γ sweep shows this does not explain the plateau.

## 6. What small budgets accomplish

**Table 3. Positive results and the budgets that produce them.**

| What we can do | Budget | Result | Stage |
|---|---|---|---|
| Reconstruct depth to 10% with a linear model | 600 to 800 random pixels (0.2–0.3% of frame) | 10% reached at 600 px (R = 120, 150, 200) | 8 |
| Beat random at equal pixels | N = R = 200 pixels | 14.7% (QR) vs 19.0% (random), 23% lower | 8 |
| Halve depth error inside a window | 10 QR shots per window | 0.37 m vs 0.72 m (random); 1.37 m (mean image) | 6 |
| Detect most objects with coarse capture | 25% of pixel budget | 94% of NYU instances; 99.7% of SUN boxes | 5 |
| Recover depth gain for segmentation | 600 random px (operating point) | 47% of depth gain in mIoU10 | 3b |
| Reduce depth error by progressive sensing | 10 glimpses, 40 shots each | depth RMSE 0.54 m to 0.41 m | 4 |
| Cut depth error against the mean predictor | 100 QR pixels (NYU) | 0.336 m vs 1.112 m | 2 |

Lessons.

1. **A few hundred pixels set the cost of depth.** A linear model recovers a frame's depth to 10% from about 600 numbers, not 307,200.
2. **Placement helps only when matched to the model.** QR is the best placement at N = R; below the rank, random is better; restricting to layout pixels hurts (27 to 28% vs 15 to 17%).
3. **Frozen thresholds separated working ideas from failed ones.** Stages 3, 4, and 7 fall clearly short.
4. **Windows suit depth refinement, not object finding.** Most objects do not fit in a window.
5. **Calibration does not transfer.** The SUN depth offset lowers NYU localization.
6. **Compare at matched budgets and units.** Random at label N uses 100 times the pixels of QR at N.

## 7. Limitations

1. Only linear POD with ridge is evaluated; learned or nonlinear completion could change the picture.
2. Ranks 40 and 80 entered through a later addendum; the headline rule was re-applied over all seven ranks and the headline is unchanged.
3. The 600 px segmentation point was chosen after seeing report-split results. The tune-selected 800 px point was not run.
4. Stages use different splits and metrics (scene split on 80 × 60 grid in Stage 2; official split in Stages 0, 3, 8; SUN boxes or NYU instances in Stages 5 and 7). Compare numbers within a stage.
5. Window detection rates differ by 0.05 to 0.08 between `object_sweep.py` and `nyu_instance_detection.py`; the cause is unresolved and both values are reported.
6. The R = 150 QR job was rerun on the analysis day; the reported numbers come from the rerun.
7. The window gate does not record its rank, so Stage 6 is not on the rank axis.
8. The 40-class mIoU was not computed for the §4.5 run; 10-class and object metrics are reported.
9. DFormer and SegFormer citations must be checked before submission.

## 8. Reproduction

Each stage is reproduced by the scripts in `scripts/`. Table 4 gives one row per stage; `docs/REFERENCE.md` lists every script with its command, inputs, outputs, and status. Data placement and dependencies are in `README.md`. Derived arrays (basis, caches, per-chunk `.npz`, model weights) are regenerated, not stored.

**Table 4. Run reference by stage.**

| Stage | Main scripts | Example command | Outputs |
|---|---|---|---|
| 0 | `dformer_eval.py`, `dformer_nodepth_control.py`, `depthoff_predict.py` | `python scripts/dformer_eval.py` | `dformer_baseline.json`, `depthoff/` |
| 1 | `ade_reproduce.py`, `baseline_fullres.py` | `python scripts/ade_reproduce.py` | `ade20k_reproduction.txt` |
| 2 | `build_split.py`, `geometry_sweep.py` | `python scripts/geometry_sweep.py` | `geometry_sweep.csv` |
| 3 | `sparse_depth_eval.py`; §4.5: `sparse_seg_eval.py`, `aggregate_seg_sparse.py` | `python scripts/sparse_seg_eval.py --chunk 0 --nchunks 4` | `sparse_depth_tune.csv`, `seg_sparse/` |
| 4 | `glimpse_eval.py` | `python scripts/glimpse_eval.py --p 0.1 --shots 40 --wscale 2 --frames 100 --out data/results/glimpse/p0.1_S40_w2.csv` | `glimpse/*.csv` |
| 5 | `object_sweep.py`, `nyu_instance_detection.py`, `nyu_localization.py` | `python scripts/nyu_localization.py` | `object_sweep.csv`, `nyu_localization.csv` |
| 6 | `window_depth_gate.py` | `python scripts/window_depth_gate.py` | `window_depth_gate.csv` |
| 7 | `build_mask_cache.py`, `train_maskrcnn.py`, `evaluate_pipeline.py` | `python scripts/train_maskrcnn.py --in-ch 5 --epochs 6 --bs 4 --lr 0.01 --seed 0` | `masking_pipeline.csv`, `models/*.log` |
| 8 | `depth_basis_official.py`, `projection_bound.py`, `sensing_depth_curve.py`, `random_sensing_curve.py`, `aggregate_*.py`, `ridge_gamma_at_R.py`, `final_tables.py`, `stage_figures.py` | `bash scripts/run_rank_sweep.sh`; `bash scripts/run_ranks_40_80.sh`; `python scripts/final_tables.py` | `sensing_curves/`, `final/`, `figures/` |

## References

Ma, F., and Karaman, S. (2018). Sparse-to-dense: Depth prediction from sparse depth samples and a single image. *IEEE ICRA*. arXiv:1709.07492.

Manohar, K., Brunton, B. W., Kutz, J. N., and Brunton, S. L. (2018). Data-driven sparse sensor placement for reconstruction. *IEEE Control Systems Magazine*, 38(3), 63–86. arXiv:1701.07569.

Salloom, T., Zhou, D., and Sun, X. (2025). Geometry-aware sparse depth sampling for high-fidelity RGB-D depth completion in robotic systems. arXiv:2512.08229.

Silberman, N., Hoiem, D., Kohli, P., and Fergus, R. (2012). Indoor segmentation and support inference from RGBD images. *ECCV*.

Song, S., Lichtenberg, S. P., and Xiao, J. (2015). SUN RGB-D: A RGB-D scene understanding benchmark suite. *CVPR*.

Xie, E., et al. (2021). SegFormer: Simple and efficient design for semantic segmentation with transformers. *NeurIPS*. arXiv:2105.15203. (verify)

Yin, B., et al. (2024). DFormer: Rethinking RGBD representation learning for semantic segmentation. *ICLR*. (verify author list and venue)
