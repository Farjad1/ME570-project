# Experiments: sparse depth sensing for scene understanding (ME570)

This document records every experiment, its protocol, and its result, in the order they were run.
Pre-declared rules are written before the run they govern. Where a rule was changed after seeing
a result, the change is stated.

## 1. Question and references

- **Objective.** Least number of laser shots per frame that reaches **10% relative depth RMSE**
  on the official NYU v2 test frames. Relative RMSE = RMSE over all test pixels divided by the
  mean depth over the same pixels (dataset level, full 480 x 640 frame).
- **Policies compared.** Data-driven pivoted QR (`qr`) and semantic QR (`sem_*`, placement guided
  by the depth-off segmenter). No random placement.
- **Baseline-off reference.** DFormer-Base with the depth channel set to a constant (depth-off).
- **Full-information reference.** DFormer-Base with the official depth map (depth-on).
- **Published anchor.** DFormer-Base NYUv2 checkpoint, 55.6 mIoU (multi-scale + flip). Our
  single-scale reproduction is 55.44 mIoU (40 class), within the gate.
- **Splits.** Tune: 100 fixed frames of the official test (`data/manifests/dformer_tune_ids.txt`,
  seed 2026). Report: the other 554 (`data/manifests/dformer_report_ids.txt`). The full 654 is a
  reference only.
- **Depth basis.** Built from the 795 official NYU train frames only (`scripts/depth_basis_official.py`),
  so no test frame enters the basis. The earlier joint basis (`data/fields/joint_basis.npy`) was
  built from a scene-split train set that overlaps the official test, and is not used for any
  reported number.

## 2. Depth basis and feasibility bound

- Standardized depth `z = (d - mu_g) / sigma_g - mean`, with `mu_g`, `sigma_g` global scalars over
  the 795 train frames and `mean` the per-pixel mean. Snapshot POD gives an orthonormal basis `V`
  (307200 x 400). Energy at rank 40 / 80 / 120 / 200 / 300 = 0.954 / 0.975 / 0.983 / 0.991 / 0.996.
- **Projection bound** (`scripts/projection_bound.py`): the best relative error any rank-R
  reconstruction in span(V_R) can reach, relative to mean depth. Also computed with a constant
  offset added to the span (`with-level`), which is the floor for the level-corrected variant.
  The two differ by at most 0.01 points, so the constant adds almost nothing.
- **Split matters.** The report split is easier than tune (its floors are lower). Comparisons
  against a floor must use the same split as the curve.

| Rank R | Floor, report (554) | Floor, tune (100) |
|---|---|---|
| 40 | 10.75% | 11.61% |
| 80 | 9.07% | 9.89% |
| 120 | 8.30% | 9.04% |
| 150 | 7.91% | 8.63% |
| 200 | 7.45% | 8.09% |
| 250 | 7.11% | 7.73% |
| 300 | 6.84% | 7.44% |
| 400 | 6.45% | 7.01% |

Mean depth: 2.598 m (tune). Report and tune values are in `data/results/projection_bound.json`.

**Correction.** Section 4.1 and the earlier 4.2 diagnosis quote the tune floor 9.04% at rank 120 as
the floor against which the report-split curve was judged. The report-split floor at rank 120 is
8.30%. The conclusion in 4.1 and 4.2 (QR at N = R sits well above the floor) is unchanged.

## 3. Sensing protocol (shared by all runs below)

- **Sensor.** One pixel per shot, read as the true standardized depth at that pixel.
- **Policies (4 sequences, one per policy and frame).**
  - `qr`: pivoted Gram-Schmidt over the rows of `V` (first pick = largest row norm, then deflate).
  - `sem_layout`: the same QR restricted to pixels that the depth-off segmenter predicts as
    wall, floor, or ceiling (NYU-40 ids 1, 2, 22).
  - `sem_object`: the same QR restricted to all other predicted pixels (every non-layout NYU-40
    class). Note: this is not restricted to the 10 scored object classes; see open item O2.
  - `sem_mix`: alternating `sem_layout` and `sem_object` picks (layout on even shots, 50/50).
  - The depth-off prediction is an RGB-only forward pass. No depth information enters placement.
- **Reconstruction.** Ridge fit of the `R` coefficients, `gamma = 1e-4`, using only the shots.
  Two variants, chosen on tune only (lower mean relative error for `qr`):
  - `plain`: `c = (Vs'Vs + gamma I)^-1 Vs' zs`.
  - `level`: `d0 = mean(zs)`, `c = (Vs'Vs + gamma I)^-1 Vs'(zs - d0)`.
- **Error.** Computed exactly in coefficient space (orthonormal `V`):
  `||e||^2 = zz + c'c + d0^2 P - 2 c'ct - 2 d0 zsum + 2 d0 c'a`. Verified against the dense
  reconstruction (orthonormality error 5e-10).
- **Metric.** Dataset relative RMSE = `sqrt(sum SSE / (n P)) / mean depth`, pooled over the frames
  in a split. Bootstrap CI over frames (500 resamples, report split).
- **Shots-to-10%.** Smallest `N` on the grid with relative RMSE <= 10%. "Not reached" if no grid
  point qualifies. The full error-versus-shots curve is reported for every run.

## 4. Runs

### 4.1 Rank 120, budget 120 (pre-declared rank rule)

- **Rule (from the earlier plan).** Choose the smallest rank in {120, 200, 300, 400} whose tune-set
  projection bound is <= 10%. This selects R = 120 (bound 9.04%). Budget = R, because the QR
  sequence has R informative picks.
- **Run.** `scripts/sensing_depth_curve.py --rank 120` on all 654 official test frames, 4 parallel
  chunks. Aggregation `scripts/aggregate_depth_curves.py 120`.
- **Result (report split, 554 frames, level ridge).** Relative RMSE (%) by shots:

| Shots | qr | sem_mix | sem_object | sem_layout |
|---|---|---|---|---|
| 1 | 49.4 | 48.9 | 49.9 | 48.9 |
| 10 | 39.4 | 39.2 | 39.8 | 40.5 |
| 40 | 34.2 | 34.1 | 34.3 | 35.8 |
| 80 | 26.5 | 27.4 | 27.3 | 30.4 |
| 120 | **15.6** | 17.0 | 19.5 | 27.5 |

- **Shots to 10%:** not reached within 120 shots for any policy. The projection floor of this basis
  at rank 120 is 9.04%, and the reconstruction at N = R is ill-conditioned (exact interpolation),
  which lifts the curve well above the floor at N = R.
- **Frames out of shots:** 0 for every policy at N <= 120 (`n_invalid`).
- **Superseded run.** An earlier run of the same script let the policies fall back to random
  pixels once the QR sequence saturated (N > 120). Its 400-shot numbers (QR 10.1%, sem_mix 10.5%)
  are contaminated by random picks and are not used. The outputs are kept in
  `data/results/sensing_curves/superseded_random_fallback/`. The N <= 120 values from that run
  are identical to the clean run above, which confirms no random pick entered the N <= 120 curves.
- **Segmentation references (test, 654 frames).** Depth-off DFormer: 0.378 mIoU10, 0.383 mIoU40.
  Depth-on DFormer: 0.570 mIoU10, 0.554 mIoU40.

### 4.2 Rank 120, deterministic extension past R (budget 400) (pre-declared 2026-12-11)

**Why.** The 4.1 result shows that the budget of exactly R shots is ill-conditioned at N = R, and
10% is not reached within it. This run tests whether shots beyond the rank close the gap to the
projection floor (9.04%), without changing the basis or the rank.

**Rule (declared before running).**
1. Basis, rank, reconstruction (ridge, gamma 1e-4, level/plain chosen on tune), and metric are
   unchanged from 4.1.
2. Shots 1..R for each policy: identical to 4.1 (pivoted QR, deflation).
3. Shots R+1..400 (**leverage continuation**): once a policy's deflated QR has R picks or its
   informative residual is exhausted, it continues by taking, among the unused candidate pixels of
   that policy, the pixel with the largest original row norm `||V_i||^2` (basis leverage), ties
   broken by lowest pixel index. This is deterministic and uses no random numbers.
4. A policy's candidate set is the same as in 4.1 (semantic restriction from the depth-off
   prediction, sem_mix alternating). If a candidate set is empty the policy is marked out of shots
   and its error is NaN for the affected N. No random fallback.
5. Grid: 1..400 (same grid as 4.1 with 140..400 added).
6. The variant (`plain` or `level`) is chosen on tune frames only, as in 4.1.
7. Shots-to-10% is the smallest grid N with report-split relative RMSE <= 10%. If none, report
   "not reached" and the floor reached.

**Checks.** For N <= 120 the new run must reproduce the 4.1 numbers exactly. This is verified
before the 4.2 numbers are reported.

**Result.** (report split, 554 frames; chosen variant `level` by tune mean, tune scores 0.349 level vs 0.354 plain)

| Shots | qr | sem_mix | sem_object | sem_layout |
|---|---|---|---|---|
| 40 | 34.2 | 34.1 | 34.3 | 35.8 |
| 80 | 26.5 | 27.4 | 27.3 | 30.4 |
| 120 | **15.6** | 17.0 | 19.5 | 27.5 |
| 140 | 15.9 | 17.2 | 19.9 | 27.9 |
| 200 | 16.7 | 17.9 | 21.3 | 28.9 |
| 300 | 17.4 | 18.5 | 22.6 | 29.9 |
| 400 | 17.9 | 18.7 | 23.2 | 30.3 |

- **Shots to 10%: not reached** for any policy within 400 shots (bootstrap CI not defined).
- **Error rises after N = 120.** Adding leverage shots makes the level-corrected fit worse
  (QR 15.6% at 120 to 17.9% at 400). The plain variant is slightly better beyond 120 (QR 17.0% at
  400) but still far above the 9.04% floor.
- **Diagnosis.** Leverage continuation picks clustered pixels. The 280 late picks per frame come
  from a small high-norm region (e.g., rows 130825, 125075, 131465, 125074 are adjacent pixels).
  Redundant shots add little information, and the level estimate (mean of the shots) becomes
  biased toward that region. This is a property of the continuation rule, not of the basis.
- **Frames out of shots:** 0 for every policy.
- **Conclusion for the objective.** The deterministic extension past R, as pre-declared here, does
  not reach 10% and makes the curve worse. The rank-120 result stands: 10% not reached within 400
  shots. Options for the next step are listed under the next section.
- **Output files.** `data/results/sensing_curves/depth_error_vs_shots_R120_B400.csv`,
  `summary_R120_B400.json`, `data/figures/depth_error_vs_shots_R120_B400.png`.
  Log: `data/results/sensing_curves/aggregate_R120_B400.out`.

### 4.3 Rank sweep with stop-at-N, and random placement (pre-declared 2026-12-11, before any run)

**Why.** Section 4.2 showed that shots past the rank are not useful with leverage picks. The
question is now the least shot count, with the rank as the basis dimension and the shot budget
capped at that rank. Random placement is added as a reference at a larger pixel count.

**Rule (declared before running).**
1. **Ranks:** R in {120, 150, 200, 250, 400}. Basis = first R columns of the official-train POD basis.
2. **QR policies (qr, sem_layout, sem_object, sem_mix):** deflated pivoted QR, stop at N = R.
   The budget is R shots. No leverage continuation. For R = 120 the result is the section 4.1
   run (unchanged, it already stops at R). The other ranks are new runs with the same code and
   `--budget` = R.
3. **Grid:** N in {1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 80, 100, 120, 140, 160,
   200, 250, 300, 350, 400}, restricted to N <= R.
4. **Random placement:** uniform over all 307200 pixels of the frame, no semantic restriction.
   Nested permutations: for each frame and seed, one permutation; the first M pixels give the
   count M. Seeds: 5 per frame, seeded by (test id, seed) so runs are reproducible.
5. **Random counts:** M = 100 x N for each N in the grid above with N <= R. The cap is therefore
   100 x R (12,000 at R = 120; 15,000 at R = 150; 20,000 at R = 200; 25,000 at R = 250;
   40,000 at R = 400). Reconstruction for random uses the same ridge (gamma = 1e-4).
6. **Reconstruction variant (per rank):** chosen on tune frames only, by the mean relative error of
   `qr` over the grid (the same rule as section 4.1). The chosen variant is applied to all policies
   at that rank, including random. The other variant is also reported.
7. **Metric:** dataset relative RMSE on the report split (554 frames), as in section 3. For random,
   the metric is computed per seed and averaged over seeds; the reported curve is that mean.
8. **Headline rank, per policy (qr, sem_layout, sem_object, sem_mix, random):** the rank with the
   smallest tune-set shots-to-10%, ties broken by the smaller rank. Then report that rank on the
   report split. If a policy does not reach 10% on tune at any rank, it is reported as not reached
   at every rank. All ranks stay in the curves; no selection is applied to the full curves.
9. **Shots-to-10%** is the smallest grid count with relative RMSE <= 10%.
10. **Reference lines:** depth-off segmenter 0.378 mIoU10 and depth-on 0.570 mIoU10 (test, 654
    frames), as in section 4.1. They are not used to choose any number.

**Checks.** For R = 120, the 4.3 QR numbers must equal the section 4.1 numbers (same run).
For random, the incremental Gram formula must agree with a direct least-squares computation on
one frame.

**Deviation (recorded before reporting numbers).** The grid as written omits N = R for R = 150
(the grid's last point below 150 is 140). The rule "the budget is R" needs N = R on the grid, so N = R
was added for every rank (only R = 150 changed). The R = 150 QR and random runs were rerun with this
grid; the first R = 150 run is discarded. R = 120, 200, 250, 400 already contain N = R.

**Results (report split, 554 frames, level variant chosen on tune for each rank).**

Floors are the report-split projection bounds with the constant direction (section 2).

| R | Floor | qr at N=R | sem_mix at N=R | sem_object at N=R | sem_layout at N=R | random 600 px | random 1000 px | random 100 R px |
|---|---|---|---|---|---|---|---|---|
| 120 | 8.30% | 15.6% | 17.0% | 19.5% | 27.5% | 9.73% | 9.05% | 8.37% |
| 150 | 7.91% | 15.8% | 16.5% | 19.4% | 27.7% | 9.70% | 8.83% | 7.98% |
| 200 | 7.45% | 14.7% | 16.2% | 19.5% | 28.0% | 9.91% | 8.67% | 7.52% |
| 250 | 7.10% | 14.7% | 15.9% | 19.5% | 28.1% | 10.32% | 8.63% | 7.17% |
| 400 | 6.44% | 15.0% | 15.6% | 19.9% | 28.5% | 12.44% | 9.05% | 6.49% |

- **Shots to 10% (report).** No QR or semantic policy reaches 10% at any rank within N <= R.
  Random reaches 10% at 600 px (R = 120, 150, 200), 800 px (R = 250), and 1000 px (R = 400).
- **Headline per policy (tune-selected rank):**

| Policy | Rank (tune) | Shots to 10%, tune | Shots to 10%, report |
|---|---|---|---|
| qr, sem_layout, sem_object, sem_mix | not reached at any rank | - | - |
| random (pixels) | 150 | 800 px | 600 px |

- **Floor gap at N = R.** For all QR policies, the error at N = R is 14.7% to 15.8% (qr) regardless
  of rank, while the floor falls from 8.3% to 6.4%. The gap is the interpolation problem at N = R
  (section 4.1), not a basis limit.
- **Random at 100 x R pixels** is within 0.1 to 0.3 points of the floor for every rank, so the
  random reconstruction does reach the basis limit once it is oversampled.
- **Random at a fixed pixel count gets worse at larger ranks**: 600 px gives 9.7% at R = 150 but
  12.4% at R = 400. A larger basis needs more pixels to be determined.
- **Matched pixel count.** At about 120 pixels, qr at N = R = 120 (15.6%) is roughly on par with random
  at 100 to 120 pixels (about 18% from the random curve). QR is therefore not clearly better per
  pixel in this regime. It cannot exceed N = R, so it never reaches 10%.
- **Seed spread.** Standard deviation over the 5 random seeds is at most 0.02 points at 1000 px and
  above; the random curves are essentially deterministic at these counts.
- **Figure.** `data/figures/rank_sweep_depth.png` (one panel per policy, curves per rank, 10% line).
- **Files.** `data/results/sensing_curves/summary_R{R}.json`, `summary_random_R{R}.json`,
  `headline_sensing.json`, `depth_error_vs_shots_R{R}.csv`, `depth_error_vs_shots_random_R{R}.csv`.
  Driver: `scripts/run_rank_sweep.sh`. Floors: `data/results/projection_bound.json`.

### 4.4 Ridge tuning at N = R (pre-declared before running, tune only for selection)

**Why.** QR error at N = R is about 15% at every rank (section 4.3), far above the floor. The
suspected cause is the ridge term: with exactly R shots the fit is nearly unregularized. The
eigenvalues of `Vs'Vs` scale roughly as N/P (about 5e-4 at N = 150), so gamma = 1e-4 may be a
large or a small regularizer depending on the shots. This test changes only gamma. It picks no new
pixels.

**Rule (declared before running).**
1. Shots: the saved QR and semantic sequences of the 4.3 runs (no new picks). Policies: qr,
   sem_layout, sem_object, sem_mix. Level variant (the variant chosen per rank in 4.3).
2. Gamma grid: {1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2}.
3. **Selection:** on the 100 tune frames, at rank 150 and N = 150 only, the gamma that minimizes the
   mean over the four policies of relative depth RMSE. Ties go to gamma = 1e-4.
4. **Report:** on the 554 report frames, for every rank and every N <= R, for the selected gamma.
   Also report the full gamma sweep at N = R on the report split, for transparency only.
5. The 4.3 numbers (gamma = 1e-4) stay the primary sensing results. The selected gamma is a
   separate variant. No gamma is chosen from report-split numbers.

**Results.** Selection (tune, rank 150, N = 150, mean over the four policies): gamma = 1e-4
(tune 21.39%), with 1e-5 close behind (21.47%). Selected gamma = 1e-4, which is the value already used
in 4.3. Gamma 1e-4 reproduces the 4.3 numbers at N = R (for example qr at rank 120: 15.60%, rank 150:
15.75%).

Report split, qr at N = R, relative RMSE (%) by gamma:

| R | 1e-7 | 1e-6 | 1e-5 | 1e-4 | 1e-3 | 1e-2 |
|---|---|---|---|---|---|---|
| 120 | 17.34 | 17.01 | 15.19 | 15.60 | 26.09 | 32.33 |
| 150 | 18.49 | 17.96 | 15.56 | 15.75 | 25.50 | 32.13 |
| 200 | 20.34 | 19.38 | 15.71 | 14.73 | 24.04 | 31.65 |
| 250 | 20.95 | 19.91 | 16.04 | 14.70 | 23.34 | 31.41 |
| 400 | 24.38 | 22.66 | 17.17 | 14.97 | 21.81 | 30.50 |

- **Conclusion.** No gamma brings QR at N = R below about 14.7%. Small gammas (1e-7 to 1e-6) are
  worse, and large gammas (1e-3 and up) are much worse. The gap to the floor is not a ridge-strength
  effect. Item 3a (ridge tuning) is a negative result.
- Semantic policies show the same pattern (all at N = R, not shown in the table; full values in
  `data/results/sensing_curves/ridge_gamma_sweep.json`).
- Files: `scripts/ridge_gamma_at_R.py`, `data/results/sensing_curves/ridge_gamma_sweep.json`,
  `ridge_gamma_sweep.out`.

### 4.5 Sparse-depth segmentation at the operating points (pre-declared before running)

**Why.** The project objective is segmentation quality. This tests whether the sparse depth from
the sensing policies keeps DFormer's segmentation near the full-information reference.

**Frames.** The 554 report frames.

**Configurations (DFormer-Base, same forward and metrics as sections 3 and 4.1).**
1. **Depth-on (reference, full information):** official 8-bit depth PNG.
2. **Depth-off (baseline-off reference):** flat depth 128. Uses the stored predictions in
   `data/results/depthoff/pred40_test.npy`, which come from the same forward pass.
3. **Random, 600 px:** uniform pixels, seed 0 of the section 4.3 permutations, level ridge with
   gamma = 1e-4, rank 150 basis.
4. **QR, N = 150:** saved rank-150 QR sequence, level ridge, gamma = 1e-4.
5. **sem_mix, N = 150:** saved rank-150 sem_mix sequence, level ridge, gamma = 1e-4.

**Depth encoding.** The reconstructed depth is converted to 8 bits with min and max estimated from
the reconstruction, as in the earlier sparse-depth protocol (`scripts/sparse_depth_eval.py`).

**Operating point for random (chosen by the user).** The tune-selected count for rank 150 is 800 px
(section 4.3). The user chose 600 px, the report-split shots-to-10% value. This choice was made after
seeing report-split results, and it is recorded here as a user override. The 800 px point is not run.

**Metrics.** 10-class pixel mIoU, 40-class mIoU, object found-and-labeled (IoU >= 0.5), and depth
RMSE, all on the same 554 frames.

**Frozen thresholds (from section 4.1, unchanged).** mIoU10 >= 0.513 and object >= 0.130 (90% of the
full-test depth-on baseline). Also reported: 90% of the report-split depth-on baseline.

**Results (report split, 554 frames, 921 objects; DFormer-Base, single-scale).**

| Configuration | mIoU10 | Fraction of depth gain (mIoU10) | Object found-and-labeled | Fraction of depth gain (object) | Depth RMSE (m) | Frozen thresholds (0.5128 / 0.1297) |
|---|---|---|---|---|---|---|
| Depth-on (full information) | 0.5721 | 100% | 0.1444 | 100% | - | pass |
| Random 600 px | 0.4697 | 47% | 0.1075 | 40% | 0.232 | fail |
| QR N = 150 | 0.4549 | 40% | 0.1053 | 37% | 0.390 | fail |
| sem_mix N = 150 | 0.4566 | 41% | 0.0977 | 25% | 0.408 | fail |
| Depth-off (baseline-off) | 0.3778 | 0% | 0.0825 | 0% | - | fail |

"Fraction of depth gain" = (config - depth-off) / (depth-on - depth-off).

- **Thresholds.** No sparse configuration reaches the frozen thresholds (mIoU10 0.5128, object 0.1297).
  Random 600 px is closest, at 47% of the mIoU gain. Reference: 90% of the report-split depth-on
  mIoU10 is 0.5149, so the frozen threshold is just below it.
- **Random 600 px** recovers about half of the mIoU gain from depth, with a depth RMSE of 0.23 m.
  QR and sem_mix at N = 150 recover about 40%, with depth RMSE of 0.39 to 0.41 m. The depth RMSE
  ordering matches the segmentation ordering here: random 600 px has the lowest relative error
  (9.7% vs 15.8% for QR at N = 150, report split), so the two metrics agree on this comparison.
- **Deviation (metric not computed).** The 40-class mIoU declared in 4.5 was not computed in this run.
  The run saved only 10-class confusion matrices. The 10-class and object metrics are reported.
- **Caveat on the operating point.** The 600 px random count was chosen by the user after seeing
  report-split results (see the override note above). The tune-selected 800 px point was not run.
- **Files.** `scripts/sparse_seg_eval.py` (four chunks, 4 forwards per frame), `scripts/aggregate_seg_sparse.py`,
  `data/results/seg_sparse/seg_chunk{0..3}of4.npz`, `summary_report554.json`, logs `run_chunk{0..3}.out`.
  Run time about 69 minutes wall-clock with four chunks at three threads each.

**Results.** (see table above)

### 4.6 Ranks 40 and 80 (pre-declared 2026-12-11, before any run)

**Why.** Sections 4.1 and 4.3 excluded ranks 40 and 80 from the candidate set (the rule in 4.1 and
the rank list in 4.3). Their projection floors are 10.75% (R = 40) and 9.06% (R = 80) on the report
split, so R = 80 is not excluded by the floor and R = 40 is. Both are run now to close the gap.

**Rule (declared before running).**
1. **Ranks:** R in {40, 80}. Basis = first R columns of the official-train POD basis. Same code as 4.3.
2. **QR policies (qr, sem_layout, sem_object, sem_mix):** deflated pivoted QR, budget = R (stop at N = R),
   no leverage continuation. Grid restricted to N <= R. Both 40 and 80 are on the grid, so no grid
   deviation is needed.
3. **Random placement:** uniform over all pixels, M = 100 x N for each N in the grid with N <= R
   (cap 4,000 px at R = 40; 8,000 px at R = 80). Five seeds, same permutations rule as 4.3.
4. **Variant:** chosen on tune frames by the mean relative error of qr over the grid, as in 4.1 and 4.3.
   The other variant is also reported.
5. **Metric:** relative RMSE on the report split (554 frames), as in 4.3.
6. **Expectation, stated before the run.** R = 40 cannot reach 10% with any linear method on the
   report split, because its floor is 10.75%. R = 80 can in principle (floor 9.06%). The result is
   reported whatever it is.
7. **Headline rule.** Section 4.3 rule 8 is re-applied over the full set of ranks now in the sweep:
   {40, 80, 120, 150, 200, 250, 400}. Per policy, the rank with the smallest tune-set shots-to-10%,
   ties to the smaller rank. This is stated now, so the adding of two ranks cannot be read as a
   choice made after seeing results. If the headline rank changes from 150 to 40 or 80, that change is
   reported as the outcome of this rule, and both results stay in the curves.
8. **Checks:** random at 100 x R pixels must be at or above the rank's projection floor. The 4.1 and
   4.3 numbers are not re-run and are not changed.
9. **Not changed by this addendum:** the primary rank of section 4.1 (120), sections 4.4 and 4.5, and
   the open items.

**Results (report split, 554 frames; level variant chosen on tune for both ranks).**

| R | Floor | qr at N=R | sem_mix at N=R | sem_object at N=R | sem_layout at N=R | random 100R px | random 600 px | random shots to 10% |
|---|---|---|---|---|---|---|---|---|
| 40 | 10.75% | 20.5% | 20.8% | 21.7% | 27.0% | 10.9% (4,000 px) | 11.4% | not reached |
| 80 | 9.06% | 16.9% | 17.8% | 19.8% | 27.1% | 9.2% (8,000 px) | 10.0% | 800 px |

- **Check 8 (floor).** Random at 100R is at or above the floor for both ranks (10.89 vs 10.75; 9.16 vs 9.06). Passed.
- **Expectation 6.** R = 40 never reaches 10%, as its floor predicts. R = 80 reaches 10% from random
  placement at 800 px (600 px gives 10.04%). QR does not reach 10% at R = 80 (16.9% at N = 80).
- **Headline rule 7.** Applied over {40, 80, 120, 150, 200, 250, 400}. No QR or semantic policy is
  reached on tune at any rank. Random tune-set shots to 10%: R = 40 not reached; R = 80 8,000 px (the
  grid cap); R = 120 1,000 px; R = 150 800 px; R = 200 800 px; R = 250 1,000 px; R = 400 1,000 px.
  The smallest is 800 px at R = 150 and R = 200, and the tie goes to the smaller rank, so the headline
  is unchanged: random, R = 150, 600 px on the report split.
- **Variant.** Level for both ranks (tune: R = 40 plain 0.410 vs level 0.401; R = 80 plain 0.416 vs level 0.403).
- **Run.** `scripts/run_ranks_40_80.sh`, started 12:16 and finished 12:24 on 11 December 2026; all 16 chunk
  files written without errors. Aggregated with `aggregate_depth_curves.py` (40, 80) and
  `aggregate_random.py` (40, 80).


## 5. Open items

- **O1 (semantic definition).** `sem_object` uses all non-layout predicted pixels. Decide whether
  to restrict it to the 10 scored object classes. Not changed in this run.
- **O2 (sparse-depth segmentation).** Running DFormer on the reconstructed depth at the
  shots-to-10% point (or on the full curve) would compare sparse sensing directly against the
  depth-off (0.378) and depth-on (0.570) references. About 30 minutes per policy on 554 frames.
  Not run yet.
- **O3 (rank 400).** Done in section 4.3 (deflated QR, stop at N = R). The 4.2 leverage approach is
  superseded.
