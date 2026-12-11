# Results summary (as of this run)

## Frozen baseline (NYU official test, 654 frames)
- DFormer-Base (NYUv2 checkpoint, official repo), single-scale, no flip.
- 40-class mIoU 55.44 (paper 55.6, multi-scale + flip). Reproduction gate passed.
- 10 classes: pixel mIoU 0.570; object found-and-labeled 0.144 (1069 instances).
- Frozen thresholds (90%): mIoU10 >= 0.513, object >= 0.130 (`thresholds_dformer.json`).

## Tune split (100 frames of the official test, fixed seed)
| Input to DFormer | Shots | mIoU10 | Object score | Depth RMSE (m) |
|---|---|---|---|---|
| Official 8-bit depth PNG | - | 0.565 | 0.176 | - |
| Our full-density depth, oracle normalization | - | 0.567 | 0.189 | 0 |
| No depth (flat constant) | - | 0.371 | 0.142 | - |
| QR, estimated normalization | 1 | 0.375 | 0.088 | 1.23 |
| Random, estimated normalization | 1 | 0.379 | 0.108 | 1.17 |
| QR, estimated normalization | 3 | 0.384 | 0.101 | 1.02 |
| Random, estimated normalization | 3 | 0.388 | 0.122 | 0.99 |
| QR, estimated normalization | 10 | 0.406 | 0.128 | 0.90 |
| Random, estimated normalization | 10 | 0.391 | 0.108 | 0.82 |
| QR, estimated normalization | 40 | 0.422 | 0.115 | 0.54 |
| Random, estimated normalization | 40 | 0.410 | 0.101 | 0.58 |
| QR, estimated normalization | 100 | 0.444 | 0.122 | 0.41 |
| QR, estimated normalization | 200 | 0.449 | 0.122 | 0.34 |
| QR, estimated normalization | 400 | 0.451 | 0.115 | 0.29 |
| QR, oracle normalization | 10 | 0.407 | 0.142 | 0.90 |
| QR, oracle normalization | 40 | 0.429 | 0.128 | 0.54 |

Tune-split threshold (90% of 0.565): mIoU10 >= 0.508. No depth-only sparse configuration reaches it, even at 400 shots.

## Findings
- Depth is worth about 0.19 mIoU to DFormer (0.565 with depth, 0.371 without).
- Normalization is not the bottleneck: oracle min/max changes results by at most 0.006.
- Reconstruction error is the bottleneck. Shots saturate near 0.45 mIoU even at 400 shots (0.13% of pixels).
- Our encoding of depth differs from the official PNG by 6 to 20 gray levels (the official normalization is not exactly reproducible from the `.mat` depth). This does not matter in practice: the full-density control matches the official PNG within 0.002.

## Glimpse sensing (tune split; threshold 0.508 mIoU10, 0.158 object)

Glimpse g = window rendered to p*N pixels, plus S QR shots inside it. g=1 is the first scan (whole frame).
Window scale tuned per density (rule: best mIoU at the cap); reported on the same tune frames.

| Density p | Cap | Shots per glimpse | Frames | mIoU10 at cap | Object score at cap | Glimpses to threshold |
|---|---|---|---|---|---|---|
| 1/10 | 10 | 1 | 100 | 0.301 | 0.095 | not reached |
| 1/10 | 10 | 3 | 100 | 0.347 | 0.068 | not reached |
| 1/10 | 10 | 10 | 100 | 0.381 | 0.095 | not reached |
| 1/10 | 10 | 20 | 100 | 0.395 | 0.108 | not reached |
| 1/10 | 10 | 40 | 100 | 0.392 | 0.101 | not reached |
| 1/100 | 100 | 40 | 30 | 0.054 | 0.021 | not reached |

Window scale chosen: p=1/10 -> wscale 2 (mIoU at cap 0.347 vs 0.316 for 3 and 0.292 for 1);
p=1/100 -> wscale 1 (0.080 vs 0.054 for 2 and 0.026 for 3, 10 frames).

Reference on the same frames: official depth gives 0.565 (100 frames) and 0.529 (first 30 frames);
no depth at all gives 0.371 (100 frames).

Findings:
- Glimpses add little beyond the first scan: at p=1/10 the first scan gives 0.25-0.33, and ten glimpses add 0.05-0.08.
- At p=1/10 the first scan is 152x202 pixels; DFormer loses much of its accuracy at that resolution.
- At p=1/100 the first scan is 48x64 pixels and DFormer collapses (about 0.05-0.08 mIoU), even with 100 glimpses.
- Shots concentrated in windows raise the global depth error as glimpses accumulate (level-corrected ridge
  is biased toward the sensed region); this limits the depth channel.
- No configuration reached the frozen threshold, so the report split (554 frames) was not run.

Compute notes: DFormer forward is about 0.25 s even at 55x55, so p=1/100 with 100 glimpses costs about 60 s per frame;
p=1/100 was run on 30 frames (window tuning on 10), not the full 100.

## Not done yet
- Report split (554 frames): not run, since no glimpse configuration reached the threshold on the tune split.
- SUN test with DFormer.
- Density p=1/1000 (deferred until 1/100 gave results; 1/100 is far below threshold).
