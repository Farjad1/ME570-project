Thesis (revised after experiments; see final-report.md)

Question: how few depth samples per NYU frame does a POD reconstruction need for 10% relative depth RMSE, and does pivoted-QR placement beat random placement?

Result:
- QR does not reach 10% at any budget N <= R (R = 120, 150, 200, 250, 400). Error at N = R is 14.7-15.8%, flat in R.
- Random placement reaches 10% with 600-1000 pixels (0.2-0.3% of the frame). At 100R pixels it sits at the projection floor.
- QR beats random only at equal budget N = R (200 px, R = 200: 14.7% vs 19.0%). At N < R random is better.
- Sparse depth into DFormer and window glimpses did not reach their thresholds; Mask R-CNN masking was weak.

Status: the original 120-QR-sensors claim is not supported. Final report: final-report.md. Tables and figures: scripts/final_tables.py, data/results/final/, data/figures/final_*.png.

Superseded (original thesis, kept for history)
build depth map to 10 % rmse given a classifier on rgb channels.
reduction: 480 x 640 to 120 QR placed sensors
proves reduced cost of hw. 2d to 3d transformation with good depth estimation
compare with random x100 sensors

did not work: glimpses / lower resolution windows of smaller frames - baseline did not have results for any size sliding windows only full

original: sparse recursive sensor placment to get to baseline
- couldnt; too low resolution
+ found out geometry is calculation is done well with sparse placement of depth sensor so pivoted QR placed depth channel running after the RGB for depth map
- but at depth-only reconstruction with QR, the 120-sensor / 10% claim fails (see Result above)
