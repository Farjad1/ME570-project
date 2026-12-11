# Project Proposal: Camera Glimpses and Laser Shots for Indoor Scene Understanding

**Question.** How many camera glimpses (K) and laser shots (P) does an indoor scene need before a system can name each object, estimate its size, and place it in 3D? We minimize the cost

$$J = w_{id}(1 - F_1) + w_{size} E_{size} + w_{loc} E_{loc} + \lambda_{cam} K + \lambda_{laser} P$$

where $F_1$ is object identity accuracy, $E_{size}$ and $E_{loc}$ are sizing and localization errors against ground-truth boxes, and the $\lambda$ terms charge for sensing effort. The policy is a saccade loop. Pivoted QR on the room's POD basis picks the next fixation (a: where to look; g: the next target once an object is resolved). The crop radius follows the object's scale in the blurred view (b). The laser fires inside the crop, away from object edges where returns are unreliable (c). Each laser reading updates the object's 3D position and the room's POD coefficients (d). The camera zooms in, or the laser fires again, when an object is clipped by the crop or its depth readings are ambiguous (e, f). K and P come from the stopping thresholds in (e), (f), and (g), so sweeping those thresholds traces J against K and P.

**Dataset.** NYU Depth V2 labeled subset: 1,449 RGB-D pairs from 464 indoor scenes, used for depth, object masks, and the POD basis. SUN RGB-D (about 10,335 frames with 3D boxes) gives size and location ground truth. Splits are made by scene across both datasets, because SUN RGB-D contains NYU frames, and the POD basis is built from training scenes only.

**Baseline and reproduction status.** The baseline is SSPOR: a POD basis, column-pivoted QR on its transpose to pick sensor pixels, and ridge regression to reconstruct the scene (Manohar et al., 2018). We have not reproduced it yet. The 2018 paper does not test room scenes, so it gives no NYU target. The closest published NYU reference uses random sampling with a CNN. Ma and Karaman (2018) report RMSE of 0.230 m with 200 random depth samples plus RGB, and Salloom et al. (2025) report random-sampling RMSE of 0.211 at 100 pixels and 0.105 at 500 pixels (units not stated in the paper's extracted table). These numbers set the scale for the random-sampling arm. They do not test QR placement.

**Plan.**
1. Build the NYU scene-level split and the POD basis from training scenes.
2. Reproduce SSPOR on NYU depth: QR-selected pixels with ridge reconstruction, compared with random pixels at the same sensor counts.
3. Check the random arm against the Ma and Karaman and Salloom et al. numbers under the same metric.
4. Sweep P with 20 seeds and add compressed sensing as a second comparison.
5. Add the saccade loop only after steps 1 to 4 pass.

**References**

Ma, F., and Karaman, S. (2018). Sparse-to-dense: Depth prediction from sparse depth samples and a single image. IEEE ICRA. arXiv:1709.07492.

Manohar, K., Brunton, B. W., Kutz, J. N., and Brunton, S. L. (2018). Data-driven sparse sensor placement for reconstruction. IEEE Control Systems Magazine, 38(3), 63-86. arXiv:1701.07569.

Salloom, T., Zhou, D., and Sun, X. (2025). Geometry-aware sparse depth sampling for high-fidelity RGB-D depth completion in robotic systems. arXiv:2512.08229.

Silberman, N., Hoiem, D., Kohli, P., and Fergus, R. (2012). Indoor segmentation and support inference from RGBD images. ECCV.

Song, S., Lichtenberg, S. P., and Xiao, J. (2015). SUN RGB-D: A RGB-D scene understanding benchmark suite. CVPR.
