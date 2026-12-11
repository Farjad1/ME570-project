Describe a final project direction you are considering: the question you would investigate, the dataset or system you would use, and which method from the course it builds on. If you have a potential team, name them. If you are undecided, describe instead the two directions you are weighing and what would decide between them.

**Question.** A room can be mapped with two cheap sensors: a camera that sees a lot at low resolution, and a laser range finder that measures distance at one point per shot. We want to know how many camera glimpses (K) and how many laser shots (P) a scene needs before the system can name each object, estimate its size, and place it in 3D. Each shot has a cost, so we score a run with

J = w_id (1 - F1) + w_size E_size + w_loc E_loc + λ_cam K + λ_laser P

where F1 measures object identity, E_size and E_loc are sizing and localization errors against ground-truth boxes, and the λ terms charge for sensing effort. The question is which policy for choosing where to look and where to fire gives the lowest J. The policy is a saccade loop, described below. Sampling is done with data-driven sparse sensing: pivoted QR on a basis learned from training scenes chooses the sample locations, and compressed sensing serves as the comparison (Manohar et al., 2018; Donoho, 2006).

**The saccade loop.** Each letter in the design table is one decision made on each cycle.

(a) Where to look first. The camera captures a blurred 32 x 24 view of the room. We weight the room's POD basis by the gradient magnitude of that view and run pivoted QR on the result. The first pivot is the first fixation point (u1, v1).

(b) How large a crop. The foveal crop radius R1 is set from the scale of the blob around (u1, v1), found with a Laplacian-of-Gaussian peak. A nearby object covers more pixels, so its crop is larger. The predicted depth from the basis sets this scaling.

(c) Where to fire the laser. Inside the crop, the beam goes to the pixel that is far from the object's mask edge and has a small image gradient. This keeps the beam away from edges, where returns mix two surfaces and the reading is wrong.

(d) Update. The laser reading at the chosen pixel fixes the depth of the mask's centroid, which gives a 3D position. The room's POD coefficients are then refit by ridge regression on all laser readings collected so far.

(e) Look again. The camera zooms to a new point (u', v', R') if the mask touches the crop border, which means the object is clipped, or if the classifier's entropy is above a threshold tau_cls.

(f) Fire again. A second or third ping goes to the same object if its depth residuals are too spread out for a planar fit, which is the case for a poster on a wall versus a deep armchair. The next pivot is restricted to the object's mask.

(g) Move on. When an object's class entropy and box variance drop below threshold, its mask and a short inhibition radius are zeroed out of the saliency map. Pivoted QR is rerun on the remaining unexplained variance to pick the next fixation.

K and P are not set in advance. They come out of the stopping thresholds in (e), (f), and (g). Sweeping those thresholds traces out J as a function of K and P, and the answer is the minimum on that curve. Related work on choosing viewpoints under a budget includes the greedy depth-sensor exploration of Ly and Tsai (2018).

**Dataset.** NYU Depth V2 labeled subset: 1,449 aligned RGB-D pairs from 464 indoor scenes, with instance masks (Silberman et al., 2012). It is used for depth, segmentation, and building the POD basis. SUN RGB-D (about 10,335 RGB-D frames with oriented 3D boxes; Song et al., 2015) provides the size and location ground truth. SUN RGB-D includes NYU v2 frames, so splits are made by scene across both datasets, and the POD basis is computed from training scenes only.

**Baseline.** The baseline is sparse sensor placement by pivoted QR on a POD basis (SSPOR; Manohar et al., 2018). An open-source implementation, PySensors (de Silva et al., 2021), includes notebooks for Olivetti faces, reconstruction comparison, and sea-surface temperature. The PySensors paper states that these notebooks reproduce examples from the original SSPOR paper. We have not run them yet. A thermal-hydraulic study applied the same POD and pivoted-QR pipeline to thermocouple placement (Wang et al., 2025). It reports no numerical comparison against the original results.

**Reference results from the literature.** These are the numbers the baseline has to match, and they come from the original authors:

- Flow past a cylinder (Manohar et al., 2018, Fig. F5b): 100 training and 51 validation snapshots, POD rank r = 42, candidate sensors on a grid downsampled by 5 (3,600 locations). With p = r QR sensors, held-out reconstruction is close to the POD projection bound and orders of magnitude more accurate than random sensors.
- Extended Yale B faces (Manohar et al., 2018, Fig. 7; Georghiades et al., 2001): 64 images for each of 38 subjects, 1,024 pixels, rank 166. Fifty QR-selected pixels (5%) give a least-squares reconstruction better than compressed sensing with 300 random pixels. Compressed sensing needs 600 pixels to reach similar quality.
- Oversampled QR with p = 2r has about a 4x lower reconstruction error than DEIM at the same modal rank (Manohar et al., 2018, Fig. 5; Chaturantabut and Sorensen, 2010).

For the room-depth setting, the closest published numbers use random sparse depth samples on NYU Depth V2, with a CNN rather than a linear basis. Ma and Karaman (2018) report RMSE in meters of 0.351, 0.281, and 0.230 for 20, 50, and 200 random samples with RGB and sparse depth. Sparse depth alone with 200 samples gives 0.259. Salloom et al. (2025) compare uniform random sampling with a normal-guided sampler on NYU v2 with Marigold-DC. Their Table 1 RMSE values for random sampling are 0.211, 0.207, 0.159, and 0.105 at 100, 200, 300, and 500 pixels. The same paper's text places the largest gain at 300 pixels, but its table shows the largest relative gain at 100 pixels. The table units are not stated in the extracted text, and the preprint has not been checked for peer review. These NYU numbers set the scale for the random-sampling arm. They do not test QR placement on depth data, which no source we found has done. The nearest match to a laser-plus-camera setup is a 2026 preprint on sparse direct time-of-flight depth completion (Kim et al., 2026). We have not reviewed it in detail. Lifting 2D detections into 3D from sparse depth is the approach of pseudo-LiDAR (Wang et al., 2019).

**Reproduction plan.** The cylinder and faces experiments come first, because the paper gives their numbers and both datasets are public. The PySensors notebooks provide a reference implementation for them. The NYU Depth V2 experiment comes after that. For each experiment we will record sensor count against reconstruction error, and compare the curve shape and the relative gap to random placement against the paper. The saccade loop is evaluated only after the static baseline matches the paper.

**References**

Chaturantabut, S., and Sorensen, D. C. (2010). Nonlinear model reduction via discrete empirical interpolation. SIAM Journal on Scientific Computing, 32(5), 2737-2764.

de Silva, B. M., Manohar, K., Clark, E., Brunton, B. W., Brunton, S. L., and Kutz, J. N. (2021). PySensors: A Python package for sparse sensor placement. arXiv:2102.13476.

Donoho, D. L. (2006). Compressed sensing. IEEE Transactions on Information Theory, 52(4), 1289-1306.

Georghiades, A. S., Belhumeur, P. N., and Kriegman, D. J. (2001). From few to many: Illumination cone models for face recognition under variable lighting and pose. IEEE Transactions on Pattern Analysis and Machine Intelligence, 23(6), 643-660.

Kim, H., Wang, R., Yao, C., Yang, J., and Kim, M. H. (2026). Dense metric depth completion from sparse direct time-of-flight sensors. arXiv:2608.04737.

Ly, L., and Tsai, Y.-H. R. (2018). Greedy algorithms for sparse sensor placement via deep learning. arXiv:1809.06025.

Ma, F., and Karaman, S. (2018). Sparse-to-dense: Depth prediction from sparse depth samples and a single image. IEEE International Conference on Robotics and Automation (ICRA). arXiv:1709.07492.

Manohar, K., Brunton, B. W., Kutz, J. N., and Brunton, S. L. (2018). Data-driven sparse sensor placement for reconstruction: Demonstrating the benefits of exploiting known patterns. IEEE Control Systems Magazine, 38(3), 63-86. arXiv:1701.07569.

Salloom, T., Zhou, D., and Sun, X. (2025). Geometry-aware sparse depth sampling for high-fidelity RGB-D depth completion in robotic systems. arXiv:2512.08229.

Silberman, N., Hoiem, D., Kohli, P., and Fergus, R. (2012). Indoor segmentation and support inference from RGBD images. European Conference on Computer Vision (ECCV).

Song, S., Lichtenberg, S. P., and Xiao, J. (2015). SUN RGB-D: A RGB-D scene understanding benchmark suite. IEEE Conference on Computer Vision and Pattern Recognition (CVPR).

Wang, X., Feng, Y., Grishchenko, D., Kudinov, P., Tian, R., and Tan, S. (2025). Data-driven optimization of sparse sensor placement in thermal hydraulic experiments. arXiv:2509.10055.

Wang, Y., Chao, W.-L., Garg, D., Hariharan, B., Campbell, M., and Weinberger, K. Q. (2019). Pseudo-LiDAR from visual depth estimation: Bridging the gap in 3D object detection for autonomous driving. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). arXiv:1812.07179.
