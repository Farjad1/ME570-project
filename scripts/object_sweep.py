"""Object-stage sweep for the ME570 project (containment detection, pixel budget).

Pipeline per test frame (oracle detector = SUN ground-truth boxes):
  1. Glimpse arms. Each arm spends a pixel budget B (one unit = one full frame):
       window arms   : K = floor(B / s^2) square windows of side s * width.
                       Centers from 'random' or 'saliency'. Saliency suppression
                       radius = window side.
       fullframe arm : the whole frame downsampled by sqrt(B) per side (K = 1).
     An object is DETECTED (identified as an object) if its full projected 3D box
     lies inside a window (containment). In the fullframe arm it is detected if
     its box still has >= MIN_AREA pixels at the reduced scale.
     detect_center_rate (window arms only) is the old center-in-window rule,
     kept for comparison.
  2. Laser shots: n_obj = round((1 - f) * P), one per detected object, largest
     first, at the box center plus pointing noise sigma px. The depth at that
     pixel is the laser reading.
  3. Localization/sizing from the shot:
       lateral center   = box center back-projected at the measured depth
       depth of center  = measured depth + 0.5 * max(estimated lateral extent)
                          + offset (calibrated on TRAIN frames, or 0)
       estimated extents = projected box size * depth / focal length
       E_loc  = 3D distance (m) to the GT box centroid (camera frame)
       E_size = mean relative error of camera-X and camera-Y extents
  4. Correct = E_loc <= 0.5 m and E_size <= 0.25 (thresholds frozen).

Denominator = all GT objects kept by the frame filter, so misses count as failures.
Ceiling = fraction of objects the arm could detect at all (bounds detect rate).

Objects are kept only if fully inside the frame, all corners in front of the
camera (Z > 0.5 m), and projected area >= MIN_AREA px.

Sweep: calib x arm x P x f x sigma. Object metrics depend on (1-f)*P only,
because geometry uses the remaining f*P shots.
"""

import csv
import math
from array import array
from pathlib import Path

import numpy as np
import scipy.io as sio
from PIL import Image
from scipy.ndimage import gaussian_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
UNP = ROOT / "data/unpacked/sunrgbd"
MAN = ROOT / "data/manifests"
RES = ROOT / "data/results"
FIG = ROOT / "data/figures"

S_LIST = [0.20, 0.35, 0.50]       # window side as a fraction of frame width
B_LIST = [0.25, 0.5, 1.0]         # glimpse pixel budget (one unit = one full frame)
P_LIST = [10, 20, 50, 100, 200]
F_LIST = [0.3, 0.5, 0.7]
SIGMA_LIST = [0.0, 3.0]
CALIB_LIST = [False, True]
POLICIES = ["random", "saliency"]
LOC_THR = 0.5
SIZE_THR = 0.25
MIN_AREA = 100
SAL_W = 160
CALIB_N = 400
DEPTH_PRIOR = 0.5


def window_k(s, B):
    return int(math.floor(B / s ** 2 + 1e-9))


K_MAX = max(window_k(s, B) for s in S_LIST for B in B_LIST)

# (policy, window side or "full", budget)
ARMS = [(p, s, B) for s in S_LIST for p in POLICIES for B in B_LIST]
ARMS += [("fullframe", "full", B) for B in B_LIST]


def to_cam(w, Rt):
    c = Rt.T @ w
    return np.array([c[0], -c[2], c[1]])


def corners(b):
    B = np.asarray(b.basis).reshape(3, 3)
    c = np.asarray(b.coeffs).ravel()
    t = np.asarray(b.centroid).ravel()
    return np.array([t + sx * c[0] * B[0] + sy * c[1] * B[1] + sz * c[2] * B[2]
                     for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])


def saliency_peaks(rgb, W, H, s):
    """Greedy saliency peaks; suppression box side = window side s * SAL_W."""
    Ht = round(SAL_W * H / W)
    gray = np.asarray(rgb.convert("L").resize((SAL_W, Ht)), dtype=np.float64)
    gx = gaussian_filter(gray, 1, order=(0, 1))
    gy = gaussian_filter(gray, 1, order=(1, 0))
    sal = gaussian_filter(np.hypot(gx, gy), 3)
    half = int(round(s * SAL_W / 2))
    sup = sal.copy()
    peaks = []
    for _ in range(K_MAX):
        iy, ix = np.unravel_index(np.argmax(sup), sup.shape)
        peaks.append((ix * W / SAL_W, iy * H / Ht))
        sup[max(0, iy - half):iy + half + 1, max(0, ix - half):ix + half + 1] = -1.0
    return np.array(peaks)


def random_peaks(frame_seed, W, H):
    rng = np.random.default_rng(frame_seed)
    return np.stack([rng.uniform(0, W, K_MAX), rng.uniform(0, H, K_MAX)], 1)


def frame_objects(e, W, H):
    K = np.asarray(e.K).reshape(3, 3)
    Rt = np.asarray(e.Rtilt).reshape(3, 3)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    objs = []
    for b in np.atleast_1d(e.groundtruth3DBB):
        pts = np.array([to_cam(p, Rt) for p in corners(b)])
        if (pts[:, 2] <= 0.5).any():
            continue
        u = fx * pts[:, 0] / pts[:, 2] + cx
        v = fy * pts[:, 1] / pts[:, 2] + cy
        if u.min() < 0 or v.min() < 0 or u.max() > W - 1 or v.max() > H - 1:
            continue
        wpx, hpx = u.max() - u.min(), v.max() - v.min()
        if wpx * hpx < MIN_AREA:
            continue
        cen = to_cam(np.asarray(b.centroid).ravel(), Rt)
        objs.append({
            "uc": (u.min() + u.max()) / 2, "vc": (v.min() + v.max()) / 2,
            "umin": u.min(), "umax": u.max(), "vmin": v.min(), "vmax": v.max(),
            "wpx": wpx, "hpx": hpx, "area": wpx * hpx,
            "xext": pts[:, 0].max() - pts[:, 0].min(),
            "yext": pts[:, 1].max() - pts[:, 1].min(),
            "cen": cen, "cls": str(b.classname),
        })
    objs.sort(key=lambda o: -o["area"])
    return objs, (fx, fy, cx, cy)


def per_object_estimates(objs, dep, intr, dz_norm, sigma, offset):
    fx, fy, cx, cy = intr
    H, W = dep.shape
    n = len(objs)
    eloc = np.full(n, np.inf)
    esize = np.full(n, np.inf)
    valid = np.zeros(n, dtype=bool)
    for i, o in enumerate(objs):
        ui = int(np.clip(round(o["uc"] + sigma * dz_norm[i, 0]), 0, W - 1))
        vi = int(np.clip(round(o["vc"] + sigma * dz_norm[i, 1]), 0, H - 1))
        z = dep[vi, ui]
        if not (0.3 < z < 10.0):
            continue
        valid[i] = True
        We = o["wpx"] * z / fx
        He = o["hpx"] * z / fy
        Xe = (o["uc"] - cx) * z / fx
        Ye = (o["vc"] - cy) * z / fy
        Ze = z + DEPTH_PRIOR * max(We, He) + offset
        eloc[i] = np.linalg.norm(np.array([Xe, Ye, Ze]) - o["cen"])
        esize[i] = 0.5 * (abs(We - o["xext"]) / o["xext"] + abs(He - o["yext"]) / o["yext"])
    return eloc, esize, valid


def load_frame(r):
    sp = r["sun_official_split"]
    rgb_dir = "rgb_train" if sp == "train" else "rgb_test"
    dep_dir = "sunrgbd_train_depth" if sp == "train" else "sunrgbd_test_depth"
    rgb = Image.open(UNP / rgb_dir / r["rgb_file"]).convert("RGB")
    dep = np.asarray(Image.open(UNP / dep_dir / r["depth_file"]), dtype=np.float64) / 10000.0
    return rgb, dep


def calibrate_offset(meta, train_rows):
    """Median signed offset between GT center depth and the uncalibrated estimate, on TRAIN."""
    diffs = []
    for r in train_rows:
        rgb, dep = load_frame(r)
        W, H = rgb.size
        e = meta[int(r["meta_index"]) - 1]
        objs, intr = frame_objects(e, W, H)
        fx, fy, cx, cy = intr
        for o in objs:
            ui = int(round(o["uc"]))
            vi = int(round(o["vc"]))
            z = dep[vi, ui]
            if not (0.3 < z < 10.0):
                continue
            We = o["wpx"] * z / fx
            He = o["hpx"] * z / fy
            Ze = z + DEPTH_PRIOR * max(We, He)
            diffs.append(o["cen"][2] - Ze)
    return float(np.median(diffs)), len(diffs)


def main():
    RES.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    meta = sio.loadmat(ROOT / "data/raw/sunrgbd/meta/SUNRGBDMeta3DBB_v2.mat",
                       squeeze_me=True, struct_as_record=False)["SUNRGBDMeta"]
    all_rows = list(csv.DictReader(open(MAN / "split_all.csv")))
    test_rows = [r for r in all_rows if r["split"] == "test"]
    train_rows = [r for r in all_rows if r["split"] == "train"]
    nyu_rows = [r for r in test_rows if r["origin"] == "nyu_scene"]
    sun_rows = [r for r in test_rows if r["origin"] == "sun_official"]
    print(f"NYU test frames: {len(nyu_rows)}  SUN test frames: {len(sun_rows)}")
    print(f"K_MAX = {K_MAX}; arms = {len(ARMS)}")

    rng = np.random.default_rng(0)
    calib_rows = [train_rows[i] for i in rng.choice(len(train_rows), CALIB_N, replace=False)]
    offset, n_cal = calibrate_offset(meta, calib_rows)
    print(f"train calibration: offset = {offset:+.3f} m from {n_cal} objects")

    acc = {}

    def bucket(key):
        if key not in acc:
            acc[key] = {"n_gt": 0, "n_det": 0, "n_det_center": 0, "n_fit": 0,
                        "n_loc": 0, "n_corr": 0,
                        "eloc": array("d"), "esize": array("d")}
        return acc[key]

    for idx, r in enumerate(nyu_rows + sun_rows):
        is_nyu = r["origin"] == "nyu_scene"
        rgb, dep = load_frame(r)
        W, H = rgb.size
        e = meta[int(r["meta_index"]) - 1]
        objs, intr = frame_objects(e, W, H)
        if not objs:
            continue
        n = len(objs)
        ucs = np.array([o["uc"] for o in objs])
        vcs = np.array([o["vc"] for o in objs])
        umin = np.array([o["umin"] for o in objs])
        umax = np.array([o["umax"] for o in objs])
        vmin = np.array([o["vmin"] for o in objs])
        vmax = np.array([o["vmax"] for o in objs])
        wpx = np.array([o["wpx"] for o in objs])
        hpx = np.array([o["hpx"] for o in objs])
        areas = np.array([o["area"] for o in objs])

        centers = {}
        rand = random_peaks(int(r["meta_index"]) * 7919, W, H)
        for s in S_LIST:
            centers[("random", s)] = rand
            centers[("saliency", s)] = saliency_peaks(rgb, W, H, s)

        dz_norm = np.random.default_rng(int(r["meta_index"]) * 104729).normal(0, 1, (n, 2))
        est = {}
        for s_ in SIGMA_LIST:
            est[(s_, False)] = per_object_estimates(objs, dep, intr, dz_norm, s_, 0.0)
            est[(s_, True)] = per_object_estimates(objs, dep, intr, dz_norm, s_, offset)

        groups = ["nyu_test"] if is_nyu else [f"sun_test:{r['sensor']}", "sun_test:all"]

        for policy, s, B in ARMS:
            if policy == "fullframe":
                contain = areas * B >= MIN_AREA
                center = None
                fit = contain
                K = 1
            else:
                K = window_k(s, B)
                cen = centers[(policy, s)][:K]
                half = s * W / 2
                contain = ((umin[:, None] >= cen[None, :, 0] - half) &
                           (umax[:, None] <= cen[None, :, 0] + half) &
                           (vmin[:, None] >= cen[None, :, 1] - half) &
                           (vmax[:, None] <= cen[None, :, 1] + half)).any(1)
                center = ((np.abs(ucs[:, None] - cen[None, :, 0]) <= half) &
                          (np.abs(vcs[:, None] - cen[None, :, 1]) <= half)).any(1)
                fit = (wpx <= s * W) & (hpx <= s * W)
            cov_idx = np.where(contain)[0]
            n_det = int(contain.sum())
            n_det_c = int(center.sum()) if center is not None else 0
            n_fit = int(fit.sum())

            for calib in CALIB_LIST:
                for sigma in SIGMA_LIST:
                    eloc, esize, valid = est[(sigma, calib)]
                    for P in P_LIST:
                        for f in F_LIST:
                            n_obj = int(round((1 - f) * P))
                            loc_mask = np.zeros(n, dtype=bool)
                            loc_mask[cov_idx[:n_obj]] = True
                            loc_mask &= valid
                            corr = loc_mask & (eloc <= LOC_THR) & (esize <= SIZE_THR)
                            for g in groups:
                                b = bucket((g, calib, policy, s, B, K, P, f, sigma))
                                b["n_gt"] += n
                                b["n_det"] += n_det
                                b["n_det_center"] += n_det_c
                                b["n_fit"] += n_fit
                                b["n_loc"] += int(loc_mask.sum())
                                b["n_corr"] += int(corr.sum())
                                b["eloc"].extend(eloc[loc_mask].tolist())
                                b["esize"].extend(esize[loc_mask].tolist())
        if (idx + 1) % 1000 == 0:
            print(f"  processed {idx + 1} frames")

    def med(arr):
        return float(np.median(np.asarray(arr))) if len(arr) else float("nan")

    out_rows = []
    for (group, calib, policy, s, B, K, P, f, sigma), b in sorted(acc.items(),
                                                                  key=lambda kv: str(kv[0])):
        n = b["n_gt"]
        is_full = policy == "fullframe"
        out_rows.append({
            "group": group, "calibrated": calib, "policy": policy,
            "window_s": s, "budget": B, "K": K,
            "resolution_scale": math.sqrt(B) if is_full else 1.0,
            "P": P, "f": f, "sigma_px": sigma, "n_obj_shots": int(round((1 - f) * P)),
            "n_gt": n,
            "ceiling_rate": b["n_fit"] / n,
            "detect_rate": b["n_det"] / n,
            "detect_center_rate": float("nan") if is_full else b["n_det_center"] / n,
            "localized_rate": b["n_loc"] / n,
            "correct_rate": b["n_corr"] / n,
            "median_eloc_m": med(b["eloc"]),
            "median_esize_rel": med(b["esize"]),
        })
    out = RES / "object_sweep.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print("written", out)

    def pick(group, calib, policy, s, B, P, f, sigma):
        return next(r for r in out_rows if r["group"] == group and r["calibrated"] == calib
                    and r["policy"] == policy and r["window_s"] == s and r["budget"] == B
                    and r["P"] == P and abs(r["f"] - f) < 1e-9 and r["sigma_px"] == sigma)

    def arm_label(policy, s, B):
        if policy == "fullframe":
            return f"fullframe x{math.sqrt(B):.2f}"
        return f"{policy:8s} s={s:.2f} K={window_k(s, B)}"

    for group in ["nyu_test", "sun_test:all"]:
        print(f"\n{group}, calibrated, f=0.5, sigma=0, P=50: "
              "correct / detect / ceiling  (by budget)")
        for B in B_LIST:
            print(f"  budget {B}")
            for policy, s, B_ in ARMS:
                if B_ != B:
                    continue
                x = pick(group, True, policy, s, B, 50, 0.5, 0.0)
                print(f"    {arm_label(policy, s, B):26s} correct={x['correct_rate']:.2f}  "
                      f"detect={x['detect_rate']:.2f}  ceiling={x['ceiling_rate']:.2f}")

    print("\nNYU test, calibrated, f=0.5, sigma=0, budget=1.0: correct_rate vs P")
    for policy, s, B in ARMS:
        if B != 1.0:
            continue
        cells = [f"P{P}={pick('nyu_test', True, policy, s, B, P, 0.5, 0.0)['correct_rate']:.2f}"
                 for P in P_LIST]
        print(f"  {arm_label(policy, s, B):26s} " + "  ".join(cells))

    print("\nPointing noise (NYU test, calibrated, f=0.5, P=50, budget=1.0): sigma 0 vs 3 px")
    for policy, s, B in ARMS:
        if B != 1.0 or policy == "fullframe":
            continue
        a = pick("nyu_test", True, policy, s, B, 50, 0.5, 0.0)["correct_rate"]
        b_ = pick("nyu_test", True, policy, s, B, 50, 0.5, 3.0)["correct_rate"]
        print(f"  {arm_label(policy, s, B):26s} sigma0={a:.2f}  sigma3={b_:.2f}")

    # Figure 1: correct rate vs pixel budget (P=50, f=0.5, sigma=0, calibrated)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, group in zip(axes, ["nyu_test", "sun_test:all"]):
        for policy, s in [(p, s_) for s_ in S_LIST for p in POLICIES]:
            ys = [pick(group, True, policy, s, B, 50, 0.5, 0.0)["correct_rate"] for B in B_LIST]
            ls = "--" if policy == "random" else "-"
            ax.plot(B_LIST, ys, ls, marker="o", ms=3, label=f"{policy} s={s:.2f}")
        ys = [pick(group, True, "fullframe", "full", B, 50, 0.5, 0.0)["correct_rate"]
              for B in B_LIST]
        ax.plot(B_LIST, ys, ":", marker="s", ms=3, color="k", label="fullframe")
        ax.set_xscale("log", base=2)
        ax.set_xticks(B_LIST)
        ax.set_xticklabels([str(b) for b in B_LIST])
        ax.set_xlabel("glimpse pixel budget (frame units)")
        ax.set_title(f"{group} (calibrated, P=50, f=0.5)", fontsize=9)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("fraction of objects correct")
    axes[0].legend(fontsize=6, ncol=2)
    plt.tight_layout()
    fig_budget = FIG / "object_budget.png"
    plt.savefig(fig_budget, dpi=110)
    print("figure", fig_budget)

    # Figure 2: correct rate vs laser shots P at budget 1.0
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, group in zip(axes, ["nyu_test", "sun_test:all"]):
        for policy, s, B in ARMS:
            if B != 1.0:
                continue
            ys = [pick(group, True, policy, s, B, P, 0.5, 0.0)["correct_rate"] for P in P_LIST]
            ls = ":" if policy == "fullframe" else ("--" if policy == "random" else "-")
            ax.plot(P_LIST, ys, ls, marker="o", ms=3, label=arm_label(policy, s, B))
        ax.set_xscale("log")
        ax.set_xlabel("laser shots P (f=0.5)")
        ax.set_title(f"{group} (calibrated, budget=1.0)", fontsize=9)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("fraction of objects correct")
    axes[0].legend(fontsize=5, ncol=2)
    plt.tight_layout()
    fig_p = FIG / "object_sweep.png"
    plt.savefig(fig_p, dpi=110)
    print("figure", fig_p)


if __name__ == "__main__":
    main()
