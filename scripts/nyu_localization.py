"""NYU instance-mask test: size distribution, localization and sizing (NYU test split).

Ground truth per NYU instance (instance id > 0 in the labeled NYU mask, box >= MIN_AREA px):
  visible 3D points = mask pixels with valid NYU depth, back-projected with the NYU RGB intrinsics.
  GT center  = per-axis median of the visible points.
  GT extents = X and Y range of the visible points (2nd to 98th percentile).
Caveat: NYU masks show visible surfaces only. The GT center is the front-surface centroid, not
the full box center, and the GT extents are visible extents, not full object sizes. The sizing
test is consistent (the estimate also uses the visible box), but the localization test is biased
against the SUN convention.

Pipeline is the same as the SUN object sweep: glimpse arms placed on the NYU RGB image
(containment), one laser shot per detected object at its box center (largest first), depth
estimate Z = z + 0.5 * max(extent) + offset, E_loc and E_size, pass at 0.5 m and 25%.
Offsets tested: 0 (uncalibrated) and +0.359 m (SUN train calibration).
Config: P = 50, f = 0.5, so 25 shots per frame, sigma = 0.

Size distribution check: NYU instance boxes vs SUN GT boxes on the same matched frames.
"""

import csv
import math
import sys
from pathlib import Path

import h5py
import numpy as np
import scipy.io as sio
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import object_sweep as osw  # noqa: E402

MAT = ROOT / "nyu_depth_v2_labeled.mat"
SPLIT = ROOT / "data/manifests/nyu_split.csv"
ALL = ROOT / "data/manifests/split_all.csv"
SWEEP = ROOT / "data/results/object_sweep.csv"
SUN_META = ROOT / "data/raw/sunrgbd/meta/SUNRGBDMeta3DBB_v2.mat"
OUT_LOC = ROOT / "data/results/nyu_localization.csv"
OUT_SIZE = ROOT / "data/results/size_distribution_nyu_vs_sun.csv"

# NYU v2 RGB camera intrinsics (NYU Depth V2 toolbox values; not read from the .mat file)
NYU_FX, NYU_FY, NYU_CX, NYU_CY = 518.857901, 519.469611, 325.582490, 253.736166
SUN_OFFSET = 0.359  # calibrated depth offset from the SUN object sweep (train frames)
OFFSETS = [0.0, SUN_OFFSET]
F, P = 0.5, 50
MIN_AREA = osw.MIN_AREA
LOC_THR, SIZE_THR = osw.LOC_THR, osw.SIZE_THR
MIN_PTS = 20


def nyu_objects(inst, dep):
    valid = (dep > 0.3) & (dep < 10.0)
    objs = []
    for iid in np.unique(inst):
        if iid == 0:
            continue
        vs, us = np.nonzero(inst == iid)
        umin, umax, vmin, vmax = us.min(), us.max(), vs.min(), vs.max()
        bw, bh = float(umax - umin + 1), float(vmax - vmin + 1)
        if bw * bh < MIN_AREA:
            continue
        o = {"umin": float(umin), "umax": float(umax), "vmin": float(vmin), "vmax": float(vmax),
             "bw": bw, "bh": bh, "area": bw * bh,
             "uc": (umin + umax) / 2.0, "vc": (vmin + vmax) / 2.0, "gt": None}
        m = valid[vs, us]
        if m.sum() >= MIN_PTS:
            z = dep[vs[m], us[m]]
            X = (us[m] - NYU_CX) * z / NYU_FX
            Y = (vs[m] - NYU_CY) * z / NYU_FY
            o["gt"] = {
                "cen": np.array([np.median(X), np.median(Y), np.median(z)]),
                "gx": max(np.percentile(X, 98) - np.percentile(X, 2), 1e-6),
                "gy": max(np.percentile(Y, 98) - np.percentile(Y, 2), 1e-6),
            }
        objs.append(o)
    objs.sort(key=lambda o: -o["area"])
    return objs


def score(o, dep, offset):
    """Return (eloc, esize) or None if the shot has no valid depth."""
    uc, vc = o["uc"], o["vc"]
    z = dep[int(round(vc)), int(round(uc))]
    if not (0.3 < z < 10.0):
        return None
    We = o["bw"] * z / NYU_FX
    He = o["bh"] * z / NYU_FY
    Xe = (uc - NYU_CX) * z / NYU_FX
    Ye = (vc - NYU_CY) * z / NYU_FY
    Ze = z + 0.5 * max(We, He) + offset
    g = o["gt"]
    eloc = float(np.linalg.norm(np.array([Xe, Ye, Ze]) - g["cen"]))
    esize = 0.5 * (abs(We - g["gx"]) / g["gx"] + abs(He - g["gy"]) / g["gy"])
    return eloc, esize


def size_distribution():
    """NYU instance boxes vs SUN GT boxes on the same matched frames."""
    all_rows = list(csv.DictReader(open(ALL)))
    sun_by_meta = {int(r["meta_index"]): r for r in all_rows
                   if r["split"] == "test" and r["origin"] == "nyu_scene"}
    nyu_rows = [r for r in csv.DictReader(open(SPLIT)) if r["split"] == "test"]
    meta = sio.loadmat(SUN_META, squeeze_me=True, struct_as_record=False)["SUNRGBDMeta"]

    nyu_frac, sun_frac = [], []
    nyu_per_frame, sun_per_frame = [], []
    with h5py.File(MAT, "r") as f:
        for r in nyu_rows:
            idx = int(r["nyu_index"]) - 1
            inst = np.asarray(f["instances"][idx]).T
            H, W = inst.shape
            objs = nyu_objects(inst, np.asarray(f["depths"][idx]).T.astype(np.float64))
            nyu_per_frame.append(len(objs))
            for o in objs:
                nyu_frac.append(max(o["bw"], o["bh"]) / W)

            srow = sun_by_meta[int(r["sun_meta_index"])]
            rgb, _ = osw.load_frame(srow)
            Ws, Hs = rgb.size
            e = meta[int(r["sun_meta_index"]) - 1]
            sobjs, _ = osw.frame_objects(e, Ws, Hs)
            sun_per_frame.append(len(sobjs))
            for o in sobjs:
                sun_frac.append(max(o["wpx"], o["hpx"]) / Ws)

    nyu_frac, sun_frac = np.array(nyu_frac), np.array(sun_frac)
    thresholds = [0.2, 0.35, 0.5]
    print("\nSize distribution (largest box side as fraction of frame width)")
    print(f"  frames: {len(nyu_rows)}  NYU instances: {len(nyu_frac)} "
          f"({np.mean(nyu_per_frame):.1f}/frame)  SUN boxes: {len(sun_frac)} "
          f"({np.mean(sun_per_frame):.1f}/frame)")
    print(f"  median side: NYU {np.median(nyu_frac):.3f}  SUN {np.median(sun_frac):.3f}")
    print(f"  25th-75th pct: NYU {np.percentile(nyu_frac, 25):.3f}-{np.percentile(nyu_frac, 75):.3f}"
          f"  SUN {np.percentile(sun_frac, 25):.3f}-{np.percentile(sun_frac, 75):.3f}")
    rows = []
    for t in thresholds:
        fn, fs = float(np.mean(nyu_frac <= t)), float(np.mean(sun_frac <= t))
        print(f"  fits in window s={t:.2f}: NYU {fn:.2f}  SUN {fs:.2f}")
        rows.append({"side_threshold_frac_width": t, "nyu_fraction_fitting": fn,
                     "sun_fraction_fitting": fs})
    with open(OUT_SIZE, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("written", OUT_SIZE)


def main():
    size_distribution()

    # SUN reference (nyu_test, P=50, f=0.5, sigma=0). calibrated=False is offset 0; True is +0.359
    sun_ref = {}
    for r in csv.DictReader(open(SWEEP)):
        if (r["group"] == "nyu_test" and r["P"] == "50" and float(r["f"]) == 0.5
                and float(r["sigma_px"]) == 0.0):
            key = (r["policy"], r["window_s"], r["budget"], r["calibrated"])
            sun_ref[key] = (float(r["detect_rate"]), float(r["correct_rate"]))

    rows = [r for r in csv.DictReader(open(SPLIT)) if r["split"] == "test"]
    print(f"\nNYU test frames: {len(rows)}")

    arms = osw.ARMS
    acc = {(a, off): {"n_gt": 0, "n_no_gt": 0, "n_fit": 0, "n_det": 0, "n_loc": 0,
                      "n_corr": 0, "eloc": [], "esize": []}
           for a in arms for off in OFFSETS}

    with h5py.File(MAT, "r") as f:
        for k, r in enumerate(rows):
            idx = int(r["nyu_index"]) - 1
            img = np.asarray(f["images"][idx]).transpose(2, 1, 0).astype(np.uint8)
            inst = np.asarray(f["instances"][idx]).T
            dep = np.asarray(f["depths"][idx]).T.astype(np.float64)
            pil = Image.fromarray(img, "RGB")
            H, W = inst.shape
            objs = nyu_objects(inst, dep)
            n = len(objs)
            if n == 0:
                continue
            umin = np.array([o["umin"] for o in objs])
            umax = np.array([o["umax"] for o in objs])
            vmin = np.array([o["vmin"] for o in objs])
            vmax = np.array([o["vmax"] for o in objs])
            bw = np.array([o["bw"] for o in objs])
            bh = np.array([o["bh"] for o in objs])
            areas = np.array([o["area"] for o in objs])
            ucs = np.array([o["uc"] for o in objs])
            vcs = np.array([o["vc"] for o in objs])

            centers = {}
            rnd = osw.random_peaks(idx * 7919, W, H)
            for s in osw.S_LIST:
                centers[("random", s)] = rnd
                centers[("saliency", s)] = osw.saliency_peaks(pil, W, H, s)

            n_obj = int(round((1 - F) * P))
            for policy, s, B in arms:
                if policy == "fullframe":
                    contain = areas * B >= MIN_AREA
                    fit = contain
                else:
                    K = osw.window_k(s, B)
                    cen = centers[(policy, s)][:K]
                    half = s * W / 2
                    contain = ((umin[:, None] >= cen[None, :, 0] - half) &
                               (umax[:, None] <= cen[None, :, 0] + half) &
                               (vmin[:, None] >= cen[None, :, 1] - half) &
                               (vmax[:, None] <= cen[None, :, 1] + half)).any(1)
                    fit = (bw <= s * W) & (bh <= s * W)
                cov_idx = np.where(contain)[0]
                shots = cov_idx[:n_obj]
                for off in OFFSETS:
                    a = acc[((policy, s, B), off)]
                    a["n_gt"] += n
                    a["n_no_gt"] += sum(1 for o in objs if o["gt"] is None)
                    a["n_fit"] += int(fit.sum())
                    a["n_det"] += int(contain.sum())
                    for i in shots:
                        o = objs[i]
                        if o["gt"] is None:
                            continue
                        res = score(o, dep, off)
                        if res is None:
                            continue
                        eloc, esize = res
                        a["n_loc"] += 1
                        a["eloc"].append(eloc)
                        a["esize"].append(esize)
                        if eloc <= LOC_THR and esize <= SIZE_THR:
                            a["n_corr"] += 1
            if (k + 1) % 50 == 0:
                print(f"  processed {k + 1} frames")

    out = []
    for (arm, off), a in acc.items():
        policy, s, B = arm
        n = a["n_gt"]
        is_full = policy == "fullframe"
        calib = "True" if off > 0 else "False"
        sun_key = (policy, "full" if is_full else str(s), str(B), calib)
        sun_det, sun_corr = sun_ref.get(sun_key, (float("nan"), float("nan")))
        out.append({
            "policy": policy, "window_s": s, "budget": B,
            "K": 1 if is_full else osw.window_k(s, B), "offset_m": off,
            "n_gt": n, "n_no_gt": a["n_no_gt"],
            "ceiling": a["n_fit"] / n, "detect": a["n_det"] / n,
            "localized": a["n_loc"] / n, "correct": a["n_corr"] / n,
            "median_eloc_m": float(np.median(a["eloc"])) if a["eloc"] else float("nan"),
            "median_esize_rel": float(np.median(a["esize"])) if a["esize"] else float("nan"),
            "sun_correct_same_offset": sun_corr, "sun_detect": sun_det,
        })
    out.sort(key=lambda d: (d["policy"], str(d["window_s"]), d["budget"], d["offset_m"]))

    print("\nLocalization and sizing on NYU instance masks (P=50, f=0.5, sigma=0)")
    print(f"{'arm':28s} {'offset':>7s} {'detect':>7s} {'localz':>7s} {'correct':>8s} "
          f"{'Eloc':>6s} {'Esize':>6s}   SUN correct")
    for d in out:
        label = (f"fullframe x{math.sqrt(d['budget']):.2f}" if d["policy"] == "fullframe"
                 else f"{d['policy']:8s} s={d['window_s']:.2f} K={d['K']}")
        print(f"{label:28s} {d['offset_m']:+7.3f} {d['detect']:7.2f} {d['localized']:7.2f} "
              f"{d['correct']:8.2f} {d['median_eloc_m']:6.2f} {d['median_esize_rel']:6.2f}   "
              f"{d['sun_correct_same_offset']:.2f}")

    with open(OUT_LOC, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    print("\nwritten", OUT_LOC)


if __name__ == "__main__":
    main()
