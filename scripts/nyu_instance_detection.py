"""Detection test against NYU instance masks (NYU labeled .mat), NYU test split.

Ground truth: each instance id > 0 in the NYU `instances` mask is one object.
Its 2D box is the bounding box of its mask pixels in NYU coordinates
(480 x 640). Objects with box area < MIN_AREA px are dropped, as in the SUN sweep.

Windows are placed on the NYU RGB image itself (same arms as the object sweep:
window side s * width, K = floor(B / s^2), random or saliency centers; plus the
full-frame arm downsampled by sqrt(B)). An object is detected if its whole box
lies inside a window (containment), or, for the full-frame arm, if its box still
has >= MIN_AREA px at the reduced scale.

For comparison, the SUN-box detection rates for the same NYU test frames are
read from data/results/object_sweep.csv (nyu_test, calibrated, P=50, f=0.5, sigma=0).
Those use SUN boxes on the matched SUN image, so the two are not exact.
"""

import csv
import math
import sys
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import object_sweep as osw  # noqa: E402

MAT = ROOT / "nyu_depth_v2_labeled.mat"
SPLIT = ROOT / "data/manifests/nyu_split.csv"
SWEEP = ROOT / "data/results/object_sweep.csv"
OUT = ROOT / "data/results/nyu_instance_detection.csv"
MIN_AREA = osw.MIN_AREA


def instance_boxes(inst):
    """Return list of (umin, umax, vmin, vmax) for each instance id > 0 with box area >= MIN_AREA."""
    boxes = []
    for iid in np.unique(inst):
        if iid == 0:
            continue
        vs, us = np.nonzero(inst == iid)
        umin, umax = us.min(), us.max()
        vmin, vmax = vs.min(), vs.max()
        w, h = umax - umin + 1, vmax - vmin + 1
        if w * h >= MIN_AREA:
            boxes.append((float(umin), float(umax), float(vmin), float(vmax)))
    return boxes


def main():
    rows = [r for r in csv.DictReader(open(SPLIT)) if r["split"] == "test"]
    print(f"NYU test frames: {len(rows)}")

    # SUN-box reference for the same frames (from the object sweep)
    sun_ref = {}
    for r in csv.DictReader(open(SWEEP)):
        if (r["group"] == "nyu_test" and r["calibrated"] == "True" and r["P"] == "50"
                and float(r["f"]) == 0.5 and float(r["sigma_px"]) == 0.0):
            key = (r["policy"], r["window_s"], r["budget"])
            sun_ref[key] = (float(r["ceiling_rate"]), float(r["detect_rate"]), int(r["n_gt"]))

    arms = osw.ARMS
    acc = {a: {"n_gt": 0, "n_fit": 0, "n_det": 0} for a in arms}
    n_inst_total = 0

    with h5py.File(MAT, "r") as f:
        images = f["images"]
        instances = f["instances"]
        for k, r in enumerate(rows):
            idx = int(r["nyu_index"]) - 1
            img = np.asarray(images[idx]).transpose(2, 1, 0)   # -> (480, 640, 3)
            inst = np.asarray(instances[idx]).T                 # -> (480, 640)
            H, W = inst.shape
            pil = Image.fromarray(img.astype(np.uint8), "RGB")
            boxes = instance_boxes(inst)
            n = len(boxes)
            if n == 0:
                continue
            n_inst_total += n
            b = np.array(boxes)
            umin, umax, vmin, vmax = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
            bw = umax - umin + 1
            bh = vmax - vmin + 1
            areas = bw * bh

            centers = {}
            rnd = osw.random_peaks(idx * 7919, W, H)
            for s in osw.S_LIST:
                centers[("random", s)] = rnd
                centers[("saliency", s)] = osw.saliency_peaks(pil, W, H, s)

            for policy, s, B in arms:
                a = acc[(policy, s, B)]
                a["n_gt"] += n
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
                a["n_det"] += int(contain.sum())
                a["n_fit"] += int(fit.sum())
            if (k + 1) % 50 == 0:
                print(f"  processed {k + 1} frames")

    out_rows = []
    print(f"\nNYU instance objects (box >= {MIN_AREA} px): {n_inst_total} "
          f"over {len(rows)} frames")
    print(f"{'arm':28s} {'ceiling':>8s} {'detect':>8s}   SUN-box ceiling / detect (same frames)")
    for policy, s, B in arms:
        a = acc[(policy, s, B)]
        n_gt = a["n_gt"]
        ceil = a["n_fit"] / n_gt
        det = a["n_det"] / n_gt
        if policy == "fullframe":
            key = ("fullframe", "full", str(B))
            label = f"fullframe x{math.sqrt(B):.2f}"
        else:
            key = (policy, str(s), str(B))
            label = f"{policy:8s} s={s:.2f} K={osw.window_k(s, B)}"
        sun_c, sun_d, sun_n = sun_ref.get(key, (float("nan"), float("nan"), 0))
        print(f"{label:28s} {ceil:8.2f} {det:8.2f}   {sun_c:.2f} / {sun_d:.2f}   "
              f"(GT: NYU {n_gt}, SUN {sun_n})")
        out_rows.append({
            "policy": policy, "window_s": s, "budget": B,
            "K": 1 if policy == "fullframe" else osw.window_k(s, B),
            "n_gt_nyu_instances": n_gt, "ceiling_nyu": ceil, "detect_nyu": det,
            "n_gt_sun_boxes": sun_n, "ceiling_sun_box": sun_c, "detect_sun_box": sun_d,
        })

    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print("\nwritten", OUT)


if __name__ == "__main__":
    main()
