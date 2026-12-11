"""Render SUN RGB-D examples: RGB with projected 3D boxes, and depth.

Box convention (checked against the depth map in scripts/_check notes):
  corners = centroid + (+-coeffs_i) * basis_i   (coeffs are half-extents)
  cam     = Rtilt.T @ corner, then (X, Y, Z) = (c0, -c2, c1)
  pixel   = K @ (X, Y, Z) / Z
"""

import csv
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
UNPACKED = ROOT / "data/unpacked/sunrgbd"
FIG_DIR = ROOT / "data/figures"


def corners(b):
    B = np.asarray(b.basis).reshape(3, 3)
    c = np.asarray(b.coeffs).ravel()
    t = np.asarray(b.centroid).ravel()
    return np.array([t + sx * c[0] * B[0] + sy * c[1] * B[1] + sz * c[2] * B[2]
                     for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])


def to_cam(w, Rt):
    c = Rt.T @ w
    return np.array([c[0], -c[2], c[1]])


EDGES = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7),
         (0, 4), (1, 5), (2, 6), (3, 7)]


def draw_boxes(ax, e, boxes):
    K = np.asarray(e.K).reshape(3, 3)
    Rt = np.asarray(e.Rtilt).reshape(3, 3)
    colors = plt.cm.tab20(np.linspace(0, 1, 20))
    for j, b in enumerate(boxes):
        pts = np.array([to_cam(p, Rt) for p in corners(b)])
        if (pts[:, 2] <= 0.5).any():
            continue
        uv = np.stack([K[0, 0] * pts[:, 0] / pts[:, 2] + K[0, 2],
                       K[1, 1] * pts[:, 1] / pts[:, 2] + K[1, 2]], 1)
        col = colors[j % 20]
        for a, c in EDGES:
            ax.plot([uv[a, 0], uv[c, 0]], [uv[a, 1], uv[c, 1]], color=col, lw=1.2)
        ax.text(uv[:, 0].min(), uv[:, 1].min() - 3, str(b.classname), color=col,
                fontsize=7, backgroundcolor=(0, 0, 0, 0.5))


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    meta = sio.loadmat(ROOT / "data/raw/sunrgbd/meta/SUNRGBDMeta3DBB_v2.mat",
                       squeeze_me=True, struct_as_record=False)["SUNRGBDMeta"]
    rows = list(csv.DictReader(open(ROOT / "data/manifests/sunrgbd_frames.csv")))

    rng = random.Random(3)
    picks = []
    for sensor in ["kv1", "kv2", "xtion", "realsense"]:
        cand = [r for r in rows if r["sensor"] == sensor and r["split"] == "train"
                and r["nyu"] == "0" and 4 <= int(r["n_boxes"]) <= 12]
        picks.append(rng.choice(cand))
    nyu = [r for r in rows if r["nyu"] == "1" and r["split"] == "train"
           and 4 <= int(r["n_boxes"]) <= 12]
    picks.append(rng.choice(nyu))

    fig, axes = plt.subplots(len(picks), 2, figsize=(10, 3.2 * len(picks)))
    for i, r in enumerate(picks):
        d_rgb = "rgb_train" if r["split"] == "train" else "rgb_test"
        d_dep = "sunrgbd_train_depth" if r["split"] == "train" else "sunrgbd_test_depth"
        rgb = Image.open(UNPACKED / d_rgb / r["rgb_file"]).convert("RGB")
        dep = np.asarray(Image.open(UNPACKED / d_dep / r["depth_file"]),
                         dtype=float) / 10000.0
        e = meta[int(r["meta_index"]) - 1]
        boxes = list(np.atleast_1d(e.groundtruth3DBB))

        ax = axes[i, 0]
        ax.imshow(rgb)
        W, H = rgb.size
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        draw_boxes(ax, e, boxes)
        tag = "NYU" if r["nyu"] == "1" else r["sensor"]
        ax.set_title(f"{tag}  meta #{r['meta_index']}  {len(boxes)} boxes", fontsize=9)
        ax.axis("off")

        ax = axes[i, 1]
        im = ax.imshow(dep, cmap="viridis")
        ax.set_title("depth (m)", fontsize=9)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

    plt.tight_layout()
    out = FIG_DIR / "sunrgbd_examples.png"
    plt.savefig(out, dpi=110)
    print("saved", out)
    for r in picks:
        print(r["sensor"] if r["nyu"] == "0" else "NYU", r["meta_index"],
              r["n_boxes"], r["box_classes"][:120])


if __name__ == "__main__":
    main()
