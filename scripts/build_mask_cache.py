"""Build the NYU masking cache.

Per frame (train / val / test of the NYU scene split):
  rgb   : low-resolution RGB (240 x 320)
  inst  : instance map at low resolution, ids 1..k for the 10-class instances only (0 = background)
  cls   : class (0..9) per instance id
  win_r0, win_c0 : top-left corners of K_CACHE saliency glimpses (side 224 px, full resolution)
  win_pts        : full-resolution depth at the 32 x 32 cell centers of each glimpse
Also saves the POD basis (train windows, s = 0.35) used for the depth channel.
"""

import csv
import sys
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import object_sweep as osw  # noqa: E402
import label_maps as lm  # noqa: E402
import depth_channel as dc  # noqa: E402

MAT = ROOT / "nyu_depth_v2_labeled.mat"
SPLIT = ROOT / "data/manifests/nyu_split.csv"
CACHE = ROOT / "data/cache"
K_CACHE = 4
WIN_S = 0.35


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(SPLIT)))
    rng = np.random.default_rng(0)
    with h5py.File(MAT, "r") as f:
        names = lm.load_nyu_names(f)
        table = lm.label_to_class_table(names)
        dep_ds, img_ds = f["depths"], f["images"]
        inst_ds, lab_ds = f["instances"], f["labels"]

        blocks = []
        for r in rows:
            if r["split"] != "train":
                continue
            idx = int(r["nyu_index"]) - 1
            dep = np.asarray(dep_ds[idx]).T.astype(np.float64)
            H, W = dep.shape
            side = int(round(WIN_S * W))
            for _ in range(3):
                r0 = rng.integers(0, H - side + 1)
                c0 = rng.integers(0, W - side + 1)
                blocks.append(dc.block_mean(dep[r0:r0 + side, c0:c0 + side]).ravel())
        mu, V, seq, energy = dc.train_basis(blocks)
        print(f"basis: {len(blocks)} train windows, rank {dc.R}, energy {energy:.3f}")
        np.savez(CACHE / "basis_s035.npz", mu=mu, V=V, seq=np.array(seq))

        ci = dc.cell_centers(dc.SIDE)
        for split in ["train", "val", "test"]:
            sel = [r for r in rows if r["split"] == split]
            n = len(sel)
            rgb_low = np.zeros((n, dc.LOW_H, dc.LOW_W, 3), np.uint8)
            inst_low = np.zeros((n, dc.LOW_H, dc.LOW_W), np.uint8)
            cls_list = []
            win_r0 = np.zeros((n, K_CACHE), np.int32)
            win_c0 = np.zeros((n, K_CACHE), np.int32)
            win_pts = np.zeros((n, K_CACHE, dc.G, dc.G), np.float32)
            nyu_index = np.zeros(n, np.int32)
            for j, r in enumerate(sel):
                idx = int(r["nyu_index"]) - 1
                rgb = np.asarray(img_ds[idx]).transpose(2, 1, 0).astype(np.uint8)
                inst = np.asarray(inst_ds[idx]).T
                lab = np.asarray(lab_ds[idx]).T
                dep = np.asarray(dep_ds[idx]).T.astype(np.float32)
                H, W = inst.shape
                pil = Image.fromarray(rgb)
                rgb_low[j] = np.asarray(pil.resize((dc.LOW_W, dc.LOW_H), Image.BILINEAR))

                newmap = np.zeros((H, W), np.uint8)
                classes = []
                k = 0
                for iid in np.unique(inst):
                    if iid == 0:
                        continue
                    m = inst == iid
                    lv = lab[m]
                    lv = lv[lv > 0]
                    if lv.size == 0:
                        continue
                    vals, counts = np.unique(lv, return_counts=True)
                    c = int(table[vals[np.argmax(counts)]])
                    if c < 0:
                        continue
                    k += 1
                    newmap[m] = k
                    classes.append(c)
                inst_low[j] = np.asarray(
                    Image.fromarray(newmap).resize((dc.LOW_W, dc.LOW_H), Image.NEAREST))
                cls_list.append(np.array(classes, np.int16))

                peaks = osw.saliency_peaks(pil, W, H, WIN_S)[:K_CACHE]
                for k2, (cx, cy) in enumerate(peaks):
                    r0, c0 = dc.window_corner(cx, cy, W, H)
                    win_r0[j, k2] = r0
                    win_c0[j, k2] = c0
                    win_pts[j, k2] = dep[np.ix_(r0 + ci, c0 + ci)]
                nyu_index[j] = idx + 1
                if (j + 1) % 250 == 0:
                    print(f"  {split}: {j + 1}/{n}")

            counts = np.array([len(c) for c in cls_list], np.int32)
            np.savez(CACHE / f"{split}.npz", rgb=rgb_low, inst=inst_low,
                     cls=np.concatenate(cls_list), cls_counts=counts,
                     win_r0=win_r0, win_c0=win_c0, win_pts=win_pts, nyu_index=nyu_index)
            print(f"written {split}: {n} frames, {int(counts.sum())} 10-class instances")


if __name__ == "__main__":
    main()
