"""Projection bound of the official-train depth basis on the tune frames (full frame).

Two bounds per rank R:
  no_level   : best error of x in span(V_R), x = centered standardized depth (the basis alone).
  with_level : best error of x in span(V_R, 1), i.e. with a constant offset, which is what the
               level-corrected reconstruction (d0 = mean of the shots) can represent.
Relative RMSE = sqrt(mean squared error over all pixels of all frames) / mean depth over the same pixels.
The with_level bound is the floor for the level variant. Section 2 of docs/EXPERIMENTS.md uses it.
"""
import json
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FD = ROOT / "data/fields_official"
MAT = ROOT / "nyu_depth_v2_labeled.mat"
TUNE = ROOT / "data/manifests/dformer_tune_ids.txt"
REPORT = ROOT / "data/manifests/dformer_report_ids.txt"
OUT = ROOT / "data/results/projection_bound.json"
RANKS = [40, 80, 120, 150, 200, 250, 300, 400]


def split_bounds(V, w, ids, mu_g, sigma_g, mean, f):
    se_no = {r: 0.0 for r in RANKS}
    se_lv = {r: 0.0 for r in RANKS}
    tot_px = 0
    depth_sum = 0.0
    for k in ids:
        d = np.asarray(f["depths"][k]).T.astype(np.float64).ravel()
        x = (d - mu_g) / sigma_g - mean
        coef = V.T @ x
        cw = float(w @ x)
        xx = float(x @ x)
        tot_px += d.size
        depth_sum += d.sum()
        for r in RANKS:
            ss_r = float(coef[:r] @ coef[:r])
            se_no[r] += (xx - ss_r) * sigma_g ** 2
            se_lv[r] += (xx - ss_r - cw ** 2) * sigma_g ** 2
    mean_depth = depth_sum / tot_px
    return {"n_frames": len(ids), "mean_depth_m": mean_depth,
            "no_level": {str(r): float(np.sqrt(max(se_no[r], 0) / tot_px) / mean_depth) for r in RANKS},
            "with_level": {str(r): float(np.sqrt(max(se_lv[r], 0) / tot_px) / mean_depth) for r in RANKS}}


def main():
    st = np.load(FD / "depth_stats.npz")
    mu_g, sigma_g, mean = float(st["mu_g"]), float(st["sigma_g"]), st["mean"]
    V = np.array(np.load(FD / "depth_basis.npy", mmap_mode="r"), dtype=np.float64)
    P = V.shape[0]
    # unit vector w orthogonal to all basis columns, spanning the constant direction
    u = np.full(P, 1.0 / np.sqrt(P))
    w = u - V @ (V.T @ u)
    w /= np.linalg.norm(w)
    f = h5py.File(MAT, "r")
    res = {}
    for name, path in [("tune", TUNE), ("report", REPORT)]:
        ids = [int(x) for x in open(path).read().split()]
        res[name] = split_bounds(V, w, ids, mu_g, sigma_g, mean, f)
        for r in RANKS:
            print(f"{name:6s} rank {r:>3}: bound no-level {res[name]['no_level'][str(r)] * 100:.2f}%  "
                  f"with-level {res[name]['with_level'][str(r)] * 100:.2f}%", flush=True)
    json.dump(res, open(OUT, "w"), indent=2)


if __name__ == "__main__":
    main()
