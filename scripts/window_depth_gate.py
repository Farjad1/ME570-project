"""Gate: depth reconstruction inside glimpse windows from sparse laser shots (NYU, val split).

Each glimpse is a square window of side s * 640 px on the NYU depth map. The window is
block-averaged to a G x G grid (G = 32) for the POD basis and the error metric.

POD basis: rank R from NYU train windows (block-averaged), per window size s.
Shots per window, N total = 1 fixed shot at the window center + (N - 1) selected cells:
  qr     : greedy pivoted Gram-Schmidt on the rows of the POD basis (max residual)
  random : uniformly random cells (seeded per window), excluding the center
Dense depth = mean + V c, with c from ridge regression on the shot readings.
Shot readings are point samples of the full-resolution depth at each cell center.

Baselines: mean image (no shots), center constant (the fixed shot used as a constant),
and the rank-R projection bound (all cells known).
Metric: RMSE over cells and windows (meters), and ratio to the mean-image RMSE.
"""

import csv
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MAT = ROOT / "nyu_depth_v2_labeled.mat"
SPLIT = ROOT / "data/manifests/nyu_split.csv"
OUT = ROOT / "data/results/window_depth_gate.csv"

G = 32
R = 10
GAMMA = 1e-4
S_LIST = [0.20, 0.35, 0.50]
N_LIST = [1, 3, 10]
TRAIN_WIN_PER_FRAME = 3
EVAL_WIN_PER_FRAME = 2
CENTER = 16 * G + 16
W_FULL = 640


def block_mean(win):
    k = win.shape[0] // G
    return win.reshape(G, k, G, k).mean(axis=(1, 3))


def cell_centers(side):
    return ((np.arange(G) + 0.5) * side / G).astype(int)


def qr_sequence(V, n_max):
    """Greedy pivoted Gram-Schmidt on POD rows; first entry is the fixed center cell."""
    seq = [CENTER]
    Rm = V - np.outer(V @ (V[CENTER] / np.linalg.norm(V[CENTER])),
                      V[CENTER] / np.linalg.norm(V[CENTER]))
    for _ in range(n_max - 1):
        norms = np.linalg.norm(Rm, axis=1)
        norms[seq] = -1.0
        j = int(np.argmax(norms))
        seq.append(j)
        q = Rm[j] / np.linalg.norm(Rm[j])
        Rm = Rm - np.outer(Rm @ q, q)
    return seq


def reconstruct(idx, y_full, mu, V, level=False):
    """Ridge fit from the shot cells idx (readings y_full[idx]) to a dense grid estimate.

    level=False: shrink toward the POD mean image (plain ridge).
    level=True : first estimate the window's depth level from the shots
                 (mean residual), then ridge-fit only the shape.
    """
    Vs = V[idx]
    resid = y_full[idx] - mu[idx]
    d = resid.mean() if level else 0.0
    c = np.linalg.solve(Vs.T @ Vs + GAMMA * np.eye(R), Vs.T @ (resid - d))
    return mu + d + V @ c


def main():
    rng = np.random.default_rng(0)
    rows = list(csv.DictReader(open(SPLIT)))
    train_idx = [int(r["nyu_index"]) - 1 for r in rows if r["split"] == "train"]
    val_idx = [int(r["nyu_index"]) - 1 for r in rows if r["split"] == "val"]
    print(f"train frames {len(train_idx)}  val frames {len(val_idx)}")

    sides = {s: int(round(s * W_FULL)) for s in S_LIST}
    for s, side in sides.items():
        assert side % G == 0, f"side {side} not divisible by {G}"

    # 1) POD basis from train windows (block means)
    train_blocks = {s: [] for s in S_LIST}
    with h5py.File(MAT, "r") as f:
        dset = f["depths"]
        for k, idx in enumerate(train_idx):
            dep = np.asarray(dset[idx]).T.astype(np.float64)
            H, W = dep.shape
            for s in S_LIST:
                side = sides[s]
                for _ in range(TRAIN_WIN_PER_FRAME):
                    r0 = rng.integers(0, H - side + 1)
                    c0 = rng.integers(0, W - side + 1)
                    train_blocks[s].append(block_mean(dep[r0:r0 + side, c0:c0 + side]).ravel())
            if (k + 1) % 250 == 0:
                print(f"  basis: {k + 1} train frames")

    bases = {}
    for s in S_LIST:
        D = np.stack(train_blocks[s])
        mu = D.mean(0)
        _, sv, Vt = np.linalg.svd(D - mu, full_matrices=False)
        V = Vt[:R].T
        energy = float((sv[:R] ** 2).sum() / (sv ** 2).sum())
        seq = qr_sequence(V, max(N_LIST))
        bases[s] = {"mu": mu, "V": V, "seq": seq, "n": D.shape[0]}
        print(f"  s={s:.2f}: {D.shape[0]} train windows, rank {R} energy {energy:.3f}, "
              f"QR cells {seq[:4]}...")

    # 2) Evaluate on val windows
    acc = {}

    def add(key, err2, n):
        a = acc.setdefault(key, [0.0, 0])
        a[0] += err2
        a[1] += n

    eval_rng = np.random.default_rng(1)
    with h5py.File(MAT, "r") as f:
        dset = f["depths"]
        for k, idx in enumerate(val_idx):
            dep = np.asarray(dset[idx]).T.astype(np.float64)
            H, W = dep.shape
            for s in S_LIST:
                side = sides[s]
                b = bases[s]
                mu, V, seq = b["mu"], b["V"], b["seq"]
                ci = cell_centers(side)
                for _ in range(EVAL_WIN_PER_FRAME):
                    r0 = eval_rng.integers(0, H - side + 1)
                    c0 = eval_rng.integers(0, W - side + 1)
                    win = dep[r0:r0 + side, c0:c0 + side]
                    truth = block_mean(win).ravel()
                    pts = win[np.ix_(ci, ci)].ravel()

                    err_mean = mu - truth
                    add((s, "mean_image", 1), float(err_mean @ err_mean), G * G)
                    err_c = pts[CENTER] - truth
                    add((s, "center_const", 1), float(err_c @ err_c), G * G)
                    proj = mu + V @ (V.T @ (truth - mu))
                    e = proj - truth
                    add((s, "proj_bound", R), float(e @ e), G * G)

                    for N in N_LIST:
                        idx_qr = np.array(seq[:N])
                        others = np.delete(np.arange(G * G), CENTER)
                        sel = eval_rng.choice(others, N - 1, replace=False)
                        idx_r = np.concatenate([[CENTER], sel]).astype(int)
                        for level in (False, True):
                            tag = "+level" if level else ""
                            e = reconstruct(idx_qr, pts, mu, V, level) - truth
                            add((s, "qr" + tag, N), float(e @ e), G * G)
                            e = reconstruct(idx_r, pts, mu, V, level) - truth
                            add((s, "random" + tag, N), float(e @ e), G * G)
            if (k + 1) % 100 == 0:
                print(f"  eval: {k + 1} val frames")

    out = []
    base = {s: np.sqrt(acc[(s, "mean_image", 1)][0] / acc[(s, "mean_image", 1)][1])
            for s in S_LIST}
    for (s, method, N), (sse, n) in sorted(acc.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
        rmse = float(np.sqrt(sse / n))
        out.append({"s": s, "method": method, "N_shots": N,
                    "rmse_m": rmse, "rmse_over_mean_image": rmse / base[s],
                    "n_cells": n})

    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)

    print("\nWindow depth RMSE (m) on NYU val; ratio to mean-image baseline in brackets")
    for s in S_LIST:
        print(f"  s={s:.2f} (window {sides[s]} px)")
        for r in out:
            if r["s"] != s:
                continue
            print(f"    {r['method']:12s} N={r['N_shots']:<3d} rmse={r['rmse_m']:.3f}  "
                  f"[{r['rmse_over_mean_image']:.2f}]")
    print("written", OUT)


if __name__ == "__main__":
    sys.exit(main())
