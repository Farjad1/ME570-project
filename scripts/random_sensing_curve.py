"""Random pixel placement, depth reconstruction error versus shots (doc section 4.3).

Protocol (docs/EXPERIMENTS.md, section 4.3):
  - Basis: first R columns of the official-train depth POD basis (same as the QR runs).
  - Shots: uniform over all P pixels of the frame, no semantic restriction.
  - Nested permutations: per (test id, seed) one permutation of P pixels; the first M pixels give count M.
  - Counts: M = 100 x N for every N in GRID_ALL with N <= R (cap 100 x R).
  - Reconstruction: ridge gamma = 1e-4 on R coefficients, plain and level variants (same as sensing_depth_curve.py).
  - Seeds: 5 per frame.
Incremental normal equations: G = sum V_i V_i', b = sum V_i z_i, a_s = sum V_i, Sz = sum z_i over the
first M pixels of the permutation. Level variant: rhs = b - d0 a_s with d0 = Sz / M.
Error in coefficient space (same formula as sensing_depth_curve.py).
"""
import argparse
import time
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FD = ROOT / "data/fields_official"
MAT = ROOT / "nyu_depth_v2_labeled.mat"
OUTDIR = ROOT / "data/results/sensing_curves"
P = 480 * 640
GRID_ALL = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 80, 100, 120, 140, 160, 200, 250, 300, 350, 400]
GAMMA = 1e-4
SEEDS = 5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--nchunks", type=int, default=1)
    ap.add_argument("--seeds", type=int, default=SEEDS)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    R = args.rank
    counts_n = [g for g in GRID_ALL if g <= R]
    if R not in counts_n:
        counts_n.append(R)  # the rank itself is always a grid point (doc 4.3)
    counts = [100 * g for g in counts_n]
    M_max = counts[-1]
    NG = len(counts)
    S = args.seeds
    OUTDIR.mkdir(parents=True, exist_ok=True)

    st = np.load(FD / "depth_stats.npz")
    mu_g, sigma_g, mean = float(st["mu_g"]), float(st["sigma_g"]), st["mean"].astype(np.float64)
    V = np.array(np.load(FD / "depth_basis.npy", mmap_mode="r")[:, :R], dtype=np.float64)
    a_full = V.sum(0)

    ids_all = [int(x) for x in np.load(ROOT / "data/results/depthoff/ids_test.npy")]
    my_ids = ids_all[args.chunk::args.nchunks]
    f = h5py.File(MAT, "r")
    sse = np.zeros((len(my_ids), S, 2, NG))
    depth_sum = np.zeros(len(my_ids))
    t0 = time.time()
    for n, k in enumerate(my_ids):
        d = np.asarray(f["depths"][k]).T.astype(np.float64).ravel()
        z = (d - mu_g) / sigma_g - mean
        zz = float(z @ z)
        zsum = float(z.sum())
        ct = V.T @ z
        depth_sum[n] = d.sum()
        for s in range(S):
            rng = np.random.default_rng([k, s, 20261211])
            perm = rng.permutation(P)[:M_max]
            G = np.zeros((R, R))
            b = np.zeros(R)
            asum = np.zeros(R)
            Sz = 0.0
            prev = 0
            for gi, M in enumerate(counts):
                idx = perm[prev:M]
                Vb = V[idx]
                zb = z[idx]
                G += Vb.T @ Vb
                b += Vb.T @ zb
                asum += Vb.sum(0)
                Sz += float(zb.sum())
                prev = M
                GG = G + GAMMA * np.eye(R)
                for var in (0, 1):
                    d0 = Sz / M if var == 1 else 0.0
                    rhs = b - d0 * asum
                    c = np.linalg.solve(GG, rhs)
                    e2 = zz + c @ c + d0 * d0 * P - 2 * c @ ct - 2 * d0 * zsum + 2 * d0 * (c @ a_full)
                    sse[n, s, var, gi] = sigma_g ** 2 * max(e2, 0.0)
                    if args.check and n == 0 and s == 0 and var == 1 and gi in (0, NG - 1):
                        Vs = V[perm[:M]]
                        zs = z[perm[:M]]
                        d0c = zs.mean()
                        cc = np.linalg.solve(Vs.T @ Vs + GAMMA * np.eye(R), Vs.T @ (zs - d0c))
                        direct = sigma_g ** 2 * float(np.sum((z - (V @ cc + d0c)) ** 2))
                        print(f"check M={M}: formula {sse[n, s, var, gi]:.6e} direct {direct:.6e} "
                              f"rel diff {abs(direct - sse[n, s, var, gi]) / direct:.2e}", flush=True)
        if (n + 1) % 10 == 0:
            print(f"  chunk {args.chunk}: {n + 1}/{len(my_ids)} {time.time() - t0:.0f}s", flush=True)

    out = OUTDIR / f"random_R{R}_chunk{args.chunk}of{args.nchunks}.npz"
    np.savez(out, ids=np.array(my_ids, np.int32), sse=sse, depth_sum=depth_sum,
             grid_shots=np.array(counts), grid_n=np.array(counts_n), rank=R, seeds=S, sigma_g=sigma_g, P=P)
    print("written", out, f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
