"""Error-versus-shots curves for depth reconstruction (full frame, official NYU test, 654 frames).

Policies (sensor = pixel; one greedy sequence per policy and frame):
  qr          : pivoted QR over all pixels (basis rows, rank R).
  sem_layout  : pivoted QR restricted to pixels predicted (depth-OFF DFormer, NYU-40) as wall/floor/ceiling.
  sem_object  : pivoted QR restricted to all other predicted pixels.
  sem_mix     : alternating sem_layout / sem_object steps.
All four share one loop, so the basis is read once per step.
No random picks: the budget is capped at N = R (the rank). A policy whose informative residual
is exhausted (or whose candidate set is empty) is marked invalid from that step on, and its error
is NaN for every N that needs the missing shot. Nothing is filled in at random.

Reconstruction (ridge, gamma 1e-4), two variants:
  plain : c = (Vs'Vs + g I)^-1 Vs' zs              (shrinks toward the mean depth map)
  level : d0 = mean(zs); c = (Vs'Vs + g I)^-1 Vs'(zs - d0)   (level estimated from the shots)
Error is computed exactly in coefficient space (orthonormal basis):
  ||e||^2 = zz + c'c + d0^2 P - 2 c'ct - 2 d0 zsum + 2 d0 c'a,  with ct = V'z, a = V'1.
Depth error (m) = sigma_g * sqrt(||e||^2 / P) per frame, aggregated over frames.
"""
import argparse
import sys
import time
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FD = ROOT / "data/fields_official"
MAT = ROOT / "nyu_depth_v2_labeled.mat"
PRED = ROOT / "data/results/depthoff/pred40_test.npy"
PRED_IDS = ROOT / "data/results/depthoff/ids_test.npy"
OUTDIR = ROOT / "data/results/sensing_curves"
P = 480 * 640
GRID_ALL = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 80, 100, 120, 140, 160, 200, 250, 300, 350, 400]
GAMMA = 1e-4
LAYOUT_IDS = [0, 1, 21]  # NYU-40 wall(1), floor(2), ceiling(22), 0-based
POLICIES = ["qr", "sem_layout", "sem_object", "sem_mix"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, default=120)
    ap.add_argument("--budget", type=int, default=0,
                    help="max shots (default = rank). Shots beyond rank use leverage continuation (doc 4.2)")
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--nchunks", type=int, default=1)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--check", action="store_true", help="verify coefficient formula on one frame")
    args = ap.parse_args()
    import os
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    R = args.rank
    BUDGET = args.budget if args.budget else R
    GRID = [g for g in GRID_ALL if g <= BUDGET]
    if BUDGET not in GRID:
        GRID.append(BUDGET)  # the budget itself is always a grid point (doc 4.3)
    NMAX = max(GRID)
    TAG = f"R{R}" if BUDGET == R else f"R{R}_B{BUDGET}"
    OUTDIR.mkdir(parents=True, exist_ok=True)

    st = np.load(FD / "depth_stats.npz")
    mu_g, sigma_g, mean = float(st["mu_g"]), float(st["sigma_g"]), st["mean"].astype(np.float64)
    V32 = np.array(np.load(FD / "depth_basis.npy", mmap_mode="r")[:, :R], dtype=np.float32)
    V64 = V32.astype(np.float64)
    G = V64.T @ V64
    print("orthonormality max |V'V - I| =", float(np.abs(G - np.eye(R)).max()), flush=True)
    norm2 = (V64 ** 2).sum(1).astype(np.float32)
    a = V64.sum(0)  # V' 1

    pred_all = np.load(PRED, mmap_mode="r")
    pred_ids = np.load(PRED_IDS)
    ids_all = [int(x) for x in pred_ids]
    my_ids = ids_all[args.chunk::args.nchunks]
    my_pos = list(range(args.chunk, len(ids_all), args.nchunks))
    f = h5py.File(MAT, "r")
    NG = len(GRID)
    sse = np.zeros((len(my_ids), 4, 2, NG))
    depth_sum = np.zeros(len(my_ids))
    seqs = np.zeros((len(my_ids), 4, NMAX), np.int32)
    n_invalid = np.zeros((len(my_ids), 4), np.int32)
    t0 = time.time()
    for n, (k, pos) in enumerate(zip(my_ids, my_pos)):
        d = np.asarray(f["depths"][k]).T.astype(np.float64).ravel()
        z = (d - mu_g) / sigma_g - mean  # centered standardized depth
        zz = float(z @ z)
        zsum = float(z.sum())
        ct = V64.T @ z
        depth_sum[n] = d.sum()
        pred = np.asarray(pred_all[pos]).ravel()
        layout = np.isin(pred, LAYOUT_IDS)

        res2 = np.repeat(norm2[:, None], 4, axis=1).astype(np.float32)
        used = np.zeros((P, 4), bool)
        Qs = [np.zeros((R, R), np.float64) for _ in range(4)]
        nq = [0, 0, 0, 0]
        valid = [True, True, True, True]
        mode = [0, 0, 0, 0]  # 0 = deflated QR phase, 1 = leverage continuation (doc 4.2)
        for t in range(NMAX):
            Qnew = np.zeros((R, 4), np.float32)
            for p in range(4):
                if not valid[p]:
                    seqs[n, p, t] = -1
                    continue
                if p == 0:
                    cm = np.ones(P, bool)
                elif p == 1:
                    cm = layout
                elif p == 2:
                    cm = ~layout
                else:
                    cm = layout if t % 2 == 0 else ~layout
                cand = cm & ~used[:, p]
                if not cand.any():
                    valid[p] = False  # candidate set exhausted: stop, no random fallback
                    seqs[n, p, t] = -1
                    continue
                if mode[p] == 0 and nq[p] < R:
                    r = np.where(cand, res2[:, p], -1.0)
                    j = int(np.argmax(r))
                    if r[j] >= 1e-9:
                        v = V64[j].copy()
                        if nq[p]:
                            Qm = Qs[p][: nq[p]]
                            v = v - Qm.T @ (Qm @ v)
                        q = v / np.linalg.norm(v)
                        Qs[p][nq[p]] = q
                        nq[p] += 1
                        Qnew[:, p] = q.astype(np.float32)
                        used[j, p] = True
                        seqs[n, p, t] = j
                        continue
                # QR phase finished (R picks or no informative residual): leverage continuation
                mode[p] = 1
                lev = np.where(cand, norm2, -1.0)
                j = int(np.argmax(lev))
                used[j, p] = True
                seqs[n, p, t] = j
            if Qnew.any():
                proj = V32 @ Qnew
                res2 = np.maximum(res2 - proj ** 2, 0.0)
        n_invalid[n] = [int(not v_) for v_ in valid]

        for p in range(4):
            seq = seqs[n, p]
            for gi, N in enumerate(GRID):
                if (seq[:N] < 0).any():
                    sse[n, p, :, gi] = np.nan  # policy could not place N informative shots
                    continue
                idx = seq[:N]
                Vs = V64[idx]
                zs = z[idx]
                GG = Vs.T @ Vs + GAMMA * np.eye(R)
                for var in (0, 1):
                    d0 = float(zs.mean()) if var == 1 else 0.0
                    c = np.linalg.solve(GG, Vs.T @ (zs - d0))
                    e2 = (zz + c @ c + d0 * d0 * P - 2 * c @ ct - 2 * d0 * zsum + 2 * d0 * (c @ a))
                    sse[n, p, var, gi] = sigma_g ** 2 * max(e2, 0.0)
                    if args.check and gi == GRID.index(10) and var == 0 and p == 0:
                        dense = mean + V64 @ c + d0
                        dh = dense * sigma_g
                        # depth-space check: z-space reconstruction vs formula
                        dz = (dense - (z + mean))
                        print("check: formula", float(np.sqrt(max(e2, 0) / P) * sigma_g),
                              "direct", float(np.sqrt(np.mean((dz * sigma_g) ** 2))), flush=True)
        if (n + 1) % 20 == 0:
            print(f"  chunk {args.chunk}: {n + 1}/{len(my_ids)} {time.time() - t0:.0f}s", flush=True)

    out = OUTDIR / f"curves_{TAG}_chunk{args.chunk}of{args.nchunks}.npz"
    np.savez(out, ids=np.array(my_ids, np.int32), sse=sse, depth_sum=depth_sum, seqs=seqs,
             n_invalid=n_invalid, grid=np.array(GRID), policies=np.array(POLICIES), sigma_g=sigma_g, P=P,
             rank=R, budget=BUDGET)
    print("written", out, f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
