"""Depth-only full-resolution POD basis from the OFFICIAL NYU train split (795 frames).

Standardized depth d' = (d - mu_g) / sigma_g (global scalars from train), per-pixel mean removed.
Snapshot POD: Gram matrix over frames, eigendecomposition, modes V = X^T U / sqrt(lambda).
Saves: mu_g, sigma_g, pixel mean (P,), basis (P, R_KEEP), eigenvalues.
"""
import sys
import time
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/fields_official"
MAT = ROOT / "nyu_depth_v2_labeled.mat"
TRAIN = ROOT / "data/raw/dformer_nyu/NYUDepthv2/train.txt"
H, W = 480, 640
P = H * W
R_KEEP = 400
CHUNK = 16384


def main():
    t0 = time.time()
    ids = [int(Path(l.split("\t")[0]).stem) for l in open(TRAIN) if l.strip()]
    N = len(ids)
    print("official train frames", N, flush=True)
    f = h5py.File(MAT, "r")
    D = np.empty((N, P), np.float32)
    for n, k in enumerate(ids):
        D[n] = np.asarray(f["depths"][k]).T.astype(np.float32).ravel()
    mu_g = float(D.mean(dtype=np.float64))
    sigma_g = float(D.std(dtype=np.float64))
    D = (D - mu_g) / sigma_g
    mean = D.mean(0, dtype=np.float64).astype(np.float32)
    D -= mean
    print(f"loaded ({time.time() - t0:.0f}s); mu_g {mu_g:.4f} sigma_g {sigma_g:.4f}", flush=True)

    G = np.zeros((N, N), np.float64)
    for a in range(0, P, CHUNK):
        b = min(a + CHUNK, P)
        X = D[:, a:b].astype(np.float64)
        G += X @ X.T
    lam, U = np.linalg.eigh(G)
    order = np.argsort(lam)[::-1]
    lam, U = lam[order], U[:, order]
    lam = np.maximum(lam, 1e-12)
    energy = np.cumsum(lam) / lam.sum()
    print("energy at 40/80/120/200/300:", [round(float(energy[k - 1]), 4) for k in [40, 80, 120, 200, 300]], flush=True)

    R = min(R_KEEP, N - 1)
    Ur, sig = U[:, :R], np.sqrt(lam[:R])
    V = np.empty((P, R), np.float32)
    for a in range(0, P, CHUNK):
        b = min(a + CHUNK, P)
        X = D[:, a:b].astype(np.float64)
        V[a:b] = ((X.T @ Ur) / sig).astype(np.float32)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "depth_stats.npz", mu_g=mu_g, sigma_g=sigma_g, mean=mean)
    np.save(OUT / "depth_basis.npy", V)
    np.save(OUT / "depth_eigs.npy", lam[:R])
    np.save(OUT / "depth_energy.npy", energy[:R])
    print(f"written basis {V.shape} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
