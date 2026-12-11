"""Sparse depth in glimpse windows: POD basis, shot selection, reconstruction, and the depth channel.

Window: side 224 px at full resolution (s = 0.35 of width 640), block-averaged to 32 x 32 for the
basis. Shots per window: N total = 1 fixed center shot + (N - 1) selected cells.
  qr     : greedy pivoted Gram-Schmidt on the POD basis rows
  random : uniformly random cells (excluding the center)
Reconstruction: ridge fit of the POD coefficients with the window depth level estimated from the
shots (the level-corrected variant from the gate).

Depth channel for the masking model: the low-resolution frame (240 x 320) with each glimpse's
reconstructed depth pasted at half scale, plus an 'observed' channel (1 inside glimpses).
Unobserved pixels are FILL meters.
"""

import numpy as np

G = 32
R = 10
GAMMA = 1e-4
SIDE = 224
CENTER = 16 * G + 16
FILL = 2.5
LOW_H, LOW_W = 240, 320
SCALE = 2  # full resolution -> low resolution


def block_mean(win):
    k = win.shape[0] // G
    return win.reshape(G, k, G, k).mean(axis=(1, 3))


def cell_centers(side):
    return ((np.arange(G) + 0.5) * side / G).astype(int)


def train_basis(block_list):
    """block_list: (n, G*G) block means from train windows. Returns mu, V, selection sequence."""
    D = np.stack(block_list)
    mu = D.mean(0)
    _, sv, Vt = np.linalg.svd(D - mu, full_matrices=False)
    V = Vt[:R].T
    seq = qr_sequence(V, 25)
    energy = float((sv[:R] ** 2).sum() / (sv ** 2).sum())
    return mu, V, seq, energy


def qr_sequence(V, n_max):
    seq = [CENTER]
    c = V[CENTER] / np.linalg.norm(V[CENTER])
    Rm = V - np.outer(V @ c, c)
    for _ in range(n_max - 1):
        norms = np.linalg.norm(Rm, axis=1)
        norms[seq] = -1.0
        j = int(np.argmax(norms))
        seq.append(j)
        q = Rm[j] / np.linalg.norm(Rm[j])
        Rm = Rm - np.outer(Rm @ q, q)
    return seq


def shot_indices(method, N, seq, rng):
    if method == "qr":
        return np.array(seq[:N], dtype=int)
    others = np.delete(np.arange(G * G), CENTER)
    return np.concatenate([[CENTER], rng.choice(others, N - 1, replace=False)]).astype(int)


def reconstruct(idx, y_full, mu, V):
    """Level-corrected ridge reconstruction of the 32 x 32 window depth grid."""
    Vs = V[idx]
    resid = y_full[idx] - mu[idx]
    d = resid.mean()
    c = np.linalg.solve(Vs.T @ Vs + GAMMA * np.eye(R), Vs.T @ (resid - d))
    return (mu + d + V @ c).reshape(G, G)


def compose_channels(pts, r0, c0, K, N, method, mu, V, seq, rng):
    """Build the low-res depth channel and observed channel from K glimpses.

    pts: (K_MAX, G, G) point samples of full-resolution depth at cell centers.
    r0, c0: window top-left corners (full resolution).
    """
    D = np.full((LOW_H, LOW_W), FILL, dtype=np.float32)
    O = np.zeros((LOW_H, LOW_W), dtype=np.float32)
    up = SIDE // G
    side_lr = SIDE // SCALE
    for k in range(K):
        idx = shot_indices(method, N, seq, rng)
        est = reconstruct(idx, pts[k].ravel(), mu, V)
        big = np.kron(est, np.ones((up, up), dtype=np.float32))  # 224 x 224
        lr = big[::SCALE, ::SCALE]                                 # 112 x 112
        rl, cl = r0[k] // SCALE, c0[k] // SCALE
        D[rl:rl + side_lr, cl:cl + side_lr] = lr
        O[rl:rl + side_lr, cl:cl + side_lr] = 1.0
    return D, O


def window_corner(cx, cy, W, H):
    r0 = int(np.clip(round(cy - SIDE / 2), 0, H - SIDE))
    c0 = int(np.clip(round(cx - SIDE / 2), 0, W - SIDE))
    return r0, c0
