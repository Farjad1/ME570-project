"""Ridge-strength test at N = R (doc section 4.4). Shots are the saved 4.3 sequences; only gamma changes.

Level variant (chosen per rank in 4.3). For each rank R, policy p, shot count N <= R, gamma g:
  G = Vs'Vs,  rhs = Vs'(zs - d0),  d0 = mean(zs)
  c = (G + g I)^-1 rhs    (computed from one eigendecomposition of G per (p, N))
  error via the coefficient-space formula (same as sensing_depth_curve.py).
Selection (tune only): rank 150, N = 150, mean over the four policies of tune relative RMSE;
ties go to gamma = 1e-4. Report: all ranks, all N <= R, report split (554), all gammas.
Check: gamma = 1e-4 at N = R on the report split must reproduce the section 4.3 numbers.
"""
import json
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FD = ROOT / "data/fields_official"
CUR = ROOT / "data/results/sensing_curves"
MAT = ROOT / "nyu_depth_v2_labeled.mat"
TUNE = ROOT / "data/manifests/dformer_tune_ids.txt"
REPORT = ROOT / "data/manifests/dformer_report_ids.txt"
P = 480 * 640
GAMMAS = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
RANKS = [120, 150, 200, 250, 400]
POLS = ["qr", "sem_layout", "sem_object", "sem_mix"]
SELECT_RANK = 150


def load_curves(R):
    parts = [np.load(CUR / f"curves_R{R}_chunk{c}of4.npz") for c in range(4)]
    ids = np.concatenate([p["ids"] for p in parts])
    seqs = np.concatenate([p["seqs"] for p in parts])
    dsum = np.concatenate([p["depth_sum"] for p in parts])
    grid = [int(g) for g in parts[0]["grid"]]
    order = np.argsort(ids)
    return ids[order], seqs[order], dsum[order], grid


def rel(sel, sse, dsum):
    n = sel.sum()
    mean_d = dsum[sel].sum() / (n * P)
    return np.sqrt(sse[sel].sum(0) / (n * P)) / mean_d  # (policy, gamma, N)


def main():
    st = np.load(FD / "depth_stats.npz")
    mu_g, sigma_g, mean = float(st["mu_g"]), float(st["sigma_g"]), st["mean"].astype(np.float64)
    f = h5py.File(MAT, "r")
    tune = set(int(x) for x in open(TUNE).read().split())
    report = set(int(x) for x in open(REPORT).read().split())
    out = {"gammas": GAMMAS, "ranks": {}}
    for R in RANKS:
        ids, seqs, dsum, grid = load_curves(R)
        m_tune = np.array([i in tune for i in ids])
        m_rep = np.array([i in report for i in ids])
        V = np.array(np.load(FD / "depth_basis.npy", mmap_mode="r")[:, :R], dtype=np.float64)
        a = V.sum(0)
        sse = np.zeros((len(ids), 4, len(GAMMAS), len(grid)))
        for n, k in enumerate(ids):
            d = np.asarray(f["depths"][k]).T.astype(np.float64).ravel()
            z = (d - mu_g) / sigma_g - mean
            zz = float(z @ z)
            zsum = float(z.sum())
            ct = V.T @ z
            for p in range(4):
                for gi, N in enumerate(grid):
                    idx = seqs[n, p, :N]
                    Vs = V[idx]
                    zs = z[idx]
                    d0 = float(zs.mean())
                    lam, Q = np.linalg.eigh(Vs.T @ Vs)
                    proj = Q.T @ (Vs.T @ (zs - d0))
                    for ga, g in enumerate(GAMMAS):
                        c = Q @ (proj / (lam + g))
                        e2 = zz + c @ c + d0 * d0 * P - 2 * c @ ct - 2 * d0 * zsum + 2 * d0 * (c @ a)
                        sse[n, p, ga, gi] = sigma_g ** 2 * max(e2, 0.0)
        r_tune = rel(m_tune, sse, dsum)
        r_rep = rel(m_rep, sse, dsum)
        entry = {"grid_N": grid, "tune": r_tune.tolist(), "report": r_rep.tolist()}
        if R == SELECT_RANK:
            i_n = grid.index(R)
            vals = [float(np.mean(r_tune[:, ga, i_n])) for ga in range(len(GAMMAS))]
            best = min(range(len(GAMMAS)),
                       key=lambda ga: (round(vals[ga], 12), abs(np.log10(GAMMAS[ga]) + 4)))
            entry["selection"] = {"N": R, "tune_mean_over_policies": dict(zip(map(str, GAMMAS), vals)),
                                  "selected_gamma": GAMMAS[best]}
            print("selection at rank", R, "N", R, "tune mean:",
                  {f"{g:g}": round(v * 100, 2) for g, v in zip(GAMMAS, vals)}, "-> gamma", GAMMAS[best], flush=True)
        out["ranks"][str(R)] = entry
        i_n = grid.index(R)
        print(f"R={R} report at N=R (%) by gamma:", flush=True)
        for ga, g in enumerate(GAMMAS):
            print(f"   gamma {g:g}: " + "  ".join(f"{POLS[p]} {r_rep[p, ga, i_n] * 100:5.2f}" for p in range(4)),
                  flush=True)
    json.dump(out, open(CUR / "ridge_gamma_sweep.json", "w"), indent=1)
    print("written", CUR / "ridge_gamma_sweep.json", flush=True)


if __name__ == "__main__":
    main()
