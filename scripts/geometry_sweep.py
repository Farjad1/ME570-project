"""Geometry sweep for the ME570 project.

Methods (all on a common 80x60 depth grid, meters):
  - POD basis from NYU train frames only (SVD of mean-centered depth)
  - QR:     column-pivoted QR on Psi^T picks sensor pixels
  - Random: uniform random pixels (20 seeds)
  - CS:     random pixels + OMP in a 2D DCT dictionary (sample of frames only)
  - Projection bound: best rank-r reconstruction from all pixels (floor)

Reconstruction for POD methods is ridge regression on the sensor readings.

Selection (rank r, ridge gamma) uses NYU val only.
Primary result: NYU test. Secondary: SUN test (SUN-only frames) per sensor.
"""

import csv
from pathlib import Path

import h5py
import numpy as np
import scipy.linalg as sla
from PIL import Image
from scipy.fft import idctn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
NYU_MAT = ROOT / "nyu_depth_v2_labeled.mat"
UNP = ROOT / "data/unpacked/sunrgbd"
MAN = ROOT / "data/manifests"
RES = ROOT / "data/results"
FIG = ROOT / "data/figures"

GRID_W, GRID_H = 80, 60
N = GRID_W * GRID_H
R_CANDS = [10, 20, 40, 80]
GAMMAS = [1e-6, 1e-4, 1e-2, 1e-1, 1.0]
P_LIST = [5, 10, 20, 50, 100, 200, 500]
N_SEEDS = 20
CS_P = [20, 50, 100, 200]
CS_MAX_K = 100
SUN_CS_SAMPLE = 300
SENSORS = ["kv1", "kv2", "xtion", "realsense"]


def to_grid(d):
    im = Image.fromarray(d.astype(np.float32), mode="F")
    return np.asarray(im.resize((GRID_W, GRID_H), Image.BILINEAR),
                      dtype=np.float64).ravel()


def load_sun_depth(path):
    return np.asarray(Image.open(path), dtype=np.float64) / 10000.0


def ridge_recon(Psi, mean, S, gamma, X):
    A = Psi[S]
    Yc = X[:, S] - mean[S]
    M = A.T @ A + gamma * np.eye(A.shape[1])
    coef = np.linalg.solve(M, (Yc @ A).T).T
    return mean + coef @ Psi.T


def frame_rmse(Xhat, X):
    m = X > 0
    se = np.where(m, (Xhat - X) ** 2, 0.0).sum(1)
    return np.sqrt(se / np.maximum(m.sum(1), 1))


def omp(A, y, k):
    resid = y.copy()
    support = []
    coef = np.zeros(0)
    for _ in range(k):
        j = int(np.argmax(np.abs(A.T @ resid)))
        if j in support:
            break
        support.append(j)
        coef, *_ = np.linalg.lstsq(A[:, support], y, rcond=None)
        resid = y - A[:, support] @ coef
    x = np.zeros(A.shape[1])
    x[support] = coef
    return x


def cs_recon(D, S, X, P):
    k = min(P // 2, CS_MAX_K)
    A = D[S]
    out = np.zeros_like(X)
    for i in range(X.shape[0]):
        out[i] = D @ omp(A, X[i, S], k)
    return out


def main():
    RES.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    # ---- load NYU frames by split ----
    nyu_rows = list(csv.DictReader(open(MAN / "nyu_split.csv")))
    Xs = {"train": [], "val": [], "test": []}
    with h5py.File(NYU_MAT, "r") as f:
        for r in nyu_rows:
            i = int(r["nyu_index"]) - 1
            d = np.asarray(f["depths"][i], dtype=np.float64).T
            Xs[r["split"]].append(to_grid(d))
    Xtr = np.stack(Xs["train"])
    Xval = np.stack(Xs["val"])
    Xte = np.stack(Xs["test"])
    print(f"NYU train {Xtr.shape}  val {Xval.shape}  test {Xte.shape}")
    print(f"zero-depth fraction (train): {np.mean(Xtr == 0):.4f}")

    # ---- SUN test-only frames ----
    sun_rows = [r for r in csv.DictReader(open(MAN / "split_all.csv"))
                if r["origin"] == "sun_official" and r["split"] == "test"]
    Xsun = np.zeros((len(sun_rows), N))
    sun_sensor = np.array([r["sensor"] for r in sun_rows])
    for k, r in enumerate(sun_rows):
        Xsun[k] = to_grid(load_sun_depth(UNP / "sunrgbd_test_depth" / r["depth_file"]))
    print(f"SUN test-only frames: {len(sun_rows)}  by sensor: "
          f"{ {s: int((sun_sensor == s).sum()) for s in SENSORS} }")

    # ---- POD basis from NYU train ----
    mean = Xtr.mean(0)
    _, _, Vt = np.linalg.svd(Xtr - mean, full_matrices=False)
    Psi_full = Vt.T  # N x min(frames, N)
    energy = np.cumsum((np.linalg.svd(Xtr - mean, compute_uv=False)) ** 2)
    energy = energy / energy[-1]
    print("cumulative energy at r=10,20,40,80:",
          [round(float(energy[r - 1]), 3) for r in R_CANDS])

    # ---- select r and gamma on NYU val at P=100 (QR placement) ----
    best = None
    for r in R_CANDS:
        Psi = Psi_full[:, :r]
        piv = sla.qr(Psi.T, pivoting=True)[2]
        for g in GAMMAS:
            e = frame_rmse(ridge_recon(Psi, mean, piv[:100], g, Xval), Xval).mean()
            if best is None or e < best[0]:
                best = (e, r, g)
    val_rmse, r_star, g_star = best
    print(f"selected on val: r={r_star}, gamma={g_star:g}, val RMSE@P=100={val_rmse:.4f} m")

    Psi = Psi_full[:, :r_star]
    piv = sla.qr(Psi.T, pivoting=True)[2]

    # ---- projection bound (all pixels, rank r) ----
    Xc = Xte - mean
    bound_te = frame_rmse(mean + Xc @ Psi @ Psi.T, Xte).mean()
    print(f"projection bound (rank {r_star}, all pixels), NYU test RMSE: {bound_te:.4f} m")

    # ---- DCT dictionary for CS ----
    eye = np.eye(N).reshape(N, GRID_H, GRID_W)
    D = idctn(eye, axes=(1, 2), norm="ortho").reshape(N, N).T  # columns = atoms

    rows = []

    def add(dataset, sensor, method, P, vals, seeds=None):
        rows.append({"dataset": dataset, "sensor": sensor, "method": method, "P": P,
                     "rmse_mean": float(np.mean(vals)),
                     "rmse_std": float(np.std(vals)),
                     "n": len(vals) if seeds is None else seeds})

    sun_sample = np.random.default_rng(0).choice(len(sun_rows), SUN_CS_SAMPLE, replace=False)
    datasets = [("nyu_test", Xte, None), ("sun_test", Xsun, sun_sensor)]

    for P in P_LIST:
        S_qr = piv[:P]
        rmse_qr = frame_rmse(ridge_recon(Psi, mean, S_qr, g_star, Xte), Xte)
        add("nyu_test", "all", "QR", P, rmse_qr)

        seed_vals = []
        for s in range(N_SEEDS):
            S_rand = np.random.default_rng(1000 + s).choice(N, P, replace=False)
            seed_vals.append(frame_rmse(ridge_recon(Psi, mean, S_rand, g_star, Xte), Xte).mean())
        add("nyu_test", "all", "Random", P, seed_vals, seeds=N_SEEDS)

        if P in CS_P:
            S_cs = np.random.default_rng(7).choice(N, P, replace=False)
            rmse_cs = frame_rmse(cs_recon(D, S_cs, Xte, P), Xte)
            add("nyu_test", "all", "CS", P, rmse_cs)

        # SUN test by sensor
        for sname in SENSORS:
            idx = np.where(sun_sensor == sname)[0]
            Xg = Xsun[idx]
            add("sun_test", sname, "QR", P,
                frame_rmse(ridge_recon(Psi, mean, S_qr, g_star, Xg), Xg))
            seed_vals = []
            for s in range(N_SEEDS):
                S_rand = np.random.default_rng(1000 + s).choice(N, P, replace=False)
                seed_vals.append(frame_rmse(ridge_recon(Psi, mean, S_rand, g_star, Xg), Xg).mean())
            add("sun_test", sname, "Random", P, seed_vals, seeds=N_SEEDS)
        # SUN overall QR and random
        add("sun_test", "all", "QR", P,
            frame_rmse(ridge_recon(Psi, mean, S_qr, g_star, Xsun), Xsun))
        seed_vals = []
        for s in range(N_SEEDS):
            S_rand = np.random.default_rng(1000 + s).choice(N, P, replace=False)
            seed_vals.append(frame_rmse(ridge_recon(Psi, mean, S_rand, g_star, Xsun), Xsun).mean())
        add("sun_test", "all", "Random", P, seed_vals, seeds=N_SEEDS)

        if P in CS_P:
            S_cs = np.random.default_rng(7).choice(N, P, replace=False)
            Xsamp = Xsun[sun_sample]
            add("sun_test_sample", "all", "CS", P, frame_rmse(cs_recon(D, S_cs, Xsamp, P), Xsamp))
            add("sun_test_sample", "all", "QR", P,
                frame_rmse(ridge_recon(Psi, mean, S_qr, g_star, Xsamp), Xsamp))

    out = RES / "geometry_sweep.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("written", out)

    print(f"\nNYU test (primary), RMSE in m. projection bound rank {r_star}: {bound_te:.3f}")
    for P in P_LIST:
        q = next(r for r in rows if r["dataset"] == "nyu_test" and r["method"] == "QR" and r["P"] == P)
        rd = next(r for r in rows if r["dataset"] == "nyu_test" and r["method"] == "Random" and r["P"] == P)
        c = next((r for r in rows if r["dataset"] == "nyu_test" and r["method"] == "CS" and r["P"] == P), None)
        cs_s = f"  CS={c['rmse_mean']:.3f}" if c else ""
        print(f"  P={P:4d}  QR={q['rmse_mean']:.3f}  Random={rd['rmse_mean']:.3f}+-{rd['rmse_std']:.3f}{cs_s}")

    print("\nSUN test by sensor (QR vs Random mean RMSE, m):")
    for sname in SENSORS + ["all"]:
        line = [f"{sname:9s}"]
        for P in [20, 100, 500]:
            q = next(r for r in rows if r["dataset"] == "sun_test" and r["sensor"] == sname
                     and r["method"] == "QR" and r["P"] == P)
            rd = next(r for r in rows if r["dataset"] == "sun_test" and r["sensor"] == sname
                      and r["method"] == "Random" and r["P"] == P)
            line.append(f"P={P}: QR {q['rmse_mean']:.3f} / Rand {rd['rmse_mean']:.3f}")
        print("  " + "   ".join(line))

    # ---- figure ----
    panels = [("nyu_test", "all", "NYU test (primary)")] + \
             [("sun_test", s, f"SUN test: {s}") for s in SENSORS]
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 3.5), sharey=True)
    for ax, (ds, sn, title) in zip(axes, panels):
        for method, style in [("QR", "o-"), ("Random", "s--")]:
            ps = [r for r in rows if r["dataset"] == ds and r["sensor"] == sn and r["method"] == method]
            ps.sort(key=lambda r: r["P"])
            x = [r["P"] for r in ps]
            y = np.array([r["rmse_mean"] for r in ps])
            e = np.array([r["rmse_std"] for r in ps])
            ax.errorbar(x, y, yerr=e, fmt=style, label=method, capsize=2)
        if ds == "nyu_test":
            cs = sorted([r for r in rows if r["dataset"] == ds and r["method"] == "CS"], key=lambda r: r["P"])
            ax.plot([r["P"] for r in cs], [r["rmse_mean"] for r in cs], "^:", label="CS")
            ax.axhline(bound_te, color="gray", lw=1, label="projection bound")
        ax.set_xscale("log")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("sensor count P")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("depth RMSE (m)")
    axes[0].legend(fontsize=7)
    plt.tight_layout()
    fig_path = FIG / "geometry_sweep.png"
    plt.savefig(fig_path, dpi=110)
    print("figure", fig_path)


if __name__ == "__main__":
    main()
