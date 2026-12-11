"""Sparse-depth sensing into DFormer (tune split): does sparse laser depth preserve the baseline?

Per frame (NYU official test, tune subset):
  depth_true : filled metric depth from the .mat (same source as the official 8-bit PNG)
  shots      : N pixels chosen from the full-resolution depth POD basis
               qr     : greedy pivoted Gram-Schmidt on basis rows (first pixel = largest row norm)
               random : uniform pixels (seeded per frame)
  recon      : level-corrected ridge fit of POD coefficients (same as the window gate), metric depth
  gray       : 8-bit depth for DFormer = round(255 * (d - min) / (max - min)), the official encoding
               norm 'est'    : min/max from the reconstruction (sparse-only, what a sensor can know)
               norm 'oracle' : min/max from true depth (upper bound on the normalization error)
  DFormer    : same forward pass and metric as dformer_eval.py (10-class mIoU, object score)

Configs: 'png' (official PNG, sanity), 'full' (our full-density depth, oracle normalization),
qr/random x N in {1,3,10,40} (est normalization), qr N=10 and N=40 (oracle normalization).
"""

import csv
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import dformer_eval as D  # noqa: E402

FIELDS = ROOT / "data/fields"
TUNE = ROOT / "data/manifests/dformer_tune_ids.txt"
import os
EXTRA = [int(x) for x in os.environ.get("SHOTS_EXTRA", "").split(",") if x.strip()]
NMAX = max([40] + EXTRA)
SUFFIX = "_extra" if EXTRA else ""
OUT = ROOT / f"data/results/sparse_depth_tune{SUFFIX}.csv"
OUT_JSON = ROOT / f"data/results/sparse_depth_tune{SUFFIX}.json"
GAMMA = 1e-4
R = 120
N_LIST = [1, 3, 10, 40]


def qr_sequence(V, n):
    Rm = V.astype(np.float64).copy()
    norms = np.linalg.norm(Rm, axis=1)
    j = int(np.argmax(norms))
    seq = [j]
    for _ in range(n - 1):
        q = Rm[j] / np.linalg.norm(Rm[j])
        Rm -= np.outer(Rm @ q, q)
        norms = np.linalg.norm(Rm, axis=1)
        norms[seq] = -1.0
        j = int(np.argmax(norms))
        seq.append(j)
    return np.array(seq, dtype=np.int64)


def reconstruct(idx, y_std, mu, V):
    """Level-corrected ridge fit on the standardized depth basis; returns standardized estimate (P,)."""
    Vs = V[idx].astype(np.float64)
    resid = y_std[idx] - mu[idx]
    d = resid.mean()
    c = np.linalg.solve(Vs.T @ Vs + GAMMA * np.eye(R), Vs.T @ (resid - d))
    return mu + d + V.astype(np.float64) @ c


def to_gray(d_metric, mn, mx):
    g = np.round(255.0 * (d_metric - mn) / max(mx - mn, 1e-6))
    return np.clip(g, 0, 255).astype(np.uint8)


def main():
    torch.set_num_threads(12)
    device = torch.device("cpu")
    model = D.load_model(device)

    st = np.load(FIELDS / "joint_stats.npz")
    mu_d, sigma_d = float(st["mu_d"]), float(st["sigma_d"])
    mu = st["mean"][:, 0].astype(np.float64)
    basis = np.load(FIELDS / "joint_basis.npy", mmap_mode="r")
    V = np.array(basis[:, 0, :], dtype=np.float32)  # depth rows, (P, R)
    seq = qr_sequence(V, NMAX)
    print("qr sequence first 5:", seq[:5].tolist(), flush=True)

    ids = [int(x) for x in open(TUNE).read().split()]
    configs = [("png", None, None, "png")]
    configs += [(m, n, "est", "est") for n in N_LIST for m in ["qr", "random"]]
    configs += [("full", None, "oracle", "oracle"), ("qr", 10, "oracle", "oracle"), ("qr", 40, "oracle", "oracle")]
    if EXTRA:
        configs = [("qr", n, "est", "est") for n in EXTRA]
    acc = {c: {"conf": np.zeros((D.NC10 + 1, D.NC10 + 1), np.int64), "n_obj": 0, "n_found": 0,
               "rmse": [], "gray_mae": []} for c in configs}

    f = h5py.File(D.MAT, "r")
    t0 = time.time()
    with torch.no_grad():
        for n_fr, k in enumerate(ids):
            bgr = D.cv2.imread(str(D.DATA / f"RGB/{k}.jpg"), D.cv2.IMREAD_COLOR)
            png = D.cv2.imread(str(D.DATA / f"Depth/{k}.png"), D.cv2.IMREAD_GRAYSCALE)
            raw = D.cv2.imread(str(D.DATA / f"Label/{k}.png"), D.cv2.IMREAD_GRAYSCALE).astype(np.int64)
            d_true = np.asarray(f["depths"][k]).T.astype(np.float64)
            y_std = (d_true.ravel() - mu_d) / sigma_d
            mn_o, mx_o = float(d_true.min()), float(d_true.max())
            gray_oracle = to_gray(d_true, mn_o, mx_o)
            gray_mae_check = float(np.abs(gray_oracle.astype(int) - png.astype(int)).mean())

            rng = np.random.default_rng(k)
            grays = {}
            rmse = {}
            for cfg in configs:
                method, N, norm, tag = cfg
                if method == "png":
                    grays[cfg] = png
                    rmse[cfg] = 0.0
                    continue
                if method == "full":
                    grays[cfg] = gray_oracle
                    rmse[cfg] = 0.0
                    continue
                if method == "qr":
                    idx = seq[:N]
                else:
                    idx = rng.choice(V.shape[0], N, replace=False)
                est_std = reconstruct(idx, y_std, mu, V)
                d_hat = (est_std * sigma_d + mu_d).reshape(d_true.shape)
                rmse[cfg] = float(np.sqrt(np.mean((d_hat - d_true) ** 2)))
                if norm == "est":
                    mn, mx = float(d_hat.min()), float(d_hat.max())
                else:
                    mn, mx = mn_o, mx_o
                grays[cfg] = to_gray(d_hat, mn, mx)

            valid_gt = raw - 1
            valid = valid_gt >= 0
            for cfg in configs:
                x_rgb, x_d = D.prep(bgr, grays[cfg])
                logits = model(x_rgb, x_d)
                pred40 = logits.argmax(1)[0].numpy()
                pred10 = D.to10(pred40)
                gt10 = np.full(raw.shape, -1, np.int64)
                lut = np.full(D.NC40 + 1, -1, dtype=np.int64)
                for c, name in enumerate(D.OURS):
                    lut[D.NYU40_ID[name]] = c
                gt10[valid] = lut[np.clip(raw[valid], 0, D.NC40)]
                gt10[valid & (gt10 < 0)] = D.OTHER
                a = acc[cfg]
                a["conf"] += np.bincount(gt10[valid] * (D.NC10 + 1) + pred10[valid],
                                         minlength=(D.NC10 + 1) ** 2).reshape(D.NC10 + 1, D.NC10 + 1)
                a["rmse"].append(rmse[cfg])
                a["gray_mae"].append(gray_mae_check if cfg[3] == "oracle" else np.nan)
                objs = D.instance_objects(np.asarray(f["instances"][k]).T, raw)
                for c, m in objs:
                    a["n_obj"] += 1
                    comp, nc = ndimage.label(pred10 == c)
                    if nc == 0:
                        continue
                    inter = np.bincount(comp[m], minlength=nc + 1)
                    area = np.bincount(comp.ravel(), minlength=nc + 1)
                    iou = inter[1:] / np.maximum(area[1:] + m.sum() - inter[1:], 1)
                    if iou.max() >= 0.5:
                        a["n_found"] += 1
            if (n_fr + 1) % 10 == 0:
                print(f"  {n_fr + 1}/{len(ids)} frames {time.time() - t0:.0f}s", flush=True)

    rows = []
    for cfg in configs:
        a = acc[cfg]
        c = a["conf"]
        c10 = c[:D.NC10, :D.NC10]
        tp = np.diag(c10)
        fp = c[:, :D.NC10].sum(0) - tp
        fn = c[:D.NC10, :].sum(1) - tp
        iou = tp / np.maximum(tp + fp + fn, 1)
        present = c[:D.NC10, :].sum(1) > 0
        rows.append({
            "method": cfg[0], "N_shots": (cfg[1] if cfg[1] else 0), "norm": cfg[2] or "official_png",
            "miou_10": float(iou[present].mean()), "pixel_acc_10": float(tp.sum() / c[:D.NC10, :].sum()),
            "object_found_labeled": a["n_found"] / max(a["n_obj"], 1), "n_objects": a["n_obj"],
            "depth_rmse_m": float(np.mean(a["rmse"])),
        })
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    json.dump(rows, open(OUT_JSON, "w"), indent=2)
    for r in rows:
        print(f"{r['method']:8s} N={r['N_shots']:<3d} {r['norm']:13s} mIoU10={r['miou_10']:.4f} "
              f"obj={r['object_found_labeled']:.4f} rmse={r['depth_rmse_m']:.3f}", flush=True)
    print("written", OUT, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
