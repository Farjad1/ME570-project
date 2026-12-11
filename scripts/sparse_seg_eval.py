"""Sparse-depth segmentation at the operating points (doc section 4.5), report split (554 frames).

Configurations (DFormer-Base forward, same metrics as dformer_eval.py / sparse_depth_eval.py):
  depth_on   : official 8-bit depth PNG (full information)            [forward]
  random600  : 600 uniform pixels (seed 0 permutation of section 4.3), rank-150 level ridge, gamma 1e-4 [forward]
  qr150      : saved rank-150 QR sequence (N = 150), level ridge, gamma 1e-4                         [forward]
  sem_mix150 : saved rank-150 sem_mix sequence (N = 150), level ridge, gamma 1e-4                     [forward]
  depth_off  : stored predictions (data/results/depthoff/pred40_test.npy), no new forward (aggregated later)
Depth encoding: 8 bits, min and max estimated from the reconstruction (sparse_depth_eval.py 'est').
Chunked by frame; merged by aggregate_seg_sparse.py.
"""
import argparse
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
import dformer_eval as D  # noqa: E402

FD = ROOT / "data/fields_official"
CUR = ROOT / "data/results/sensing_curves"
OUTDIR = ROOT / "data/results/seg_sparse"
REPORT = ROOT / "data/manifests/dformer_report_ids.txt"
P = 480 * 640
GAMMA = 1e-4
R = 150
N_QR = 150
RANDOM_SHOTS = 600
CONFIGS = ["depth_on", "random600", "qr150", "sem_mix150"]


def to_gray(d, mn, mx):
    g = np.round(255.0 * (d - mn) / max(mx - mn, 1e-6))
    return np.clip(g, 0, 255).astype(np.uint8)


def level_ridge(idx, z, V, a_unused=None):
    """Level-corrected ridge on the centered standardized depth z; returns zhat (P,)."""
    Vs = V[idx]
    zs = z[idx]
    d0 = float(zs.mean())
    c = np.linalg.solve(Vs.T @ Vs + GAMMA * np.eye(V.shape[1]), Vs.T @ (zs - d0))
    return V @ c + d0


def load_seq(chunk_ids):
    parts = [np.load(CUR / f"curves_R{R}_chunk{c}of4.npz") for c in range(4)]
    ids = np.concatenate([p["ids"] for p in parts])
    seqs = np.concatenate([p["seqs"] for p in parts])
    order = np.argsort(ids)
    ids, seqs = ids[order], seqs[order]
    pos = {int(k): i for i, k in enumerate(ids)}
    return {int(k): seqs[pos[int(k)]] for k in chunk_ids}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--nchunks", type=int, default=1)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    OUTDIR.mkdir(parents=True, exist_ok=True)

    report_ids = [int(x) for x in open(REPORT).read().split()]
    my_ids = report_ids[args.chunk::args.nchunks]
    if args.limit:
        my_ids = my_ids[: args.limit]
    seqs = load_seq(my_ids)

    st = np.load(FD / "depth_stats.npz")
    mu_g, sigma_g, mean = float(st["mu_g"]), float(st["sigma_g"]), st["mean"].astype(np.float64)
    V = np.array(np.load(FD / "depth_basis.npy", mmap_mode="r")[:, :R], dtype=np.float64)

    model = D.load_model(torch.device("cpu"))
    f = h5py.File(D.MAT, "r")
    conf = {c: np.zeros((D.NC10 + 1, D.NC10 + 1), np.int64) for c in CONFIGS}
    n_obj = {c: 0 for c in CONFIGS}
    n_found = {c: 0 for c in CONFIGS}
    rmse = {c: [] for c in CONFIGS}
    t0 = time.time()
    with torch.no_grad():
        for n, k in enumerate(my_ids):
            bgr = D.cv2.imread(str(D.DATA / f"RGB/{k}.jpg"), D.cv2.IMREAD_COLOR)
            png = D.cv2.imread(str(D.DATA / f"Depth/{k}.png"), D.cv2.IMREAD_GRAYSCALE)
            raw = D.cv2.imread(str(D.DATA / f"Label/{k}.png"), D.cv2.IMREAD_GRAYSCALE).astype(np.int64)
            d_true = np.asarray(f["depths"][k]).T.astype(np.float64)
            z = ((d_true.ravel() - mu_g) / sigma_g) - mean

            grays = {"depth_on": png}
            idx_sets = {
                "random600": np.random.default_rng([k, 0, 20261211]).permutation(P)[:RANDOM_SHOTS],
                "qr150": seqs[k][0][:N_QR],
                "sem_mix150": seqs[k][3][:N_QR],
            }
            for cfg, idx in idx_sets.items():
                zhat = level_ridge(idx, z, V)
                d_hat = ((zhat + mean) * sigma_g + mu_g).reshape(d_true.shape)
                rmse[cfg].append(float(np.sqrt(np.mean((d_hat - d_true) ** 2))))
                grays[cfg] = to_gray(d_hat, float(d_hat.min()), float(d_hat.max()))

            valid_gt = raw - 1
            valid = valid_gt >= 0
            lut = np.full(D.NC40 + 1, -1, dtype=np.int64)
            for c, name in enumerate(D.OURS):
                lut[D.NYU40_ID[name]] = c
            gt10 = np.full(raw.shape, -1, np.int64)
            gt10[valid] = lut[np.clip(raw[valid], 0, D.NC40)]
            gt10[valid & (gt10 < 0)] = D.OTHER
            objs = D.instance_objects(np.asarray(f["instances"][k]).T, raw)
            rmse["depth_on"].append(float("nan"))  # official 8-bit PNG: no reconstruction, RMSE not defined
            for cfg in CONFIGS:
                x_rgb, x_d = D.prep(bgr, grays[cfg])
                pred40 = model(x_rgb, x_d).argmax(1)[0].numpy()
                pred10 = D.to10(pred40)
                conf[cfg] += np.bincount(gt10[valid] * (D.NC10 + 1) + pred10[valid],
                                         minlength=(D.NC10 + 1) ** 2).reshape(D.NC10 + 1, D.NC10 + 1)
                for c, m in objs:
                    n_obj[cfg] += 1
                    comp, nc = ndimage.label(pred10 == c)
                    if nc == 0:
                        continue
                    inter = np.bincount(comp[m], minlength=nc + 1)
                    area = np.bincount(comp.ravel(), minlength=nc + 1)
                    iou = inter[1:] / np.maximum(area[1:] + m.sum() - inter[1:], 1)
                    if iou.max() >= 0.5:
                        n_found[cfg] += 1
            if (n + 1) % 10 == 0:
                print(f"  chunk {args.chunk}: {n + 1}/{len(my_ids)} {time.time() - t0:.0f}s", flush=True)

    out = OUTDIR / f"seg_chunk{args.chunk}of{args.nchunks}.npz"
    np.savez(out, ids=np.array(my_ids, np.int32),
             **{f"conf_{c}": conf[c] for c in CONFIGS},
             **{f"nobj_{c}": n_obj[c] for c in CONFIGS},
             **{f"nfound_{c}": n_found[c] for c in CONFIGS},
             **{f"rmse_{c}": np.array(rmse[c]) for c in CONFIGS})
    print("written", out, f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
