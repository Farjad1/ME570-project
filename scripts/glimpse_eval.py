"""Glimpse sensing on the frozen DFormer baseline (tune split).

Glimpse g = a window of the frame, rendered to p*N output pixels, plus S laser shots inside it.
  g = 0 : first scan, whole frame at density p (output h0 x w0, keeps aspect ratio), S shots by QR.
  g >= 1: window side w = wscale * o (o = sqrt(p*N), i.e. wscale=1 is native-density crop),
          placed at the centre of highest mean belief entropy; S shots inside it by QR.
Shots: pivoted QR on the full-resolution depth POD basis (rows = pixels), restricted to the window,
  with residual norms updated incrementally after each shot; random pixels once the 120-dim
  basis is saturated. Depth: level-corrected ridge from all shots so far (metric), encoded to
  8-bit with frame-level min/max of the reconstruction (estimated, as a sensor would).
DFormer: run on the window RGB (BGR, as baseline) and window depth at output size.
Belief: per-pixel weighted average of 11-class probabilities (10 classes + other); weight =
  output pixels / window pixels (density). Metrics recorded after every glimpse.
"""

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import dformer_eval as D  # noqa: E402

FIELDS = ROOT / "data/fields"
TUNE = ROOT / "data/manifests/dformer_tune_ids.txt"
H, W = 480, 640
NPIX = H * W
R = 120
GAMMA = 1e-4
OBJ_K_ALL = [1, 2, 3, 5, 10, 15, 20, 30, 40, 50, 60, 75, 100]


class Selector:
    """Pivoted-QR shot selection on basis rows; residual norms computed on demand for window pixels."""

    def __init__(self, V32, norm2_32):
        self.V = V32
        self.norm2 = norm2_32
        self.Q = np.zeros((R, V32.shape[1]), np.float32)
        self.nq = 0
        self.sel = np.zeros(NPIX, bool)
        self.pixels = []

    def residual2(self, cand):
        r2 = self.norm2[cand].astype(np.float64)
        if self.nq:
            proj = self.V[cand] @ self.Q[: self.nq].T
            r2 = r2 - (proj.astype(np.float64) ** 2).sum(1)
        return np.maximum(r2, 0.0)

    def pick(self, y0, x0, h, w, S, rng):
        rows = np.arange(y0, y0 + h)
        cols = np.arange(x0, x0 + w)
        widx = (rows[:, None] * W + cols[None, :]).ravel()
        out = []
        for _ in range(S):
            cand = widx[~self.sel[widx]]
            if cand.size == 0:
                break
            j = None
            if self.nq < R:
                r2 = self.residual2(cand)
                k = int(np.argmax(r2))
                if r2[k] > 1e-8:
                    jj = int(cand[k])
                    v = self.V[jj].astype(np.float64)
                    if self.nq:
                        Qm = self.Q[: self.nq].astype(np.float64)
                        v = v - Qm.T @ (Qm @ v)
                    q = v / np.linalg.norm(v)
                    self.Q[self.nq] = q.astype(np.float32)
                    self.nq += 1
                    j = jj
            if j is None:
                j = int(rng.choice(cand))
            self.sel[j] = True
            self.pixels.append(j)
            out.append(j)
        return out


def reconstruct(idx, y_std, mu, V):
    Vs = V[idx]
    resid = y_std[idx] - mu[idx]
    d = resid.mean()
    c = np.linalg.solve(Vs.T @ Vs + GAMMA * np.eye(R), Vs.T @ (resid - d))
    return mu + d + V @ c


def to_matrix_40_to_11():
    M = np.zeros((D.NC40, D.NC10 + 1), np.float32)
    used = np.zeros(D.NC40, bool)
    for c, name in enumerate(D.OURS):
        i = D.NYU40_ID[name] - 1
        M[i, c] = 1.0
        used[i] = True
    M[~used, D.OTHER] = 1.0
    return M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=float, required=True)
    ap.add_argument("--shots", type=int, required=True)
    ap.add_argument("--wscale", type=float, required=True)
    ap.add_argument("--frames", type=int, default=0, help="0 = all tune frames")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()
    args.out = str(Path(args.out).resolve())  # load_model changes cwd

    torch.set_num_threads(args.threads)
    model = D.load_model(torch.device("cpu"))
    cap = int(round(1.0 / args.p))
    pN = args.p * NPIX
    o = int(round(math.sqrt(pN)))
    h0 = int(round(math.sqrt(pN * H / W)))
    w0 = int(round(pN / h0))
    print(f"p={args.p} cap={cap} S={args.shots} wscale={args.wscale} o={o} first scan {h0}x{w0}", flush=True)

    st = np.load(FIELDS / "joint_stats.npz")
    mu_d, sigma_d = float(st["mu_d"]), float(st["sigma_d"])
    mu = st["mean"][:, 0].astype(np.float64)
    basis = np.load(FIELDS / "joint_basis.npy", mmap_mode="r")
    V = np.array(basis[:, 0, :], dtype=np.float64)
    V32 = V.astype(np.float32)
    norm2_32 = (V32.astype(np.float64) ** 2).sum(1).astype(np.float32)
    M = to_matrix_40_to_11()
    lut = np.full(D.NC40 + 1, -1, dtype=np.int64)
    for c, name in enumerate(D.OURS):
        lut[D.NYU40_ID[name]] = c

    ids = [int(x) for x in open(TUNE).read().split()]
    if args.frames:
        ids = ids[: args.frames]
    obj_k = [k for k in OBJ_K_ALL if k <= cap]
    confs = {k: np.zeros((D.NC10 + 1, D.NC10 + 1), np.int64) for k in range(1, cap + 1)}
    obj_found = {k: 0 for k in obj_k}
    n_obj = 0
    rmse_sum = np.zeros(cap + 1)
    shots_total = np.zeros(cap + 1)

    f = h5py.File(D.MAT, "r")
    t0 = time.time()
    with torch.no_grad():
        for n_fr, k_fr in enumerate(ids):
            bgr = cv2.imread(str(D.DATA / f"RGB/{k_fr}.jpg"), cv2.IMREAD_COLOR)
            raw = cv2.imread(str(D.DATA / f"Label/{k_fr}.png"), cv2.IMREAD_GRAYSCALE).astype(np.int64)
            d_true = np.asarray(f["depths"][k_fr]).T.astype(np.float64)
            s_true = (d_true.ravel() - mu_d) / sigma_d
            rng = np.random.default_rng(k_fr)
            sel = Selector(V32, norm2_32)
            shots = []
            accum = np.zeros((H, W, D.NC10 + 1), np.float32)
            wsum = np.zeros((H, W), np.float32)
            gt10 = np.full(raw.shape, -1, np.int64)
            valid = raw > 0
            gt10[valid] = lut[np.clip(raw[valid], 0, D.NC40)]
            gt10[valid & (gt10 < 0)] = D.OTHER
            inst = np.asarray(f["instances"][k_fr]).T
            objs = D.instance_objects(inst, raw)
            n_obj += len(objs)
            belief = None

            for g in range(cap):
                if g == 0:
                    y0, x0, hh, ww = 0, 0, H, W
                    oh, ow = h0, w0
                else:
                    ww = min(H, int(round(args.wscale * o)))
                    hh = ww
                    if belief is not None:
                        small = cv2.resize(belief, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
                        pr = small / np.maximum(small.sum(-1, keepdims=True), 1e-9)
                        ent = -(pr * np.log(pr + 1e-9)).sum(-1)
                        score = ndimage.uniform_filter(ent, size=max(1, ww // 4), mode="nearest")
                        cy, cx = np.unravel_index(int(np.argmax(score)), score.shape)
                        cy, cx = cy * 4, cx * 4
                    else:
                        cy, cx = H // 2, W // 2
                    y0 = int(np.clip(cy - hh // 2, 0, H - hh))
                    x0 = int(np.clip(cx - ww // 2, 0, W - ww))
                    oh, ow = o, o

                new = sel.pick(y0, x0, hh, ww, args.shots, rng)
                shots.extend(new)
                idx = np.array(shots, dtype=np.int64)
                d_hat = (reconstruct(idx, s_true, mu, V) * sigma_d + mu_d).reshape(H, W)
                mn, mx = float(d_hat.min()), float(d_hat.max())
                gray_full = np.clip(np.round(255.0 * (d_hat - mn) / max(mx - mn, 1e-6)), 0, 255).astype(np.uint8)
                rgb_win = bgr[y0:y0 + hh, x0:x0 + ww]
                gray_win = gray_full[y0:y0 + hh, x0:x0 + ww]
                interp_r = cv2.INTER_AREA if oh < hh else cv2.INTER_LINEAR
                rgb_out = cv2.resize(rgb_win, (ow, oh), interpolation=interp_r)
                gray_out = cv2.resize(gray_win, (ow, oh), interpolation=interp_r)
                x_rgb, x_d = D.prep(rgb_out, gray_out)
                logits = model(x_rgb, x_d)
                prob40 = torch.softmax(logits, 1)[0].permute(1, 2, 0).numpy().astype(np.float32)
                prob11 = prob40 @ M
                up = cv2.resize(prob11, (ww, hh), interpolation=cv2.INTER_LINEAR)
                weight = (oh * ow) / float(hh * ww)
                accum[y0:y0 + hh, x0:x0 + ww] += weight * up
                wsum[y0:y0 + hh, x0:x0 + ww] += weight
                belief = accum / np.maximum(wsum, 1e-12)[..., None]
                pred10 = belief.argmax(-1)

                kk = g + 1
                confs[kk] += np.bincount(gt10[valid] * (D.NC10 + 1) + pred10[valid],
                                         minlength=(D.NC10 + 1) ** 2).reshape(D.NC10 + 1, D.NC10 + 1)
                rmse_sum[kk] += float(np.sqrt(np.mean((d_hat - d_true) ** 2)))
                shots_total[kk] += len(shots)
                if kk in obj_k:
                    for c, m in objs:
                        comp, nc = ndimage.label(pred10 == c)
                        if nc == 0:
                            continue
                        inter = np.bincount(comp[m], minlength=nc + 1)
                        area = np.bincount(comp.ravel(), minlength=nc + 1)
                        iou = inter[1:] / np.maximum(area[1:] + m.sum() - inter[1:], 1)
                        if iou.max() >= 0.5:
                            obj_found[kk] += 1
            if (n_fr + 1) % 10 == 0:
                print(f"  {n_fr + 1}/{len(ids)} frames {time.time() - t0:.0f}s", flush=True)

    n_frames = len(ids)
    rows = []
    for kk in range(1, cap + 1):
        c = confs[kk]
        c10 = c[: D.NC10, : D.NC10]
        tp = np.diag(c10)
        fp = c[:, : D.NC10].sum(0) - tp
        fn = c[: D.NC10, :].sum(1) - tp
        iou = tp / np.maximum(tp + fp + fn, 1)
        present = c[: D.NC10, :].sum(1) > 0
        rows.append({
            "p": args.p, "cap": cap, "shots_per_glimpse": args.shots, "wscale": args.wscale,
            "glimpses": kk, "shots_per_frame": shots_total[kk] / n_frames,
            "miou_10": float(iou[present].mean()),
            "pixel_acc_10": float(tp.sum() / c[: D.NC10, :].sum()),
            "object_found_labeled": (obj_found[kk] / max(n_obj, 1)) if kk in obj_found else float("nan"),
            "depth_rmse_m": rmse_sum[kk] / n_frames,
            "frames": n_frames,
        })
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("written", out, f"({time.time() - t0:.0f}s)", flush=True)
    for r in rows:
        print(f"  g={r['glimpses']:<3d} mIoU={r['miou_10']:.4f} obj={r['object_found_labeled']} "
              f"shots={r['shots_per_frame']:.0f} rmse={r['depth_rmse_m']:.3f}", flush=True)


if __name__ == "__main__":
    main()
