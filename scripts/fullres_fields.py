"""U1: full-resolution NYU fields and the joint POD basis (train only).

Per split (train / val / test of the NYU scene split), at full resolution 480 x 640:
  depth : float32 meters (filled depth)
  label : uint8   0..9 = 10 classes, 10 = other (labeled but not one of the 10), 255 = unlabeled
  inst  : uint8   NYU instance ids (0 = none)

Joint field per frame (one pixel = one sensor): 12 values per pixel
  channel 0   : standardized depth, (d - mu_d) / sigma_d with global scalars from train
  channels 1..11 : one-hot labels for the 11 label classes (unlabeled = all zeros), scaled by alpha
                   so the label block has the same total variance as the depth block (train).
Centering: per-pixel per-channel mean over train frames.

POD basis: snapshot method. Gram matrix G = X X^T (train frames x train frames) accumulated over
pixel chunks; eigendecomposition gives U, Lambda; modes V = X^T U_r / sqrt(lambda_r).
Stored as basis[pixel, channel, mode].
"""

import csv
import sys
import time
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import label_maps as lm  # noqa: E402

MAT = ROOT / "nyu_depth_v2_labeled.mat"
SPLIT = ROOT / "data/manifests/nyu_split.csv"
FIELDS = ROOT / "data/fields"
H, W = 480, 640
NPIX = H * W
NCH = 12
NLAB = 11
CHUNK = 4096
R_MAX = 120
ENERGY = 0.95


def build_split_arrays(f, rows, split):
    idx = [int(r["nyu_index"]) - 1 for r in rows if r["split"] == split]
    n = len(idx)
    names = lm.load_nyu_names(f)
    table = lm.label_to_class_table(names)
    dep = np.lib.format.open_memmap(FIELDS / f"{split}_depth.npy", mode="w+",
                                    dtype=np.float32, shape=(n, H, W))
    lab = np.lib.format.open_memmap(FIELDS / f"{split}_label.npy", mode="w+",
                                    dtype=np.uint8, shape=(n, H, W))
    ins = np.lib.format.open_memmap(FIELDS / f"{split}_inst.npy", mode="w+",
                                    dtype=np.uint8, shape=(n, H, W))
    for k, i in enumerate(idx):
        d = np.asarray(f["depths"][i]).T.astype(np.float32)
        raw = np.asarray(f["labels"][i]).T.astype(np.int64)
        c = table[raw]
        out = np.where(c >= 0, c, 10).astype(np.uint8)
        out[raw == 0] = 255
        dep[k] = d
        lab[k] = out
        ins[k] = np.asarray(f["instances"][i]).T.astype(np.uint8)
        if (k + 1) % 250 == 0:
            print(f"  {split}: {k + 1}/{n}", flush=True)
    dep.flush(); lab.flush(); ins.flush()
    np.save(FIELDS / f"{split}_nyu_index.npy", np.array(idx, dtype=np.int32))
    return n


def label_onehot(lab_chunk):
    """lab_chunk (N, P) uint8 -> (N, P, 11) float32; unlabeled (255) -> all zeros."""
    oh = (lab_chunk[..., None] == np.arange(NLAB, dtype=np.uint8)).astype(np.float32)
    return oh


def main():
    FIELDS.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(SPLIT)))
    t0 = time.time()
    with h5py.File(MAT, "r") as f:
        for split in ["train", "val", "test"]:
            n = build_split_arrays(f, rows, split)
            print(f"written {split}: {n} frames ({time.time() - t0:.0f}s)", flush=True)

    dep = np.load(FIELDS / "train_depth.npy", mmap_mode="r")
    lab = np.load(FIELDS / "train_label.npy", mmap_mode="r")
    N = dep.shape[0]

    # global scalars and per-pixel statistics (first pass over train)
    d_sum = d2_sum = 0.0
    d_cnt = 0
    for s in range(0, N, 64):
        blk = np.asarray(dep[s:s + 64], dtype=np.float64)
        d_sum += blk.sum()
        d2_sum += (blk ** 2).sum()
        d_cnt += blk.size
    mu_d = d_sum / d_cnt
    sigma_d = np.sqrt(d2_sum / d_cnt - mu_d ** 2)

    mean = np.zeros((NPIX, NCH), np.float64)
    var_d = np.zeros(NPIX, np.float64)
    for s in range(0, N, 64):
        dd = (np.asarray(dep[s:s + 64], np.float64).reshape(-1, NPIX) - mu_d) / sigma_d
        mean[:, 0] += dd.sum(0)
        var_d += (dd ** 2).sum(0)
    # label means per pixel/channel computed chunk-wise to limit memory
    mean_l = np.zeros((NPIX, NLAB), np.float64)
    for s in range(0, N, 64):
        lb = np.asarray(lab[s:s + 64]).reshape(-1, NPIX)
        for c in range(NLAB):
            mean_l[:, c] += (lb == c).sum(0)
    mean[:, 0] /= N
    var_d = var_d / N - mean[:, 0] ** 2
    mean[:, 1:] = mean_l / N
    V_d = float(var_d.sum())
    V_l = float((mean_l / N - (mean_l / N) ** 2).sum())
    alpha = float(np.sqrt(V_d / V_l))
    print(f"mu_d {mu_d:.4f} sigma_d {sigma_d:.4f} alpha {alpha:.4f} "
          f"(var depth {V_d:.1f}, var labels {V_l:.1f})", flush=True)
    np.savez(FIELDS / "joint_stats.npz", mu_d=mu_d, sigma_d=sigma_d, alpha=alpha,
             mean=mean.astype(np.float32))

    def joint_chunk(split_dep, split_lab, a, b):
        """(N, 12 * (b - a)) centered joint field for pixels a..b-1, flattened pixel-major."""
        dd = (np.asarray(split_dep[:, a // W:(b - 1) // W + 1], np.float64) - mu_d) / sigma_d
        return dd

    def joint_chunk(split_dep, split_lab, a, b):
        """(N, 12 * (b - a)) centered joint field for pixels a..b-1, flattened pixel-major."""
        dd = (np.asarray(split_dep[:, a // W:(b - 1) // W + 1], np.float64) - mu_d) / sigma_d
        return dd

    # Gram matrix over pixel chunks (pixel-major flattening of 12 channels per pixel)
    G = np.zeros((N, N), np.float64)
    for a in range(0, NPIX, CHUNK):
        b = min(a + CHUNK, NPIX)
        rows_idx = np.arange(a, b)
        r0, r1 = a // W, (b - 1) // W + 1
        dd = (np.asarray(dep[:, r0:r1], np.float32).reshape(N, -1)[:, a - r0 * W:b - r0 * W]
              .astype(np.float64) - mu_d) / sigma_d
        lb = np.asarray(lab[:, r0:r1]).reshape(N, -1)[:, a - r0 * W:b - r0 * W]
        oh = label_onehot(lb).astype(np.float64) * alpha
        X = np.concatenate([dd[..., None], oh], axis=2)  # (N, P, 12)
        X = X - mean[rows_idx][None, :, :]
        X = X.reshape(N, -1)
        G += X @ X.T
        if (a // CHUNK) % 8 == 0:
            print(f"  gram: pixels {b}/{NPIX} ({time.time() - t0:.0f}s)", flush=True)

    lam, U = np.linalg.eigh(G)
    order = np.argsort(lam)[::-1]
    lam, U = lam[order], U[:, order]
    lam = np.maximum(lam, 1e-12)
    energy = np.cumsum(lam) / lam.sum()
    r = int(min(np.searchsorted(energy, ENERGY) + 1, R_MAX))
    print("energy at 20/40/80/120 modes:",
          [round(float(energy[k - 1]), 4) for k in [20, 40, 80, 120]], flush=True)
    print(f"chosen rank r = {r} (energy {energy[r - 1]:.4f})", flush=True)

    Ur = U[:, :r]
    sig = np.sqrt(lam[:r])
    basis = np.lib.format.open_memmap(FIELDS / "joint_basis.npy", mode="w+",
                                      dtype=np.float32, shape=(NPIX, NCH, r))
    for a in range(0, NPIX, CHUNK):
        b = min(a + CHUNK, NPIX)
        r0, r1 = a // W, (b - 1) // W + 1
        dd = (np.asarray(dep[:, r0:r1], np.float32).reshape(N, -1)[:, a - r0 * W:b - r0 * W]
              .astype(np.float64) - mu_d) / sigma_d
        lb = np.asarray(lab[:, r0:r1]).reshape(N, -1)[:, a - r0 * W:b - r0 * W]
        oh = label_onehot(lb).astype(np.float64) * alpha
        X = np.concatenate([dd[..., None], oh], axis=2) - mean[a:b][None]
        X = X.reshape(N, -1)
        Vc = (X.T @ Ur / sig).reshape(b - a, NCH, r)
        basis[a:b] = Vc.astype(np.float32)
    basis.flush()
    np.save(FIELDS / "joint_eigs.npy", lam[:R_MAX])
    print(f"written joint_basis.npy {basis.shape} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
