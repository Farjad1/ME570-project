"""Evaluate the NYU masking + identification pipeline on the NYU test split.

Configurations:
  RGB-only masking (low-resolution image, no glimpses)
  RGB + depth channel: K in {1,2,4} glimpses x N in {1,3,10} shots x method in {qr, random}
    shots per frame = K * N

Metrics per configuration:
  mask_ap50        : class-aware mask AP@0.5 from the masking model's own labels (10 classes)
  found_rate       : fraction of GT objects matched by a predicted mask (class-agnostic, IoU >= 0.5)
  id_acc_found     : identification accuracy on found objects (linear head on masked crops)
  found_identified : fraction of GT objects that are found AND correctly identified
Reference: identification accuracy on GT masks (identity-stage upper bound).
"""

import csv
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import masking as M  # noqa: E402
import identify as I  # noqa: E402

OUT = ROOT / "data/results/masking_pipeline.csv"
MODELS = ROOT / "data/models"


def iou_matrix(P, G):
    if len(P) == 0 or len(G) == 0:
        return np.zeros((len(P), len(G)))
    Pf = P.reshape(len(P), -1).astype(np.float32)
    Gf = G.reshape(len(G), -1).astype(np.float32)
    inter = Pf @ Gf.T
    union = Pf.sum(1)[:, None] + Gf.sum(1)[None, :] - inter
    return inter / np.maximum(union, 1e-6)


def match_agnostic(pred, gt_masks, thr=0.5):
    """Greedy class-agnostic matching by score. Returns list of (pred_index, gt_index)."""
    order = np.argsort(-pred["scores"])
    iou = iou_matrix(pred["masks"], gt_masks)
    used, out = set(), []
    for p in order:
        if iou.shape[1] == 0:
            break
        cand = [(iou[p, g], g) for g in range(iou.shape[1]) if g not in used]
        if not cand:
            break
        best, g = max(cand)
        if best >= thr:
            used.add(g)
            out.append((int(p), int(g)))
    return out


def run_config(model, in_ch, test, basis, dev, backbone, head, K=None, N=None, method=None):
    preds = M.predict(model, test, in_ch, basis, dev, K=K, N=N, method=method, seed=7)
    n_gt = np.zeros(M.NUM_CLASSES, int)
    class_matches = []
    n_objects = 0
    found = 0
    correct = 0
    crops, gt_labels, pred_masks_keep = [], [], []
    for i, p in enumerate(preds):
        gm, gl = M.gt_for(test, i)
        for c in gl:
            n_gt[c] += 1
        n_objects += len(gl)
        class_matches.append(M.match_frame(p, gm, gl))
        for pi, gi in match_agnostic(p, gm):
            cr = I.masked_crop(test.rgb[i], p["masks"][pi])
            if cr is None:
                continue
            crops.append(cr)
            gt_labels.append(int(gl[gi]))
            found += 1
    lab, _ = I.predict_head(head, I.features(backbone, crops))
    correct = int(np.sum(lab == np.array(gt_labels))) if gt_labels else 0
    mAP, _ = M.ap50(class_matches, n_gt)
    return {
        "mask_ap50": mAP,
        "found_rate": found / n_objects,
        "id_acc_found": correct / found if found else float("nan"),
        "found_identified": correct / n_objects,
        "n_gt": n_objects,
    }


def main():
    torch.set_num_threads(12)
    dev = torch.device("cpu")
    train_c, test = M.Cache("train"), M.Cache("test")
    basis = M.Basis()
    backbone = I.load_backbone()

    print("identity head: train GT crops")
    crops, y = I.gt_crops(train_c)
    F_tr = I.features(backbone, crops)
    head = I.train_head(F_tr, y)
    tr_acc = float(np.mean(I.predict_head(head, F_tr)[0] == y))
    print(f"  train crops {len(y)}  train acc {tr_acc:.3f}")

    tc, ty = I.gt_crops(test)
    t_acc = float(np.mean(I.predict_head(head, I.features(backbone, tc))[0] == ty))
    print(f"  identity on GT masks, NYU test: acc {t_acc:.3f} over {len(ty)} objects")

    rows = []
    rgb = M.build_model(3)
    rgb.load_state_dict(torch.load(MODELS / "maskrcnn_rgb.pt", map_location="cpu"))
    rgb.to(dev)
    r = run_config(rgb, 3, test, basis, dev, backbone, head)
    rows.append({"masking": "rgb_only", "K": 0, "N": 0, "method": "none",
                 "shots_per_frame": 0, **r})
    print("rgb_only", {k: round(v, 3) for k, v in r.items()}, flush=True)

    dep = M.build_model(5)
    dep.load_state_dict(torch.load(MODELS / "maskrcnn_depth.pt", map_location="cpu"))
    dep.to(dev)
    for K in M.K_LIST:
        for N in M.N_LIST:
            for method in M.METHODS:
                r = run_config(dep, 5, test, basis, dev, backbone, head, K, N, method)
                rows.append({"masking": "rgb_depth", "K": K, "N": N, "method": method,
                             "shots_per_frame": K * N, **r})
                print(f"depth K={K} N={N} {method}",
                      {k: round(v, 3) for k, v in r.items() if k != 'n_gt'}, flush=True)

    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("written", OUT)
    print(f"reference: identity on GT masks = {t_acc:.3f}")


if __name__ == "__main__":
    main()
