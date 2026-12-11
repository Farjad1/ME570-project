"""U5: frozen full-resolution baseline (SegFormer-B0, ADE20K), NYU val and test.

Scoring (10 classes; labels from data/fields):
  pixel mIoU   : per class IoU over labeled pixels (label != 255), classes present in GT of the split.
                 Predicted 'other' (10) counts as background for every class.
  object score : for each GT instance whose majority label is one of the 10 classes, found-and-labeled
                 if IoU(pred == class, instance mask) >= 0.5.
Thresholds (frozen from val): 90% of the baseline value on both scores.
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
import segformer as S  # noqa: E402

FIELDS = ROOT / "data/fields"
MAT = ROOT / "nyu_depth_v2_labeled.mat"
OUT = ROOT / "data/results/baseline_fullres.csv"
THR = ROOT / "data/results/thresholds.json"
NC = 10


def gt_instances(lab, inst):
    """Return list of (class, mask) for instances whose majority label is one of the 10 classes."""
    out = []
    for k in np.unique(inst):
        if k == 0:
            continue
        m = inst == k
        lv = lab[m]
        lv = lv[(lv < NC)]
        if lv.size == 0:
            continue
        vals, cnt = np.unique(lv, return_counts=True)
        c = int(vals[np.argmax(cnt)])
        out.append((c, m))
    return out


def score_split(split, model, f):
    idx = np.load(FIELDS / f"{split}_nyu_index.npy")
    lab_all = np.load(FIELDS / f"{split}_label.npy", mmap_mode="r")
    inst_all = np.load(FIELDS / f"{split}_inst.npy", mmap_mode="r")
    inter = np.zeros(NC)
    union = np.zeros(NC)
    gt_area = np.zeros(NC)
    n_obj = 0
    n_found = 0
    per_obj = np.zeros(NC)
    per_obj_found = np.zeros(NC)
    t0 = time.time()
    for k, i in enumerate(idx):
        rgb = np.asarray(f["images"][int(i) - 1]).transpose(2, 1, 0).astype(np.uint8)
        pred = S.predict_classes(model, rgb[None])[0].numpy()
        lab = np.asarray(lab_all[k])
        valid = lab != 255
        p, g = pred[valid], lab[valid]
        for c in range(NC):
            pc, gc = p == c, g == c
            inter[c] += np.logical_and(pc, gc).sum()
            union[c] += np.logical_or(pc, gc).sum()
            gt_area[c] += gc.sum()
        inst = np.asarray(inst_all[k])
        for c, m in gt_instances(lab, inst):
            n_obj += 1
            per_obj[c] += 1
            # predicted instances = connected components of the predicted class-c mask
            comp, nc = ndimage.label(pred == c)
            if nc == 0:
                continue
            inter_c = np.bincount(comp[m], minlength=nc + 1)
            area_c = np.bincount(comp.ravel(), minlength=nc + 1)
            union_c = area_c + m.sum() - inter_c
            iou_c = inter_c[1:] / np.maximum(union_c[1:], 1)
            if iou_c.max() >= 0.5:
                n_found += 1
                per_obj_found[c] += 1
        if (k + 1) % 50 == 0:
            print(f"  {split} {k + 1}/{len(idx)} {time.time() - t0:.0f}s", flush=True)
    present = gt_area > 0
    iou_c = inter[present] / np.maximum(union[present], 1)
    return {
        "split": split,
        "frames": len(idx),
        "pixel_miou": float(iou_c.mean()),
        "object_found_labeled": n_found / max(n_obj, 1),
        "n_objects": n_obj,
        "per_class_iou": {S_CLASSES[c]: (float(inter[c] / union[c]) if union[c] else None)
                          for c in range(NC)},
        "per_class_objects": {S_CLASSES[c]: int(per_obj[c]) for c in range(NC)},
    }


S_CLASSES = ["bed", "chair", "table", "sofa", "desk", "cabinet", "door", "window", "pillow", "tv"]


def main():
    torch.set_num_threads(8)
    model = S.load_model()
    results = {}
    with h5py.File(MAT, "r") as f:
        for split in ["val", "test"]:
            results[split] = score_split(split, model, f)
            r = results[split]
            print(f"{split}: pixel mIoU {r['pixel_miou']:.4f}  object found+labeled "
                  f"{r['object_found_labeled']:.4f}  ({r['n_objects']} objects)", flush=True)
    rows = [{"split": s, "frames": results[s]["frames"], "pixel_miou": results[s]["pixel_miou"],
             "object_found_labeled": results[s]["object_found_labeled"],
             "n_objects": results[s]["n_objects"]} for s in ["val", "test"]]
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    thr = {
        "note": "90% of full-resolution SegFormer-B0 baseline on NYU val; frozen before any sensing run",
        "pixel_miou_threshold": 0.9 * results["val"]["pixel_miou"],
        "object_found_labeled_threshold": 0.9 * results["val"]["object_found_labeled"],
        "baseline_val": {k: results["val"][k] for k in ["pixel_miou", "object_found_labeled"]},
    }
    json.dump(thr, open(THR, "w"), indent=2)
    json.dump(results, open(ROOT / "data/results/baseline_fullres_detail.json", "w"), indent=2)
    print("written", OUT, THR)


if __name__ == "__main__":
    main()
