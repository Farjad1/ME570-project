"""Baseline: DFormer-Base (NYUv2-trained, RGB-D), official NYUv2 split (654 test images).

Reproduction follows the DFormer repo (eval path with --no-mst, no sliding, no flip):
  rgb   : cv2 BGR, /255, normalized with ImageNet mean/std (as in the repo's loader)
  depth : 8-bit grayscale PNG, /255, normalized with mean 0.48 std 0.28, replicated to 3 channels
  label : NYU-40 PNG, value - 1, unlabeled (0) -> 255 (ignored)
  metric: 40-class mIoU over classes with nonzero union (nanmean), pixel accuracy

Also reports the 10-class subset (bed, chair, table, sofa, desk, cabinet, door, window, pillow, tv)
on the same frames, and object-level found-and-labeled:
  an instance (from the .mat instance map, index k) is found-and-labeled if a connected component
  of the predicted class-c mask overlaps it with IoU >= 0.5. Instance class = majority NYU-40 label.
"""

import json
import sys
import time
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
import torch.nn as nn
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "data/external/DFormer-main"
SHIMS = ROOT / "data/external/shims"
DATA = ROOT / "data/raw/dformer_nyu/NYUDepthv2"
CKPT = ROOT / "data/models/dformer/NYUv2_DFormer_Base.pth"
MAT = ROOT / "nyu_depth_v2_labeled.mat"
OUT = ROOT / "data/results/dformer_baseline.json"

# NYU-40 ids (1-based, as stored in the PNG labels) for our 10 classes, verified by co-occurrence
OURS = ["bed", "chair", "table", "sofa", "desk", "cabinet", "door", "window", "pillow", "tv"]
NYU40_ID = {"bed": 4, "chair": 5, "table": 7, "sofa": 6, "desk": 14, "cabinet": 3,
            "door": 8, "window": 9, "pillow": 18, "tv": 25}
NC40 = 40
NC10 = 10
OTHER = 10
MEAN_RGB = np.array([0.485, 0.456, 0.406])
STD_RGB = np.array([0.229, 0.224, 0.225])


def load_model(device):
    sys.path.insert(0, str(EXT))
    sys.path.insert(0, str(SHIMS))
    import os
    os.chdir(EXT)  # the repo config creates log folders relative to cwd
    from local_configs.NYUDepthv2.DFormer_Base import config
    from models.builder import EncoderDecoder
    import models.decoders.ham_head as ham
    # HAM decoder hard-codes .cuda() for its random NMF bases; run the same code on CPU
    _orig_bases = ham.NMF2D._build_bases
    ham.NMF2D._build_bases = lambda self, B, S, D, R, cuda=False: _orig_bases(self, B, S, D, R, cuda=False)
    torch.manual_seed(config.seed)  # NMF bases are random at inference; fix the seed for repeatability
    m = EncoderDecoder(cfg=config, criterion=None, norm_layer=nn.BatchNorm2d)
    sd = torch.load(CKPT, map_location="cpu")["model"]
    r = m.load_state_dict(sd, strict=False)
    assert len(r.missing_keys) == 0, r.missing_keys
    m.to(device).eval()
    return m


def read_list(name):
    rows = [l.strip().split("\t") for l in open(DATA / name) if l.strip()]
    return [int(Path(r[0]).stem) for r in rows]


def prep(rgb_bgr, depth_gray):
    rgb = (rgb_bgr.astype(np.float64) / 255.0 - MEAN_RGB) / STD_RGB
    d = (depth_gray.astype(np.float64) / 255.0 - 0.48) / 0.28
    d3 = np.repeat(d[:, :, None], 3, axis=2)
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1))).float()[None]
    return t(rgb), t(d3)


def to10(pred40):
    lut = np.full(NC40 + 1, OTHER, dtype=np.int64)  # index by id 1..40; 0 unused
    for c, name in enumerate(OURS):
        lut[NYU40_ID[name]] = c
    return lut[pred40 + 1]  # pred40 is 0-based class index


def instance_objects(inst, lab40):
    """Return list of (class 0..9, mask) for instances whose majority label is one of the 10 classes."""
    lut = np.full(NC40 + 1, -1, dtype=np.int64)
    for c, name in enumerate(OURS):
        lut[NYU40_ID[name]] = c
    out = []
    for k in np.unique(inst):
        if k == 0:
            continue
        m = inst == k
        lv = lab40[m]
        lv = lv[(lv > 0) & (lv <= NC40)]
        if lv.size == 0:
            continue
        vals, cnt = np.unique(lv, return_counts=True)
        c = lut[vals[np.argmax(cnt)]]
        if c >= 0:
            out.append((int(c), m))
    return out


def main():
    torch.set_num_threads(12)
    device = torch.device("cpu")
    model = load_model(device)
    ids = read_list("test.txt")
    print(f"test frames {len(ids)}", flush=True)

    conf40 = np.zeros((NC40, NC40), np.int64)
    conf10 = np.zeros((NC10 + 1, NC10 + 1), np.int64)  # rows GT 0..9, col pred 0..10
    n_obj = 0
    n_found = 0
    per_obj = np.zeros(NC10, int)
    per_found = np.zeros(NC10, int)
    f = h5py.File(MAT, "r")
    t0 = time.time()
    with torch.no_grad():
        for n, k in enumerate(ids):
            bgr = cv2.imread(str(DATA / f"RGB/{k}.jpg"), cv2.IMREAD_COLOR)
            dep = cv2.imread(str(DATA / f"Depth/{k}.png"), cv2.IMREAD_GRAYSCALE)
            raw = cv2.imread(str(DATA / f"Label/{k}.png"), cv2.IMREAD_GRAYSCALE).astype(np.int64)
            x_rgb, x_d = prep(bgr, dep)
            logits = model(x_rgb, x_d)
            pred40 = logits.argmax(1)[0].numpy()  # 0..39
            gt40 = raw - 1  # -1 for unlabeled
            valid = gt40 >= 0
            conf40 += np.bincount(gt40[valid] * NC40 + pred40[valid],
                                  minlength=NC40 * NC40).reshape(NC40, NC40)

            pred10 = to10(pred40)
            gt10 = np.full(gt40.shape, -1, np.int64)
            lut = np.full(NC40 + 1, -1, dtype=np.int64)
            for c, name in enumerate(OURS):
                lut[NYU40_ID[name]] = c
            gt10[valid] = lut[np.clip(raw[valid], 0, NC40)]
            gt10[valid & (gt10 < 0)] = OTHER
            v10 = valid
            conf10 += np.bincount(gt10[v10] * (NC10 + 1) + pred10[v10],
                                  minlength=(NC10 + 1) ** 2).reshape(NC10 + 1, NC10 + 1)

            inst = np.asarray(f["instances"][k]).T
            for c, m in instance_objects(inst, raw):
                n_obj += 1
                per_obj[c] += 1
                comp, nc = ndimage.label(pred10 == c)
                if nc == 0:
                    continue
                inter = np.bincount(comp[m], minlength=nc + 1)
                area = np.bincount(comp.ravel(), minlength=nc + 1)
                iou = inter[1:] / np.maximum(area[1:] + m.sum() - inter[1:], 1)
                if iou.max() >= 0.5:
                    n_found += 1
                    per_found[c] += 1
            if (n + 1) % 50 == 0:
                print(f"  {n + 1}/{len(ids)} {time.time() - t0:.0f}s", flush=True)

    # 40-class official metric
    iou40 = np.diag(conf40) / (conf40.sum(0) + conf40.sum(1) - np.diag(conf40)).astype(float)
    miou40 = float(np.nanmean(iou40))
    pacc40 = float(np.diag(conf40).sum() / conf40.sum())

    # 10-class metric (GT 0..9; prediction 10 = other counts as background)
    c10 = conf10[:NC10, :NC10]
    tp = np.diag(c10)
    fp = conf10[:, :NC10].sum(0) - tp
    fn = conf10[:NC10, :].sum(1) - tp
    iou10 = tp / np.maximum(tp + fp + fn, 1)
    present = conf10[:NC10, :].sum(1) > 0
    miou10 = float(iou10[present].mean())
    pacc10 = float(tp.sum() / conf10[:NC10, :].sum())

    res = {
        "model": "DFormer-Base (NYUv2 checkpoint, official repo)",
        "split": "official NYUv2 test, 654 frames",
        "protocol": "single-scale, no flip, full 480x640 input",
        "miou_40": miou40,
        "pixel_acc_40": pacc40,
        "miou_10": miou10,
        "pixel_acc_10": pacc10,
        "per_class_iou_10": {OURS[c]: float(iou10[c]) for c in range(NC10)},
        "object_found_labeled": n_found / max(n_obj, 1),
        "n_objects": n_obj,
        "per_class_objects": {OURS[c]: int(per_obj[c]) for c in range(NC10)},
        "per_class_found": {OURS[c]: int(per_found[c]) for c in range(NC10)},
    }
    json.dump(res, open(OUT, "w"), indent=2)
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, dict)}, indent=2))
    print("per-class IoU (10):", {k: round(v, 3) for k, v in res["per_class_iou_10"].items()})


if __name__ == "__main__":
    main()
