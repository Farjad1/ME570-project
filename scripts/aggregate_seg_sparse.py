"""Aggregate sparse-depth segmentation (doc section 4.5) on the report split (554 frames).

Reads data/results/seg_sparse/seg_chunk*of4.npz (depth_on, random600, qr150, sem_mix150) and computes
depth_off from the stored predictions (data/results/depthoff/pred40_test.npy) on the same frames.
Metrics: 10-class pixel mIoU (present classes), object found-and-labeled (IoU >= 0.5), depth RMSE (m).
Frozen thresholds (thresholds_dformer.json): mIoU10 >= 0.5128, object >= 0.1297.
Also reports 90% of the report-split depth-on baseline for reference.
Note: the 40-class mIoU was not computed in this run (see doc 4.5).
"""
import json
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import dformer_eval as D  # noqa: E402

SEG = ROOT / "data/results/seg_sparse"
REPORT = ROOT / "data/manifests/dformer_report_ids.txt"
CONFIGS = ["depth_on", "random600", "qr150", "sem_mix150"]
THR = json.load(open(ROOT / "data/results/thresholds_dformer.json"))["thresholds"]


def miou10(conf):
    c10 = conf[:D.NC10, :D.NC10]
    tp = np.diag(c10)
    fp = conf[:, :D.NC10].sum(0) - tp
    fn = conf[:D.NC10, :].sum(1) - tp
    iou = tp / np.maximum(tp + fp + fn, 1)
    present = conf[:D.NC10, :].sum(1) > 0
    return float(iou[present].mean())


def depth_off():
    pred_all = np.load(ROOT / "data/results/depthoff/pred40_test.npy", mmap_mode="r")
    pred_ids = [int(x) for x in np.load(ROOT / "data/results/depthoff/ids_test.npy")]
    report = [int(x) for x in open(REPORT).read().split()]
    pos_of = {k: i for i, k in enumerate(pred_ids)}
    f = h5py.File(D.MAT, "r")
    conf = np.zeros((D.NC10 + 1, D.NC10 + 1), np.int64)
    n_obj = n_found = 0
    lut = np.full(D.NC40 + 1, -1, dtype=np.int64)
    for c, name in enumerate(D.OURS):
        lut[D.NYU40_ID[name]] = c
    for k in report:
        raw = cv2.imread(str(D.DATA / f"Label/{k}.png"), cv2.IMREAD_GRAYSCALE).astype(np.int64)
        valid = raw > 0
        gt10 = np.full(raw.shape, -1, np.int64)
        gt10[valid] = lut[np.clip(raw[valid], 0, D.NC40)]
        gt10[valid & (gt10 < 0)] = D.OTHER
        pred10 = D.to10(np.asarray(pred_all[pos_of[k]]).astype(np.int64))
        conf += np.bincount(gt10[valid] * (D.NC10 + 1) + pred10[valid],
                            minlength=(D.NC10 + 1) ** 2).reshape(D.NC10 + 1, D.NC10 + 1)
        for c, m in D.instance_objects(np.asarray(f["instances"][k]).T, raw):
            n_obj += 1
            comp, nc = ndimage.label(pred10 == c)
            if nc == 0:
                continue
            inter = np.bincount(comp[m], minlength=nc + 1)
            area = np.bincount(comp.ravel(), minlength=nc + 1)
            iou = inter[1:] / np.maximum(area[1:] + m.sum() - inter[1:], 1)
            if iou.max() >= 0.5:
                n_found += 1
    return conf, n_found / max(n_obj, 1), n_obj


def main():
    parts = [np.load(SEG / f"seg_chunk{c}of4.npz") for c in range(4)]
    res = {}
    for cfg in CONFIGS:
        conf = sum(p[f"conf_{cfg}"] for p in parts)
        n_obj = sum(int(p[f"nobj_{cfg}"]) for p in parts)
        n_found = sum(int(p[f"nfound_{cfg}"]) for p in parts)
        rm = np.concatenate([p[f"rmse_{cfg}"] for p in parts])
        res[cfg] = {"miou10": miou10(conf), "object_found_labeled": n_found / max(n_obj, 1),
                    "n_objects": n_obj, "depth_rmse_m_mean": None if np.isnan(rm).all() else float(np.nanmean(rm)),
                    "n_frames": int(sum(len(p["ids"]) for p in parts))}
    conf_off, obj_off, n_obj_off = depth_off()
    res["depth_off"] = {"miou10": miou10(conf_off), "object_found_labeled": obj_off,
                        "n_objects": n_obj_off, "depth_rmse_m_mean": None, "n_frames": 554}
    on = res["depth_on"]["miou10"]
    res["thresholds_frozen"] = THR
    res["depth_on_90pct_report"] = 0.9 * on
    for cfg in CONFIGS + ["depth_off"]:
        r = res[cfg]
        r["pass_miou10"] = bool(r["miou10"] >= THR["miou_10"])
        r["pass_object"] = bool(r["object_found_labeled"] >= THR["object_found_labeled"])
        print(f"{cfg:11s} mIoU10 {r['miou10']:.4f}  object {r['object_found_labeled']:.4f} "
              f"(n={r['n_objects']})  rmse {r['depth_rmse_m_mean'] if r['depth_rmse_m_mean'] is None else round(r['depth_rmse_m_mean'], 3)}  "
              f"pass mIoU10={r['pass_miou10']} object={r['pass_object']}", flush=True)
    json.dump(res, open(SEG / "summary_report554.json", "w"), indent=2)
    print("written", SEG / "summary_report554.json")


if __name__ == "__main__":
    main()
