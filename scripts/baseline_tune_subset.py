"""Official-depth DFormer baseline on the first N tune frames (for comparison with reduced-frame runs)."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import dformer_eval as D  # noqa: E402
import h5py  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 30
OUT = ROOT / f"data/results/baseline_tune_first{N}.json"


def main():
    torch.set_num_threads(4)
    model = D.load_model(torch.device("cpu"))
    ids = [int(x) for x in open(ROOT / "data/manifests/dformer_tune_ids.txt").read().split()][:N]
    f = h5py.File(D.MAT, "r")
    lut = np.full(D.NC40 + 1, -1, dtype=np.int64)
    for c, name in enumerate(D.OURS):
        lut[D.NYU40_ID[name]] = c
    conf = np.zeros((D.NC10 + 1, D.NC10 + 1), np.int64)
    n_obj = n_found = 0
    with torch.no_grad():
        for k in ids:
            bgr = D.cv2.imread(str(D.DATA / f"RGB/{k}.jpg"), D.cv2.IMREAD_COLOR)
            dep = D.cv2.imread(str(D.DATA / f"Depth/{k}.png"), D.cv2.IMREAD_GRAYSCALE)
            raw = D.cv2.imread(str(D.DATA / f"Label/{k}.png"), D.cv2.IMREAD_GRAYSCALE).astype(np.int64)
            x_rgb, x_d = D.prep(bgr, dep)
            pred10 = D.to10(model(x_rgb, x_d).argmax(1)[0].numpy())
            valid = raw > 0
            gt10 = np.full(raw.shape, -1, np.int64)
            gt10[valid] = lut[np.clip(raw[valid], 0, D.NC40)]
            gt10[valid & (gt10 < 0)] = D.OTHER
            conf += np.bincount(gt10[valid] * (D.NC10 + 1) + pred10[valid],
                                minlength=(D.NC10 + 1) ** 2).reshape(D.NC10 + 1, D.NC10 + 1)
            for c, m in D.instance_objects(np.asarray(f["instances"][k]).T, raw):
                n_obj += 1
                comp, nc = ndimage.label(pred10 == c)
                if nc == 0:
                    continue
                inter = np.bincount(comp[m], minlength=nc + 1)
                area = np.bincount(comp.ravel(), minlength=nc + 1)
                if (inter[1:] / np.maximum(area[1:] + m.sum() - inter[1:], 1)).max() >= 0.5:
                    n_found += 1
    c10 = conf[:D.NC10, :D.NC10]
    tp = np.diag(c10)
    fp = conf[:, :D.NC10].sum(0) - tp
    fn = conf[:D.NC10, :].sum(1) - tp
    iou = tp / np.maximum(tp + fp + fn, 1)
    present = conf[:D.NC10, :].sum(1) > 0
    res = {"frames": N, "miou_10": float(iou[present].mean()),
           "object_found_labeled": n_found / max(n_obj, 1), "n_objects": n_obj}
    json.dump(res, open(OUT, "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
