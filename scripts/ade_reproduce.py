"""Reproduce SegFormer-B0 ADE20K val mIoU (MMSeg test protocol, single scale).

Protocol: resize short side to 512 keeping aspect ratio (long side capped at 2048), predict,
upsample logits to the original image size, argmax. Labels: ADE annotation PNG, 0 = unlabeled
(ignored), 1..150 -> 0..149. mIoU = mean over classes present in the labels of
sum(intersection) / sum(union) accumulated over the dataset.

Published: SegFormer-B0 (MiT-B0), ADE20K, 512x512, 160k: 37.4 mIoU.
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import segformer as S  # noqa: E402

VAL = ROOT / "data/raw/ade20k/ADEChallengeData2016"
OUT = ROOT / "data/results/ade20k_reproduction.txt"
N_CLS = 150


def resize_short(img, short=512, max_long=2048):
    w, h = img.size
    scale = short / min(w, h)
    if max(w, h) * scale > max_long:
        scale = max_long / max(w, h)
    return img.resize((int(round(w * scale)), int(round(h * scale))), Image.BILINEAR)


@torch.no_grad()
def predict_full(model, img):
    W0, H0 = img.size
    small = resize_short(img)
    x = S.prepare(np.asarray(small)[None])
    logits = model(x)  # (1,150,h,w) at resized resolution
    logits = F.interpolate(logits, size=(H0, W0), mode="bilinear", align_corners=False)
    return logits.argmax(1)[0].numpy()


def main():
    torch.set_num_threads(8)
    model = S.load_model()
    names = sorted(p.name for p in (VAL / "images/validation").glob("*.jpg"))
    inter = np.zeros(N_CLS)
    union = np.zeros(N_CLS)
    label_area = np.zeros(N_CLS)
    t0 = time.time()
    for k, n in enumerate(names):
        img = Image.open(VAL / "images/validation" / n).convert("RGB")
        gt = np.asarray(Image.open(VAL / "annotations/validation" / n.replace(".jpg", ".png")))
        gt = gt.astype(np.int64) - 1  # 0 (unlabeled) -> -1
        valid = gt >= 0
        pred = predict_full(model, img)
        p, g = pred[valid], gt[valid]
        pi = np.bincount(p[p == g], minlength=N_CLS)
        pa = np.bincount(p, minlength=N_CLS)
        ga = np.bincount(g, minlength=N_CLS)
        inter += pi
        union += pa + ga - pi
        label_area += ga
        if (k + 1) % 200 == 0:
            print(f"{k + 1}/{len(names)} {time.time() - t0:.0f}s", flush=True)
    present = label_area > 0
    iou = inter[present] / np.maximum(union[present], 1)
    miou = float(iou.mean())
    acc = float(inter.sum() / label_area.sum())
    msg = (f"SegFormer-B0 ADE20K val ({len(names)} images): mIoU {miou * 100:.2f} "
           f"(published 37.4), pixel acc {acc * 100:.2f}, classes {int(present.sum())}")
    print(msg)
    OUT.write_text(msg + "\n")


if __name__ == "__main__":
    main()
