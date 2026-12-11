"""Shared code for the NYU masking experiments: model, cache loading, depth-channel inputs,
inference, and mask AP@0.5 (10 classes)."""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision.models import resnet18
from torchvision.models.detection import MaskRCNN
from torchvision.models.detection.backbone_utils import _resnet_fpn_extractor
from torchvision.ops.misc import FrozenBatchNorm2d

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import depth_channel as dc  # noqa: E402

CACHE = ROOT / "data/cache"
RESNET18 = Path.home() / ".cache/torch/hub/checkpoints/resnet18-f37072fd.pth"
NUM_CLASSES = 10
K_LIST = [1, 2, 4]
N_LIST = [1, 3, 10]
METHODS = ["qr", "random"]


def build_model(in_ch, trainable_layers=3):
    body = resnet18(weights=None, norm_layer=FrozenBatchNorm2d)
    body.load_state_dict(torch.load(RESNET18, map_location="cpu"))
    if in_ch == 5:
        old = body.conv1
        new = nn.Conv2d(5, 64, kernel_size=7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            new.weight.zero_()
            new.weight[:, :3] = old.weight
        body.conv1 = new
    backbone = _resnet_fpn_extractor(body, trainable_layers=trainable_layers)
    # The extractor freezes conv1 when trainable_layers < 5; that froze the depth-channel weights
    # (zero-initialized) at zero in the first run. Keep conv1 trainable for both models.
    for p in backbone.body.conv1.parameters():
        p.requires_grad_(True)
    mean = [0.485, 0.456, 0.406] + ([dc.FILL, 0.5] if in_ch == 5 else [])
    std = [0.229, 0.224, 0.225] + ([1.5, 0.5] if in_ch == 5 else [])
    return MaskRCNN(backbone, num_classes=NUM_CLASSES + 1, min_size=dc.LOW_H,
                    max_size=dc.LOW_W, image_mean=mean, image_std=std)


class Cache:
    def __init__(self, split):
        z = np.load(CACHE / f"{split}.npz")
        self.rgb = z["rgb"]
        self.inst = z["inst"]
        self.cls = z["cls"]
        self.off = np.concatenate([[0], np.cumsum(z["cls_counts"])])
        self.r0, self.c0, self.pts = z["win_r0"], z["win_c0"], z["win_pts"]
        self.n = len(self.rgb)

    def classes(self, i):
        return self.cls[self.off[i]:self.off[i + 1]]


class Basis:
    def __init__(self):
        z = np.load(CACHE / "basis_s035.npz")
        self.mu, self.V, self.seq = z["mu"], z["V"], list(z["seq"])


def frame_tensor(cache, i, in_ch, basis, K=None, N=None, method=None, rng=None):
    rgb = torch.from_numpy(cache.rgb[i]).permute(2, 0, 1).float() / 255.0
    if in_ch == 3:
        return rgb
    D, O = dc.compose_channels(cache.pts[i], cache.r0[i], cache.c0[i], K, N, method,
                               basis.mu, basis.V, basis.seq, rng)
    return torch.cat([rgb, torch.from_numpy(D)[None], torch.from_numpy(O)[None]], 0)


def targets(cache, i, flip=False):
    inst = cache.inst[i]
    cls = cache.classes(i)
    W = dc.LOW_W
    boxes, labels, masks = [], [], []
    for k in range(1, len(cls) + 1):
        m = inst == k
        if not m.any():
            continue
        vs, us = np.nonzero(m)
        boxes.append([us.min(), vs.min(), us.max() + 1, vs.max() + 1])
        labels.append(int(cls[k - 1]) + 1)
        masks.append(m)
    if masks:
        boxes = torch.tensor(boxes, dtype=torch.float32)
        masks = torch.from_numpy(np.stack(masks)).to(torch.uint8)
    else:
        boxes = torch.zeros((0, 4), dtype=torch.float32)
        masks = torch.zeros((0, dc.LOW_H, W), dtype=torch.uint8)
    labels = torch.tensor(labels, dtype=torch.int64)
    if flip:
        masks = masks.flip(-1)
        if len(boxes):
            x1 = W - boxes[:, 2]
            x2 = W - boxes[:, 0]
            boxes = torch.stack([x1, boxes[:, 1], x2, boxes[:, 3]], 1)
    return {"boxes": boxes, "labels": labels, "masks": masks}


@torch.no_grad()
def predict(model, cache, in_ch, basis, dev, K=None, N=None, method=None, seed=0, idxs=None):
    """Returns per-frame dict(boxes, scores, labels (0..9), masks (n,H,W) bool)."""
    model.eval()
    rng = np.random.default_rng(seed)
    out = []
    idxs = range(cache.n) if idxs is None else idxs
    for i in idxs:
        x = frame_tensor(cache, i, in_ch, basis, K, N, method, rng).to(dev)
        r = model([x])[0]
        out.append({
            "boxes": r["boxes"].cpu().numpy(),
            "scores": r["scores"].cpu().numpy(),
            "labels": r["labels"].cpu().numpy() - 1,
            "masks": (r["masks"][:, 0] > 0.5).cpu().numpy(),
        })
    return out


def gt_for(cache, i):
    inst = cache.inst[i]
    cls = cache.classes(i)
    masks, labels = [], []
    for k in range(1, len(cls) + 1):
        m = inst == k
        if m.any():
            masks.append(m)
            labels.append(int(cls[k - 1]))
    return np.stack(masks) if masks else np.zeros((0,) + inst.shape, bool), np.array(labels, int)


def match_frame(pred, gt_masks, gt_labels, thr=0.5):
    """Per-prediction TP flags against GT of the same class (greedy by score, IoU >= thr).
    Returns list of (class, score, tp, matched_gt_index or -1, iou)."""
    res = []
    order = np.argsort(-pred["scores"])
    used = set()
    if len(pred["labels"]) and len(gt_labels):
        P = pred["masks"].reshape(len(pred["labels"]), -1).astype(np.float32)
        G = gt_masks.reshape(len(gt_labels), -1).astype(np.float32)
        inter = P @ G.T
        union = P.sum(1)[:, None] + G.sum(1)[None, :] - inter
        iou = inter / np.maximum(union, 1e-6)
    else:
        iou = np.zeros((len(pred["labels"]), len(gt_labels)))
    for p in order:
        c = int(pred["labels"][p])
        best, bj = -1.0, -1
        for g in range(len(gt_labels)):
            if gt_labels[g] != c or g in used:
                continue
            if iou[p, g] > best:
                best, bj = iou[p, g], g
        if bj >= 0 and best >= thr:
            used.add(bj)
            res.append((c, float(pred["scores"][p]), True, bj, float(best)))
        else:
            res.append((c, float(pred["scores"][p]), False, -1, float(max(best, 0.0))))
    return res


def ap50(per_frame_matches, n_gt_per_class):
    """VOC all-point AP per class from (class, score, tp) lists; mean over classes with GT."""
    aps = {}
    for c in range(NUM_CLASSES):
        if n_gt_per_class[c] == 0:
            continue
        items = [(s, tp) for fr in per_frame_matches for (cc, s, tp, _, _) in fr if cc == c]
        if not items:
            aps[c] = 0.0
            continue
        items.sort(key=lambda t: -t[0])
        tp = np.cumsum([1.0 if t[1] else 0.0 for t in items])
        fp = np.cumsum([0.0 if t[1] else 1.0 for t in items])
        rec = tp / n_gt_per_class[c]
        prec = tp / np.maximum(tp + fp, 1e-9)
        mrec = np.concatenate([[0.0], rec, [1.0]])
        mpre = np.concatenate([[0.0], prec, [0.0]])
        for k in range(len(mpre) - 2, -1, -1):
            mpre[k] = max(mpre[k], mpre[k + 1])
        idx = np.where(mrec[1:] != mrec[:-1])[0]
        aps[c] = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return float(np.mean(list(aps.values()))) if aps else float("nan"), aps
