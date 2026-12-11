"""Identification on masked object crops: frozen ImageNet ResNet-18 features + linear head (10 classes)."""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision.models import resnet18

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import masking as M  # noqa: E402

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_backbone():
    m = resnet18(weights=None)
    m.load_state_dict(torch.load(M.RESNET18, map_location="cpu"))
    m.fc = nn.Identity()
    m.eval()
    return m


def masked_crop(rgb, mask, size=112, margin=4):
    if not mask.any():
        return None
    H, W = mask.shape
    vs, us = np.nonzero(mask)
    r0, r1 = max(vs.min() - margin, 0), min(vs.max() + margin + 1, H)
    c0, c1 = max(us.min() - margin, 0), min(us.max() + margin + 1, W)
    crop = rgb[r0:r1, c0:c1].copy()
    crop[~mask[r0:r1, c0:c1]] = 0
    return np.asarray(Image.fromarray(crop).resize((size, size), Image.BILINEAR))


@torch.no_grad()
def features(backbone, crops):
    if not crops:
        return np.zeros((0, 512), np.float32)
    X = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).float() / 255.0
    X = (X - MEAN) / STD
    out = [backbone(X[b:b + 64]) for b in range(0, len(X), 64)]
    return torch.cat(out).numpy()


def gt_crops(cache, backbone_idxs=None):
    crops, labels = [], []
    idxs = range(cache.n) if backbone_idxs is None else backbone_idxs
    for i in idxs:
        gm, gl = M.gt_for(cache, i)
        for m, c in zip(gm, gl):
            cr = masked_crop(cache.rgb[i], m)
            if cr is not None:
                crops.append(cr)
                labels.append(c)
    return crops, np.array(labels, int)


def train_head(F, y, epochs=400, lr=1e-2, wd=1e-3, seed=0):
    torch.manual_seed(seed)
    mu, sd = F.mean(0), F.std(0) + 1e-6
    X = torch.from_numpy((F - mu) / sd).float()
    Y = torch.from_numpy(y).long()
    lin = nn.Linear(X.shape[1], M.NUM_CLASSES)
    opt = torch.optim.Adam(lin.parameters(), lr=lr, weight_decay=wd)
    for _ in range(epochs):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(lin(X), Y)
        loss.backward()
        opt.step()
    return {"lin": lin, "mu": mu, "sd": sd}


@torch.no_grad()
def predict_head(head, F):
    if len(F) == 0:
        return np.zeros(0, int), np.zeros((0, M.NUM_CLASSES))
    X = torch.from_numpy((F - head["mu"]) / head["sd"]).float()
    p = torch.softmax(head["lin"](X), 1).numpy()
    return p.argmax(1), p
