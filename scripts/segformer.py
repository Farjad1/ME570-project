"""SegFormer-B0 (MiT-B0 encoder + all-MLP decoder) in torch, with OpenMMLab (MMSeg) parameter names.

Weights: segformer_mit-b0_512x512_160k_ade20k (OpenMMLab model zoo). Loads with strict key matching.
Input normalization: ImageNet mean/std on the 0..255 scale (MMSeg defaults).
"""

import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import label_maps as lm  # noqa: E402

WEIGHTS = ROOT / "data/models/segformer_b0_ade.pth"
ADE_CLASSES = json.load(open(ROOT / "data/manifests/ade150_classes.json"))
MEAN = torch.tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1)
STD = torch.tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1)

DIMS = [32, 64, 160, 256]
HEADS = [1, 2, 5, 8]
DEPTHS = [2, 2, 2, 2]
SR = [8, 4, 2, 1]
MLP = 4
PATCH = [(7, 4, 3), (3, 2, 1), (3, 2, 1), (3, 2, 1)]  # kernel, stride, padding


class Embed(nn.Module):
    def __init__(self, cin, cout, k, s, p):
        super().__init__()
        self.projection = nn.Conv2d(cin, cout, k, s, p)
        self.norm = nn.LayerNorm(cout)

    def forward(self, x):
        x = self.projection(x)
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        return self.norm(x), H, W


class Attn(nn.Module):
    def __init__(self, dim, heads, sr):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.sr_ratio = sr
        if sr > 1:
            self.sr = nn.Conv2d(dim, dim, sr, sr)
            self.norm = nn.LayerNorm(dim)

    def forward(self, x, H, W):
        if self.sr_ratio > 1:
            B, N, C = x.shape
            kv = x.transpose(1, 2).reshape(B, C, H, W)
            kv = self.sr(kv).reshape(B, C, -1).transpose(1, 2)
            kv = self.norm(kv)
        else:
            kv = x
        out, _ = self.attn(x, kv, kv, need_weights=False)
        return out


class FFN(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(dim, hidden, 1),
            nn.Conv2d(hidden, hidden, 3, 1, 1, groups=hidden),
            nn.GELU(),
            nn.Dropout(0.0),
            nn.Conv2d(hidden, dim, 1),
        )

    def forward(self, x, H, W):
        B, N, C = x.shape
        x = x.transpose(1, 2).reshape(B, C, H, W)
        x = self.layers(x)
        return x.flatten(2).transpose(1, 2)


class Block(nn.Module):
    def __init__(self, dim, heads, sr):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attn(dim, heads, sr)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = FFN(dim, dim * MLP)

    def forward(self, x, H, W):
        x = x + self.attn(self.norm1(x), H, W)
        x = x + self.ffn(self.norm2(x), H, W)
        return x


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList()
        cin = 3
        for s in range(4):
            k, st, p = PATCH[s]
            embed = Embed(cin, DIMS[s], k, st, p)
            blocks = nn.ModuleList([Block(DIMS[s], HEADS[s], SR[s]) for _ in range(DEPTHS[s])])
            norm = nn.LayerNorm(DIMS[s])
            self.layers.append(nn.ModuleList([embed, blocks, norm]))
            cin = DIMS[s]

    def forward(self, x):
        feats = []
        for embed, blocks, norm in self.layers:
            x, H, W = embed(x)
            for blk in blocks:
                x = blk(x, H, W)
            x = norm(x)
            B, N, C = x.shape
            x = x.transpose(1, 2).reshape(B, C, H, W)
            feats.append(x)
        return feats


class ConvBN(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 1, bias=False)
        self.bn = nn.BatchNorm2d(cout)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)))


class Head(nn.Module):
    def __init__(self, num_classes, channels=256):
        super().__init__()
        self.convs = nn.ModuleList([ConvBN(d, channels) for d in DIMS])
        self.fusion_conv = ConvBN(channels * 4, channels)
        self.conv_seg = nn.Conv2d(channels, num_classes, 1)

    def forward(self, feats):
        size = feats[0].shape[2:]
        ups = [F.interpolate(c(f), size=size, mode="bilinear", align_corners=False)
               for c, f in zip(self.convs, feats)]
        x = self.fusion_conv(torch.cat(ups, 1))
        return self.conv_seg(x)


class SegFormerB0(nn.Module):
    def __init__(self, num_classes=150):
        super().__init__()
        self.backbone = Backbone()
        self.decode_head = Head(num_classes)

    def forward(self, x):
        """x: (B,3,H,W) in 0..255 scale, already mean/std normalized by `prepare`.
        Returns logits at input resolution (B, C, H, W)."""
        logits = self.decode_head(self.backbone(x))
        return F.interpolate(logits, size=x.shape[2:], mode="bilinear", align_corners=False)


def load_model():
    m = SegFormerB0()
    ck = torch.load(WEIGHTS, map_location="cpu")["state_dict"]
    m.load_state_dict(ck, strict=True)
    m.eval()
    return m


def prepare(rgb_uint8):
    """rgb_uint8: (B,H,W,3) uint8 -> normalized float tensor (B,3,H,W)."""
    x = torch.from_numpy(rgb_uint8).permute(0, 3, 1, 2).float()
    return (x - MEAN) / STD


ADE_TO_CLASS = torch.full((len(ADE_CLASSES),), 10, dtype=torch.long)  # 10 = other
for _i, _name in enumerate(ADE_CLASSES):
    _ours = {"bed": "bed", "chair": "chair", "table": "table", "sofa": "sofa", "desk": "desk",
             "cabinet": "cabinet", "door": "door", "windowpane": "window", "pillow": "pillow",
             "television receiver": "tv"}.get(_name)
    if _ours is not None:
        ADE_TO_CLASS[_i] = lm.CLASSES.index(_ours)


@torch.no_grad()
def predict_ade(model, rgb_uint8):
    """(B,H,W,3) uint8 -> ADE150 argmax labels (B,H,W) long."""
    logits = model(prepare(rgb_uint8))
    return logits.argmax(1)


@torch.no_grad()
def predict_classes(model, rgb_uint8):
    """(B,H,W,3) uint8 -> our 11-way labels: 0..9 classes, 10 = other."""
    return ADE_TO_CLASS[predict_ade(model, rgb_uint8)]
