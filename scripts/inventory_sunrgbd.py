"""SUN RGB-D data inventory for the ME570 project.

Builds a per-frame manifest from the 3D box metadata, assigns train/test
membership from the official split lists, flags NYU frames, and checks that
RGB, depth, and label files pair with the metadata by index.
"""

import csv
import random
from collections import Counter
from pathlib import Path

import numpy as np
import scipy.io as sio
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "data/raw/sunrgbd/meta"
UNPACKED = ROOT / "data/unpacked/sunrgbd"
MANIFEST_DIR = ROOT / "data/manifests"

SEG37 = [
    "wall", "floor", "cabinet", "bed", "chair", "sofa", "table", "door", "window",
    "bookshelf", "picture", "counter", "blinds", "desk", "shelves", "curtain",
    "dresser", "pillow", "mirror", "floor_mat", "clothes", "ceiling", "books",
    "fridge", "tv", "paper", "towel", "shower_curtain", "box", "whiteboard",
    "person", "night_stand", "toilet", "sink", "lamp", "bathtub", "bag",
]


def norm(name: str) -> str:
    return name.lower().replace(" ", "_").replace("-", "_")


def sun_key(path: str) -> str:
    """Return the 'SUNRGBD/...' relative path used by the split lists."""
    return "SUNRGBD/" + path.split("SUNRGBD/", 1)[1]


def read_list(path: Path):
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def main():
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

    meta = sio.loadmat(META / "SUNRGBDMeta3DBB_v2.mat", squeeze_me=True,
                       struct_as_record=False)["SUNRGBDMeta"]
    n_meta = len(meta)

    train_list = read_list(META / "sunrgbd_training_images.txt")
    test_list = read_list(META / "sunrgbd_testing_images.txt")
    train_pos = {p: i + 1 for i, p in enumerate(train_list)}
    test_pos = {p: i + 1 for i, p in enumerate(test_list)}

    rows = []
    unmatched = 0
    for idx, e in enumerate(meta):
        key = sun_key(str(e.rgbpath))
        if key in train_pos:
            split, line = "train", train_pos[key]
        elif key in test_pos:
            split, line = "test", test_pos[key]
        else:
            split, line = "none", -1
            unmatched += 1

        boxes = e.groundtruth3DBB
        boxes = list(np.atleast_1d(boxes)) if boxes is not None else []
        classes = [str(b.classname) for b in boxes if hasattr(b, "classname")]

        K = np.asarray(e.K).reshape(3, 3)
        rows.append({
            "meta_index": idx + 1,
            "split": split,
            "split_line": line,
            "sensor": str(e.sensorType),
            "valid": int(e.valid),
            "nyu": int("NYUdata" in str(e.rgbpath)),
            "n_boxes": len(classes),
            "box_classes": ";".join(classes),
            "fx": K[0, 0], "fy": K[1, 1], "cx": K[0, 2], "cy": K[1, 2],
            "rgb_path": sun_key(str(e.rgbpath)),
            "depth_path": sun_key(str(e.depthpath)),
        })

    # Label file index: test line i -> img-00000i.png; train line i -> img-(5050+i).png
    for r in rows:
        if r["split"] == "test":
            r["label_file"] = f"img-{r['split_line']:06d}.png"
            r["rgb_file"] = f"img-{r['split_line']:06d}.jpg"
            r["depth_file"] = f"{r['split_line']}.png"
        elif r["split"] == "train":
            r["label_file"] = f"img-{5050 + r['split_line']:06d}.png"
            r["rgb_file"] = f"img-{r['split_line']:06d}.jpg"
            r["depth_file"] = f"{r['split_line']}.png"
        else:
            r["label_file"] = r["rgb_file"] = r["depth_file"] = ""

    fields = list(rows[0].keys())
    manifest = MANIFEST_DIR / "sunrgbd_frames.csv"
    with open(manifest, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    # ---- Summary ----
    print(f"metadata frames: {n_meta}")
    print(f"split list sizes: train={len(train_list)} test={len(test_list)}")
    print(f"frames matched to a split: {n_meta - unmatched}  unmatched: {unmatched}")
    by_split = Counter(r["split"] for r in rows)
    print("frames per split:", dict(by_split))
    print("valid==1 per split:", dict(Counter(r["split"] for r in rows if r["valid"] == 1)))
    print("sensor types:", dict(Counter(r["sensor"] for r in rows)))
    print("NYU frames (path has NYUdata):", sum(r["nyu"] for r in rows))
    print("NYU frames per split:", dict(Counter(r["split"] for r in rows if r["nyu"])))
    with_boxes = [r for r in rows if r["n_boxes"] > 0 and r["split"] != "none"]
    print("frames in a split with >=1 box:", len(with_boxes))
    print("frames in a split with >=1 box, per split:",
          dict(Counter(r["split"] for r in with_boxes)))
    print("NYU frames with >=1 box:", sum(1 for r in with_boxes if r["nyu"]))
    print("total boxes:", sum(r["n_boxes"] for r in rows))
    cls = Counter(c for r in rows for c in r["box_classes"].split(";") if c)
    print("distinct box classes:", len(cls))
    seg = {norm(s) for s in SEG37}
    in37 = {c: n for c, n in cls.items() if norm(c) in seg}
    print("box classes matching the 37-class list:", len(in37),
          "covering", sum(in37.values()), "of", sum(cls.values()), "boxes")
    print("top 15 box classes:", cls.most_common(15))
    print("manifest written:", manifest)

    # ---- Pairing checks (RGB <-> depth <-> label, by split index) ----
    print("\n== pairing checks")
    rng = random.Random(0)
    check_rows = [r for r in rows if r["split"] in ("train", "test") and r["valid"] == 1]
    sample = rng.sample(check_rows, 40)

    def rgb_path(r):
        d = "rgb_train" if r["split"] == "train" else "rgb_test"
        return UNPACKED / d / r["rgb_file"]

    def depth_path(r):
        d = "sunrgbd_train_depth" if r["split"] == "train" else "sunrgbd_test_depth"
        return UNPACKED / d / r["depth_file"]

    def label_path(r):
        return UNPACKED / r["label_file"]

    def grad(a):
        gy, gx = np.gradient(a)
        return np.hypot(gx, gy)

    def corr(a, b):
        a = (a - a.mean()) / (a.std() + 1e-9)
        b = (b - b.mean()) / (b.std() + 1e-9)
        return float((a * b).mean())

    def depth_m(r):
        d = np.asarray(Image.open(depth_path(r)), dtype=np.float64)
        return d / 10000.0

    # Depth vs RGB: matched frame should correlate better than a shifted one.
    dr_match, dr_shift = [], []
    for r in sample[:20]:
        rgb = np.asarray(Image.open(rgb_path(r)).convert("L"), dtype=np.float64)
        dep = depth_m(r)
        rgb_r = np.asarray(Image.fromarray(rgb.astype(np.uint8)).resize(dep.shape[::-1]),
                           dtype=np.float64)
        dr_match.append(corr(grad(rgb_r), grad(np.log1p(dep))))
        other = next(x for x in check_rows if x["split"] == r["split"]
                     and x["split_line"] == (r["split_line"] % len(
                         [y for y in check_rows if y["split"] == r["split"]])) + 1)
        dep_o = depth_m(other)
        dr_shift.append(corr(grad(rgb_r), grad(np.log1p(dep_o))))
    print(f"depth-vs-rgb gradient corr  matched={np.mean(dr_match):.3f}  shifted={np.mean(dr_shift):.3f}")

    # Label vs boxes: matched frame's label should contain its box classes.
    seg_norm = {norm(s): i + 1 for i, s in enumerate(SEG37)}

    def label_hits(r, lab_row):
        lab = np.asarray(Image.open(label_path(lab_row)))
        ids = set(np.unique(lab).tolist())
        wanted = {seg_norm[norm(c)] for c in r["box_classes"].split(";")
                  if c and norm(c) in seg_norm}
        if not wanted:
            return None
        return len(wanted & ids) / len(wanted)

    lab_match, lab_shift = [], []
    for r in sample[:40]:
        m = label_hits(r, r)
        if m is None:
            continue
        lab_match.append(m)
        other = next(x for x in check_rows if x["split"] == r["split"]
                     and x["split_line"] == (r["split_line"] % len(
                         [y for y in check_rows if y["split"] == r["split"]])) + 1)
        s = label_hits(r, other)
        if s is not None:
            lab_shift.append(s)
    print(f"label-vs-box class hit rate  matched={np.mean(lab_match):.3f} "
          f"(n={len(lab_match)})  shifted={np.mean(lab_shift):.3f}")

    dd = [depth_m(r) for r in sample[:40]]
    vals = np.concatenate([d[d > 0].ravel() for d in dd])
    print(f"depth (m) sample: min={vals.min():.2f} median={np.median(vals):.2f} "
          f"max={vals.max():.2f}  zero-fraction="
          f"{np.mean(np.concatenate([d.ravel() for d in dd]) == 0):.3f}")

    shapes = Counter(depth_m(r).shape for r in sample[:40])
    print("depth shapes (sample):", dict(shapes))


if __name__ == "__main__":
    main()
