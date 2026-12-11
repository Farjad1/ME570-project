"""Scene-level split for the ME570 project.

1. Reads NYU Depth V2 labeled scene names (464 scenes, 1449 frames).
2. Splits NYU scenes into train/val/test (scene-level, seeded).
3. Matches each NYU labeled frame to its SUN RGB-D copy using RGB and depth
   thumbnails (normalized correlation, summed), with a one-to-one assignment.
4. Writes data/manifests/nyu_split.csv and data/manifests/split_all.csv.
"""

import csv
import random
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
NYU_MAT = ROOT / "nyu_depth_v2_labeled.mat"
UNPACKED = ROOT / "data/unpacked/sunrgbd"
MANIFEST_DIR = ROOT / "data/manifests"
SEED = 0
FRAC = {"train": 0.70, "val": 0.15, "test": 0.15}
THUMB = (64, 48)  # width, height for matching


def read_str_cell(f, ref):
    return "".join(chr(c) for c in np.asarray(f[ref][()]).ravel())


def rgb_thumb(img_pil):
    return np.asarray(img_pil.convert("L").resize(THUMB, Image.BILINEAR),
                      dtype=np.float64).ravel()


def depth_thumb(depth_m):
    im = Image.fromarray(depth_m.astype(np.float32), mode="F")
    return np.asarray(im.resize(THUMB, Image.BILINEAR), dtype=np.float64).ravel()


def zscore(M):
    M = M - M.mean(axis=1, keepdims=True)
    return M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)


def main():
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    sun = list(csv.DictReader(open(MANIFEST_DIR / "sunrgbd_frames.csv")))
    nyu_sun = [r for r in sun if r["nyu"] == "1"]

    with h5py.File(NYU_MAT, "r") as f:
        n = f["scenes"].shape[1]
        scenes = [read_str_cell(f, f["scenes"][0, i]) for i in range(n)]
        scene_types = [read_str_cell(f, f["sceneTypes"][0, i]) for i in range(n)]
        nyu_rgb = np.zeros((n, THUMB[0] * THUMB[1]))
        nyu_dep = np.zeros((n, THUMB[0] * THUMB[1]))
        for i in range(n):
            img = np.transpose(f["images"][i], (2, 1, 0))  # H, W, C
            nyu_rgb[i] = rgb_thumb(Image.fromarray(img.astype(np.uint8)))
            dep = np.asarray(f["depths"][i], dtype=np.float64).T  # H, W, meters
            nyu_dep[i] = depth_thumb(dep)
    print(f"NYU frames: {n}  distinct scenes: {len(set(scenes))}")
    print("NYU scene types:", Counter(scene_types).most_common(8))

    # ---- scene-level split of NYU frames ----
    unique_scenes = sorted(set(scenes))
    rng = random.Random(SEED)
    rng.shuffle(unique_scenes)
    total = len(unique_scenes)
    cut_train = round(FRAC["train"] * total)
    cut_val = cut_train + round(FRAC["val"] * total)
    scene_split = {}
    for j, s in enumerate(unique_scenes):
        scene_split[s] = "train" if j < cut_train else ("val" if j < cut_val else "test")
    nyu_split = [scene_split[s] for s in scenes]
    print("scenes per split:", Counter(scene_split.values()))
    print("NYU frames per split:", Counter(nyu_split))

    # ---- match NYU frames to SUN RGB-D copies ----
    sun_rgb = np.zeros((len(nyu_sun), THUMB[0] * THUMB[1]))
    sun_dep = np.zeros_like(sun_rgb)
    for k, r in enumerate(nyu_sun):
        d = "rgb_train" if r["split"] == "train" else "rgb_test"
        dd = "sunrgbd_train_depth" if r["split"] == "train" else "sunrgbd_test_depth"
        sun_rgb[k] = rgb_thumb(Image.open(UNPACKED / d / r["rgb_file"]))
        dep = np.asarray(Image.open(UNPACKED / dd / r["depth_file"]), dtype=np.float64) / 10000.0
        sun_dep[k] = depth_thumb(dep)

    Cr = zscore(nyu_rgb) @ zscore(sun_rgb).T
    Cd = zscore(nyu_dep) @ zscore(sun_dep).T
    C = Cr + Cd
    best = C.argmax(axis=1)
    rows_i, cols_j = linear_sum_assignment(-C)  # one-to-one
    assign = dict(zip(rows_i.tolist(), cols_j.tolist()))
    pick = np.array([assign[i] for i in range(n)])
    score_rgb = Cr[np.arange(n), pick]
    score_dep = Cd[np.arange(n), pick]
    agree = float(np.mean(best == pick))
    print(f"argmax vs assignment agree: {agree:.3f}")
    print(f"rgb corr  (assigned): median={np.median(score_rgb):.3f} "
          f"p5={np.quantile(score_rgb, .05):.3f}")
    print(f"depth corr(assigned): median={np.median(score_dep):.3f} "
          f"p5={np.quantile(score_dep, .05):.3f}")
    print(f"distinct SUN frames used: {len(set(pick.tolist()))} of {n}")

    # ---- write NYU split manifest ----
    nyu_rows = []
    for i in range(n):
        m = nyu_sun[int(pick[i])]
        nyu_rows.append({
            "nyu_index": i + 1,
            "scene": scenes[i],
            "scene_type": scene_types[i],
            "split": nyu_split[i],
            "sun_meta_index": m["meta_index"],
            "sun_split": m["split"],
            "sun_rgb_file": m["rgb_file"],
            "match_rgb_corr": round(float(score_rgb[i]), 4),
            "match_depth_corr": round(float(score_dep[i]), 4),
        })
    with open(MANIFEST_DIR / "nyu_split.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(nyu_rows[0].keys()))
        w.writeheader()
        w.writerows(nyu_rows)

    # ---- combined split for all SUN RGB-D frames ----
    matched = {int(r["sun_meta_index"]): r["split"] for r in nyu_rows}
    all_rows = []
    for r in sun:
        idx = int(r["meta_index"])
        if idx in matched:
            split, origin = matched[idx], "nyu_scene"
        elif r["split"] in ("train", "test"):
            split, origin = r["split"], "sun_official"
        else:
            split, origin = "unassigned", "none"
        all_rows.append({
            "meta_index": idx, "split": split, "origin": origin,
            "sun_official_split": r["split"], "nyu": r["nyu"],
            "n_boxes": r["n_boxes"], "sensor": r["sensor"],
            "rgb_path": r["rgb_path"], "depth_path": r["depth_path"],
            "rgb_file": r["rgb_file"], "depth_file": r["depth_file"],
            "label_file": r["label_file"],
        })
    with open(MANIFEST_DIR / "split_all.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    print("\nsplit_all counts:", Counter(r["split"] for r in all_rows))
    print("origins:", Counter(r["origin"] for r in all_rows))
    print("written:", MANIFEST_DIR / "nyu_split.csv", "and", MANIFEST_DIR / "split_all.csv")


if __name__ == "__main__":
    main()
