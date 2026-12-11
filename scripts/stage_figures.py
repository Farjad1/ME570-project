"""Per-stage figures for final-report.md. Reads existing result files only (no new experiments).

Writes (data/figures/):
  stage0_controls.png   DFormer depth controls, tune split (Stage 0)
  stage2_sspor.png      SSPOR geometry: QR vs random vs CS, NYU test (Stage 2)
  stage3_sparse.png     Sparse depth into DFormer: mIoU10 vs shots (Stage 3)
  stage4_glimpse.png    Glimpse sensing: mIoU10 and depth RMSE vs glimpses (Stage 4)
  stage5_objects.png    Object stage: detection by arm, and window-fit fraction (Stage 5)
  stage6_window.png     Window depth gate: error vs window size (Stage 6)
  stage7_masking.png    Masking: found-and-identified by configuration (Stage 7)

Run from the project root:  /opt/anaconda3/bin/python scripts/stage_figures.py
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "data/results"
FIG = ROOT / "data/figures"
THRESH_TUNE = 0.508  # 90% of the tune-split official-depth DFormer score (0.565)


def rows(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def stage0():
    nodepth = json.load(open(RES / "dformer_nodepth_tune.json"))["miou_10"]
    sp = rows(RES / "sparse_depth_tune.csv")
    official = float(next(r["miou_10"] for r in sp if r["method"] == "png"))
    full = float(next(r["miou_10"] for r in sp if r["method"] == "full"))
    labels = ["No depth\n(constant)", "Official\n8-bit depth", "Full-density\ndepth (oracle)"]
    vals = [nodepth, official, full]
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, vals, color=["#9e9e9e", "#4c72b0", "#55a868"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    ax.axhline(THRESH_TUNE, color="k", ls="--", lw=1, label="tune threshold (0.508)")
    ax.set_ylabel("mIoU, 10 classes (tune split, 100 frames)")
    ax.set_ylim(0, 0.7)
    ax.set_title("Stage 0: value of depth to DFormer")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "stage0_controls.png", dpi=130)
    plt.close(fig)


def stage2():
    g = rows(RES / "geometry_sweep.csv")
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for method, style in [("QR", "o-"), ("Random", "s--"), ("CS", "^:")]:
        pts = sorted(
            (int(r["P"]), float(r["rmse_mean"]), float(r["rmse_std"]))
            for r in g
            if r["dataset"] == "nyu_test" and r["sensor"] == "all" and r["method"] == method
        )
        if not pts:
            continue
        P, m, s = zip(*pts)
        ax.errorbar(P, m, yerr=s, fmt=style, capsize=2, label=method)
    ax.axhline(1.112, color="gray", ls="-.", lw=1, label="predict mean depth (1.112 m)")
    ax.axhline(0.191, color="k", ls=":", lw=1, label="projection bound, rank 80 (0.191 m)")
    ax.set_xscale("log")
    ax.set_xlabel("sensor count P")
    ax.set_ylabel("depth RMSE (m), NYU test, 218 frames")
    ax.set_title("Stage 2: SSPOR geometry (POD + pivoted QR + ridge)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "stage2_sspor.png", dpi=130)
    plt.close(fig)


def stage3():
    base = rows(RES / "sparse_depth_tune.csv") + rows(RES / "sparse_depth_tune_extra.csv")
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for method, style in [("qr", "o-"), ("random", "s--")]:
        pts = sorted(
            (int(r["N_shots"]), float(r["miou_10"]))
            for r in base
            if r["method"] == method and r["norm"] == "est"
        )
        N, m = zip(*pts)
        ax.plot(N, m, style, label=f"{method} (estimated normalization)")
    nodepth = json.load(open(RES / "dformer_nodepth_tune.json"))["miou_10"]
    official = float(next(r["miou_10"] for r in base if r["method"] == "png"))
    ax.axhline(nodepth, color="gray", ls="-.", lw=1, label=f"no depth ({nodepth:.3f})")
    ax.axhline(official, color="#55a868", ls=":", lw=1.2, label=f"official depth ({official:.3f})")
    ax.axhline(THRESH_TUNE, color="k", ls="--", lw=1, label="threshold (0.508)")
    ax.set_xscale("log")
    ax.set_xlabel("laser shots per frame")
    ax.set_ylabel("mIoU, 10 classes (tune split)")
    ax.set_title("Stage 3: reconstructed sparse depth as DFormer input")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "stage3_sparse.png", dpi=130)
    plt.close(fig)


def stage4():
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2))
    for S in [1, 3, 10, 20, 40]:
        d = rows(RES / f"glimpse/p0.1_S{S}_w2.csv")
        g = [int(r["glimpses"]) for r in d]
        a.plot(g, [float(r["miou_10"]) for r in d], marker="o", ms=3, label=f"{S} shot(s) per glimpse")
    a.axhline(THRESH_TUNE, color="k", ls="--", lw=1, label="threshold (0.508)")
    a.set_xlabel("glimpses (window density p = 1/10, cap = 10)")
    a.set_ylabel("mIoU, 10 classes (tune, 100 frames)")
    a.set_title("Segmentation saturates")
    a.grid(alpha=0.3)
    a.legend(fontsize=7)
    for S in [10, 40]:
        d = rows(RES / f"glimpse/p0.1_S{S}_w2.csv")
        g = [int(r["glimpses"]) for r in d]
        b.plot(g, [float(r["depth_rmse_m"]) for r in d], marker="o", ms=3, label=f"{S} shot(s) per glimpse")
    b.set_xlabel("glimpses")
    b.set_ylabel("depth RMSE (m), tune split")
    b.set_title("Depth error keeps falling")
    b.grid(alpha=0.3)
    b.legend(fontsize=8)
    fig.suptitle("Stage 4: window glimpses with QR shots inside each window")
    fig.tight_layout()
    fig.savefig(FIG / "stage4_glimpse.png", dpi=130)
    plt.close(fig)


def stage5():
    d = rows(RES / "nyu_instance_detection.csv")

    def pick(policy, s, budget, K=None):
        for r in d:
            if r["policy"] == policy and r["window_s"] == s and r["budget"] == budget and (K is None or r["K"] == K):
                return r
        raise KeyError((policy, s, budget, K))

    arms = [
        ("full frame\n(budget 0.25)", pick("fullframe", "full", "0.25")),
        ("random windows\n(side 0.5, 4)", pick("random", "0.5", "1.0", "4")),
        ("saliency windows\n(side 0.5, 4)", pick("saliency", "0.5", "1.0", "4")),
    ]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.4))
    x = range(len(arms))
    w = 0.38
    nyu = [float(r["detect_nyu"]) for _, r in arms]
    sun = [float(r["detect_sun_box"]) for _, r in arms]
    a.bar([i - w / 2 for i in x], nyu, w, label="NYU instances (1,257)")
    a.bar([i + w / 2 for i in x], sun, w, label="SUN boxes (730)")
    for i, (u, v) in enumerate(zip(nyu, sun)):
        a.text(i - w / 2, u + 0.01, f"{u:.2f}", ha="center", fontsize=8)
        a.text(i + w / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    a.set_xticks(list(x))
    a.set_xticklabels([n for n, _ in arms], fontsize=8)
    a.set_ylabel("detection rate")
    a.set_ylim(0, 1.1)
    a.set_title("Detection by arm")
    a.legend(fontsize=8)
    s = rows(RES / "size_distribution_nyu_vs_sun.csv")
    t = [float(r["side_threshold_frac_width"]) for r in s]
    b.plot(t, [float(r["nyu_fraction_fitting"]) for r in s], "o-", label="NYU instances")
    b.plot(t, [float(r["sun_fraction_fitting"]) for r in s], "s-", label="SUN boxes")
    b.set_xlabel("window side (fraction of frame width)")
    b.set_ylabel("fraction of objects that fit inside a window")
    b.set_title("Objects outgrow windows")
    b.grid(alpha=0.3)
    b.legend(fontsize=8)
    fig.suptitle("Stage 5: object-stage sensing")
    fig.tight_layout()
    fig.savefig(FIG / "stage5_objects.png", dpi=130)
    plt.close(fig)


def stage6():
    d = rows(RES / "window_depth_gate.csv")
    sides = [0.2, 0.35, 0.5]
    fig, ax = plt.subplots(figsize=(6.4, 4.4))

    def val(method, s, N):
        return next(float(r["rmse_m"]) for r in d if r["method"] == method and float(r["s"]) == s and int(r["N_shots"]) == N)

    for method, style in [("qr", "o-"), ("random", "s--")]:
        ax.plot(sides, [val(method, s, 10) for s in sides], style, label=f"{method}, 10 shots per window")
    ax.plot(sides, [val("proj_bound", s, 10) for s in sides], "k:", label="projection bound (rank R)")
    ax.plot(sides, [val("mean_image", s, 1) for s in sides], "-.", color="gray", label="mean image (no shots)")
    ax.set_xlabel("window side (fraction of frame width)")
    ax.set_ylabel("depth RMSE (m), NYU validation")
    ax.set_title("Stage 6: depth inside glimpse windows, 32 x 32 grid")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "stage6_window.png", dpi=130)
    plt.close(fig)


def stage7():
    d = rows(RES / "masking_pipeline.csv")

    def pick(masking, K, N, method):
        return next(r for r in d if r["masking"] == masking and r["K"] == str(K) and r["N"] == str(N) and r["method"] == method)

    cfgs = [
        ("RGB only", pick("rgb_only", 0, 0, "none")),
        ("RGB+depth\n1 glimpse, 1 shot, QR", pick("rgb_depth", 1, 1, "qr")),
        ("RGB+depth\n4 glimpses, 10 shots, QR", pick("rgb_depth", 4, 10, "qr")),
        ("RGB+depth\n4 glimpses, 10 shots, random", pick("rgb_depth", 4, 10, "random")),
    ]
    vals = [float(r["found_identified"]) for _, r in cfgs]
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    bars = ax.bar([n for n, _ in cfgs], vals, color=["#9e9e9e", "#4c72b0", "#4c72b0", "#dd8452"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_ylabel("found and identified (fraction of 343 objects)")
    ax.set_ylim(0, 0.1)
    ax.tick_params(axis="x", labelsize=7.5)
    ax.set_title("Stage 7: Mask R-CNN masking with sparse depth")
    fig.tight_layout()
    fig.savefig(FIG / "stage7_masking.png", dpi=130)
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    for f in [stage0, stage2, stage3, stage4, stage5, stage6, stage7]:
        f()
    print("written:", sorted(p.name for p in FIG.glob("stage*.png")))


if __name__ == "__main__":
    main()
