"""Aggregate error-versus-shots curves (rank R), choose reconstruction variant on TUNE frames,
report on REPORT frames (554), reference on all 654. Also: depth-off and depth-on segmentation
reference scores (NYU-40 40-class and 10-class mIoU) on the same 654 test frames."""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import dformer_eval as D  # noqa: E402

RANK = int(sys.argv[1]) if len(sys.argv) > 1 else 120
BUDGET = int(sys.argv[2]) if len(sys.argv) > 2 else RANK
TAG = f"R{RANK}" if BUDGET == RANK else f"R{RANK}_B{BUDGET}"
CUR = ROOT / "data/results/sensing_curves"
FIG = ROOT / "data/figures"
TARGET = 0.10
VARIANTS = ["plain", "level"]


def load():
    parts = [np.load(CUR / f"curves_{TAG}_chunk{c}of4.npz") for c in range(4)]
    ids = np.concatenate([p["ids"] for p in parts])
    sse = np.concatenate([p["sse"] for p in parts])
    dsum = np.concatenate([p["depth_sum"] for p in parts])
    ninv = np.concatenate([p["n_invalid"] for p in parts])
    grid = parts[0]["grid"]
    pol = [str(x) for x in parts[0]["policies"]]
    P = int(parts[0]["P"])
    order = np.argsort(ids)
    return ids[order], sse[order], dsum[order], ninv[order], grid, pol, P


def rel_curve(sel, sse, dsum, P):
    """Dataset relative RMSE: sqrt(sum SSE / (n P)) / mean depth. Returns (policy, variant, N) array.
    NaN where a policy could not place N informative shots on some frame of the selection."""
    n = sel.sum()
    mean_d = dsum[sel].sum() / (n * P)
    s = sse[sel].sum(0)  # (policy, variant, N)
    return np.sqrt(s / (n * P)) / mean_d


def shots_to_target(rel_1d, grid):
    ok = np.flatnonzero(rel_1d <= TARGET)  # NaN compares False: not reached
    return int(grid[ok[0]]) if ok.size else None


def main():
    ids, sse, dsum, ninv, grid, pol, P = load()
    tune = set(int(x) for x in open(ROOT / "data/manifests/dformer_tune_ids.txt").read().split())
    report = set(int(x) for x in open(ROOT / "data/manifests/dformer_report_ids.txt").read().split())
    m_tune = np.array([i in tune for i in ids])
    m_report = np.array([i in report for i in ids])
    m_all = np.ones(len(ids), bool)
    assert m_tune.sum() == 100 and m_report.sum() == 554, (m_tune.sum(), m_report.sum())
    invalid_frames = {pol[p]: int((ninv[:, p] > 0).sum()) for p in range(len(pol))}
    print("frames where a policy ran out of informative shots (within R):", invalid_frames, flush=True)

    # variant chosen on TUNE only: lower mean relative error over the grid for the QR policy
    rel_tune = rel_curve(m_tune, sse, dsum, P)
    qr_idx = pol.index("qr")
    score = {VARIANTS[v]: float(np.nanmean(rel_tune[qr_idx, v])) for v in range(2)}
    best_v = min(range(2), key=lambda v: score[VARIANTS[v]])
    print("tune mean relative error (qr):", {k: round(v, 4) for k, v in score.items()},
          "-> chosen:", VARIANTS[best_v], flush=True)

    rel_rep = rel_curve(m_report, sse, dsum, P)
    rel_all = rel_curve(m_all, sse, dsum, P)
    out_rows = []
    summary = {}
    for pi, name in enumerate(pol):
        r = rel_rep[pi, best_v]
        summary[name] = {"shots_to_10pct_report": shots_to_target(r, grid),
                         "shots_to_10pct_all654": shots_to_target(rel_all[pi, best_v], grid),
                         "shots_to_10pct_tune100": shots_to_target(rel_tune[pi, best_v], grid),
                         "frames_out_of_shots": invalid_frames[name],
                         "rel_rmse_at_grid": {int(N): float(r[gi]) for gi, N in enumerate(grid)}}
        for gi, N in enumerate(grid):
            out_rows.append({"policy": name, "variant": VARIANTS[best_v], "shots": int(N),
                             "rel_rmse_report554": float(r[gi]),
                             "rel_rmse_all654": float(rel_all[pi, best_v, gi]),
                             "rel_rmse_tune100": float(rel_tune[pi, best_v, gi])})

    # bootstrap over frames of shots-to-10% (report set); frames drawn with replacement
    rng = np.random.default_rng(0)
    rep_idx = np.flatnonzero(m_report)
    boots = {name: [] for name in pol}
    for _ in range(500):
        samp = rng.choice(rep_idx, rep_idx.size, replace=True)
        cnt = np.bincount(samp, minlength=len(ids)).astype(float)
        n = cnt.sum()
        s = np.einsum("n,npvg->pvg", cnt, sse)
        mean_d = (cnt * dsum).sum() / (n * P)
        rb = np.sqrt(s / (n * P)) / mean_d
        for pi, name in enumerate(pol):
            boots[name].append(shots_to_target(rb[pi, best_v], grid) or 9999)
    for name in pol:
        b = np.array(boots[name])
        summary[name]["shots_to_10pct_ci95"] = [int(np.percentile(b, 2.5)), int(np.percentile(b, 97.5))]

    # reference segmentation scores on the same 654 test frames (depth-off predictions vs labels)
    pred_all = np.load(ROOT / "data/results/depthoff/pred40_test.npy", mmap_mode="r")
    pred_ids = [int(x) for x in np.load(ROOT / "data/results/depthoff/ids_test.npy")]
    conf40 = np.zeros((40, 40), np.int64)
    conf10 = np.zeros((11, 11), np.int64)
    lut = np.full(41, -1, np.int64)
    for c, name in enumerate(D.OURS):
        lut[D.NYU40_ID[name]] = c
    lut40 = np.full(40, 10, np.int64)  # predicted NYU-40 index (0-based) -> 10-class, else OTHER
    for c, name in enumerate(D.OURS):
        lut40[D.NYU40_ID[name] - 1] = c
    for pos, k in enumerate(pred_ids):
        raw = cv2.imread(str(D.DATA / f"Label/{k}.png"), cv2.IMREAD_GRAYSCALE).astype(np.int64)
        valid = raw > 0
        p40 = np.asarray(pred_all[pos]).astype(np.int64)
        conf40 += np.bincount((raw[valid] - 1) * 40 + p40[valid], minlength=1600).reshape(40, 40)
        gt10 = np.full(raw.shape, -1, np.int64)
        gt10[valid] = lut[np.clip(raw[valid], 0, 40)]
        gt10[valid & (gt10 < 0)] = 10
        p10 = lut40[p40]
        conf10 += np.bincount(gt10[valid] * 11 + p10[valid], minlength=121).reshape(11, 11)
    iou40 = np.diag(conf40) / (conf40.sum(0) + conf40.sum(1) - np.diag(conf40)).astype(float)
    c10 = conf10[:10, :10]
    tp = np.diag(c10)
    fp = conf10[:, :10].sum(0) - tp
    fn = conf10[:10, :].sum(1) - tp
    iou10 = tp / np.maximum(tp + fp + fn, 1)
    seg = {"depth_off_miou40_test654": float(np.nanmean(iou40)),
           "depth_off_miou10_test654": float(iou10[conf10[:10].sum(1) > 0].mean())}
    base = json.load(open(ROOT / "data/results/dformer_baseline.json"))
    seg["depth_on_miou40_test654"] = base["miou_40"]
    seg["depth_on_miou10_test654"] = base["miou_10"]
    summary["segmentation_reference"] = seg
    summary["chosen_variant"] = VARIANTS[best_v]
    summary["variant_tune_scores"] = score
    summary["rank"] = RANK
    summary["budget"] = BUDGET
    summary["target_relative_rmse"] = TARGET

    csv_path = CUR / f"depth_error_vs_shots_{TAG}.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    json.dump(summary, open(CUR / f"summary_{TAG}.json", "w"), indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.2))
    styles = {"qr": "-", "sem_layout": "--", "sem_object": ":", "sem_mix": "-."}
    for pi, name in enumerate(pol):
        ax.plot(grid, rel_rep[pi, best_v] * 100, styles.get(name, "-"), marker="o", ms=3, label=name)
    ax.axhline(TARGET * 100, color="k", lw=1, label="10% target")
    ax.set_xscale("log")
    ax.set_xlabel("laser shots per frame")
    ax.set_ylabel("relative depth RMSE (%)")
    ax.set_title(f"Depth reconstruction, rank {RANK}, budget {BUDGET}, report split (554), {VARIANTS[best_v]} ridge")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(FIG / f"depth_error_vs_shots_{TAG}.png", dpi=110)
    print(json.dumps({k: v for k, v in summary.items() if k != "variant_tune_scores"}, indent=1)[:3000])
    print("written", csv_path)


if __name__ == "__main__":
    main()
