"""Aggregate random-placement error-versus-shots curves for one rank (doc section 4.3).

Usage: aggregate_random.py R
  - Variant: taken from the QR aggregation of the same rank (data/results/sensing_curves/summary_R{R}.json),
    which was chosen on tune frames only.
  - Relative RMSE per seed = sqrt(sum SSE / (n P)) / mean depth, pooled over the frames of a split.
    Reported curve = mean over seeds; sd over seeds is also written.
  - Splits: report (554) headline; tune (100) for the headline rank selection; all 654 for reference.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CUR = ROOT / "data/results/sensing_curves"
TARGET = 0.10
VARIANTS = ["plain", "level"]


def load(R):
    parts = [np.load(CUR / f"random_R{R}_chunk{c}of4.npz") for c in range(4)]
    ids = np.concatenate([p["ids"] for p in parts])
    sse = np.concatenate([p["sse"] for p in parts])
    dsum = np.concatenate([p["depth_sum"] for p in parts])
    order = np.argsort(ids)
    return ids[order], sse[order], dsum[order], parts[0]["grid_shots"], parts[0]["grid_n"], int(parts[0]["P"])


def rel(sel, sse, dsum, P):
    """(seed, variant, count) relative RMSE on the selection."""
    n = sel.sum()
    mean_d = dsum[sel].sum() / (n * P)
    s = sse[sel].sum(0)  # (seed, variant, count)
    return np.sqrt(s / (n * P)) / mean_d


def first_reach(curve, shots):
    ok = np.flatnonzero(curve <= TARGET)
    return int(shots[ok[0]]) if ok.size else None


def main():
    R = int(sys.argv[1])
    ids, sse, dsum, shots, grid_n, P = load(R)
    tune = set(int(x) for x in open(ROOT / "data/manifests/dformer_tune_ids.txt").read().split())
    report = set(int(x) for x in open(ROOT / "data/manifests/dformer_report_ids.txt").read().split())
    m_tune = np.array([i in tune for i in ids])
    m_rep = np.array([i in report for i in ids])
    m_all = np.ones(len(ids), bool)
    assert m_tune.sum() == 100 and m_rep.sum() == 554

    qr_summary = json.load(open(CUR / f"summary_R{R}.json"))
    v_name = qr_summary["chosen_variant"]
    v = VARIANTS.index(v_name)

    rel_rep = rel(m_rep, sse, dsum, P)  # (seed, variant, count)
    rel_tune = rel(m_tune, sse, dsum, P)
    rel_all = rel(m_all, sse, dsum, P)
    curve_rep = rel_rep[:, v].mean(0)
    sd_rep = rel_rep[:, v].std(0, ddof=1)
    curve_tune = rel_tune[:, v].mean(0)
    curve_all = rel_all[:, v].mean(0)

    summary = {
        "rank": R, "variant": v_name, "seeds": int(sse.shape[1]), "shots_unit": "pixels (100 x N)",
        "shots_to_10pct_report": first_reach(curve_rep, shots),
        "shots_to_10pct_tune100": first_reach(curve_tune, shots),
        "shots_to_10pct_all654": first_reach(curve_all, shots),
        "rel_rmse_report_mean": {int(s): float(c) for s, c in zip(shots, curve_rep)},
        "rel_rmse_report_sd": {int(s): float(c) for s, c in zip(shots, sd_rep)},
        "rel_rmse_tune_mean": {int(s): float(c) for s, c in zip(shots, curve_tune)},
        "rel_rmse_plain_report_mean": {int(s): float(c) for s, c in zip(shots, rel_rep[:, 1 - v].mean(0))},
    }
    json.dump(summary, open(CUR / f"summary_random_R{R}.json", "w"), indent=2)
    import csv
    with open(CUR / f"depth_error_vs_shots_random_R{R}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pixels", "N_equiv", "variant", "rel_rmse_report554_mean", "rel_rmse_report554_sd",
                    "rel_rmse_tune100_mean", "rel_rmse_all654_mean"])
        for gi, (M, N) in enumerate(zip(shots, grid_n)):
            w.writerow([int(M), int(N), v_name, float(curve_rep[gi]), float(sd_rep[gi]),
                        float(curve_tune[gi]), float(curve_all[gi])])
    print(f"random R{R} variant {v_name}: shots to 10% report={summary['shots_to_10pct_report']} "
          f"tune={summary['shots_to_10pct_tune100']} all={summary['shots_to_10pct_all654']}")
    for M in [1200, 4000, 12000, 15000, 20000, 25000, 40000]:
        if M in set(int(x) for x in shots):
            gi = list(shots).index(M)
            print(f"  {M:6d} px: rel {curve_rep[gi] * 100:.2f}% (sd {sd_rep[gi] * 100:.2f})")


if __name__ == "__main__":
    main()
