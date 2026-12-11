"""Headline selection and figure for the rank sweep (doc section 4.3).

For each policy (qr, sem_layout, sem_object, sem_mix, random):
  - Rank selection: smallest tune-set shots-to-10% over RANKS; ties go to the smaller rank.
    A policy that never reaches 10% on tune is "not reached" at every rank.
  - Report: the selected rank's report-split shots-to-10% and curve.
Units: QR policies count shots (one pixel each, N <= R). Random counts pixels directly (100 x N).
Writes data/results/sensing_curves/headline_sensing.json and data/figures/rank_sweep_depth.png.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CUR = ROOT / "data/results/sensing_curves"
FIG = ROOT / "data/figures"
RANKS = [120, 150, 200, 250, 400]
QR_POLICIES = ["qr", "sem_layout", "sem_object", "sem_mix"]


def qr_curve(R, pol):
    d = json.load(open(CUR / f"summary_R{R}.json"))[pol]
    grid = sorted(int(k) for k in d["rel_rmse_at_grid"])
    rep = np.array([d["rel_rmse_at_grid"][str(n)] for n in grid])
    return np.array(grid), rep, d["shots_to_10pct_tune100"], d["shots_to_10pct_report"]


def random_curve(R):
    d = json.load(open(CUR / f"summary_random_R{R}.json"))
    grid = np.array(sorted(int(k) for k in d["rel_rmse_report_mean"]))
    rep = np.array([d["rel_rmse_report_mean"][str(n)] for n in grid])
    return grid, rep, d["shots_to_10pct_tune100"], d["shots_to_10pct_report"]


def main():
    curves = {}
    headline = {}
    for pol in QR_POLICIES + ["random"]:
        curves[pol] = {}
        for R in RANKS:
            if pol == "random":
                curves[pol][R] = random_curve(R)
            else:
                curves[pol][R] = qr_curve(R, pol)
        reached = [(curves[pol][R][2], R) for R in RANKS if curves[pol][R][2] is not None]
        if reached:
            best_tune, R_star = min(reached, key=lambda t: (t[0], t[1]))
            rep_shots = curves[pol][R_star][3]
            headline[pol] = {"rank_selected_on_tune": R_star, "shots_to_10pct_tune100": best_tune,
                             "shots_to_10pct_report554": rep_shots,
                             "units": "pixels" if pol == "random" else "shots (= pixels, N <= rank)"}
        else:
            headline[pol] = {"rank_selected_on_tune": None, "shots_to_10pct_tune100": None,
                             "shots_to_10pct_report554": None, "status": "not reached at any rank on tune"}
    table = {pol: {str(R): {"shots_to_10pct_tune100": curves[pol][R][2],
                            "shots_to_10pct_report554": curves[pol][R][3]} for R in RANKS}
             for pol in QR_POLICIES + ["random"]}
    json.dump({"headline": headline, "per_rank": table}, open(CUR / "headline_sensing.json", "w"), indent=2)
    print(json.dumps(headline, indent=1))
    for pol in QR_POLICIES + ["random"]:
        print(pol, {R: (curves[pol][R][2], curves[pol][R][3]) for R in RANKS})

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 5, figsize=(18, 3.9), sharey=True)
    for ax, pol in zip(axes, QR_POLICIES + ["random"]):
        for R in RANKS:
            g, rep, _, _ = curves[pol][R]
            ax.plot(g, rep * 100, marker="o", ms=2.5, lw=1.2, label=f"R={R}")
        ax.axhline(10, color="k", lw=1, ls="--")
        ax.set_xscale("log")
        ax.set_title(pol if pol != "random" else "random (pixels = 100 x N)", fontsize=10)
        ax.set_xlabel("shots (pixels)" if pol == "random" else "shots (N <= rank)", fontsize=9)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("relative depth RMSE (%), report 554")
    axes[-1].legend(fontsize=7)
    plt.tight_layout()
    fig.savefig(FIG / "rank_sweep_depth.png", dpi=110)
    print("written", FIG / "rank_sweep_depth.png")


if __name__ == "__main__":
    main()
