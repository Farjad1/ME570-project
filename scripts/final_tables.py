"""Final tables, checks and figures for final-report.md.

Reads only saved outputs: the aggregated CSVs and summaries written by aggregate_depth_curves.py and
aggregate_random.py, the projection-bound JSON, the saved QR pivot sequences (curves_R*.npz), the
depth POD basis, and the NYU depth file (pivot-map figure only).

Writes:
  data/results/final/table1_policies.csv      per policy and rank: error at N=R, best N<=R, shots-to-10%
  data/results/final/table2_equal_pixels.csv  QR vs random at equal sensed-pixel counts (100 and 200)
  data/results/final/table3_checks.json       sanity checks
  data/results/final/table4_conditioning.csv  cond(V_s) and lambda_min(V_s'V_s) of QR picks at N = R
  data/results/final/tables.md                all tables in markdown
  data/figures/final_pixel_axis.png, final_rank_sweep.png, final_pivot_map.png

Run from the project root:  /opt/anaconda3/bin/python scripts/final_tables.py
"""
import csv
import json
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CUR = ROOT / "data/results/sensing_curves"
FD = ROOT / "data/fields_official"
OUT = ROOT / "data/results/final"
FIG = ROOT / "data/figures"
MAT = ROOT / "nyu_depth_v2_labeled.mat"
RANKS = [40, 80, 120, 150, 200, 250, 400]
POLICIES = ["qr", "sem_layout", "sem_object", "sem_mix"]
TARGET = 0.10
W = 640
GAMMA = 1e-4


def read_qr(R):
    """{policy: {shots: report relative RMSE}} for the variant chosen on tune (stored in the CSV)."""
    out = {}
    with open(CUR / f"depth_error_vs_shots_R{R}.csv") as fh:
        for r in csv.DictReader(fh):
            out.setdefault(r["policy"], {})[int(r["shots"])] = float(r["rel_rmse_report554"])
    return out


def read_rand(R):
    """{pixels: report relative RMSE (mean over seeds)} for random placement at rank R."""
    with open(CUR / f"depth_error_vs_shots_random_R{R}.csv") as fh:
        return {int(r["pixels"]): float(r["rel_rmse_report554_mean"]) for r in csv.DictReader(fh)}


def first_at_target(curve):
    """(last point above target, first point at or below target) on the grid; (None) if not reached."""
    prev = None
    for k in sorted(curve):
        if curve[k] <= TARGET:
            return prev, k
        prev = k
    return prev, None


def pct(x):
    return "n/a" if x is None else f"{100 * x:.2f}"


def md_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pb = json.load(open(ROOT / "data/results/projection_bound.json"))["report"]["with_level"]
    floor = {R: float(pb[str(R)]) for R in RANKS}
    summ = {R: json.load(open(CUR / f"summary_R{R}.json")) for R in RANKS}
    qr = {R: read_qr(R) for R in RANKS}
    rnd = {R: read_rand(R) for R in RANKS}
    checks = {"random_100R_at_or_above_floor": {}, "qr_at_N_eq_R_at_or_above_floor": {}}

    # ---------------- Table 1: per policy and rank ----------------
    t1_rows, t1_csv = [], []
    for R in RANKS:
        for pol in POLICIES:
            curve = qr[R][pol]
            kmin = min(curve, key=curve.get)
            stt = summ[R][pol]["shots_to_10pct_report"]
            t1_rows.append([R, pol, pct(curve[R]), f"{pct(curve[kmin])} (N={kmin})",
                            "not reached" if stt is None else stt, pct(floor[R])])
            t1_csv.append({"rank": R, "policy": pol, "rel_rmse_at_N_eq_R_pct": 100 * curve[R],
                           "best_rel_rmse_pct": 100 * curve[kmin], "best_N": kmin,
                           "shots_to_10pct": stt, "projection_floor_pct": 100 * floor[R]})
        r = rnd[R]
        k100 = max(k for k in r if k <= 100 * R)
        before, first = first_at_target(r)
        t1_rows.append([R, f"random (100 x N = {k100} px)", pct(r[k100]),
                        f"{pct(min(r.values()))} ({min(r, key=r.get)} px)",
                        "not reached" if first is None else f"{first} px (above at {before} px)",
                        pct(floor[R])])
        t1_csv.append({"rank": R, "policy": "random", "rel_rmse_at_N_eq_R_pct": 100 * r[k100],
                       "best_rel_rmse_pct": 100 * min(r.values()), "best_N": min(r, key=r.get),
                       "shots_to_10pct": first, "projection_floor_pct": 100 * floor[R]})
        checks["random_100R_at_or_above_floor"][R] = bool(r[k100] >= floor[R])
        checks["qr_at_N_eq_R_at_or_above_floor"][R] = bool(qr[R]["qr"][R] >= floor[R])
    write_csv(OUT / "table1_policies.csv", t1_csv)
    t1_md = md_table(["R", "policy", "rel. RMSE % at N=R", "best % (N)", "pixels/shots to 10%", "floor %"],
                     t1_rows)

    # ---------------- Table 2: equal sensed-pixel counts ----------------
    t2_rows, t2_csv = [], []
    for p in (100, 200):
        for R in RANKS:
            if p > R:
                continue  # QR picks are defined only up to N = R
            q = qr[R]["qr"][p]
            rr = rnd[R].get(p)
            winner = "n/a" if rr is None else ("QR" if q < rr else "random")
            t2_rows.append([p, R, pct(q), pct(rr), winner])
            t2_csv.append({"pixels": p, "rank": R, "qr_pct": 100 * q,
                           "random_pct": None if rr is None else 100 * rr, "lower_error": winner})
    write_csv(OUT / "table2_equal_pixels.csv", t2_csv)
    t2_md = md_table(["sensed pixels", "R", "QR %", "random %", "lower error"], t2_rows)

    # ---------------- Check: R = 120 extension reproduces R = 120 for N <= 120 ----------------
    a = qr[120]
    b = {}
    with open(CUR / "depth_error_vs_shots_R120_B400.csv") as fh:
        for r in csv.DictReader(fh):
            if r["policy"] in POLICIES and int(r["shots"]) <= 120:
                b.setdefault(r["policy"], {})[int(r["shots"])] = float(r["rel_rmse_report554"])
    diffs = [abs(a[p][N] - b[p][N]) for p in POLICIES for N in a[p] if N in b[p]]
    checks["R120_B400_vs_R120_maxabs_N_le_120"] = float(max(diffs))

    # ---------------- Table 4: conditioning of the QR picks at N = R ----------------
    basis = np.load(FD / "depth_basis.npy", mmap_mode="r")
    rep = set(int(x) for x in open(ROOT / "data/manifests/dformer_report_ids.txt").read().split())
    t4_rows, t4_csv = [], []
    for R in RANKS:
        parts = [np.load(CUR / f"curves_R{R}_chunk{c}of4.npz") for c in range(4)]
        ids = np.concatenate([p["ids"] for p in parts])
        seqs = np.concatenate([p["seqs"] for p in parts])
        conds, lmin = [], []
        for n, k in enumerate(ids):
            if int(k) not in rep:
                continue
            idx = seqs[n, 0, :R]
            if (idx < 0).any():
                continue
            Vs = np.asarray(basis[idx, :R], dtype=np.float64)
            s = np.linalg.svd(Vs, compute_uv=False)
            conds.append(s[0] / s[-1])
            lmin.append(s[-1] ** 2)
        conds, lmin = np.array(conds), np.array(lmin)
        t4_rows.append([R, len(conds), f"{np.median(conds):.3g}", f"{conds.max():.3g}",
                        f"{np.median(lmin):.3g}", f"{GAMMA:g}"])
        t4_csv.append({"rank": R, "frames": len(conds), "cond_median": float(np.median(conds)),
                       "cond_max": float(conds.max()), "lambda_min_median": float(np.median(lmin)),
                       "gamma": GAMMA})
    write_csv(OUT / "table4_conditioning.csv", t4_csv)
    t4_md = md_table(["R", "frames", "cond(V_s) median", "cond max", "lambda_min(V_s'V_s) median", "gamma"],
                     t4_rows)

    json.dump(checks, open(OUT / "table3_checks.json", "w"), indent=2)
    with open(OUT / "tables.md", "w") as fh:
        fh.write("## Table 1. Error at N = R and shots to 10% (report split, 554 frames)\n\n" + t1_md + "\n\n")
        fh.write("## Table 2. Equal sensed-pixel counts (relative RMSE, %)\n\n" + t2_md + "\n\n")
        fh.write("## Table 3. Checks\n\n```json\n" + json.dumps(checks, indent=2) + "\n```\n\n")
        fh.write("## Table 4. Conditioning of QR picks at N = R\n\n" + t4_md + "\n")

    # ---------------- Figure 1: error versus sensed pixels ----------------
    fig, ax = plt.subplots(figsize=(7.5, 4.9))
    cmap = plt.get_cmap("viridis")
    for i, R in enumerate(RANKS):
        c = cmap(i / (len(RANKS) - 1))
        q = qr[R]["qr"]
        ks = sorted(q)
        ax.plot(ks, [100 * q[k] for k in ks], "-", color=c, marker="o", ms=2.5, lw=1.2, label=f"QR, R={R}")
        r = rnd[R]
        ks = sorted(r)
        ax.plot(ks, [100 * r[k] for k in ks], "--", color=c, lw=1.0, label=f"random, R={R}")
    ax.axhline(100 * TARGET, color="k", lw=1, ls=":")
    ax.text(1.1, 100 * TARGET + 0.8, "10% target", fontsize=8)
    ax.set_xscale("log")
    ax.set_ylim(0, 60)
    ax.set_xlabel("sensed pixels per frame (QR: one pixel per shot; random: 100 x N)")
    ax.set_ylabel("relative depth RMSE (%)")
    ax.set_title("Depth reconstruction error vs. sensed pixels (NYU report split, 554 frames)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6.5, ncol=2, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "final_pixel_axis.png", dpi=130)
    plt.close(fig)

    # ---------------- Figure 2: rank sweep at N = R ----------------
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    qr_atR = [100 * qr[R]["qr"][R] for R in RANKS]
    rnd_100R = [100 * rnd[R][max(k for k in rnd[R] if k <= 100 * R)] for R in RANKS]
    ax.plot(RANKS, qr_atR, "o-", label="QR, N = R shots")
    ax.plot(RANKS, rnd_100R, "s--", label="random, 100 R pixels")
    ax.plot(RANKS, [100 * floor[R] for R in RANKS], "k:", label="projection floor (rank R)")
    ax.axhline(100 * TARGET, color="gray", lw=1, ls="-.", label="10% target")
    ax.set_xlabel("basis rank R")
    ax.set_ylabel("relative depth RMSE (%)")
    ax.set_title("Rank sweep at the budget N = R (report split)")
    ax.set_ylim(0, 25)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "final_rank_sweep.png", dpi=130)
    plt.close(fig)

    # ---------------- Figure 3: QR pivot map of one frame (R = N = 120) ----------------
    parts = [np.load(CUR / f"curves_R120_chunk{c}of4.npz") for c in range(4)]
    ids = np.concatenate([p["ids"] for p in parts])
    seqs = np.concatenate([p["seqs"] for p in parts])
    n0 = next(n for n, k in enumerate(ids) if int(k) in rep)
    k0 = int(ids[n0])
    with h5py.File(MAT, "r") as f:
        depth = np.asarray(f["depths"][k0]).T.astype(float)  # (480, 640), metres
    picks = seqs[n0, 0, :120]
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    im = ax.imshow(depth, cmap="gray")
    sc = ax.scatter(picks % W, picks // W, c=np.arange(len(picks)), cmap="plasma", s=14,
                    edgecolors="k", linewidths=0.3)
    cb = fig.colorbar(sc, ax=ax, fraction=0.04)
    cb.set_label("pivot order (0 = first shot)")
    cb.ax.tick_params(labelsize=7)
    ax.set_title(f"QR pivots, R = N = 120, NYU test frame {k0}")
    ax.set_axis_off()
    fig.colorbar(im, ax=ax, fraction=0.04).set_label("depth (m)")
    fig.tight_layout()
    fig.savefig(FIG / "final_pivot_map.png", dpi=130)
    plt.close(fig)

    print(t1_md)
    print()
    print(t2_md)
    print()
    print(t4_md)
    print()
    print(json.dumps(checks, indent=2))
    print("written", OUT, "and figures in", FIG)


if __name__ == "__main__":
    main()
