"""
Figure 2: spatial distribution of the ground-truth samples after pixel de-duplication and
the five spatial blocks (groups of tehsils) of the cross-validation, with the buffer zone
of one example fold. Also writes the sample / fold statistics (Table 2 counts).

Run:    python spatial_split_map.py [--fold 3]
Output: ../results/data/
"""
from __future__ import annotations

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull

import config as C
import data_utils as D
import experiment_utils as E
import metrics_utils as M

BLOCK_COLOURS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9"]


def main():
    args = E.common_args("Figure 2: samples, spatial blocks and buffer",
                         extra=lambda p: p.add_argument("--fold", type=int, default=1, help="fold whose buffer is shown"))
    odir = E.out_dir("data")
    sys.stdout = E.Tee(odir / "log.txt")
    ds = D.load_dataset()
    df = ds.df
    x, yv = df["x_m"].to_numpy() / 1000, df["y_m"].to_numpy() / 1000
    sp = D.spatial_folds(ds, seed=C.SEEDS[0])[args.fold - 1]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 6), sharex=True, sharey=True)
    for k in range(C.N_CLASSES):
        m = ds.y == k
        a1.scatter(x[m], yv[m], s=2, color=C.CLASS_COLOURS[k], label=f"{C.CLASS_LABELS[k]} ({m.sum():,})", rasterized=True)
    a1.legend(markerscale=5, fontsize=8, loc="best", title=f"{ds.n:,} samples", title_fontsize=8)
    a1.set_title("(a) Ground-truth samples after pixel de-duplication", loc="left", fontsize=10)

    blocks = df["block"].to_numpy()
    for b in range(1, C.N_FOLDS + 1):
        m = blocks == b
        a2.scatter(x[m], yv[m], s=2, color=BLOCK_COLOURS[b - 1], alpha=0.5, rasterized=True)
        pts = np.c_[x[m], yv[m]]
        if len(pts) >= 3:
            try:
                h = ConvexHull(pts)
                poly = pts[np.r_[h.vertices, h.vertices[0]]]
                a2.plot(poly[:, 0], poly[:, 1], color=BLOCK_COLOURS[b - 1], lw=1.5)
            except Exception:
                pass
        a2.text(np.median(x[m]), np.median(yv[m]), f"Block {b}\n({m.sum():,})", ha="center", va="center",
                fontsize=9, fontweight="bold", bbox=dict(fc="white", alpha=0.7, lw=0))
    # buffer of the example fold: training-block samples removed because they lie within BUFFER_M
    rest = np.setdiff1d(np.where(blocks != args.fold)[0], np.r_[sp.train, sp.val])
    a2.scatter(x[rest], yv[rest], s=6, marker="x", color="red", lw=0.6,
               label=f"removed from training in fold {args.fold} ({C.BUFFER_M:.0f} m buffer / shared fields): {len(rest):,}")
    a2.legend(fontsize=8, loc="best")
    a2.set_title(f"(b) Five spatial blocks (tehsil groups); test block of fold {args.fold} with buffer",
                 loc="left", fontsize=10)
    for a in (a1, a2):
        a.set_xlabel("Easting (km)"); a.set_aspect("equal"); a.grid(alpha=0.3)
    a1.set_ylabel("Northing (km)")
    fig.tight_layout(); fig.savefig(odir / "fig_spatial_split_map.png", bbox_inches="tight"); plt.close(fig)

    # statistics
    s = D.save_data_summary(ds, odir)
    counts = pd.DataFrame({"Class": C.CLASS_LABELS,
                           "Samples": [int((ds.y == k).sum()) for k in range(C.N_CLASSES)]})
    counts["Share (%)"] = (100 * counts["Samples"] / ds.n).round(2)
    counts.loc[len(counts)] = ["Total", ds.n, 100.0]
    M.write_table(counts, odir / "table_class_distribution", "Samples per class after pixel de-duplication")
    if "tehsil" in df.columns:
        tb = df.groupby("block")["tehsil"].apply(lambda v: ", ".join(sorted(v.unique()))).reset_index()
        tb.to_csv(odir / "blocks_tehsils.csv", index=False)
        print(tb.to_string(index=False))
    print(counts.to_string(index=False))
    print(pd.DataFrame(s["folds"]).to_string(index=False))
    print(f"Outputs: {odir}")


if __name__ == "__main__":
    main()
