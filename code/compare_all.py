"""
Comparison of all methods from their saved out-of-fold predictions (run the seven
algorithm scripts first). Produces the cross-method tables and figures of the paper:

  table_protocol            random 60/20/20 vs spatially blocked CV, Delta     (Table 7)
  table_main_results        OA, kappa, macro P/R/F1, parameters                 (Table 8)
  table_perclass            per-class P/R/F1: DenseNet201+Meta, ASEN, TSGAN     (Table 9)
  table_significance        McNemar's test, TSGAN vs every baseline             (Table 8b)
  table_auprc               per-class AUPRC, ASEN vs TSGAN                      (Table 11)
  table_compute             parameters, training time, inference time           (Table 12)
  table_seasonal            Rabi / Kharif / combined OA and macro-F1             (Table 13)
  fig_pr_curves_tsgan_vs_asen.png                                               (Fig. 9)
  fig_confusion_matrices_all.png, fig_model_comparison.png
  consistency_report_all.txt  (identities macro-F1 = mean per-class F1, OA = weighted recall, ...)

Run:    python compare_all.py
Output: ../results/comparison/
"""
from __future__ import annotations

import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
import experiment_utils as E
import metrics_utils as M

METHODS = [("rf", "Random Forest"), ("svm", "SVM (RBF)"), ("densenet_meta", "DenseNet201 + Meta"),
           ("asen", "ASEN"), ("vanilla_transformer", "Vanilla Transformer"), ("gat_only", "GAT-only"),
           ("tsgan", "TSGAN (Ours)")]


def load(name):
    d = C.RESULTS_DIR / name
    f = d / "oof_spatial.npz"
    if not f.exists():
        return None
    z = np.load(f, allow_pickle=True)
    out = {"probs": z["probs"], "y": z["y"], "seeds": list(z["seeds"]), "season": z["season"],
           "sample_id": z["sample_id"]}
    for key, fn in [("spatial", "metrics_spatial.json"), ("random", "metrics_random.json"),
                    ("complexity", "complexity.json")]:
        p = d / fn
        out[key] = json.loads(p.read_text()) if p.exists() else None
    return out


def main():
    E.common_args("Compare all methods (reads ../results/<method>/)")
    odir = E.out_dir("comparison")
    sys.stdout = E.Tee(odir / "log.txt")
    res = {}
    for name, label in METHODS:
        r = load(name)
        if r is None:
            print(f"[skip] {label}: no results in {C.RESULTS_DIR / name} (run python {name}.py first)")
        else:
            res[label] = r
    if not res:
        raise SystemExit("No results found. Run the algorithm scripts first (or python run_all.py).")
    ref = next(iter(res.values()))
    for lab, r in res.items():
        if not np.array_equal(r["y"], ref["y"]) or not np.array_equal(r["sample_id"], ref["sample_id"]):
            raise SystemExit(f"[ERROR] {lab} was evaluated on a different dataset; re-run all methods.")
    y, season = ref["y"], ref["season"]
    tsgan = "TSGAN (Ours)"

    # ---------------- Table: main results ----------------
    rows = []
    for lab, r in res.items():
        s = r["spatial"]
        p = (r["complexity"] or {}).get("params")
        rows.append({**M.summary_row(lab, s), "Params (M)": f"{p / 1e6:.2f}" if p else "---"})
    main_t = pd.DataFrame(rows)
    M.write_table(main_t, odir / "table_main_results", "Overall performance, five-fold spatially blocked CV")
    print("\nMain results (spatially blocked CV)\n" + main_t.to_string(index=False))

    # ---------------- Table: protocol ----------------
    rows = []
    for lab, r in res.items():
        s, q = r["spatial"], r["random"]
        if q is None:
            continue
        rows.append({"Method": lab, "Random OA (%)": M.fmt(q["OA"], q["OA_sd"]),
                     "Random Macro F1 (%)": M.fmt(q["macro_f1"], q["macro_f1_sd"]),
                     "Spatial OA (%)": M.fmt(s["OA"], s["OA_sd"]),
                     "Spatial Macro F1 (%)": M.fmt(s["macro_f1"], s["macro_f1_sd"]),
                     "Delta OA (pp)": round(q["OA"] - s["OA"], 2),
                     "Delta Macro F1 (pp)": round(q["macro_f1"] - s["macro_f1"], 2)})
    if rows:
        t = pd.DataFrame(rows)
        M.write_table(t, odir / "table_protocol", "Random 60/20/20 split vs spatially blocked CV")
        print("\nProtocol comparison\n" + t.to_string(index=False))

    # ---------------- Table: per class ----------------
    cols = {}
    for lab in ["DenseNet201 + Meta", "ASEN", tsgan]:
        if lab in res:
            s = res[lab]["spatial"]
            for key, short in [("per_class_precision", "P"), ("per_class_recall", "R"), ("per_class_f1", "F1")]:
                cols[f"{lab} {short}"] = list(np.round(s[key], 2)) + [round(s[{"P": "precision", "R": "recall",
                                                                                 "F1": "macro_f1"}[short]], 2)]
    if cols:
        t = pd.DataFrame({"Class": C.CLASS_LABELS + ["Macro Avg"], **cols})
        M.write_table(t, odir / "table_perclass", "Per-class P/R/F1 (%), spatially blocked CV, mean over seeds")
        print("\nPer-class results\n" + t.to_string(index=False))

    # ---------------- Table: McNemar ----------------
    if tsgan in res:
        tp = res[tsgan]["probs"]
        mi = M.median_seed(tp, y)
        seed_val = res[tsgan]["seeds"][mi]
        pa = tp[mi].argmax(1)
        rows = []
        for lab, r in res.items():
            if lab == tsgan:
                continue
            j = r["seeds"].index(seed_val) if seed_val in r["seeds"] else M.median_seed(r["probs"], y)
            mc = M.mcnemar(y, pa, r["probs"][j].argmax(1))
            rows.append({"Comparison": f"TSGAN vs. {lab}", "b (TSGAN correct only)": mc["b"],
                         "c (baseline correct only)": mc["c"], "McNemar chi2": round(mc["chi2"], 1),
                         "p-value": "<0.001" if mc["p"] < 0.001 else f"{mc['p']:.3f}",
                         "Significant (p<0.05)?": "Yes" if mc["p"] < 0.05 else "No"})
        if rows:
            t = pd.DataFrame(rows)
            M.write_table(t, odir / "table_significance",
                          f"McNemar's test (continuity-corrected), out-of-fold predictions of seed {seed_val} "
                          f"(median TSGAN seed)")
            print("\nMcNemar's test\n" + t.to_string(index=False))

    # ---------------- Table: AUPRC ----------------
    if tsgan in res and "ASEN" in res:
        a, b = np.array(res["ASEN"]["spatial"]["auprc_per_class"]), np.array(res[tsgan]["spatial"]["auprc_per_class"])
        t = pd.DataFrame({"Class": C.CLASS_LABELS + ["Macro Avg"],
                          "ASEN AUPRC": list(np.round(a, 3)) + [round(a.mean(), 3)],
                          "TSGAN AUPRC": list(np.round(b, 3)) + [round(b.mean(), 3)],
                          "Difference": list(np.round(b - a, 3)) + [round(b.mean() - a.mean(), 3)]})
        M.write_table(t, odir / "table_auprc", "AUPRC by class, spatially blocked CV")
        print("\nAUPRC\n" + t.to_string(index=False))
        M.plot_pr_curves(y, {"TSGAN": res[tsgan]["probs"].mean(0), "ASEN": res["ASEN"]["probs"].mean(0)},
                         odir / "fig_pr_curves_tsgan_vs_asen.png")

    # ---------------- Table: computational cost ----------------
    rows = []
    for lab, r in res.items():
        p = (r["complexity"] or {}).get("params")
        rows.append({"Method": lab, "Params (M)": f"{p / 1e6:.2f}" if p else "---",
                     "Train Time (h per seed)": round(r["spatial"].get("train_time_h_per_seed", float("nan")), 3),
                     "Inference (ms/sample)": round(r["spatial"].get("inference_ms_per_sample", float("nan")), 3)})
    t = pd.DataFrame(rows)
    M.write_table(t, odir / "table_compute", "Computational cost (measured on this machine)")
    print("\nComputational cost\n" + t.to_string(index=False))

    # ---------------- Table: seasonal ----------------
    rows = []
    for lab, r in res.items():
        sm = M.season_metrics(y, r["probs"], season)
        rows.append({"Method": lab, "Rabi OA (%)": round(sm["rabi"]["OA"], 2),
                     "Rabi Macro F1 (%)": round(sm["rabi"]["macro_f1"], 2),
                     "Kharif OA (%)": round(sm["kharif"]["OA"], 2), "Kharif Macro F1 (%)": round(sm["kharif"]["macro_f1"], 2),
                     "Combined OA (%)": round(sm["all"]["OA"], 2), "Combined Macro F1 (%)": round(sm["all"]["macro_f1"], 2)})
    t = pd.DataFrame(rows)
    M.write_table(t, odir / "table_seasonal", "Season-specific performance, spatially blocked CV (mean over seeds)")
    print("\nSeasonal performance\n" + t.to_string(index=False))

    # ---------------- figures ----------------
    n = len(res)
    ncol = min(4, n); nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 4.3 * nrow), squeeze=False)
    for ax, (lab, r) in zip(axes.ravel(), res.items()):
        M.plot_confusion(r["spatial"]["cm_row_normalised_pct"], lab, None, ax=ax)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.tight_layout(); fig.savefig(odir / "fig_confusion_matrices_all.png", bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    labs = list(res.keys()); x = np.arange(len(labs))
    oa = [res[l]["spatial"]["OA"] for l in labs]; oas = [res[l]["spatial"]["OA_sd"] for l in labs]
    f1 = [res[l]["spatial"]["macro_f1"] for l in labs]; f1s = [res[l]["spatial"]["macro_f1_sd"] for l in labs]
    ax.bar(x - 0.2, oa, 0.4, yerr=oas, capsize=3, color="#0072B2", label="OA")
    ax.bar(x + 0.2, f1, 0.4, yerr=f1s, capsize=3, color="#D55E00", label="Macro-F1")
    ax.set_xticks(x); ax.set_xticklabels(labs, rotation=20, ha="right")
    ax.set_ylabel("Score (%)"); ax.set_ylim(max(0, min(f1 + oa) - 10), 100); ax.legend(); ax.grid(axis="y", alpha=0.3)
    ax.set_title("Spatially blocked CV (mean $\\pm$ s.d. over seeds)", fontsize=10)
    fig.tight_layout(); fig.savefig(odir / "fig_model_comparison.png", bbox_inches="tight"); plt.close(fig)

    lines = ["Consistency of every method's reported metrics", "=" * 60]
    for lab, r in res.items():
        c = r["spatial"]["consistency"]
        lines.append(f"{lab:22s} " + "  ".join(f"{k}: {'PASS' if v else 'FAIL'}" for k, v in c.items()))
    (odir / "consistency_report_all.txt").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    print(f"\nOutputs: {odir}")


if __name__ == "__main__":
    main()
