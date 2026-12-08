"""
Evaluation metrics, consistency checks, statistical tests and standard figures.

All metrics follow the definitions in the paper (Methods -> Evaluation Metrics):
  * for each seed, OA, Cohen's kappa and per-class P/R/F1 are computed from the
    confusion matrix of ALL out-of-fold predictions;
  * macro P/R/F1 are the unweighted means of the six per-class values;
  * values are reported as mean +/- s.d. over seeds.
The identities  macro-F1 = mean(per-class F1),  OA = sum_c p_c * recall_c  and
diag(row-normalised confusion matrix) = recall  are verified automatically.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.metrics import average_precision_score, cohen_kappa_score, confusion_matrix, precision_recall_curve

import config as C

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "savefig.dpi": 600,
                     "axes.spines.top": False, "axes.spines.right": False})


# ==========================================================================
# Basic metrics
# ==========================================================================
def metrics_from_pred(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    cm = confusion_matrix(y_true, y_pred, labels=range(C.N_CLASSES))
    tp = np.diag(cm).astype(float)
    prec = np.divide(tp, cm.sum(0), out=np.zeros_like(tp), where=cm.sum(0) > 0)
    rec = np.divide(tp, cm.sum(1), out=np.zeros_like(tp), where=cm.sum(1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    return {
        "OA": 100 * tp.sum() / cm.sum(),
        "kappa": cohen_kappa_score(y_true, y_pred, labels=list(range(C.N_CLASSES))),
        "precision": 100 * prec.mean(), "recall": 100 * rec.mean(), "macro_f1": 100 * f1.mean(),
        "per_class_precision": 100 * prec, "per_class_recall": 100 * rec, "per_class_f1": 100 * f1,
        "cm": cm,
    }


def auprc_per_class(y_true: np.ndarray, prob: np.ndarray) -> np.ndarray:
    return np.array([average_precision_score((y_true == k).astype(int), prob[:, k])
                     for k in range(C.N_CLASSES)])


def evaluate_seeds(y_true: np.ndarray, probs: np.ndarray) -> dict:
    """probs: (S, N, C) out-of-fold probabilities for S seeds."""
    per_seed = [metrics_from_pred(y_true, p.argmax(1)) for p in probs]
    au = np.array([auprc_per_class(y_true, p) for p in probs])
    res = {"n_samples": int(len(y_true)), "n_seeds": int(len(probs))}
    for key in ["OA", "kappa", "precision", "recall", "macro_f1"]:
        v = np.array([m[key] for m in per_seed])
        res[key] = float(v.mean()); res[key + "_sd"] = float(v.std(ddof=0))
    for key in ["per_class_precision", "per_class_recall", "per_class_f1"]:
        res[key] = np.mean([m[key] for m in per_seed], 0).tolist()
    cms = np.array([m["cm"] for m in per_seed], float)
    res["cm_counts_mean"] = cms.mean(0).tolist()
    rown = cms / cms.sum(2, keepdims=True)
    res["cm_row_normalised_pct"] = (100 * rown.mean(0)).tolist()
    res["auprc_per_class"] = au.mean(0).tolist()
    res["auprc_macro"] = float(au.mean(1).mean())
    res["per_seed"] = [{k: (float(m[k]) if np.ndim(m[k]) == 0 else None) for k in
                        ["OA", "kappa", "macro_f1"]} for m in per_seed]
    res["consistency"] = consistency_checks(y_true, per_seed)
    return res


def consistency_checks(y_true: np.ndarray, per_seed: list[dict]) -> dict:
    """The identities stated in the paper, checked for every seed."""
    p = np.bincount(y_true, minlength=C.N_CLASSES) / len(y_true)
    ok_f1 = all(abs(m["macro_f1"] - m["per_class_f1"].mean()) < 1e-9 for m in per_seed)
    ok_oa = all(abs(m["OA"] - (p * m["per_class_recall"]).sum()) < 1e-6 for m in per_seed)
    ok_cm = all(np.allclose(100 * np.diag(m["cm"]) / m["cm"].sum(1), m["per_class_recall"])
                for m in per_seed)
    return {"macroF1_equals_mean_perclass_F1": ok_f1,
            "OA_equals_frequency_weighted_recall": ok_oa,
            "confusion_diagonal_equals_recall": ok_cm}


# ==========================================================================
# McNemar's test (paired per-sample correctness)
# ==========================================================================
def mcnemar(y_true, pred_a, pred_b, correction: bool = True) -> dict:
    a_ok, b_ok = pred_a == y_true, pred_b == y_true
    b = int(np.sum(a_ok & ~b_ok))       # A correct, B wrong
    c = int(np.sum(~a_ok & b_ok))       # A wrong,  B correct
    if b + c == 0:
        return {"b": b, "c": c, "chi2": 0.0, "p": 1.0}
    stat = ((abs(b - c) - (1 if correction else 0)) ** 2) / (b + c)
    return {"b": b, "c": c, "chi2": float(stat), "p": float(chi2.sf(stat, 1))}


def median_seed(probs: np.ndarray, y_true: np.ndarray) -> int:
    oa = np.array([(p.argmax(1) == y_true).mean() for p in probs])
    return int(np.argsort(oa)[len(oa) // 2])


# ==========================================================================
# Saving tables
# ==========================================================================
def fmt(m, sd=None, nd=2):
    return f"{m:.{nd}f}" if sd is None else f"{m:.{nd}f} ± {sd:.{nd}f}"


def summary_row(name: str, r: dict) -> dict:
    return {"Method": name, "OA (%)": fmt(r["OA"], r["OA_sd"]), "Kappa": f"{r['kappa']:.4f}",
            "Precision (%)": fmt(r["precision"]), "Recall (%)": fmt(r["recall"]),
            "Macro F1 (%)": fmt(r["macro_f1"], r["macro_f1_sd"])}


def perclass_table(r: dict) -> pd.DataFrame:
    t = pd.DataFrame({"Class": C.CLASS_LABELS,
                      "Precision (%)": np.round(r["per_class_precision"], 2),
                      "Recall (%)": np.round(r["per_class_recall"], 2),
                      "F1 (%)": np.round(r["per_class_f1"], 2),
                      "AUPRC": np.round(r["auprc_per_class"], 3)})
    t.loc[len(t)] = ["Macro Avg", round(r["precision"], 2), round(r["recall"], 2),
                     round(r["macro_f1"], 2), round(r["auprc_macro"], 3)]
    return t


def write_table(df: pd.DataFrame, path_stem: Path, caption: str = ""):
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(str(path_stem) + ".csv", index=False)
    with open(str(path_stem) + ".tex", "w") as fh:
        fh.write(f"% {caption}\n")
        fh.write(df.to_latex(index=False, escape=False))


def save_json(obj, path: Path):
    def conv(o):
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, np.ndarray): return o.tolist()
        if isinstance(o, Path): return str(o)
        raise TypeError(type(o))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=conv)


# ==========================================================================
# Standard figures
# ==========================================================================
def plot_confusion(cm_pct: np.ndarray, title: str, path: Path, ax=None):
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(6.2, 5.2))
    cm_pct = np.asarray(cm_pct)
    im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
    for i in range(C.N_CLASSES):
        for j in range(C.N_CLASSES):
            v = cm_pct[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=9,
                    color="white" if v > 55 else "black", fontweight="bold" if i == j else None)
    ax.set_xticks(range(C.N_CLASSES)); ax.set_yticks(range(C.N_CLASSES))
    ax.set_xticklabels(C.CLASS_LABELS, rotation=40, ha="right"); ax.set_yticklabels(C.CLASS_LABELS)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
    if title:
        ax.set_title(title, fontsize=10)
    if own:
        plt.colorbar(im, ax=ax, fraction=0.046, label="Row-normalised share (%)")
        fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)
    return im


def plot_pr_curves(y_true: np.ndarray, prob_sets: dict, path: Path):
    """prob_sets: {model_name: (N, C) probabilities}; first model drawn solid, others dashed."""
    fig, axes = plt.subplots(2, 3, figsize=(11, 7), sharex=True, sharey=True)
    styles = ["-", "--", ":", "-."]
    for k, ax in enumerate(axes.ravel()):
        for m, (name, prob) in enumerate(prob_sets.items()):
            pr, rc, _ = precision_recall_curve((y_true == k).astype(int), prob[:, k])
            ap = average_precision_score((y_true == k).astype(int), prob[:, k])
            ax.plot(rc, pr, styles[m % 4], color=C.CLASS_COLOURS[k], lw=1.6, label=f"{name} {ap:.3f}")
        ax.set_title(f"({'abcdef'[k]}) {C.CLASS_LABELS[k]}", loc="left", fontsize=10)
        ax.set_ylim(0.0, 1.02); ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="lower left")
    for ax in axes[1]: ax.set_xlabel("Recall")
    for ax in axes[:, 0]: ax.set_ylabel("Precision")
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def write_consistency_report(name: str, r: dict, path: Path):
    lines = [f"Consistency report: {name}", "=" * 60,
             f"samples evaluated (out-of-fold): {r['n_samples']}, seeds: {r['n_seeds']}"]
    for k, v in r["consistency"].items():
        lines.append(f"{k:45s}: {'PASS' if v else 'FAIL'}")
    lines.append(f"OA = {r['OA']:.2f}  macro-F1 = {r['macro_f1']:.2f}  "
                 f"mean(per-class F1) = {np.mean(r['per_class_f1']):.2f}")
    path.write_text("\n".join(lines) + "\n")


# ==========================================================================
# Helpers shared by the experiment scripts
# ==========================================================================
def per_seed_summary(y_true: np.ndarray, probs: np.ndarray) -> dict:
    """mean and s.d. over seeds of OA, kappa, macro-F1, minority-class F1 (cotton, fallow)
    and wheat precision, computed from (S, N, C) out-of-fold probabilities."""
    ms = [metrics_from_pred(y_true, p.argmax(1)) for p in probs]
    i_cot, i_fal, i_wh = C.CLASSES.index("cotton"), C.CLASSES.index("fallow"), C.CLASSES.index("wheat")
    vals = {"OA": [m["OA"] for m in ms], "kappa": [m["kappa"] for m in ms],
            "macro_f1": [m["macro_f1"] for m in ms],
            "minority_f1": [(m["per_class_f1"][i_cot] + m["per_class_f1"][i_fal]) / 2 for m in ms],
            "wheat_precision": [m["per_class_precision"][i_wh] for m in ms]}
    out = {}
    for k, v in vals.items():
        out[k] = float(np.mean(v)); out[k + "_sd"] = float(np.std(v))
    return out


def season_metrics(y_true: np.ndarray, probs: np.ndarray, season: np.ndarray) -> dict:
    """OA and macro-F1 per season (mean over seeds). Macro-F1 is averaged over the classes
    that occur in the season's reference labels."""
    from sklearn.metrics import f1_score
    out = {}
    for s in ["rabi", "kharif", "all"]:
        idx = np.arange(len(y_true)) if s == "all" else np.where(np.char.lower(season.astype(str)) == s)[0]
        if len(idx) == 0:
            out[s] = {"OA": float("nan"), "macro_f1": float("nan"), "n": 0}
            continue
        labels = sorted(np.unique(y_true[idx]).tolist()) if s != "all" else list(range(C.N_CLASSES))
        oa, f1 = [], []
        for p in probs:
            pred = p[idx].argmax(1)
            oa.append(100 * np.mean(pred == y_true[idx]))
            f1.append(100 * f1_score(y_true[idx], pred, labels=labels, average="macro", zero_division=0))
        out[s] = {"OA": float(np.mean(oa)), "macro_f1": float(np.mean(f1)), "n": int(len(idx))}
    return out
