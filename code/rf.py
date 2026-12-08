"""
Baseline: Random Forest (Haq et al., 2022 setting) -- 200 trees, Gini criterion,
feature-importance-based feature selection.

Input  : the flattened multi-temporal feature matrix (8 dates x 10 features = 80 features)
Feature selection (inside every training partition, never using test data):
         a first forest ranks the features by Gini importance; the smallest set that
         reaches 95 % of the cumulative importance is kept and the final forest is
         trained on it.
Protocols: five-fold spatially blocked CV x seeds (primary), random 60/20/20 x seeds (secondary)

Run:    python rf.py            (python rf.py --quick for a smoke test)
Output: ../results/rf/
"""
from __future__ import annotations

import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier

import config as C
import data_utils as D
import experiment_utils as E
import metrics_utils as M

NAME, LABEL = "rf", "Random Forest"
N_TREES = 200
IMPORTANCE_COVERAGE = 0.95
FEATURE_NAMES = [f"T{t + 1}_{f}" for t in range(C.T_STEPS) for f in C.FEATURES]


def fit_predict(ds: D.Dataset, sp: D.Split, seed: int) -> dict:
    X = D.flat_features(ds.X)
    Xtr, ytr = X[sp.train], ds.y[sp.train]
    n_trees = 50 if C.QUICK else N_TREES
    t0 = time.time()
    ranker = RandomForestClassifier(n_estimators=n_trees, criterion="gini", n_jobs=-1, random_state=seed)
    ranker.fit(Xtr, ytr)
    imp = ranker.feature_importances_
    order = np.argsort(imp)[::-1]
    keep = order[: int(np.searchsorted(np.cumsum(imp[order]), IMPORTANCE_COVERAGE) + 1)]
    rf = RandomForestClassifier(n_estimators=n_trees, criterion="gini", n_jobs=-1, random_state=seed)
    rf.fit(Xtr[:, keep], ytr)
    t_train = time.time() - t0
    t0 = time.time()
    prob = rf.predict_proba(X[sp.test][:, keep])
    full = np.zeros((len(sp.test), C.N_CLASSES), np.float32)
    full[:, rf.classes_] = prob
    return {"prob": full, "train_time": t_train, "infer_time": time.time() - t0,
            "importance": imp, "n_selected": len(keep)}


def main():
    args = E.common_args("Random Forest baseline")
    odir = E.out_dir(NAME)
    sys.stdout = E.Tee(odir / "log.txt")
    ds = D.load_dataset()
    res = E.run_algorithm(NAME, LABEL, fit_predict, ds, protocols=args.protocols)
    if "spatial" in res:
        imp = np.mean([e["importance"] for e in res["extras"]], 0)
        nsel = [e["n_selected"] for e in res["extras"]]
        top = np.argsort(imp)[::-1][:20]
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.barh(range(len(top))[::-1], imp[top], color="#009E73")
        ax.set_yticks(range(len(top))[::-1]); ax.set_yticklabels([FEATURE_NAMES[i] for i in top], fontsize=8)
        ax.set_xlabel("Mean Gini importance"); ax.set_title(f"Random Forest: top-20 features "
                                                            f"(selected {np.mean(nsel):.0f} of {len(imp)} on average)",
                                                            fontsize=10)
        fig.tight_layout(); fig.savefig(odir / "fig_feature_importance.png", bbox_inches="tight"); plt.close(fig)
    M.save_json({"params": None, "n_trees": N_TREES, "criterion": "gini",
                 "importance_coverage": IMPORTANCE_COVERAGE}, odir / "complexity.json")
    print(f"Outputs: {odir}")


if __name__ == "__main__":
    main()
