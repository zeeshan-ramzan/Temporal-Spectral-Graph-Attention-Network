"""
Baseline: Support Vector Machine with RBF kernel, C = 10, gamma = 0.01.

Input  : flattened multi-temporal features (8 x 10 = 80), standardised with the mean and
         s.d. of the training partition only.
Class probabilities (needed for AUPRC and PR curves) are obtained with Platt scaling
(scikit-learn probability=True).
Protocols: five-fold spatially blocked CV x seeds (primary), random 60/20/20 x seeds (secondary)

Run:    python svm.py            (python svm.py --quick for a smoke test)
Output: ../results/svm/
"""
from __future__ import annotations

import sys
import time

import numpy as np
from sklearn.svm import SVC

import config as C
import data_utils as D
import experiment_utils as E
import metrics_utils as M

NAME, LABEL = "svm", "SVM (RBF)"
SVM_C, SVM_GAMMA = 10.0, 0.01


def fit_predict(ds: D.Dataset, sp: D.Split, seed: int) -> dict:
    Xtr, _, Xte = E.standardised(ds, sp)
    Xtr, Xte = D.flat_features(Xtr), D.flat_features(Xte)
    t0 = time.time()
    clf = SVC(kernel="rbf", C=SVM_C, gamma=SVM_GAMMA, probability=True,
              cache_size=2000, random_state=seed)
    clf.fit(Xtr, ds.y[sp.train])
    t_train = time.time() - t0
    t0 = time.time()
    prob = clf.predict_proba(Xte)
    full = np.zeros((len(sp.test), C.N_CLASSES), np.float32)
    full[:, clf.classes_] = prob
    return {"prob": full, "train_time": t_train, "infer_time": time.time() - t0,
            "n_support": int(clf.n_support_.sum())}


def main():
    args = E.common_args("SVM (RBF) baseline")
    odir = E.out_dir(NAME)
    sys.stdout = E.Tee(odir / "log.txt")
    ds = D.load_dataset()
    res = E.run_algorithm(NAME, LABEL, fit_predict, ds, protocols=args.protocols)
    nsv = [e["n_support"] for e in res.get("extras", [])]
    M.save_json({"params": None, "C": SVM_C, "gamma": SVM_GAMMA,
                 "mean_support_vectors": float(np.mean(nsv)) if nsv else None}, odir / "complexity.json")
    print(f"Outputs: {odir}")


if __name__ == "__main__":
    main()
