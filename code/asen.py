"""
Baseline: ASEN -- Attention-guided Stacked Ensemble Network (Ramzan et al., 2025).

1. Features   : the flattened 8 x 10 feature matrix plus temporal statistics of every
                feature (mean, s.d., minimum, maximum, amplitude) -> 130 features.
2. Selection  : SHAP values of a Random Forest fitted on the training partition (TreeExplainer,
                mean |SHAP| over classes and samples); the top-K features are kept
                (falls back to permutation importance if the 'shap' package is unavailable).
3. Base layer : Random Forest, Extra Trees, gradient-boosted trees, SVM (RBF) and an MLP.
                Their out-of-fold class probabilities on the training partition (3-fold,
                grouped by field) form the training data of the meta-learner; the base
                learners are then refitted on the whole training partition.
4. Meta layer : attention-guided meta-learner -- every base learner's probability vector is
                embedded, a query computed from the selected features attends over the base
                learners (softmax attention), and the attended representation is classified.
                Trained with early stopping on validation macro-F1.
Protocols: five-fold spatially blocked CV x seeds (primary), random 60/20/20 x seeds (secondary)

Run:    python asen.py      (--quick for a smoke test)
Output: ../results/asen/
"""
from __future__ import annotations

import sys
import time
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

import config as C
import data_utils as D
import experiment_utils as E
import metrics_utils as M
import train_utils as T

NAME, LABEL = "asen", "ASEN"
TOP_K = 40
INNER_FOLDS = 3
LEARNERS = ["RF", "ExtraTrees", "GBT", "SVM", "MLP"]
STATS = ["mean", "sd", "min", "max", "amplitude"]
FEATURE_NAMES = ([f"T{t + 1}_{f}" for t in range(C.T_STEPS) for f in C.FEATURES] +
                 [f"{s}_{f}" for s in STATS for f in C.FEATURES])


def engineered(X: np.ndarray) -> np.ndarray:
    st = [X.mean(1), X.std(1), X.min(1), X.max(1), X.max(1) - X.min(1)]
    return np.hstack([X.reshape(len(X), -1)] + st).astype(np.float32)


def shap_importance(Xtr, ytr, seed) -> tuple[np.ndarray, str]:
    rf = RandomForestClassifier(n_estimators=50 if C.QUICK else 100, n_jobs=-1, random_state=seed, max_depth=12)
    rf.fit(Xtr, ytr)
    rng = np.random.default_rng(seed)
    sub = Xtr[rng.choice(len(Xtr), min(len(Xtr), 200 if C.QUICK else 1000), replace=False)]
    try:
        import shap
        sv = shap.TreeExplainer(rf).shap_values(sub, check_additivity=False)
        sv = np.abs(np.asarray(sv))
        # shap returns (classes, n, f) or (n, f, classes) depending on the version
        imp = sv.mean(axis=tuple(i for i in range(sv.ndim) if sv.shape[i] != Xtr.shape[1]))
        return imp, "shap"
    except Exception as ex:
        warnings.warn(f"SHAP unavailable ({type(ex).__name__}: {ex}); using permutation importance.")
        from sklearn.inspection import permutation_importance
        ysub = rf.predict(sub)
        r = permutation_importance(rf, sub, ysub, n_repeats=3, random_state=seed, n_jobs=-1)
        return np.maximum(r.importances_mean, 0), "permutation"


def make_learners(seed):
    q = C.QUICK
    return {
        "RF": RandomForestClassifier(n_estimators=60 if q else 300, n_jobs=-1, random_state=seed),
        "ExtraTrees": ExtraTreesClassifier(n_estimators=60 if q else 300, n_jobs=-1, random_state=seed),
        "GBT": HistGradientBoostingClassifier(max_iter=50 if q else 300, learning_rate=0.05, random_state=seed),
        "SVM": SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=seed),
        "MLP": MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=60 if q else 300, early_stopping=True,
                             random_state=seed),
    }


def proba(clf, X):
    p = clf.predict_proba(X)
    full = np.zeros((len(X), C.N_CLASSES), np.float32)
    full[:, clf.classes_] = p
    return full


class AttentionMeta(nn.Module):
    """Input row = [selected features (K) | base-learner probabilities (M x C)]."""
    def __init__(self, k: int, m: int, hidden: int = 64, dropout: float = 0.1):
        super().__init__()
        self.k, self.m = k, m
        self.prob_proj = nn.Linear(C.N_CLASSES, hidden)
        self.learner_embed = nn.Parameter(0.1 * torch.randn(m, hidden))
        self.query = nn.Sequential(nn.Linear(k, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, C.N_CLASSES))
        self.last_att = None

    def forward(self, z):
        x, P = z[:, :self.k], z[:, self.k:].reshape(len(z), self.m, C.N_CLASSES)
        h = self.prob_proj(P) + self.learner_embed                         # (B, M, H)
        q = self.query(x)                                                  # (B, H)
        a = torch.softmax((h * q[:, None]).sum(-1) / h.shape[-1] ** 0.5, 1)  # attention over learners
        self.last_att = a.detach()
        ctx = (a[..., None] * h).sum(1)
        return self.head(torch.cat([ctx, q], 1))


def fit_predict_factory(save_dir):
    def fit_predict(ds: D.Dataset, sp: D.Split, seed: int) -> dict:
        t0 = time.time()
        Xall = engineered(ds.X)
        mu, sd = Xall[sp.train].mean(0), Xall[sp.train].std(0) + 1e-6
        Xs = (Xall - mu) / sd
        ytr = ds.y[sp.train]
        # 2. SHAP-based feature selection (training partition only)
        imp, method = shap_importance(Xs[sp.train], ytr, seed)
        sel = np.argsort(imp)[::-1][:TOP_K]
        Xtr, Xva, Xte = Xs[sp.train][:, sel], Xs[sp.val][:, sel], Xs[sp.test][:, sel]
        # 3. base learners: out-of-fold probabilities on the training partition (grouped by field)
        groups = ds.df["field_id"].to_numpy()[sp.train]
        n_inner = min(INNER_FOLDS, len(np.unique(groups)))
        oof = np.zeros((len(sp.train), len(LEARNERS), C.N_CLASSES), np.float32)
        for tr_i, va_i in GroupKFold(n_splits=n_inner).split(Xtr, ytr, groups):
            for m, (name, clf) in enumerate(make_learners(seed).items()):
                clf.fit(Xtr[tr_i], ytr[tr_i])
                oof[va_i, m] = proba(clf, Xtr[va_i])
        base = make_learners(seed)
        for clf in base.values():
            clf.fit(Xtr, ytr)
        P_va = np.stack([proba(c, Xva) for c in base.values()], 1)
        # 4. attention-guided meta-learner
        T.set_seed(seed)
        meta = AttentionMeta(TOP_K, len(LEARNERS))
        cfg = T.TrainConfig(batch_size=256, lr=3e-3, max_epochs=30 if C.QUICK else 200,
                            patience=10 if C.QUICK else 20, use_augmentation=False, aux_loss_weight=0.0)
        r = T.train_model(meta, np.hstack([Xtr, oof.reshape(len(oof), -1)]), ytr,
                          np.hstack([Xva, P_va.reshape(len(P_va), -1)]), ds.y[sp.val], seed, cfg)
        t_train = time.time() - t0
        t0 = time.time()
        P_te = np.stack([proba(c, Xte) for c in base.values()], 1)
        Z_te = np.hstack([Xte, P_te.reshape(len(P_te), -1)]).astype(np.float32)
        prob, _ = T.predict_proba(meta, Z_te)
        with torch.no_grad():
            meta.eval(); meta(torch.as_tensor(Z_te, device=T.DEVICE))
            att = meta.last_att.cpu().numpy()
        t_inf = time.time() - t0
        if save_dir is not None and sp.fold is not None and seed == C.SEEDS[0]:
            save_dir.mkdir(parents=True, exist_ok=True)
            joblib.dump({"mu": mu, "sd": sd, "sel": sel, "base": base,
                         "meta_state": meta.state_dict(), "fold": sp.fold}, save_dir / f"fold{sp.fold}.joblib")
        return {"prob": prob, "train_time": t_train, "infer_time": t_inf, "importance": imp,
                "importance_method": method, "learner_attention": att.mean(0),
                "base_test_f1": [M.metrics_from_pred(ds.y[sp.test], P_te[:, m].argmax(1))["macro_f1"]
                                 for m in range(len(LEARNERS))],
                "meta_params": T.count_parameters(meta),
                "mlp_params": int(sum(w.size for w in base["MLP"].coefs_) + sum(b.size for b in base["MLP"].intercepts_))}
    return fit_predict


def main():
    args = E.common_args("ASEN baseline (attention-guided stacked ensemble)")
    odir = E.out_dir(NAME)
    sys.stdout = E.Tee(odir / "log.txt")
    ds = D.load_dataset()
    res = E.run_algorithm(NAME, LABEL, fit_predict_factory(odir / "models"), ds, protocols=args.protocols)
    if "spatial" in res:
        ex = res["extras"]
        imp = np.mean([e["importance"] for e in ex], 0)
        top = np.argsort(imp)[::-1][:20]
        att = np.mean([e["learner_attention"] for e in ex], 0)
        bf1 = np.mean([e["base_test_f1"] for e in ex], 0)
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1.3, 1]})
        a1.barh(range(len(top))[::-1], imp[top], color="#CC79A7")
        a1.set_yticks(range(len(top))[::-1]); a1.set_yticklabels([FEATURE_NAMES[i] for i in top], fontsize=8)
        a1.set_xlabel(f"Mean |SHAP| ({ex[0]['importance_method']})"); a1.set_title("(a) Top-20 features", loc="left")
        a2.bar(LEARNERS, att, color="#56B4E9")
        for i, (a, f) in enumerate(zip(att, bf1)):
            a2.text(i, a + 0.005, f"{a:.2f}\n(F1 {f:.1f})", ha="center", fontsize=8)
        a2.set_ylabel("Mean attention weight"); a2.set_title("(b) Meta-learner attention over base learners", loc="left")
        fig.tight_layout(); fig.savefig(odir / "fig_shap_and_attention.png", bbox_inches="tight"); plt.close(fig)
        M.save_json({"params": int(ex[0]["meta_params"] + ex[0]["mlp_params"]),
                     "note": "trainable neural-network parameters (attention meta-learner + MLP base learner); "
                             "tree ensembles and the SVM are non-parametric and not counted",
                     "top_k": TOP_K, "learners": LEARNERS, "learner_attention": att.tolist(),
                     "base_learner_macro_f1": bf1.tolist()}, odir / "complexity.json")
    print(f"Outputs: {odir}")


if __name__ == "__main__":
    main()
