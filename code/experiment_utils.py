"""
Generic experiment runner shared by all algorithms, so that every method is
trained and tested on exactly the same splits:

  * primary  : five-fold spatially blocked cross-validation x seeds
               -> one out-of-fold prediction per sample and seed
  * secondary: stratified random 60/20/20 split x seeds (test set only)

An algorithm only has to provide
    fit_predict(ds, split, seed) -> {"prob": (len(split.test), C) array, ...}
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

import config as C
import data_utils as D
import metrics_utils as M


class Tee:
    """Write everything printed to the console also to a log file."""
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "w")
        self.stdout = sys.stdout

    def write(self, s):
        self.stdout.write(s); self.f.write(s); self.f.flush()

    def flush(self):
        self.stdout.flush(); self.f.flush()


def common_args(description: str, extra=None):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--quick", action="store_true", help="short smoke test (1 seed, few epochs)")
    p.add_argument("--seeds", type=int, nargs="*", default=None, help="override the seeds (default 0 1 2 3 4)")
    p.add_argument("--epochs", type=int, default=None, help="override the maximum number of epochs (default 200)")
    p.add_argument("--data-dir", default=None, help="dataset folder (default: ../dataset)")
    p.add_argument("--results-dir", default=None, help="output folder (default: ../results)")
    p.add_argument("--protocols", nargs="*", default=["spatial", "random"],
                   choices=["spatial", "random"], help="evaluation protocols to run")
    if extra:
        extra(p)
    args = p.parse_args()
    if args.quick:
        C.apply_quick_mode()
    if args.data_dir:
        C.set_dataset_dir(args.data_dir)
    if args.results_dir:
        C.set_results_dir(args.results_dir)
    if args.seeds:
        C.SEEDS = list(args.seeds)
    if args.epochs:
        C.MAX_EPOCHS = args.epochs
    return args


def out_dir(name: str) -> Path:
    d = C.RESULTS_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def run_algorithm(name: str, label: str, fit_predict, ds: D.Dataset, protocols=("spatial", "random"),
                  seeds=None, save=True, verbose=True) -> dict:
    """Run one algorithm under the requested protocols and save all standard outputs."""
    seeds = list(C.SEEDS if seeds is None else seeds)
    odir = out_dir(name) if save else None
    result = {"name": name, "label": label}

    # ------------------------------------------------------------ spatial CV
    if "spatial" in protocols:
        probs = np.zeros((len(seeds), ds.n, C.N_CLASSES), np.float32)
        fold_of = np.zeros(ds.n, int)
        extras, t_train, t_inf, n_inf = [], 0.0, 0.0, 0
        for si, seed in enumerate(seeds):
            for sp in D.spatial_folds(ds, seed=seed):
                t0 = time.time()
                out = fit_predict(ds, sp, seed)
                t_total = time.time() - t0
                probs[si, sp.test] = out["prob"]
                fold_of[sp.test] = sp.fold
                t_train += out.get("train_time", t_total)
                t_inf += out.get("infer_time", 0.0); n_inf += len(sp.test)
                extras.append({"seed": seed, "fold": sp.fold, "test": sp.test,
                               **{k: v for k, v in out.items() if k not in ("prob",)}})
                if verbose:
                    f1 = M.metrics_from_pred(ds.y[sp.test], out["prob"].argmax(1))["macro_f1"]
                    print(f"  [{label}] seed {seed} fold {sp.fold}: train {len(sp.train)}, "
                          f"val {len(sp.val)}, test {len(sp.test)} (buffer removed "
                          f"{sp.n_buffer_removed}) -> fold macro-F1 {f1:.2f}  ({t_total:.1f}s)")
        res = M.evaluate_seeds(ds.y, probs)
        res["train_time_h_per_seed"] = t_train / len(seeds) / 3600.0
        res["inference_ms_per_sample"] = 1000.0 * t_inf / max(n_inf, 1)
        result.update(spatial=res, oof_probs=probs, fold=fold_of, extras=extras)
        if save:
            np.savez_compressed(odir / "oof_spatial.npz", probs=probs, y=ds.y, fold=fold_of,
                                sample_id=ds.df["sample_id"].to_numpy(), seeds=np.array(seeds),
                                season=ds.df["season"].to_numpy())
            M.save_json({k: v for k, v in res.items()}, odir / "metrics_spatial.json")
            M.write_table(M.perclass_table(res), odir / "table_perclass_spatial",
                          f"{label}: per-class results, spatially blocked CV")
            M.write_table(__import__("pandas").DataFrame([M.summary_row(label, res)]),
                          odir / "table_overall_spatial", f"{label}: overall results, spatially blocked CV")
            M.plot_confusion(res["cm_row_normalised_pct"], f"{label} (spatially blocked CV)",
                             odir / "fig_confusion_matrix_spatial.png")
            M.plot_pr_curves(ds.y, {label: probs.mean(0)}, odir / "fig_pr_curves_spatial.png")
            M.write_consistency_report(label, res, odir / "consistency_report.txt")
        if verbose:
            print(f"[{label}] SPATIAL CV  OA {res['OA']:.2f} ± {res['OA_sd']:.2f} | kappa "
                  f"{res['kappa']:.4f} | macro-F1 {res['macro_f1']:.2f} ± {res['macro_f1_sd']:.2f}")

    # ------------------------------------------------------------ random split
    if "random" in protocols:
        r_probs, r_tests, per_seed = [], [], []
        for seed in seeds:
            sp = D.random_split(ds, seed)
            out = fit_predict(ds, sp, seed)
            r_probs.append(out["prob"]); r_tests.append(sp.test)
            per_seed.append(M.metrics_from_pred(ds.y[sp.test], out["prob"].argmax(1)))
            if verbose:
                print(f"  [{label}] random split seed {seed}: OA {per_seed[-1]['OA']:.2f}, "
                      f"macro-F1 {per_seed[-1]['macro_f1']:.2f}")
        rres = {k: float(np.mean([m[k] for m in per_seed])) for k in ["OA", "kappa", "macro_f1", "precision", "recall"]}
        rres.update({k + "_sd": float(np.std([m[k] for m in per_seed])) for k in ["OA", "macro_f1"]})
        result["random"] = rres
        if save:
            np.savez_compressed(odir / "random_split.npz", y=ds.y, seeds=np.array(seeds),
                                **{f"test_seed{s}": t for s, t in zip(seeds, r_tests)},
                                **{f"prob_seed{s}": p for s, p in zip(seeds, r_probs)})
            M.save_json(rres, odir / "metrics_random.json")
        if verbose:
            print(f"[{label}] RANDOM SPLIT OA {rres['OA']:.2f} ± {rres['OA_sd']:.2f} | "
                  f"macro-F1 {rres['macro_f1']:.2f} ± {rres['macro_f1_sd']:.2f}")
    return result


def standardised(ds: D.Dataset, split: D.Split, X=None):
    X = ds.X if X is None else X
    st = D.Standardiser().fit(X[split.train])
    return st.transform(X[split.train]), st.transform(X[split.val]), st.transform(X[split.test])


def dl_fit_predict(build_model, train_kwargs=None, save_dir=None):
    """fit_predict for (B, T, F) deep models: standardise on the training partition, train with
    early stopping on validation macro-F1 (train_utils.train_model), predict the test partition."""
    import torch
    import train_utils as T

    def fit_predict(ds: D.Dataset, sp: D.Split, seed: int) -> dict:
        st = D.Standardiser().fit(ds.X[sp.train])
        Xtr, Xva, Xte = st.transform(ds.X[sp.train]), st.transform(ds.X[sp.val]), st.transform(ds.X[sp.test])
        T.set_seed(seed)
        model = build_model()
        T.xavier_init(model)
        r = T.train_model(model, Xtr, ds.y[sp.train], Xva, ds.y[sp.val], seed, T.TrainConfig(**(train_kwargs or {})))
        prob, t_inf = T.predict_proba(model, Xte)
        if save_dir is not None and sp.fold is not None and seed == C.SEEDS[0]:
            save_dir.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "mu": st.mu, "sd": st.sd, "fold": sp.fold},
                       save_dir / f"fold{sp.fold}.pt")
        return {"prob": prob, "train_time": r["train_time"], "infer_time": t_inf,
                "best_val_f1": r["best_val_f1"], "history": r["history"]}
    return fit_predict


def save_dl_complexity(model, odir, extra=None):
    import torch
    import train_utils as T
    model = model.to(T.DEVICE)
    ex = torch.zeros(1, C.T_STEPS, len(C.FEATURES), device=T.DEVICE)
    info = {"params": T.count_parameters(model), "flops_per_sample": T.flops_per_sample(model, ex),
            "param_memory_mb": T.param_memory_mb(model), **(extra or {})}
    M.save_json(info, odir / "complexity.json")
    print(f"parameters: {info['params'] / 1e6:.3f} M | FLOPs/sample: {(info['flops_per_sample'] or 0) / 1e6:.2f} M")
    return info
