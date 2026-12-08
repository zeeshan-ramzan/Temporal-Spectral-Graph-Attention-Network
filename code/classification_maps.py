"""
Figure 8: representative crop-type classification maps (reference imagery, field labels,
DenseNet201+Meta, ASEN, TSGAN) for subsets of the study area.

Input (optional): one file per subset in ../dataset/rasters/
    <name>.npz  with arrays
        refl   : float (8, 6, H, W)  surface reflectance, dates T1..T8 x bands blue..swir2
        labels : int   (H, W)        optional field-survey labels 1..6 (0 = no label)
        fold   : int                 optional spatial block (1..5) that contains the subset;
                                     the models trained WITHOUT that block are used
    or <name>.tif (needs the 'rasterio' package): 48 bands ordered T1_blue ... T8_swir2, plus an
        optional <name>_labels.tif and the block number in the file name, e.g. subsetA_fold3.tif
The fold models are saved by tsgan.py, asen.py and densenet_meta.py (first seed).

Run:    python classification_maps.py
Output: ../results/maps/
"""
from __future__ import annotations

import re
import sys
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

import config as C
import data_utils as D
import experiment_utils as E
import train_utils as T


def read_rasters():
    out = []
    if not C.RASTERS_DIR.exists():
        return out
    for f in sorted(C.RASTERS_DIR.glob("*.npz")):
        z = np.load(f)
        out.append({"name": f.stem, "refl": z["refl"].astype(np.float32),
                    "labels": z["labels"] if "labels" in z else None,
                    "fold": int(z["fold"]) if "fold" in z else None})
    tifs = [f for f in sorted(C.RASTERS_DIR.glob("*.tif")) if not f.stem.endswith("_labels")]
    if tifs:
        try:
            import rasterio
        except ImportError:
            warnings.warn("GeoTIFF rasters found but 'rasterio' is not installed (pip install rasterio).")
            return out
        for f in tifs:
            with rasterio.open(f) as src:
                a = src.read().astype(np.float32)
            if a.max() > 2:
                a = a * 0.0000275 - 0.2
            refl = a.reshape(C.T_STEPS, len(C.BANDS), *a.shape[1:])
            lab = None
            lf = f.with_name(f.stem + "_labels.tif")
            if lf.exists():
                with rasterio.open(lf) as src:
                    lab = src.read(1)
            m = re.search(r"fold(\d)", f.stem)
            out.append({"name": f.stem, "refl": refl, "labels": lab, "fold": int(m.group(1)) if m else None})
    return out


def raster_to_X(refl):
    Tn, B, H, W = refl.shape
    r = refl.transpose(2, 3, 0, 1).reshape(H * W, Tn, B)
    return np.concatenate([r, D.compute_indices(r)], -1).astype(np.float32), (H, W)


def false_colour(refl, t=3):
    rgb = np.stack([refl[t, 3], refl[t, 2], refl[t, 1]], -1)
    lo, hi = np.percentile(rgb, 2), np.percentile(rgb, 98)
    return np.clip((rgb - lo) / (hi - lo + 1e-9), 0, 1)


def predict_tsgan(X, fold):
    f = C.RESULTS_DIR / "tsgan" / "models" / f"fold{fold}.pt"
    if not f.exists():
        return None
    from tsgan import TSGAN
    ck = torch.load(f, map_location=T.DEVICE, weights_only=False)
    m = TSGAN(**ck["model_kwargs"]).to(T.DEVICE)
    m.load_state_dict(ck["state_dict"])
    Xs = ((X[:, ck["time_sel"]][:, :, ck["feat_idx"]] - ck["mu"]) / ck["sd"]).astype(np.float32)
    return T.predict_proba(m, Xs)[0].argmax(1)


def predict_asen(X, fold):
    f = C.RESULTS_DIR / "asen" / "models" / f"fold{fold}.joblib"
    if not f.exists():
        return None
    from asen import LEARNERS, AttentionMeta, engineered, proba, TOP_K
    ck = joblib.load(f)
    Xs = ((engineered(X) - ck["mu"]) / ck["sd"])[:, ck["sel"]]
    P = np.stack([proba(c, Xs) for c in ck["base"].values()], 1)
    meta = AttentionMeta(TOP_K, len(LEARNERS)).to(T.DEVICE)
    meta.load_state_dict(ck["meta_state"])
    return T.predict_proba(meta, np.hstack([Xs, P.reshape(len(P), -1)]).astype(np.float32))[0].argmax(1)


def predict_densenet(X, refl, fold):
    f = C.RESULTS_DIR / "densenet_meta" / "models" / f"fold{fold}_densenet.pt"
    g = C.RESULTS_DIR / "densenet_meta" / "models" / f"fold{fold}_meta.joblib"
    if not (f.exists() and g.exists()):
        return None
    from densenet_meta import DenseNetBranch, patches_from_raster, timeseries_images, _full_proba
    ck, mk = torch.load(f, map_location=T.DEVICE, weights_only=False), joblib.load(g)
    net = DenseNetBranch(pretrained=False).to(T.DEVICE)
    net.load_state_dict(ck["state_dict"])
    imgs = (patches_from_raster(refl, ck["patch_size"]) if ck["input_mode"] == "patches"
            else timeseries_images(X, ck["patch_size"]))
    p1 = T.predict_proba(net, imgs, 256)[0]
    feats = X[:, :, C.FEATURES.index("ndvi")]
    if mk["met_cols"]:
        feats = np.hstack([feats, np.tile(mk["met_mean"], (len(X), 1))])
    p2 = _full_proba(mk["gb"], feats)
    return _full_proba(mk["meta"], np.hstack([p1, p2])).argmax(1)


def main():
    E.common_args("Figure 8: classification maps")
    odir = E.out_dir("maps")
    sys.stdout = E.Tee(odir / "log.txt")
    rasters = read_rasters()
    if not rasters:
        msg = (f"No rasters found in {C.RASTERS_DIR}. Figure 8 needs one <name>.npz (or .tif) per map subset; "
               f"see the docstring of classification_maps.py and README.md.")
        print(msg); (odir / "README.txt").write_text(msg + "\n")
        return
    cmap = ListedColormap(["#FFFFFF"] + C.CLASS_COLOURS)
    rows = []
    for r in rasters:
        fold = r["fold"]
        if fold is None:
            warnings.warn(f"{r['name']}: no fold given -> models of fold 1 are used; "
                          f"give the block that contains the subset to avoid spatial leakage.")
            fold = 1
        X, (H, W) = raster_to_X(r["refl"])
        panels = [("(a) False colour (NIR-Red-Green)", false_colour(r["refl"]), None)]
        if r["labels"] is not None:
            panels.append(("(b) Field-survey labels", r["labels"], "lab"))
        for title, fn in [("DenseNet201+Meta", lambda: predict_densenet(X, r["refl"], fold)),
                          ("ASEN", lambda: predict_asen(X, fold)), ("TSGAN", lambda: predict_tsgan(X, fold))]:
            pred = fn()
            if pred is None:
                print(f"  {r['name']}: no saved {title} model for fold {fold} -> panel skipped")
                continue
            pm = pred.reshape(H, W) + 1
            if r["labels"] is not None:
                lab = r["labels"]; m = lab > 0
                acc = 100 * np.mean(pm[m] == lab[m]) if m.any() else float("nan")
                title = f"{title} (OA on labelled pixels {acc:.1f}%)"
            panels.append((title, pm, "lab"))
            np.save(odir / f"{r['name']}_{title.split()[0].lower()}.npy", pm.astype(np.uint8))
        rows.append((r["name"], fold, panels))
    ncol = max(len(p) for _, _, p in rows)
    fig, axes = plt.subplots(len(rows), ncol, figsize=(3.4 * ncol, 3.5 * len(rows)), squeeze=False)
    letters = "abcdefg"
    for i, (name, fold, panels) in enumerate(rows):
        for j in range(ncol):
            ax = axes[i, j]; ax.axis("off")
            if j >= len(panels):
                continue
            title, img, kind = panels[j]
            if kind == "lab":
                ax.imshow(img, cmap=cmap, vmin=0, vmax=C.N_CLASSES, interpolation="nearest")
            else:
                ax.imshow(img)
            clean = re.sub(r"^\(.\) ", "", title)
            ax.set_title(f"({letters[j]}) {clean}", fontsize=8, loc="left")
        axes[i, 0].text(-0.08, 0.5, f"{name}\n(block {fold})", transform=axes[i, 0].transAxes,
                        rotation=90, va="center", ha="right", fontsize=9)
    fig.legend(handles=[Patch(color=C.CLASS_COLOURS[k], label=C.CLASS_LABELS[k]) for k in range(C.N_CLASSES)],
               loc="lower center", ncol=C.N_CLASSES, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0.02, 0.05, 1, 1))
    fig.savefig(odir / "fig_classification_maps.png", bbox_inches="tight"); plt.close(fig)
    print(f"Outputs: {odir}")


if __name__ == "__main__":
    main()
