"""
Baseline: DenseNet201 + Meta-learner (multimodal stacking framework of Ramzan et al., 2023).

Base learner 1 : DenseNet201 (ImageNet weights when available) fine-tuned on an image patch
                 centred on each sample.
                 - if ../dataset/patches/<sample_id>.png exists for every sample, those patches
                   are used (recommended: Landsat false-colour NIR-Red-Green, e.g. composite T4);
                 - otherwise a "time-series image" is built from the sample's 8 x 10 feature
                   matrix so that the script still runs (a warning is printed).
Base learner 2 : gradient-boosted trees on the NDVI time series plus any meteorological
                 columns (met_*) of samples.csv.
Meta-learner   : SVM (RBF) trained on the validation partition's class probabilities of the
                 two base learners (stacking on held-out data, never on test data).
Protocols: five-fold spatially blocked CV x seeds (primary), random 60/20/20 x seeds (secondary)

Run:    python densenet_meta.py      (--quick for a smoke test)
Output: ../results/densenet_meta/
"""
from __future__ import annotations

import sys
import time
import warnings

import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.svm import SVC

import config as C
import data_utils as D
import experiment_utils as E
import metrics_utils as M
import train_utils as T

NAME, LABEL = "densenet_meta", "DenseNet201 + Meta"
PATCH_SIZE = 64
DN_EPOCHS, DN_PATIENCE, DN_BATCH, DN_LR = 15, 5, 64, 1e-4
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------
def load_patches(ds: D.Dataset, size: int) -> np.ndarray | None:
    """uint8 array (N, 3, size, size) from dataset/patches/<sample_id>.png, or None."""
    if not C.PATCHES_DIR.exists():
        return None
    from PIL import Image
    ids = ds.df["sample_id"].astype(str).tolist()
    files = [C.PATCHES_DIR / f"{i}.png" for i in ids]
    if not all(f.exists() for f in files):
        n_ok = sum(f.exists() for f in files)
        warnings.warn(f"patches/ found but only {n_ok}/{len(files)} samples have a patch -> not used")
        return None
    out = np.zeros((len(files), 3, size, size), np.uint8)
    for k, f in enumerate(files):
        im = Image.open(f).convert("RGB").resize((size, size), Image.BILINEAR)
        out[k] = np.asarray(im).transpose(2, 0, 1)
    return out


def timeseries_images(X: np.ndarray, size: int) -> np.ndarray:
    """Fallback input: the (T x F) matrix rendered as a 3-channel image
    (channel 1: standardised values, 2: change to the previous date, 3: deviation from the
    sample's temporal mean), each min-max scaled with fixed limits and resized to size x size."""
    Xs = (X - X.reshape(-1, X.shape[-1]).mean(0)) / (X.reshape(-1, X.shape[-1]).std(0) + 1e-6)
    d1 = np.diff(Xs, axis=1, prepend=Xs[:, :1])
    d2 = Xs - Xs.mean(1, keepdims=True)
    img = np.stack([Xs, d1, d2], 1)                                       # (N, 3, T, F)
    img = np.clip((img + 3) / 6, 0, 1)
    t = torch.as_tensor(img, dtype=torch.float32)
    t = F.interpolate(t, size=(size, size), mode="nearest")
    return (t.numpy() * 255).astype(np.uint8)


PATCH_DATE, PATCH_WINDOW, PATCH_GAIN = 3, 9, 2.5   # composite T4, 9 x 9 pixels, reflectance x 2.5


def patches_from_raster(refl: np.ndarray, size: int) -> np.ndarray:
    """Patches for wall-to-wall maps, in the format recommended for dataset/patches/:
    false colour NIR-Red-Green of composite T4, reflectance x 2.5 clipped to [0, 1],
    PATCH_WINDOW x PATCH_WINDOW pixels centred on each pixel, resized to size x size."""
    rgb = np.clip(np.stack([refl[PATCH_DATE, 3], refl[PATCH_DATE, 2], refl[PATCH_DATE, 1]]) * PATCH_GAIN, 0, 1)
    r = PATCH_WINDOW // 2
    pad = np.pad(rgb, ((0, 0), (r, r), (r, r)), mode="reflect")
    _, H, W = rgb.shape
    out = np.zeros((H * W, 3, size, size), np.uint8)
    k = 0
    for i in range(H):
        row = np.stack([pad[:, i:i + PATCH_WINDOW, j:j + PATCH_WINDOW] for j in range(W)])
        t = F.interpolate(torch.as_tensor(row, dtype=torch.float32), size=(size, size), mode="bilinear",
                          align_corners=False)
        out[k:k + W] = (t.numpy() * 255).round().astype(np.uint8)
        k += W
    return out


def meta_features(ds: D.Dataset, idx: np.ndarray) -> np.ndarray:
    ndvi = ds.X[idx][:, :, C.FEATURES.index("ndvi")]
    met = [c for c in ds.df.columns if c.startswith("met_")]
    return np.hstack([ndvi, ds.df.iloc[idx][met].to_numpy(float)]) if met else ndvi


# --------------------------------------------------------------------------
# DenseNet201 branch
# --------------------------------------------------------------------------
class DenseNetBranch(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        from torchvision.models import densenet201
        net = None
        if pretrained:
            import socket
            old = socket.getdefaulttimeout()
            socket.setdefaulttimeout(60)                                  # do not hang without internet
            try:
                from torchvision.models import DenseNet201_Weights
                net = densenet201(weights=DenseNet201_Weights.IMAGENET1K_V1)
                self.pretrained = True
            except Exception as ex:                                      # no internet / no cache
                warnings.warn(f"ImageNet weights for DenseNet201 unavailable ({type(ex).__name__}); "
                              f"training from random initialisation.")
            finally:
                socket.setdefaulttimeout(old)
        if net is None:
            net = densenet201(weights=None)
            self.pretrained = False
        net.classifier = nn.Linear(net.classifier.in_features, C.N_CLASSES)
        self.net = net

    def forward(self, x):
        x = x.float() / 255.0
        x = (x - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)
        return self.net(x)


_PRETRAINED_OK = None


def fit_predict_factory(images: np.ndarray, input_mode: str, save_dir):
    def fit_predict(ds: D.Dataset, sp: D.Split, seed: int) -> dict:
        global _PRETRAINED_OK
        t0 = time.time()
        # ---- base learner 1: DenseNet201 ----
        T.set_seed(seed)
        net = DenseNetBranch(pretrained=_PRETRAINED_OK is not False)
        _PRETRAINED_OK = net.pretrained
        cfg = T.TrainConfig(batch_size=DN_BATCH, lr=DN_LR, max_epochs=1 if C.QUICK else DN_EPOCHS,
                            patience=DN_PATIENCE, use_augmentation=False, eval_batch_size=256)
        r = T.train_model(net, images[sp.train], ds.y[sp.train], images[sp.val], ds.y[sp.val], seed, cfg)
        p1_val, _ = T.predict_proba(net, images[sp.val], 256)
        # ---- base learner 2: NDVI time series + meteorology ----
        gb = HistGradientBoostingClassifier(max_iter=50 if C.QUICK else 300, learning_rate=0.05, random_state=seed)
        gb.fit(meta_features(ds, sp.train), ds.y[sp.train])
        p2_val = _full_proba(gb, meta_features(ds, sp.val))
        # ---- meta-learner: SVM on held-out (validation) base-learner probabilities ----
        meta = SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=seed)
        meta.fit(np.hstack([p1_val, p2_val]), ds.y[sp.val])
        t_train = time.time() - t0
        # ---- test ----
        t0 = time.time()
        p1, _ = T.predict_proba(net, images[sp.test], 256)
        p2 = _full_proba(gb, meta_features(ds, sp.test))
        prob = _full_proba(meta, np.hstack([p1, p2]))
        t_inf = time.time() - t0
        if save_dir is not None and sp.fold is not None and seed == C.SEEDS[0]:
            save_dir.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": net.state_dict(), "input_mode": input_mode, "patch_size": images.shape[-1],
                        "fold": sp.fold}, save_dir / f"fold{sp.fold}_densenet.pt")
            met_cols = [c for c in ds.df.columns if c.startswith("met_")]
            joblib.dump({"gb": gb, "meta": meta, "met_cols": met_cols,
                         "met_mean": ds.df.iloc[sp.train][met_cols].mean().to_numpy(float) if met_cols else None},
                        save_dir / f"fold{sp.fold}_meta.joblib")
        return {"prob": prob.astype(np.float32), "train_time": t_train, "infer_time": t_inf,
                "densenet_val_f1": r["best_val_f1"]}
    return fit_predict


def _full_proba(clf, X):
    p = clf.predict_proba(X)
    full = np.zeros((len(X), C.N_CLASSES), np.float32)
    full[:, clf.classes_] = p
    return full


def main():
    args = E.common_args("DenseNet201 + Meta-learner baseline")
    odir = E.out_dir(NAME)
    sys.stdout = E.Tee(odir / "log.txt")
    ds = D.load_dataset()
    size = 32 if C.QUICK else PATCH_SIZE
    images = load_patches(ds, size)
    input_mode = "patches"
    if images is None:
        warnings.warn("No image patches found in dataset/patches/: using time-series images as the "
                      "DenseNet201 input (see README.md).")
        images, input_mode = timeseries_images(ds.X, size), "timeseries_image"
    print(f"DenseNet201 input: {input_mode}, {images.shape}")
    net = DenseNetBranch(pretrained=False)
    n_params = T.count_parameters(net)
    flops = T.flops_per_sample(net, torch.zeros(1, 3, size, size, dtype=torch.uint8))
    res = E.run_algorithm(NAME, LABEL, fit_predict_factory(images, input_mode, odir / "models"), ds,
                          protocols=args.protocols)
    M.save_json({"params": n_params, "flops_per_sample": flops, "param_memory_mb": T.param_memory_mb(net),
                 "input_mode": input_mode, "patch_size": size, "imagenet_weights": bool(_PRETRAINED_OK),
                 "note": "parameter count of the DenseNet201 branch (the SVM and boosted trees are not counted)"},
                odir / "complexity.json")
    print(f"DenseNet201 parameters: {n_params / 1e6:.2f} M | ImageNet weights: {bool(_PRETRAINED_OK)}")
    print(f"Outputs: {odir}")


if __name__ == "__main__":
    main()
