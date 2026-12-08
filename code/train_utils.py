"""
Training utilities shared by all deep-learning models (TSGAN, Vanilla
Transformer, GAT-only, DenseNet201 branch, ASEN meta-learner):

  * class-weighted cross-entropy (inverse class frequency, normalised to sum to C)
  * minority oversampling (WeightedRandomSampler, pi_c ~ p_c ** 0.25 -> 15-18 % per batch)
  * augmentation: Gaussian noise (sigma 0.01, p 0.3), temporal dropout (p 0.1),
    spectral band dropout (p 0.05) -- training batches only
  * AdamW (lr 1e-3, weight decay 5e-4) + cosine annealing with warm restarts
  * early stopping on validation macro-F1 (patience 15, at most 200 epochs)
  * mixed precision (AMP) on CUDA GPUs
(Methods: Implementation Details, Data Augmentation Strategy, Class Imbalance Handling)
"""
from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

import config as C

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------
# Class imbalance
# --------------------------------------------------------------------------
def class_frequencies(y: np.ndarray) -> np.ndarray:
    cnt = np.bincount(y, minlength=C.N_CLASSES).astype(float)
    return cnt / cnt.sum()


def class_weights(y: np.ndarray, dist: np.ndarray | None = None) -> np.ndarray:
    """Inverse class frequency normalised to sum to the number of classes.
    `dist` lets the weights be recomputed on a resampled distribution."""
    p = class_frequencies(y) if dist is None else np.asarray(dist, float)
    w = np.where(p > 0, 1.0 / np.maximum(p, 1e-12), 0.0)
    return w / w.sum() * C.N_CLASSES


def sampling_shares(y: np.ndarray, alpha: float = None) -> np.ndarray:
    """pi_c proportional to p_c ** alpha  (alpha = 0.25 -> each class 15-18 % of a batch)."""
    alpha = C.OVERSAMPLE_ALPHA if alpha is None else alpha
    p = class_frequencies(y)
    pi = np.where(p > 0, p ** alpha, 0.0)
    return pi / pi.sum()


def make_sampler(y: np.ndarray, seed: int, alpha: float = None) -> WeightedRandomSampler:
    pi = sampling_shares(y, alpha)
    p = class_frequencies(y)
    w_sample = (pi / np.maximum(p, 1e-12))[y]
    g = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(torch.as_tensor(w_sample, dtype=torch.double), num_samples=len(y),
                                 replacement=True, generator=g)


# --------------------------------------------------------------------------
# Augmentation (for (B, T, F) tensors)
# --------------------------------------------------------------------------
def augment(x: torch.Tensor) -> torch.Tensor:
    B, T, Fd = x.shape
    noise_on = (torch.rand(B, 1, 1, device=x.device) < C.AUG_NOISE_P).float()
    x = x + noise_on * torch.randn_like(x) * C.AUG_NOISE_SIGMA
    keep_t = (torch.rand(B, T, 1, device=x.device) >= C.AUG_TEMPORAL_DROP_P).float()
    keep_f = (torch.rand(B, 1, Fd, device=x.device) >= C.AUG_BAND_DROP_P).float()
    return x * keep_t * keep_f


# --------------------------------------------------------------------------
# Training loop
# --------------------------------------------------------------------------
@dataclass
class TrainConfig:
    batch_size: int = None
    lr: float = None
    weight_decay: float = None
    max_epochs: int = None
    patience: int = None
    use_class_weights: bool = True
    use_oversampling: bool = True
    recompute_weights_on_resampled: bool = False
    use_augmentation: bool = True
    aux_loss_weight: float = None          # lambda for model.aux_loss (ABIS L1); None -> C.ABIS_LAMBDA
    eval_batch_size: int = 2048
    history: list = field(default_factory=list)

    def resolve(self):
        self.batch_size = self.batch_size or C.BATCH_SIZE
        self.lr = self.lr or C.LEARNING_RATE
        self.weight_decay = C.WEIGHT_DECAY if self.weight_decay is None else self.weight_decay
        self.max_epochs = self.max_epochs or C.MAX_EPOCHS
        self.patience = self.patience or C.PATIENCE
        self.aux_loss_weight = C.ABIS_LAMBDA if self.aux_loss_weight is None else self.aux_loss_weight
        return self


def xavier_init(model: nn.Module):
    """Xavier initialisation of all weight matrices (Algorithm 1, line 1)."""
    for name, p in model.named_parameters():
        if p.dim() >= 2 and "embed" not in name:
            nn.init.xavier_uniform_(p)


def _as_tensor(X):
    """uint8 image arrays stay uint8 (the model rescales them); everything else -> float32."""
    return torch.as_tensor(X) if X.dtype == np.uint8 else torch.as_tensor(X, dtype=torch.float32)


@torch.no_grad()
def predict_proba(model: nn.Module, X: np.ndarray, batch_size: int = 2048) -> tuple[np.ndarray, float]:
    """Return softmax probabilities and the inference time (s) for all samples."""
    model.eval()
    out = []
    t0 = time.time()
    for s in range(0, len(X), batch_size):
        xb = _as_tensor(X[s:s + batch_size]).to(DEVICE)
        with torch.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
            logits = model(xb)
        out.append(torch.softmax(logits.float(), 1).cpu().numpy())
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    return (np.concatenate(out) if out else np.zeros((0, C.N_CLASSES), np.float32)), time.time() - t0


def train_model(model: nn.Module, Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray, yva: np.ndarray,
                seed: int, cfg: TrainConfig | None = None, verbose: bool = False) -> dict:
    """Train with early stopping on validation macro-F1; returns the best model and history."""
    cfg = (cfg or TrainConfig()).resolve()
    set_seed(seed)
    model.to(DEVICE)

    # loss weights
    if cfg.use_class_weights:
        dist = sampling_shares(ytr) if (cfg.recompute_weights_on_resampled and cfg.use_oversampling) else None
        w = torch.as_tensor(class_weights(ytr, dist), dtype=torch.float32, device=DEVICE)
    else:
        w = None
    ds = TensorDataset(_as_tensor(Xtr), torch.as_tensor(ytr, dtype=torch.long))
    sampler = make_sampler(ytr, seed) if cfg.use_oversampling else None
    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds, batch_size=cfg.batch_size, sampler=sampler, shuffle=sampler is None,
                        drop_last=len(ds) > cfg.batch_size, generator=None if sampler else g)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=C.COSINE_T0)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
    except (AttributeError, TypeError):                      # PyTorch < 2.3
        scaler = torch.cuda.amp.GradScaler(enabled=DEVICE.type == "cuda")

    best_f1, best_state, best_epoch, wait = -1.0, None, 0, 0
    hist = []
    t0 = time.time()
    n_batches = max(len(loader), 1)
    for epoch in range(cfg.max_epochs):
        model.train()
        tot = 0.0
        for i, (xb, yb) in enumerate(loader):
            xb, yb = xb.to(DEVICE, non_blocking=True), yb.to(DEVICE, non_blocking=True)
            if cfg.use_augmentation and xb.dim() == 3:
                xb = augment(xb)
            with torch.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
                logits = model(xb)
                loss = F.cross_entropy(logits.float(), yb, weight=w)
                aux = getattr(model, "aux_loss", None)
                if aux is not None and cfg.aux_loss_weight > 0:
                    loss = loss + cfg.aux_loss_weight * aux
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update()
            sched.step(epoch + i / n_batches)
            tot += float(loss.detach())
        pva, _ = predict_proba(model, Xva, cfg.eval_batch_size)
        f1 = 100 * f1_score(yva, pva.argmax(1), average="macro", labels=list(range(C.N_CLASSES)),
                            zero_division=0) if len(yva) else 0.0
        hist.append({"epoch": epoch + 1, "train_loss": tot / n_batches, "val_macro_f1": f1})
        if verbose:
            print(f"    epoch {epoch + 1:3d} loss {tot / n_batches:.4f} val macro-F1 {f1:.2f}")
        if f1 > best_f1:
            best_f1, best_epoch, wait = f1, epoch + 1, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= cfg.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return {"model": model, "history": hist, "best_val_f1": best_f1, "best_epoch": best_epoch,
            "train_time": time.time() - t0}


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def flops_per_sample(model: nn.Module, example: torch.Tensor) -> float | None:
    """Floating-point operations for one sample (torch.utils.flop_counter); None if unavailable."""
    try:
        from torch.utils.flop_counter import FlopCounterMode
        model.eval()
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            model(example.to(next(model.parameters()).device))
        return float(fc.get_total_flops()) / example.shape[0]
    except Exception:
        return None


def flops_by_module(model: nn.Module, example: torch.Tensor) -> dict:
    """FLOPs per top-level sub-module name (used for the TSGAN complexity table)."""
    try:
        from torch.utils.flop_counter import FlopCounterMode
        model.eval()
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            model(example.to(next(model.parameters()).device))
        out = {}
        for k, v in fc.get_flop_counts().items():
            if k.count(".") == 1:                     # direct children of the model only
                out[k.split(".")[1]] = float(sum(v.values())) / example.shape[0]
        return out
    except Exception:
        return {}


def param_memory_mb(model: nn.Module) -> float:
    return sum(p.numel() * p.element_size() for p in model.parameters()) / 2 ** 20
