"""
TSGAN -- Temporal-Spectral Graph Attention Network (proposed method).

Everything that concerns the proposed architecture is in this single file:
  * the model (spectral graph with learnable adjacency, Eq. 5; two-layer four-head GAT,
    Eqs. 6-7; ABIS, Eqs. 8-10; sinusoidal positional encoding, Eq. 11; three-layer
    eight-head pre-norm transformer (GELU feed-forward) with [CLS] token; two-layer MLP head, Eq. 12;
    loss CE + lambda * ||s||_1, Eq. 13; Algorithm 1)
  * training and testing under the paper's protocols
        primary  : five-fold spatially blocked CV (out-of-fold predictions) x 5 seeds
        secondary: stratified random 60/20/20 split x 5 seeds
  * every TSGAN experiment, table and figure of the paper:
        main results, per-class results, confusion matrix, PR curves      (Tables 8, 9, 11; Figs 7, 9)
        ABIS band importance (overall and per class)                      (Fig 6, Table 15)
        learned graph topology                                            (Fig 4)
        temporal attention                                                (Fig 5)
        model complexity                                                  (Table 5, Table 14)
        hyper-parameter sensitivity (validation macro-F1)                 (Table 6)
        class-imbalance strategies                                        (Table 10)
        ablation study                                                    (Table 9 / ablation)
        error analysis                                                    (Table 12)
        seasonal performance                                              (Table 13)
        number of temporal observations                                   (Table 14 / Fig 10)

Run (from the code/ folder):
    python tsgan.py                      # everything (all seeds, all experiments)
    python tsgan.py --quick              # smoke test: 1 seed, 3 epochs
    python tsgan.py --experiments main ablation
Outputs: ../results/tsgan/
"""
from __future__ import annotations

import json
import math
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import cKDTree

import config as C
import data_utils as D
import experiment_utils as E
import metrics_utils as M
import train_utils as T

NAME, LABEL = "tsgan", "TSGAN"
ALL_EXPERIMENTS = ["main", "complexity", "ablation", "imbalance", "temporal", "sensitivity"]


# ==========================================================================
# 1. Model
# ==========================================================================
class LearnableAdjacency(nn.Module):
    """Eq. (5): A_ij = softmax_j( -||w_i - w_j||^2 / tau ), w_i learnable node vectors."""
    def __init__(self, n_nodes: int, emb: int = None, tau: float = None):
        super().__init__()
        self.adj_embed = nn.Parameter(0.1 * torch.randn(n_nodes, emb or C.ADJ_EMB))
        self.tau = tau or C.ADJ_TAU

    def forward(self) -> torch.Tensor:
        w = self.adj_embed
        d2 = ((w[:, None, :] - w[None, :, :]) ** 2).sum(-1)
        return torch.softmax(-d2 / self.tau, dim=1)


class GATLayer(nn.Module):
    """Graph attention layer (Velickovic et al., 2018), Eqs. (6)-(7), K heads concatenated.
    The learned adjacency enters as a prior: alpha_ij = softmax_j(e_ij + log A_ij)."""
    def __init__(self, in_dim: int, out_dim: int, heads: int, dropout: float):
        super().__init__()
        assert out_dim % heads == 0, "GAT output size must be divisible by the number of heads"
        self.h, self.dh = heads, out_dim // heads
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.a_src = nn.Parameter(torch.empty(heads, self.dh))
        self.a_dst = nn.Parameter(torch.empty(heads, self.dh))
        nn.init.xavier_uniform_(self.a_src); nn.init.xavier_uniform_(self.a_dst)
        self.res = nn.Linear(in_dim, out_dim, bias=False) if in_dim != out_dim else nn.Identity()
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, log_adj: torch.Tensor | None) -> torch.Tensor:
        G, Fn, _ = h.shape
        Wh = self.W(h).view(G, Fn, self.h, self.dh)
        e_src = (Wh * self.a_src).sum(-1)                         # a^T [W h_i || .]
        e_dst = (Wh * self.a_dst).sum(-1)                         # a^T [. || W h_j]
        e = F.leaky_relu(e_src[:, :, None, :] + e_dst[:, None, :, :], 0.2)   # (G, i, j, heads)
        if log_adj is not None:
            e = e + log_adj[None, :, :, None]
        alpha = self.drop(torch.softmax(e, dim=2))
        out = torch.einsum("gijh,gjhd->gihd", alpha, Wh).reshape(G, Fn, self.h * self.dh)
        return F.elu(out + self.res(h))


class EncoderLayer(nn.Module):
    """Transformer encoder layer with pre-norm residual blocks and a GELU feed-forward network
    (as drawn in Fig. 3); returns its (head-averaged) attention weights on request."""
    def __init__(self, d: int, heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d))
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.d1, self.d2 = nn.Dropout(dropout), nn.Dropout(dropout)

    def forward(self, x, need_weights: bool = False):
        h = self.n1(x)
        a, w = self.attn(h, h, h, need_weights=need_weights, average_attn_weights=True)
        x = x + self.d1(a)
        x = x + self.d2(self.ff(self.n2(x)))
        return x, w


def sinusoidal_pe(n_pos: int, d: int) -> torch.Tensor:
    """Eq. (11): PE(t, 2i) = sin(t / 10000^(2i/d)), PE(t, 2i+1) = cos(t / 10000^(2i/d))."""
    pe = torch.zeros(n_pos, d)
    pos = torch.arange(n_pos, dtype=torch.float32)[:, None]
    div = torch.exp(torch.arange(0, d, 2, dtype=torch.float32) * (-math.log(10000.0) / d))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class TSGAN(nn.Module):
    """
    Input  x: (B, T, F)  -- T temporal observations, F spectral features (6 bands + 4 indices)
    Output  : (B, C) class logits (softmax gives Eq. 12)

    Switches used by the ablation study:
        use_gat=False          -> 'w/o GAT (linear projection)'
        use_abis=False         -> 'w/o ABIS'
        temporal="mean"        -> 'w/o Temporal Transformer' (mean over time instead)
        time_idx / n_features  -> fewer dates / fewer features
    """
    def __init__(self, n_features: int = None, time_idx=None, gat_hidden=None, gat_heads: int = None,
                 d_model: int = None, n_layers: int = None, n_heads: int = None, d_ff: int = None,
                 dropout: float = None, use_gat: bool = True, use_abis: bool = True,
                 temporal: str = "transformer", n_classes: int = None):
        super().__init__()
        self.Fn = n_features or len(C.FEATURES)
        time_idx = list(time_idx or range(1, C.T_STEPS + 1))
        self.register_buffer("time_idx", torch.as_tensor(time_idx, dtype=torch.long), persistent=False)
        gat_hidden = list(gat_hidden or C.GAT_HIDDEN)
        gat_heads = gat_heads or C.GAT_HEADS
        d = d_model or C.D_MODEL
        n_layers = n_layers or C.N_LAYERS
        n_heads = n_heads or C.N_HEADS
        d_ff = d_ff or C.D_FF
        p = C.DROPOUT if dropout is None else dropout
        self.use_gat, self.use_abis, self.temporal = use_gat, use_abis, temporal
        self.dh = gat_hidden[-1]
        self.record = False                         # store ABIS scores / attention for analysis
        self.aux_loss = None

        # --- (ii) spectral graph module ---------------------------------------
        # node input: feature-specific linear embedding of the scalar value of each node
        self.node_embed_w = nn.Parameter(0.1 * torch.randn(self.Fn, C.NODE_EMB))
        self.node_embed_b = nn.Parameter(torch.zeros(self.Fn, C.NODE_EMB))
        if use_gat:
            self.adjacency = LearnableAdjacency(self.Fn)
            dims = [C.NODE_EMB] + gat_hidden
            self.gat = nn.ModuleList([GATLayer(dims[i], dims[i + 1], gat_heads, p) for i in range(len(gat_hidden))])
        else:
            self.adjacency = None
            self.gat = nn.Linear(C.NODE_EMB, self.dh)            # per-node linear projection
        self.gat_drop = nn.Dropout(p)

        # --- (iii) ABIS, Eqs. (8)-(10) ------------------------------------------
        self.abis = nn.Linear(self.Fn * self.dh, self.Fn) if use_abis else None

        # --- (iv) temporal module -----------------------------------------------
        self.input_proj = nn.Linear(self.Fn * self.dh, d)
        if temporal == "transformer":
            self.cls_embed = nn.Parameter(torch.zeros(1, 1, d))
            self.register_buffer("pe", sinusoidal_pe(C.T_STEPS + 1, d), persistent=False)
            self.encoder = nn.ModuleList([EncoderLayer(d, n_heads, d_ff, p) for _ in range(n_layers)])
            self.encoder_norm = nn.LayerNorm(d)                  # final norm of the pre-norm stack
        self.tok_drop = nn.Dropout(p)

        # --- (v) classification head, Eq. (12) ------------------------------------
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(p), nn.Linear(d, n_classes or C.N_CLASSES))

    def adjacency_matrix(self) -> torch.Tensor | None:
        return self.adjacency() if self.adjacency is not None else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, Tn, Fn = x.shape
        h = x[..., None] * self.node_embed_w + self.node_embed_b         # (B, T, F, E)
        h = h.reshape(B * Tn, Fn, -1)
        if self.use_gat:
            log_adj = torch.log(self.adjacency() + 1e-9)
            for layer in self.gat:
                h = self.gat_drop(layer(h, log_adj))
        else:
            h = self.gat_drop(F.elu(self.gat(h)))
        Z = h.view(B, Tn, Fn, self.dh)                                    # Z_t for every t

        if self.use_abis:
            u = Z.mean(1).reshape(B, -1)                                 # Eq. (8): vec(mean_t Z_t)
            s = torch.sigmoid(self.abis(u))                              # Eq. (9)
            Z = Z * s[:, None, :, None]                                  # Eq. (10): diag(s) Z_t
            self.aux_loss = s.abs().sum(1).mean()                        # ||s||_1 in Eq. (13)
            if self.record:
                self.last_s = s.detach().float()
        else:
            self.aux_loss = None

        tok = self.tok_drop(self.input_proj(Z.reshape(B, Tn, -1)))      # (B, T, d)
        if self.temporal == "transformer":
            tok = tok + self.pe[self.time_idx][None].to(tok.dtype)
            seq = torch.cat([self.cls_embed.expand(B, -1, -1).to(tok.dtype), tok], 1)
            for i, layer in enumerate(self.encoder):
                seq, w = layer(seq, need_weights=self.record and i == 0)
                if self.record and i == 0:                               # first-layer [CLS] -> time
                    a = w[:, 0, 1:].float()
                    self.last_attn = (a / a.sum(1, keepdim=True).clamp_min(1e-9)).detach()
            z = self.encoder_norm(seq[:, 0])
        else:
            z = tok.mean(1)
        return self.head(z)


COMPONENTS = {   # parameter-name prefixes of the four components in Table 5
    "GAT Encoder": ("node_embed", "adjacency", "gat"),
    "ABIS Module": ("abis",),
    "Transformer Encoder": ("input_proj", "cls_embed", "encoder"),   # includes encoder_norm
    "Classification Head (MLP)": ("head",),
}


@torch.no_grad()
def analyse_model(model: TSGAN, X: np.ndarray, batch: int = 2048):
    """Sample-level ABIS scores (Eq. 9) and first-layer temporal attention for X."""
    model.eval(); model.record = True
    S, A = [], []
    for s in range(0, len(X), batch):
        model(torch.as_tensor(X[s:s + batch], dtype=torch.float32, device=T.DEVICE))
        if model.use_abis: S.append(model.last_s.cpu().numpy())
        if model.temporal == "transformer": A.append(model.last_attn.cpu().numpy())
    model.record = False
    return (np.concatenate(S) if S else None), (np.concatenate(A) if A else None)


# ==========================================================================
# 2. Train / test on one split
# ==========================================================================
def make_fit_predict(model_kwargs=None, train_kwargs=None, feat_idx=None, time_sel=None,
                     source: str = "X", analyse: bool = False, save_dir=None):
    model_kwargs, train_kwargs = dict(model_kwargs or {}), dict(train_kwargs or {})
    feat_idx = list(range(len(C.FEATURES))) if feat_idx is None else list(feat_idx)
    time_sel = list(range(C.T_STEPS)) if time_sel is None else list(time_sel)

    def fit_predict(ds: D.Dataset, sp: D.Split, seed: int) -> dict:
        X = getattr(ds, source)[:, time_sel][:, :, feat_idx]
        st = D.Standardiser().fit(X[sp.train])
        Xtr, Xva, Xte = st.transform(X[sp.train]), st.transform(X[sp.val]), st.transform(X[sp.test])
        T.set_seed(seed)
        model = TSGAN(n_features=len(feat_idx), time_idx=[t + 1 for t in time_sel], **model_kwargs)
        T.xavier_init(model)
        res = T.train_model(model, Xtr, ds.y[sp.train], Xva, ds.y[sp.val], seed, T.TrainConfig(**train_kwargs))
        prob, t_inf = T.predict_proba(model, Xte)
        out = {"prob": prob, "train_time": res["train_time"], "infer_time": t_inf,
               "best_val_f1": res["best_val_f1"], "best_epoch": res["best_epoch"], "history": res["history"]}
        if analyse:
            s, a = analyse_model(model, Xte)
            out.update(abis=s, attn=a)
            A = model.adjacency_matrix()
            out["adjacency"] = None if A is None else A.detach().cpu().numpy()
        if save_dir is not None and sp.fold is not None and seed == C.SEEDS[0]:
            save_dir.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "mu": st.mu, "sd": st.sd,
                        "model_kwargs": {"n_features": len(feat_idx), "time_idx": [t + 1 for t in time_sel],
                                         **model_kwargs},
                        "feat_idx": feat_idx, "time_sel": time_sel, "fold": sp.fold, "seed": seed},
                       save_dir / f"fold{sp.fold}.pt")
        return out
    return fit_predict


# ==========================================================================
# 3. Analyses of the main run
# ==========================================================================
def stack_extra(ds, result, key, width):
    """Collect a per-test-sample quantity from all folds into (S, N, width)."""
    seeds = sorted({e["seed"] for e in result["extras"]})
    out = np.full((len(seeds), ds.n, width), np.nan, np.float32)
    for e in result["extras"]:
        if e.get(key) is not None:
            out[seeds.index(e["seed"]), e["test"]] = e[key]
    return out


def fig_abis(class_abis: pd.DataFrame, odir):
    mean = class_abis.loc["Mean"].to_numpy(float)
    order = np.argsort(mean)[::-1]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    cols = ["#0072B2" if C.FEATURES[i] in C.BANDS else "#D55E00" for i in order]
    ax.bar(range(len(order)), mean[order], color=cols)
    for k, i in enumerate(order):
        ax.text(k, mean[i] + 0.01, f"{mean[i]:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(order))); ax.set_xticklabels([C.FEATURE_LABELS[i] for i in order], rotation=30)
    ax.set_ylabel("Mean ABIS score $s_f$"); ax.set_ylim(0, 1.05)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#0072B2", label="OLI/OLI-2 band"), Patch(color="#D55E00", label="Vegetation index")],
              fontsize=8, frameon=False)
    ax.set_title("ABIS band importance (spatially blocked CV, mean over the six classes)", fontsize=10)
    fig.tight_layout(); fig.savefig(odir / "fig_abis_band_importance.png", bbox_inches="tight"); plt.close(fig)


def fig_graph(A: np.ndarray, odir, threshold: float = 0.13):
    """Fig. 4: (a) mean adjacency heat map, (b) graph of the strongest connections."""
    Fn = A.shape[0]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.2))
    im = ax1.imshow(A, cmap="viridis")
    for i in range(Fn):
        for j in range(Fn):
            ax1.text(j, i, f"{A[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                     color="white" if A[i, j] < A.max() * 0.6 else "black")
    ax1.set_xticks(range(Fn)); ax1.set_yticks(range(Fn))
    ax1.set_xticklabels(C.FEATURE_LABELS, rotation=45, ha="right"); ax1.set_yticklabels(C.FEATURE_LABELS)
    ax1.set_xlabel("Neighbour node $j$"); ax1.set_ylabel("Query node $i$ (rows sum to 1)")
    ax1.set_title("(a) Mean learned adjacency $\\mathbf{A}$ (Eq. 5)", loc="left", fontsize=10)
    plt.colorbar(im, ax=ax1, fraction=0.046)

    sym = (A + A.T) / 2
    np.fill_diagonal(sym, 0)
    deg = sym.sum(1)
    ang = np.linspace(0, 2 * np.pi, Fn, endpoint=False) + np.pi / 2
    pos = np.c_[np.cos(ang), np.sin(ang)]
    edges = [(i, j) for i in range(Fn) for j in range(i + 1, Fn) if sym[i, j] >= threshold]
    if not edges:                      # always show the strongest connections
        thr = np.sort(sym[np.triu_indices(Fn, 1)])[-min(12, Fn * (Fn - 1) // 2)]
        edges = [(i, j) for i in range(Fn) for j in range(i + 1, Fn) if sym[i, j] >= thr]
        threshold = thr
    wmax = max(sym[i, j] for i, j in edges)
    for i, j in edges:
        ax2.plot(*pos[[i, j]].T, color="grey", lw=0.5 + 4 * sym[i, j] / wmax, alpha=0.7, zorder=1)
    size = 250 + 1250 * (deg - deg.min()) / max(deg.max() - deg.min(), 1e-9)
    for f in range(Fn):
        is_band = C.FEATURES[f] in C.BANDS if Fn == len(C.FEATURES) else True
        ax2.scatter(*pos[f], s=size[f], marker="o" if is_band else "s",
                    color="#0072B2" if is_band else "#D55E00", edgecolor="k", zorder=2)
        ax2.text(*(pos[f] * 1.36), C.FEATURE_LABELS[f], ha="center", va="center", fontsize=9)
    ax2.set_xlim(-1.6, 1.6); ax2.set_ylim(-1.6, 1.6); ax2.set_aspect("equal"); ax2.axis("off")
    ax2.set_title(f"(b) Strongest connections, $(A_{{ij}}+A_{{ji}})/2 \\geq {threshold:.2f}$; "
                  f"node area $\\propto$ degree", loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(odir / "fig_graph_topology.png", bbox_inches="tight"); plt.close(fig)


def fig_temporal_attention(att: np.ndarray, odir):
    """Fig. 5: per-class mean first-layer [CLS] attention over the time steps."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1.1, 1]})
    im = ax1.imshow(att, cmap="magma_r", aspect="auto")
    for i in range(att.shape[0]):
        for j in range(att.shape[1]):
            ax1.text(j, i, f"{att[i, j]:.3f}", ha="center", va="center", fontsize=7,
                     color="white" if att[i, j] > att.max() * 0.6 else "black")
    xl = [f"T{t + 1}\n{C.T_DATES[t]}" for t in range(att.shape[1])]
    ax1.set_xticks(range(att.shape[1])); ax1.set_xticklabels(xl, fontsize=8)
    ax1.set_yticks(range(C.N_CLASSES)); ax1.set_yticklabels(C.CLASS_LABELS)
    ax1.set_title("(a) Mean attention weight (rows sum to 1)", loc="left", fontsize=10)
    plt.colorbar(im, ax=ax1, fraction=0.046)
    for k in range(C.N_CLASSES):
        ax2.plot(range(att.shape[1]), att[k], "-o", color=C.CLASS_COLOURS[k], label=C.CLASS_LABELS[k], ms=4)
    ax2.set_xticks(range(att.shape[1])); ax2.set_xticklabels(xl, fontsize=8)
    ax2.set_ylabel("Mean attention weight"); ax2.grid(alpha=0.3); ax2.legend(fontsize=8, ncol=2)
    ax2.set_title("(b) Attention profile per class", loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(odir / "fig_temporal_attention.png", bbox_inches="tight"); plt.close(fig)


def fig_training_curves(result, odir):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    for e in result["extras"]:
        h = pd.DataFrame(e["history"])
        lab = f"fold {e['fold']}" if e["seed"] == C.SEEDS[0] else None
        a1.plot(h["epoch"], h["train_loss"], lw=0.8, alpha=0.7, label=lab)
        a2.plot(h["epoch"], h["val_macro_f1"], lw=0.8, alpha=0.7, label=lab)
    a1.set_xlabel("Epoch"); a1.set_ylabel("Training loss (CE + $\\lambda\\|s\\|_1$)")
    a2.set_xlabel("Epoch"); a2.set_ylabel("Validation macro-F1 (%)")
    for a in (a1, a2): a.grid(alpha=0.3); a.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(odir / "fig_training_curves.png", bbox_inches="tight"); plt.close(fig)


def error_categories(ds: D.Dataset) -> np.ndarray:
    """Assign every sample to the error category it would fall into if misclassified.
    Uses the optional columns 'dist_to_boundary_m' and 'T{t}_qa' when present, otherwise
    data-driven proxies (documented in README.md):
      Sensor quality : QA flag set at any date (proxy: Blue reflectance > class/date median + 3 MAD)
      Boundary       : distance to the field boundary < 1 pixel (proxy: a sample of another field
                       within 1.5 pixels)
      Phenol. atypical: NDVI trajectory outside the 90th percentile of distances to the class median
      Other          : none of the above"""
    df, X, y = ds.df, ds.X, ds.y
    n = ds.n
    # sensor quality
    qa_cols = [f"T{t}_qa" for t in range(1, C.T_STEPS + 1) if f"T{t}_qa" in df.columns]
    if qa_cols:
        sensor = (df[qa_cols].fillna(0).to_numpy() > 0).any(1)
    else:
        blue = X[:, :, 0]
        sensor = np.zeros(n, bool)
        for k in range(C.N_CLASSES):
            idx = y == k
            if idx.sum() < 5: continue
            med = np.median(blue[idx], 0); mad = np.median(np.abs(blue[idx] - med), 0) + 1e-6
            sensor[idx] = (blue[idx] > med + 3 * 1.4826 * mad).any(1)
    # boundary
    if "dist_to_boundary_m" in df.columns:
        boundary = df["dist_to_boundary_m"].fillna(1e9).to_numpy() < C.PIXEL_SIZE_M
    else:
        xy = df[["x_m", "y_m"]].to_numpy()
        tree = cKDTree(xy)
        pairs = tree.query_pairs(1.5 * C.PIXEL_SIZE_M, output_type="ndarray")
        boundary = np.zeros(n, bool)
        if len(pairs):
            f = df["field_id"].to_numpy()
            diff = f[pairs[:, 0]] != f[pairs[:, 1]]
            boundary[pairs[diff, 0]] = True; boundary[pairs[diff, 1]] = True
    # phenologically atypical
    ndvi = X[:, :, C.FEATURES.index("ndvi")]
    atyp = np.zeros(n, bool)
    for k in range(C.N_CLASSES):
        idx = np.where(y == k)[0]
        if len(idx) < 5: continue
        d = np.linalg.norm(ndvi[idx] - np.median(ndvi[idx], 0), axis=1)
        atyp[idx] = d > np.quantile(d, 0.9)
    cat = np.full(n, "Other", dtype=object)
    cat[atyp] = "Phenol. atypical"
    cat[boundary] = "Boundary"
    cat[sensor] = "Sensor quality"
    return cat


def error_analysis(ds: D.Dataset, probs: np.ndarray) -> pd.DataFrame:
    cat = error_categories(ds)
    counts = np.bincount(ds.y, minlength=C.N_CLASSES)
    rows, tot_err = [], 0.0
    cm = np.zeros((C.N_CLASSES, C.N_CLASSES))
    errs_per_class = np.zeros(C.N_CLASSES)
    cat_counts = {k: {} for k in range(C.N_CLASSES)}
    for p in probs:
        pred = p.argmax(1)
        cm += M.metrics_from_pred(ds.y, pred)["cm"] / len(probs)
        wrong = pred != ds.y
        for k in range(C.N_CLASSES):
            wk = wrong & (ds.y == k)
            errs_per_class[k] += wk.sum() / len(probs)
            for c in cat[wk]:
                cat_counts[k][c] = cat_counts[k].get(c, 0) + 1
    for k in range(C.N_CLASSES):
        off = cm[k].copy(); off[k] = -1
        cc = cat_counts[k]
        if cc:
            top, share = max(cc.items(), key=lambda kv: kv[1]), max(cc.values()) / sum(cc.values())
            dom_cat = top[0] if share >= 0.4 else "All categories"
        else:
            dom_cat = "--"
        rows.append({"Class": C.CLASS_LABELS[k], "Errors": int(round(errs_per_class[k])),
                     "Error (%)": round(100 * errs_per_class[k] / max(counts[k], 1), 2),
                     "Dominant Conf.": C.CLASS_LABELS[int(off.argmax())], "Dominant Category": dom_cat})
        tot_err += errs_per_class[k]
    rows.append({"Class": "Total", "Errors": int(round(tot_err)), "Error (%)": round(100 * tot_err / ds.n, 2),
                 "Dominant Conf.": "--", "Dominant Category": "--"})
    return pd.DataFrame(rows)


# ==========================================================================
# 4. Experiments
# ==========================================================================
def run_main(ds, args):
    odir = E.out_dir(NAME)
    print("\n=== TSGAN: main experiment (spatially blocked CV + random split) ===")
    res = E.run_algorithm(NAME, LABEL, make_fit_predict(analyse=True, save_dir=odir / "models"), ds,
                          protocols=args.protocols)
    if "spatial" not in res:
        return res
    probs = res["oof_probs"]
    # ---- ABIS (Fig. 6, Table 15) ----
    S = stack_extra(ds, res, "abis", len(C.FEATURES))
    cls_abis = np.array([[np.nanmean(S[:, ds.y == k, f]) for f in range(len(C.FEATURES))]
                         for k in range(C.N_CLASSES)])
    tab = pd.DataFrame(cls_abis, index=C.CLASS_LABELS, columns=C.FEATURE_LABELS)
    tab.loc["Mean"] = tab.mean(axis=0)
    M.write_table(tab.round(2).reset_index().rename(columns={"index": "Class"}), odir / "table_abis_per_class",
                  "Per-class mean ABIS band-importance scores (sigmoid outputs in (0,1)), out-of-fold samples")
    fig_abis(tab, odir)
    np.savez_compressed(odir / "abis_scores_oof.npz", scores=S, y=ds.y)
    # ---- graph topology (Fig. 4): A is a learned global matrix -> average over all fold models ----
    A = np.mean([e["adjacency"] for e in res["extras"] if e.get("adjacency") is not None], 0)
    np.savetxt(odir / "mean_adjacency.csv", A, delimiter=",", fmt="%.5f",
               header=",".join(C.FEATURES), comments="")
    fig_graph(A, odir)
    # ---- temporal attention (Fig. 5) ----
    Att = stack_extra(ds, res, "attn", C.T_STEPS)
    att = np.array([np.nanmean(Att[:, ds.y == k], axis=(0, 1)) for k in range(C.N_CLASSES)])
    att = att / att.sum(1, keepdims=True)
    pd.DataFrame(att, index=C.CLASS_LABELS, columns=[f"T{t + 1}" for t in range(C.T_STEPS)]).round(4) \
        .to_csv(odir / "table_temporal_attention.csv")
    fig_temporal_attention(att, odir)
    # ---- error analysis (Table 12) ----
    ea = error_analysis(ds, probs)
    M.write_table(ea, odir / "table_error_analysis", "Per-class error analysis of TSGAN (out-of-fold predictions)")
    # ---- seasonal (Table 13, TSGAN row) ----
    sm = M.season_metrics(ds.y, probs, ds.df["season"].to_numpy())
    M.save_json(sm, odir / "metrics_seasonal.json")
    fig_training_curves(res, odir)
    print(ea.to_string(index=False))
    return res


def load_main(ds):
    """Reload the main out-of-fold predictions saved by run_main (used by later experiments)."""
    f = C.RESULTS_DIR / NAME / "oof_spatial.npz"
    if not f.exists():
        return None
    z = np.load(f, allow_pickle=True)
    if len(z["y"]) != ds.n or not np.array_equal(z["y"], ds.y) or list(z["seeds"]) != list(C.SEEDS):
        return None
    return z["probs"]


def run_variant(ds, label, **kw):
    print(f"\n--- {label} ---")
    r = E.run_algorithm(NAME + "_variant", label, make_fit_predict(**kw), ds, protocols=["spatial"], save=False)
    return r["oof_probs"]


def best_single_date(ds):
    """Select the single date with the highest mean validation macro-F1 over the five folds
    (first seed), as required for 'w/o multi-temporal' and the 1-observation configuration."""
    cache = C.RESULTS_DIR / NAME / "best_single_date.json"
    if cache.exists():
        c = json.loads(cache.read_text())
        if c.get("n") == ds.n and c.get("quick") == C.QUICK:
            return c["t"]
    print("\n--- selecting the best single date (validation macro-F1, first seed) ---")
    scores = []
    for t in range(C.T_STEPS):
        fp = make_fit_predict(time_sel=[t])
        f1 = np.mean([fp(ds, sp, C.SEEDS[0])["best_val_f1"] for sp in D.spatial_folds(ds, C.SEEDS[0])])
        scores.append(f1)
        print(f"  T{t + 1}: validation macro-F1 {f1:.2f}")
    t = int(np.argmax(scores))
    M.save_json({"t": t, "label": f"T{t + 1}", "val_macro_f1": scores, "n": ds.n, "quick": C.QUICK}, cache)
    return t


def summarise(rows, ds, label, probs):
    s = M.per_seed_summary(ds.y, probs)
    rows.append({"Configuration": label, **s})
    return s


def run_ablation(ds, full_probs):
    odir = E.out_dir(NAME)
    print("\n=== TSGAN: ablation study ===")
    rows = []
    summarise(rows, ds, "TSGAN (full)", full_probs)
    summarise(rows, ds, "w/o ABIS", run_variant(ds, "w/o ABIS", model_kwargs={"use_abis": False}))
    summarise(rows, ds, "w/o Temporal Transformer",
              run_variant(ds, "w/o Temporal Transformer", model_kwargs={"temporal": "mean"}))
    summarise(rows, ds, "w/o GAT (linear projection)",
              run_variant(ds, "w/o GAT", model_kwargs={"use_gat": False}))
    t = best_single_date(ds)
    summarise(rows, ds, f"w/o Multi-temporal (single date, T{t + 1})",
              run_variant(ds, "w/o multi-temporal", time_sel=[t]))
    if ds.X_l8 is not None:
        summarise(rows, ds, "w/o L8-L9 Fusion (L8 only)", run_variant(ds, "L8 only", source="X_l8"))
    else:
        print("\n--- w/o L8-L9 fusion: skipped (no L8_T{t}_{band} columns in samples.csv) ---")
        rows.append({"Configuration": "w/o L8-L9 Fusion (L8 only) -- skipped: no L8_ columns"})
    keep = [i for i, f in enumerate(C.FEATURES) if f not in ("gndvi", "cigreen")]
    summarise(rows, ds, "w/o green-band indices (GNDVI, CI_green)",
              run_variant(ds, "w/o green-band indices", feat_idx=keep))
    df = pd.DataFrame(rows)
    out = pd.DataFrame({"Configuration": df["Configuration"],
                        "OA (%)": df["OA"].round(2), "Macro F1 (%)": df["macro_f1"].round(2),
                        "Kappa": df["kappa"].round(4),
                        "OA s.d.": df["OA_sd"].round(2), "Macro F1 s.d.": df["macro_f1_sd"].round(2)})
    M.write_table(out, odir / "table_ablation", "Ablation study, spatially blocked CV (mean over seeds)")
    print(out.to_string(index=False))


def run_imbalance(ds, full_probs):
    odir = E.out_dir(NAME)
    print("\n=== TSGAN: class-imbalance strategies ===")
    strategies = [
        ("No correction (unweighted loss, uniform sampling)", dict(use_class_weights=False, use_oversampling=False)),
        ("Class-weighted loss only", dict(use_class_weights=True, use_oversampling=False)),
        ("Minority oversampling only", dict(use_class_weights=False, use_oversampling=True)),
        ("Weighted loss + oversampling (adopted)", None),
        ("Oversampling + weights recomputed on resampled batches",
         dict(use_class_weights=True, use_oversampling=True, recompute_weights_on_resampled=True)),
    ]
    rows = []
    for label, tk in strategies:
        probs = full_probs if tk is None else run_variant(ds, label, train_kwargs=tk)
        s = M.per_seed_summary(ds.y, probs)
        rows.append({"Strategy": label, "OA (%)": M.fmt(s["OA"], s["OA_sd"]),
                     "Macro F1 (%)": M.fmt(s["macro_f1"], s["macro_f1_sd"]),
                     "Minority-class F1 (%)": M.fmt(s["minority_f1"], s["minority_f1_sd"]),
                     "Wheat precision (%)": M.fmt(s["wheat_precision"], s["wheat_precision_sd"])})
    # weights and sampling shares actually used (whole data set; per fold they differ slightly)
    info = {"class_weights": dict(zip(C.CLASSES, np.round(T.class_weights(ds.y), 3).tolist())),
            "sampling_shares_pct": dict(zip(C.CLASSES, np.round(100 * T.sampling_shares(ds.y), 2).tolist()))}
    M.save_json(info, odir / "class_weights_and_sampling.json")
    out = pd.DataFrame(rows)
    M.write_table(out, odir / "table_imbalance", "Effect of class-imbalance handling, spatially blocked CV")
    print(out.to_string(index=False)); print(info)


def run_temporal(ds, full_probs):
    odir = E.out_dir(NAME)
    print("\n=== TSGAN: number of temporal observations ===")
    t1 = best_single_date(ds)
    configs = [(f"1 (best single date, T{t1 + 1})", [t1]), ("2 (T1, T5)", [0, 4]), ("3 (T1, T4, T5)", [0, 3, 4]),
               ("4 (T1-T4)", [0, 1, 2, 3]), ("5 (T1-T5)", list(range(5))), ("6 (T1-T6)", list(range(6))),
               ("7 (T1-T7)", list(range(7))), ("8 (T1-T8, Full)", None)]
    rows = []
    for label, sel in configs:
        probs = full_probs if sel is None else run_variant(ds, label, time_sel=sel)
        s = M.per_seed_summary(ds.y, probs)
        rows.append({"Num Observations": label, "OA (%)": round(s["OA"], 2), "OA s.d.": round(s["OA_sd"], 2),
                     "Macro F1 (%)": round(s["macro_f1"], 2), "Macro F1 s.d.": round(s["macro_f1_sd"], 2)})
    out = pd.DataFrame(rows)
    M.write_table(out, odir / "table_temporal_scaling", "TSGAN performance vs number of temporal observations")
    fig, ax = plt.subplots(figsize=(8.5, 4))
    x = np.arange(len(out))
    ax.errorbar(x, out["OA (%)"], yerr=out["OA s.d."], fmt="-o", color="#0072B2", capsize=3, label="Overall accuracy")
    ax.errorbar(x, out["Macro F1 (%)"], yerr=out["Macro F1 s.d."], fmt="-s", color="#D55E00", capsize=3, label="Macro-F1")
    for xi, (a, b) in enumerate(zip(out["OA (%)"], out["Macro F1 (%)"])):
        ax.text(xi, a + 0.4, f"{a:.2f}", ha="center", fontsize=7, color="#0072B2")
        ax.text(xi, b - 1.0, f"{b:.2f}", ha="center", fontsize=7, color="#D55E00")
    ax.set_xticks(x); ax.set_xticklabels(out["Num Observations"], rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("Score (%)"); ax.set_xlabel("Temporal observations included"); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(odir / "fig_temporal_scaling.png", bbox_inches="tight"); plt.close(fig)
    print(out.to_string(index=False))


def run_sensitivity(ds):
    odir = E.out_dir(NAME)
    print("\n=== TSGAN: hyper-parameter sensitivity (validation macro-F1, mean over the five folds) ===")
    grid = [
        ("GAT heads", [2, 4, 8], 4, lambda v: ({"gat_heads": v}, {})),
        ("GAT layers", [1, 2, 3], 2, lambda v: ({"gat_hidden": {1: [128], 2: [64, 128], 3: [64, 128, 128]}[v]}, {})),
        ("Transformer layers", [1, 2, 3, 4], 3, lambda v: ({"n_layers": v}, {})),
        ("Transformer heads", [4, 8, 16], 8, lambda v: ({"n_heads": v}, {})),
        ("Model dimension d", [128, 256, 512], 256, lambda v: ({"d_model": v}, {})),
        ("ABIS lambda", [0.001, 0.01, 0.1], 0.01, lambda v: ({}, {"aux_loss_weight": v})),
        ("Batch size", [256, 512, 1024], 512, lambda v: ({}, {"batch_size": v})),
    ]
    folds = D.spatial_folds(ds, C.SEEDS[0])
    cache = {}

    def val_f1(mk, tk):
        key = json.dumps([mk, tk], sort_keys=True)
        if key not in cache:
            fp = make_fit_predict(model_kwargs=mk, train_kwargs=tk)
            cache[key] = float(np.mean([fp(ds, sp, C.SEEDS[0])["best_val_f1"] for sp in folds]))
        return cache[key]

    default = val_f1({}, {})
    rows, plot = [], []
    for name, values, chosen, fn in grid:
        scores = [default if v == chosen else val_f1(*fn(v)) for v in values]
        print(f"  {name}: " + ", ".join(f"{v}->{s:.2f}" for v, s in zip(values, scores)))
        rows.append({"Hyperparameter": name,
                     "Values Tested": ", ".join(f"**{v}**" if v == chosen else str(v) for v in values),
                     "Val Macro-F1": ", ".join(f"**{s:.1f}**" if v == chosen else f"{s:.1f}" for v, s in zip(values, scores))})
        plot.append((name, values, scores, chosen))
    out = pd.DataFrame(rows)
    M.write_table(out, odir / "table_hyperparameter_sensitivity",
                  "Hyper-parameter sensitivity (validation macro-F1, %, mean over the five spatial folds); ** = selected")
    fig, axes = plt.subplots(2, 4, figsize=(14, 6))
    for ax, (name, values, scores, chosen) in zip(axes.ravel(), plot):
        ax.plot(range(len(values)), scores, "-o", color="#0072B2")
        ci = values.index(chosen)
        ax.plot(ci, scores[ci], "o", ms=10, mfc="none", mec="#D55E00", mew=2)
        ax.set_xticks(range(len(values))); ax.set_xticklabels([str(v) for v in values])
        ax.set_title(name, fontsize=10); ax.grid(alpha=0.3); ax.set_ylabel("Val. macro-F1 (%)")
    axes.ravel()[-1].axis("off")
    fig.tight_layout(); fig.savefig(odir / "fig_hyperparameter_sensitivity.png", bbox_inches="tight"); plt.close(fig)
    print(out.to_string(index=False))


def run_complexity(ds):
    """Table 5 (per-component parameters, FLOPs, memory) and TSGAN's row of Table 14."""
    odir = E.out_dir(NAME)
    print("\n=== TSGAN: model complexity ===")
    model = TSGAN().to(T.DEVICE)
    ex = torch.zeros(1, C.T_STEPS, len(C.FEATURES), device=T.DEVICE)
    total_p = T.count_parameters(model)
    fl_mod = T.flops_by_module(model, ex)
    fl_total = T.flops_per_sample(model, ex) or 0.0
    rows = []
    for comp, prefixes in COMPONENTS.items():
        n = sum(p.numel() for name, p in model.named_parameters() if name.startswith(prefixes))
        fl = sum(v for k, v in fl_mod.items() if k.startswith(prefixes)) if fl_mod else float("nan")
        rows.append({"Component": comp, "Params (M)": round(n / 1e6, 3), "FLOPs (M)": round(fl / 1e6, 3),
                     "Memory (MB, FP32 weights)": round(n * 4 / 2 ** 20, 3)})
    rows.append({"Component": "TSGAN Total", "Params (M)": round(total_p / 1e6, 3),
                 "FLOPs (M)": round(fl_total / 1e6, 3), "Memory (MB, FP32 weights)": round(T.param_memory_mb(model), 3)})
    # peak activation memory for one batch of 512 (GPU only)
    peak = None
    if T.DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            model.eval(); model(torch.zeros(C.BATCH_SIZE, C.T_STEPS, len(C.FEATURES), device=T.DEVICE))
        peak = torch.cuda.max_memory_allocated() / 2 ** 20
    out = pd.DataFrame(rows)
    M.write_table(out, odir / "table_complexity", "Detailed model complexity of TSGAN")
    info = {"params": total_p, "flops_per_sample": fl_total, "param_memory_mb": T.param_memory_mb(model),
            "peak_inference_memory_mb_batch512": peak, "device": str(T.DEVICE)}
    mfile = odir / "metrics_spatial.json"
    if mfile.exists():
        m = json.loads(mfile.read_text())
        info["train_time_h_per_seed"] = m.get("train_time_h_per_seed")
        info["inference_ms_per_sample"] = m.get("inference_ms_per_sample")
    M.save_json(info, odir / "complexity.json")
    print(out.to_string(index=False)); print(info)


# ==========================================================================
# 5. Entry point
# ==========================================================================
def main():
    args = E.common_args("TSGAN: proposed model, all experiments",
                         extra=lambda p: p.add_argument("--experiments", nargs="*", default=ALL_EXPERIMENTS,
                                                        choices=ALL_EXPERIMENTS))
    odir = E.out_dir(NAME)
    import sys
    sys.stdout = E.Tee(odir / "log.txt")
    print(f"device: {T.DEVICE} | seeds: {C.SEEDS} | max epochs: {C.MAX_EPOCHS} | dataset: {C.SAMPLES_CSV}")
    t0 = time.time()
    ds = D.load_dataset()
    D.save_data_summary(ds, odir)
    full = None
    if "main" in args.experiments:
        res = run_main(ds, args)
        full = res.get("oof_probs")
    if "complexity" in args.experiments:
        run_complexity(ds)
    later = [e for e in ("ablation", "imbalance", "temporal") if e in args.experiments]
    if later and full is None:
        full = load_main(ds)
        if full is None:
            print("\n[info] main out-of-fold predictions not found -> running the main experiment first")
            a2 = type(args)(**{**vars(args), "protocols": ["spatial"]})
            full = run_main(ds, a2)["oof_probs"]
    if "ablation" in args.experiments:
        run_ablation(ds, full)
    if "imbalance" in args.experiments:
        run_imbalance(ds, full)
    if "temporal" in args.experiments:
        run_temporal(ds, full)
    if "sensitivity" in args.experiments:
        run_sensitivity(ds)
    print(f"\nTSGAN finished in {(time.time() - t0) / 60:.1f} min. Outputs: {odir}")


if __name__ == "__main__":
    main()
