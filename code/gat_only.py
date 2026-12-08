"""
Baseline: GAT-only -- spectral graph attention WITHOUT a temporal encoder (and without ABIS).

At every date the ten features form the nodes of the spectral graph with the learnable
adjacency of Eq. (5); the same two-layer, four-head GAT as in TSGAN ([64, 128]) encodes
them. The node representations of each date are flattened and projected to d = 256, and
the dates are simply averaged (no temporal attention, no positional encoding), followed
by the same two-layer MLP head. Training settings are identical to TSGAN.

Run:    python gat_only.py      (--quick for a smoke test)
Output: ../results/gat_only/
"""
from __future__ import annotations

import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C
import data_utils as D
import experiment_utils as E
from tsgan import GATLayer, LearnableAdjacency

NAME, LABEL = "gat_only", "GAT-only"


class GATOnly(nn.Module):
    def __init__(self, n_features: int = None, gat_hidden=None, gat_heads: int = None, d: int = None,
                 dropout: float = None):
        super().__init__()
        self.Fn = n_features or len(C.FEATURES)
        gat_hidden = list(gat_hidden or C.GAT_HIDDEN)
        d = d or C.D_MODEL
        p = C.DROPOUT if dropout is None else dropout
        self.dh = gat_hidden[-1]
        self.node_embed_w = nn.Parameter(0.1 * torch.randn(self.Fn, C.NODE_EMB))
        self.node_embed_b = nn.Parameter(torch.zeros(self.Fn, C.NODE_EMB))
        self.adjacency = LearnableAdjacency(self.Fn)
        dims = [C.NODE_EMB] + gat_hidden
        self.gat = nn.ModuleList([GATLayer(dims[i], dims[i + 1], gat_heads or C.GAT_HEADS, p)
                                  for i in range(len(gat_hidden))])
        self.drop = nn.Dropout(p)
        self.proj = nn.Linear(self.Fn * self.dh, d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(p), nn.Linear(d, C.N_CLASSES))

    def forward(self, x):
        B, Tn, Fn = x.shape
        h = (x[..., None] * self.node_embed_w + self.node_embed_b).reshape(B * Tn, Fn, -1)
        log_adj = torch.log(self.adjacency() + 1e-9)
        for layer in self.gat:
            h = self.drop(layer(h, log_adj))
        z = F.gelu(self.proj(h.reshape(B, Tn, -1))).mean(1)       # average over dates
        return self.head(self.drop(z))


def main():
    args = E.common_args("GAT-only baseline")
    odir = E.out_dir(NAME)
    sys.stdout = E.Tee(odir / "log.txt")
    ds = D.load_dataset()
    E.save_dl_complexity(GATOnly(), odir)
    E.run_algorithm(NAME, LABEL, E.dl_fit_predict(GATOnly, save_dir=odir / "models"), ds,
                    protocols=args.protocols)
    print(f"Outputs: {odir}")


if __name__ == "__main__":
    main()
