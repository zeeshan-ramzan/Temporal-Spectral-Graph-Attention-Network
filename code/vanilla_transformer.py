"""
Baseline: Vanilla Transformer -- a standard transformer encoder over the eight temporal
observations, WITHOUT the spectral graph (GAT) and WITHOUT ABIS.

Each observation x_t (10 features) is linearly projected to d = 256, sinusoidal positional
encodings (Eq. 11) and a [CLS] token are added, and the sequence is processed by the same
three-layer, eight-head encoder (d_ff = 512, dropout 0.1) and two-layer MLP head as TSGAN.
Training settings, augmentation and imbalance handling are identical to TSGAN.

Run:    python vanilla_transformer.py      (--quick for a smoke test)
Output: ../results/vanilla_transformer/
"""
from __future__ import annotations

import sys

import torch
import torch.nn as nn

import config as C
import data_utils as D
import experiment_utils as E
from tsgan import EncoderLayer, sinusoidal_pe

NAME, LABEL = "vanilla_transformer", "Vanilla Transformer"


class VanillaTransformer(nn.Module):
    def __init__(self, n_features: int = None, d: int = None, n_layers: int = None, n_heads: int = None,
                 d_ff: int = None, dropout: float = None):
        super().__init__()
        n_features = n_features or len(C.FEATURES)
        d = d or C.D_MODEL
        p = C.DROPOUT if dropout is None else dropout
        self.input_proj = nn.Linear(n_features, d)
        self.cls_embed = nn.Parameter(torch.zeros(1, 1, d))
        self.register_buffer("pe", sinusoidal_pe(C.T_STEPS + 1, d), persistent=False)
        self.encoder = nn.ModuleList([EncoderLayer(d, n_heads or C.N_HEADS, d_ff or C.D_FF, p)
                                      for _ in range(n_layers or C.N_LAYERS)])
        self.encoder_norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(p)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(p), nn.Linear(d, C.N_CLASSES))

    def forward(self, x):
        B, Tn, _ = x.shape
        tok = self.drop(self.input_proj(x)) + self.pe[1:Tn + 1][None].to(x.dtype)
        seq = torch.cat([self.cls_embed.expand(B, -1, -1).to(tok.dtype), tok], 1)
        for layer in self.encoder:
            seq, _ = layer(seq)
        return self.head(self.encoder_norm(seq[:, 0]))


def main():
    args = E.common_args("Vanilla Transformer baseline")
    odir = E.out_dir(NAME)
    sys.stdout = E.Tee(odir / "log.txt")
    ds = D.load_dataset()
    E.save_dl_complexity(VanillaTransformer(), odir)
    E.run_algorithm(NAME, LABEL, E.dl_fit_predict(VanillaTransformer, save_dir=odir / "models"), ds,
                    protocols=args.protocols)
    print(f"Outputs: {odir}")


if __name__ == "__main__":
    main()
