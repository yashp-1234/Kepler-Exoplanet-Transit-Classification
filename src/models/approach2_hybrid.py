# ============================================================
# approach2_hybrid.py
# Hybrid CNN-Transformer: CNN feature extraction + Multi-Head
# Self-Attention Transformer encoder for long-range dependencies.
# ============================================================

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict


# ── Shared CNN Backbone ──────────────────────────────────────

class ConvFeatureExtractor(nn.Module):
    """
    Lightweight 1D CNN that produces a sequence of feature vectors
    (NOT a single pooled feature) for the Transformer to attend over.
    """
    def __init__(
        self,
        in_len:    int,
        d_model:   int = 128,
        base_ch:   int = 32,
        n_layers:  int = 4,
        dropout:   float = 0.1,
    ):
        super().__init__()
        layers = []
        ch = base_ch
        # Stem
        layers += [
            nn.Conv1d(1, ch, kernel_size=7, padding=3),
            nn.BatchNorm1d(ch),
            nn.GELU(),
        ]
        # Strided downsampling layers
        for i in range(n_layers):
            next_ch = min(ch * 2, d_model)
            layers += [
                nn.Conv1d(ch, next_ch, kernel_size=5, stride=2, padding=2),
                nn.BatchNorm1d(next_ch),
                nn.GELU(),
                nn.Dropout(dropout),
            ]
            ch = next_ch

        # Ensure output channels = d_model
        if ch != d_model:
            layers += [nn.Conv1d(ch, d_model, kernel_size=1)]

        self.net = nn.Sequential(*layers)
        self.d_model = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, L)
        out = self.net(x)     # (B, d_model, L')
        return out.transpose(1, 2)  # (B, L', d_model)  — Transformer expects (B, T, D)


# ── Positional Encoding ──────────────────────────────────────

class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) *
            (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        x = x + self.pe[:, :x.size(1)]
        return self.drop(x)


# ── Transformer Encoder ──────────────────────────────────────

class TransformerEncoderLayer(nn.Module):
    """Pre-LN Transformer encoder layer (more stable training)."""
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.attn  = nn.MultiheadAttention(d_model, n_heads,
                                            dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor,
                src_key_padding_mask=None) -> torch.Tensor:
        # Self-attention with pre-norm
        xn = self.norm1(x)
        attn_out, _ = self.attn(xn, xn, xn,
                                 key_padding_mask=src_key_padding_mask)
        x = x + self.drop(attn_out)
        # Feed-forward with pre-norm
        x = x + self.drop(self.ff(self.norm2(x)))
        return x


# ── Main Model ───────────────────────────────────────────────

class CNNTransformerHybrid(nn.Module):
    """
    Approach 2: Hybrid CNN + Multi-Head Self-Attention Transformer.

    Architecture:
      1. Two CNN branches extract local feature sequences from
         global and local views (independently).
      2. A learnable [CLS] token is prepended, then branch outputs
         are concatenated along the sequence dimension.
      3. A stack of Transformer encoder layers attends over the
         combined sequence (cross-view attention naturally emerges).
      4. The final [CLS] token representation is passed to an MLP classifier.
    """

    def __init__(
        self,
        global_len:   int   = 2001,
        local_len:    int   = 201,
        d_model:      int   = 128,
        n_heads:      int   = 8,
        n_layers:     int   = 4,
        d_ff:         int   = 256,
        cnn_layers_g: int   = 4,   # CNN downsampling layers for global branch
        cnn_layers_l: int   = 2,   # CNN downsampling layers for local branch
        dropout:      float = 0.1,
        hidden_dim:   int   = 128,
    ):
        super().__init__()

        self.global_cnn = ConvFeatureExtractor(
            in_len=global_len, d_model=d_model,
            base_ch=32, n_layers=cnn_layers_g, dropout=dropout,
        )
        self.local_cnn = ConvFeatureExtractor(
            in_len=local_len, d_model=d_model,
            base_ch=32, n_layers=cnn_layers_l, dropout=dropout,
        )

        # Learnable CLS token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls_token, std=0.02)

        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=256, dropout=dropout)

        self.transformer = nn.ModuleList([
            TransformerEncoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

        self.classifier = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        gv = batch["global_view"]  # (B, 1, 2001)
        lv = batch["local_view"]   # (B, 1, 201)
        B  = gv.size(0)

        # CNN feature extraction → sequence of tokens
        gf = self.global_cnn(gv)   # (B, T_g, d_model)
        lf = self.local_cnn(lv)    # (B, T_l, d_model)

        # Prepend CLS token
        cls = self.cls_token.expand(B, -1, -1)          # (B, 1, d_model)
        seq = torch.cat([cls, gf, lf], dim=1)            # (B, 1+T_g+T_l, d_model)

        # Positional encoding
        seq = self.pos_enc(seq)

        # Transformer encoder layers
        for layer in self.transformer:
            seq = layer(seq)

        seq = self.norm(seq)

        # Use CLS token for classification
        cls_out = seq[:, 0, :]                    # (B, d_model)
        logits  = self.classifier(cls_out)        # (B, 1)
        return logits.squeeze(1)                  # (B,)

    def get_attention_weights(self, batch: Dict[str, torch.Tensor]):
        """
        Return attention weights from all transformer layers for visualization.
        Returns list of (B, n_heads, T, T) tensors.
        """
        gv = batch["global_view"]
        lv = batch["local_view"]
        B  = gv.size(0)

        gf = self.global_cnn(gv)
        lf = self.local_cnn(lv)
        cls = self.cls_token.expand(B, -1, -1)
        seq = torch.cat([cls, gf, lf], dim=1)
        seq = self.pos_enc(seq)

        all_attn_weights = []
        for layer in self.transformer:
            xn = layer.norm1(seq)
            _, attn_w = layer.attn(xn, xn, xn, need_weights=True,
                                   average_attn_weights=False)
            all_attn_weights.append(attn_w.detach().cpu())
            seq = layer(seq)

        return all_attn_weights


def build_approach2(config: dict = None) -> CNNTransformerHybrid:
    cfg = config or {}
    return CNNTransformerHybrid(
        global_len   = cfg.get("global_len",   2001),
        local_len    = cfg.get("local_len",    201),
        d_model      = cfg.get("d_model",      128),
        n_heads      = cfg.get("n_heads",      8),
        n_layers     = cfg.get("n_layers",     4),
        d_ff         = cfg.get("d_ff",         256),
        cnn_layers_g = cfg.get("cnn_layers_g", 4),
        cnn_layers_l = cfg.get("cnn_layers_l", 2),
        dropout      = cfg.get("dropout",      0.1),
        hidden_dim   = cfg.get("hidden_dim",   128),
    )


if __name__ == "__main__":
    model = build_approach2()
    print(model)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTrainable parameters: {n_params:,}")

    batch = {
        "global_view": torch.randn(4, 1, 2001),
        "local_view":  torch.randn(4, 1, 201),
    }
    out = model(batch)
    print(f"Output shape: {out.shape}  (expected: torch.Size([4]))")
