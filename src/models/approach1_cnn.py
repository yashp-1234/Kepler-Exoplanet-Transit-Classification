# ============================================================
# approach1_cnn.py
# Enhanced Dual-View 1D CNN with Residual blocks and
# Squeeze-and-Excitation (SE) channel attention.
# This is our improved AstroNet (AstroNet++) baseline.
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict


# ── Building Blocks ─────────────────────────────────────────

class SEBlock1D(nn.Module):
    """Squeeze-and-Excitation channel attention for 1D signals."""
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc   = nn.Sequential(
            nn.Linear(channels, max(1, channels // reduction)),
            nn.SiLU(),
            nn.Linear(max(1, channels // reduction), channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L)
        w = self.pool(x).squeeze(-1)   # (B, C)
        w = self.fc(w).unsqueeze(-1)   # (B, C, 1)
        return x * w


class ResBlock1D(nn.Module):
    """
    1D Residual block: Conv → BN → SiLU → Conv → BN → SE → skip.
    """
    def __init__(self, channels: int, kernel_size: int = 5,
                 dropout: float = 0.1):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=pad)
        self.bn1   = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=pad)
        self.bn2   = nn.BatchNorm1d(channels)
        self.se    = SEBlock1D(channels)
        self.drop  = nn.Dropout(dropout)
        self.act   = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.act(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        return self.act(out + residual)


class CNNBranch(nn.Module):
    """
    A single CNN branch (global or local view).
    Architecture: stem → [stride conv] × n_stages → [ResBlock × r] per stage
    """
    def __init__(
        self,
        in_len:    int,          # input sequence length
        out_dim:   int = 512,    # final feature dim
        base_ch:   int = 16,
        n_stages:  int = 5,
        res_blocks: int = 2,
        dropout:   float = 0.2,
    ):
        super().__init__()
        layers = []
        ch = base_ch
        # Stem
        layers += [
            nn.Conv1d(1, ch, kernel_size=5, padding=2),
            nn.BatchNorm1d(ch),
            nn.SiLU(),
        ]
        # Stages: each stage halves the sequence length, doubles channels
        for stage in range(n_stages):
            next_ch = min(ch * 2, 256)
            # Strided downsampling conv
            layers += [
                nn.Conv1d(ch, next_ch, kernel_size=5, stride=2, padding=2),
                nn.BatchNorm1d(next_ch),
                nn.SiLU(),
            ]
            ch = next_ch
            # Residual blocks
            for _ in range(res_blocks):
                layers.append(ResBlock1D(ch, kernel_size=5, dropout=dropout))

        layers += [nn.AdaptiveAvgPool1d(1)]  # global avg pool → (B, C, 1)
        self.backbone = nn.Sequential(*layers)

        # Project to out_dim
        self.proj = nn.Sequential(
            nn.Linear(ch, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, L)
        feat = self.backbone(x).squeeze(-1)  # (B, C)
        return self.proj(feat)               # (B, out_dim)


# ── Main Model ───────────────────────────────────────────────

class AstroNetPlusPlus(nn.Module):
    """
    Approach 1: Enhanced Dual-View 1D CNN (AstroNet++).
    
    Two parallel CNN branches (global + local view), each with
    residual blocks and SE-attention. Features are concatenated
    and classified via an MLP head with dropout.
    """

    def __init__(
        self,
        global_len:   int   = 2001,
        local_len:    int   = 201,
        branch_dim:   int   = 256,
        hidden_dim:   int   = 256,
        dropout:      float = 0.3,
        n_stages_g:   int   = 5,   # stages for global branch
        n_stages_l:   int   = 3,   # stages for local branch
    ):
        super().__init__()

        self.global_branch = CNNBranch(
            in_len=global_len, out_dim=branch_dim,
            base_ch=16, n_stages=n_stages_g,
            res_blocks=2, dropout=0.1,
        )
        self.local_branch = CNNBranch(
            in_len=local_len, out_dim=branch_dim,
            base_ch=16, n_stages=n_stages_l,
            res_blocks=2, dropout=0.1,
        )

        fused_dim = branch_dim * 2
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),  # logit
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        gv = batch["global_view"]   # (B, 1, 2001)
        lv = batch["local_view"]    # (B, 1, 201)

        gf = self.global_branch(gv)  # (B, branch_dim)
        lf = self.local_branch(lv)   # (B, branch_dim)

        fused  = torch.cat([gf, lf], dim=1)  # (B, 2*branch_dim)
        logits = self.classifier(fused)       # (B, 1)
        return logits.squeeze(1)              # (B,)


def build_approach1(config: dict = None) -> AstroNetPlusPlus:
    cfg = config or {}
    return AstroNetPlusPlus(
        global_len  = cfg.get("global_len",  2001),
        local_len   = cfg.get("local_len",   201),
        branch_dim  = cfg.get("branch_dim",  256),
        hidden_dim  = cfg.get("hidden_dim",  256),
        dropout     = cfg.get("dropout",     0.3),
        n_stages_g  = cfg.get("n_stages_g",  5),
        n_stages_l  = cfg.get("n_stages_l",  3),
    )


if __name__ == "__main__":
    model = build_approach1()
    print(model)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTrainable parameters: {n_params:,}")

    # Smoke test
    batch = {
        "global_view": torch.randn(4, 1, 2001),
        "local_view":  torch.randn(4, 1, 201),
    }
    out = model(batch)
    print(f"Output shape: {out.shape}  (expected: torch.Size([4]))")
