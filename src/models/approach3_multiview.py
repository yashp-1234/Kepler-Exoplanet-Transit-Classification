# ============================================================
# approach3_multiview.py
# Multi-Diagnostic Deep Network: 6 branches (global flux,
# local flux, secondary eclipse, odd transit, even transit,
# scalar features) fused with cross-branch attention.
# This is our primary benchmark-beating model.
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List


# ── Shared Building Blocks ──────────────────────────────────

class SEBlock1D(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, max(1, channels // reduction)),
            nn.SiLU(),
            nn.Linear(max(1, channels // reduction), channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.pool(x).squeeze(-1)
        w = self.fc(w).unsqueeze(-1)
        return x * w


class ResBlock1D(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 5, dropout: float = 0.1):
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
        res = x
        out = self.act(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        return self.act(out + res)


class LightCurveBranch(nn.Module):
    """
    1D CNN branch for a single light curve view.
    Outputs a fixed-dim feature vector (pooled).
    """
    def __init__(
        self,
        in_len:    int,
        out_dim:   int = 128,
        base_ch:   int = 16,
        n_stages:  int = 4,
        res_blocks: int = 2,
        dropout:   float = 0.1,
    ):
        super().__init__()
        ch = base_ch
        layers = [
            nn.Conv1d(1, ch, kernel_size=7, padding=3),
            nn.BatchNorm1d(ch),
            nn.SiLU(),
        ]
        for _ in range(n_stages):
            next_ch = min(ch * 2, 128)
            layers += [
                nn.Conv1d(ch, next_ch, kernel_size=5, stride=2, padding=2),
                nn.BatchNorm1d(next_ch),
                nn.SiLU(),
            ]
            ch = next_ch
            for _ in range(res_blocks):
                layers.append(ResBlock1D(ch, kernel_size=5, dropout=dropout))

        layers += [nn.AdaptiveAvgPool1d(1)]
        self.backbone = nn.Sequential(*layers)
        self.proj = nn.Sequential(
            nn.Linear(ch, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, L)
        feat = self.backbone(x).squeeze(-1)  # (B, C)
        return self.proj(feat)               # (B, out_dim)


class ScalarBranch(nn.Module):
    """MLP for scalar TCE features."""
    def __init__(self, in_dim: int = 7, out_dim: int = 64, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(64, out_dim),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)  # (B, out_dim)


# ── Cross-Branch Attention ───────────────────────────────────

class CrossBranchAttention(nn.Module):
    """
    Multi-head attention where branch features attend to each other.
    Input: list of per-branch feature vectors (B, D) each.
    Stacked into a sequence (B, n_branches, D), then self-attended.
    Output: updated feature list of the same shape.
    """
    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.norm  = nn.LayerNorm(d_model)
        self.attn  = nn.MultiheadAttention(d_model, n_heads,
                                            dropout=dropout, batch_first=True)
        self.ff    = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.drop  = nn.Dropout(dropout)

    def forward(self, features: List[torch.Tensor]) -> List[torch.Tensor]:
        # Stack: (B, n_branches, D)
        x = torch.stack(features, dim=1)
        # Pre-LN Self-Attention
        xn = self.norm(x)
        attn_out, _ = self.attn(xn, xn, xn)
        x = x + self.drop(attn_out)
        # Pre-LN FF
        x = x + self.drop(self.ff(self.norm2(x)))
        # Unpack back to list
        return [x[:, i, :] for i in range(x.size(1))]


# ── Gated Fusion ─────────────────────────────────────────────

class GatedFusion(nn.Module):
    """
    Learnable gating: soft-weight each branch's contribution.
    Concatenates all branches then applies a gating mechanism.
    """
    def __init__(self, n_branches: int, d_model: int):
        super().__init__()
        total_dim = n_branches * d_model
        self.gate = nn.Sequential(
            nn.Linear(total_dim, n_branches),
            nn.Softmax(dim=-1),
        )
        self.d_model = d_model
        self.n_branches = n_branches

    def forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        # features: list of (B, D)
        cat = torch.cat(features, dim=-1)          # (B, n_branches * D)
        gates = self.gate(cat)                      # (B, n_branches)
        stacked = torch.stack(features, dim=1)      # (B, n_branches, D)
        gated = (stacked * gates.unsqueeze(-1)).sum(dim=1)  # (B, D)
        return gated


# ── Main Model ───────────────────────────────────────────────

class MultiDiagnosticNetwork(nn.Module):
    """
    Approach 3: Multi-Diagnostic Deep Network.

    Six parallel branches:
      1. global_view   (2001 bins) — full orbit
      2. local_view    (201 bins)  — transit detail
      3. secondary_view (201 bins) — secondary eclipse (EB detection)
      4. odd_view      (201 bins)  — odd transits
      5. even_view     (201 bins)  — even transits (depth asymmetry → EB)
      6. scalar_features (7 dims)  — period, depth, SNR, etc.

    Cross-branch attention fuses information across branches.
    Gated fusion weights the contribution of each branch.
    Final MLP produces planet-candidate probability.
    """

    def __init__(
        self,
        global_len:    int   = 2001,
        local_len:     int   = 201,
        branch_dim:    int   = 128,
        scalar_in_dim: int   = 7,
        scalar_dim:    int   = 64,
        attn_heads:    int   = 4,
        attn_layers:   int   = 2,
        dropout:       float = 0.2,
        hidden_dim:    int   = 256,
    ):
        super().__init__()

        # Five light-curve branches (all output branch_dim)
        self.branch_global    = LightCurveBranch(global_len, branch_dim, base_ch=16, n_stages=5)
        self.branch_local     = LightCurveBranch(local_len,  branch_dim, base_ch=16, n_stages=3)
        self.branch_secondary = LightCurveBranch(local_len,  branch_dim, base_ch=16, n_stages=3)
        self.branch_odd       = LightCurveBranch(local_len,  branch_dim, base_ch=16, n_stages=3)
        self.branch_even      = LightCurveBranch(local_len,  branch_dim, base_ch=16, n_stages=3)

        # Scalar branch (different dim, project up to branch_dim)
        self.branch_scalar  = ScalarBranch(scalar_in_dim, scalar_dim, dropout)
        self.scalar_proj    = nn.Linear(scalar_dim, branch_dim)

        n_branches = 6

        # Cross-branch attention stacked layers
        self.cross_attn_layers = nn.ModuleList([
            CrossBranchAttention(branch_dim, n_heads=attn_heads, dropout=dropout)
            for _ in range(attn_layers)
        ])

        # Gated fusion
        self.gated_fusion = GatedFusion(n_branches, branch_dim)

        # Also concatenate all branches directly (residual connection style)
        total_dim = n_branches * branch_dim + branch_dim  # cross-attn fused + direct concat

        self.classifier = nn.Sequential(
            nn.Linear(total_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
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
        gv  = batch["global_view"]      # (B, 1, 2001)
        lv  = batch["local_view"]       # (B, 1, 201)
        sv  = batch["secondary_view"]   # (B, 1, 201)
        ov  = batch["odd_view"]         # (B, 1, 201)
        ev  = batch["even_view"]        # (B, 1, 201)
        sc  = batch["scalar_features"]  # (B, D_scalar)

        # Branch forward passes
        f_global    = self.branch_global(gv)       # (B, D)
        f_local     = self.branch_local(lv)        # (B, D)
        f_secondary = self.branch_secondary(sv)    # (B, D)
        f_odd       = self.branch_odd(ov)          # (B, D)
        f_even      = self.branch_even(ev)         # (B, D)
        f_scalar    = self.scalar_proj(            # (B, D)
            self.branch_scalar(sc)
        )

        features = [f_global, f_local, f_secondary, f_odd, f_even, f_scalar]

        # Direct concatenation (preserved for residual path)
        direct_cat = torch.cat(features, dim=-1)  # (B, 6*D)

        # Cross-branch attention
        for layer in self.cross_attn_layers:
            features = layer(features)

        # Gated fusion of attended features
        fused = self.gated_fusion(features)        # (B, D)

        # Combine residual + attended
        combined = torch.cat([direct_cat, fused], dim=-1)  # (B, 7*D)

        logits = self.classifier(combined)         # (B, 1)
        return logits.squeeze(1)                   # (B,)


def build_approach3(config: dict = None) -> MultiDiagnosticNetwork:
    cfg = config or {}
    return MultiDiagnosticNetwork(
        global_len    = cfg.get("global_len",    2001),
        local_len     = cfg.get("local_len",     201),
        branch_dim    = cfg.get("branch_dim",    128),
        scalar_in_dim = cfg.get("scalar_in_dim", 7),
        scalar_dim    = cfg.get("scalar_dim",    64),
        attn_heads    = cfg.get("attn_heads",    4),
        attn_layers   = cfg.get("attn_layers",   2),
        dropout       = cfg.get("dropout",       0.2),
        hidden_dim    = cfg.get("hidden_dim",    256),
    )


if __name__ == "__main__":
    model = build_approach3()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Approach 3 — Trainable parameters: {n_params:,}")

    batch = {
        "global_view":    torch.randn(4, 1, 2001),
        "local_view":     torch.randn(4, 1, 201),
        "secondary_view": torch.randn(4, 1, 201),
        "odd_view":       torch.randn(4, 1, 201),
        "even_view":      torch.randn(4, 1, 201),
        "scalar_features": torch.randn(4, 7),
    }
    out = model(batch)
    print(f"Output shape: {out.shape}  (expected: torch.Size([4]))")
