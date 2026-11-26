# ============================================================
# baseline_dual_view_cnn.py
# Plain dual-view 1D CNN (no residuals, SE, Transformer, or extra views).
# ============================================================

import torch
import torch.nn as nn
from typing import Dict


class ConvPoolBlock(nn.Module):
    """Conv1D → ReLU → MaxPool."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 5):
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ViewBranch(nn.Module):
    """1D CNN branch with adaptive average pooling to a fixed feature vector."""

    def __init__(self, channels=(16, 32, 64), feat_dim: int = 64):
        super().__init__()
        layers = []
        in_ch = 1
        for out_ch in channels:
            layers.append(ConvPoolBlock(in_ch, out_ch))
            in_ch = out_ch
        self.conv = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.proj = nn.Linear(in_ch, feat_dim)
        self.out_dim = feat_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.conv(x)
        feat = self.pool(feat).squeeze(-1)
        return self.proj(feat)


class DualViewCNN(nn.Module):
    """
    Approach 0: plain dual-view 1D CNN.

    Global branch input: (batch, 1, 2001)
    Local branch input:  (batch, 1, 201)
    Output: one logit per example.
    """

    def __init__(
        self,
        global_len: int = 2001,
        local_len: int = 201,
        dropout: float = 0.3,
        feat_dim: int = 64,
        hidden_dim: int = 64,
    ):
        super().__init__()
        self.global_len = global_len
        self.local_len = local_len
        self.global_branch = ViewBranch(channels=(16, 32, 64, 128), feat_dim=feat_dim)
        self.local_branch = ViewBranch(channels=(16, 32, 64), feat_dim=feat_dim)
        fused_dim = feat_dim * 2
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        gv = batch["global_view"]
        lv = batch["local_view"]
        gf = self.global_branch(gv)
        lf = self.local_branch(lv)
        fused = torch.cat([gf, lf], dim=1)
        logits = self.classifier(fused)
        return logits.squeeze(1)


def build_baseline_dual_view(config: dict = None) -> DualViewCNN:
    cfg = config or {}
    return DualViewCNN(
        global_len=cfg.get("global_len", 2001),
        local_len=cfg.get("local_len", 201),
        dropout=cfg.get("dropout", 0.3),
        feat_dim=cfg.get("feat_dim", 64),
        hidden_dim=cfg.get("hidden_dim", 64),
    )


if __name__ == "__main__":
    model = build_baseline_dual_view()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n_params:,}")
    batch = {
        "global_view": torch.randn(4, 1, 2001),
        "local_view": torch.randn(4, 1, 201),
    }
    out = model(batch)
    print(f"Output shape: {out.shape}  (expected: torch.Size([4]))")
