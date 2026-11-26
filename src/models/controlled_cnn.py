"""Controlled multi-view CNN used for final DR25 ablation experiments."""

from __future__ import annotations

from typing import Dict, Iterable

import torch
import torch.nn as nn

VARIANT_VIEWS = {
    "global_local": ("global_view", "local_view"),
    "global_local_secondary": ("global_view", "local_view", "secondary_view"),
    "global_local_odd_even": ("global_view", "local_view", "odd_view", "even_view"),
    "all_views": ("global_view", "local_view", "secondary_view", "odd_view", "even_view"),
    "all_views_scalar": (
        "global_view", "local_view", "secondary_view", "odd_view", "even_view",
        "scalar_features",
    ),
}


class Encoder1D(nn.Module):
    def __init__(self, channels: tuple[int, ...], feature_dim: int):
        super().__init__()
        layers: list[nn.Module] = []
        in_channels = 1
        for out_channels in channels:
            layers.extend([
                nn.Conv1d(in_channels, out_channels, 5, padding=2),
                nn.BatchNorm1d(out_channels), nn.SiLU(), nn.MaxPool1d(2),
            ])
            in_channels = out_channels
        self.network = nn.Sequential(*layers, nn.AdaptiveAvgPool1d(1))
        self.projection = nn.Sequential(nn.Linear(in_channels, feature_dim), nn.LayerNorm(feature_dim), nn.SiLU())

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.projection(self.network(value).squeeze(-1))


class ControlledMultiViewCNN(nn.Module):
    def __init__(
        self, variant: str = "all_views", feature_dim: int = 64,
        hidden_dim: int = 128, dropout: float = 0.3,
    ):
        super().__init__()
        if variant not in VARIANT_VIEWS:
            raise ValueError(f"Unknown variant {variant!r}; choose from {sorted(VARIANT_VIEWS)}")
        self.variant = variant
        self.views = VARIANT_VIEWS[variant]
        self.global_encoder = Encoder1D((16, 32, 64, 128), feature_dim)
        self.diagnostic_encoder = Encoder1D((16, 32, 64), feature_dim)
        self.scalar_encoder = (
            nn.Sequential(
                nn.Linear(7, feature_dim), nn.LayerNorm(feature_dim), nn.SiLU(),
                nn.Dropout(dropout), nn.Linear(feature_dim, feature_dim), nn.SiLU(),
            )
            if "scalar_features" in self.views else None
        )
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim * len(self.views), hidden_dim), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, 1),
        )

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        missing = [name for name in self.views if name not in batch]
        if missing:
            raise KeyError(f"Batch is missing required views: {missing}")
        features = []
        for name in self.views:
            if name == "scalar_features":
                if self.scalar_encoder is None:
                    raise RuntimeError("Scalar encoder is unavailable for this model variant")
                features.append(self.scalar_encoder(batch[name]))
                continue
            encoder = self.global_encoder if name == "global_view" else self.diagnostic_encoder
            features.append(encoder(batch[name]))
        return self.classifier(torch.cat(features, dim=1)).squeeze(1)


def build_controlled_cnn(config: dict | None = None) -> ControlledMultiViewCNN:
    config = config or {}
    return ControlledMultiViewCNN(
        variant=config.get("variant", "all_views"),
        feature_dim=int(config.get("feature_dim", 64)),
        hidden_dim=int(config.get("hidden_dim", 128)),
        dropout=float(config.get("dropout", 0.3)),
    )


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
