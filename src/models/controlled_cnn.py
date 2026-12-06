"""Controlled multi-view CNN used for final DR25 ablation experiments."""

from __future__ import annotations

from typing import Dict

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
    "all_views_scalar_cross_attn": (
        "global_view", "local_view", "secondary_view", "odd_view", "even_view",
        "scalar_features",
    ),
    # Pixel-centroid ablations: phase-folded photocenter-shift views computed
    # from the per-cadence MOM_CENTR1/2 pixel centroids.
    "global_local_centroid": (
        "global_view", "local_view", "centroid_global_view", "centroid_local_view",
    ),
    "all_views_scalar_centroid_cross_attn": (
        "global_view", "local_view", "secondary_view", "odd_view", "even_view",
        "scalar_features", "centroid_global_view", "centroid_local_view",
    ),
}

PRIMARY_VIEWS = ("global_view", "local_view")
CENTROID_VIEWS = ("centroid_global_view", "centroid_local_view")


def variant_uses_scalars(variant: str) -> bool:
    return "scalar_features" in VARIANT_VIEWS.get(variant, ())


def variant_uses_centroids(variant: str) -> bool:
    return any(name in VARIANT_VIEWS.get(variant, ()) for name in CENTROID_VIEWS)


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
        self.projection = nn.Sequential(
            nn.Linear(in_channels, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.SiLU(),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.projection(self.network(value).squeeze(-1))


class ControlledMultiViewCNN(nn.Module):
    def __init__(
        self,
        variant: str = "all_views",
        feature_dim: int = 64,
        hidden_dim: int = 128,
        dropout: float = 0.3,
        fusion: str | None = None,
        num_heads: int = 4,
    ):
        super().__init__()
        if variant not in VARIANT_VIEWS:
            raise ValueError(f"Unknown variant {variant!r}; choose from {sorted(VARIANT_VIEWS)}")
        self.variant = variant
        self.views = VARIANT_VIEWS[variant]

        if fusion is None:
            self.fusion = "cross_attention" if variant.endswith("_cross_attn") else "concat"
        else:
            self.fusion = fusion

        self.global_encoder = Encoder1D((16, 32, 64, 128), feature_dim)
        self.diagnostic_encoder = Encoder1D((16, 32, 64), feature_dim)
        self.scalar_encoder = (
            nn.Sequential(
                nn.Linear(7, feature_dim), nn.LayerNorm(feature_dim), nn.SiLU(),
                nn.Dropout(dropout), nn.Linear(feature_dim, feature_dim), nn.SiLU(),
            )
            if "scalar_features" in self.views else None
        )
        # Centroid shifts are a different physical quantity from flux, so they
        # get their own encoders rather than sharing the flux weights.  They
        # are only registered for centroid variants, leaving every earlier
        # variant's parameters and initialization unchanged.
        uses_centroids = variant_uses_centroids(variant)
        self.centroid_global_encoder = (
            Encoder1D((16, 32, 64, 128), feature_dim) if uses_centroids else None
        )
        self.centroid_local_encoder = (
            Encoder1D((16, 32, 64), feature_dim) if uses_centroids else None
        )

        if self.fusion == "cross_attention":
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=feature_dim,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True,
            )
            self.attn_norm = nn.LayerNorm(feature_dim)
            classifier_in_dim = feature_dim * len(PRIMARY_VIEWS)
        elif self.fusion == "concat":
            self.cross_attn = None
            self.attn_norm = None
            classifier_in_dim = feature_dim * len(self.views)
        else:
            raise ValueError(f"Unknown fusion mode {self.fusion!r}; choose 'concat' or 'cross_attention'")

        self.classifier = nn.Sequential(
            nn.Linear(classifier_in_dim, hidden_dim), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, 1),
        )

    def _encode_view(self, name: str, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        if name == "scalar_features":
            if self.scalar_encoder is None:
                raise RuntimeError("Scalar encoder is unavailable for this model variant")
            return self.scalar_encoder(batch[name])
        if name in CENTROID_VIEWS:
            encoder = (
                self.centroid_global_encoder if name == "centroid_global_view"
                else self.centroid_local_encoder
            )
            if encoder is None:
                raise RuntimeError("Centroid encoders are unavailable for this model variant")
            return encoder(batch[name])
        encoder = self.global_encoder if name == "global_view" else self.diagnostic_encoder
        return encoder(batch[name])

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        missing = [name for name in self.views if name not in batch]
        if missing:
            raise KeyError(f"Batch is missing required views: {missing}")

        if self.fusion == "cross_attention":
            primary_tokens = torch.stack(
                [self._encode_view(name, batch) for name in PRIMARY_VIEWS],
                dim=1,
            )
            context_names = [name for name in self.views if name not in PRIMARY_VIEWS]
            if context_names:
                context_tokens = torch.stack(
                    [self._encode_view(name, batch) for name in context_names],
                    dim=1,
                )
                attn_out, _ = self.cross_attn(
                    query=primary_tokens,
                    key=context_tokens,
                    value=context_tokens,
                )
                fused_tokens = self.attn_norm(primary_tokens + attn_out)
            else:
                fused_tokens = primary_tokens
            fused = fused_tokens.flatten(start_dim=1)
        else:
            features = [self._encode_view(name, batch) for name in self.views]
            fused = torch.cat(features, dim=1)

        return self.classifier(fused).squeeze(1)


def build_controlled_cnn(config: dict | None = None) -> ControlledMultiViewCNN:
    config = config or {}
    return ControlledMultiViewCNN(
        variant=config.get("variant", "all_views"),
        feature_dim=int(config.get("feature_dim", 64)),
        hidden_dim=int(config.get("hidden_dim", 128)),
        dropout=float(config.get("dropout", 0.3)),
        fusion=config.get("fusion"),
        num_heads=int(config.get("num_heads", 4)),
    )


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)