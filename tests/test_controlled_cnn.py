import pytest
import torch

from src.models.controlled_cnn import VARIANT_VIEWS, build_controlled_cnn, count_trainable_parameters


@pytest.mark.parametrize("variant", sorted(VARIANT_VIEWS))
def test_controlled_variants_return_one_logit_per_example(variant):
    model = build_controlled_cnn({"variant": variant, "feature_dim": 8, "hidden_dim": 16})
    batch = {
        "global_view": torch.randn(3, 1, 2001), "local_view": torch.randn(3, 1, 201),
        "secondary_view": torch.randn(3, 1, 201), "odd_view": torch.randn(3, 1, 201),
        "even_view": torch.randn(3, 1, 201),
        "scalar_features": torch.randn(3, 7),
    }
    assert model(batch).shape == (3,)
    assert count_trainable_parameters(model) > 0


def test_scalar_encoder_is_registered_only_for_scalar_variant():
    ordinary = build_controlled_cnn({"variant": "all_views", "feature_dim": 8, "hidden_dim": 16})
    scalar = build_controlled_cnn({"variant": "all_views_scalar", "feature_dim": 8, "hidden_dim": 16})
    assert not any(name.startswith("scalar_encoder.") for name in ordinary.state_dict())
    assert any(name.startswith("scalar_encoder.") for name in scalar.state_dict())
