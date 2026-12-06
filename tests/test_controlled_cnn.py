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
        "centroid_global_view": torch.randn(3, 1, 2001),
        "centroid_local_view": torch.randn(3, 1, 201),
    }
    assert model(batch).shape == (3,)
    assert count_trainable_parameters(model) > 0


def test_scalar_encoder_is_registered_only_for_scalar_variant():
    ordinary = build_controlled_cnn({"variant": "all_views", "feature_dim": 8, "hidden_dim": 16})
    scalar = build_controlled_cnn({"variant": "all_views_scalar", "feature_dim": 8, "hidden_dim": 16})
    assert not any(name.startswith("scalar_encoder.") for name in ordinary.state_dict())
    assert any(name.startswith("scalar_encoder.") for name in scalar.state_dict())


def test_centroid_encoders_are_registered_only_for_centroid_variants():
    for variant in VARIANT_VIEWS:
        model = build_controlled_cnn({"variant": variant, "feature_dim": 8, "hidden_dim": 16})
        has_centroid = any(name.startswith("centroid_") for name in model.state_dict())
        assert has_centroid == ("centroid" in variant), variant


def test_centroid_variant_requires_centroid_views():
    model = build_controlled_cnn({"variant": "global_local_centroid", "feature_dim": 8, "hidden_dim": 16})
    with pytest.raises(KeyError):
        model({"global_view": torch.randn(2, 1, 2001), "local_view": torch.randn(2, 1, 201)})


def test_centroid_cross_attention_uses_centroids_as_context_tokens():
    torch.manual_seed(0)
    model = build_controlled_cnn({"variant": "all_views_scalar_centroid_cross_attn"}).eval()
    assert model.fusion == "cross_attention"
    # Classifier width matches the two-token global+local baseline.
    assert model.classifier[0].in_features == 128
    batch = {
        "global_view": torch.randn(2, 1, 2001), "local_view": torch.randn(2, 1, 201),
        "secondary_view": torch.randn(2, 1, 201), "odd_view": torch.randn(2, 1, 201),
        "even_view": torch.randn(2, 1, 201), "scalar_features": torch.randn(2, 7),
        "centroid_global_view": torch.randn(2, 1, 2001),
        "centroid_local_view": torch.randn(2, 1, 201),
    }
    shifted = dict(batch, centroid_local_view=batch["centroid_local_view"] + 5.0)
    with torch.no_grad():
        assert not torch.allclose(model(batch), model(shifted))


def test_existing_variants_are_unchanged_by_centroid_support():
    # Parameter counts of the variants trained before centroid support existed.
    expected = {
        "global_local": 97_089,
        "all_views": 121_665,
        "all_views_scalar": 134_657,
        "all_views_scalar_cross_attn": 118_657,
    }
    for variant, count in expected.items():
        model = build_controlled_cnn({"variant": variant})
        assert count_trainable_parameters(model) == count, variant
        assert not any(name.startswith("centroid_") for name in model.state_dict())
