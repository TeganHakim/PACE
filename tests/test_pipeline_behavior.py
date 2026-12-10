"""Small CPU-only behavioral tests for the final PACE pipeline.

Uses synthetic tensors and stub fusion components. No dataset, GPU, pretrained
weights, training run, or experimental outputs are required.
"""
import ast
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from pace.models import SpatialQualityEstimator, ReliabilityGate, LocalCrossFuse

ROOT = Path(__file__).resolve().parents[1]


def _load_module(name, relative_path):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("batch,channels,height,width", [
    (1, 132, 16, 16),
    (3, 132, 32, 32),
])
def test_quality_estimator_shape_range_and_batch(batch, channels, height, width):
    """Quality predictions retain batch size and stay in the [0, 1] range."""
    model = SpatialQualityEstimator(in_channels=channels).eval()
    with torch.no_grad():
        result = model(torch.randn(batch, channels, height, width))
    assert result.shape == (batch, 1, 8, 8)
    assert torch.isfinite(result).all()
    assert ((result >= 0) & (result <= 1)).all()


def test_quality_estimator_backpropagates():
    """A quality-map loss must update the estimator's trainable parameters."""
    model = SpatialQualityEstimator(in_channels=132)
    predicted = model(torch.randn(2, 132, 16, 16))
    loss = F.mse_loss(predicted, torch.rand_like(predicted))
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.requires_grad]
    assert gradients and all(g is not None for g in gradients)
    assert all(torch.isfinite(g).all() for g in gradients)


def test_quality_estimator_state_dict_round_trip(tmp_path):
    """A saved estimator state dict loads strictly and reproduces predictions."""
    torch.manual_seed(13)
    original = SpatialQualityEstimator(in_channels=132).eval()
    sample = torch.randn(1, 132, 16, 16)
    path = tmp_path / "estimator.pt"
    torch.save({"model_state_dict": original.state_dict()}, path)
    restored = SpatialQualityEstimator(in_channels=132).eval()
    restored.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True)["model_state_dict"],
        strict=True,
    )
    with torch.no_grad():
        torch.testing.assert_close(original(sample), restored(sample), rtol=0, atol=0)


def test_degradation_features_are_deterministic_and_four_channel():
    """Fixed image features have the expected layout and repeat exactly."""
    module = _load_module(
        "pace_test_degradation_features",
        "prototyping/quality_estimator/degradation_features.py",
    )
    image = torch.rand(2, 1, 24, 24)
    first = module.degradation_features(image)
    second = module.degradation_features(image)
    assert first.shape == (2, 4, 24, 24)
    assert torch.isfinite(first).all()
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    assert (first >= 0).all()


def _quality_loss_from_training_source():
    """Extract the real loss function without importing training dependencies."""
    source = (ROOT / "prototyping/quality_estimator/train.py").read_text()
    tree = ast.parse(source)
    node = next(
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "quality_loss"
    )
    module = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    namespace = {
        "F": F,
        "LOSS_WEIGHT_STRENGTH": 4.0,
        "SMOOTH_L1_WEIGHT": 0.25,
        "SMOOTH_L1_BETA": 0.1,
    }
    exec(compile(module, "<quality_loss>", "exec"), namespace)
    return namespace["quality_loss"]


def test_training_loss_zero_for_perfect_prediction():
    """The implemented weighted training loss is zero for identical maps."""
    loss = _quality_loss_from_training_source()
    target = torch.rand(2, 1, 8, 8)
    assert loss(target, target).item() == pytest.approx(0.0)


def test_training_loss_penalizes_errors_and_has_gradients():
    """Wrong quality predictions incur finite loss with useful gradients."""
    loss = _quality_loss_from_training_source()
    prediction = torch.full((1, 1, 8, 8), 0.5, requires_grad=True)
    target = torch.zeros_like(prediction)
    value = loss(prediction, target)
    assert value.item() > 0
    value.backward()
    assert prediction.grad is not None
    assert torch.isfinite(prediction.grad).all()


def test_quality_predictions_feed_gate_and_fusion_without_selected_patches():
    """Quality -> gate -> fusion bypass uses the more reliable source.

    The real estimator and gate classes are used; only their outputs are
    controlled to make the routing decision deterministic.
    """
    from test_selective_fusion import FakeEncoder, FakeBaseline

    estimator = SpatialQualityEstimator(in_channels=132).eval()
    features = torch.randn(1, 132, 16, 16)
    with torch.no_grad():
        estimated = estimator(features)
    assert estimated.shape == (1, 1, 8, 8)

    rgb_quality = torch.ones_like(estimated)
    ir_quality = torch.zeros_like(estimated)
    gate = ReliabilityGate().eval()
    with torch.no_grad():
        for layer in gate.network:
            if isinstance(layer, torch.nn.Conv2d):
                layer.weight.zero_()
                layer.bias.zero_()
        gate.network[-1].bias.fill_(-10.0)
        route = gate(rgb_quality, ir_quality)
    assert torch.count_nonzero(route) == 0

    rgb_encoder, ir_encoder, baseline = FakeEncoder(), FakeEncoder(), FakeBaseline()
    fusion = LocalCrossFuse(
        rgb_encoder, ir_encoder, baseline,
        grid_size=8, context_features=4, batch_size=3,
    )
    rgb = torch.full((1, 1, 64, 64), 0.2)
    ir = torch.full((1, 1, 64, 64), 0.8)
    output = fusion(rgb, ir, rgb_quality, ir_quality, route)
    torch.testing.assert_close(output["out"], rgb)
    assert output["fused_count"] == 0
    assert baseline.attention_calls == 0


def test_transfer_ratio_known_values_and_empty_reference():
    """Transfer ratio is an L2 ratio; undefined reference shifts yield NaN."""
    metrics = _load_module("pace_test_fusion_metrics", "evaluation/fusion_metrics.py")
    clean = np.zeros((4, 4), dtype=np.float32)
    source = np.ones_like(clean)
    fused = np.full_like(clean, 0.5)
    mask = np.ones_like(clean, dtype=bool)
    assert metrics.transfer_ratio(fused, clean, source, clean, mask) == pytest.approx(0.5)
    assert np.isnan(metrics.transfer_ratio(fused, clean, clean, clean, mask))
    assert np.isnan(metrics.transfer_ratio(fused, clean, source, clean, ~mask))


def test_edge_f1_empty_identical_and_missing_edges():
    """Empty/identical edge maps and one-sided edges follow metric contracts."""
    metrics = _load_module("pace_test_edge_metrics", "evaluation/fusion_metrics.py")
    blank = np.zeros((64, 64), dtype=np.float32)
    square = blank.copy()
    square[16:48, 16:48] = 1.0
    assert metrics.edge_f1(blank, blank) == pytest.approx(1.0)
    assert metrics.edge_f1(square, square) == pytest.approx(1.0)
    assert metrics.edge_f1(square, blank) == pytest.approx(0.0)


def test_qabf_is_finite_for_edges_and_nan_for_flat_sources():
    """Q_AB/F returns a bounded score when source edges exist."""
    metrics = _load_module("pace_test_qabf_metrics", "evaluation/fusion_metrics.py")
    flat = np.zeros((64, 64), dtype=np.float32)
    square = flat.copy()
    square[16:48, 16:48] = 1.0
    assert np.isnan(metrics.qabf(flat, flat, flat))
    score = metrics.qabf(square, square, square)
    assert np.isfinite(score)
    assert 0 <= score <= 1
