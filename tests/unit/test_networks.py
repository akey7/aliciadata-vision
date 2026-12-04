"""Tests for the network architectures (CPU, tiny inputs)."""

import pytest
import torch
from pydantic import ValidationError

from aliciadata_vision.models.networks import (
    SmallCNN,
    SmallCNNConfig,
    build_network,
    count_parameters,
    load_network_config,
)
from aliciadata_vision.utils.paths import find_project_root


def test_small_cnn_outputs_one_logit_per_image() -> None:
    model = build_network(SmallCNNConfig(widths=(4, 8)))
    assert isinstance(model, SmallCNN)
    out = model(torch.zeros(3, 1, 32, 32))
    assert out.shape == (3,)
    assert out.dtype == torch.float32


def test_small_cnn_accepts_other_sizes_and_three_channels() -> None:
    model = build_network(SmallCNNConfig(in_channels=3, widths=(4, 8, 16)))
    model.eval()
    assert model(torch.rand(2, 3, 48, 64)).shape == (2,)


def test_parameter_count_grows_with_width() -> None:
    small = count_parameters(build_network(SmallCNNConfig(widths=(4, 8))))
    large = count_parameters(build_network(SmallCNNConfig(widths=(8, 16))))
    assert 0 < small < large


def test_config_validation() -> None:
    with pytest.raises(ValidationError):
        SmallCNNConfig(widths=(4, 0))
    with pytest.raises(ValidationError):
        SmallCNNConfig(widths=())
    with pytest.raises(ValidationError):
        SmallCNNConfig(dropout=1.0)
    with pytest.raises(ValidationError):
        SmallCNNConfig(depth=3)  # type: ignore[call-arg]


def test_repository_network_config() -> None:
    config = load_network_config(find_project_root() / "configs" / "model" / "small_cnn.yaml")
    assert config.in_channels == 1
    assert config.widths == (32, 64, 128, 256)
    model = build_network(config)
    model.eval()
    assert model(torch.zeros(1, 1, 224, 224)).shape == (1,)
