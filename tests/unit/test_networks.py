"""Tests for the network architectures (CPU, tiny inputs)."""

import pytest
import torch
from pydantic import ValidationError

from aliciadata_vision.models.networks import (
    ResNetClassifier,
    ResNetConfig,
    SmallCNN,
    SmallCNNConfig,
    build_network,
    count_parameters,
    load_network_config,
    parse_network_config,
)
from aliciadata_vision.utils.paths import find_project_root


def test_small_cnn_outputs_one_logit_per_image() -> None:
    model = build_network(SmallCNNConfig(widths=(4, 8), norm_groups=4))
    assert isinstance(model, SmallCNN)
    out = model(torch.zeros(3, 1, 32, 32))
    assert out.shape == (3,)
    assert out.dtype == torch.float32


def test_small_cnn_accepts_other_sizes_and_three_channels() -> None:
    model = build_network(SmallCNNConfig(in_channels=3, widths=(4, 8, 16), norm_groups=4))
    model.eval()
    assert model(torch.rand(2, 3, 48, 64)).shape == (2,)


def test_parameter_count_grows_with_width() -> None:
    small = count_parameters(build_network(SmallCNNConfig(widths=(4, 8), norm_groups=4)))
    large = count_parameters(build_network(SmallCNNConfig(widths=(8, 16), norm_groups=4)))
    assert 0 < small < large


def test_batch_norm_is_the_default_and_group_norm_is_available() -> None:
    batch = build_network(SmallCNNConfig(widths=(4, 8)))
    group = build_network(SmallCNNConfig(widths=(4, 8), norm="group", norm_groups=4))
    assert any(isinstance(m, torch.nn.BatchNorm2d) for m in batch.modules())
    assert any(isinstance(m, torch.nn.GroupNorm) for m in group.modules())
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in group.modules())


def test_group_norm_same_output_in_train_and_eval_mode() -> None:
    # No running statistics: without dropout, training and evaluation mode agree exactly.
    torch.manual_seed(0)
    config = SmallCNNConfig(widths=(4, 8), norm="group", norm_groups=4, dropout=0.0)
    model = build_network(config)
    images = torch.rand(4, 1, 32, 32)
    model.train()
    trained = model(images)
    model.eval()
    torch.testing.assert_close(trained, model(images))
    # Each image's output does not depend on the rest of the batch.
    torch.testing.assert_close(model(images[:1]), trained[:1])


def test_norm_groups_must_divide_widths() -> None:
    with pytest.raises(ValidationError, match="does not divide"):
        SmallCNNConfig(widths=(4, 12), norm="group", norm_groups=8)
    SmallCNNConfig(widths=(4, 12), norm="batch", norm_groups=8)  # ignored for batch norm


def test_config_validation() -> None:
    with pytest.raises(ValidationError):
        SmallCNNConfig(widths=(4, 0))
    with pytest.raises(ValidationError):
        SmallCNNConfig(widths=())
    with pytest.raises(ValidationError):
        SmallCNNConfig(dropout=1.0)
    with pytest.raises(ValidationError):
        SmallCNNConfig(depth=3)  # type: ignore[call-arg]


# ---------------------------------------------------------------------------------------
# ResNet-18 (stage D2). No test downloads ImageNet weights: pretrained configs are built
# with load_pretrained=False, which gives the same structure and freezing.
# ---------------------------------------------------------------------------------------


def _resnet(trainable: str, pretrained: bool = True) -> ResNetClassifier:
    config = ResNetConfig(pretrained=pretrained, trainable=trainable)  # type: ignore[arg-type]
    model = build_network(config, load_pretrained=False)
    assert isinstance(model, ResNetClassifier)
    return model


def _trainable_names(model: torch.nn.Module) -> set[str]:
    """``head`` or the backbone child (``layer4``, ...) of every trainable parameter."""
    names = set()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            parts = name.split(".")
            names.add(parts[0] if parts[0] == "head" else parts[1])
    return names


def test_resnet_outputs_one_logit_per_image() -> None:
    model = _resnet("all", pretrained=False)
    model.eval()
    out = model(torch.rand(2, 3, 64, 64))
    assert out.shape == (2,)
    assert not hasattr(model.backbone, "fc")  # the 1000-class layer is gone


def test_resnet_regimes_train_the_right_layers() -> None:
    head = _resnet("head")
    assert _trainable_names(head) == {"head"}
    assert count_parameters(head) == 512 + 1
    assert _trainable_names(_resnet("layer4")) == {"head", "layer4"}
    full = _resnet("all")
    assert count_parameters(full) == count_parameters(full, trainable_only=False)
    assert count_parameters(head, trainable_only=False) == count_parameters(full)


def test_resnet_frozen_layers_stay_in_eval_mode() -> None:
    model = _resnet("layer4")
    model.train()
    assert model.training and model.head.training and model.backbone.layer4.training
    assert not model.backbone.layer3.training and not model.backbone.bn1.training
    # A training-mode forward pass leaves the frozen BatchNorm statistics untouched.
    before = model.backbone.bn1.running_mean.clone()
    model(torch.rand(4, 3, 64, 64))
    torch.testing.assert_close(model.backbone.bn1.running_mean, before)
    model.eval()
    assert not model.backbone.layer4.training


def test_resnet_config_validation() -> None:
    with pytest.raises(ValidationError, match="trainable: all"):
        ResNetConfig(pretrained=False, trainable="head")
    with pytest.raises(ValidationError):
        ResNetConfig(in_channels=1)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ResNetConfig(arch="resnet50")  # type: ignore[arg-type]


def test_parse_network_config_dispatches_on_kind() -> None:
    assert isinstance(parse_network_config({"kind": "small_cnn"}), SmallCNNConfig)
    resnet = parse_network_config({"kind": "resnet", "trainable": "layer4"})
    assert isinstance(resnet, ResNetConfig) and resnet.trainable == "layer4"
    with pytest.raises(ValidationError):
        parse_network_config({"kind": "vit"})
    with pytest.raises(ValidationError):
        parse_network_config({"widths": [4]})  # kind is required


def test_repository_resnet_configs() -> None:
    root = find_project_root() / "configs" / "model"
    regimes = {}
    for name in ("frozen", "partial", "full", "scratch"):
        config = load_network_config(root / f"resnet18_{name}.yaml")
        assert isinstance(config, ResNetConfig)
        assert config.name == f"resnet18_{name}" and config.in_channels == 3
        regimes[name] = (config.pretrained, config.trainable)
    assert regimes == {
        "frozen": (True, "head"),
        "partial": (True, "layer4"),
        "full": (True, "all"),
        "scratch": (False, "all"),
    }


def test_repository_network_config() -> None:
    config = load_network_config(find_project_root() / "configs" / "model" / "small_cnn.yaml")
    assert config.in_channels == 1
    assert config.widths == (32, 64, 128, 256)
    assert config.norm == "batch"
    model = build_network(config)
    model.eval()
    assert model(torch.zeros(1, 1, 224, 224)).shape == (1,)
