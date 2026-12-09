"""Neural-network classifiers (stage D).

Every network maps a batch of preprocessed images ``(B, C, H, W)`` to one logit per image,
shape ``(B,)``; ``sigmoid(logit)`` is the probability of class 1 (benzene ring).

- :class:`SmallCNN`: the from-scratch CNN baseline (stage D1). Global average pooling
  before the head makes it largely independent of where the ring is in the image.
- :class:`ResNetClassifier`: a torchvision ResNet-18 (stage D2) under one of the four
  transfer-learning regimes (``pretrained`` x ``trainable``).

Network configs live in ``configs/model/*.yaml``; the ``kind`` field selects the class.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal, Self

import torch
import torchvision
import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    field_validator,
    model_validator,
)
from torch import nn


class SmallCNNConfig(BaseModel):
    """Config of :class:`SmallCNN`.

    Attributes:
        kind: Always ``small_cnn``.
        name: Short model name, used in run and evaluation outputs.
        in_channels: Image channels; must match the preprocessing config's ``channels``.
        widths: Output channels of each stage. Each stage is two 3 x 3 conv-norm-ReLU layers
            and a 2 x 2 max pool, so the input side must be divisible by
            ``2 ** len(widths)`` (224 with 4 stages gives 14 x 14 feature maps).
        norm: Normalization after each conv. ``batch`` (BatchNorm, the default) normalizes
            with batch statistics in training but running averages in evaluation; the
            training loop recomputes those averages before each validation pass
            (``training.bn_recalibration_images``), because without that the lag made
            validation predictions collapse to one class on many epochs. ``group``
            (GroupNorm) has no running averages, but with global average pooling it left
            most seeds stuck at chance (docs/SYSTEM_ARCHITECTURE.md, section 8). Both are
            kept so every run can be reproduced.
        norm_groups: Channel groups per GroupNorm layer; must divide every width. Ignored
            for BatchNorm.
        dropout: Dropout before the linear head.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["small_cnn"] = "small_cnn"
    name: str = Field(default="small_cnn", min_length=1)
    in_channels: Literal[1, 3] = 1
    widths: tuple[int, ...] = Field(default=(32, 64, 128, 256), min_length=1)
    norm: Literal["batch", "group"] = "batch"
    norm_groups: int = Field(default=8, ge=1)
    dropout: float = Field(default=0.2, ge=0.0, lt=1.0)

    @field_validator("widths")
    @classmethod
    def _check_widths(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        if any(width < 1 for width in value):
            raise ValueError("widths must be positive")
        return value

    @model_validator(mode="after")
    def _check_groups(self) -> SmallCNNConfig:
        if self.norm == "group":
            bad = [width for width in self.widths if width % self.norm_groups]
            if bad:
                raise ValueError(f"norm_groups {self.norm_groups} does not divide widths {bad}")
        return self


class ResNetConfig(BaseModel):
    """Config of :class:`ResNetClassifier` (stage D2 transfer learning).

    The four regimes of CLAUDE.md section 5 are combinations of two settings:

    ========================  ==============  ===============
    Regime                    ``pretrained``  ``trainable``
    ========================  ==============  ===============
    (a) frozen + linear head  true            ``head``
    (b) partial fine-tuning   true            ``layer4``
    (c) full fine-tuning      true            ``all``
    (d) random init           false           ``all``
    ========================  ==============  ===============

    Attributes:
        kind: Always ``resnet``.
        name: Short model name, used in run and evaluation outputs.
        arch: torchvision architecture (only ResNet-18 for now).
        in_channels: Always 3: the grayscale image is copied to three channels and
            ImageNet-normalized by the preprocessing (``configs/preprocess/default.yaml``).
        pretrained: Start from torchvision's ImageNet weights (``IMAGENET1K_V1``) instead of
            random initialization.
        trainable: What is trained. ``head``: only the new linear head. ``layer4``: the last
            residual stage and the head. ``all``: every layer. Frozen layers keep their
            ImageNet weights **and** BatchNorm running statistics (their BatchNorm layers
            stay in evaluation mode during training and are not recalibrated).
        dropout: Dropout before the linear head (0.2, as in the small CNN).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["resnet"] = "resnet"
    name: str = Field(default="resnet18", min_length=1)
    arch: Literal["resnet18"] = "resnet18"
    in_channels: Literal[3] = 3
    pretrained: bool = True
    trainable: Literal["head", "layer4", "all"] = "all"
    dropout: float = Field(default=0.2, ge=0.0, lt=1.0)

    @model_validator(mode="after")
    def _check_regime(self) -> ResNetConfig:
        if not self.pretrained and self.trainable != "all":
            raise ValueError(
                "a randomly initialized backbone must be trained in full (trainable: all); "
                "frozen random features are not one of the regimes"
            )
        return self


NetworkConfig = Annotated[SmallCNNConfig | ResNetConfig, Field(discriminator="kind")]
_NETWORK_ADAPTER: TypeAdapter[SmallCNNConfig | ResNetConfig] = TypeAdapter(NetworkConfig)


def _conv_norm_relu(in_channels: int, out_channels: int, config: SmallCNNConfig) -> nn.Sequential:
    norm: nn.Module = (
        nn.GroupNorm(config.norm_groups, out_channels)
        if config.norm == "group"
        else nn.BatchNorm2d(out_channels)
    )
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        norm,
        nn.ReLU(inplace=True),
    )


class SmallCNN(nn.Module):
    """A small VGG-style CNN trained from scratch.

    Input ``(B, in_channels, H, W)``; output logits ``(B,)``.
    """

    def __init__(self, config: SmallCNNConfig) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        channels: int = config.in_channels
        for width in config.widths:
            layers += [
                _conv_norm_relu(channels, width, config),
                _conv_norm_relu(width, width, config),
            ]
            layers.append(nn.MaxPool2d(2))
            channels = width
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(config.dropout), nn.Linear(channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Logits ``(B,)`` for images ``(B, C, H, W)``."""
        logits: torch.Tensor = self.head(self.pool(self.features(x)))
        return logits.squeeze(1)


# ImageNet weights per architecture (torchvision downloads them once into its cache,
# TORCH_HOME, on first use; never into data/ or output/).
_PRETRAINED_WEIGHTS = {"resnet18": torchvision.models.ResNet18_Weights.IMAGENET1K_V1}
# Backbone children that are frozen in each ``trainable`` setting.
_RESNET_CHILDREN = ("conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3", "layer4")
_FROZEN_CHILDREN: dict[str, tuple[str, ...]] = {
    "head": _RESNET_CHILDREN,
    "layer4": _RESNET_CHILDREN[:-1],
    "all": (),
}


class ResNetClassifier(nn.Module):
    """A torchvision ResNet with its 1000-class layer replaced by dropout and one logit.

    Input ``(B, 3, H, W)``, ImageNet-normalized; output logits ``(B,)``.

    Args:
        config: Architecture and transfer-learning regime.
        load_pretrained: Load the ImageNet weights when ``config.pretrained``. False when
            the weights will be overwritten anyway (loading a trained checkpoint), so
            evaluation never needs the download.
    """

    def __init__(self, config: ResNetConfig, *, load_pretrained: bool = True) -> None:
        super().__init__()
        use_weights = config.pretrained and load_pretrained
        weights = _PRETRAINED_WEIGHTS[config.arch] if use_weights else None
        backbone = torchvision.models.resnet18(weights=weights)
        features = backbone.fc.in_features
        del backbone.fc  # the 1000-class ImageNet layer; replaced by self.head
        self.backbone = backbone
        self.head = nn.Sequential(nn.Dropout(config.dropout), nn.Linear(features, 1))
        self.frozen_children = _FROZEN_CHILDREN[config.trainable]
        for name in self.frozen_children:
            for parameter in getattr(self.backbone, name).parameters():
                parameter.requires_grad_(False)
        self.train()

    def train(self, mode: bool = True) -> Self:
        """Set training mode, but keep the frozen layers (and their BatchNorm) in eval mode."""
        super().train(mode)
        for name in getattr(self, "frozen_children", ()):
            getattr(self.backbone, name).train(False)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Logits ``(B,)`` for images ``(B, 3, H, W)``."""
        b = self.backbone
        x = b.maxpool(b.relu(b.bn1(b.conv1(x))))
        x = b.layer4(b.layer3(b.layer2(b.layer1(x))))
        features = torch.flatten(b.avgpool(x), 1)  # global average pooling: (B, 512)
        logits: torch.Tensor = self.head(features)
        return logits.squeeze(1)


def parse_network_config(raw: Any) -> NetworkConfig:
    """Validate a network config mapping (e.g. from YAML or a checkpoint) by its ``kind``."""
    return _NETWORK_ADAPTER.validate_python(raw)


def build_network(config: NetworkConfig, *, load_pretrained: bool = True) -> nn.Module:
    """Build the network described by ``config``.

    Args:
        config: A network config.
        load_pretrained: For pretrained configs, load the ImageNet weights (False when a
            trained checkpoint is loaded next).
    """
    if isinstance(config, ResNetConfig):
        return ResNetClassifier(config, load_pretrained=load_pretrained)
    return SmallCNN(config)


def count_parameters(model: nn.Module, *, trainable_only: bool = True) -> int:
    """Number of parameters (only those that are trained, by default)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def load_network_config(path: Path | str) -> NetworkConfig:
    """Load and validate a network config YAML file (any ``kind``)."""
    config_path = Path(path)
    with config_path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"Config file must contain a mapping at the top level: {config_path}")
    return parse_network_config(raw)
