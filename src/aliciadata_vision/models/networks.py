"""Neural-network classifiers (stage D).

Every network maps a batch of preprocessed images ``(B, C, H, W)`` to one logit per image,
shape ``(B,)``; ``sigmoid(logit)`` is the probability of class 1 (benzene ring).

- :class:`SmallCNN`: the from-scratch CNN baseline (stage D1). Global average pooling
  before the head makes it largely independent of where the ring is in the image.
- Pretrained torchvision backbones are added in stage D2 as further config kinds.

Network configs live in ``configs/model/*.yaml``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from torch import nn

from aliciadata_vision.utils.config import load_yaml_config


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


# Stage D2 turns this into a discriminated union with the torchvision backbones.
NetworkConfig = SmallCNNConfig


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


def build_network(config: NetworkConfig) -> nn.Module:
    """Build the network described by ``config`` (randomly initialized)."""
    return SmallCNN(config)


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_network_config(path: Path | str) -> NetworkConfig:
    """Load and validate a network config YAML file."""
    return load_yaml_config(path, SmallCNNConfig)
