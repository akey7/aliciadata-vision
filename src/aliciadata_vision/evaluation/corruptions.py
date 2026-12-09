"""Test-time corruptions of the synthetic test images (stage F2, robustness).

Trained models are scored, without retraining, on the synthetic test images corrupted at
several severities (CLAUDE.md, section 7). The corruptions here are **test-time** only and
are kept apart from the training-time degradation of stage F1
(:mod:`aliciadata_vision.training.degradation`): this module shares no code with it, and
each corruption declares whether F1 training contains a similar effect (``f1_overlap``),
so robustness to effects a model was trained on is never mistaken for general robustness.

The corruptions work on batches of preprocessed grayscale images ``(B, 1, S, S)`` in
[0, 1] (0 = black ink, 1 = white paper), after the shared resize and padding, on any
device. Kinds:

Geometric (an affine map about the image centre; uncovered area is paper):

- ``rotation``: by ``severity`` degrees, in a random direction per image. Unlike the
  render-time rotation of the molecule's coordinates, this also rotates the atom labels.
- ``zoom_out``: the drawing shrinks by the factor ``severity`` (< 1).
- ``zoom_in``: the drawing grows by ``severity`` (> 1), so its edges may be cut off.
- ``translation``: a shift by ``severity`` times the image side, in a random direction.
- ``hflip`` / ``vflip``: mirror images (a mirrored drawing is still a valid drawing of the
  mirror-image molecule; the text is mirrored too). Their only severity is 1.

Other:

- ``page_wave``: a smooth sinusoidal warp of amplitude ``severity`` times the image side
  (a curved page; F1's perspective warp is a straight-line map).
- ``line_thicken``: ink grows by ``severity`` pixels in every direction (heavier print).
- ``salt_pepper``: a fraction ``severity`` of pixels set to black or white (dust, specks).
- ``gaussian_noise``: additive noise of standard deviation ``severity``.
- ``gaussian_blur``: Gaussian blur of standard deviation ``severity`` pixels.
- ``jpeg``: JPEG coding at quality ``severity`` (Kornia's differentiable codec).
- ``contrast``: grey levels pulled towards mid-grey, ``x -> 0.5 + severity * (x - 0.5)``.
- ``downsample``: reduced to ``1 / severity`` of the resolution and enlarged back.

**Label preservation.** A geometric corruption can move a positive's benzene ring partly
off the canvas. Each positive is kept only if at least one of its benzene rings (polygon,
or box if there is no polygon) stays wholly inside; dropped positives are counted and left
out of that condition's metrics. Negatives always keep their label (cropping cannot create
a benzene ring). ``page_wave`` moves pixels by at most ``severity`` times the side and is
not checked.

Randomness: per-image parameters (rotation direction, translation direction, wave phases)
come from a NumPy generator seeded per condition, and pixel noise from a CPU torch
generator seeded per condition and drawn batch by batch. A config's seed and batch size
therefore fix every corrupted image, on every device.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from kornia.enhance import jpeg_codec_differentiable
from kornia.filters import gaussian_blur2d
from pydantic import BaseModel, ConfigDict, Field, model_validator

from aliciadata_vision.utils.seed import make_rng

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

Kind = Literal[
    "rotation",
    "zoom_out",
    "zoom_in",
    "translation",
    "hflip",
    "vflip",
    "page_wave",
    "line_thicken",
    "salt_pepper",
    "gaussian_noise",
    "gaussian_blur",
    "jpeg",
    "contrast",
    "downsample",
]
GEOMETRIC: frozenset[str] = frozenset(
    {"rotation", "zoom_out", "zoom_in", "translation", "hflip", "vflip"}
)
CLEAN = "clean"

# Allowed severities per kind: (low, high, low inclusive, high inclusive).
_LIMITS: dict[str, tuple[float, float, bool, bool]] = {
    "rotation": (0.0, 180.0, False, True),
    "zoom_out": (0.0, 1.0, False, False),
    "zoom_in": (1.0, 3.0, False, True),
    "translation": (0.0, 0.5, False, False),
    "hflip": (1.0, 1.0, True, True),
    "vflip": (1.0, 1.0, True, True),
    "page_wave": (0.0, 0.1, False, True),
    "line_thicken": (1.0, 10.0, True, True),
    "salt_pepper": (0.0, 0.5, False, True),
    "gaussian_noise": (0.0, 1.0, False, True),
    "gaussian_blur": (0.0, 10.0, False, True),
    "jpeg": (1.0, 100.0, True, True),
    "contrast": (0.0, 1.0, False, False),
    "downsample": (1.0, 16.0, False, True),
}


class CorruptionSpec(BaseModel):
    """One corruption and its severities.

    Attributes:
        kind: The corruption (see the module docstring for each severity's meaning).
        severities: The severities to test, mildest first, in the kind's units.
        f1_overlap: True if the stage F1 training degradation contains a similar effect
            (then the F1 model was trained on it, and it is not a test of unseen shift).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Kind
    severities: tuple[float, ...] = Field(min_length=1)
    f1_overlap: bool

    @model_validator(mode="after")
    def _check_severities(self) -> CorruptionSpec:
        if len(set(self.severities)) != len(self.severities):
            raise ValueError(f"{self.kind}: severities repeat")
        low, high, low_in, high_in = _LIMITS[self.kind]
        for s in self.severities:
            above = s >= low if low_in else s > low
            below = s <= high if high_in else s < high
            if not (above and below):
                raise ValueError(f"{self.kind}: severity {s} outside its range ({low}, {high})")
        if self.kind == "line_thicken" and any(s != int(s) for s in self.severities):
            raise ValueError("line_thicken: severities are whole pixels")
        return self


@dataclass(frozen=True)
class Condition:
    """One test condition: a corruption at one severity, or the clean images (index 0)."""

    index: int
    kind: str
    severity: float
    f1_overlap: bool

    @property
    def label(self) -> str:
        """Short name, e.g. ``rotation@45`` or ``clean``."""
        return CLEAN if self.kind == CLEAN else f"{self.kind}@{self.severity:g}"


def build_conditions(specs: Sequence[CorruptionSpec]) -> list[Condition]:
    """The clean condition, then every corruption at every severity, in config order."""
    conditions = [Condition(0, CLEAN, 0.0, False)]
    for spec in specs:
        for severity in spec.severities:
            conditions.append(
                Condition(len(conditions), spec.kind, float(severity), spec.f1_overlap)
            )
    return conditions


def image_parameters(condition: Condition, n: int, seed: int) -> FloatArray:
    """Two uniform [0, 1) numbers per image, seeded per condition.

    Each kind reads what it needs: ``rotation`` the direction (first < 0.5 or not),
    ``translation`` the direction angle (first * 2 pi), ``page_wave`` the two phases.

    Returns:
        ``(n, 2)``.
    """
    rng = make_rng(seed * 1_000_003 + 7_919 * condition.index)
    return rng.random((n, 2))


def forward_affine(condition: Condition, params: FloatArray) -> FloatArray:
    """The forward map of a geometric corruption, per image, in normalized coordinates.

    Normalized coordinates run from -1 to 1 across the image (``u = 2 p / S - 1`` for a
    pixel coordinate ``p``), x to the right and y down. A point ``u`` moves to
    ``A @ u + b``.

    Returns:
        ``(n, 2, 3)``: ``[A | b]`` per image.

    Raises:
        ValueError: For a non-geometric kind.
    """
    n = len(params)
    a = np.tile(np.eye(2), (n, 1, 1))
    b = np.zeros((n, 2, 1))
    s = condition.severity
    if condition.kind == "rotation":
        sign = np.where(params[:, 0] < 0.5, 1.0, -1.0)
        angle = np.deg2rad(s) * sign
        cos, sin = np.cos(angle), np.sin(angle)
        a = np.stack([np.stack([cos, -sin], axis=1), np.stack([sin, cos], axis=1)], axis=1)
    elif condition.kind in {"zoom_out", "zoom_in"}:
        a = a * s
    elif condition.kind == "translation":
        angle = 2.0 * math.pi * params[:, 0]
        b = (2.0 * s * np.stack([np.cos(angle), np.sin(angle)], axis=1))[:, :, None]
    elif condition.kind == "hflip":
        a[:, 0, 0] = -1.0
    elif condition.kind == "vflip":
        a[:, 1, 1] = -1.0
    else:
        raise ValueError(f"{condition.kind} is not geometric")
    return np.concatenate([a, b], axis=2).astype(np.float64)


def ring_inside(points: FloatArray, forward: FloatArray, size: int) -> bool:
    """True if every point ``(k, 2)`` (pixels) stays on the canvas after ``forward`` (2, 3)."""
    u = 2.0 * np.asarray(points, dtype=np.float64) / size - 1.0
    moved = u @ forward[:, :2].T + forward[:, 2]
    return bool(np.all((moved >= -1.0) & (moved <= 1.0)))


def label_preserved(
    condition: Condition,
    params: FloatArray,
    labels: Sequence[int],
    rings: Sequence[Sequence[FloatArray]],
    size: int,
) -> BoolArray:
    """Which images keep their label under the condition (see the module docstring).

    Args:
        condition: The condition.
        params: Per-image parameters ``(N, 2)``.
        labels: Per-image labels.
        rings: Per image, the benzene rings' points ``(k, 2)`` in preprocessed pixels.
        size: Image side.

    Returns:
        ``(N,)``. A positive without any ring outline cannot be checked and is kept.
    """
    keep = np.ones(len(labels), dtype=bool)
    if condition.kind not in GEOMETRIC:
        return keep
    forward = forward_affine(condition, params)
    for i, (label, image_rings) in enumerate(zip(labels, rings, strict=True)):
        if label == 1 and image_rings:
            keep[i] = any(ring_inside(r, forward[i], size) for r in image_rings)
    return keep


def _warp(images: torch.Tensor, forward: FloatArray) -> torch.Tensor:
    """Apply per-image forward maps; the uncovered area becomes paper."""
    a = forward[:, :, :2]
    b = forward[:, :, 2:]
    inverse = np.linalg.inv(a)
    theta = np.concatenate([inverse, -inverse @ b], axis=2)
    theta_t = torch.as_tensor(theta, dtype=images.dtype, device=images.device)
    grid = F.affine_grid(theta_t, list(images.shape), align_corners=False)
    ink = F.grid_sample(
        1.0 - images, grid, mode="bilinear", padding_mode="zeros", align_corners=False
    )
    return 1.0 - ink


def _wave(images: torch.Tensor, amplitude: float, params: FloatArray) -> torch.Tensor:
    batch = images.shape[0]
    identity = torch.eye(2, 3, dtype=images.dtype, device=images.device).expand(batch, 2, 3)
    grid = F.affine_grid(identity, list(images.shape), align_corners=False)
    gx, gy = grid[..., 0], grid[..., 1]
    phases = torch.as_tensor(2.0 * math.pi * params, dtype=images.dtype, device=images.device)
    shift = 2.0 * amplitude  # normalized units: the side spans 2
    dx = shift * torch.sin(math.pi * (gy + 1.0) + phases[:, 0].view(-1, 1, 1))
    dy = shift * torch.sin(math.pi * (gx + 1.0) + phases[:, 1].view(-1, 1, 1))
    warped = torch.stack((gx + dx, gy + dy), dim=-1)
    ink = F.grid_sample(
        1.0 - images, warped, mode="bilinear", padding_mode="zeros", align_corners=False
    )
    return 1.0 - ink


def corrupt(
    images: torch.Tensor,
    condition: Condition,
    params: FloatArray,
    generator: torch.Generator,
) -> torch.Tensor:
    """Corrupt a batch.

    Args:
        images: ``(B, 1, S, S)`` float32 in [0, 1], on any device.
        condition: The condition (``clean`` returns the images unchanged).
        params: This batch's per-image parameters ``(B, 2)``.
        generator: A CPU generator for pixel noise, advanced by this call.

    Returns:
        ``(B, 1, S, S)`` float32 in [0, 1], on the images' device.
    """
    if images.dim() != 4 or images.shape[1] != 1:
        raise ValueError(f"expected (B, 1, S, S), got {tuple(images.shape)}")
    kind, s = condition.kind, condition.severity
    with torch.no_grad():
        if kind == CLEAN:
            out = images
        elif kind in GEOMETRIC:
            out = _warp(images, forward_affine(condition, params))
        elif kind == "page_wave":
            out = _wave(images, s, params)
        elif kind == "line_thicken":
            radius = int(s)
            ink = F.max_pool2d(1.0 - images, 2 * radius + 1, stride=1, padding=radius)
            out = 1.0 - ink
        elif kind == "salt_pepper":
            u = torch.rand(images.shape, generator=generator).to(images.device)
            out = torch.where(u < s / 2.0, 0.0, torch.where(u < s, 1.0, images))
        elif kind == "gaussian_noise":
            noise = torch.randn(images.shape, generator=generator).to(images.device)
            out = images + s * noise
        elif kind == "gaussian_blur":
            kernel = 2 * math.ceil(3.0 * s) + 1
            sigma = torch.full((images.shape[0], 2), s, dtype=images.dtype, device=images.device)
            out = gaussian_blur2d(images, (kernel, kernel), sigma, border_type="reflect")
        elif kind == "jpeg":
            quality = torch.full((images.shape[0],), s, dtype=images.dtype, device=images.device)
            rgb = images.expand(-1, 3, -1, -1).contiguous()
            out = jpeg_codec_differentiable(rgb, quality).mean(dim=1, keepdim=True)
        elif kind == "contrast":
            out = 0.5 + s * (images - 0.5)
        elif kind == "downsample":
            side = images.shape[-1]
            small = max(1, round(side / s))
            reduced = F.interpolate(images, size=(small, small), mode="area")
            out = F.interpolate(reduced, size=(side, side), mode="bilinear", align_corners=False)
        else:
            raise ValueError(f"unknown corruption {kind!r}")
        return out.clamp(0.0, 1.0)
