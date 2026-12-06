"""Photo-like degradation of training images, applied to whole batches on the device (stage F1).

The textbook photos differ from the clean renders in ways that come from printing and
photography (CLAUDE.md, section 6). This module imitates those effects on the **training**
images only, as an experimental factor; validation, test, and photo images are never
degraded. Each family below can be switched on and off on its own, so its contribution can
be measured later by ablation.

The degradation works on a batch of preprocessed grayscale images ``(B, 1, H, W)`` with
values in [0, 1] (0 = black ink, 1 = white paper), **after** the shared resize and padding,
on the training device (CUDA, MPS, or CPU). It therefore needs the uint8 input path of
:mod:`aliciadata_vision.training.inputs` and the preprocessing's ``contrast: none`` (a
contrast step must come after the degradation, as it does for the photos, which is only
possible when there is none).

Families, in the order they are applied (the order of the physical chain: printed page,
then the page as photographed, then the camera):

1. ``bleed_through``: the mirrored, blurred, faint image of the reverse page showing
   through thin paper. The reverse image is another image of the same batch, chosen by a
   random permutation, so it is unrelated to the label (a donor of the same class would
   tie faint rings to one class: a shortcut).
2. ``distractor_text``: short strings near the top or bottom edge, like captions and figure
   numbers. Drawn once, at start-up, from random letters and digits in the renderer's fonts.
3. ``perspective``: the page not parallel to the sensor (Kornia ``RandomPerspective``). The
   area the warp uncovers is filled with paper, not black.
4. ``paper``: paper and ink are not white and black once photographed: the ink maps to
   ``ink_level``, the paper to ``paper_level``, with a smooth low-frequency texture.
5. ``lighting``: a linear brightness gradient across the page (one-sided room light).
6. ``shadow``: soft, irregular shadows (Kornia ``RandomPlasmaShadow``).
7. ``blur``: defocus and camera shake (Kornia ``RandomGaussianBlur``).
8. ``noise``: sensor noise, Gaussian, with a per-image standard deviation.
9. ``jpeg``: the camera's JPEG coding (Kornia ``RandomJPEG``, a differentiable codec that
   runs on every device).

Halftone screens are not imitated: line art in textbooks is printed in solid ink, and
halftone screens apply to continuous-tone images.

Randomness comes from torch's default generators (Kornia's too), which
:func:`aliciadata_vision.utils.seed.seed_everything` seeds. On CPU a seed reproduces a run;
on CUDA and MPS some kernels are not bitwise deterministic.
"""

from __future__ import annotations

import logging
import string
from collections.abc import Sequence
from pathlib import Path

import kornia.augmentation as K
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from torch import nn

from aliciadata_vision.utils.config import load_yaml_config
from aliciadata_vision.utils.seed import make_rng

logger = logging.getLogger(__name__)

Range = tuple[float, float]

# Application order; also the order of the config's fields.
FAMILIES: tuple[str, ...] = (
    "bleed_through",
    "distractor_text",
    "perspective",
    "paper",
    "lighting",
    "shadow",
    "blur",
    "noise",
    "jpeg",
)


def _check_range(value: Range, low: float, high: float) -> Range:
    if not low <= value[0] <= value[1] <= high:
        raise ValueError(f"range must satisfy {low} <= low <= high <= {high}, got {value}")
    return value


class _Family(BaseModel):
    """Common settings of a degradation family.

    Attributes:
        enabled: Whether the family is used at all.
        p: Probability that an image gets this family's degradation (drawn per image).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = True
    p: float = Field(default=0.5, ge=0.0, le=1.0)


class BleedThroughConfig(_Family):
    """Reverse page showing through.

    Attributes:
        strength: Darkening by the reverse image's ink (0 = invisible, 1 = as dark as ink).
        blur_sigma: Gaussian blur of the reverse image in pixels (light scatters in paper).
    """

    strength: Range = (0.05, 0.2)
    blur_sigma: Range = (1.0, 3.0)

    @field_validator("strength")
    @classmethod
    def _strength(cls, value: Range) -> Range:
        return _check_range(value, 0.0, 1.0)

    @field_validator("blur_sigma")
    @classmethod
    def _sigma(cls, value: Range) -> Range:
        return _check_range(value, 0.1, 10.0)


class DistractorTextConfig(_Family):
    """Caption-like text near the image edges.

    Attributes:
        n_snippets: Number of different strings drawn at start-up.
        font_px: Range of font sizes in output pixels.
        max_chars: Longest string, in characters.
        edge_band: Fraction of the image height, at the top and the bottom, where text is
            placed (where captions and figure numbers sit relative to a diagram).
    """

    n_snippets: int = Field(default=256, ge=1)
    font_px: tuple[int, int] = (7, 12)
    max_chars: int = Field(default=14, ge=1)
    edge_band: float = Field(default=0.15, gt=0.0, le=0.5)

    @field_validator("font_px")
    @classmethod
    def _font_px(cls, value: tuple[int, int]) -> tuple[int, int]:
        if not 4 <= value[0] <= value[1] <= 64:
            raise ValueError(f"font_px must satisfy 4 <= low <= high <= 64, got {value}")
        return value


class PerspectiveConfig(_Family):
    """Perspective warp.

    Attributes:
        distortion: Kornia ``distortion_scale``: how far, as a fraction of the image size,
            each corner may move (0 = none, 1 = very strong).
    """

    distortion: float = Field(default=0.15, ge=0.0, le=1.0)


class PaperConfig(_Family):
    """Paper and ink levels, and paper texture.

    Attributes:
        paper_level: Gray level of the paper after photography (1 = white).
        ink_level: Gray level of the ink (0 = black). Must stay below ``paper_level``.
        texture_amplitude: Standard deviation of the multiplicative texture.
        texture_cells: The texture is random values on a ``cells x cells`` grid,
            interpolated smoothly to the image size.
    """

    paper_level: Range = (0.7, 1.0)
    ink_level: Range = (0.0, 0.3)
    texture_amplitude: Range = (0.0, 0.04)
    texture_cells: int = Field(default=8, ge=2)

    @field_validator("paper_level", "ink_level")
    @classmethod
    def _levels(cls, value: Range) -> Range:
        return _check_range(value, 0.0, 1.0)

    @field_validator("texture_amplitude")
    @classmethod
    def _texture(cls, value: Range) -> Range:
        return _check_range(value, 0.0, 0.5)

    @model_validator(mode="after")
    def _ink_below_paper(self) -> PaperConfig:
        if self.ink_level[1] >= self.paper_level[0]:
            raise ValueError("ink_level must lie entirely below paper_level")
        return self


class LightingConfig(_Family):
    """Linear brightness gradient in a random direction.

    Attributes:
        gradient: Fraction by which the darkest side is darker than the brightest.
    """

    gradient: Range = (0.0, 0.3)

    @field_validator("gradient")
    @classmethod
    def _gradient(cls, value: Range) -> Range:
        return _check_range(value, 0.0, 1.0)


class ShadowConfig(_Family):
    """Kornia ``RandomPlasmaShadow``.

    Attributes:
        intensity: Kornia ``shade_intensity`` (-1 = black shadow, 0 = none).
        quantity: Kornia ``shade_quantity``: share of the image that can be shaded.
        roughness: Kornia ``roughness`` of the fractal map.
    """

    p: float = Field(default=0.2, ge=0.0, le=1.0)
    intensity: Range = (-0.3, 0.0)
    quantity: Range = (0.0, 0.4)
    roughness: Range = (0.1, 0.5)

    @field_validator("intensity")
    @classmethod
    def _intensity(cls, value: Range) -> Range:
        return _check_range(value, -1.0, 0.0)

    @field_validator("quantity", "roughness")
    @classmethod
    def _unit(cls, value: Range) -> Range:
        return _check_range(value, 0.0, 1.0)


class BlurConfig(_Family):
    """Kornia ``RandomGaussianBlur``.

    Attributes:
        sigma: Standard deviation of the Gaussian in pixels.
        kernel_size: Odd kernel side in pixels; at least about 6 sigma.
    """

    sigma: Range = (0.2, 1.2)
    kernel_size: int = Field(default=7, ge=3)

    @field_validator("sigma")
    @classmethod
    def _sigma(cls, value: Range) -> Range:
        return _check_range(value, 0.01, 10.0)

    @field_validator("kernel_size")
    @classmethod
    def _odd(cls, value: int) -> int:
        if value % 2 == 0:
            raise ValueError("kernel_size must be odd")
        return value


class NoiseConfig(_Family):
    """Additive Gaussian sensor noise.

    Attributes:
        std: Range of the per-image standard deviation, in gray levels / 255.
    """

    std: Range = (0.0, 0.03)

    @field_validator("std")
    @classmethod
    def _std(cls, value: Range) -> Range:
        return _check_range(value, 0.0, 0.5)


class JPEGConfig(_Family):
    """Kornia ``RandomJPEG``.

    Attributes:
        quality: Range of the JPEG quality (1-100).
    """

    quality: Range = (50.0, 95.0)

    @field_validator("quality")
    @classmethod
    def _quality(cls, value: Range) -> Range:
        return _check_range(value, 1.0, 100.0)


class DegradationConfig(BaseModel):
    """Training-time degradation (``configs/augment/*.yaml``).

    Attributes:
        name: Name of this set of settings, recorded with each run.
        families: One block per family; see the module docstring for what each imitates.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    bleed_through: BleedThroughConfig = BleedThroughConfig(p=0.2)
    distractor_text: DistractorTextConfig = DistractorTextConfig(p=0.3)
    perspective: PerspectiveConfig = PerspectiveConfig()
    paper: PaperConfig = PaperConfig(p=0.8)
    lighting: LightingConfig = LightingConfig()
    shadow: ShadowConfig = ShadowConfig()
    blur: BlurConfig = BlurConfig()
    noise: NoiseConfig = NoiseConfig()
    jpeg: JPEGConfig = JPEGConfig()

    def enabled_families(self) -> list[str]:
        """Names of the enabled families, in application order."""
        return [name for name in FAMILIES if getattr(self, name).enabled]


def load_degradation_config(path: Path | str) -> DegradationConfig:
    """Load and validate a degradation config YAML file."""
    return load_yaml_config(path, DegradationConfig)


# ---------------------------------------------------------------------------
# Distractor text bank
# ---------------------------------------------------------------------------

_WORD_CHARS = string.ascii_letters
_TEMPLATES = ("fig", "word", "words", "number", "formula")


def random_snippet(rng: np.random.Generator, max_chars: int) -> str:
    """A random caption-like string (figure number, words, digits, or letters+digits)."""
    kind = _TEMPLATES[int(rng.integers(len(_TEMPLATES)))]
    if kind == "fig":
        text = f"Fig. {rng.integers(1, 30)}.{rng.integers(1, 20)}"
    elif kind == "word":
        text = "".join(rng.choice(list(_WORD_CHARS), size=int(rng.integers(3, 11))))
    elif kind == "words":
        words = [
            "".join(rng.choice(list(string.ascii_lowercase), size=int(rng.integers(2, 7))))
            for _ in range(int(rng.integers(2, 4)))
        ]
        text = " ".join(words)
    elif kind == "number":
        text = str(int(rng.integers(1, 1000)))
    else:
        parts = [
            f"{rng.choice(list('CHNOSPF'))}{int(rng.integers(1, 13))}"
            for _ in range(int(rng.integers(1, 4)))
        ]
        text = "".join(parts)
    return text[:max_chars]


def _load_font(
    fonts: Sequence[Path], index: int, size: int
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if not fonts:
        return ImageFont.load_default(size=size)
    return ImageFont.truetype(str(fonts[index % len(fonts)]), size=size)


def build_text_bank(
    config: DistractorTextConfig,
    fonts: Sequence[Path],
    *,
    seed: int,
    max_width: int,
) -> list[torch.Tensor]:
    """Draw ``config.n_snippets`` random strings as ink masks.

    Args:
        config: Text settings.
        fonts: TrueType files to draw with (cycled at random); empty = PIL's default font.
        seed: Seed of the strings, fonts, and sizes.
        max_width: Snippets wider than this many pixels are cut to it.

    Returns:
        Float tensors ``(1, h, w)``, values in [0, 1]: 1 where there is ink.
    """
    rng = make_rng(seed)
    bank: list[torch.Tensor] = []
    for _ in range(config.n_snippets):
        text = random_snippet(rng, config.max_chars)
        size = int(rng.integers(config.font_px[0], config.font_px[1] + 1))
        font = _load_font(fonts, int(rng.integers(max(len(fonts), 1))), size)
        left, top, right, bottom = ImageDraw.Draw(Image.new("L", (1, 1))).textbbox(
            (0, 0), text, font=font
        )
        width, height = max(int(right - left), 1), max(int(bottom - top), 1)
        canvas = Image.new("L", (width, height), 0)
        ImageDraw.Draw(canvas).text((-left, -top), text, fill=255, font=font)
        ink = torch.from_numpy(np.asarray(canvas, dtype=np.float32) / 255.0)
        bank.append(ink[:, :max_width].unsqueeze(0).contiguous())
    return bank


# ---------------------------------------------------------------------------
# The degradation module
# ---------------------------------------------------------------------------


def _uniform(low: float, high: float, n: int, device: torch.device) -> torch.Tensor:
    return low + (high - low) * torch.rand(n, device=device)


def _chosen(p: float, n: int, device: torch.device) -> torch.Tensor:
    return torch.rand(n, device=device) < p


def derangement(n: int, device: torch.device) -> torch.Tensor:
    """A random permutation of ``range(n)`` with no fixed point (``n >= 2``).

    Each image gets another image as its bleed-through donor, never itself: its own
    mirrored ghost would repeat its own ring, a cue tied to the label.
    """
    if n < 2:
        raise ValueError("a derangement needs at least two elements")
    order = torch.randperm(n, device=device)
    donor = torch.empty_like(order)
    donor[order] = order.roll(-1)  # follow a random cycle through all n images
    return donor


def gaussian_blur_per_image(images: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Blur each image with its own Gaussian (separable, reflect padding).

    Args:
        images: ``(B, 1, H, W)``.
        sigma: ``(B,)`` standard deviations in pixels.
    """
    radius = max(1, int(torch.ceil(3 * sigma.max()).item()))
    offsets = torch.arange(-radius, radius + 1, device=images.device, dtype=images.dtype)
    kernels = torch.exp(-0.5 * (offsets[None, :] / sigma[:, None].to(images.dtype)) ** 2)
    kernels = kernels / kernels.sum(dim=1, keepdim=True)  # (B, K)
    b = images.shape[0]
    x = images.reshape(1, b, *images.shape[2:])  # each image is a channel: grouped conv
    x = F.pad(x, (radius, radius, radius, radius), mode="reflect")
    x = F.conv2d(x, kernels.view(b, 1, 1, -1), groups=b)
    x = F.conv2d(x, kernels.view(b, 1, -1, 1), groups=b)
    return x.reshape_as(images)


class Degrader(nn.Module):
    """Applies the enabled degradation families to a batch, in :data:`FAMILIES` order.

    Args:
        config: The degradation settings.
        device: Where batches will be (random parameters are drawn there too).
        fonts: Font files for the distractor text (empty = PIL's default font).
        image_size: Side of the square images, for the text bank.
        seed: Seed of the text bank (the per-batch randomness uses torch's generators).
    """

    def __init__(
        self,
        config: DegradationConfig,
        device: torch.device,
        *,
        fonts: Sequence[Path] = (),
        image_size: int,
        seed: int,
    ) -> None:
        super().__init__()
        self.config = config
        self.device = device
        self.text_bank: list[torch.Tensor] = []
        if config.distractor_text.enabled:
            self.text_bank = [
                ink.to(device)
                for ink in build_text_bank(
                    config.distractor_text, fonts, seed=seed, max_width=image_size
                )
            ]
        self.perspective = K.RandomPerspective(
            distortion_scale=config.perspective.distortion, p=config.perspective.p
        )
        self.shadow = K.RandomPlasmaShadow(
            roughness=config.shadow.roughness,
            shade_intensity=config.shadow.intensity,
            shade_quantity=config.shadow.quantity,
            p=config.shadow.p,
        )
        self.blur = K.RandomGaussianBlur(
            kernel_size=config.blur.kernel_size, sigma=config.blur.sigma, p=config.blur.p
        )
        self.jpeg = K.RandomJPEG(jpeg_quality=config.jpeg.quality, p=config.jpeg.p)
        for augmentation in (self.perspective, self.shadow, self.blur, self.jpeg):
            augmentation.set_rng_device_and_dtype(device, torch.float32)
        logger.info(
            "Degradation %s on %s: %s", config.name, device, ", ".join(config.enabled_families())
        )

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Degrade a batch.

        Args:
            images: ``(B, 1, H, W)`` float32 in [0, 1] (0 = ink, 1 = paper), on ``device``.

        Returns:
            Same shape and range, degraded.
        """
        if images.ndim != 4 or images.shape[1] != 1:
            raise ValueError(f"expected (B, 1, H, W), got {tuple(images.shape)}")
        x = images.float()
        c = self.config
        if c.bleed_through.enabled:
            x = self._bleed_through(x)
        if c.distractor_text.enabled:
            x = self._distractor_text(x)
        if c.perspective.enabled:
            # Warp the ink, not the paper: the uncovered border becomes paper, not black.
            x = 1.0 - self.perspective(1.0 - x)
        if c.paper.enabled:
            x = self._paper(x)
        if c.lighting.enabled:
            x = self._lighting(x)
        if c.shadow.enabled:
            x = self.shadow(x)
        if c.blur.enabled:
            x = self.blur(x)
        if c.noise.enabled:
            x = self._noise(x)
        if c.jpeg.enabled:
            # The codec needs RGB; a gray image coded as RGB decodes to (nearly) equal channels.
            x = self.jpeg(x.expand(-1, 3, -1, -1).contiguous()).mean(dim=1, keepdim=True)
        return x.clamp(0.0, 1.0)

    def _bleed_through(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[0]
        cfg = self.config.bleed_through
        chosen = _chosen(cfg.p, n, x.device)
        if n < 2 or not bool(chosen.any()):
            return x
        donor = x[derangement(n, x.device)].flip(-1)  # reverse page: mirrored
        sigma = _uniform(*cfg.blur_sigma, n, x.device)
        donor_ink = 1.0 - gaussian_blur_per_image(donor, sigma)
        strength = _uniform(*cfg.strength, n, x.device) * chosen
        return x * (1.0 - strength.view(-1, 1, 1, 1) * donor_ink)

    def _distractor_text(self, x: torch.Tensor) -> torch.Tensor:
        cfg = self.config.distractor_text
        n, _, height, width = x.shape
        chosen = _chosen(cfg.p, n, x.device).cpu()
        if not self.text_bank or not bool(chosen.any()):
            return x
        x = x.clone()
        band = max(1, int(cfg.edge_band * height))
        for i in range(n):
            if not bool(chosen[i]):
                continue
            ink = self.text_bank[int(torch.randint(len(self.text_bank), (1,)))]
            h, w = min(ink.shape[1], height), min(ink.shape[2], width)
            # Inside the band at the top (or, mirrored, at the bottom) where it fits.
            row = int(torch.randint(max(0, min(band, height) - h) + 1, (1,)))
            if bool(torch.rand(1) < 0.5):
                row = height - h - row
            col = int(torch.randint(max(1, width - w + 1), (1,)))
            region = x[i, :, row : row + h, col : col + w]
            x[i, :, row : row + h, col : col + w] = torch.minimum(region, 1.0 - ink[:, :h, :w])
        return x

    def _paper(self, x: torch.Tensor) -> torch.Tensor:
        cfg = self.config.paper
        n, _, height, width = x.shape
        chosen = _chosen(cfg.p, n, x.device).view(-1, 1, 1, 1)
        paper = _uniform(*cfg.paper_level, n, x.device).view(-1, 1, 1, 1)
        ink = _uniform(*cfg.ink_level, n, x.device).view(-1, 1, 1, 1)
        amplitude = _uniform(*cfg.texture_amplitude, n, x.device).view(-1, 1, 1, 1)
        cells = torch.randn(n, 1, cfg.texture_cells, cfg.texture_cells, device=x.device)
        texture = F.interpolate(cells, size=(height, width), mode="bicubic", align_corners=False)
        mapped = (ink + (paper - ink) * x) * (1.0 + amplitude * texture)
        return torch.where(chosen, mapped, x)

    def _lighting(self, x: torch.Tensor) -> torch.Tensor:
        cfg = self.config.lighting
        n, _, height, width = x.shape
        chosen = _chosen(cfg.p, n, x.device)
        angle = _uniform(0.0, 2.0 * float(np.pi), n, x.device)
        ys = torch.linspace(-1.0, 1.0, height, device=x.device).view(1, height, 1)
        xs = torch.linspace(-1.0, 1.0, width, device=x.device).view(1, 1, width)
        ramp = torch.cos(angle).view(-1, 1, 1) * xs + torch.sin(angle).view(-1, 1, 1) * ys
        ramp = (ramp - ramp.amin(dim=(1, 2), keepdim=True)) / (
            ramp.amax(dim=(1, 2), keepdim=True) - ramp.amin(dim=(1, 2), keepdim=True) + 1e-8
        )
        gradient = _uniform(*cfg.gradient, n, x.device) * chosen
        return x * (1.0 - gradient.view(-1, 1, 1) * ramp).unsqueeze(1)

    def _noise(self, x: torch.Tensor) -> torch.Tensor:
        cfg = self.config.noise
        n = x.shape[0]
        std = _uniform(*cfg.std, n, x.device) * _chosen(cfg.p, n, x.device)
        return x + std.view(-1, 1, 1, 1) * torch.randn_like(x)
