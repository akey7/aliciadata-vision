"""Tests for the training-time degradation (stage F1). CPU only, synthetic tensors only."""

from pathlib import Path

import pytest
import torch
from pydantic import ValidationError

from aliciadata_vision.training.degradation import (
    FAMILIES,
    DegradationConfig,
    Degrader,
    DistractorTextConfig,
    PaperConfig,
    build_text_bank,
    derangement,
    gaussian_blur_per_image,
    load_degradation_config,
    random_snippet,
)
from aliciadata_vision.utils.paths import find_project_root
from aliciadata_vision.utils.seed import make_rng

CPU = torch.device("cpu")
SIZE = 32


def _only(family: str, **settings: object) -> DegradationConfig:
    """A config with every family off except ``family`` (p = 1 unless given)."""
    raw: dict[str, object] = {"name": "t"}
    for name in FAMILIES:
        raw[name] = {"enabled": name == family}
    raw[family] = {"enabled": True, "p": 1.0, **settings}
    return DegradationConfig.model_validate(raw)


def _degrader(config: DegradationConfig) -> Degrader:
    return Degrader(config, CPU, image_size=SIZE, seed=0)


def _drawing(n: int = 4) -> torch.Tensor:
    """White images with a black square: (n, 1, SIZE, SIZE) in [0, 1]."""
    images = torch.ones(n, 1, SIZE, SIZE)
    images[:, :, 10:22, 10:22] = 0.0
    return images


def test_repository_config_loads() -> None:
    config = load_degradation_config(
        find_project_root() / "configs" / "augment" / "photo_degradation.yaml"
    )
    assert config.name == "photo_degradation_v1"
    assert config.enabled_families() == list(FAMILIES)


def test_config_validation() -> None:
    with pytest.raises(ValidationError, match="below paper_level"):
        PaperConfig(paper_level=(0.5, 1.0), ink_level=(0.0, 0.6))
    with pytest.raises(ValidationError, match="odd"):
        DegradationConfig.model_validate({"name": "t", "blur": {"kernel_size": 6}})
    with pytest.raises(ValidationError, match="low <= high"):
        DegradationConfig.model_validate({"name": "t", "noise": {"std": [0.05, 0.01]}})
    with pytest.raises(ValidationError):
        DegradationConfig.model_validate({"name": "t", "jpeg": {"p": 1.5}})
    with pytest.raises(ValidationError):
        DegradationConfig.model_validate({"name": "t", "unknown_family": {}})


def test_all_families_keep_shape_range_and_reproduce() -> None:
    config = DegradationConfig(name="all")
    images = _drawing(8)
    torch.manual_seed(0)
    first = _degrader(config)(images)
    torch.manual_seed(0)
    second = _degrader(config)(images)
    assert first.shape == images.shape and first.dtype == torch.float32
    assert float(first.min()) >= 0.0 and float(first.max()) <= 1.0
    torch.testing.assert_close(first, second)  # same seed, same degradation (CPU)
    assert not torch.equal(first, images)
    assert torch.equal(images, _drawing(8))  # the input is not modified


def test_no_family_enabled_is_identity() -> None:
    raw: dict[str, object] = {"name": "off", **{name: {"enabled": False} for name in FAMILIES}}
    config = DegradationConfig.model_validate(raw)
    assert config.enabled_families() == []
    images = _drawing()
    torch.testing.assert_close(_degrader(config)(images), images)


# Settings strong enough that every image surely changes (the defaults' ranges reach 0).
STRONG: dict[str, dict[str, object]] = {
    "perspective": {"distortion": 0.5},
    "shadow": {"intensity": (-0.5, -0.5), "quantity": (0.5, 0.5)},
    "blur": {"sigma": (1.0, 1.0)},
    "noise": {"std": (0.02, 0.02)},
}


@pytest.mark.parametrize("family", FAMILIES)
def test_each_family_alone_changes_images(family: str) -> None:
    torch.manual_seed(1)
    images = _drawing()
    out = _degrader(_only(family, **STRONG.get(family, {})))(images)
    assert out.shape == images.shape
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0
    assert not torch.allclose(out, images, atol=1e-4), family


@pytest.mark.parametrize("family", FAMILIES)
def test_p_zero_leaves_images_unchanged(family: str) -> None:
    images = _drawing()
    out = _degrader(_only(family, p=0.0))(images)
    torch.testing.assert_close(out, images, atol=1e-6, rtol=0)


def test_perspective_fills_uncovered_area_with_paper() -> None:
    torch.manual_seed(0)
    blank = torch.ones(4, 1, SIZE, SIZE)
    out = _degrader(_only("perspective", distortion=0.5))(blank)
    torch.testing.assert_close(out, blank)  # no black border from the warp


def test_paper_maps_ink_and_paper_into_their_ranges() -> None:
    torch.manual_seed(0)
    settings = {"paper_level": (0.7, 0.8), "ink_level": (0.1, 0.2), "texture_amplitude": (0, 0)}
    out = _degrader(_only("paper", **settings))(_drawing())
    paper, ink = out[:, :, 0, 0], out[:, :, 15, 15]
    assert bool(((paper >= 0.7) & (paper <= 0.8)).all())
    assert bool(((ink >= 0.1) & (ink <= 0.2)).all())


def test_lighting_only_darkens() -> None:
    torch.manual_seed(0)
    blank = torch.ones(4, 1, SIZE, SIZE)
    out = _degrader(_only("lighting", gradient=(0.3, 0.3)))(blank)
    assert float(out.max()) <= 1.0
    assert float(out.amin(dim=(1, 2, 3)).max()) == pytest.approx(0.7, abs=1e-5)


def test_bleed_through_uses_another_image_only() -> None:
    # One white and one black image: each one's donor is the other.
    images = torch.stack([torch.ones(1, SIZE, SIZE), torch.zeros(1, SIZE, SIZE)])
    torch.manual_seed(0)
    out = _degrader(_only("bleed_through", strength=(0.2, 0.2)))(images)
    torch.testing.assert_close(out[0], torch.full((1, SIZE, SIZE), 0.8))  # black donor
    torch.testing.assert_close(out[1], images[1])  # white donor adds no ink
    single = torch.ones(1, 1, SIZE, SIZE)
    torch.testing.assert_close(_degrader(_only("bleed_through"))(single), single)


def test_derangement_has_no_fixed_points() -> None:
    torch.manual_seed(0)
    for n in (2, 3, 7, 64):
        for _ in range(20):
            donor = derangement(n, CPU)
            assert sorted(donor.tolist()) == list(range(n))
            assert bool((donor != torch.arange(n)).all())
    with pytest.raises(ValueError, match="at least two"):
        derangement(1, CPU)


def test_distractor_text_stays_in_the_edge_bands() -> None:
    torch.manual_seed(0)
    blank = torch.ones(16, 1, SIZE, SIZE)
    config = _only("distractor_text", font_px=(5, 6), edge_band=0.25)
    out = _degrader(config)(blank)
    changed_rows = (out < 1.0).any(dim=3).squeeze(1)  # (B, H)
    assert bool(changed_rows.any())
    band = int(0.25 * SIZE)
    middle = changed_rows[:, band : SIZE - band]
    assert not bool(middle.any())


def test_text_bank_is_seeded_and_fits() -> None:
    config = DistractorTextConfig(n_snippets=10, font_px=(7, 9))
    first = build_text_bank(config, [], seed=3, max_width=20)
    second = build_text_bank(config, [], seed=3, max_width=20)
    assert len(first) == 10
    for a, b in zip(first, second, strict=True):
        torch.testing.assert_close(a, b)
        assert a.shape[0] == 1 and a.shape[2] <= 20
        assert float(a.min()) >= 0.0 and float(a.max()) <= 1.0
    assert any(float(ink.max()) > 0.5 for ink in first)  # some ink was drawn


def test_random_snippet_respects_length() -> None:
    rng = make_rng(0)
    snippets = [random_snippet(rng, 5) for _ in range(200)]
    assert all(0 < len(s) <= 5 for s in snippets)
    assert len(set(snippets)) > 50


def test_text_bank_with_font_file() -> None:
    import matplotlib

    # A TrueType file that ships with matplotlib (a project dependency), not the real fonts.
    font = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
    bank = build_text_bank(DistractorTextConfig(n_snippets=3), [font], seed=0, max_width=64)
    assert len(bank) == 3
    assert all(float(ink.max()) > 0.5 for ink in bank)


def test_gaussian_blur_per_image() -> None:
    constant = torch.full((2, 1, SIZE, SIZE), 0.4)
    torch.testing.assert_close(
        gaussian_blur_per_image(constant, torch.tensor([0.5, 2.0])), constant
    )
    images = _drawing(2)
    out = gaussian_blur_per_image(images, torch.tensor([0.3, 2.0]))
    # The wider kernel spreads the square's ink further: 2 px outside it, only sigma 2 shows.
    edge = (out[:, 0, 16, 8] - images[:, 0, 16, 8]).abs()
    assert float(edge[1]) > float(edge[0])
    torch.testing.assert_close(out.sum(dim=(2, 3)), images.sum(dim=(2, 3)), rtol=0.05, atol=0)


def test_rejects_wrong_shape() -> None:
    with pytest.raises(ValueError, match=r"\(B, 1, H, W\)"):
        _degrader(DegradationConfig(name="t"))(torch.ones(2, 3, SIZE, SIZE))
