"""Tests for the test-time corruptions (stage F2). Small tensors built in the test; CPU."""

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from aliciadata_vision.evaluation.corruptions import (
    CLEAN,
    Condition,
    CorruptionSpec,
    build_conditions,
    corrupt,
    forward_affine,
    image_parameters,
    label_preserved,
    ring_inside,
)

SIZE = 32


def _images(batch: int = 2) -> torch.Tensor:
    """White images with a black square off centre and a thin line."""
    images = torch.ones(batch, 1, SIZE, SIZE)
    images[:, :, 4:12, 6:14] = 0.0
    images[:, :, 20, 4:28] = 0.0
    return images


def _condition(kind: str, severity: float, index: int = 1) -> Condition:
    return Condition(index, kind, severity, False)


def _apply(kind: str, severity: float, images: torch.Tensor | None = None) -> torch.Tensor:
    x = _images() if images is None else images
    c = _condition(kind, severity)
    params = image_parameters(c, len(x), seed=0)
    return corrupt(x, c, params, torch.Generator().manual_seed(0))


# ---------------------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------------------


def test_spec_ranges() -> None:
    CorruptionSpec(kind="rotation", severities=(15, 180), f1_overlap=False)
    for kind, bad in (
        ("rotation", 0),
        ("zoom_out", 1.0),
        ("zoom_in", 1.0),
        ("translation", 0.5),
        ("contrast", 1.0),
        ("jpeg", 0),
        ("hflip", 2),
    ):
        with pytest.raises(ValidationError, match="outside its range"):
            CorruptionSpec(kind=kind, severities=(bad,), f1_overlap=False)
    with pytest.raises(ValidationError, match="whole pixels"):
        CorruptionSpec(kind="line_thicken", severities=(1.5,), f1_overlap=False)
    with pytest.raises(ValidationError, match="repeat"):
        CorruptionSpec(kind="rotation", severities=(15, 15), f1_overlap=False)
    with pytest.raises(ValidationError):
        CorruptionSpec(kind="unknown", severities=(1,), f1_overlap=False)


def test_build_conditions() -> None:
    specs = [
        CorruptionSpec(kind="rotation", severities=(15, 90), f1_overlap=False),
        CorruptionSpec(kind="jpeg", severities=(50,), f1_overlap=True),
    ]
    conditions = build_conditions(specs)
    assert [c.index for c in conditions] == [0, 1, 2, 3]
    assert [c.label for c in conditions] == [CLEAN, "rotation@15", "rotation@90", "jpeg@50"]
    assert [c.f1_overlap for c in conditions] == [False, False, False, True]


def test_image_parameters_are_seeded_per_condition() -> None:
    a = image_parameters(_condition("rotation", 15, 1), 5, seed=0)
    assert a.shape == (5, 2) and ((a >= 0) & (a < 1)).all()
    np.testing.assert_array_equal(a, image_parameters(_condition("rotation", 15, 1), 5, seed=0))
    assert not np.array_equal(a, image_parameters(_condition("rotation", 15, 2), 5, seed=0))
    assert not np.array_equal(a, image_parameters(_condition("rotation", 15, 1), 5, seed=1))


# ---------------------------------------------------------------------------------------
# Geometry and label preservation
# ---------------------------------------------------------------------------------------


def test_forward_affine() -> None:
    params = np.array([[0.1, 0.0], [0.9, 0.0]])  # one direction, then the other
    rotation = forward_affine(_condition("rotation", 90), params)
    np.testing.assert_allclose(rotation[0] @ [1.0, 0.0, 1.0], [0.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(rotation[1] @ [1.0, 0.0, 1.0], [0.0, -1.0], atol=1e-12)
    zoom = forward_affine(_condition("zoom_in", 1.5), params[:1])
    np.testing.assert_allclose(zoom[0], [[1.5, 0, 0], [0, 1.5, 0]])
    shift = forward_affine(_condition("translation", 0.25), np.array([[0.0, 0.0]]))
    np.testing.assert_allclose(shift[0][:, 2], [0.5, 0.0], atol=1e-12)  # a quarter side
    flip = forward_affine(_condition("hflip", 1), params[:1])
    np.testing.assert_allclose(flip[0], [[-1, 0, 0], [0, 1, 0]])
    with pytest.raises(ValueError, match="not geometric"):
        forward_affine(_condition("jpeg", 50), params)


def test_ring_inside_and_label_preserved() -> None:
    corner = np.array([[1.0, 1.0], [8.0, 1.0], [8.0, 8.0], [1.0, 8.0]])
    centre = np.array([[12.0, 12.0], [20.0, 12.0], [20.0, 20.0], [12.0, 20.0]])
    zoom = forward_affine(_condition("zoom_in", 1.5), np.zeros((1, 2)))[0]
    assert not ring_inside(corner, zoom, SIZE)
    assert ring_inside(centre, zoom, SIZE)

    condition = _condition("zoom_in", 1.5)
    params = np.zeros((4, 2))
    rings = [[corner], [corner, centre], [], [corner]]
    keep = label_preserved(condition, params, [1, 1, 1, 0], rings, SIZE)
    # Dropped: only rings off the canvas. Kept: one ring inside; no outline; a negative.
    assert keep.tolist() == [False, True, True, True]
    assert label_preserved(_condition("jpeg", 50), params, [1] * 4, rings, SIZE).all()


# ---------------------------------------------------------------------------------------
# Corruptions
# ---------------------------------------------------------------------------------------

ALL_KINDS = (
    ("rotation", 30),
    ("zoom_out", 0.7),
    ("zoom_in", 1.3),
    ("translation", 0.1),
    ("hflip", 1),
    ("vflip", 1),
    ("page_wave", 0.03),
    ("line_thicken", 2),
    ("salt_pepper", 0.1),
    ("gaussian_noise", 0.1),
    ("gaussian_blur", 1.0),
    ("jpeg", 20),
    ("contrast", 0.5),
    ("downsample", 2),
)


@pytest.mark.parametrize(("kind", "severity"), ALL_KINDS)
def test_every_corruption_keeps_shape_and_range(kind: str, severity: float) -> None:
    out = _apply(kind, severity)
    assert out.shape == (2, 1, SIZE, SIZE) and out.dtype == torch.float32
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0
    assert not torch.equal(out, _images())  # every corruption changes these images


@pytest.mark.parametrize(("kind", "severity"), ALL_KINDS)
def test_corruptions_are_seeded(kind: str, severity: float) -> None:
    torch.testing.assert_close(_apply(kind, severity), _apply(kind, severity))


def test_clean_is_unchanged() -> None:
    torch.testing.assert_close(_apply(CLEAN, 0.0), _images())


def test_flips_and_half_turn_are_exact() -> None:
    x = _images()
    torch.testing.assert_close(_apply("hflip", 1), x.flip(-1), atol=1e-5, rtol=0)
    torch.testing.assert_close(_apply("vflip", 1), x.flip(-2), atol=1e-5, rtol=0)
    torch.testing.assert_close(_apply("rotation", 180), x.flip(-1).flip(-2), atol=1e-5, rtol=0)


def test_uncovered_area_is_paper() -> None:
    shrunk = _apply("zoom_out", 0.5)
    assert torch.all(shrunk[:, :, :4, :] == 1.0) and torch.all(shrunk[:, :, :, -4:] == 1.0)
    white = torch.ones(1, 1, SIZE, SIZE)
    for kind, severity in (("rotation", 45), ("translation", 0.2), ("page_wave", 0.05)):
        torch.testing.assert_close(_apply(kind, severity, white), white)


def test_line_thicken_adds_ink_by_the_radius() -> None:
    x = _images()
    out = _apply("line_thicken", 1)
    assert float((1 - out).sum()) > float((1 - x).sum())
    # The one-pixel line at row 20 is now three pixels thick.
    assert torch.all(out[0, 0, 19:22, 10] == 0.0) and out[0, 0, 22, 10] == 1.0


def test_contrast_and_salt_pepper() -> None:
    out = _apply("contrast", 0.4)
    assert float(out.min()) == pytest.approx(0.3) and float(out.max()) == pytest.approx(0.7)
    grey = torch.full((4, 1, SIZE, SIZE), 0.5)
    speckled = _apply("salt_pepper", 0.2, grey)
    changed = (speckled != 0.5).float().mean().item()
    assert changed == pytest.approx(0.2, abs=0.03)
    assert set(speckled.unique().tolist()) == {0.0, 0.5, 1.0}


def test_smoothing_kinds_keep_a_constant_image() -> None:
    grey = torch.full((1, 1, SIZE, SIZE), 0.6)
    for kind, severity in (("gaussian_blur", 2.0), ("downsample", 4)):
        torch.testing.assert_close(_apply(kind, severity, grey), grey)


def test_corrupt_rejects_other_shapes() -> None:
    with pytest.raises(ValueError, match=r"\(B, 1, S, S\)"):
        corrupt(
            torch.ones(1, 3, 8, 8), _condition("contrast", 0.5), np.zeros((1, 2)), torch.Generator()
        )
