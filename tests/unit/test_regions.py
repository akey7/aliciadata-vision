"""Tests for generic image regions (polygons and boxes)."""

import numpy as np
import pytest

from aliciadata_vision.utils.regions import (
    Region,
    clip_box,
    polygon_box,
    rasterize,
    regions_from_json,
    regions_to_json,
    transform_regions,
)

SQUARE = ((10.0, 10.0), (20.0, 10.0), (20.0, 20.0), (10.0, 20.0))


def test_polygon_box_and_margin() -> None:
    assert polygon_box(SQUARE) == (10.0, 10.0, 20.0, 20.0)
    assert polygon_box(SQUARE, margin=2.0) == (8.0, 8.0, 22.0, 22.0)


def test_clip_box_to_image() -> None:
    assert clip_box((-5.0, 3.0, 40.0, 50.0), (32, 32)) == (0.0, 3.0, 32.0, 32.0)


def test_region_validation() -> None:
    with pytest.raises(ValueError, match="box"):
        Region("benzene", (5.0, 0.0, 1.0, 1.0))
    with pytest.raises(ValueError, match="3 vertices"):
        Region("benzene", (0.0, 0.0, 1.0, 1.0), ((0.0, 0.0), (1.0, 1.0)))


def test_json_round_trip() -> None:
    regions = [
        Region("benzene", polygon_box(SQUARE), SQUARE),
        Region("photo_box", (1.0, 2.0, 3.0, 4.0)),
    ]
    size, parsed = regions_from_json(regions_to_json(regions, (64, 48)))
    assert size == (64, 48)
    assert parsed == regions


def test_json_rounds_coordinates() -> None:
    region = Region("benzene", (0.123456, 0.0, 1.0, 1.0))
    _, parsed = regions_from_json(regions_to_json([region], (8, 8)))
    assert parsed[0].box[0] == 0.12


def test_rasterize_polygon_and_box() -> None:
    regions = [Region("a", polygon_box(SQUARE), SQUARE), Region("b", (30.0, 30.0, 39.0, 39.0))]
    mask = rasterize(regions, (50, 40))
    assert mask.shape == (40, 50)
    assert mask.dtype == np.bool_
    assert mask[15, 15] and mask[35, 35]
    assert not mask[0, 0] and not mask[25, 25]


def test_rasterize_filters_kinds() -> None:
    regions = [Region("a", polygon_box(SQUARE), SQUARE), Region("b", (30.0, 30.0, 39.0, 39.0))]
    mask = rasterize(regions, (50, 40), kinds=["b"])
    assert not mask[15, 15]
    assert mask[35, 35]


def test_empty_regions_give_empty_mask() -> None:
    assert not rasterize([], (16, 16)).any()


def test_transform_regions_matches_resize_and_pad() -> None:
    region = Region("a", polygon_box(SQUARE), SQUARE)
    (moved,) = transform_regions([region], scale=0.5, offset=(3.0, 7.0))
    assert moved.box == (8.0, 12.0, 13.0, 17.0)
    assert moved.polygon is not None
    assert moved.polygon[0] == (8.0, 12.0)
    # Same mask as resizing the original mask, up to edge pixels.
    small = rasterize([moved], (32, 32))
    assert small[14, 10] and not small[5, 5]


def test_transform_rejects_bad_scale() -> None:
    with pytest.raises(ValueError, match="scale"):
        transform_regions([], scale=0.0)
