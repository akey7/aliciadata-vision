"""Generic image regions (polygons and boxes) for localization scoring.

A *region* marks part of an image, such as a benzene ring, by a bounding box and, when
known, a polygon. Nothing here depends on RDKit, so the same format and functions work for
synthetic renderings (where the renderer knows each ring's position) and for photographs
(if ring boxes are ever drawn by hand).

Coordinates are in pixels of the image they belong to: origin at the top-left corner, x to
the right, y downward. A box is ``(x0, y0, x1, y1)`` with ``x0 <= x1`` and ``y0 <= y1``.

JSON format (one object per image)::

    {"image_size": [W, H],
     "regions": [{"kind": "benzene", "box": [x0, y0, x1, y1],
                  "polygon": [[x, y], ...] or null}, ...]}
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
from PIL import Image, ImageDraw

Point = tuple[float, float]
Box = tuple[float, float, float, float]
ImageSize = tuple[int, int]  # (width, height)

# Coordinates are rounded to this many decimals in JSON, which keeps files small and output
# byte-stable; 0.01 px is far below anything a localization score can resolve.
_JSON_DECIMALS = 2


@dataclass(frozen=True)
class Region:
    """One annotated image region.

    Attributes:
        kind: What the region is, e.g. ``benzene`` or ``heteroaromatic``.
        box: Bounding box ``(x0, y0, x1, y1)`` in pixels.
        polygon: Polygon vertices in order, or ``None`` if only the box is known.
    """

    kind: str
    box: Box
    polygon: tuple[Point, ...] | None = None

    def __post_init__(self) -> None:
        x0, y0, x1, y1 = self.box
        if x1 < x0 or y1 < y0:
            raise ValueError(f"box must have x0 <= x1 and y0 <= y1, got {self.box}")
        if self.polygon is not None and len(self.polygon) < 3:
            raise ValueError("polygon needs at least 3 vertices")


def polygon_box(polygon: Sequence[Point], margin: float = 0.0) -> Box:
    """Return the bounding box of ``polygon``, grown by ``margin`` pixels on every side."""
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    return (min(xs) - margin, min(ys) - margin, max(xs) + margin, max(ys) + margin)


def clip_box(box: Box, image_size: ImageSize) -> Box:
    """Clip ``box`` to the image ``(0, 0, width, height)``."""
    width, height = image_size
    x0, y0, x1, y1 = box
    return (
        min(max(x0, 0.0), float(width)),
        min(max(y0, 0.0), float(height)),
        min(max(x1, 0.0), float(width)),
        min(max(y1, 0.0), float(height)),
    )


def _round(value: float) -> float:
    return round(float(value), _JSON_DECIMALS)


def regions_to_json(regions: Iterable[Region], image_size: ImageSize) -> str:
    """Serialize regions for one image to a compact JSON string."""
    payload: dict[str, Any] = {
        "image_size": [int(image_size[0]), int(image_size[1])],
        "regions": [
            {
                "kind": region.kind,
                "box": [_round(v) for v in region.box],
                "polygon": (
                    None
                    if region.polygon is None
                    else [[_round(x), _round(y)] for x, y in region.polygon]
                ),
            }
            for region in regions
        ],
    }
    return json.dumps(payload, separators=(",", ":"))


def regions_from_json(text: str) -> tuple[ImageSize, list[Region]]:
    """Parse the output of :func:`regions_to_json`.

    Returns:
        ``(image_size, regions)``.
    """
    payload = json.loads(text)
    width, height = payload["image_size"]
    regions = []
    for item in payload["regions"]:
        polygon = item.get("polygon")
        regions.append(
            Region(
                kind=str(item["kind"]),
                box=(
                    float(item["box"][0]),
                    float(item["box"][1]),
                    float(item["box"][2]),
                    float(item["box"][3]),
                ),
                polygon=(
                    None
                    if polygon is None
                    else tuple((float(x), float(y)) for x, y in polygon)
                ),
            )
        )
    return (int(width), int(height)), regions


def rasterize(
    regions: Iterable[Region],
    image_size: ImageSize,
    kinds: Iterable[str] | None = None,
) -> npt.NDArray[np.bool_]:
    """Rasterize regions into a boolean mask.

    Polygons are filled; regions without a polygon fill their box.

    Args:
        regions: Regions to draw.
        image_size: ``(width, height)`` of the mask.
        kinds: If given, only regions of these kinds are drawn.

    Returns:
        Boolean array of shape ``(H, W)``; True inside any selected region.
    """
    selected = None if kinds is None else set(kinds)
    width, height = image_size
    canvas = Image.new("L", (int(width), int(height)), 0)
    draw = ImageDraw.Draw(canvas)
    for region in regions:
        if selected is not None and region.kind not in selected:
            continue
        if region.polygon is not None:
            draw.polygon([(x, y) for x, y in region.polygon], fill=255, outline=255)
        else:
            draw.rectangle(region.box, fill=255, outline=255)
    mask: npt.NDArray[np.bool_] = np.asarray(canvas) > 0
    return mask


def transform_regions(
    regions: Iterable[Region], *, scale: float, offset: Point = (0.0, 0.0)
) -> list[Region]:
    """Map regions through ``x' = x * scale + offset_x`` (same for y).

    This is the transform of an aspect-preserving resize followed by padding, so regions
    stay aligned with an image after the shared preprocessing step.

    Args:
        regions: Regions in the original image's pixels.
        scale: Resize factor (new size / old size), the same for both axes.
        offset: Padding added to the left and top, in new-image pixels.
    """
    if scale <= 0:
        raise ValueError(f"scale must be positive, got {scale}")
    dx, dy = offset

    def move(point: Point) -> Point:
        return (point[0] * scale + dx, point[1] * scale + dy)

    moved = []
    for region in regions:
        x0, y0 = move((region.box[0], region.box[1]))
        x1, y1 = move((region.box[2], region.box[3]))
        polygon = None if region.polygon is None else tuple(move(p) for p in region.polygon)
        moved.append(Region(kind=region.kind, box=(x0, y0, x1, y1), polygon=polygon))
    return moved
