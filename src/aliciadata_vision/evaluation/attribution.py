"""Grad-CAM attribution and ring-localization scores (stage F3).

Do the trained networks call "benzene ring" by looking at the ring? This module computes a
Grad-CAM map for the **benzene logit** of every image, applies the method identically to
renders and photos, and scores the maps where ground truth exists (CLAUDE.md, section 8).

**Grad-CAM** (Selvaraju et al., 2017): the last convolutional block's activations ``A``
(``(K, h, w)``; 512 x 7 x 7 for ResNet-18 at 224 px) are weighted by the spatial mean of the
logit's gradient per channel, summed over channels, and passed through ReLU. The ``h x w``
map is upsampled bilinearly to the input size. It is computed here with a forward hook (a
unit test checks it equals Captum's ``LayerGradCam``). Networks are in evaluation mode, so
each image's map depends only on that image.

**Localization scores** (synthetic test positives only; their ring positions are known
from rendering, ``regions_json``). For a map ``M >= 0`` and the ring mask ``R`` (all rings
of the configured kind, filled polygons, in preprocessed pixels):

- ``pointing_hit``: the map's maximum lies inside ``R`` (pointing game);
- ``ring_mass``: ``sum(M * R) / sum(M)``, the share of the map inside the rings;
- ``ring_area``: the share of the image inside the rings (what ``ring_mass`` would be if
  the map were uniform);
- ``enrichment``: ``ring_mass / ring_area`` (> 1: the map concentrates on the rings);
- ``iou``: intersection over union of ``R`` and the ``|R|`` highest-valued map pixels;
- ``edge_mass``: share of the map in the image's border band (where captions and page
  edges sit); also computed for photos.

A map that is zero everywhere (no positive evidence) gets NaN scores and
``cam_empty = True``. The functions take a plain boolean mask, not RDKit objects, so ring
masks drawn by hand on photos would work unchanged.

**Sanity check** (model-parameter randomization; Adebayo et al., 2018): the maps of the
first seed's trained network are compared with those of the same architecture with random
weights, on a seeded sample of test positives, by Spearman rank correlation of the
``h x w`` maps. Maps that explain the trained model should not resemble a random model's.

**Photos** have no ring positions: their maps are seed-averaged (each seed's map scaled to
a maximum of 1 first, as seeds differ in scale), overlaid on the network's preprocessed
input, and drawn as contact sheets per stage E vote outcome, selected by the same rule.

Writes ``output/attribution/<config name>/`` (see :func:`run`). Usage::

    uv run python -m aliciadata_vision.evaluation.attribution \\
        --config configs/attribution/gradcam_full_degradation.yaml \\
        --photos configs/photos/textbook.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
import torch.nn.functional as F
from matplotlib.figure import Figure
from matplotlib.patches import Polygon
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from torch import nn
from torch.utils.data import DataLoader, Subset

from aliciadata_vision.data.datasets import TEST_SPLIT, PhotoDataset, SyntheticImageDataset
from aliciadata_vision.data.photos import PhotoSetConfig, load_photo_config
from aliciadata_vision.data.preprocess import PreprocessConfig, Preprocessor
from aliciadata_vision.evaluation.evaluate import EvaluationData, load_evaluation_data
from aliciadata_vision.evaluation.majority_vote import (
    OUTCOMES,
    VOTE_SUBDIR,
    sheet_selection,
)
from aliciadata_vision.evaluation.metrics import bootstrap_samples, paired_bootstrap_difference
from aliciadata_vision.models.networks import (
    ResNetClassifier,
    SmallCNN,
    build_network,
    parse_network_config,
)
from aliciadata_vision.training.config import (
    CNNExperimentConfig,
    load_cnn_config,
    resolve_config_path,
)
from aliciadata_vision.training.train import (
    BEST_CHECKPOINT,
    CHECKPOINT_DIR,
    load_checkpoint,
    make_loader,
    seed_dir,
)
from aliciadata_vision.utils.config import load_yaml_config
from aliciadata_vision.utils.device import get_device
from aliciadata_vision.utils.paths import get_data_dir, get_output_dir
from aliciadata_vision.utils.provenance import environment_summary, git_commit
from aliciadata_vision.utils.regions import rasterize
from aliciadata_vision.utils.seed import make_rng, seed_everything

logger = logging.getLogger(__name__)

OUTPUT_SUBDIR = "attribution"
EVALUATION_SUBDIR = "evaluation"
SHEETS_SUBDIR = "contact_sheets"
SCORES = ("pointing_hit", "ring_mass", "enrichment", "iou", "edge_mass")
SHEET_COLUMNS = 8
SHEET_ROWS = 6
CI_LEVEL = 0.95

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]
Score = Literal["pointing_hit", "ring_mass", "enrichment", "iou"]


# ---------------------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------------------


class AttributionComparison(BaseModel):
    """The pre-declared primary comparison of an attribution run.

    The seed-mean ``score`` per test positive of ``experiment`` minus that of
    ``reference``, averaged over images, with a paired bootstrap over molecules.

    Attributes:
        experiment: Experiment config (one of the run's experiments).
        reference: Experiment config to compare with (another of the run's experiments).
        score: The primary localization score.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    experiment: Path
    reference: Path
    score: Score = "ring_mass"


class AttributionConfig(BaseModel):
    """Config of an attribution run (``configs/attribution/*.yaml``).

    Attributes:
        name: Run name; outputs go to ``output/attribution/<name>/``.
        experiments: CNN experiment configs whose best checkpoints are explained. Each
            must be trained, evaluated, and majority-voted (stage E) already.
        method: Attribution method (Grad-CAM on the last convolutional block).
        region_kind: Region kind in ``regions_json`` that scores are computed against.
        edge_band: Width of the border band for ``edge_mass``, as a fraction of the side.
        batch_size: Images per batch.
        sanity_images: Test positives (seeded sample) for the randomization check.
        sheet_sample: Test positives (seeded sample) shown on the synthetic contact sheets,
            and correct photos per outcome on the photo sheets (errors are all shown).
        n_bootstrap: Bootstrap resamples for CIs and the primary comparison.
        primary_comparison: The pre-declared primary comparison, or None (exploratory).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    experiments: tuple[Path, ...] = Field(min_length=1)
    method: Literal["grad_cam"] = "grad_cam"
    region_kind: str = "benzene"
    edge_band: float = Field(default=0.15, gt=0.0, lt=0.5)
    batch_size: int = Field(default=32, ge=1)
    sanity_images: int = Field(default=200, ge=2)
    sheet_sample: int = Field(default=48, ge=0)
    n_bootstrap: int = Field(default=2000, ge=1)
    primary_comparison: AttributionComparison | None = None

    @field_validator("experiments")
    @classmethod
    def _unique(cls, value: tuple[Path, ...]) -> tuple[Path, ...]:
        if len({p.as_posix() for p in value}) != len(value):
            raise ValueError("experiments must be distinct")
        return value

    @model_validator(mode="after")
    def _comparison_in_experiments(self) -> AttributionConfig:
        primary = self.primary_comparison
        if primary is not None:
            listed = {p.as_posix() for p in self.experiments}
            for path in (primary.experiment, primary.reference):
                if path.as_posix() not in listed:
                    raise ValueError(f"{path} is not one of the experiments")
            if primary.experiment.as_posix() == primary.reference.as_posix():
                raise ValueError("experiment and reference must differ")
        return self


def load_attribution_config(path: Path | str) -> AttributionConfig:
    """Load and validate an attribution config YAML file."""
    return load_yaml_config(path, AttributionConfig)


# ---------------------------------------------------------------------------------------
# Grad-CAM
# ---------------------------------------------------------------------------------------


def gradcam_layer(model: nn.Module) -> nn.Module:
    """The layer Grad-CAM explains: the network's last convolutional stage.

    ResNet: ``backbone.layer4`` (512 x 7 x 7 at 224 px). Small CNN: ``features`` (its last
    block, after the final max-pool).

    Raises:
        TypeError: For other networks.
    """
    if isinstance(model, ResNetClassifier):
        layer: nn.Module = model.backbone.layer4
        return layer
    if isinstance(model, SmallCNN):
        return model.features
    raise TypeError(f"no Grad-CAM layer defined for {type(model).__name__}")


@dataclass(frozen=True)
class GradCam:
    """Grad-CAM of one batch (CPU tensors).

    Attributes:
        cam: ``(B, h, w)``, >= 0, at the explained layer's resolution.
        logits: ``(B,)`` benzene logits.
    """

    cam: torch.Tensor
    logits: torch.Tensor

    def upsampled(self, size: int) -> torch.Tensor:
        """The maps resized bilinearly to ``size x size``: ``(B, size, size)``, >= 0."""
        up = F.interpolate(
            self.cam.unsqueeze(1), size=(size, size), mode="bilinear", align_corners=False
        )
        return up.squeeze(1).clamp_min(0.0)


def grad_cam(model: nn.Module, layer: nn.Module, images: torch.Tensor) -> GradCam:
    """Grad-CAM of the benzene logit for a batch.

    Args:
        model: Network in evaluation mode, returning logits ``(B,)``.
        layer: The layer to explain (:func:`gradcam_layer`).
        images: Network input ``(B, C, H, W)`` on the model's device.

    Returns:
        Maps ``(B, h, w)`` and logits ``(B,)``, on the CPU.
    """
    captured: list[torch.Tensor] = []

    def keep(_module: nn.Module, _inputs: Any, output: Any) -> None:
        captured.append(output)

    handle = layer.register_forward_hook(keep)
    try:
        with torch.enable_grad():
            inputs = images.detach().requires_grad_(True)  # also works with frozen weights
            logits = model(inputs)
            activations = captured[-1]
            # Summing the logits is exact per image: in eval mode the images are independent.
            (gradients,) = torch.autograd.grad(logits.sum(), activations)
    finally:
        handle.remove()
    weights = gradients.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * activations).sum(dim=1))
    return GradCam(cam.detach().float().cpu(), logits.detach().float().cpu())


# ---------------------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------------------


def border_mask(size: int, band: float) -> BoolArray:
    """True in the border band of width ``band * size`` (at least 1 pixel) of a square."""
    width = max(1, round(band * size))
    mask = np.zeros((size, size), dtype=bool)
    mask[:width, :] = mask[-width:, :] = True
    mask[:, :width] = mask[:, -width:] = True
    return mask


def edge_mass(cam: FloatArray, border: BoolArray) -> float:
    """Share of the map in the border band (NaN for an empty map)."""
    total = float(cam.sum())
    return float(cam[border].sum()) / total if total > 0 else float("nan")


def localization_scores(cam: FloatArray, mask: BoolArray, border: BoolArray) -> dict[str, Any]:
    """Localization scores of one map against one ring mask.

    Args:
        cam: ``(H, W)`` map, >= 0.
        mask: ``(H, W)`` boolean ring mask (not empty).
        border: ``(H, W)`` boolean border band.

    Returns:
        ``pointing_hit`` (float 1/0, NaN if the map is empty), ``ring_mass``,
        ``ring_area``, ``enrichment``, ``iou``, ``edge_mass``, and ``cam_empty``.

    Raises:
        ValueError: If shapes differ or the mask is empty.
    """
    if cam.shape != mask.shape or cam.shape != border.shape:
        raise ValueError(f"shapes differ: map {cam.shape}, mask {mask.shape}")
    n_ring = int(mask.sum())
    if n_ring == 0:
        raise ValueError("the ring mask is empty")
    ring_area = n_ring / mask.size
    total = float(cam.sum())
    if not total > 0:
        nan = float("nan")
        return {
            "pointing_hit": nan,
            "ring_mass": nan,
            "ring_area": ring_area,
            "enrichment": nan,
            "iou": nan,
            "edge_mass": nan,
            "cam_empty": True,
        }
    flat = cam.ravel()
    peak = int(np.argmax(flat))
    ring_mass = float(cam[mask].sum()) / total
    # The n_ring highest pixels (a stable sort, so ties go to the earlier pixel).
    top = np.zeros(flat.size, dtype=bool)
    top[np.argsort(-flat, kind="stable")[:n_ring]] = True
    inter = int((top & mask.ravel()).sum())
    return {
        "pointing_hit": float(mask.ravel()[peak]),
        "ring_mass": ring_mass,
        "ring_area": ring_area,
        "enrichment": ring_mass / ring_area,
        "iou": inter / (2 * n_ring - inter),
        "edge_mass": edge_mass(cam, border),
        "cam_empty": False,
    }


def spearman(a: FloatArray, b: FloatArray) -> float:
    """Spearman rank correlation of two arrays (average ranks for ties; NaN if constant)."""
    ra = pd.Series(np.ravel(a)).rank().to_numpy(dtype=np.float64)
    rb = pd.Series(np.ravel(b)).rank().to_numpy(dtype=np.float64)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def summarize_scores(scores: pd.DataFrame, group_columns: Sequence[str]) -> pd.DataFrame:
    """Mean of each score (NaNs skipped) and counts per group."""
    rows: list[dict[str, Any]] = []
    for key, group in scores.groupby(list(group_columns), sort=False, dropna=False):
        keys = key if isinstance(key, tuple) else (key,)
        row: dict[str, Any] = dict(zip(group_columns, keys, strict=True))
        row["n"] = len(group)
        row["n_cam_empty"] = int(group["cam_empty"].sum())
        for score in SCORES:
            row[score] = float(group[score].mean())
        row["ring_area"] = float(group["ring_area"].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def seed_mean_scores(scores: pd.DataFrame) -> pd.DataFrame:
    """Per image: the mean of each score over seeds (NaN only if every seed's map is empty).

    ``cam_empty`` is True when every seed's map was empty; ``ring_area`` is the image's own.
    """
    keys = ["experiment", "image_id", "source_id"]
    extra = [c for c in ("aromatic_style",) if c in scores.columns]
    columns = [*SCORES, "ring_area"]
    aggregated = scores.groupby(keys + extra, sort=False, dropna=False)[columns].mean()
    means = aggregated.reset_index()
    means["cam_empty"] = means["ring_mass"].isna()
    return means


def compare_scores(
    experiment: pd.DataFrame,
    reference: pd.DataFrame,
    score: str,
    *,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    """Paired comparison of seed-mean ``score`` on the same images (A = experiment).

    Images where either side is NaN are left out (reported). The bootstrap resamples
    molecules (``source_id``), so the Kekulé and circle images of a molecule move together.
    """
    merged = experiment.merge(
        reference, on=["image_id", "source_id"], suffixes=("_a", "_b"), validate="one_to_one"
    )
    if len(merged) != len(experiment) or len(merged) != len(reference):
        raise ValueError("the two experiments were scored on different images")
    a = merged[f"{score}_a"].to_numpy(dtype=np.float64)
    b = merged[f"{score}_b"].to_numpy(dtype=np.float64)
    keep = ~(np.isnan(a) | np.isnan(b))
    a, b = a[keep], b[keep]
    groups = list(merged.loc[keep, "source_id"])
    samples = bootstrap_samples(groups, n_bootstrap=n_bootstrap, seed=seed)

    def mean_a(rows: npt.NDArray[np.int64]) -> float:
        return float(np.mean(a[rows]))

    def mean_b(rows: npt.NDArray[np.int64]) -> float:
        return float(np.mean(b[rows]))

    result = paired_bootstrap_difference(samples, mean_a, mean_b, CI_LEVEL)
    return {
        "score": score,
        "n_images": int(keep.sum()),
        "n_left_out": int((~keep).sum()),
        "n_molecules": len(set(groups)),
        "experiment_mean": float(a.mean()),
        "reference_mean": float(b.mean()),
        "difference": float(a.mean() - b.mean()),
        "difference_ci_low": result["ci_low"],
        "difference_ci_high": result["ci_high"],
        "p_value": result["p_value"],
        "n_bootstrap": n_bootstrap,
    }


# ---------------------------------------------------------------------------------------
# Contact sheets with overlays
# ---------------------------------------------------------------------------------------


@dataclass
class Overlay:
    """One tile of an overlay contact sheet.

    Attributes:
        image: The network's preprocessed grayscale input, uint8 ``(S, S)``.
        cam: Map ``(S, S)`` scaled to [0, 1].
        caption: Text under the tile.
        outlines: Polygons to outline (e.g. ring regions), in pixels.
    """

    image: npt.NDArray[np.uint8]
    cam: FloatArray
    caption: str
    outlines: list[list[tuple[float, float]]] = field(default_factory=list)


def scale_to_unit(cam: FloatArray) -> FloatArray:
    """Divide a map by its maximum (an all-zero map stays zero)."""
    peak = float(cam.max()) if cam.size else 0.0
    return cam / peak if peak > 0 else np.zeros_like(cam)


def write_overlay_sheets(
    tiles: Sequence[Overlay],
    out_dir: Path,
    *,
    prefix: str,
    header: str,
) -> list[Path]:
    """Write tiles as PNG grids (``SHEET_ROWS`` x ``SHEET_COLUMNS`` per page).

    Each tile is the preprocessed input in gray (fixed 0-255 range) with the map on top
    (``jet``, 40% opaque) and outlines in cyan.

    Returns:
        The written files, ``<prefix>_<page>.png`` (none for no tiles).
    """
    per_page = SHEET_ROWS * SHEET_COLUMNS
    n_pages = math.ceil(len(tiles) / per_page)
    written: list[Path] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for page in range(n_pages):
        chunk = tiles[page * per_page : (page + 1) * per_page]
        n_rows = math.ceil(len(chunk) / SHEET_COLUMNS)
        figure = Figure(figsize=(2.0 * SHEET_COLUMNS, 2.3 * n_rows + 1.0), dpi=100)
        figure.suptitle(f"{header}\npage {page + 1} of {n_pages}", fontsize=9)
        axes = figure.subplots(n_rows, SHEET_COLUMNS, squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for ax, tile in zip(axes.flat, chunk, strict=False):
            ax.imshow(tile.image, cmap="gray", vmin=0, vmax=255)
            ax.imshow(tile.cam, cmap="jet", alpha=0.4, vmin=0.0, vmax=1.0)
            for outline in tile.outlines:
                ax.add_patch(Polygon(outline, closed=True, fill=False, ec="cyan", lw=0.8))
            ax.set_title(tile.caption, fontsize=6)
        figure.tight_layout(rect=(0.0, 0.0, 1.0, 1.0 - 0.6 / figure.get_figheight()))
        path = out_dir / f"{prefix}_{page + 1:02d}.png"
        figure.savefig(path)
        written.append(path)
    return written


def _short(image_id: str) -> str:
    name = Path(image_id).name
    return name if len(name) <= 22 else name[:10] + "..." + name[-9:]


def _prepared(preprocessor: Preprocessor, path: Path) -> npt.NDArray[np.uint8]:
    image, _ = preprocessor.prepare(path)
    return np.asarray(image, dtype=np.uint8).copy()


# ---------------------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------------------


@dataclass
class Experiment:
    """One experiment's loaded best checkpoints."""

    config: CNNExperimentConfig
    networks: dict[int, nn.Module]
    network_config: dict[str, Any]
    preprocess_config: PreprocessConfig


def load_experiment(
    config: CNNExperimentConfig, data: EvaluationData, output_dir: Path, device: torch.device
) -> Experiment:
    """Load each seed's best checkpoint, in evaluation mode, on ``device``.

    Raises:
        FileNotFoundError: If a checkpoint is missing.
        ValueError: If checkpoints belong elsewhere, used other image metadata, or the
            seeds' preprocessing differs.
    """
    networks: dict[int, nn.Module] = {}
    preprocess: set[str] = set()
    network_config: dict[str, Any] = {}
    for seed in config.seeds:
        path = seed_dir(output_dir, config.name, seed) / CHECKPOINT_DIR / BEST_CHECKPOINT
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found; train {config.name} first")
        checkpoint = load_checkpoint(path)
        if checkpoint.get("experiment") != config.name or checkpoint.get("seed") != seed:
            raise ValueError(f"{path} belongs to another experiment or seed")
        if checkpoint.get("metadata_sha256") != data.metadata_sha256:
            raise ValueError(f"the image metadata changed since {path} was trained")
        network_config = checkpoint["network_config"]
        network = build_network(parse_network_config(network_config), load_pretrained=False)
        network.load_state_dict(checkpoint["model_state"])
        networks[seed] = network.to(device).eval()
        preprocess.add(json.dumps(checkpoint["preprocess_config"], sort_keys=True))
    if len(preprocess) != 1:
        raise ValueError(f"the seeds of {config.name} used different preprocessing")
    preprocess_config = PreprocessConfig.model_validate(json.loads(preprocess.pop()))
    return Experiment(config, networks, network_config, preprocess_config)


def _batches(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, int]],
    device: torch.device,
) -> Iterator[GradCam]:
    layer = gradcam_layer(model)
    for images, _ in loader:
        yield grad_cam(model, layer, images.to(device, non_blocking=True))


def _ring_masks(
    dataset: SyntheticImageDataset, indices: Sequence[int], kind: str
) -> list[BoolArray]:
    size = dataset.preprocessor.config.image_size
    return [rasterize(dataset.regions(i), (size, size), kinds=[kind]) for i in indices]


def score_test_positives(
    experiment: Experiment,
    dataset: SyntheticImageDataset,
    indices: Sequence[int],
    masks: Sequence[BoolArray],
    *,
    border: BoolArray,
    batch_size: int,
    device: torch.device,
) -> pd.DataFrame:
    """Localization scores of every seed on the given test positives."""
    loader = make_loader(
        Subset(dataset, list(indices)),
        batch_size=batch_size,
        shuffle=False,
        seed=0,
        num_workers=experiment.config.training.num_workers,
        device=device,
    )
    size = dataset.preprocessor.config.image_size
    meta = dataset.metadata.iloc[list(indices)].reset_index(drop=True)
    rows: list[dict[str, Any]] = []
    for seed, network in experiment.networks.items():
        position = 0
        for batch in _batches(network, loader, device):
            cams = batch.upsampled(size).numpy().astype(np.float64)
            for k in range(len(cams)):
                record = meta.iloc[position]
                row: dict[str, Any] = {
                    "experiment": experiment.config.name,
                    "seed": seed,
                    "image_id": record["image_id"],
                    "source_id": record["source_id"],
                    "logit": float(batch.logits[k]),
                    "predicted": int(batch.logits[k] >= 0),
                }
                if "aromatic_style" in meta.columns:
                    row["aromatic_style"] = record["aromatic_style"]
                row.update(localization_scores(cams[k], masks[position], border))
                rows.append(row)
                position += 1
        logger.info("  %s seed %d: %d test positives", experiment.config.name, seed, position)
    return pd.DataFrame(rows)


def sanity_check(
    experiment: Experiment,
    dataset: SyntheticImageDataset,
    indices: Sequence[int],
    masks: Sequence[BoolArray],
    *,
    border: BoolArray,
    batch_size: int,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    """Model-parameter randomization test on the first seed.

    Returns:
        Mean and median Spearman correlation between trained and randomized maps, and the
        mean ``ring_mass`` of each (the random network's is a chance reference).
    """
    first = experiment.config.seeds[0]
    trained = experiment.networks[first]
    torch.manual_seed(seed)
    random_network = build_network(
        parse_network_config(experiment.network_config), load_pretrained=False
    )
    random_network = random_network.to(device).eval()
    loader = make_loader(
        Subset(dataset, list(indices)),
        batch_size=batch_size,
        shuffle=False,
        seed=0,
        num_workers=0,
        device=device,
    )
    correlations: list[float] = []
    masses: dict[str, list[float]] = {"trained": [], "random": []}
    position = 0
    size = dataset.preprocessor.config.image_size
    for images, _ in loader:
        images = images.to(device)
        a = grad_cam(trained, gradcam_layer(trained), images)
        b = grad_cam(random_network, gradcam_layer(random_network), images)
        up_a, up_b = a.upsampled(size).numpy(), b.upsampled(size).numpy()
        for k in range(len(images)):
            correlations.append(spearman(a.cam[k].numpy(), b.cam[k].numpy()))
            for name, up in (("trained", up_a), ("random", up_b)):
                scores = localization_scores(up[k].astype(np.float64), masks[position], border)
                masses[name].append(scores["ring_mass"])
            position += 1
    values = np.asarray(correlations, dtype=np.float64)
    finite = values[~np.isnan(values)]
    ring_mass = {name: np.asarray(m, dtype=np.float64) for name, m in masses.items()}
    # An empty map (all-zero after the ReLU) has no ring_mass; a randomized network can give
    # empty maps on every image, so the mean is NaN then (counted, without a warning).
    return {
        "experiment": experiment.config.name,
        "seed": first,
        "randomization": "all weights re-initialized (independent, not cascading)",
        "n_images": len(values),
        "n_undefined": int(np.isnan(values).sum()),
        "spearman_mean": float(finite.mean()) if finite.size else float("nan"),
        "spearman_median": float(np.median(finite)) if finite.size else float("nan"),
        **{f"ring_mass_{name}": _finite_mean(m) for name, m in ring_mass.items()},
        **{f"n_cam_empty_{name}": int(np.isnan(m).sum()) for name, m in ring_mass.items()},
    }


def _finite_mean(values: FloatArray) -> float:
    """Mean of the non-NaN values; NaN if there are none."""
    finite = values[~np.isnan(values)]
    return float(finite.mean()) if finite.size else float("nan")


def photo_maps(
    experiment: Experiment,
    photos: pd.DataFrame,
    preprocessor: Preprocessor,
    *,
    border: BoolArray,
    batch_size: int,
    device: torch.device,
) -> tuple[pd.DataFrame, npt.NDArray[np.float32]]:
    """Seed-averaged Grad-CAM of every photo.

    Returns:
        A table (``image_id``, seed-mean ``edge_mass``, peak position) and the maps
        ``(N, S, S)``, each seed's map scaled to a maximum of 1 before averaging.
    """
    size = preprocessor.config.image_size
    loader = make_loader(
        PhotoDataset(photos, preprocessor),
        batch_size=batch_size,
        shuffle=False,
        seed=0,
        num_workers=experiment.config.training.num_workers,
        device=device,
    )
    total = np.zeros((len(photos), size, size), dtype=np.float32)
    for network in experiment.networks.values():
        position = 0
        for batch in _batches(network, loader, device):
            for cam in batch.upsampled(size).numpy():
                total[position] += scale_to_unit(cam.astype(np.float64)).astype(np.float32)
                position += 1
    mean = (total / len(experiment.networks)).astype(np.float32)
    rows = []
    for k, image_id in enumerate(photos["image_id"]):
        cam = mean[k].astype(np.float64)
        peak_y, peak_x = np.unravel_index(int(np.argmax(cam)), cam.shape)
        rows.append(
            {
                "experiment": experiment.config.name,
                "image_id": image_id,
                "edge_mass": edge_mass(cam, border),
                "peak_x": int(peak_x),
                "peak_y": int(peak_y),
                "cam_empty": not float(cam.sum()) > 0,
            }
        )
    return pd.DataFrame(rows), mean


def _experiment_sheets(
    experiment: Experiment,
    *,
    dataset: SyntheticImageDataset,
    sample: Sequence[int],
    photos: pd.DataFrame,
    photo_cams: npt.NDArray[np.float32],
    votes: pd.DataFrame,
    seed_mean: pd.DataFrame,
    config: AttributionConfig,
    sources: Sequence[str],
    out_dir: Path,
    device: torch.device,
) -> list[Path]:
    name = experiment.config.name
    size = dataset.preprocessor.config.image_size
    written: list[Path] = []
    # Synthetic: the seeded sample of test positives, with the rings outlined.
    if sample:
        loader = make_loader(
            Subset(dataset, list(sample)),
            batch_size=config.batch_size,
            shuffle=False,
            seed=0,
            num_workers=0,
            device=device,
        )
        total = np.zeros((len(sample), size, size), dtype=np.float64)
        for network in experiment.networks.values():
            position = 0
            for batch in _batches(network, loader, device):
                for cam in batch.upsampled(size).numpy():
                    total[position] += scale_to_unit(cam.astype(np.float64))
                    position += 1
        by_id = seed_mean.set_index("image_id")
        tiles = []
        for k, index in enumerate(sample):
            record = dataset.metadata.iloc[index]
            regions = [
                r for r in dataset.regions(index) if r.kind == config.region_kind and r.polygon
            ]
            mass = by_id.loc[record["image_id"], "ring_mass"]
            style = record.get("aromatic_style", "")
            path = dataset.folder / str(record["file_path"])
            tiles.append(
                Overlay(
                    image=_prepared(dataset.preprocessor, path),
                    cam=scale_to_unit(total[k] / len(experiment.networks)),
                    caption=f"{_short(str(record['image_id']))}\n{style} ring mass {mass:.2f}",
                    outlines=[list(r.polygon or ()) for r in regions],
                )
            )
        header = (
            f"{name}: Grad-CAM (seed mean) on {len(sample)} random synthetic test positives; "
            f"{config.region_kind} rings outlined"
        )
        written += write_overlay_sheets(
            tiles, out_dir / name, prefix="test_positives", header=header
        )
    # Photos: per stage E vote outcome, selected by the stage E rule.
    preprocessor = Preprocessor(experiment.preprocess_config)
    photo_row = {image_id: k for k, image_id in enumerate(photos["image_id"])}
    for outcome in OUTCOMES:
        selection = sheet_selection(
            votes, outcome, sample_correct=config.sheet_sample, seed=experiment.config.seeds[0]
        )
        n_total = int((votes["outcome"] == outcome).sum())
        tiles = []
        for _, row in selection.iterrows():
            k = photo_row[str(row["image_id"])]
            tiles.append(
                Overlay(
                    image=_prepared(preprocessor, Path(str(photos.iloc[k]["file_path"]))),
                    cam=scale_to_unit(photo_cams[k].astype(np.float64)),
                    caption=(
                        f"{_short(str(row['image_id']))}\nvotes {row['votes']}/{row['n_seeds']}"
                        f"  p={row['ensemble_probability']:.2f}"
                    ),
                )
            )
        shown = f"all {n_total}" if len(selection) == n_total else f"{len(selection)} of {n_total}"
        header = f"{name}: Grad-CAM (seed mean) on photos, {outcome}, {shown}"
        if sources:
            header += "\nSources: " + "; ".join(sources)
        written += write_overlay_sheets(
            tiles, out_dir / name, prefix=f"photos_{outcome}", header=header
        )
    return written


def _votes(output_dir: Path, experiment: str, photos: pd.DataFrame) -> pd.DataFrame:
    path = output_dir / EVALUATION_SUBDIR / experiment / VOTE_SUBDIR / "votes_photos.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Run the majority vote first (stage E): uv run python -m "
            "aliciadata_vision.evaluation.majority_vote --experiment <config> --photos <config>"
        )
    votes = pd.read_csv(path)
    if sorted(votes["image_id"].astype(str)) != sorted(photos["image_id"].astype(str)):
        raise ValueError(f"{path} does not match the current photos; re-run the vote")
    merged = votes.merge(photos[["image_id", "label"]], on="image_id", suffixes=("", "_folder"))
    if not (merged["label"] == merged["label_folder"]).all():
        raise ValueError(f"{path} has labels that differ from the class folders; re-run the vote")
    return votes


def run(
    config: AttributionConfig,
    photo_config: PhotoSetConfig,
    *,
    data_dir: Path,
    output_dir: Path,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Explain each experiment's best checkpoints and write ``output/attribution/<name>/``.

    Files:

    - ``scores_test.csv``: per seed and synthetic test positive, the localization scores;
    - ``summary.csv``: mean scores per experiment and seed (and ``seed_mean``), overall and
      per ``aromatic_style`` and per correct/incorrect prediction;
    - ``scores_photos.csv``: per experiment and photo, seed-mean ``edge_mass`` and peak;
    - ``summary_photos.csv``: photo ``edge_mass`` per experiment and vote outcome;
    - ``sanity.csv``: the randomization check per experiment;
    - ``primary.json``: the pre-declared comparison, if any;
    - ``summary.json``: settings, image counts, provenance;
    - ``contact_sheets/<experiment>/``: ``test_positives_*.png`` and
      ``photos_<outcome>_*.png``.

    Raises:
        FileExistsError: If outputs exist and ``overwrite`` is False.
        FileNotFoundError: If an experiment is not trained or not majority-voted.
        ValueError: If the experiments use different datasets or preprocessing.
    """
    out_dir = output_dir / OUTPUT_SUBDIR / config.name
    if (out_dir / "summary.json").exists() and not overwrite:
        raise FileExistsError(f"{out_dir} already has results; use --overwrite")
    experiments = [load_cnn_config(resolve_config_path(p)) for p in config.experiments]
    names = [e.name for e in experiments]
    if len(set(names)) != len(names):
        raise ValueError(f"experiment names repeat: {names}")
    datasets = {resolve_config_path(e.data_config).resolve() for e in experiments}
    if len(datasets) != 1:
        raise ValueError("the experiments must use the same data config")
    seed = experiments[0].seeds[0]
    seed_everything(seed)
    device = get_device(experiments[0].training.device)
    data = load_evaluation_data(experiments[0].data_config, photo_config, data_dir)

    loaded = [load_experiment(e, data, output_dir, device) for e in experiments]
    if any(x.preprocess_config != loaded[0].preprocess_config for x in loaded):
        raise ValueError("the experiments were evaluated with different preprocessing")
    preprocessor = Preprocessor(loaded[0].preprocess_config)
    size = preprocessor.config.image_size
    border = border_mask(size, config.edge_band)

    dataset = SyntheticImageDataset(
        data.folder, TEST_SPLIT, preprocessor, allow_test=True, metadata=data.test
    )
    positives = [i for i, label in enumerate(dataset.labels) if label == 1]
    all_masks = _ring_masks(dataset, positives, config.region_kind)
    usable = [(i, m) for i, m in zip(positives, all_masks, strict=True) if m.any()]
    if not usable:
        raise ValueError(f"no test positive has a {config.region_kind!r} region")
    n_no_region = len(positives) - len(usable)
    if n_no_region:
        logger.warning(
            "%d test positives have no %s region; left out", n_no_region, config.region_kind
        )
    indices = [i for i, _ in usable]
    masks = [m for _, m in usable]
    rng = make_rng(seed)
    n_sanity = min(config.sanity_images, len(indices))
    sanity_pick = sorted(int(k) for k in rng.choice(len(indices), size=n_sanity, replace=False))
    n_sheet = min(config.sheet_sample, len(indices))
    sheet_pick = sorted(int(k) for k in rng.choice(len(indices), size=n_sheet, replace=False))

    out_dir.mkdir(parents=True, exist_ok=True)
    score_frames: list[pd.DataFrame] = []
    photo_frames: list[pd.DataFrame] = []
    sanity_rows: list[dict[str, Any]] = []
    sheets: list[Path] = []
    for experiment in loaded:
        name = experiment.config.name
        logger.info("Explaining %s (%d seeds)", name, len(experiment.networks))
        votes = _votes(output_dir, name, data.photos)
        scores = score_test_positives(
            experiment,
            dataset,
            indices,
            masks,
            border=border,
            batch_size=config.batch_size,
            device=device,
        )
        score_frames.append(scores)
        sanity_rows.append(
            sanity_check(
                experiment,
                dataset,
                [indices[k] for k in sanity_pick],
                [masks[k] for k in sanity_pick],
                border=border,
                batch_size=config.batch_size,
                device=device,
                seed=seed + 10_000,
            )
        )
        photo_table, photo_cams = photo_maps(
            experiment,
            data.photos,
            preprocessor,
            border=border,
            batch_size=config.batch_size,
            device=device,
        )
        outcome = votes.set_index("image_id")["outcome"]
        photo_table["label"] = data.photos["label"].to_numpy()
        photo_table["outcome"] = photo_table["image_id"].map(outcome)
        photo_frames.append(photo_table)
        sheets += _experiment_sheets(
            experiment,
            dataset=dataset,
            sample=[indices[k] for k in sheet_pick],
            photos=data.photos,
            photo_cams=photo_cams,
            votes=votes,
            seed_mean=seed_mean_scores(scores),
            config=config,
            sources=photo_config.sources,
            out_dir=out_dir / SHEETS_SUBDIR,
            device=device,
        )

    scores_all = pd.concat(score_frames, ignore_index=True)
    scores_all["correct"] = scores_all["predicted"] == 1  # all are positives
    scores_all.to_csv(out_dir / "scores_test.csv", index=False)
    summary_table = _summary_table(scores_all)
    summary_table.to_csv(out_dir / "summary.csv", index=False)
    photos_all = pd.concat(photo_frames, ignore_index=True)
    photos_all.to_csv(out_dir / "scores_photos.csv", index=False)
    photo_table_summary = photo_summary(photos_all, float(border.mean()))
    photo_table_summary.to_csv(out_dir / "summary_photos.csv", index=False)
    pd.DataFrame(sanity_rows).to_csv(out_dir / "sanity.csv", index=False)

    primary_result: dict[str, Any] | None = None
    primary = config.primary_comparison
    if primary is not None:
        a_name = load_cnn_config(resolve_config_path(primary.experiment)).name
        b_name = load_cnn_config(resolve_config_path(primary.reference)).name
        means = seed_mean_scores(scores_all)
        primary_result = {
            "experiment": a_name,
            "reference": b_name,
            "dataset": "test positives",
            **compare_scores(
                means[means["experiment"] == a_name].drop(columns="experiment"),
                means[means["experiment"] == b_name].drop(columns="experiment"),
                primary.score,
                n_bootstrap=config.n_bootstrap,
                seed=seed + 4000,
            ),
            "note": "pre-declared primary comparison; a single test, not multiplicity-corrected",
        }
        (out_dir / "primary.json").write_text(
            json.dumps(primary_result, indent=2) + "\n", encoding="utf-8"
        )
        logger.info(
            "Primary: %s %s %.4f vs %s %.4f, difference %.4f (95%% CI %.4f-%.4f), p %.4f",
            primary.score,
            a_name,
            primary_result["experiment_mean"],
            b_name,
            primary_result["reference_mean"],
            primary_result["difference"],
            primary_result["difference_ci_low"],
            primary_result["difference_ci_high"],
            primary_result["p_value"],
        )

    summary: dict[str, Any] = {
        "name": config.name,
        "method": config.method,
        "explained": "benzene logit; Grad-CAM on the last convolutional stage, ReLU, bilinear",
        "experiments": names,
        "region_kind": config.region_kind,
        "images": {
            "test_positives": len(indices),
            "test_positives_without_region": n_no_region,
            "sanity_sample": n_sanity,
            "sheet_sample": n_sheet,
            "photos": len(data.photos),
        },
        "photo_set": photo_config.name,
        "photo_sources": list(photo_config.sources),
        "metadata_sha256": data.metadata_sha256,
        "primary_comparison": primary_result,
        "sanity": sanity_rows,
        "photo_edge_mass": photo_table_summary.to_dict(orient="records"),
        "contact_sheets": [str(p.relative_to(out_dir)) for p in sheets],
        "config": config.model_dump(mode="json"),
        "environment": environment_summary(),
        "git_commit": git_commit(),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    logger.info("Wrote %s", out_dir)
    return summary


def photo_summary(photos: pd.DataFrame, band_area: float) -> pd.DataFrame:
    """Seed-mean photo ``edge_mass`` per experiment and stage E vote outcome.

    Args:
        photos: One row per experiment and photo, with ``experiment``, ``outcome``,
            ``edge_mass`` (NaN for an empty map), and ``cam_empty``.
        band_area: Share of the image in the border band (the chance level of ``edge_mass``).

    Returns:
        Columns ``experiment``, ``outcome`` (each of ``OUTCOMES`` present, then ``all``),
        ``n``, ``n_cam_empty``, ``edge_mass_mean``, ``edge_mass_median``, ``band_area``.
        Empty maps are counted and left out of the mean and median.
    """
    rows: list[dict[str, Any]] = []
    for experiment, group in photos.groupby("experiment", sort=False):
        parts = [(o, group[group["outcome"] == o]) for o in OUTCOMES]
        parts.append(("all", group))
        for outcome, part in parts:
            if part.empty:
                continue
            values = part["edge_mass"].to_numpy(dtype=np.float64)
            finite = values[~np.isnan(values)]
            rows.append(
                {
                    "experiment": experiment,
                    "outcome": outcome,
                    "n": len(part),
                    "n_cam_empty": int(part["cam_empty"].astype(bool).sum()),
                    "edge_mass_mean": float(finite.mean()) if finite.size else float("nan"),
                    "edge_mass_median": float(np.median(finite)) if finite.size else np.nan,
                    "band_area": band_area,
                }
            )
    return pd.DataFrame(rows)


def _summary_table(scores: pd.DataFrame) -> pd.DataFrame:
    """Mean scores per experiment and seed, and over the seed means, per slice."""
    frames: list[pd.DataFrame] = []
    slices: list[tuple[str, pd.Series[bool]]] = [("all", scores["image_id"].notna())]
    if "aromatic_style" in scores.columns:
        for style in sorted(scores["aromatic_style"].dropna().astype(str).unique()):
            slices.append((f"style={style}", scores["aromatic_style"].astype(str) == style))
    slices.append(("correct", scores["correct"]))
    slices.append(("incorrect", ~scores["correct"]))
    for slice_name, keep in slices:
        part = scores[keep]
        if part.empty:
            continue
        per_seed = part.assign(model=part["seed"].astype(str))
        frames.append(summarize_scores(per_seed, ["experiment", "model"]).assign(slice=slice_name))
        if slice_name not in {"correct", "incorrect"}:  # those differ per seed
            means = seed_mean_scores(part).assign(model="seed_mean")
            frames.append(summarize_scores(means, ["experiment", "model"]).assign(slice=slice_name))
    table = pd.concat(frames, ignore_index=True)
    return table[["experiment", "model", "slice", "n", "n_cam_empty", *SCORES, "ring_area"]]


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Grad-CAM attribution and localization (F3).")
    parser.add_argument("--config", required=True, type=Path, help="Attribution config YAML.")
    parser.add_argument("--photos", required=True, type=Path, help="Photo-set config YAML.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing outputs.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(
        load_attribution_config(args.config),
        load_photo_config(args.photos),
        data_dir=get_data_dir(),
        output_dir=get_output_dir(),
        overwrite=args.overwrite,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
