"""Tests for the blog-post figures. Stand-in renders and stage outputs are written to
tmp_path only; the real data/, output/, and figures_and_tables/ are never touched."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from matplotlib.figure import Figure
from PIL import Image
from pydantic import ValidationError

from aliciadata_vision.data.config import RenderConfig
from aliciadata_vision.data.render_molecules import resolve_fonts
from aliciadata_vision.evaluation.blog_figures import (
    FIGURE_KEYS,
    MANIFEST_FILE,
    NOTATION_TITLES,
    OVERLAP_MARK,
    BlogFiguresConfig,
    baseline_bars,
    confusion_counts,
    confusion_figure,
    default_params,
    degrade_examples,
    gap_figure,
    gradcam_figure,
    learning_curve_figure,
    load_blog_figures_config,
    notation_figure,
    notation_images,
    one_row,
    relation_figure,
    robustness_figure,
    run,
    seed_bars,
    select_examples,
    slug,
)
from aliciadata_vision.utils.paths import find_project_root

EXPERIMENTS = {"exp_a": "A", "exp_b": "B"}


# ---------------------------------------------------------------------------------------
# Stand-in tables
# ---------------------------------------------------------------------------------------


def _metadata(per_cell: int = 3) -> pd.DataFrame:
    rows = []
    k = 0
    for split in ("train", "test"):
        for label in (0, 1):
            for style in ("kekule", "circle"):
                for _ in range(per_cell):
                    rows.append(
                        {
                            "image_id": f"M{k}_r0",
                            "file_path": f"images/M{k}_r0.png",
                            "source_id": f"CHEBI:{k}",
                            "label": label,
                            "split": split,
                            "regions_json": "{}",
                            "aromatic_style": style,
                        }
                    )
                    k += 1
    return pd.DataFrame(rows)


def _baseline_metrics() -> pd.DataFrame:
    rows = []
    for model, test, photos in (("dummy", 0.5, 0.5), ("hog", 0.6, 0.55)):
        for dataset, value in (("test", test), ("photos", photos)):
            rows.append(
                {
                    "model": model,
                    "dataset": dataset,
                    "slice": "all",
                    "balanced_accuracy": value,
                    "balanced_accuracy_ci_low": value - 0.02,
                    "balanced_accuracy_ci_high": value + 0.03,
                }
            )
        rows.append({**rows[-1], "slice": "aromatic_style=circle", "balanced_accuracy": 0.9})
    return pd.DataFrame(rows)


def _seed_summary(test: float = 0.9, photos: float = 0.7) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "dataset": d,
                "slice": s,
                "balanced_accuracy_mean": v,
                "balanced_accuracy_sd": 0.01,
            }
            for d, v in (("test", test), ("photos", photos))
            for s in ("all", "aromatic_style=kekule")
        ]
    )


def _vote_metrics() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"dataset": "test", "tn": 9, "fp": 1, "fn": 2, "tp": 8},
            {"dataset": "photos", "tn": 5, "fp": 3, "fn": 1, "tp": 7},
        ]
    )


def _points() -> pd.DataFrame:
    rows = []
    for regime in ("r1", "r2"):
        for size in (50, 100, 1960):
            for dataset in ("test", "photos"):
                rows.append(
                    {
                        "regime": regime,
                        "molecules_per_class": size,
                        "dataset": dataset,
                        "balanced_accuracy_mean": 0.7,
                        "balanced_accuracy_ci_low": 0.65,
                        "balanced_accuracy_ci_high": 0.75,
                    }
                )
    return pd.DataFrame(rows)


def _gradcam_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    synthetic = pd.DataFrame(
        [
            {
                "experiment": e,
                "model": seed,
                "slice": s,
                "ring_mass": 0.13,
                "pointing_hit": 0.6,
                "edge_mass": 0.3,
                "ring_area": 0.046,
            }
            for e in EXPERIMENTS
            for seed in range(3)
            for s in ("all", "correct")
        ]
    )
    photos = pd.DataFrame(
        [
            {"experiment": e, "outcome": o, "n": 4, "edge_mass_mean": 0.4, "band_area": 0.51}
            for e in EXPERIMENTS
            for o in ("TP", "FP", "FN", "TN", "all")
        ]
    )
    return synthetic, photos


def _curves() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for experiment in (*EXPERIMENTS, "exp_other"):
        conditions = [("clean", 0.0, False), ("blur", 1.0, True), ("blur", 2.0, True)]
        conditions += [("hflip", 1.0, False)]
        for c, (kind, severity, overlap) in enumerate(conditions):
            rows.append(
                {
                    "experiment": experiment,
                    "condition": c,
                    "kind": kind,
                    "severity": severity,
                    "f1_overlap": overlap,
                    "balanced_accuracy_mean": 0.9 - 0.1 * c,
                    "balanced_accuracy_ci_low": 0.85 - 0.1 * c,
                    "balanced_accuracy_ci_high": 0.95 - 0.1 * c,
                }
            )
    return pd.DataFrame(rows)


def _relation() -> tuple[pd.DataFrame, pd.DataFrame]:
    relation = pd.DataFrame(
        {
            "experiment": ["exp_a", "exp_b", "exp_other"],
            "photo_balanced_accuracy": [0.7, 0.85, 0.5],
            "mean_unseen": [0.88, 0.91, 0.78],
        }
    )
    correlation = pd.DataFrame(
        {
            "measure": ["clean", "mean_unseen"],
            "n_experiments": [3, 3],
            "spearman_with_photo": [0.5, 1.0],
        }
    )
    return relation, correlation


# ---------------------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------------------


def _config_dict(**overrides: Any) -> dict[str, Any]:
    config: dict[str, Any] = {
        "name": "t",
        "data_config": "d.yaml",
        "preprocess_config": "p.yaml",
        "degradation_config": "g.yaml",
        "baseline_evaluation": "base",
        "baselines": {"dummy": "Dummy"},
        "cnn_experiments": dict(EXPERIMENTS),
        "vote_experiments": dict(EXPERIMENTS),
        "learning_curve": "lc",
        "learning_curve_regimes": {"r1": "R1", "r2": "R2"},
        "attribution": "att",
        "attribution_experiments": dict(EXPERIMENTS),
        "robustness": "rob",
        "robustness_experiments": dict(EXPERIMENTS),
    }
    config.update(overrides)
    return config


def test_repository_config_loads() -> None:
    config = load_blog_figures_config(find_project_root() / "configs/figures/blog.yaml")
    assert config.out_dir == Path("figures_and_tables")
    assert next(iter(config.learning_curve_regimes)) == "pretrained_full"


def test_config_rejects_empty_mapping_and_unknown_keys() -> None:
    with pytest.raises(ValidationError, match="at least one"):
        BlogFiguresConfig(**_config_dict(baselines={}))
    with pytest.raises(ValidationError):
        BlogFiguresConfig(**_config_dict(colour="red"))


# ---------------------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------------------


def test_select_examples_is_seeded_per_cell_and_training_only() -> None:
    metadata = _metadata()
    a = select_examples(metadata, 2, seed=3)
    b = select_examples(metadata, 2, seed=3)
    pd.testing.assert_frame_equal(a, b)
    assert (a["split"] == "train").all()
    assert a.groupby(["label", "aromatic_style"]).size().eq(2).all()
    # Positive class first, then the negative class.
    assert a["label"].tolist() == [1] * 4 + [0] * 4


def test_select_examples_errors() -> None:
    with pytest.raises(ValueError, match="only 3 training images"):
        select_examples(_metadata(), 4, seed=0)
    with pytest.raises(ValueError, match="aromatic_style"):
        select_examples(_metadata().drop(columns="aromatic_style"), 1, seed=0)


def test_one_row_requires_exactly_one_match() -> None:
    frame = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "y", "x"]})
    assert one_row(frame, "t", a=1, b="y")["b"] == "y"
    with pytest.raises(ValueError, match="found 2"):
        one_row(frame, "t", a=1)
    with pytest.raises(ValueError, match="found 0"):
        one_row(frame, "t", a=3)
    with pytest.raises(ValueError, match="no column"):
        one_row(frame, "t", c=1)


def test_bars_use_ci_for_baselines_and_sd_for_seeds() -> None:
    bars = baseline_bars(_baseline_metrics(), {"hog": "HOG"})
    test = next(b for b in bars if b.dataset == "test")
    assert test.label == "HOG"
    assert (test.value, test.low, test.high) == pytest.approx((0.6, 0.58, 0.63))
    seeds = seed_bars(_seed_summary(photos=0.7), "CNN")
    photos = next(b for b in seeds if b.dataset == "photos")
    assert (photos.value, photos.low, photos.high) == pytest.approx((0.7, 0.69, 0.71))


def test_confusion_counts_reads_the_photo_row() -> None:
    np.testing.assert_array_equal(confusion_counts(_vote_metrics(), "v"), [[5, 3], [1, 7]])


def test_degrade_examples_shapes_and_range() -> None:
    images = np.full((2, 8, 8), 255, dtype=np.uint8)
    images[:, 2:4, 2:4] = 0
    draws = degrade_examples(images, lambda x: x * 0.5, draws=3)
    assert len(draws) == 3
    for draw in draws:
        assert draw.shape == (2, 8, 8)
        assert draw.dtype == np.uint8
        assert draw.max() == 128 and draw.min() == 0


def test_slug() -> None:
    assert slug("ResNet-18 full + degrade") == "resnet_18_full_degrade"


def test_figure_builders_return_figures() -> None:
    bars = baseline_bars(_baseline_metrics(), {"dummy": "D", "hog": "H"}) + seed_bars(
        _seed_summary(), "CNN"
    )
    synthetic, photos = _gradcam_tables()
    relation, correlation = _relation()
    figures = [
        gap_figure(bars),
        confusion_figure({"A": confusion_counts(_vote_metrics(), "v")}),
        learning_curve_figure(_points(), {"r1": "R1", "r2": "R2"}),
        gradcam_figure(synthetic, photos, EXPERIMENTS),
        robustness_figure(_curves(), EXPERIMENTS),
        relation_figure(relation, correlation, EXPERIMENTS),
        relation_figure(relation, None, {}),
    ]
    assert all(isinstance(f, Figure) for f in figures)
    # Two corruption kinds (clean is not a panel) in a 5-column grid.
    assert sum(a.axison for a in figures[4].axes) == 2


def test_robustness_panels_mark_kinds_in_the_training_degradation() -> None:
    figure = robustness_figure(_curves(), EXPERIMENTS)
    titles = [a.get_title() for a in figure.axes if a.axison]
    assert titles == [f"blur{OVERLAP_MARK}", "hflip"]
    assert all("F1" not in t for t in titles)


def test_default_params_use_render_defaults() -> None:
    render = RenderConfig()
    params = default_params(render, "circle")
    assert params.aromatic_style == "circle"
    assert params.rotation_deg == render.defaults.rotation_deg
    assert params.mirror is render.defaults.mirror
    assert params.line_width_fraction == render.defaults.line_width_fraction
    assert params.comic is render.defaults.comic


def test_notation_images_render_benzene_in_both_styles(tmp_path: Path) -> None:
    render = RenderConfig()
    (font,) = resolve_fonts(render, tmp_path)  # RDKit's bundled font
    tiles = notation_images(render, font.path, "c1ccccc1")
    assert [title for _, title in tiles] == list(NOTATION_TITLES.values())
    kekule, circle = (image for image, _ in tiles)
    for image in (kekule, circle):
        assert image.shape == (render.image_size, render.image_size)
        assert image.dtype == np.uint8
        assert image.min() < 128 < image.max()  # ink on paper
    # The two notations are different drawings, and each is deterministic.
    assert not np.array_equal(kekule, circle)
    again = notation_images(render, font.path, "c1ccccc1")
    np.testing.assert_array_equal(again[0][0], kekule)
    assert isinstance(notation_figure(tiles), Figure)


def test_learning_curve_figure_rejects_missing_regime() -> None:
    with pytest.raises(ValueError, match="regime 'r3'"):
        learning_curve_figure(_points(), {"r3": "R3"})


# ---------------------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------------------


def _write_stand_ins(tmp_path: Path) -> tuple[Path, Path, dict[str, Any]]:
    data_dir, output_dir = tmp_path / "data", tmp_path / "output"
    folder = data_dir / "processed" / "tiny"
    (folder / "images").mkdir(parents=True)
    metadata = _metadata(per_cell=1)
    for k, path in enumerate(metadata["file_path"]):
        image = np.full((48, 64), 255, dtype=np.uint8)
        image[10 + k : 30, 20:40] = 0
        Image.fromarray(image).save(folder / path)
    metadata.to_csv(folder / "image_metadata.csv", index=False)

    data_config = tmp_path / "data.yaml"
    data_config.write_text(
        yaml.safe_dump(
            {
                "name": "tiny",
                "data_version": "2",
                "seed": 0,
                "source": {"path": "raw/x.sdf.gz", "release": "t", "id_property": "ChEBI ID"},
            }
        ),
        encoding="utf-8",
    )
    preprocess = tmp_path / "preprocess.yaml"
    preprocess.write_text(
        "image_size: 64\ncontrast: none\nchannels: 1\nnormalize: none\n", encoding="utf-8"
    )

    evaluation = output_dir / "evaluation"
    (evaluation / "base").mkdir(parents=True)
    _baseline_metrics().to_csv(evaluation / "base" / "metrics.csv", index=False)
    for experiment in EXPERIMENTS:
        (evaluation / experiment / "vote").mkdir(parents=True)
        _seed_summary().to_csv(evaluation / experiment / "seed_summary.csv", index=False)
        _vote_metrics().to_csv(evaluation / experiment / "vote" / "metrics.csv", index=False)
    pd.DataFrame({"image_id": ["n1", "p1"], "outcome": ["FP", "TP"]}).to_csv(
        evaluation / "exp_a" / "vote" / "votes_photos.csv", index=False
    )
    pd.DataFrame({"image_id": ["n1", "p1"], "outcome": ["TN", "FN"]}).to_csv(
        evaluation / "exp_b" / "vote" / "votes_photos.csv", index=False
    )
    review = tmp_path / "review.csv"
    review.write_text("image_id,error_category,notes\nn1,caption_text,\np1,,\n", encoding="utf-8")
    (output_dir / "learning_curves" / "lc").mkdir(parents=True)
    _points().to_csv(output_dir / "learning_curves" / "lc" / "points.csv", index=False)
    attribution = output_dir / "attribution" / "att"
    synthetic, photos = _gradcam_tables()
    for experiment in EXPERIMENTS:
        (attribution / "contact_sheets" / experiment).mkdir(parents=True)
        Image.new("RGB", (20, 10), "white").save(
            attribution / "contact_sheets" / experiment / "test_positives_01.png"
        )
    synthetic.to_csv(attribution / "summary.csv", index=False)
    photos.to_csv(attribution / "summary_photos.csv", index=False)
    robustness = output_dir / "robustness" / "rob"
    robustness.mkdir(parents=True)
    _curves().to_csv(robustness / "curves.csv", index=False)
    relation, correlation = _relation()
    relation.to_csv(robustness / "photo_relation.csv", index=False)
    correlation.to_csv(robustness / "photo_correlation.csv", index=False)

    config = _config_dict(
        out_dir=str(tmp_path / "figures"),
        dpi=50,
        examples_per_cell=1,
        degraded_draws=2,
        data_config=str(data_config),
        preprocess_config=str(preprocess),
        degradation_config=str(find_project_root() / "configs/augment/photo_degradation.yaml"),
        baselines={"dummy": "Dummy", "hog": "HOG"},
        review_file=str(review),
        review_experiments=dict(EXPERIMENTS),
    )
    return data_dir, output_dir, config


def test_run_writes_every_figure_and_the_manifest(tmp_path: Path) -> None:
    data_dir, output_dir, raw = _write_stand_ins(tmp_path)
    config = BlogFiguresConfig(**raw)
    torch.manual_seed(0)
    written = run(config, data_dir=data_dir, output_dir=output_dir)

    out_dir = tmp_path / "figures"
    names = {w.file for w in written}
    # One Grad-CAM copy per experiment; the error review adds a figure and a table.
    assert len(names) == len(FIGURE_KEYS) + len(EXPERIMENTS) - 1 + 1
    for name in names:
        assert (out_dir / name).is_file()
    review_table = (out_dir / "ERROR_REVIEW.md").read_text(encoding="utf-8")
    assert "| A | FP | caption_text | 1 |" in review_table
    assert "| B | FN | (none recorded) | 1 |" in review_table
    assert "A vs B" in review_table
    manifest = (out_dir / MANIFEST_FILE).read_text(encoding="utf-8")
    assert "fig05_learning_curves.png" in manifest
    assert "fig00_benzene_notation.png" in manifest
    assert "`output/learning_curves/lc/points.csv`" in manifest
    assert "`data/processed/tiny/image_metadata.csv`" in manifest
    # Nothing was written next to the inputs.
    assert not list(output_dir.rglob("fig*.png"))

    with pytest.raises(FileExistsError, match="--overwrite"):
        run(config, data_dir=data_dir, output_dir=output_dir, only=["gap"])
    before = (out_dir / MANIFEST_FILE).stat().st_mtime_ns
    run(config, data_dir=data_dir, output_dir=output_dir, only=["gap"], overwrite=True)
    assert (out_dir / MANIFEST_FILE).stat().st_mtime_ns == before  # subset: manifest kept


def test_run_rejects_unknown_figures_and_missing_outputs(tmp_path: Path) -> None:
    data_dir, output_dir, raw = _write_stand_ins(tmp_path)
    config = BlogFiguresConfig(**raw)
    with pytest.raises(ValueError, match="unknown figures"):
        run(config, data_dir=data_dir, output_dir=output_dir, only=["nope"])
    (output_dir / "robustness" / "rob" / "curves.csv").unlink()
    with pytest.raises(FileNotFoundError, match=r"curves\.csv"):
        run(config, data_dir=data_dir, output_dir=output_dir, only=["robustness"])
    no_review = BlogFiguresConfig(**{**raw, "review_file": None})
    with pytest.raises(ValueError, match="review_file"):
        run(no_review, data_dir=data_dir, output_dir=output_dir, only=["error_review"])
