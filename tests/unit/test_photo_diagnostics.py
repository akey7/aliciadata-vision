"""Tests for the photo diagnostic's pure functions (stand-in images built in memory only).

The end-to-end run is tested in test_evaluate.py, which has the tiny dataset fixtures.
"""

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from aliciadata_vision.data.preprocess import ResizeInfo
from aliciadata_vision.evaluation.photo_diagnostics import (
    STATISTICS,
    content_box,
    correlation_table,
    coverage_table,
    group_summary,
    image_statistics,
    seed_logits,
    spearman,
)


def test_image_statistics_whole_image() -> None:
    image = Image.new("L", (10, 10), 255)
    image.paste(0, (0, 0, 10, 2))  # top 2 rows black: 20% dark
    stats = image_statistics(image)
    assert set(stats) == set(STATISTICS)
    assert stats["mean_intensity"] == pytest.approx(0.8)
    assert stats["dark_fraction"] == pytest.approx(0.2)
    assert stats["std_intensity"] == pytest.approx(0.4)  # Bernoulli(0.8): sqrt(0.8 * 0.2)
    assert stats["content_mean_intensity"] == pytest.approx(0.8)
    assert stats["pad_fraction"] == 0.0


def test_image_statistics_excludes_padding_from_content() -> None:
    image = Image.new("L", (10, 10), 255)  # white padding
    image.paste(64, (0, 0, 10, 5))  # top half is the content: uniform grey 64/255
    stats = image_statistics(image, (0, 0, 10, 5))
    assert stats["content_mean_intensity"] == pytest.approx(64 / 255)
    assert stats["content_dark_fraction"] == 1.0
    assert stats["dark_fraction"] == pytest.approx(0.5)
    assert stats["pad_fraction"] == pytest.approx(0.5)


def test_image_statistics_threshold_and_errors() -> None:
    image = Image.new("L", (4, 4), 128)  # 0.502
    assert image_statistics(image)["dark_fraction"] == 0.0
    assert image_statistics(image, dark_threshold=0.6)["dark_fraction"] == 1.0
    with pytest.raises(ValueError, match="mode-L"):
        image_statistics(Image.new("RGB", (4, 4)))
    with pytest.raises(ValueError, match="empty"):
        image_statistics(image, (2, 2, 2, 4))


def test_content_box_from_resize_info() -> None:
    # A 200x100 input resized into 64x64: scale 0.32, 64x32 content, 16 px padding on top.
    info = ResizeInfo(original_size=(200, 100), scale=0.32, offset=(0.0, 16.0))
    assert content_box(info, 64) == (0, 16, 64, 48)
    # Never wider than the image, never empty.
    tiny = ResizeInfo(original_size=(1, 1), scale=0.1, offset=(70.0, 0.0))
    left, _, right, _ = content_box(tiny, 64)
    assert right == 64 and left == 70  # caught as empty by image_statistics


def test_spearman() -> None:
    assert spearman([1, 2, 3, 4], [10, 20, 30, 1000]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert np.isnan(spearman([1, 2, 3], [5, 5, 5]))  # constant
    assert np.isnan(spearman([1, 2], [1, 2]))  # too few
    assert spearman([1, 2, 3, np.nan, 4], [1, 2, 3, 9, 4]) == pytest.approx(1.0)  # NaN dropped
    # Ties use average ranks: same as the Pearson correlation of the ranks.
    expected = np.corrcoef([1.5, 1.5, 3, 4], [1, 2, 3, 4])[0, 1]
    assert spearman([1, 1, 2, 3], [1, 2, 3, 4]) == pytest.approx(expected)


def _predictions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "model": ["s0", "s0", "s1", "s1", "baseline", "baseline"],
            "image_id": ["a", "b", "a", "b", "a", "b"],
            "label": [0, 1, 0, 1, 0, 1],
            "logit": [-1.0, 3.0, 1.0, 5.0, np.nan, np.nan],
            "predicted": [0, 1, 1, 1, 0, 1],
        }
    )


def test_seed_logits_averages_seeds() -> None:
    frame = seed_logits(_predictions(), ["s0", "s1"])
    assert list(frame["image_id"]) == ["a", "b"]
    assert frame["mean_logit"].tolist() == [0.0, 4.0]
    assert frame["sd_logit"].tolist() == pytest.approx([np.sqrt(2), np.sqrt(2)])
    assert frame["n_predicted_positive"].tolist() == [1, 2]
    single = seed_logits(_predictions(), ["s0"])
    assert single["sd_logit"].isna().all()


def test_seed_logits_errors() -> None:
    predictions = _predictions()
    with pytest.raises(ValueError, match="no logit column"):
        seed_logits(predictions.drop(columns="logit"), ["s0"])
    with pytest.raises(ValueError, match="not in the predictions"):
        seed_logits(predictions, ["s0", "s9"])
    with pytest.raises(ValueError, match="logits are missing"):
        seed_logits(predictions, ["s0", "baseline"])
    shuffled = predictions.copy()
    shuffled.loc[2:3, "image_id"] = ["b", "a"]
    with pytest.raises(ValueError, match="different images"):
        seed_logits(shuffled, ["s0", "s1"])


def _stats() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for dataset, shift in (("test", 0.0), ("photos", 0.3)):
        for label in (0, 1):
            for i in range(10):
                dark = 0.05 + 0.01 * i + shift
                row = {name: float(rng.random()) for name in STATISTICS}
                row.update(
                    dataset=dataset,
                    label=label,
                    dark_fraction=dark,
                    mean_logit=10 * dark + label,  # tracks dark_fraction within each label
                )
                rows.append(row)
    return pd.DataFrame(rows)


def test_correlation_table_within_labels() -> None:
    table = correlation_table(_stats()).set_index(["dataset", "label", "statistic"])
    for dataset in ("test", "photos"):
        for label in ("0", "1"):
            assert table.loc[(dataset, label, "dark_fraction"), "spearman"] == pytest.approx(1.0)
            assert table.loc[(dataset, label, "dark_fraction"), "n"] == 10
        assert table.loc[(dataset, "all", "dark_fraction"), "n"] == 20
    assert len(table) == 2 * 3 * len(STATISTICS)


def test_group_summary_and_coverage() -> None:
    stats = _stats()
    summary = group_summary(stats).set_index(["dataset", "label", "value"])
    row = summary.loc[("test", 0, "dark_fraction")]
    assert row["n"] == 10
    assert row["mean"] == pytest.approx(0.095)
    assert row["median"] == pytest.approx(0.095)

    coverage = coverage_table(stats).set_index("statistic")
    dark = coverage.loc["dark_fraction"]
    # Photos are shifted by 0.3, beyond every test value (0.05-0.14).
    assert dark["photos_above"] == 20
    assert dark["photos_inside_fraction"] == 0.0
    assert set(coverage.index) == set(STATISTICS)
