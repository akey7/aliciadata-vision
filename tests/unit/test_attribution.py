"""Tests for Grad-CAM attribution and localization scores (stage F3).

Pure functions use hand-made arrays; the end-to-end test builds a tiny dataset with known
"ring" regions and a tiny photo set in tmp_path. CPU only.
"""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from captum.attr import LayerGradCam
from PIL import Image
from pydantic import ValidationError
from torch import nn

from aliciadata_vision.data.photos import PhotoSetConfig
from aliciadata_vision.evaluation import attribution, evaluate, majority_vote
from aliciadata_vision.evaluation.attribution import (
    AttributionConfig,
    Overlay,
    border_mask,
    compare_scores,
    grad_cam,
    gradcam_layer,
    load_attribution_config,
    localization_scores,
    photo_summary,
    scale_to_unit,
    seed_mean_scores,
    spearman,
    write_overlay_sheets,
)
from aliciadata_vision.models.networks import (
    ResNetConfig,
    SmallCNNConfig,
    build_network,
)
from aliciadata_vision.training import train
from aliciadata_vision.training.config import CNNExperimentConfig
from aliciadata_vision.utils.paths import find_project_root
from aliciadata_vision.utils.regions import Region, regions_to_json

PHOTO_CONFIG = PhotoSetConfig(name="photos", classes={0: "non_benzene_ring", 1: "benzene_ring"})


# ---------------------------------------------------------------------------------------
# Grad-CAM
# ---------------------------------------------------------------------------------------


def _small_cnn() -> nn.Module:
    torch.manual_seed(0)
    config = SmallCNNConfig(in_channels=1, widths=(4, 8), norm_groups=4)
    return build_network(config).eval()


def _resnet() -> nn.Module:
    torch.manual_seed(0)
    config = ResNetConfig(name="r", arch="resnet18", pretrained=False, trainable="all")
    return build_network(config, load_pretrained=False).eval()


@pytest.mark.parametrize(("make", "channels"), [(_small_cnn, 1), (_resnet, 3)])
def test_grad_cam_matches_captum(make: Callable[[], nn.Module], channels: int) -> None:
    model = make()
    images = torch.rand(3, channels, 64, 64)
    layer = gradcam_layer(model)
    ours = grad_cam(model, layer, images)
    captum = LayerGradCam(lambda x: model(x).unsqueeze(1), layer).attribute(
        images, target=0, relu_attributions=True
    )
    torch.testing.assert_close(ours.cam, captum.squeeze(1).detach(), rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(ours.logits, model(images).detach())
    assert float(ours.cam.min()) >= 0.0


def test_grad_cam_is_per_image() -> None:
    model = _small_cnn()
    images = torch.rand(4, 1, 32, 32)
    batch = grad_cam(model, gradcam_layer(model), images)
    single = grad_cam(model, gradcam_layer(model), images[2:3])
    torch.testing.assert_close(batch.cam[2:3], single.cam, rtol=1e-4, atol=1e-6)


def test_grad_cam_with_frozen_weights() -> None:
    model = _small_cnn()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    cam = grad_cam(model, gradcam_layer(model), torch.rand(2, 1, 32, 32))
    assert cam.cam.shape[0] == 2


def test_upsampled_size_and_sign() -> None:
    model = _small_cnn()
    up = grad_cam(model, gradcam_layer(model), torch.rand(2, 1, 32, 32)).upsampled(32)
    assert up.shape == (2, 32, 32)
    assert float(up.min()) >= 0.0


def test_gradcam_layer_rejects_unknown_networks() -> None:
    with pytest.raises(TypeError, match="no Grad-CAM layer"):
        gradcam_layer(nn.Linear(2, 1))


# ---------------------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------------------


def test_localization_scores_by_hand() -> None:
    cam = np.zeros((4, 4))
    cam[0, 0], cam[0, 1], cam[3, 3] = 3.0, 1.0, 4.0  # peak outside the ring
    mask = np.zeros((4, 4), dtype=bool)
    mask[0, :2] = True  # ring: 2 of 16 pixels
    border = border_mask(4, 0.25)  # every pixel but the central 2 x 2
    s = localization_scores(cam, mask, border)
    assert s["pointing_hit"] == 0.0
    assert s["ring_mass"] == pytest.approx(4 / 8)
    assert s["ring_area"] == pytest.approx(2 / 16)
    assert s["enrichment"] == pytest.approx(0.5 / 0.125)
    # Top 2 pixels: (3,3) and (0,0); intersection 1, union 3.
    assert s["iou"] == pytest.approx(1 / 3)
    assert s["edge_mass"] == pytest.approx(1.0)
    assert s["cam_empty"] is False
    cam[1, 1] = 10.0  # new peak, inside no ring, in the center
    s = localization_scores(cam, mask, border)
    assert s["pointing_hit"] == 0.0 and s["edge_mass"] == pytest.approx(8 / 18)
    cam[0, 1] = 20.0
    assert localization_scores(cam, mask, border)["pointing_hit"] == 1.0


def test_localization_scores_edge_cases() -> None:
    mask = np.zeros((3, 3), dtype=bool)
    mask[1, 1] = True
    empty = localization_scores(np.zeros((3, 3)), mask, border_mask(3, 0.3))
    assert empty["cam_empty"] is True
    assert np.isnan(empty["ring_mass"]) and np.isnan(empty["pointing_hit"])
    assert empty["ring_area"] == pytest.approx(1 / 9)
    with pytest.raises(ValueError, match="empty"):
        localization_scores(np.ones((3, 3)), np.zeros((3, 3), dtype=bool), border_mask(3, 0.3))
    with pytest.raises(ValueError, match="shapes"):
        localization_scores(np.ones((3, 4)), mask, border_mask(3, 0.3))


def test_uniform_map_has_enrichment_one() -> None:
    mask = np.zeros((10, 10), dtype=bool)
    mask[2:5, 2:5] = True
    s = localization_scores(np.ones((10, 10)), mask, border_mask(10, 0.1))
    assert s["ring_mass"] == pytest.approx(s["ring_area"])
    assert s["enrichment"] == pytest.approx(1.0)


def test_border_mask() -> None:
    mask = border_mask(10, 0.2)
    assert mask.sum() == 100 - 36  # inner 6 x 6 is not border
    assert border_mask(10, 0.01).sum() == 36  # at least one pixel wide


def test_spearman() -> None:
    a = np.arange(10, dtype=float)
    assert spearman(a, a**3) == pytest.approx(1.0)
    assert spearman(a, -a) == pytest.approx(-1.0)
    assert np.isnan(spearman(a, np.ones(10)))


def test_scale_to_unit() -> None:
    assert scale_to_unit(np.asarray([0.0, 2.0, 4.0])).tolist() == [0.0, 0.5, 1.0]
    assert scale_to_unit(np.zeros(3)).tolist() == [0.0, 0.0, 0.0]


def _scores(experiment: str, masses: list[list[float]]) -> pd.DataFrame:
    rows = []
    for seed, per_image in enumerate(masses):
        for i, mass in enumerate(per_image):
            rows.append(
                {
                    "experiment": experiment,
                    "seed": seed,
                    "image_id": f"img{i}",
                    "source_id": f"M{i // 2}",
                    "aromatic_style": "kekule",
                    "pointing_hit": 1.0,
                    "ring_mass": mass,
                    "enrichment": mass * 4,
                    "iou": 0.5,
                    "edge_mass": 0.1,
                    "ring_area": 0.25,
                    "cam_empty": np.isnan(mass),
                }
            )
    return pd.DataFrame(rows)


def test_seed_mean_scores() -> None:
    means = seed_mean_scores(_scores("a", [[0.2, np.nan, 0.6, 0.4], [0.4, np.nan, 0.8, 0.4]]))
    assert means["ring_mass"].tolist()[0] == pytest.approx(0.3)
    assert np.isnan(means["ring_mass"].tolist()[1])
    assert means["cam_empty"].tolist() == [False, True, False, False]
    assert means["ring_area"].tolist() == [0.25] * 4


def test_photo_summary_by_outcome() -> None:
    photos = pd.DataFrame(
        {
            "experiment": ["a"] * 4 + ["b"] * 2,
            "outcome": ["TP", "TP", "FP", "FP", "TN", "FN"],
            "edge_mass": [0.2, 0.4, 0.6, np.nan, 0.1, 0.9],
            "cam_empty": [False, False, False, True, False, False],
        }
    )
    table = photo_summary(photos, band_area=0.5).set_index(["experiment", "outcome"])
    assert list(table.index) == [  # majority_vote.OUTCOMES order: FP, FN, TP, TN
        ("a", "FP"),
        ("a", "TP"),
        ("a", "all"),
        ("b", "FN"),
        ("b", "TN"),
        ("b", "all"),
    ]
    assert table.loc[("a", "TP"), "edge_mass_mean"] == pytest.approx(0.3)
    fp = table.loc[("a", "FP")]
    assert (fp["n"], fp["n_cam_empty"]) == (2, 1)
    assert fp["edge_mass_mean"] == pytest.approx(0.6)  # the empty map is left out
    assert table.loc[("a", "all"), "edge_mass_median"] == pytest.approx(0.4)
    assert (table["band_area"] == 0.5).all()


def test_compare_scores() -> None:
    a = seed_mean_scores(_scores("a", [[0.5, 0.5, 0.7, np.nan]])).drop(columns="experiment")
    b = seed_mean_scores(_scores("b", [[0.3, 0.3, 0.5, 0.2]])).drop(columns="experiment")
    result = compare_scores(a, b, "ring_mass", n_bootstrap=200, seed=0)
    assert result["n_images"] == 3 and result["n_left_out"] == 1
    assert result["n_molecules"] == 2
    assert result["difference"] == pytest.approx(0.2)
    assert result["difference_ci_low"] == pytest.approx(0.2)  # constant difference
    assert result["p_value"] == 0.0
    with pytest.raises(ValueError, match="different images"):
        compare_scores(a.iloc[:2], b, "ring_mass", n_bootstrap=5, seed=0)


def test_write_overlay_sheets(tmp_path: Path) -> None:
    tile = Overlay(
        image=np.full((16, 16), 255, dtype=np.uint8),
        cam=np.linspace(0, 1, 256).reshape(16, 16),
        caption="x",
        outlines=[[(2.0, 2.0), (8.0, 2.0), (8.0, 8.0)]],
    )
    written = write_overlay_sheets([tile] * 50, tmp_path, prefix="t", header="h")
    assert [p.name for p in written] == ["t_01.png", "t_02.png"]  # 48 per page
    assert write_overlay_sheets([], tmp_path / "none", prefix="t", header="h") == []


# ---------------------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------------------


def test_repository_config() -> None:
    config = load_attribution_config(
        find_project_root() / "configs" / "attribution" / "gradcam_full_degradation.yaml"
    )
    assert [p.as_posix() for p in config.experiments] == [
        "configs/experiment/resnet18_full_mixed.yaml",
        "configs/experiment/resnet18_full_mixed_degrade.yaml",
    ]
    primary = config.primary_comparison
    assert primary is not None
    assert primary.experiment.as_posix() == "configs/experiment/resnet18_full_mixed_degrade.yaml"
    assert primary.reference.as_posix() == "configs/experiment/resnet18_full_mixed.yaml"
    assert primary.score == "ring_mass"


def test_config_validation() -> None:
    base = {"name": "t", "experiments": ["a.yaml", "b.yaml"]}
    AttributionConfig.model_validate(base)
    with pytest.raises(ValidationError, match="distinct"):
        AttributionConfig.model_validate({**base, "experiments": ["a.yaml", "a.yaml"]})
    with pytest.raises(ValidationError, match="not one of the experiments"):
        AttributionConfig.model_validate(
            {**base, "primary_comparison": {"experiment": "c.yaml", "reference": "a.yaml"}}
        )
    with pytest.raises(ValidationError, match="must differ"):
        AttributionConfig.model_validate(
            {**base, "primary_comparison": {"experiment": "a.yaml", "reference": "a.yaml"}}
        )
    with pytest.raises(ValidationError):
        AttributionConfig.model_validate(
            {
                **base,
                "primary_comparison": {
                    "experiment": "a.yaml",
                    "reference": "b.yaml",
                    "score": "edge_mass",  # not a ring score
                },
            }
        )


# ---------------------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------------------

BLOCK = (4, 4, 28, 28)  # the positives' "ring": a black square at the top left


def _image(path: Path, label: int, mark: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("L", (64, 64), 255)
    image.paste(0, BLOCK if label == 1 else (36, 36, 60, 60))
    image.putpixel((60 - mark, 2), 200)  # photos must differ (the index rejects copies)
    image.save(path)


def _data(tmp_path: Path) -> tuple[Path, Path]:
    data_dir = tmp_path / "data"
    folder = data_dir / "processed" / "tiny"
    x0, y0, x1, y1 = (float(v) for v in BLOCK)
    ring = Region("benzene", (x0, y0, x1, y1), ((x0, y0), (x1, y0), (x1, y1), (x0, y1)))
    rows = []
    for split, per_class in (("train", 8), ("val", 4), ("test", 4)):
        for label in (0, 1):
            for i in range(per_class):
                image_id = f"{split}_{label}_{i}"
                _image(folder / "images" / f"{image_id}.png", label)
                regions = [ring] if label == 1 else []
                rows.append(
                    {
                        "image_id": image_id,
                        "file_path": f"images/{image_id}.png",
                        "source_id": f"M:{split}_{label}_{i // 2}",
                        "label": label,
                        "split": split,
                        "aromatic_style": "circle" if i % 2 else "kekule",
                        "regions_json": regions_to_json(regions, (64, 64)),
                    }
                )
    pd.DataFrame(rows).to_csv(folder / "image_metadata.csv", index=False)
    root = data_dir / "textbook_photos"
    for i in range(3):
        _image(root / "0_non_benzene_ring" / f"non_benzene_ring.{i:04d}.png", 0, i)
        _image(root / "1_benzene_ring" / f"benzene_ring_{i:04d}.png", 1, i)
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
    return data_dir, data_config


def _experiment(tmp_path: Path, name: str, data_config: Path, lr: float) -> Path:
    preprocess = tmp_path / "preprocess.yaml"
    preprocess.write_text("image_size: 32\nchannels: 1\nnormalize: none\n", encoding="utf-8")
    network = tmp_path / "network.yaml"
    network.write_text(
        "kind: small_cnn\nin_channels: 1\nwidths: [4, 8]\nnorm_groups: 4\n", encoding="utf-8"
    )
    config = CNNExperimentConfig.model_validate(
        {
            "name": name,
            "seeds": [0, 1, 2],
            "data_config": str(data_config),
            "preprocess_config": str(preprocess),
            "network_config": str(network),
            "training": {
                "device": "cpu",
                "batch_size": 4,
                "max_epochs": 2,
                "learning_rate": lr,
                "num_workers": 0,
            },
        }
    )
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(config.model_dump(mode="json")), encoding="utf-8")
    return path


def test_run_end_to_end(tmp_path: Path) -> None:
    data_dir, data_config = _data(tmp_path)
    out = tmp_path / "output"
    paths = {
        name: _experiment(tmp_path, name, data_config, lr)
        for name, lr in (("off", 0.01), ("on", 0.02))
    }
    config = AttributionConfig.model_validate(
        {
            "name": "unit_attr",
            "experiments": [str(paths["off"]), str(paths["on"])],
            "batch_size": 4,
            "sanity_images": 3,
            "sheet_sample": 2,
            "n_bootstrap": 20,
            "primary_comparison": {
                "experiment": str(paths["on"]),
                "reference": str(paths["off"]),
            },
        }
    )
    experiments = {}
    for name, path in paths.items():
        experiment = attribution.load_cnn_config(path)
        experiments[name] = experiment
        train.run(experiment, data_dir=data_dir, output_dir=out)
        evaluate.run_cnn(experiment, PHOTO_CONFIG, data_dir=data_dir, output_dir=out, n_bootstrap=5)
    # The vote (stage E) is required: its outcomes group the photo sheets.
    with pytest.raises(FileNotFoundError, match="majority vote first"):
        attribution.run(config, PHOTO_CONFIG, data_dir=data_dir, output_dir=out)
    for experiment in experiments.values():
        majority_vote.run(
            experiment, PHOTO_CONFIG, data_dir=data_dir, output_dir=out, n_bootstrap=5
        )

    summary = attribution.run(
        config, PHOTO_CONFIG, data_dir=data_dir, output_dir=out, overwrite=True
    )
    result = out / "attribution" / "unit_attr"
    for name in ("scores_test.csv", "summary.csv", "scores_photos.csv", "sanity.csv"):
        assert (result / name).is_file(), name
    assert (result / "primary.json").is_file() and (result / "summary.json").is_file()

    scores = pd.read_csv(result / "scores_test.csv")
    assert len(scores) == 2 * 3 * 4  # experiments x seeds x test positives
    assert set(scores["experiment"]) == {"off", "on"}
    assert scores["ring_area"].round(6).nunique() == 1  # the same square in every image
    finite = scores["ring_mass"].dropna()
    assert finite.between(0, 1).all()

    summary_table = pd.read_csv(result / "summary.csv")
    assert {"all", "style=kekule", "style=circle"} <= set(summary_table["slice"])
    assert "seed_mean" in set(summary_table["model"])

    photos = pd.read_csv(result / "scores_photos.csv")
    assert len(photos) == 2 * 6
    assert set(photos["outcome"]) <= {"TP", "TN", "FP", "FN"}

    photo_table = pd.read_csv(result / "summary_photos.csv")
    totals = photo_table[photo_table["outcome"] == "all"].set_index("experiment")["n"]
    assert totals.to_dict() == {"off": 6, "on": 6}
    per_outcome = photo_table[photo_table["outcome"] != "all"].groupby("experiment")["n"].sum()
    assert per_outcome.to_dict() == {"off": 6, "on": 6}
    assert len(summary["photo_edge_mass"]) == len(photo_table)

    sanity = pd.read_csv(result / "sanity.csv")
    assert list(sanity["experiment"]) == ["off", "on"]
    assert (sanity["n_images"] == 3).all()
    for name in ("trained", "random"):
        assert sanity[f"n_cam_empty_{name}"].between(0, 3).all()

    primary = summary["primary_comparison"]
    assert (primary["experiment"], primary["reference"], primary["score"]) == (
        "on",
        "off",
        "ring_mass",
    )
    sheets = result / "contact_sheets"
    for name in ("off", "on"):
        assert (sheets / name / "test_positives_01.png").is_file()
        assert any((sheets / name).glob("photos_*_01.png"))
    assert summary["images"]["test_positives"] == 4
    with pytest.raises(FileExistsError, match="--overwrite"):
        attribution.run(config, PHOTO_CONFIG, data_dir=data_dir, output_dir=out)
