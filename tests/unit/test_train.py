"""Tests for CNN training. A tiny stand-in dataset is built in tmp_path only; CPU only."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from PIL import Image
from pydantic import ValidationError
from torch.utils.data import DataLoader, TensorDataset

from aliciadata_vision.models.networks import ResNetConfig, SmallCNNConfig, build_network
from aliciadata_vision.training import train as train_module
from aliciadata_vision.training.config import CNNExperimentConfig, load_cnn_config
from aliciadata_vision.training.train import (
    filter_styles,
    load_checkpoint,
    passes_per_epoch,
    predict,
    predict_logits,
    recalibrate_batch_norm,
    run,
    seed_dir,
    select_training_subset,
    sigmoid,
    training_molecules_per_class,
)
from aliciadata_vision.utils.paths import find_project_root


def _image(path: Path, label: int) -> None:
    """Positives: a black block at the top left; negatives: at the bottom right."""
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("L", (32, 32), 255)
    image.paste(0, (2, 2, 14, 14) if label == 1 else (18, 18, 30, 30))
    image.save(path)


def _dataset(data_dir: Path) -> Path:
    folder = data_dir / "processed" / "tiny"
    rows = []
    for split, per_class in (("train", 8), ("val", 4), ("test", 2)):
        for label in (0, 1):
            for i in range(per_class):
                image_id = f"{split}_{label}_{i}"
                file_path = f"images/{image_id}.png"
                if split != "test":  # test images are never written: reading one would fail
                    _image(folder / file_path, label)
                rows.append(
                    {
                        "image_id": image_id,
                        "file_path": file_path,
                        "source_id": f"M:{split}_{label}_{i // 2}",
                        "label": label,
                        "split": split,
                        "subset_rank": i // 2 if split == "train" else -1,
                        "aromatic_style": "circle" if i % 2 else "kekule",
                        "regions_json": '{"image_size":[32,32],"regions":[]}',
                    }
                )
    pd.DataFrame(rows).to_csv(folder / "image_metadata.csv", index=False)
    return folder


def _config(tmp_path: Path, **overrides: object) -> CNNExperimentConfig:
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
    preprocess.write_text("image_size: 32\nchannels: 1\nnormalize: none\n", encoding="utf-8")
    network = tmp_path / "network.yaml"
    network.write_text(
        "kind: small_cnn\nin_channels: 1\nwidths: [4, 8]\nnorm_groups: 4\n", encoding="utf-8"
    )
    raw: dict[str, object] = {
        "name": "unit_cnn",
        "seeds": [0, 1],
        "data_config": str(data_config),
        "preprocess_config": str(preprocess),
        "network_config": str(network),
        "train_styles": ["kekule", "circle"],
        "training": {
            "device": "cpu",
            "batch_size": 4,
            "max_epochs": 3,
            "early_stopping_patience": 2,
            "learning_rate": 0.01,
            "num_workers": 0,
        },
    }
    raw.update(overrides)
    return CNNExperimentConfig.model_validate(raw)


def test_run_writes_outputs_without_touching_test(tmp_path: Path) -> None:
    data_dir, out = tmp_path / "data", tmp_path / "output"
    _dataset(data_dir)
    summaries = run(_config(tmp_path), data_dir=data_dir, output_dir=out)
    assert [s["seed"] for s in summaries] == [0, 1]

    run_dir = seed_dir(out, "unit_cnn", 0)
    for name in (
        "config.resolved.yaml",
        "environment.json",
        "metrics.csv",
        "val_predictions.csv",
        "summary.json",
        "checkpoints/best.pt",
        "checkpoints/last.pt",
    ):
        assert (run_dir / name).is_file(), name

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["test_split_used"] is False
    assert summary["photos_used"] is False
    assert summary["images"] == {"train": 16, "val": 8}
    assert summary["molecules"] == {"train": 8, "val": 4}
    assert 1 <= summary["best_epoch"] <= summary["epochs_run"] <= 3

    metrics = pd.read_csv(run_dir / "metrics.csv")
    assert list(metrics["epoch"]) == list(range(1, summary["epochs_run"] + 1))
    assert metrics["val_balanced_accuracy"].max() == summary["best_val_balanced_accuracy"]

    predictions = pd.read_csv(run_dir / "val_predictions.csv")
    assert len(predictions) == 8
    assert predictions["probability"].between(0, 1).all()

    checkpoint = load_checkpoint(run_dir / "checkpoints" / "best.pt")
    assert checkpoint["epoch"] == summary["best_epoch"]
    assert checkpoint["experiment"] == "unit_cnn" and checkpoint["seed"] == 0
    assert checkpoint["network_config"]["widths"] == [4, 8]
    assert checkpoint["config_hash"] == summary["config_hash"]
    assert "model_state" in checkpoint and "optimizer_state" in checkpoint


def test_run_records_one_commit_for_all_seeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A commit made while training runs must not show up in the later seeds' records.
    commits = iter(["first", "second", "third"])
    monkeypatch.setattr(train_module, "git_commit", lambda: next(commits))
    data_dir, out = tmp_path / "data", tmp_path / "output"
    _dataset(data_dir)
    summaries = run(_config(tmp_path), data_dir=data_dir, output_dir=out)
    assert [s["git_commit"] for s in summaries] == ["first", "first"]
    for seed in (0, 1):
        environment = json.loads(
            (seed_dir(out, "unit_cnn", seed) / "environment.json").read_text(encoding="utf-8")
        )
        assert environment["git_commit"] == "first"


def test_same_seed_reproduces(tmp_path: Path) -> None:
    data_dir, out = tmp_path / "data", tmp_path / "output"
    _dataset(data_dir)
    config = _config(tmp_path, seeds=[3])
    run(config, data_dir=data_dir, output_dir=out)
    first = pd.read_csv(seed_dir(out, "unit_cnn", 3) / "metrics.csv")
    run(config, data_dir=data_dir, output_dir=out, overwrite=True)
    second = pd.read_csv(seed_dir(out, "unit_cnn", 3) / "metrics.csv")
    for column in ("train_loss", "val_loss"):
        np.testing.assert_allclose(first[column], second[column], rtol=1e-5)


def _training(tmp_path: Path, **changes: object) -> dict[str, object]:
    """The test config's training settings with ``changes``."""
    return {**_config(tmp_path).training.model_dump(), **changes}


def test_image_cache_gives_the_same_run(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    _dataset(data_dir)
    standard = _config(tmp_path, seeds=[3])
    cached = _config(tmp_path, seeds=[3], training=_training(tmp_path, cache_images=True))
    run(standard, data_dir=data_dir, output_dir=tmp_path / "standard")
    summary = run(cached, data_dir=data_dir, output_dir=tmp_path / "cached")[0]
    assert summary["cache_images"] is True and summary["degradation"] is None
    first = pd.read_csv(seed_dir(tmp_path / "standard", "unit_cnn", 3) / "metrics.csv")
    second = pd.read_csv(seed_dir(tmp_path / "cached", "unit_cnn", 3) / "metrics.csv")
    for column in ("train_loss", "val_loss", "val_balanced_accuracy"):
        np.testing.assert_allclose(first[column], second[column], rtol=1e-4)


def _degradation_file(tmp_path: Path) -> Path:
    path = tmp_path / "degradation.yaml"
    path.write_text("name: unit_degradation\nnoise: {p: 1.0, std: [0.05, 0.05]}\n", "utf-8")
    return path


def test_run_with_degradation(tmp_path: Path) -> None:
    data_dir, out = tmp_path / "data", tmp_path / "output"
    _dataset(data_dir)
    config = _config(tmp_path, seeds=[0], degradation_config=str(_degradation_file(tmp_path)))
    summary = run(config, data_dir=data_dir, output_dir=out)[0]
    assert summary["degradation"] == "unit_degradation"
    assert summary["degradation_families"][-1] == "jpeg"  # every family, in order
    assert summary["cache_images"] is False  # degradation alone uses the uint8 path
    assert summary["test_split_used"] is False and summary["photos_used"] is False
    run_dir = seed_dir(out, "unit_cnn", 0)
    resolved = yaml.safe_load((run_dir / "config.resolved.yaml").read_text(encoding="utf-8"))
    assert resolved["degradation"]["name"] == "unit_degradation"
    assert resolved["degradation"]["noise"]["std"] == [0.05, 0.05]
    checkpoint = load_checkpoint(run_dir / "checkpoints" / "best.pt")
    assert checkpoint["degradation_config"]["name"] == "unit_degradation"
    # The preprocessing recorded for evaluation is the plain one: photos are not degraded.
    assert checkpoint["preprocess_config"]["contrast"] == "none"

    # Without degradation nothing about it is resolved or recorded.
    plain = run(_config(tmp_path, seeds=[1]), data_dir=data_dir, output_dir=out)[0]
    assert plain["degradation"] is None and plain["degradation_families"] == []
    plain_resolved = yaml.safe_load(
        (seed_dir(out, "unit_cnn", 1) / "config.resolved.yaml").read_text(encoding="utf-8")
    )
    assert "degradation" not in plain_resolved


def test_degradation_needs_no_contrast_step(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    _dataset(data_dir)
    config = _config(tmp_path, seeds=[0], degradation_config=str(_degradation_file(tmp_path)))
    (tmp_path / "preprocess.yaml").write_text(
        "image_size: 32\nchannels: 1\nnormalize: none\ncontrast: autocontrast\n", "utf-8"
    )
    with pytest.raises(ValueError, match="contrast: none"):
        run(config, data_dir=data_dir, output_dir=tmp_path / "output")


def test_train_styles_filter(tmp_path: Path) -> None:
    data_dir, out = tmp_path / "data", tmp_path / "output"
    _dataset(data_dir)
    summaries = run(
        _config(tmp_path, train_styles=["kekule"], seeds=[0]), data_dir=data_dir, output_dir=out
    )
    assert summaries[0]["images"] == {"train": 8, "val": 4}
    assert summaries[0]["train_styles"] == ["kekule"]


def test_recalibrate_batch_norm_replaces_stale_statistics() -> None:
    torch.manual_seed(0)
    model = build_network(SmallCNNConfig(widths=(4, 8), dropout=0.0))
    layers = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    for layer in layers:  # stale, wildly wrong running statistics
        layer.running_mean.fill_(100.0)
        layer.running_var.fill_(1e-4)
    images = torch.rand(32, 1, 16, 16)
    loader = DataLoader(TensorDataset(images, torch.zeros(32, dtype=torch.long)), batch_size=32)
    model.eval()

    assert recalibrate_batch_norm(model, loader, torch.device("cpu")) == 32
    assert not model.training  # mode restored
    assert all(layer.momentum == 0.1 for layer in layers)  # momentum restored
    with torch.no_grad():
        first_conv_out = model.features[0][0](images)
        torch.testing.assert_close(layers[0].running_mean, first_conv_out.mean(dim=(0, 2, 3)))
        eval_out = model(images)
        model.train()
        train_out = model(images)
    # One batch: evaluation now matches training mode (up to unbiased vs biased variance).
    torch.testing.assert_close(eval_out, train_out, rtol=1e-3, atol=1e-4)


def test_sigmoid_is_stable_and_exact_at_zero() -> None:
    z = np.asarray([-800.0, -30.0, 0.0, 30.0, 800.0])
    p = sigmoid(z)
    assert np.all(np.isfinite(p))
    assert p[2] == 0.5  # the decision threshold sits exactly at logit 0
    assert 0.0 <= p[0] < 1e-12 and p[4] == 1.0
    np.testing.assert_allclose(p[1], 1 / (1 + np.exp(30.0)), rtol=1e-9)


def test_predict_matches_predict_logits() -> None:
    torch.manual_seed(0)
    model = build_network(SmallCNNConfig(widths=(4, 8), dropout=0.0))
    images, labels = torch.rand(6, 1, 16, 16), torch.tensor([0, 1, 0, 1, 1, 0])
    loader = DataLoader(TensorDataset(images, labels), batch_size=4)
    device = torch.device("cpu")
    y, z = predict_logits(model, loader, device)
    y2, proba, loss = predict(model, loader, device)
    assert z.shape == (6,) and z.dtype == np.float64
    assert y.tolist() == y2.tolist() == labels.tolist()
    np.testing.assert_allclose(proba, sigmoid(z))
    expected = torch.nn.functional.binary_cross_entropy_with_logits(
        torch.from_numpy(z), labels.double()
    )
    assert loss == pytest.approx(float(expected), rel=1e-9)


def test_recalibrate_batch_norm_skips_frozen_layers() -> None:
    # Partial fine-tuning: layer4's statistics are recomputed, the frozen layers keep theirs.
    model = build_network(ResNetConfig(trainable="layer4"), load_pretrained=False)
    frozen_bn = model.backbone.layer1[0].bn1  # type: ignore[union-attr,index]
    trained_bn = model.backbone.layer4[0].bn1  # type: ignore[union-attr,index]
    frozen_bn.running_mean.fill_(7.0)
    trained_bn.running_mean.fill_(7.0)
    loader = DataLoader(TensorDataset(torch.rand(8, 3, 32, 32), torch.zeros(8)), batch_size=4)
    model.eval()
    assert recalibrate_batch_norm(model, loader, torch.device("cpu")) == 8
    assert torch.all(frozen_bn.running_mean == 7.0)
    assert not torch.all(trained_bn.running_mean == 7.0)
    assert not model.training
    # Nothing trained has BatchNorm in the frozen regime: the model is left untouched.
    head_only = build_network(ResNetConfig(trainable="head"), load_pretrained=False)
    before = {k: v.clone() for k, v in head_only.state_dict().items()}
    assert recalibrate_batch_norm(head_only, loader, torch.device("cpu")) == 0
    for key, value in head_only.state_dict().items():
        torch.testing.assert_close(value, before[key])


def _resnet_config(tmp_path: Path, trainable: str) -> CNNExperimentConfig:
    """A tiny ResNet-18 run from scratch or with a frozen (random) backbone."""
    preprocess = tmp_path / "preprocess_rgb.yaml"
    preprocess.write_text("image_size: 32\nchannels: 3\nnormalize: imagenet\n", encoding="utf-8")
    network = tmp_path / "resnet.yaml"
    pretrained = "false" if trainable == "all" else "true"
    network.write_text(
        f"kind: resnet\npretrained: {pretrained}\ntrainable: {trainable}\n", encoding="utf-8"
    )
    return _config(
        tmp_path,
        name="unit_resnet",
        seeds=[0],
        preprocess_config=str(preprocess),
        network_config=str(network),
    )


def test_resnet_scratch_trains_end_to_end(tmp_path: Path) -> None:
    data_dir, out = tmp_path / "data", tmp_path / "output"
    _dataset(data_dir)
    summary = run(_resnet_config(tmp_path, "all"), data_dir=data_dir, output_dir=out)[0]
    assert summary["parameters"] == summary["parameters_total"]
    checkpoint = load_checkpoint(seed_dir(out, "unit_resnet", 0) / "checkpoints" / "best.pt")
    assert checkpoint["network_config"]["kind"] == "resnet"
    assert not any(key.startswith("backbone.fc") for key in checkpoint["model_state"])


def test_resnet_frozen_backbone_is_not_updated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Pretrained weights are not downloaded in tests: build with random weights instead, and
    # keep a copy of the initial weights.
    original = train_module.build_network
    initial: list[dict[str, torch.Tensor]] = []

    def build(config: ResNetConfig) -> torch.nn.Module:
        model = original(config, load_pretrained=False)
        initial.append({k: v.clone() for k, v in model.state_dict().items()})
        return model

    monkeypatch.setattr(train_module, "build_network", build)
    data_dir, out = tmp_path / "data", tmp_path / "output"
    _dataset(data_dir)
    summary = run(_resnet_config(tmp_path, "head"), data_dir=data_dir, output_dir=out)[0]
    assert summary["parameters"] == 512 + 1
    state = load_checkpoint(seed_dir(out, "unit_resnet", 0) / "checkpoints" / "last.pt")
    changed = [
        key
        for key, value in initial[0].items()
        if not torch.equal(state["model_state"][key], value)
    ]
    # Frozen weights and BatchNorm statistics are unchanged; the head was trained.
    assert changed and all(key.startswith("head.") for key in changed)


def test_resnet_needs_imagenet_input(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    _dataset(data_dir)
    config = _resnet_config(tmp_path, "all")
    (tmp_path / "preprocess_rgb.yaml").write_text(
        "image_size: 32\nchannels: 3\nnormalize: none\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="ImageNet-normalized"):
        run(config, data_dir=data_dir, output_dir=tmp_path / "output")


def test_recalibrate_batch_norm_ignores_group_norm() -> None:
    model = build_network(SmallCNNConfig(widths=(4, 8), norm="group", norm_groups=4))
    before = {k: v.clone() for k, v in model.state_dict().items()}
    loader = DataLoader(TensorDataset(torch.rand(4, 1, 16, 16), torch.zeros(4)), batch_size=4)
    assert recalibrate_batch_norm(model, loader, torch.device("cpu")) == 0
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, before[key])


def test_min_epochs_delays_early_stopping(tmp_path: Path) -> None:
    data_dir, out = tmp_path / "data", tmp_path / "output"
    _dataset(data_dir)
    training = {
        "device": "cpu",
        "batch_size": 4,
        "max_epochs": 6,
        "min_epochs": 5,
        "early_stopping_patience": 1,
        "num_workers": 0,
    }
    summaries = run(
        _config(tmp_path, seeds=[0], training=training), data_dir=data_dir, output_dir=out
    )
    assert summaries[0]["epochs_run"] >= 5


def test_filter_styles_errors() -> None:
    frame = pd.DataFrame({"aromatic_style": ["kekule", "circle"], "x": [1, 2]})
    assert filter_styles(frame, None) is frame
    assert list(filter_styles(frame, ["circle"])["x"]) == [2]
    with pytest.raises(ValueError, match="no images"):
        filter_styles(frame, ["dashed"])
    with pytest.raises(ValueError, match="aromatic_style"):
        filter_styles(frame[["x"]], ["kekule"])


def test_run_refuses_to_overwrite_and_checks_seeds(tmp_path: Path) -> None:
    data_dir, out = tmp_path / "data", tmp_path / "output"
    _dataset(data_dir)
    config = _config(tmp_path, seeds=[0])
    run(config, data_dir=data_dir, output_dir=out)
    with pytest.raises(FileExistsError, match="--overwrite"):
        run(config, data_dir=data_dir, output_dir=out)
    with pytest.raises(ValueError, match="not in the config"):
        run(config, data_dir=data_dir, output_dir=out, seeds=[7])


def test_channel_mismatch_rejected(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    _dataset(data_dir)
    config = _config(tmp_path, seeds=[0])
    (tmp_path / "preprocess.yaml").write_text("image_size: 32\n", encoding="utf-8")  # 3 channels
    with pytest.raises(ValueError, match="channel"):
        run(config, data_dir=data_dir, output_dir=tmp_path / "output")


def test_config_validation(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="unique"):
        _config(tmp_path, seeds=[1, 1])
    with pytest.raises(ValidationError):
        _config(tmp_path, train_styles=[])
    with pytest.raises(ValidationError):
        _config(tmp_path, training={"batch_size": 0})
    with pytest.raises(ValidationError, match="min_epochs"):
        _config(tmp_path, training={"max_epochs": 3, "min_epochs": 4})


def test_repository_cnn_configs() -> None:
    root = find_project_root() / "configs" / "experiment"
    styles = {}
    for condition in ("mixed", "kekule", "circle"):
        config = load_cnn_config(root / f"small_cnn_{condition}.yaml")
        assert config.seeds == (0, 1, 2, 3, 4)
        assert config.training.min_epochs == 20
        assert config.training.bn_recalibration_images == 2000
        styles[condition] = config.train_styles
        primary = config.primary_comparison
        if condition == "mixed":
            assert primary is not None
            assert (primary.baseline, primary.dataset) == ("hgb_hog", "photos")
        else:
            assert primary is None
    assert styles == {
        "mixed": ("kekule", "circle"),
        "kekule": ("kekule",),
        "circle": ("circle",),
    }


def test_repository_resnet_configs() -> None:
    root = find_project_root() / "configs" / "experiment"
    rates = {}
    for regime in ("frozen", "partial", "full", "scratch"):
        config = load_cnn_config(root / f"resnet18_{regime}_mixed.yaml")
        assert config.seeds == (0, 1, 2, 3, 4)
        assert config.train_styles == ("kekule", "circle")
        assert config.primary_comparison is None  # exploratory
        assert config.preprocess_config.as_posix() == "configs/preprocess/default.yaml"
        assert config.network_config.as_posix() == f"configs/model/resnet18_{regime}.yaml"
        # Everything but the network and the learning rate is shared by the four regimes.
        rates[regime] = config.training.learning_rate
        shared = config.training.model_dump(exclude={"learning_rate"})
        if regime == "frozen":
            reference = shared
        assert shared == reference
    assert rates == {"frozen": 1e-3, "partial": 1e-4, "full": 1e-4, "scratch": 1e-3}


def test_repository_degradation_config_differs_only_in_degradation() -> None:
    # Stage F1: degradation on vs off must differ in nothing else that affects training.
    root = find_project_root() / "configs" / "experiment"
    off = load_cnn_config(root / "resnet18_full_mixed.yaml")
    on = load_cnn_config(root / "resnet18_full_mixed_degrade.yaml")
    assert off.degradation_config is None
    assert on.degradation_config is not None
    assert on.degradation_config.as_posix() == "configs/augment/photo_degradation.yaml"
    ignored = {"name", "degradation_config", "primary_comparison", "training"}
    assert on.model_dump(exclude=ignored) == off.model_dump(exclude=ignored)
    # cache_images changes speed, not the network input (test_inputs.py).
    speed_only = {"cache_images"}
    assert on.training.model_dump(exclude=speed_only) == off.training.model_dump(exclude=speed_only)
    primary = on.primary_comparison
    assert primary is not None and primary.baseline is None
    assert primary.reference_experiment is not None
    assert primary.reference_experiment.as_posix() == "configs/experiment/resnet18_full_mixed.yaml"
    assert (primary.dataset, primary.metric) == ("photos", "balanced_accuracy")


# ---------------------------------------------------------------------------------------
# Learning curves (stage F4): training subsets and the per-epoch step floor
# ---------------------------------------------------------------------------------------


def _subset_frame() -> pd.DataFrame:
    """Two training molecules per class (two renders each, one dropped) and one val row."""
    return pd.DataFrame(
        {
            "split": ["train"] * 7 + ["val"],
            "label": [0, 0, 0, 0, 1, 1, 1, 0],
            "source_id": ["a", "a", "b", "b", "c", "c", "d", "v"],
            "subset_rank": [1, 1, 0, 0, 0, 0, 1, -1],
        }
    )


def test_select_training_subset_is_nested_per_class() -> None:
    frame = _subset_frame()
    assert select_training_subset(frame, None) is frame
    one = select_training_subset(frame, 1)
    # Rank 0 of each class, every render of it; validation untouched.
    assert sorted(one["source_id"]) == ["b", "b", "c", "c", "v"]
    two = select_training_subset(frame, 2)
    assert set(one["source_id"]) <= set(two["source_id"])
    assert training_molecules_per_class(two) == {0: 2, 1: 2}
    with pytest.raises(ValueError, match="class 0: asked for 3"):
        select_training_subset(frame, 3)
    with pytest.raises(ValueError, match="subset_rank"):
        select_training_subset(frame.drop(columns="subset_rank"), 1)


def test_passes_per_epoch() -> None:
    assert passes_per_epoch(123, None) == 1
    assert passes_per_epoch(123, 120) == 1  # the full training set: unchanged
    assert passes_per_epoch(4, 120) == 30
    assert passes_per_epoch(7, 120) == 18  # 126 steps
    assert passes_per_epoch(63, 120) == 2


def test_run_with_subset_and_step_floor(tmp_path: Path) -> None:
    data_dir, out = tmp_path / "data", tmp_path / "output"
    _dataset(data_dir)
    # 2 molecules per class x 2 renders = 8 images = 2 steps at batch size 4; floor 5 -> 3
    # passes (6 steps) per epoch.
    training = _training(tmp_path, min_steps_per_epoch=5)
    config = _config(tmp_path, seeds=[0], train_molecules_per_class=2, training=training)
    summary = run(config, data_dir=data_dir, output_dir=out)[0]
    assert summary["images"] == {"train": 8, "val": 8}  # validation is not subsampled
    assert summary["molecules"] == {"train": 4, "val": 4}
    assert summary["train_molecules_per_class"] == 2
    assert summary["train_molecules_by_label"] == {"0": 2, "1": 2}
    assert (summary["steps_per_pass"], summary["passes_per_epoch"]) == (2, 3)
    assert summary["optimizer_steps"] == 6 * summary["epochs_run"]
    run_dir = seed_dir(out, "unit_cnn", 0)
    metrics = pd.read_csv(run_dir / "metrics.csv")
    assert list(metrics["optimizer_steps"]) == [6 * e for e in metrics["epoch"]]
    resolved = yaml.safe_load((run_dir / "config.resolved.yaml").read_text(encoding="utf-8"))
    assert resolved["experiment"]["train_molecules_per_class"] == 2
    assert resolved["experiment"]["training"]["min_steps_per_epoch"] == 5
    checkpoint = load_checkpoint(run_dir / "checkpoints" / "best.pt")
    assert (checkpoint["train_molecules_per_class"], checkpoint["passes_per_epoch"]) == (2, 3)
    # The cosine schedule spans max_epochs x passes scheduler steps.
    assert checkpoint["scheduler_state"]["T_max"] == 3 * config.training.max_epochs


def test_unset_learning_curve_settings_leave_the_resolved_config_unchanged(
    tmp_path: Path,
) -> None:
    data_dir, out = tmp_path / "data", tmp_path / "output"
    _dataset(data_dir)
    summary = run(_config(tmp_path, seeds=[0]), data_dir=data_dir, output_dir=out)[0]
    assert summary["images"] == {"train": 16, "val": 8}
    assert (summary["passes_per_epoch"], summary["steps_per_pass"]) == (1, 4)
    resolved = yaml.safe_load(
        (seed_dir(out, "unit_cnn", 0) / "config.resolved.yaml").read_text(encoding="utf-8")
    )
    assert "train_molecules_per_class" not in resolved["experiment"]
    assert "min_steps_per_epoch" not in resolved["experiment"]["training"]


def test_learning_curve_config_validation(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        _config(tmp_path, train_molecules_per_class=0)
    with pytest.raises(ValidationError):
        _config(tmp_path, training=_training(tmp_path, min_steps_per_epoch=0))
