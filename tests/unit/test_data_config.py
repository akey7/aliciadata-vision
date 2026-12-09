"""Tests for the data config schema and the repository's data configs."""

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from aliciadata_vision.data.config import DataConfig, load_data_config

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs" / "data"


def _minimal() -> dict[str, Any]:
    return {
        "name": "test_set",
        "data_version": "1",
        "seed": 0,
        "source": {
            "path": "raw/chebi/file.sdf.gz",
            "release": "test",
            "id_property": "chebi_id",
        },
    }


@pytest.mark.parametrize("config_name", ["default.yaml", "dev.yaml"])
def test_repository_configs_validate(config_name: str) -> None:
    config = load_data_config(CONFIG_DIR / config_name)
    assert config.data_version == "2"
    assert config.name.startswith("chebi_v2")
    assert config.filters.max_heavy_atoms == 40
    assert config.labeling.positive_smarts == "c1ccccc1"


def test_default_config_matches_decisions() -> None:
    config = load_data_config(CONFIG_DIR / "default.yaml")
    assert config.source.name == "chebi"
    assert config.sampling.molecules_per_class == 2800
    assert config.sampling.aromatic_negative_fraction == 0.65
    dev = load_data_config(CONFIG_DIR / "dev.yaml")
    assert dev.sampling.aromatic_negative_fraction == 0.65  # dev must match default
    assert config.filters.dedupe_key == "inchikey_connectivity"


@pytest.mark.parametrize("value", [0, -5, "all"])
def test_bad_molecules_per_class_rejected(value: object) -> None:
    raw = _minimal()
    raw["sampling"] = {"molecules_per_class": value}
    with pytest.raises(ValidationError):
        DataConfig.model_validate(raw)


def test_aromatic_negative_fraction_default_and_range() -> None:
    assert DataConfig.model_validate(_minimal()).sampling.aromatic_negative_fraction is None
    for value in (-0.1, 1.5):
        raw = _minimal()
        raw["sampling"] = {"aromatic_negative_fraction": value}
        with pytest.raises(ValidationError):
            DataConfig.model_validate(raw)


@pytest.mark.parametrize(
    ("config_name", "width"),
    [("probe_heteroatoms_w2.yaml", 2), ("probe_heteroatoms_w3.yaml", 3)],
)
def test_probe_configs_validate(config_name: str, width: int) -> None:
    sampling = load_data_config(CONFIG_DIR / config_name).sampling
    assert sampling.match_heteroatoms
    assert sampling.heteroatom_bin_width == width
    assert sampling.aromatic_negative_fraction is None


def test_heteroatom_matching_off_by_default() -> None:
    sampling = DataConfig.model_validate(_minimal()).sampling
    assert not sampling.match_heteroatoms
    assert sampling.capacity_report_sizes == tuple(sorted(sampling.capacity_report_sizes))
    raw = _minimal()
    raw["sampling"] = {"capacity_report_sizes": [0, 100]}
    with pytest.raises(ValidationError):
        DataConfig.model_validate(raw)


def test_font_path_serializes_with_forward_slashes() -> None:
    raw = _minimal()
    # On Windows, str(Path(...)) uses backslashes; the dumped config must not.
    raw["render"] = {"fonts": [{"path": "raw/fonts/a.ttf"}]}
    dumped = DataConfig.model_validate(raw).model_dump(mode="json")
    assert dumped["render"]["fonts"][0]["path"] == "raw/fonts/a.ttf"


def test_integer_molecules_per_class_accepted() -> None:
    raw = _minimal()
    raw["sampling"] = {"molecules_per_class": 8000}
    assert DataConfig.model_validate(raw).sampling.molecules_per_class == 8000


def test_minimal_config_gets_defaults() -> None:
    config = DataConfig.model_validate(_minimal())
    assert config.split.strategy == "scaffold"
    assert config.render.aromatic_styles == ("kekule", "circle")
    assert config.source.sha256 is None


def test_unknown_key_rejected() -> None:
    raw = _minimal()
    raw["sampling"] = {"molecules_per_clas": 10}  # typo
    with pytest.raises(ValidationError):
        DataConfig.model_validate(raw)


def test_split_fractions_must_sum_to_one() -> None:
    raw = _minimal()
    raw["split"] = {"train_fraction": 0.8, "val_fraction": 0.15, "test_fraction": 0.15}
    with pytest.raises(ValidationError):
        DataConfig.model_validate(raw)


def test_heavy_atom_range_checked() -> None:
    raw = _minimal()
    raw["filters"] = {"min_heavy_atoms": 50, "max_heavy_atoms": 40}
    with pytest.raises(ValidationError):
        DataConfig.model_validate(raw)


@pytest.mark.parametrize("elements", [[], ["N", "O"], ["C", "C"], ["C", "xx"]])
def test_bad_element_lists_rejected(elements: list[str]) -> None:
    raw = _minimal()
    raw["filters"] = {"allowed_elements": elements}
    with pytest.raises(ValidationError):
        DataConfig.model_validate(raw)


def test_sha256_normalized_and_checked() -> None:
    raw = _minimal()
    raw["source"]["sha256"] = "AB" * 32
    assert DataConfig.model_validate(raw).source.sha256 == "ab" * 32
    raw["source"]["sha256"] = "not-a-hash"
    with pytest.raises(ValidationError):
        DataConfig.model_validate(raw)


def test_absolute_source_path_rejected(tmp_path: Path) -> None:
    raw = _minimal()
    raw["source"]["path"] = str(tmp_path / "file.sdf")
    with pytest.raises(ValidationError):
        DataConfig.model_validate(raw)


@pytest.mark.parametrize("name", ["..", ".hidden", "a/b", "a b", ""])
def test_unsafe_names_rejected(name: str) -> None:
    raw = _minimal()
    raw["name"] = name
    with pytest.raises(ValidationError):
        DataConfig.model_validate(raw)


def test_config_is_immutable() -> None:
    config = DataConfig.model_validate(_minimal())
    with pytest.raises(ValidationError):
        config.seed = 5  # type: ignore[misc]


def test_empty_yaml_rejected(tmp_path: Path) -> None:
    path = tmp_path / "empty.yaml"
    path.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_data_config(path)


@pytest.mark.parametrize("config_name", ["default.yaml", "dev.yaml"])
def test_repository_render_settings(config_name: str) -> None:
    render = load_data_config(CONFIG_DIR / config_name).render
    assert render.version == "2"
    assert render.style_assignment == "balanced"
    assert render.atom_palette == "bw"
    assert render.stereo == "strip"
    assert len(render.fonts) == 4
    assert all(font.path.as_posix().startswith("raw/fonts/") for font in render.fonts)
    assert render.randomization.layout.depictors == ("rdkit",)


def test_default_render_settings_need_no_fonts() -> None:
    render = DataConfig.model_validate(_minimal()).render
    assert render.fonts == ()
    assert render.defaults.font_index == 0
    assert render.randomization.lines.enabled


@pytest.mark.parametrize(
    "render",
    [
        {"randomization": {"lines": {"width_fraction": [0.08, 0.03]}}},  # min > max
        {"randomization": {"layout": {"rotation_deg": [0, 400]}}},
        {"randomization": {"layout": {"depictors": []}}},
        {"randomization": {"comic": {"probability": 1.5}}},
        {"randomization": {"canvas": {"padding": [0.1, 0.6]}}},
        {"defaults": {"font_index": 1}},  # only the bundled font
        {"fonts": [{"path": "raw/fonts/a.ttf"}, {"path": "raw/fonts/a.ttf"}]},
        {"fonts": [{"path": "raw/fonts/a.ttf", "sha256": "bad"}]},
        {"font_px_limits": [10, 5]},
        {"style_assignment": "cycled"},
        {"randomization": {"lines": {"enabled": True, "typo": 1}}},
    ],
)
def test_bad_render_settings_rejected(render: dict[str, Any]) -> None:
    raw = _minimal()
    raw["render"] = render
    with pytest.raises(ValidationError):
        DataConfig.model_validate(raw)


def test_absolute_font_path_rejected(tmp_path: Path) -> None:
    raw = _minimal()
    raw["render"] = {"fonts": [{"path": str(tmp_path / "a.ttf")}]}
    with pytest.raises(ValidationError):
        DataConfig.model_validate(raw)


def test_non_mapping_yaml_rejected(tmp_path: Path) -> None:
    path = tmp_path / "list.yaml"
    path.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_data_config(path)
