"""Tests for data/output root resolution. Only temporary directories are used."""

from pathlib import Path

import pytest

from aliciadata_vision.utils.paths import (
    DATA_DIR_ENV,
    OUTPUT_DIR_ENV,
    find_project_root,
    get_data_dir,
    get_output_dir,
)


@pytest.fixture
def fake_project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    (root / "src" / "pkg").mkdir(parents=True)
    (root / "pyproject.toml").write_text("[project]\nname = 'x'\n", encoding="utf-8")
    return root


def test_find_project_root_from_nested_dir(fake_project: Path) -> None:
    assert find_project_root(fake_project / "src" / "pkg") == fake_project.resolve()


def test_find_project_root_from_root_itself(fake_project: Path) -> None:
    assert find_project_root(fake_project) == fake_project.resolve()


def test_find_project_root_missing_raises(tmp_path: Path) -> None:
    lonely = tmp_path / "no_project_here"
    lonely.mkdir()
    with pytest.raises(FileNotFoundError):
        find_project_root(lonely)


def test_defaults_are_under_project_root(
    fake_project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(DATA_DIR_ENV, raising=False)
    monkeypatch.delenv(OUTPUT_DIR_ENV, raising=False)
    monkeypatch.chdir(fake_project / "src")
    assert get_data_dir() == fake_project.resolve() / "data"
    assert get_output_dir() == fake_project.resolve() / "output"


def test_env_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(DATA_DIR_ENV, str(tmp_path / "elsewhere_data"))
    monkeypatch.setenv(OUTPUT_DIR_ENV, str(tmp_path / "elsewhere_output"))
    assert get_data_dir() == (tmp_path / "elsewhere_data").resolve()
    assert get_output_dir() == (tmp_path / "elsewhere_output").resolve()


def test_empty_env_var_falls_back_to_default(
    fake_project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(DATA_DIR_ENV, "")
    monkeypatch.chdir(fake_project)
    assert get_data_dir() == fake_project.resolve() / "data"


def test_resolvers_do_not_create_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "not_created"
    monkeypatch.setenv(DATA_DIR_ENV, str(target))
    get_data_dir()
    assert not target.exists()
