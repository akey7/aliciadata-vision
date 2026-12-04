"""Tests for the textbook-photo index. Stand-in photos are generated in tmp_path only."""

from pathlib import Path

import pytest
from PIL import Image
from pydantic import ValidationError

from aliciadata_vision.data.photos import (
    PHOTO_COLUMNS,
    PhotoSetConfig,
    PhotoSetError,
    class_balance,
    index_photos,
    load_photo_config,
    main,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG = PhotoSetConfig(name="test", classes={0: "non_benzene_ring", 1: "benzene_ring"})


def _photo(path: Path, shade: int = 128) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", (16, 12), shade).save(path)
    return path


def _photo_set(root: Path) -> Path:
    """The real layout: inconsistent separators, both classes."""
    _photo(root / "0_non_benzene_ring" / "non_benzene_ring.0015.jpg", 10)
    _photo(root / "0_non_benzene_ring" / "non_benzene_ring_0016.JPG", 20)
    _photo(root / "1_benzene_ring" / "benzene_ring_0060.jpg", 30)
    _photo(root / "1_benzene_ring" / "benzene_ring.0061.png", 40)
    _photo(root / "1_benzene_ring" / "benzene_ring_0062.jpeg", 50)
    return root


def _problems(root: Path) -> list[str]:
    with pytest.raises(PhotoSetError) as caught:
        index_photos(root, CONFIG)
    return caught.value.problems


# --- config -----------------------------------------------------------------------------


def test_repository_config_validates() -> None:
    config = load_photo_config(REPO_ROOT / "configs" / "photos" / "textbook.yaml")
    assert config.classes == {0: "non_benzene_ring", 1: "benzene_ring"}
    assert config.folder_names() == {"0_non_benzene_ring": 0, "1_benzene_ring": 1}
    assert len(config.sources) == 2


def test_extensions_are_normalized() -> None:
    config = PhotoSetConfig(name="x", classes={0: "a", 1: "b"}, extensions=("JPG", ".Png"))
    assert config.extensions == (".jpg", ".png")


@pytest.mark.parametrize(
    "classes",
    [{0: "only_one"}, {0: "same", 1: "same"}, {0: "bad name", 1: "b"}, {-1: "a", 1: "b"}],
)
def test_bad_class_mappings_rejected(classes: dict[int, str]) -> None:
    with pytest.raises(ValidationError):
        PhotoSetConfig(name="x", classes=classes)


def test_root_must_stay_inside_data() -> None:
    with pytest.raises(ValidationError):
        PhotoSetConfig(name="x", root=Path("../photos"), classes={0: "a", 1: "b"})


# --- indexing ---------------------------------------------------------------------------


def test_labels_come_from_folders(tmp_path: Path) -> None:
    frame = index_photos(_photo_set(tmp_path), CONFIG)
    assert list(frame.columns) == PHOTO_COLUMNS
    assert list(frame["image_id"]) == sorted(frame["image_id"])
    labels = dict(zip(frame["image_id"], frame["label"], strict=True))
    # "benzene_ring" is a substring of "non_benzene_ring"; separators differ. Neither matters.
    assert labels["0_non_benzene_ring/non_benzene_ring.0015.jpg"] == 0
    assert labels["0_non_benzene_ring/non_benzene_ring_0016.JPG"] == 0
    assert labels["1_benzene_ring/benzene_ring_0060.jpg"] == 1
    assert labels["1_benzene_ring/benzene_ring.0061.png"] == 1
    assert set(frame.loc[frame["label"] == 0, "class_name"]) == {"non_benzene_ring"}
    assert class_balance(frame) == {"0_non_benzene_ring": 2, "1_benzene_ring": 3}


def test_misleading_filename_keeps_folder_label(tmp_path: Path) -> None:
    root = _photo_set(tmp_path)
    _photo(root / "1_benzene_ring" / "non_benzene_ring_9999.jpg", 60)
    frame = index_photos(root, CONFIG)
    row = frame[frame["image_id"] == "1_benzene_ring/non_benzene_ring_9999.jpg"]
    assert row["label"].tolist() == [1]


def test_hidden_and_system_files_ignored(tmp_path: Path) -> None:
    root = _photo_set(tmp_path)
    (root / ".DS_Store").write_bytes(b"x")
    (root / "1_benzene_ring" / ".DS_Store").write_bytes(b"x")
    (root / "1_benzene_ring" / "Thumbs.db").write_bytes(b"x")
    (root / ".hidden_folder").mkdir()
    assert len(index_photos(root, CONFIG)) == 5


def test_unknown_and_malformed_folders(tmp_path: Path) -> None:
    root = _photo_set(tmp_path)
    _photo(root / "2_naphthalene" / "a.jpg", 70)
    _photo(root / "benzene" / "b.jpg", 80)
    _photo(root / "1_benzene" / "c.jpg", 90)
    problems = _problems(root)
    assert any("'2_naphthalene' has unknown label 2" in p for p in problems)
    assert any("'benzene' does not match <label>_<class name>" in p for p in problems)
    assert any("'1_benzene' does not match the config's class name" in p for p in problems)


def test_files_outside_class_folders(tmp_path: Path) -> None:
    root = _photo_set(tmp_path)
    _photo(root / "stray.jpg", 70)
    assert any("'stray.jpg' is outside a class folder" in p for p in _problems(root))


def test_nested_folders(tmp_path: Path) -> None:
    root = _photo_set(tmp_path)
    _photo(root / "1_benzene_ring" / "chapter3" / "d.jpg", 70)
    assert any("nested folder '1_benzene_ring/chapter3'" in p for p in _problems(root))


def test_unsupported_extension(tmp_path: Path) -> None:
    root = _photo_set(tmp_path)
    (root / "0_non_benzene_ring" / "photo.heic").write_bytes(b"x")
    assert any("'0_non_benzene_ring/photo.heic' has an unsupported" in p for p in _problems(root))


def test_missing_and_empty_classes(tmp_path: Path) -> None:
    _photo(tmp_path / "1_benzene_ring" / "a.jpg")
    (tmp_path / "0_non_benzene_ring").mkdir()
    assert any("'0_non_benzene_ring' contains no photos" in p for p in _problems(tmp_path))

    only_one = tmp_path / "only_one"
    _photo(only_one / "1_benzene_ring" / "a.jpg")
    assert any("'0_non_benzene_ring' is missing" in p for p in _problems(only_one))


def test_identical_files_are_reported(tmp_path: Path) -> None:
    root = _photo_set(tmp_path)
    _photo(root / "0_non_benzene_ring" / "copy.jpg", 30)  # same bytes as benzene_ring_0060
    problems = _problems(root)
    assert any(
        "identical files" in p
        and "0_non_benzene_ring/copy.jpg" in p
        and "1_benzene_ring/benzene_ring_0060.jpg" in p
        for p in problems
    )


def test_all_problems_reported_at_once(tmp_path: Path) -> None:
    root = _photo_set(tmp_path)
    _photo(root / "stray.jpg", 70)
    _photo(root / "1_benzene_ring" / "sub" / "e.jpg", 71)
    assert len(_problems(root)) == 2


def test_missing_root(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        index_photos(tmp_path / "nope", CONFIG)


def test_cli_reads_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = tmp_path / "data"
    _photo_set(data / "textbook_photos")
    config = tmp_path / "photos.yaml"
    config.write_text(
        "name: t\nclasses:\n  0: non_benzene_ring\n  1: benzene_ring\n", encoding="utf-8"
    )
    monkeypatch.setenv("ALICIADATA_VISION_DATA_DIR", str(data))
    before = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*"))
    assert main(["--config", str(config)]) == 0
    assert sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*")) == before
