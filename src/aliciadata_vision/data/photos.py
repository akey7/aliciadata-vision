"""Index and validate the textbook-photo set (the real-world evaluation set).

Labels come **only** from the class folder a photo sits in, never from its filename:
filename separators vary (``benzene_ring_0060`` vs ``non_benzene_ring.0015``), and
``benzene_ring`` is a substring of ``non_benzene_ring``. The expected layout is::

    data/textbook_photos/
    ├── 0_non_benzene_ring/   # <label>_<class name>, as in the config
    │   └── non_benzene_ring.0015.jpg
    └── 1_benzene_ring/
        └── benzene_ring_0060.jpg

:func:`index_photos` walks the folder and builds an in-memory table; nothing is written to
``data/``. It checks everything at once and raises one error listing every problem:
class folders that are unknown or missing, files outside a class folder, nested folders,
unsupported extensions, empty classes, and identical files (by SHA-256) appearing twice.
Hidden files (names starting with ``.``) and configured system files are ignored. The
loader never changes or second-guesses a label; it only reports.

Check the photo folder (reads only)::

    uv run python -m aliciadata_vision.data.photos --config configs/photos/textbook.yaml
"""

from __future__ import annotations

import argparse
import logging
import re
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from aliciadata_vision.data.chebi import file_sha256
from aliciadata_vision.utils.config import load_yaml_config
from aliciadata_vision.utils.paths import get_data_dir

logger = logging.getLogger(__name__)

PHOTO_COLUMNS: list[str] = ["image_id", "file_path", "label", "class_name", "sha256"]
_CLASS_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_]*$")
_FOLDER_PATTERN = re.compile(r"^(\d+)_(.+)$")


class PhotoSetConfig(BaseModel):
    """Where the photos are and how their folders map to labels (``configs/photos/*.yaml``).

    Attributes:
        name: Name of the photo set, used in output paths.
        root: Photo folder, relative to the ``data/`` root.
        classes: Label -> class name. Each class lives in the folder ``<label>_<name>``.
        extensions: Accepted file extensions, matched case-insensitively.
        ignored_names: File names skipped besides hidden files (e.g. Windows' ``Thumbs.db``).
        sources: The books the photos come from: one list for the whole set (there is no
            per-photo source). Shown in the docs and the contact-sheet headers.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    root: Path = Path("textbook_photos")
    classes: dict[int, str]
    extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png")
    ignored_names: tuple[str, ...] = ("Thumbs.db", "desktop.ini")
    sources: tuple[str, ...] = ()

    @field_validator("root")
    @classmethod
    def _check_root(cls, value: Path) -> Path:
        if value.is_absolute() or ".." in value.parts:
            raise ValueError("root must be a relative path inside the data/ root")
        return value

    @field_validator("extensions")
    @classmethod
    def _normalize_extensions(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        normalized = tuple(sorted({"." + ext.lower().lstrip(".") for ext in value}))
        if not normalized:
            raise ValueError("at least one extension is required")
        return normalized

    @model_validator(mode="after")
    def _check_classes(self) -> PhotoSetConfig:
        if len(self.classes) < 2:
            raise ValueError("classes needs at least two labels")
        for label, name in self.classes.items():
            if label < 0:
                raise ValueError(f"labels must be non-negative, got {label}")
            if not _CLASS_NAME_PATTERN.fullmatch(name):
                raise ValueError(f"class name {name!r} must be letters, digits, and underscores")
        if len(set(self.classes.values())) != len(self.classes):
            raise ValueError("class names must be unique")
        return self

    def folder_names(self) -> dict[str, int]:
        """Expected class folder name -> label."""
        return {f"{label}_{name}": label for label, name in self.classes.items()}


def load_photo_config(path: Path | str) -> PhotoSetConfig:
    """Load and validate a photo-set config YAML file."""
    return load_yaml_config(path, PhotoSetConfig)


class PhotoSetError(ValueError):
    """The photo folder does not follow the expected layout. Lists every problem found."""

    def __init__(self, root: Path, problems: Sequence[str]) -> None:
        self.problems = list(problems)
        lines = "\n".join(f"  - {problem}" for problem in self.problems)
        super().__init__(f"{len(self.problems)} problem(s) in photo folder {root}:\n{lines}")


def _skipped(path: Path, config: PhotoSetConfig) -> bool:
    return path.name.startswith(".") or path.name in config.ignored_names


def _describe_folder(name: str, config: PhotoSetConfig) -> str:
    match = _FOLDER_PATTERN.fullmatch(name)
    expected = ", ".join(sorted(config.folder_names()))
    if match is None:
        return f"folder {name!r} does not match <label>_<class name> (expected: {expected})"
    label = int(match.group(1))
    if label not in config.classes:
        return f"folder {name!r} has unknown label {label} (expected: {expected})"
    return f"folder {name!r} does not match the config's class name (expected: {expected})"


def index_photos(root: Path, config: PhotoSetConfig) -> pd.DataFrame:
    """Walk the photo folder and return one row per photo.

    Args:
        root: The photo folder (``<data>/<config.root>``).
        config: Class mapping and accepted extensions.

    Returns:
        Columns :data:`PHOTO_COLUMNS`, sorted by ``image_id``. ``image_id`` is the path
        relative to ``root`` with ``/`` separators, e.g.
        ``1_benzene_ring/benzene_ring_0060.jpg``. ``file_path`` is the full path, and
        ``label`` comes from the class folder only.

    Raises:
        FileNotFoundError: If ``root`` is not a folder.
        PhotoSetError: If the layout breaks any rule (all problems are listed).
    """
    if not root.is_dir():
        raise FileNotFoundError(f"photo folder not found: {root}")
    expected = config.folder_names()
    problems: list[str] = []
    rows: list[dict[str, object]] = []
    seen_folders: set[str] = set()

    for entry in sorted(root.iterdir()):
        if _skipped(entry, config):
            continue
        if not entry.is_dir():
            problems.append(f"file {entry.name!r} is outside a class folder")
            continue
        if entry.name not in expected:
            problems.append(_describe_folder(entry.name, config))
            continue
        seen_folders.add(entry.name)
        label = expected[entry.name]
        count = 0
        for item in sorted(entry.iterdir()):
            if _skipped(item, config):
                continue
            relative = f"{entry.name}/{item.name}"
            if item.is_dir():
                problems.append(
                    f"nested folder {relative!r}: photos must sit directly in a class folder"
                )
                continue
            if item.suffix.lower() not in config.extensions:
                problems.append(
                    f"file {relative!r} has an unsupported extension "
                    f"(accepted: {', '.join(config.extensions)})"
                )
                continue
            rows.append(
                {
                    "image_id": relative,
                    "file_path": str(item),
                    "label": label,
                    "class_name": config.classes[label],
                    "sha256": file_sha256(item),
                }
            )
            count += 1
        if count == 0:
            problems.append(f"class folder {entry.name!r} contains no photos")

    for name in sorted(set(expected) - seen_folders):
        problems.append(f"class folder {name!r} is missing")

    frame = pd.DataFrame(rows, columns=PHOTO_COLUMNS)
    lowered = frame["image_id"].str.lower()
    for image_id in sorted(frame.loc[lowered.duplicated(keep=False), "image_id"]):
        problems.append(f"duplicate image ID {image_id!r} (IDs differ only in letter case)")
    by_hash: dict[str, list[str]] = defaultdict(list)
    for image_id, digest in zip(frame["image_id"], frame["sha256"], strict=True):
        by_hash[str(digest)].append(str(image_id))
    for ids in by_hash.values():
        if len(ids) > 1:
            problems.append(f"identical files: {', '.join(ids)}")

    if problems:
        raise PhotoSetError(root, problems)
    frame = frame.sort_values("image_id", ignore_index=True)
    frame["label"] = frame["label"].astype("int64")
    balance = class_balance(frame)
    logger.info("Indexed %d photos in %s; per class: %s", len(frame), root, balance)
    return frame


def class_balance(frame: pd.DataFrame) -> dict[str, int]:
    """Number of photos per class, keyed ``"<label>_<class name>"``, in label order."""
    counts: dict[tuple[int, str], int] = defaultdict(int)
    for label, name in zip(frame["label"], frame["class_name"], strict=True):
        counts[(int(label), str(name))] += 1
    return {f"{label}_{name}": n for (label, name), n in sorted(counts.items())}


def photo_root(config: PhotoSetConfig, data_dir: Path | None = None) -> Path:
    """The photo folder for ``config`` under ``data_dir`` (default: the ``data/`` root)."""
    return (data_dir if data_dir is not None else get_data_dir()) / config.root


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point: index and validate the photo folder. Writes nothing."""
    parser = argparse.ArgumentParser(description="Check the textbook-photo folder.")
    parser.add_argument("--config", required=True, type=Path, help="Photo-set config YAML.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_photo_config(args.config)
    frame = index_photos(photo_root(config), config)
    total = len(frame)
    for name, count in class_balance(frame).items():
        logger.info("  %s: %d (%.1f%%)", name, count, 100.0 * count / total)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
