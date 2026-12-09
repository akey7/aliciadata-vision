"""Resolve the project's ``data/`` and ``output/`` roots.

All code that reads from ``data/`` or writes to ``output/`` gets those roots from here, so
both can be redirected with environment variables:

- ``ALICIADATA_VISION_DATA_DIR`` overrides the ``data/`` root.
- ``ALICIADATA_VISION_OUTPUT_DIR`` overrides the ``output/`` root.

Without overrides, the roots are ``data/`` and ``output/`` under the project root, found by
walking up from the current working directory to the nearest ``pyproject.toml``.
"""

from __future__ import annotations

import os
from pathlib import Path

DATA_DIR_ENV = "ALICIADATA_VISION_DATA_DIR"
OUTPUT_DIR_ENV = "ALICIADATA_VISION_OUTPUT_DIR"


def find_project_root(start: Path | None = None) -> Path:
    """Return the nearest ancestor of ``start`` (inclusive) that contains ``pyproject.toml``.

    Args:
        start: Directory to start from. Defaults to the current working directory.

    Returns:
        Absolute path of the project root.

    Raises:
        FileNotFoundError: If no ancestor contains ``pyproject.toml``.
    """
    current = (start if start is not None else Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise FileNotFoundError(
        f"No pyproject.toml found in {current} or any parent directory. Run from inside the "
        f"repository, or set {DATA_DIR_ENV} and {OUTPUT_DIR_ENV}."
    )


def _resolve_root(env_var: str, default_name: str) -> Path:
    override = os.environ.get(env_var)
    if override:
        return Path(override).expanduser().resolve()
    return find_project_root() / default_name


def get_data_dir() -> Path:
    """Return the ``data/`` root, honoring ``ALICIADATA_VISION_DATA_DIR``.

    The directory is not created or checked for existence.
    """
    return _resolve_root(DATA_DIR_ENV, "data")


def get_output_dir() -> Path:
    """Return the ``output/`` root, honoring ``ALICIADATA_VISION_OUTPUT_DIR``.

    The directory is not created or checked for existence.
    """
    return _resolve_root(OUTPUT_DIR_ENV, "output")
