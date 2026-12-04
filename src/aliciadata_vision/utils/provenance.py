"""Run provenance: git commit and environment versions, recorded with every run's output."""

from __future__ import annotations

import platform
import subprocess
from importlib import metadata
from pathlib import Path

from aliciadata_vision.utils.paths import find_project_root

PACKAGES: tuple[str, ...] = (
    "numpy",
    "pandas",
    "scikit-learn",
    "scikit-image",
    "rdkit",
    "pillow",
    "torch",
    "torchvision",
)


def git_commit(root: Path | None = None) -> str:
    """Return the current git commit hash of the project, or ``"unknown"``.

    Read at run time (never written into code), so results can be tied to the code that
    produced them. A working tree with uncommitted changes is flagged with ``-dirty``.
    """
    try:
        cwd = root if root is not None else find_project_root()
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"
    return f"{commit}-dirty" if status else commit


def environment_summary() -> dict[str, str]:
    """Python version, platform, and installed versions of the main packages."""
    summary = {"python": platform.python_version(), "platform": platform.platform()}
    for package in PACKAGES:
        try:
            summary[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            summary[package] = "not installed"
    return summary
