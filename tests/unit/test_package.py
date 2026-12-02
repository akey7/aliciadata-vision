"""Smoke test: the installed package imports and reports a consistent version."""

from importlib.metadata import version

import aliciadata_vision


def test_package_version_matches_metadata() -> None:
    assert aliciadata_vision.__version__ == version("aliciadata-vision")
