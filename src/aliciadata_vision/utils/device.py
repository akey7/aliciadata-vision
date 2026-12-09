"""Pick the torch device: the one place that decides between CUDA, MPS, and CPU.

Code never hard-codes ``"cuda"``; it asks :func:`get_device`. Some ops have no MPS kernel
or are not deterministic on MPS; code that hits one should fall back to CPU for that op and
say so in a comment where it does.
"""

from __future__ import annotations

import logging
from typing import Literal

import torch

logger = logging.getLogger(__name__)

DevicePreference = Literal["auto", "cuda", "mps", "cpu"]


def _mps_available() -> bool:
    return bool(torch.backends.mps.is_available())


def get_device(preference: DevicePreference = "auto") -> torch.device:
    """Return the device to run on.

    Args:
        preference: ``"auto"`` picks CUDA, then MPS, then CPU, whichever is available
            first. ``"cuda"``, ``"mps"``, or ``"cpu"`` asks for that device.

    Returns:
        The selected device.

    Raises:
        RuntimeError: If a specific device is requested but not available, rather than
            silently running somewhere else.
        ValueError: If ``preference`` is not one of the values above.
    """
    if preference == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif _mps_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    elif preference == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        device = torch.device("cuda")
    elif preference == "mps":
        if not _mps_available():
            raise RuntimeError("MPS was requested but is not available")
        device = torch.device("mps")
    elif preference == "cpu":
        device = torch.device("cpu")
    else:
        raise ValueError(f"unknown device preference {preference!r}")
    logger.info("Using device %s (preference %r)", device, preference)
    return device


def describe_device(device: torch.device) -> dict[str, str]:
    """Short description of ``device`` for run records (type and, for CUDA, the GPU name)."""
    info = {"type": device.type}
    if device.type == "cuda":
        info["name"] = torch.cuda.get_device_name(device)
    return info
