"""Tests for device selection."""

import pytest
import torch

from aliciadata_vision.utils import device as device_module
from aliciadata_vision.utils.device import describe_device, get_device


def test_cpu_always_available() -> None:
    assert get_device("cpu") == torch.device("cpu")


def test_auto_falls_back_to_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(device_module, "_mps_available", lambda: False)
    assert get_device("auto") == torch.device("cpu")


def test_auto_prefers_cuda_then_mps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(device_module, "_mps_available", lambda: True)
    assert get_device("auto") == torch.device("mps")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert get_device("auto") == torch.device("cuda")


@pytest.mark.parametrize("preference", ["cuda", "mps"])
def test_unavailable_device_raises(monkeypatch: pytest.MonkeyPatch, preference: str) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(device_module, "_mps_available", lambda: False)
    with pytest.raises(RuntimeError, match="not available"):
        get_device(preference)  # type: ignore[arg-type]


def test_unknown_preference() -> None:
    with pytest.raises(ValueError, match="unknown"):
        get_device("tpu")  # type: ignore[arg-type]


def test_describe_cpu() -> None:
    assert describe_device(torch.device("cpu")) == {"type": "cpu"}
