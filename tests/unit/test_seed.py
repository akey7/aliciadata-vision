"""Tests for the seeding helpers."""

import random

import numpy as np
import pytest
import torch

from aliciadata_vision.utils.seed import make_generator, make_rng, seed_everything, seed_worker


def _draw() -> tuple[float, float, list[float]]:
    return (
        random.random(),
        float(np.random.rand()),  # noqa: NPY002 - checks the legacy global RNG on purpose
        torch.rand(3).tolist(),
    )


def test_seed_everything_is_reproducible() -> None:
    seed_everything(123)
    first = _draw()
    seed_everything(123)
    second = _draw()
    assert first == second


def test_different_seeds_differ() -> None:
    seed_everything(1)
    first = _draw()
    seed_everything(2)
    second = _draw()
    assert first != second


def test_negative_seed_rejected() -> None:
    with pytest.raises(ValueError):
        seed_everything(-1)


def test_large_seed_accepted() -> None:
    seed_everything(2**40)  # NumPy's legacy seed must be < 2**32; the helper reduces it


def test_make_generator_is_reproducible() -> None:
    a = torch.randperm(10, generator=make_generator(7)).tolist()
    b = torch.randperm(10, generator=make_generator(7)).tolist()
    assert a == b


def test_make_rng_is_reproducible() -> None:
    assert make_rng(5).integers(0, 1000, size=5).tolist() == (
        make_rng(5).integers(0, 1000, size=5).tolist()
    )


def test_seed_worker_follows_torch_seed() -> None:
    torch.manual_seed(99)
    seed_worker(0)
    first = (random.random(), float(np.random.rand()))  # noqa: NPY002
    torch.manual_seed(99)
    seed_worker(0)
    second = (random.random(), float(np.random.rand()))  # noqa: NPY002
    assert first == second
