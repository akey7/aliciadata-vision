"""Seeding helpers for reproducible runs (Python, NumPy, torch, and DataLoader workers)."""

from __future__ import annotations

import logging
import os
import random

import numpy as np
import torch

logger = logging.getLogger(__name__)


def seed_everything(seed: int, *, deterministic: bool = False) -> None:
    """Seed Python's ``random``, NumPy's legacy global RNG, and torch (CPU, CUDA, MPS).

    Args:
        seed: Non-negative integer seed.
        deterministic: If True, also request deterministic torch algorithms. Some CUDA ops
            then raise an error instead of running non-deterministically; cuBLAS needs
            ``CUBLAS_WORKSPACE_CONFIG`` set, which this function does if it is unset. MPS has
            no deterministic mode for some ops, so runs on MPS may still vary slightly.

    Raises:
        ValueError: If ``seed`` is negative.
    """
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    random.seed(seed)
    np.random.seed(seed % 2**32)  # noqa: NPY002 - seeds third-party code that uses the global RNG
    torch.manual_seed(seed)  # also seeds CUDA and MPS generators

    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        logger.info("Deterministic torch algorithms enabled (seed=%d).", seed)


def make_generator(seed: int) -> torch.Generator:
    """Return a CPU ``torch.Generator`` seeded with ``seed``, for DataLoader shuffling."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def seed_worker(worker_id: int) -> None:
    """``worker_init_fn`` for DataLoader: seed Python and NumPy in each worker.

    torch already gives each worker a distinct seed derived from the DataLoader's generator;
    this propagates it to ``random`` and NumPy, which torch does not seed.
    """
    del worker_id  # the per-worker seed is already encoded in torch.initial_seed()
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)  # noqa: NPY002


def make_rng(seed: int) -> np.random.Generator:
    """Return a NumPy ``Generator`` for library code that needs its own seeded stream."""
    return np.random.default_rng(seed)
