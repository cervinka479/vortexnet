"""Turning a data config into in-memory tensors, splits and batches."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import torch

from vortexnet.config.schema import DataConfig
from vortexnet.data.cache import csv_header, load_columns
from vortexnet.data.derived import DERIVED

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Split:
    """Features ``x`` and targets ``y`` of one subset, already on the training device."""

    x: torch.Tensor
    y: torch.Tensor

    def __len__(self) -> int:
        return self.x.shape[0]


@dataclass(frozen=True)
class DataBundle:
    train: Split
    val: Split
    test: Split
    features: list[str]
    targets: list[str]
    target_slices: dict[str, slice]
    stats: dict[str, tuple[float, float]]


def load_table(config: DataConfig, columns: list[str]) -> np.ndarray:
    """Load ``columns`` (CSV or derived) as one float32 array, in the given order."""
    available = set(csv_header(config.csv))
    raw: list[str] = []
    for name in columns:
        needed = (name,) if name in available else _sources_of(name, available)
        raw.extend(c for c in needed if c not in raw)

    table = load_columns(config.csv, raw, config.n_rows, config.cache_dir)
    position = {name: i for i, name in enumerate(raw)}
    out = np.empty((table.shape[0], len(columns)), dtype=np.float32)
    for j, name in enumerate(columns):
        if name in position:
            out[:, j] = table[:, position[name]]
        else:
            spec = DERIVED[name]
            out[:, j] = spec.fn(*(table[:, position[s]] for s in spec.sources))
    return out


def _sources_of(name: str, available: set[str]) -> tuple[str, ...]:
    if name not in DERIVED:
        raise KeyError(f"column {name!r} is neither in the CSV nor a registered derived column")
    missing = [s for s in DERIVED[name].sources if s not in available]
    if missing:
        raise KeyError(f"derived column {name!r} needs CSV columns {missing}")
    return DERIVED[name].sources


def split_indices(
    n: int, val_fraction: float, test_fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shuffle ``range(n)`` with ``seed`` and cut it into train, validation and test indices."""
    order = np.random.default_rng(seed).permutation(n)
    n_val = int(round(n * val_fraction))
    n_test = int(round(n * test_fraction))
    n_train = n - n_val - n_test
    if n_train < 1 or n_val < 1:
        raise ValueError(f"split of {n} rows leaves train={n_train}, val={n_val}")
    return order[:n_train], order[n_train : n_train + n_val], order[n_train + n_val :]


def column_stats(table: np.ndarray, names: list[str]) -> dict[str, tuple[float, float]]:
    """Mean and standard deviation of every column."""
    means, stds = table.mean(axis=0), table.std(axis=0)
    return {name: (float(m), float(s)) for name, m, s in zip(names, means, stds, strict=True)}


def load_data(config: DataConfig, device: torch.device | str = "cpu") -> DataBundle:
    """Load the dataset described by ``config`` and place all three splits on ``device``."""
    features = list(config.features)
    targets = [c for group in config.targets for c in group.columns]
    table = load_table(config, features + targets)
    stats = column_stats(table, features + targets)
    for name, (mean, std) in stats.items():
        logger.info("column %-12s mean=%+.4f std=%.4f", name, mean, std)

    target_slices: dict[str, slice] = {}
    start = 0
    for group in config.targets:
        target_slices[group.name] = slice(start, start + len(group.columns))
        start += len(group.columns)

    tensor = torch.from_numpy(table)
    n_features = len(features)

    def make(indices: np.ndarray) -> Split:
        rows = tensor[torch.from_numpy(indices)].to(device)
        return Split(x=rows[:, :n_features], y=rows[:, n_features:])

    train_idx, val_idx, test_idx = split_indices(
        table.shape[0], config.val_fraction, config.test_fraction, config.split_seed
    )
    return DataBundle(
        train=make(train_idx),
        val=make(val_idx),
        test=make(test_idx),
        features=features,
        targets=targets,
        target_slices=target_slices,
        stats=stats,
    )


def batches(
    split: Split,
    batch_size: int,
    shuffle: bool = False,
    generator: torch.Generator | None = None,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Yield ``(x, y)`` batches by indexing the tensors of ``split``.

    With ``shuffle`` the order is a fresh permutation drawn from ``generator`` on every call.
    """
    n = len(split)
    if not shuffle:
        for start in range(0, n, batch_size):
            yield split.x[start : start + batch_size], split.y[start : start + batch_size]
        return
    order = torch.randperm(n, generator=generator).to(split.x.device)
    for start in range(0, n, batch_size):
        index = order[start : start + batch_size]
        yield split.x[index], split.y[index]
