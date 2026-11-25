"""Registry of columns computed from other columns at load time.

A derived column is addressed by name in a config exactly like a CSV column. Register one
with :func:`register`; the loader reads its source columns and calls the function.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

TENSOR_SUFFIXES = ("11", "21", "31", "12", "22", "32", "13", "23", "33")


@dataclass(frozen=True)
class DerivedColumn:
    sources: tuple[str, ...]
    fn: Callable[..., np.ndarray]


DERIVED: dict[str, DerivedColumn] = {}


def register(name: str, sources: tuple[str, ...], fn: Callable[..., np.ndarray]) -> None:
    """Make ``name`` available as a column computed by ``fn(*source_arrays)``."""
    if name in DERIVED:
        raise ValueError(f"derived column {name!r} is already registered")
    DERIVED[name] = DerivedColumn(sources, fn)


for _suffix in TENSOR_SUFFIXES:
    register(f"shear_{_suffix}", (f"A_{_suffix}", f"res_{_suffix}"), np.subtract)

VORT_ZERO_THRESHOLD = 1e-6


def vort_zero(r21: np.ndarray, r31: np.ndarray, r32: np.ndarray) -> np.ndarray:
    norm = np.sqrt(2 * (r21**2 + r31**2 + r32**2))
    return (norm < VORT_ZERO_THRESHOLD).astype(np.float32)


register("vort_zero", sources=("res_21", "res_31", "res_32"), fn=vort_zero)
