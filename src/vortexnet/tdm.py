"""Packed tensors of the triple decomposition: column names, norms and the identity.

A packed tensor holds nine values in the component order ``11, 21, 31, 12, 22, 32, 13, 23,
33``: the symmetric part on and above the diagonal, the antisymmetric part below it.
The decomposition satisfies ``pack(A) = res + shear`` component by component.
"""

from __future__ import annotations

import torch
from torch import Tensor

from vortexnet.data.derived import TENSOR_SUFFIXES

A_COLUMNS = [f"A_{s}" for s in TENSOR_SUFFIXES]
RES_COLUMNS = [f"res_{s}" for s in TENSOR_SUFFIXES]
SHEAR_COLUMNS = [f"shear_{s}" for s in TENSOR_SUFFIXES]
STRAIN_INDEX = [TENSOR_SUFFIXES.index(s) for s in ("11", "22", "33", "12", "13", "23")]
VORT_INDEX = [TENSOR_SUFFIXES.index(s) for s in ("21", "31", "32")]


def tdm_norms(res: Tensor, shear: Tensor, eps: float = 0.0) -> dict[str, Tensor]:
    """Frobenius norms of residual vorticity, residual strain and shear from packed tensors.

    Same formulas as ``valib_triple_decomposition``; each value has shape ``(n, 1)``.
    A positive ``eps`` is added under the square roots to keep gradients finite at zero.
    """
    r, s = res, shear
    res_vort = torch.sqrt(2 * (r[:, 1] ** 2 + r[:, 2] ** 2 + r[:, 5] ** 2) + eps)
    res_strain = torch.sqrt(
        2 * (r[:, 3] ** 2 + r[:, 6] ** 2 + r[:, 7] ** 2)
        + r[:, 0] ** 2
        + r[:, 4] ** 2
        + r[:, 8] ** 2
        + eps
    )
    shear_norm = torch.sqrt(
        s[:, 0] ** 2
        + s[:, 4] ** 2
        + s[:, 8] ** 2
        + 2 * (s[:, 3] ** 2 + s[:, 6] ** 2 + s[:, 7] ** 2)
        + 2 * (s[:, 1] ** 2 + s[:, 2] ** 2 + s[:, 5] ** 2)
        + eps
    )
    return {
        "res_vort_norm": res_vort[:, None],
        "res_strain_norm": res_strain[:, None],
        "shear_norm": shear_norm[:, None],
    }


def select(values: Tensor, names: list[str], columns: list[str]) -> Tensor | None:
    """Columns ``columns`` of ``values`` (named by ``names``), or ``None`` if any is missing."""
    if not all(column in names for column in columns):
        return None
    return values[:, [names.index(column) for column in columns]]


def residual_and_shear(values: Tensor, names: list[str], a: Tensor) -> tuple[Tensor, Tensor] | None:
    """Packed residual and shear tensors contained in ``values`` (named by ``names``).

    A tensor that is not present follows from ``pack(A) = res + shear`` with the packed
    gradient ``a``. Returns ``None`` when neither tensor is complete.
    """
    res = select(values, names, RES_COLUMNS)
    shear = select(values, names, SHEAR_COLUMNS)
    if res is None and shear is None:
        return None
    if res is None:
        res = a - shear
    if shear is None:
        shear = a - res
    return res, shear
