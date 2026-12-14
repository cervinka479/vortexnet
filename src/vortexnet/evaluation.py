"""Evaluation of a trained run on any dataset in the training format.

Whatever a model predicts (residual tensor, shear tensor, both, or the three norms), its
output is first converted to a common set of quantities, so that different kinds of models
are compared on identical metrics:

* tensors, in packed form: ``res_strain`` (6 components), ``res_vort`` (3), ``shear`` (9);
* Frobenius norms: ``res_vort_norm``, ``res_strain_norm``, ``shear_norm``.

A tensor that the model does not predict follows from ``pack(A) = res + shear``. A model
that predicts only norms is evaluated on the norms alone.

Every quantity is reported on three subsets of the data, defined by the reference labels:
``all``, ``vortex`` (non-zero residual vorticity) and ``no_vortex``. The reported values
are ``mse`` (mean squared error per component) and ``relative_rmse``
(``sqrt(sum(error**2) / sum(reference**2))``, undefined where the reference is zero up to
rounding noise).

Vortex detection is reported separately: a point is predicted to lie in a vortex when the
predicted norm of residual vorticity exceeds a threshold, and this is compared with the
reference (``precision``, ``recall``, ``f1``, ``accuracy``) for several thresholds.

The dataset needs the columns ``A_ij`` and ``res_ij`` besides the features of the model.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from vortexnet.config import ExperimentConfig, load_config
from vortexnet.data.dataset import load_table, split_indices
from vortexnet.data.derived import VORT_ZERO_THRESHOLD
from vortexnet.models import build_model, count_parameters
from vortexnet.tdm import (
    A_COLUMNS,
    RES_COLUMNS,
    STRAIN_INDEX,
    VORT_INDEX,
    residual_and_shear,
    tdm_norms,
)
from vortexnet.training import resolve_device

logger = logging.getLogger(__name__)

NORM_COLUMNS = {
    "res_vort": "res_vort_norm",
    "res_strain": "res_strain_norm",
    "shear_norm": "shear_norm",
}
SUBSETS = ("all", "vortex", "no_vortex")
DETECTION_THRESHOLDS = (0.001, 0.003, 0.01, 0.03, 0.1)


def tensor_quantities(res: Tensor, shear: Tensor) -> dict[str, Tensor]:
    """All compared quantities from packed residual and shear tensors of shape ``(n, 9)``."""
    quantities = {
        "res_strain": res[:, STRAIN_INDEX],
        "res_vort": res[:, VORT_INDEX],
        "shear": shear,
    }
    return quantities | tdm_norms(res, shear)


def predicted_quantities(prediction: Tensor, a: Tensor, targets: list[str]) -> dict[str, Tensor]:
    """Convert a model output with target columns ``targets`` to the compared quantities.

    ``a`` is the packed gradient ``A_ij`` in the canonical component order.
    """
    tensors = residual_and_shear(prediction, targets, a)
    if tensors is None:
        norms = {
            quantity: prediction[:, [targets.index(column)]]
            for column, quantity in NORM_COLUMNS.items()
            if column in targets
        }
        if not norms:
            raise ValueError(
                "the model predicts neither a full residual tensor, a full shear tensor, "
                f"nor any of the norms {sorted(NORM_COLUMNS)}"
            )
        return norms
    return tensor_quantities(*tensors)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    x: Tensor,
    a: Tensor,
    res: Tensor,
    targets: list[str],
    batch_size: int = 65536,
    thresholds: tuple[float, ...] = DETECTION_THRESHOLDS,
) -> dict[str, object]:
    """Errors of ``model`` on features ``x`` against the reference residual tensor ``res``.

    Returns ``{"subsets": {subset: {"points": n, quantity: {"mse", "relative_rmse"}}},
    "detection": {threshold: {"precision", "recall", "f1", "accuracy"}}}``. Detection is
    left out when the model does not provide the norm of residual vorticity.
    """
    model.eval()
    error: dict[tuple[str, str], Tensor] = {}
    reference: dict[tuple[str, str], Tensor] = {}
    points = dict.fromkeys(SUBSETS, 0)
    widths: dict[str, int] = {}
    cutoffs = torch.tensor(thresholds, device=x.device)
    hits = torch.zeros(len(thresholds), dtype=torch.long, device=x.device)
    alarms = torch.zeros_like(hits)
    agreements = torch.zeros_like(hits)
    detectable = False

    for start in range(0, len(x), batch_size):
        rows = slice(start, start + batch_size)
        truth = tensor_quantities(res[rows], a[rows] - res[rows])
        predicted = predicted_quantities(model(x[rows]), a[rows], targets)
        vortex = truth["res_vort_norm"][:, 0] > VORT_ZERO_THRESHOLD
        masks = {"all": torch.ones_like(vortex), "vortex": vortex, "no_vortex": ~vortex}
        if "res_vort_norm" in predicted:
            detectable = True
            flagged = predicted["res_vort_norm"] > cutoffs
            hits += (flagged & vortex[:, None]).sum(dim=0)
            alarms += flagged.sum(dim=0)
            agreements += (flagged == vortex[:, None]).sum(dim=0)
        for subset, mask in masks.items():
            points[subset] += int(mask.sum())
            for quantity, value in predicted.items():
                widths[quantity] = value.shape[1]
                key = (subset, quantity)
                squared = ((value - truth[quantity]) ** 2).sum(dim=1).double()
                magnitude = (truth[quantity] ** 2).sum(dim=1).double()
                error[key] = error.get(key, 0) + squared[mask].sum()
                reference[key] = reference.get(key, 0) + magnitude[mask].sum()

    subsets: dict[str, dict[str, object]] = {}
    for subset in SUBSETS:
        subsets[subset] = {"points": points[subset]}
        for quantity, width in widths.items():
            key = (subset, quantity)
            if points[subset] == 0:
                continue
            count = points[subset] * width
            total, scale = error[key].item(), reference[key].item()
            defined = scale / count > VORT_ZERO_THRESHOLD**2
            subsets[subset][quantity] = {
                "mse": total / count,
                "relative_rmse": (total / scale) ** 0.5 if defined else None,
            }
    report: dict[str, object] = {"subsets": subsets}
    if detectable:
        report["detection"] = {
            f"{threshold:g}": _detection_scores(
                hits[i].item(), alarms[i].item(), points["vortex"], agreements[i].item(), len(x)
            )
            for i, threshold in enumerate(thresholds)
        }
    return report


def _detection_scores(
    hits: int, alarms: int, vortex: int, agreements: int, points: int
) -> dict[str, float | None]:
    precision = hits / alarms if alarms else None
    recall = hits / vortex if vortex else None
    f1 = 2 * hits / (alarms + vortex) if alarms + vortex else None
    return {"precision": precision, "recall": recall, "f1": f1, "accuracy": agreements / points}


@torch.no_grad()
def inference_time(model: nn.Module, x: Tensor, batch_size: int = 65536) -> float:
    """Seconds needed to predict one million samples, measured on ``x`` after a warm-up."""
    model.eval()
    model(x[:batch_size])
    _synchronize(x.device)
    started = time.perf_counter()
    for start in range(0, len(x), batch_size):
        model(x[start : start + batch_size])
    _synchronize(x.device)
    return (time.perf_counter() - started) / len(x) * 1e6


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def load_run(directory: Path, device: torch.device) -> tuple[ExperimentConfig, nn.Module]:
    """Rebuild the model of a finished run and load its best weights."""
    config = load_config(directory / "config.yaml")
    model = build_model(config.model, config.n_features, config.n_outputs).to(device)
    model.load_state_dict(torch.load(directory / "best.pt", map_location=device))
    return config, model


def evaluate_run(
    directory: Path,
    csv: Path | None = None,
    n_rows: int | None = None,
    batch_size: int = 65536,
    device: str = "auto",
    save: bool = True,
) -> dict[str, object]:
    """Evaluate the best weights of the run in ``directory``.

    Without ``csv`` the test split of the run's own dataset is used; with ``csv`` all rows
    (or the first ``n_rows``) of that file. The report is written to
    ``<directory>/eval/<label>.json`` where ``label`` is ``test`` or the stem of ``csv``.
    """
    directory = Path(directory)
    target = resolve_device(device)
    config, model = load_run(directory, target)

    features = list(config.data.features)
    if csv is None:
        data_config = config.data
    else:
        data_config = config.data.model_copy(update={"csv": Path(csv), "n_rows": n_rows})
    table = load_table(data_config, features + A_COLUMNS + RES_COLUMNS)
    if csv is None:
        _, _, rows = split_indices(
            len(table), data_config.val_fraction, data_config.test_fraction, data_config.split_seed
        )
        table = table[np.sort(rows)]

    tensor = torch.from_numpy(table).to(target)
    n = len(features)
    x, a, res = tensor[:, :n], tensor[:, n : n + 9], tensor[:, n + 9 :]

    report: dict[str, object] = {
        "run": str(directory),
        "dataset": str(data_config.csv),
        "split": "test" if csv is None else "all",
        "points": len(table),
        "parameters": count_parameters(model),
        "device": str(target),
        "inference_seconds_per_million": inference_time(model, x, batch_size),
    }
    report |= evaluate_model(model, x, a, res, config.data.target_columns, batch_size)
    if save:
        label = "test" if csv is None else Path(csv).stem
        output = directory / "eval" / f"{label}.json"
        output.parent.mkdir(exist_ok=True)
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        logger.info("evaluation written to %s", output)
    return report
