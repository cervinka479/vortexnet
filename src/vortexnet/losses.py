"""Loss functions: element-wise base losses, per-group and per-sample weighting, physics-based
penalties."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor

from vortexnet.config.schema import DataConfig, LossConfig
from vortexnet.data.derived import TENSOR_SUFFIXES
from vortexnet.tdm import A_COLUMNS, VORT_INDEX, residual_and_shear, tdm_norms

ElementwiseLoss = Callable[[Tensor, Tensor], Tensor]
LOSSES: dict[str, ElementwiseLoss] = {}


def register_loss(name: str) -> Callable[[ElementwiseLoss], ElementwiseLoss]:
    """Decorator that makes an element-wise loss selectable as ``loss.type`` in a config.

    The function receives ``(prediction, target)`` and returns a tensor of the same shape.
    """

    def decorator(fn: ElementwiseLoss) -> ElementwiseLoss:
        if name in LOSSES:
            raise ValueError(f"loss {name!r} is already registered")
        LOSSES[name] = fn
        return fn

    return decorator


@register_loss("mse")
def squared_error(prediction: Tensor, target: Tensor) -> Tensor:
    return (prediction - target) ** 2


@register_loss("huber")
def huber_loss(prediction: Tensor, target: Tensor) -> Tensor:
    return torch.nn.functional.huber_loss(prediction, target, reduction="none")


class GroupedLoss:
    """Weighted sum of per-group mean losses, plus optional consistency and norm penalties.

    Calling it returns ``(total, parts)``. ``total`` is the scalar to backpropagate;
    ``parts`` maps each group name (and ``"consistency"`` / ``"norms"`` when enabled) to its
    detached value before the group weight is applied, for logging.

    ``loss.weighting`` replaces the plain mean over samples of each group by a weighted mean
    (see ``RelativeWeights`` and ``VortexWeights``); the penalties are not affected.
    """

    def __init__(self, loss: LossConfig, data: DataConfig) -> None:
        if loss.type not in LOSSES:
            raise KeyError(f"unknown loss type {loss.type!r}; registered: {sorted(LOSSES)}")
        self.elementwise = LOSSES[loss.type]
        self.slices = data.target_slices
        self.weights = {group.name: group.weight for group in data.targets}
        self.consistency_weight = loss.consistency_weight
        self.consistency = (
            ConsistencyPenalty(data.features, data.target_columns)
            if loss.consistency_weight > 0
            else None
        )
        self.sample_weights = build_sample_weights(loss, data)
        self.norm_weight = loss.norm_weight
        self.norms = (
            NormPenalty(data.features, data.target_columns) if loss.norm_weight > 0 else None
        )

    def __call__(
        self, prediction: Tensor, target: Tensor, features: Tensor
    ) -> tuple[Tensor, dict[str, Tensor]]:
        errors = self.elementwise(prediction, target)
        total = prediction.new_zeros(())
        parts: dict[str, Tensor] = {}
        shared = self.sample_weights.shared(target, features) if self.sample_weights else None
        for name, columns in self.slices.items():
            value = self._group_mean(errors[:, columns], target[:, columns], shared)
            total = total + self.weights[name] * value
            parts[name] = value.detach()
        if self.consistency is not None:
            value = self.consistency(prediction, features)
            total = total + self.consistency_weight * value
            parts["consistency"] = value.detach()
        if self.norms is not None:
            value = self.norms(prediction, target, features)
            total = total + self.norm_weight * value
            parts["norms"] = value.detach()
        return total, parts

    def _group_mean(self, errors: Tensor, target: Tensor, shared: Tensor | None) -> Tensor:
        if self.sample_weights is None:
            return errors.mean()
        weights = self.sample_weights.group(target, shared)
        return (weights * errors.mean(dim=1)).sum() / weights.sum()


class RelativeWeights:
    """Per-sample weights ``1 / (mean(target²) + floor²)`` within each target group.

    Turns the squared error of a group into a relative one: samples whose target is small
    in that group count more. ``floor`` bounds the weight where the target vanishes.
    """

    def __init__(self, floor: float) -> None:
        self.floor = floor

    def shared(self, target: Tensor, features: Tensor) -> None:
        return None

    def group(self, target: Tensor, shared: None) -> Tensor:
        return 1.0 / (target.pow(2).mean(dim=1) + self.floor**2)


class VortexWeights:
    """Weight ``vortex_weight`` for samples with non-zero residual vorticity, 1 otherwise.

    The same weights apply to every target group. Needs the nine ``A_ij`` among the features
    and a full residual or shear tensor among the targets.
    """

    ZERO = 1e-6

    def __init__(self, weight: float, features: list[str], targets: list[str]) -> None:
        missing = [name for name in A_COLUMNS if name not in features]
        if missing:
            raise ValueError(f"vortex weighting needs {missing} among the features")
        if residual_and_shear(torch.zeros(1, len(targets)), targets, torch.zeros(1, 9)) is None:
            raise ValueError(
                "vortex weighting needs a full residual or shear tensor among the targets"
            )
        self.weight = weight
        self.a_index = [features.index(name) for name in A_COLUMNS]
        self.targets = targets

    def shared(self, target: Tensor, features: Tensor) -> Tensor:
        res, _ = residual_and_shear(target, self.targets, features[:, self.a_index])
        vortex = res[:, VORT_INDEX].abs().amax(dim=1) > self.ZERO
        return torch.where(vortex, self.weight, 1.0)

    def group(self, target: Tensor, shared: Tensor) -> Tensor:
        return shared


def build_sample_weights(
    loss: LossConfig, data: DataConfig
) -> RelativeWeights | VortexWeights | None:
    """Per-sample weighting selected by ``loss.weighting``; ``None`` for a plain mean."""
    if loss.weighting == "relative":
        return RelativeWeights(loss.relative_floor)
    if loss.weighting == "vortex":
        return VortexWeights(loss.vortex_weight, data.features, data.target_columns)
    return None


class ConsistencyPenalty:
    """Mean squared violation of ``pack(A) = res + shear`` by the predicted tensors.

    Needs the nine ``A_ij`` among the features and the nine ``res_ij`` and ``shear_ij``
    among the targets, in any order and any grouping.
    """

    def __init__(self, features: list[str], targets: list[str]) -> None:
        self.a_index = self._indices("A", features, "features")
        self.res_index = self._indices("res", targets, "targets")
        self.shear_index = self._indices("shear", targets, "targets")

    @staticmethod
    def _indices(prefix: str, names: list[str], where: str) -> list[int]:
        wanted = [f"{prefix}_{suffix}" for suffix in TENSOR_SUFFIXES]
        missing = [name for name in wanted if name not in names]
        if missing:
            raise ValueError(f"consistency penalty needs {missing} among the {where}")
        return [names.index(name) for name in wanted]

    def __call__(self, prediction: Tensor, features: Tensor) -> Tensor:
        violation = (
            features[:, self.a_index]
            - prediction[:, self.res_index]
            - prediction[:, self.shear_index]
        )
        return torch.mean(violation**2)


class NormPenalty:
    """Mean squared error of the three Frobenius norms implied by the predicted tensors.

    The norms of residual vorticity, residual strain and shear are computed from the
    predicted tensors and from the target tensors and compared. Needs the nine ``A_ij``
    among the features and a full residual or shear tensor among the targets; the missing
    tensor follows from ``pack(A) = res + shear``.
    """

    EPS = 1e-12

    def __init__(self, features: list[str], targets: list[str]) -> None:
        missing = [name for name in A_COLUMNS if name not in features]
        if missing:
            raise ValueError(f"norm penalty needs {missing} among the features")
        self.a_index = [features.index(name) for name in A_COLUMNS]
        self.targets = targets
        if residual_and_shear(torch.zeros(1, len(targets)), targets, torch.zeros(1, 9)) is None:
            raise ValueError("norm penalty needs a full residual or shear tensor among the targets")

    def __call__(self, prediction: Tensor, target: Tensor, features: Tensor) -> Tensor:
        a = features[:, self.a_index]
        predicted = tdm_norms(*residual_and_shear(prediction, self.targets, a), eps=self.EPS)
        reference = tdm_norms(*residual_and_shear(target, self.targets, a), eps=self.EPS)
        errors = [(predicted[name] - reference[name]) ** 2 for name in predicted]
        return torch.cat(errors, dim=1).mean()
