"""Loss functions: element-wise base losses, per-group weighting, consistency penalty."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor

from vortexnet.config.schema import DataConfig, LossConfig
from vortexnet.data.derived import TENSOR_SUFFIXES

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
    """Weighted sum of per-group mean losses, plus an optional consistency penalty.

    Calling it returns ``(total, parts)``. ``total`` is the scalar to backpropagate;
    ``parts`` maps each group name (and ``"consistency"`` when enabled) to its detached,
    unweighted value for logging.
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

    def __call__(
        self, prediction: Tensor, target: Tensor, features: Tensor
    ) -> tuple[Tensor, dict[str, Tensor]]:
        errors = self.elementwise(prediction, target)
        total = prediction.new_zeros(())
        parts: dict[str, Tensor] = {}
        for name, columns in self.slices.items():
            value = errors[:, columns].mean()
            total = total + self.weights[name] * value
            parts[name] = value.detach()
        if self.consistency is not None:
            value = self.consistency(prediction, features)
            total = total + self.consistency_weight * value
            parts["consistency"] = value.detach()
        return total, parts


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
