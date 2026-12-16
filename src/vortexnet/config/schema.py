"""Experiment configuration schema.

All sizes derived from the data (feature count, output width) are properties rather than
fields, so a config never carries information that can disagree with itself.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    model_validator,
)


def _forward_slashes(value: object) -> object:
    return value.replace("\\", "/") if isinstance(value, str) else value


PortablePath = Annotated[
    Path,
    BeforeValidator(_forward_slashes),
    PlainSerializer(lambda path: path.as_posix(), return_type=str, when_used="json"),
]
"""A path stored with forward slashes, so configs written on Windows load on Linux and back."""


class StrictModel(BaseModel):
    """Base for all config models: unknown keys are errors, instances are immutable."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class TargetGroup(StrictModel):
    """A named set of target columns that is predicted and weighted together."""

    name: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_]*$")
    columns: list[str] = Field(min_length=1)
    weight: float = Field(default=1.0, gt=0)


class DataConfig(StrictModel):
    csv: PortablePath
    features: list[str] = Field(min_length=1)
    targets: list[TargetGroup] = Field(min_length=1)
    n_rows: int | None = Field(default=None, ge=1)
    val_fraction: float = Field(default=0.1, gt=0, lt=1)
    test_fraction: float = Field(default=0.1, ge=0, lt=1)
    split_seed: int = 0
    cache_dir: PortablePath | None = None

    @property
    def target_columns(self) -> list[str]:
        return [c for g in self.targets for c in g.columns]

    @property
    def target_slices(self) -> dict[str, slice]:
        """Position of every target group inside the concatenated target tensor."""
        slices: dict[str, slice] = {}
        start = 0
        for group in self.targets:
            slices[group.name] = slice(start, start + len(group.columns))
            start += len(group.columns)
        return slices

    @model_validator(mode="after")
    def _check_columns_and_splits(self) -> DataConfig:
        names = [g.name for g in self.targets]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate target group names: {names}")
        target_cols = [c for g in self.targets for c in g.columns]
        if len(set(target_cols)) != len(target_cols):
            raise ValueError("a column appears in more than one target group")
        overlap = set(self.features) & set(target_cols)
        if overlap:
            raise ValueError(f"columns used as both feature and target: {sorted(overlap)}")
        if self.val_fraction + self.test_fraction >= 1:
            raise ValueError("val_fraction + test_fraction must be < 1")
        return self


class ModelConfig(StrictModel):
    type: Literal["mlp"] = "mlp"
    hidden: list[int] = Field(min_length=1)
    activation: Literal["relu", "gelu", "silu", "tanh"] = "relu"
    dropout: float = Field(default=0.0, ge=0, lt=1)

    @model_validator(mode="after")
    def _check_hidden(self) -> ModelConfig:
        if any(h < 1 for h in self.hidden):
            raise ValueError(f"hidden layer sizes must be >= 1, got {self.hidden}")
        return self


class LossConfig(StrictModel):
    type: Literal["mse", "huber"] = "mse"
    consistency_weight: float = Field(default=0.0, ge=0)
    norm_weight: float = Field(default=0.0, ge=0)
    weighting: Literal["none", "relative", "vortex"] = "none"
    relative_floor: float = Field(default=0.02, gt=0)
    vortex_weight: float = Field(default=4.0, gt=0)


class OptimizerConfig(StrictModel):
    type: Literal["adam", "adamw", "sgd"] = "adam"
    lr: float = Field(default=1e-3, gt=0)
    weight_decay: float = Field(default=0.0, ge=0)


class SchedulerConfig(StrictModel):
    type: Literal["plateau"] = "plateau"
    patience: int = Field(default=5, ge=1)
    factor: float = Field(default=0.5, gt=0, lt=1)


class EarlyStoppingConfig(StrictModel):
    patience: int = Field(default=10, ge=1)
    min_delta: float = Field(default=0.0, ge=0)


class TrainingConfig(StrictModel):
    epochs: int = Field(ge=1)
    batch_size: int = Field(ge=1)
    seed: int = 42
    device: Literal["auto", "cpu", "cuda"] = "auto"
    optimizer: OptimizerConfig = OptimizerConfig()
    scheduler: SchedulerConfig | None = None
    early_stopping: EarlyStoppingConfig | None = None


class ExperimentConfig(StrictModel):
    """Fully resolved configuration of one training run."""

    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    output_dir: PortablePath = Path("outputs")
    data: DataConfig
    model: ModelConfig
    loss: LossConfig = LossConfig()
    training: TrainingConfig

    @property
    def n_features(self) -> int:
        return len(self.data.features)

    @property
    def n_outputs(self) -> int:
        return sum(len(g.columns) for g in self.data.targets)

    @property
    def target_columns(self) -> list[str]:
        return self.data.target_columns


def config_hash(config: ExperimentConfig, length: int = 12) -> str:
    """Short, stable identifier of a resolved config (sha256 of its canonical JSON)."""
    payload = config.model_dump_json().encode()
    return hashlib.sha256(payload).hexdigest()[:length]
