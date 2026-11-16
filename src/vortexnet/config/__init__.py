"""Configuration: pydantic schema plus YAML loading with inheritance and overrides."""

from vortexnet.config.loading import dump_config, load_config
from vortexnet.config.schema import (
    DataConfig,
    EarlyStoppingConfig,
    ExperimentConfig,
    LossConfig,
    ModelConfig,
    OptimizerConfig,
    SchedulerConfig,
    TargetGroup,
    TrainingConfig,
    config_hash,
)

__all__ = [
    "DataConfig",
    "EarlyStoppingConfig",
    "ExperimentConfig",
    "LossConfig",
    "ModelConfig",
    "OptimizerConfig",
    "SchedulerConfig",
    "TargetGroup",
    "TrainingConfig",
    "config_hash",
    "dump_config",
    "load_config",
]
