import pytest
from pydantic import ValidationError

from vortexnet.config import ExperimentConfig, config_hash

MINIMAL = {
    "name": "t",
    "data": {
        "csv": "data.csv",
        "features": ["a", "b"],
        "targets": [{"name": "y", "columns": ["y1", "y2", "y3"]}],
    },
    "model": {"hidden": [8]},
    "training": {"epochs": 1, "batch_size": 2},
}


def with_(**changes) -> dict:
    cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in MINIMAL.items()}
    for key, value in changes.items():
        section, _, field = key.partition("__")
        if field:
            cfg[section][field] = value
        else:
            cfg[section] = value
    return cfg


def test_minimal_config_validates_and_derives_sizes() -> None:
    cfg = ExperimentConfig.model_validate(MINIMAL)
    assert cfg.n_features == 2
    assert cfg.n_outputs == 3
    assert cfg.target_columns == ["y1", "y2", "y3"]
    assert cfg.training.optimizer.lr == 1e-3
    assert cfg.training.scheduler is None


def test_unknown_key_is_rejected() -> None:
    with pytest.raises(ValidationError, match="extra_forbidden"):
        ExperimentConfig.model_validate(with_(training__log_file="x.log"))


def test_config_is_frozen() -> None:
    cfg = ExperimentConfig.model_validate(MINIMAL)
    with pytest.raises(ValidationError):
        cfg.name = "other"  # type: ignore[misc]


@pytest.mark.parametrize(
    "changes",
    [
        {"model__activation": "Relu"},
        {"model__dropout": 1.0},
        {"model__hidden": [64, 0]},
        {"training__epochs": 0},
        {"data__val_fraction": 0.6, "data__test_fraction": 0.5},
        {"data__features": ["a", "y1"]},
        {"name": "has space"},
    ],
)
def test_invalid_values_are_rejected(changes: dict) -> None:
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(with_(**changes))


def test_duplicate_target_group_names_are_rejected() -> None:
    targets = [
        {"name": "y", "columns": ["y1"]},
        {"name": "y", "columns": ["y2"]},
    ]
    with pytest.raises(ValidationError, match="duplicate"):
        ExperimentConfig.model_validate(with_(data__targets=targets))


def test_hash_is_stable_and_sensitive() -> None:
    a = ExperimentConfig.model_validate(MINIMAL)
    b = ExperimentConfig.model_validate(MINIMAL)
    c = ExperimentConfig.model_validate(with_(training__seed=7))
    assert config_hash(a) == config_hash(b)
    assert config_hash(a) != config_hash(c)
    assert len(config_hash(a)) == 12


def test_paths_are_portable_between_platforms() -> None:
    posix = ExperimentConfig.model_validate(with_(data__csv="data/sub/file.csv"))
    windows = ExperimentConfig.model_validate(with_(data__csv="data\\sub\\file.csv"))
    assert windows.data.csv == posix.data.csv
    assert windows.model_dump(mode="json")["data"]["csv"] == "data/sub/file.csv"
    assert config_hash(windows) == config_hash(posix)
