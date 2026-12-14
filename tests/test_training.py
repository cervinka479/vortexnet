import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from vortexnet.config import ExperimentConfig, load_config
from vortexnet.data.derived import TENSOR_SUFFIXES
from vortexnet.training import BestCheckpoint, EarlyStopping, TrainState, fit, run_dir


@pytest.fixture
def config(tmp_path: Path) -> ExperimentConfig:
    rng = np.random.default_rng(0)
    a = rng.uniform(-1, 1, (400, 9))
    res = 0.5 * a
    columns = {f"A_{s}": a[:, i] for i, s in enumerate(TENSOR_SUFFIXES)}
    columns |= {f"res_{s}": res[:, i] for i, s in enumerate(TENSOR_SUFFIXES)}
    csv = tmp_path / "toy.csv"
    pd.DataFrame(columns).to_csv(csv, index=False)
    return ExperimentConfig.model_validate(
        {
            "name": "toy",
            "output_dir": tmp_path / "outputs",
            "data": {
                "csv": csv,
                "features": [f"A_{s}" for s in TENSOR_SUFFIXES],
                "targets": [
                    {"name": "res", "columns": [f"res_{s}" for s in TENSOR_SUFFIXES]},
                    {"name": "shear", "columns": [f"shear_{s}" for s in TENSOR_SUFFIXES]},
                ],
            },
            "model": {"hidden": [16]},
            "loss": {"consistency_weight": 1.0},
            "training": {
                "epochs": 30,
                "batch_size": 64,
                "seed": 3,
                "device": "cpu",
                "optimizer": {"lr": 0.01},
            },
        }
    )


def test_fit_learns_and_writes_run(config: ExperimentConfig) -> None:
    result = fit(config)
    directory = run_dir(config)
    assert result.directory == directory == config.output_dir / "toy" / "seed_3"
    assert {p.name for p in directory.iterdir()} == {
        "config.yaml",
        "history.json",
        "best.pt",
        "metrics.json",
    }
    history = json.loads((directory / "history.json").read_text())
    assert len(history) == 30
    assert history[-1]["val/total"] < 0.1 * history[0]["val/total"]
    assert {"train/res", "train/shear", "train/consistency", "val/total", "lr"} <= set(history[0])
    metrics = json.loads((directory / "metrics.json").read_text())
    assert metrics["val"]["total"] == pytest.approx(min(h["val/total"] for h in history))
    assert set(metrics["test"]) == {"total", "res", "shear", "consistency"}
    assert load_config(directory / "config.yaml") == config


def test_fit_refuses_to_overwrite_finished_run(config: ExperimentConfig) -> None:
    short = config.model_copy(update={"training": config.training.model_copy(update={"epochs": 1})})
    fit(short)
    with pytest.raises(FileExistsError):
        fit(short)
    fit(short, overwrite=True)


def test_fit_is_deterministic_for_a_seed(config: ExperimentConfig) -> None:
    def curve(seed: int) -> list[float]:
        training = config.training.model_copy(update={"epochs": 3, "seed": seed})
        result = fit(config.model_copy(update={"training": training}), save=False)
        return [h["train/total"] for h in result.history]

    assert curve(1) == curve(1)
    assert curve(1) != curve(2)


def test_early_stopping_follows_best_checkpoint() -> None:
    state = TrainState(model=torch.nn.Linear(1, 1), directory=None)
    callbacks = [BestCheckpoint(), EarlyStopping(patience=2)]
    for epoch, value in enumerate([1.0, 0.5, 0.6, 0.7, 0.4], start=1):
        state.epoch = epoch
        state.history.append({"val/total": value})
        for callback in callbacks:
            callback.on_epoch_end(state)
        if state.stop:
            break
    assert (state.epoch, state.best_epoch, state.best_val) == (4, 2, 0.5)


def test_plot_option_writes_training_curves(config: ExperimentConfig) -> None:
    fit(config, plot=True)
    assert (run_dir(config) / "training.pdf").read_bytes().startswith(b"%PDF")
    assert not (run_dir(config) / "training.png").exists()
    assert not list(run_dir(config).glob("*.tmp.*"))


def test_plot_run_redraws_from_history(config: ExperimentConfig) -> None:
    from vortexnet.plotting import plot_run

    fit(config)
    assert plot_run(run_dir(config)) == run_dir(config) / "training.pdf"
    assert plot_run(run_dir(config), "training.png").stat().st_size > 10_000
