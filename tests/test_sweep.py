from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from vortexnet.data.derived import TENSOR_SUFFIXES
from vortexnet.sweep import expand, load_sweep, run_sweep, slug


@pytest.fixture
def sweep_file(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    a = rng.uniform(-1, 1, (200, 9))
    columns = {f"A_{s}": a[:, i] for i, s in enumerate(TENSOR_SUFFIXES)}
    columns |= {f"res_{s}": 0.5 * a[:, i] for i, s in enumerate(TENSOR_SUFFIXES)}
    pd.DataFrame(columns).to_csv(tmp_path / "toy.csv", index=False)
    experiment = {
        "name": "toy",
        "output_dir": str(tmp_path / "outputs"),
        "data": {
            "csv": str(tmp_path / "toy.csv"),
            "features": [f"A_{s}" for s in TENSOR_SUFFIXES],
            "targets": [{"name": "res", "columns": [f"res_{s}" for s in TENSOR_SUFFIXES]}],
        },
        "model": {"hidden": [8]},
        "training": {"epochs": 2, "batch_size": 64, "device": "cpu"},
    }
    (tmp_path / "toy.yaml").write_text(yaml.safe_dump(experiment), encoding="utf-8")
    sweep = {
        "name": "widths",
        "configs": ["toy.yaml"],
        "set": {"training.optimizer.lr": 0.01},
        "grid": {"model.hidden": [[4], [8, 8]], "training.seed": [1, 2]},
    }
    path = tmp_path / "sweep.yaml"
    path.write_text(yaml.safe_dump(sweep), encoding="utf-8")
    return path


def test_slug() -> None:
    assert slug([64, 64]) == "64x64"
    assert slug(0.001) == "0.001"
    assert slug("re lu/") == "relu"


def test_expand_builds_named_validated_runs(sweep_file: Path) -> None:
    runs = expand(load_sweep(sweep_file))
    assert [(c.name, c.training.seed) for c, _ in runs] == [
        ("toy-hidden4", 1),
        ("toy-hidden4", 2),
        ("toy-hidden8x8", 1),
        ("toy-hidden8x8", 2),
    ]
    assert all(c.training.optimizer.lr == 0.01 for c, _ in runs)
    assert runs[2][0].model.hidden == [8, 8]


def test_run_sweep_writes_tables_and_resumes(sweep_file: Path) -> None:
    sweep = load_sweep(sweep_file)
    directory = run_sweep(sweep, source=sweep_file)
    runs = pd.read_csv(directory / "runs.csv")
    summary = pd.read_csv(directory / "summary.csv")
    assert (directory / "sweep.yaml").exists()
    assert len(runs) == 4 and len(summary) == 2
    assert list(summary["runs"]) == [2, 2]
    assert {"test/total_mean", "test/total_std", "model.hidden", "parameters"} <= set(summary)
    first = runs[runs["name"] == "toy-hidden4"]["test/total"]
    assert summary["test/total_mean"][0] == pytest.approx(first.mean())

    marker = directory.parent.parent / "toy-hidden4" / "seed_1" / "history.json"
    before = marker.stat().st_mtime_ns
    run_sweep(sweep)
    assert marker.stat().st_mtime_ns == before
    pd.testing.assert_frame_equal(pd.read_csv(directory / "runs.csv"), runs)
