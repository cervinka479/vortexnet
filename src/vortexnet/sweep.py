"""Running a grid of experiments described by a sweep file and tabulating the results.

A sweep file names one or more experiment configs, fixed overrides and a grid of override
values. Every combination becomes one run; finished runs are skipped, so an interrupted
sweep can simply be started again. Results go to ``<output_dir>/sweeps/<name>/``:
``runs.csv`` (one row per run) and ``summary.csv`` (mean and std over seeds).
"""

from __future__ import annotations

import itertools
import json
import logging
import re
import shutil
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from pydantic import Field

from vortexnet.config import ExperimentConfig
from vortexnet.config.loading import load_raw, set_path
from vortexnet.config.schema import StrictModel
from vortexnet.data import DataBundle, load_data
from vortexnet.training import fit, resolve_device, run_dir

logger = logging.getLogger(__name__)

SEED_KEY = "training.seed"


class SweepConfig(StrictModel):
    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    configs: list[Path] = Field(min_length=1)
    set: dict[str, Any] = {}
    grid: dict[str, list[Any]] = {}


def load_sweep(path: Path) -> SweepConfig:
    """Read a sweep file; config paths in it are relative to the file itself."""
    path = Path(path)
    sweep = SweepConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    resolved = [(path.parent / config).resolve() for config in sweep.configs]
    return sweep.model_copy(update={"configs": resolved})


def slug(value: Any) -> str:
    """Compact, filesystem-safe rendering of an override value for use in run names."""
    text = "x".join(str(v) for v in value) if isinstance(value, list) else str(value)
    return re.sub(r"[^A-Za-z0-9_.-]+", "", text)


def expand(sweep: SweepConfig) -> list[tuple[ExperimentConfig, dict[str, Any]]]:
    """All runs of a sweep as ``(config, grid_values)`` pairs.

    Grid axes other than the seed are appended to the experiment name, e.g.
    ``tdm_res-hidden64x64``, so every combination gets its own run directory.
    """
    keys = list(sweep.grid)
    runs: list[tuple[ExperimentConfig, dict[str, Any]]] = []
    for config_path in sweep.configs:
        for values in itertools.product(*(sweep.grid[key] for key in keys)):
            point = dict(zip(keys, values, strict=True))
            raw = load_raw(config_path)
            for key, value in {**sweep.set, **point}.items():
                set_path(raw, key.split("."), value)
            suffix = "".join(
                f"-{key.rsplit('.', 1)[-1]}{slug(value)}"
                for key, value in point.items()
                if key != SEED_KEY
            )
            raw["name"] = f"{raw['name']}{suffix}"
            runs.append((ExperimentConfig.model_validate(raw), point))

    directories = [run_dir(config) for config, _ in runs]
    if len(set(directories)) != len(directories):
        raise ValueError("sweep produces duplicate run directories; check names and grid values")
    return runs


def run_sweep(sweep: SweepConfig, source: Path | None = None, plot: bool = False) -> Path:
    """Execute all runs of ``sweep`` sequentially and write the result tables.

    Returns the sweep directory. ``source`` is the sweep file, copied there for reference.
    ``plot`` keeps ``training.png`` of the run in progress up to date.
    """
    runs = expand(sweep)
    directory = runs[0][0].output_dir / "sweeps" / sweep.name
    directory.mkdir(parents=True, exist_ok=True)
    if source is not None:
        shutil.copyfile(source, directory / "sweep.yaml")

    datasets: dict[str, DataBundle] = {}
    rows: list[dict[str, Any]] = []
    for index, (config, point) in enumerate(runs, start=1):
        metrics_file = run_dir(config) / "metrics.json"
        if metrics_file.exists():
            logger.info("[%d/%d] %s: finished, skipping", index, len(runs), run_dir(config))
            metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        else:
            logger.info("[%d/%d] %s", index, len(runs), run_dir(config))
            device = resolve_device(config.training.device)
            key = f"{device}|{config.data.model_dump_json()}"
            if key not in datasets:
                datasets[key] = load_data(config.data, device)
            metrics = fit(config, data=datasets[key], plot=plot).metrics
        rows.append(_row(config, point, metrics))
        write_tables(rows, list(sweep.grid), directory)
    return directory


def _row(config: ExperimentConfig, point: dict[str, Any], metrics: dict[str, Any]) -> dict:
    row: dict[str, Any] = {"name": config.name, "seed": config.training.seed}
    row |= {key: slug(value) for key, value in point.items() if key != SEED_KEY}
    row |= {k: metrics[k] for k in ("parameters", "best_epoch", "epochs_run", "train_seconds")}
    for split in ("val", "test"):
        row |= {f"{split}/{k}": v for k, v in metrics[split].items()}
    return row


def write_tables(rows: list[dict[str, Any]], grid_keys: list[str], directory: Path) -> None:
    """Write ``runs.csv`` and the per-configuration ``summary.csv`` (mean, std, run count)."""
    runs = pd.DataFrame(rows)
    runs.to_csv(directory / "runs.csv", index=False)

    group_by = ["name", *(k for k in grid_keys if k != SEED_KEY), "parameters"]
    measured = [c for c in runs.columns if c not in group_by and c != "seed"]
    grouped = runs.groupby(group_by, sort=False, dropna=False)[measured]
    summary = grouped.agg(["mean", "std"])
    summary.columns = [f"{column}_{stat}" for column, stat in summary.columns]
    summary.insert(0, "runs", grouped.size())
    summary.reset_index().to_csv(directory / "summary.csv", index=False)
