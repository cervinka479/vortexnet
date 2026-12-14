"""Training loop, callbacks and the on-disk layout of a run.

A run lives in ``<output_dir>/<name>/seed_<seed>/`` and contains ``config.yaml`` (the resolved
config), ``history.json`` (one record per epoch), ``best.pt`` (weights with the lowest
validation loss) and ``metrics.json`` (final validation and test results). With plotting
enabled it also holds ``training.png`` while the run is in progress (a live preview) and
``training.pdf`` with the final curves once it has finished.
"""

from __future__ import annotations

import json
import logging
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

from vortexnet.config import ExperimentConfig, config_hash, dump_config
from vortexnet.config.schema import OptimizerConfig, SchedulerConfig
from vortexnet.data import DataBundle, Split, batches, load_data
from vortexnet.losses import GroupedLoss
from vortexnet.models import build_model, count_parameters

logger = logging.getLogger(__name__)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU and CUDA) random generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(name: str) -> torch.device:
    """Turn ``auto`` / ``cpu`` / ``cuda`` from a config into a device."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def run_dir(config: ExperimentConfig) -> Path:
    """Directory of the run described by ``config``."""
    return config.output_dir / config.name / f"seed_{config.training.seed}"


def build_optimizer(config: OptimizerConfig, model: nn.Module) -> torch.optim.Optimizer:
    params = model.parameters()
    if config.type == "adam":
        return torch.optim.Adam(params, lr=config.lr, weight_decay=config.weight_decay)
    if config.type == "adamw":
        return torch.optim.AdamW(params, lr=config.lr, weight_decay=config.weight_decay)
    return torch.optim.SGD(params, lr=config.lr, weight_decay=config.weight_decay)


def build_scheduler(
    config: SchedulerConfig | None, optimizer: torch.optim.Optimizer
) -> torch.optim.lr_scheduler.ReduceLROnPlateau | None:
    if config is None:
        return None
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=config.patience, factor=config.factor
    )


# ------------------------------------------------------------------------- callbacks ---


@dataclass
class TrainState:
    """Everything callbacks may read or change during training."""

    model: nn.Module
    directory: Path | None
    epoch: int = 0
    history: list[dict[str, float]] = field(default_factory=list)
    best_val: float = float("inf")
    best_epoch: int = 0
    stop: bool = False

    @property
    def last(self) -> dict[str, float]:
        return self.history[-1]


class Callback:
    """Hook called after every epoch, once the epoch record is in ``state.history``."""

    def on_epoch_end(self, state: TrainState) -> None:
        raise NotImplementedError

    def on_train_end(self, state: TrainState) -> None:
        """Called once after the last epoch."""


class BestCheckpoint(Callback):
    """Track the best validation loss and save the corresponding weights."""

    def __init__(self, min_delta: float = 0.0) -> None:
        self.min_delta = min_delta

    def on_epoch_end(self, state: TrainState) -> None:
        value = state.last["val/total"]
        if value < state.best_val - self.min_delta:
            state.best_val = value
            state.best_epoch = state.epoch
            if state.directory is not None:
                torch.save(state.model.state_dict(), state.directory / "best.pt")


class EarlyStopping(Callback):
    """Stop when the best epoch is more than ``patience`` epochs old. Runs after BestCheckpoint."""

    def __init__(self, patience: int) -> None:
        self.patience = patience

    def on_epoch_end(self, state: TrainState) -> None:
        if state.epoch - state.best_epoch >= self.patience:
            logger.info("early stopping at epoch %d (best was %d)", state.epoch, state.best_epoch)
            state.stop = True


class HistoryWriter(Callback):
    """Rewrite ``history.json`` after every epoch so an interrupted run keeps its curve."""

    def on_epoch_end(self, state: TrainState) -> None:
        if state.directory is not None:
            _write_json(state.directory / "history.json", state.history)


class HistoryPlot(Callback):
    """Redraw ``training.png`` during training, at most once per ``min_interval`` seconds.

    After the last epoch the final curves are written as ``training.pdf`` and the PNG,
    which only serves as a live preview, is removed.
    """

    def __init__(self, title: str, min_interval: float = 2.0) -> None:
        self.title = title
        self.min_interval = min_interval
        self._last = float("-inf")

    def on_epoch_end(self, state: TrainState) -> None:
        if time.perf_counter() - self._last >= self.min_interval:
            self._draw(state)

    def on_train_end(self, state: TrainState) -> None:
        self._draw(state, "training.pdf")
        if state.directory is not None:
            (state.directory / "training.png").unlink(missing_ok=True)

    def _draw(self, state: TrainState, name: str = "training.png") -> None:
        if state.directory is None:
            return
        from vortexnet.plotting import plot_history

        plot_history(state.history, state.directory / name, self.title)
        self._last = time.perf_counter()


class ConsoleLogger(Callback):
    def __init__(self, every: int = 1) -> None:
        self.every = every

    def on_epoch_end(self, state: TrainState) -> None:
        if state.epoch % self.every and not state.stop:
            return
        row = state.last
        logger.info(
            "epoch %4d  train %.3e  val %.3e  best %.3e@%d  lr %.1e  %.2fs",
            state.epoch,
            row["train/total"],
            row["val/total"],
            state.best_val,
            state.best_epoch,
            row["lr"],
            row["seconds"],
        )


# ------------------------------------------------------------------------------ loop ---


def train_epoch(
    model: nn.Module,
    loss_fn: GroupedLoss,
    optimizer: torch.optim.Optimizer,
    split: Split,
    batch_size: int,
    generator: torch.Generator,
) -> dict[str, float]:
    """One pass over ``split`` with parameter updates; returns sample-weighted mean losses."""
    model.train()
    sums: dict[str, torch.Tensor] = {}
    for x, y in batches(split, batch_size, shuffle=True, generator=generator):
        optimizer.zero_grad(set_to_none=True)
        total, parts = loss_fn(model(x), y, x)
        total.backward()
        optimizer.step()
        _accumulate(sums, total.detach(), parts, len(x))
    return {name: (value / len(split)).item() for name, value in sums.items()}


@torch.no_grad()
def evaluate(
    model: nn.Module, loss_fn: GroupedLoss, split: Split, batch_size: int
) -> dict[str, float]:
    """Sample-weighted mean losses on ``split`` without gradient tracking."""
    model.eval()
    sums: dict[str, torch.Tensor] = {}
    for x, y in batches(split, batch_size):
        total, parts = loss_fn(model(x), y, x)
        _accumulate(sums, total, parts, len(x))
    return {name: (value / len(split)).item() for name, value in sums.items()}


def _accumulate(
    sums: dict[str, torch.Tensor], total: torch.Tensor, parts: dict[str, torch.Tensor], n: int
) -> None:
    for name, value in {"total": total, **parts}.items():
        sums[name] = sums.get(name, 0) + value * n


@dataclass(frozen=True)
class TrainResult:
    directory: Path | None
    history: list[dict[str, float]]
    metrics: dict[str, object]


def fit(
    config: ExperimentConfig,
    data: DataBundle | None = None,
    save: bool = True,
    overwrite: bool = False,
    plot: bool = False,
) -> TrainResult:
    """Train the model described by ``config`` and evaluate its best weights.

    ``data`` may be passed to reuse an already loaded dataset across runs. With ``save``
    disabled nothing is written and the final metrics refer to the last epoch. ``plot``
    keeps ``training.png`` in the run directory up to date during training.
    """
    directory = run_dir(config) if save else None
    if directory is not None:
        if (directory / "metrics.json").exists() and not overwrite:
            raise FileExistsError(f"{directory} already holds a finished run; pass overwrite")
        directory.mkdir(parents=True, exist_ok=True)
        dump_config(config, directory / "config.yaml")

    training = config.training
    device = resolve_device(training.device)
    seed_everything(training.seed)
    if data is None:
        data = load_data(config.data, device)

    model = build_model(config.model, config.n_features, config.n_outputs).to(device)
    loss_fn = GroupedLoss(config.loss, config.data)
    optimizer = build_optimizer(training.optimizer, model)
    scheduler = build_scheduler(training.scheduler, optimizer)
    generator = torch.Generator().manual_seed(training.seed)

    stopping = training.early_stopping
    callbacks: list[Callback] = [BestCheckpoint(stopping.min_delta if stopping else 0.0)]
    if stopping is not None:
        callbacks.append(EarlyStopping(stopping.patience))
    callbacks += [HistoryWriter(), ConsoleLogger()]
    if plot:
        callbacks.append(HistoryPlot(f"{config.name} / seed {training.seed}"))

    n_params = count_parameters(model)
    logger.info(
        "run %s  hash %s  device %s  params %d  train/val/test %d/%d/%d",
        config.name,
        config_hash(config),
        device,
        n_params,
        len(data.train),
        len(data.val),
        len(data.test),
    )

    state = TrainState(model=model, directory=directory)
    started = time.perf_counter()
    for epoch in range(1, training.epochs + 1):
        epoch_started = time.perf_counter()
        train = train_epoch(model, loss_fn, optimizer, data.train, training.batch_size, generator)
        val = evaluate(model, loss_fn, data.val, training.batch_size)
        record = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"]}
        record |= {f"train/{k}": v for k, v in train.items()}
        record |= {f"val/{k}": v for k, v in val.items()}
        record["seconds"] = time.perf_counter() - epoch_started
        if scheduler is not None:
            scheduler.step(val["total"])

        state.epoch = epoch
        state.history.append(record)
        for callback in callbacks:
            callback.on_epoch_end(state)
        if state.stop:
            break
    for callback in callbacks:
        callback.on_train_end(state)

    if directory is not None:
        model.load_state_dict(torch.load(directory / "best.pt", map_location=device))
    metrics: dict[str, object] = {
        "name": config.name,
        "seed": training.seed,
        "config_hash": config_hash(config),
        "parameters": n_params,
        "epochs_run": state.epoch,
        "best_epoch": state.best_epoch,
        "train_seconds": time.perf_counter() - started,
        "val": evaluate(model, loss_fn, data.val, training.batch_size),
        "test": evaluate(model, loss_fn, data.test, training.batch_size) if len(data.test) else {},
    }
    if directory is not None:
        _write_json(directory / "metrics.json", metrics)
    return TrainResult(directory=directory, history=state.history, metrics=metrics)


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
