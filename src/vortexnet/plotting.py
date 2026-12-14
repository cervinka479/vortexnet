"""Figures drawn from the structured outputs of a run."""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TRAIN_COLOR = "#257de0"
VAL_COLOR = "#f47230"
GROUP_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2")
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
STYLE = {
    "font.size": 9,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": TEXT,
    "axes.titlesize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": TEXT,
    "legend.frameon": False,
}


def plot_history(history: list[dict[str, float]], path: Path, title: str = "") -> None:
    """Draw the training curves of a run and write them to ``path``.

    Three panels share the epoch axis: total training and validation loss with the best
    epoch marked, validation loss of every target group (training loss dashed), and the
    learning rate. The format follows the suffix of ``path`` (``.png``, ``.pdf``, ``.svg``).
    The file is replaced atomically, so a viewer never sees a partial image.
    """
    if not history:
        return
    epochs = [row["epoch"] for row in history]
    groups = sorted(
        key.removeprefix("val/")
        for key in history[0]
        if key.startswith("val/") and key != "val/total"
    )
    val_total = [row["val/total"] for row in history]
    best = min(range(len(history)), key=val_total.__getitem__)

    with plt.rc_context(STYLE):
        fig, (total, parts, rate) = plt.subplots(
            3, 1, figsize=(7.5, 7.5), sharex=True, height_ratios=(3, 3, 1.2), layout="constrained"
        )
        total.plot(
            epochs, [r["train/total"] for r in history], color=TRAIN_COLOR, lw=1.5, label="train"
        )
        total.plot(epochs, val_total, color=VAL_COLOR, lw=1.5, label="validation")
        total.plot(epochs[best], val_total[best], "o", color=VAL_COLOR, ms=6, mec="white", mew=1.5)
        total.set_title(
            f"best validation {val_total[best]:.3e} at epoch {epochs[best]}",
            loc="right",
            color=MUTED,
        )
        total.set_ylabel("total loss")
        total.set_title(title, loc="left")

        for group, color in zip(groups, GROUP_COLORS, strict=False):
            parts.plot(
                epochs, [r[f"val/{group}"] for r in history], color=color, lw=1.5, label=group
            )
            parts.plot(epochs, [r[f"train/{group}"] for r in history], color=color, lw=1, ls="--")
        parts.set_ylabel("loss per group\n(validation solid, train dashed)")

        rate.plot(epochs, [r["lr"] for r in history], color=MUTED, lw=1.5, drawstyle="steps-post")
        rate.set_ylabel("learning rate")
        rate.set_xlabel(f"epoch ({history[-1]['seconds']:.1f} s per epoch)")

        for ax in (total, parts, rate):
            ax.set_yscale("log")
            ax.grid(color=GRID, linewidth=0.6, which="both")
            ax.set_axisbelow(True)
        total.legend(loc="upper right")
        if groups:
            parts.legend(loc="upper right", ncols=min(len(groups), 4))

        path = Path(path)
        partial = path.with_name(f"{path.stem}.{os.getpid()}.tmp{path.suffix}")
        fig.savefig(partial, dpi=130)
        plt.close(fig)
    os.replace(partial, path)


def plot_run(directory: Path, name: str = "training.pdf") -> Path:
    """Draw the training curves of a run from its ``history.json`` and return the file.

    Works for a finished run as well as for one in progress; ``name`` selects the format.
    """
    directory = Path(directory)
    history = json.loads((directory / "history.json").read_text(encoding="utf-8"))
    output = directory / name
    plot_history(history, output, title=f"{directory.parent.name} / {directory.name}")
    return output
