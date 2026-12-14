"""Command-line interface. Installed as the ``vortexnet`` command."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Annotated

import typer
import yaml

from vortexnet.config import config_hash, load_config

app = typer.Typer(no_args_is_help=True, add_completion=False)

PlotOption = Annotated[
    bool, typer.Option("--plot", help="Keep training.png in the run directory up to date.")
]
SetOption = Annotated[
    list[str] | None,
    typer.Option("--set", "-s", help="Override a value, e.g. --set training.seed=123"),
]


@app.callback()
def main() -> None:
    """VortexNet: train, sweep and evaluate small networks on velocity-gradient data."""


@app.command("show-config")
def show_config(path: Path, set_: SetOption = None) -> None:
    """Resolve a config (inheritance + overrides), validate it and print the result."""
    config = load_config(path, set_ or [])
    typer.echo(f"# hash: {config_hash(config)}")
    typer.echo(yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False))


@app.command()
def train(
    path: Path,
    set_: SetOption = None,
    overwrite: Annotated[bool, typer.Option(help="Replace an existing finished run.")] = False,
    plot: PlotOption = False,
) -> None:
    """Train the experiment described by a config and write the run to its output directory."""
    from vortexnet.training import fit

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    result = fit(load_config(path, set_ or []), overwrite=overwrite, plot=plot)
    typer.echo(json.dumps(result.metrics, indent=2))
    typer.echo(f"run saved to {result.directory}")


@app.command()
def sweep(path: Path, plot: PlotOption = False) -> None:
    """Run every combination of a sweep file, skipping finished runs, and tabulate results."""
    import pandas as pd

    from vortexnet.sweep import load_sweep, run_sweep

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("vortexnet.training").setLevel(logging.WARNING)
    logging.getLogger("vortexnet.data").setLevel(logging.WARNING)
    directory = run_sweep(load_sweep(path), source=path, plot=plot)
    typer.echo(pd.read_csv(directory / "summary.csv").to_string(index=False))
    typer.echo(f"tables saved to {directory}")


@app.command()
def plot(
    run: Annotated[Path, typer.Argument(help="Run directory, e.g. outputs/tdm_res/seed_42.")],
    watch: Annotated[
        float | None,
        typer.Option(help="Redraw every N seconds until interrupted (for a run in progress)."),
    ] = None,
) -> None:
    """Draw the training curves of a run: training.pdf, or a live training.png with --watch."""
    import time

    from vortexnet.plotting import plot_run

    name = "training.pdf" if watch is None else "training.png"
    typer.echo(f"training curves written to {plot_run(run, name)}")
    while watch is not None:
        time.sleep(watch)
        plot_run(run, name)


@app.command()
def evaluate(
    run: Annotated[Path, typer.Argument(help="Run directory, e.g. outputs/tdm_res/seed_42.")],
    data: Annotated[
        Path | None,
        typer.Option(help="Dataset to evaluate on; default is the run's own test split."),
    ] = None,
    rows: Annotated[int | None, typer.Option(help="Use only the first N rows of --data.")] = None,
) -> None:
    """Evaluate a trained run on its test split or on another dataset in the same format."""
    import pandas as pd

    from vortexnet.evaluation import evaluate_run

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    report = evaluate_run(run, csv=data, n_rows=rows)
    table = pd.DataFrame(
        [
            {"subset": subset, "points": values["points"], "quantity": quantity, **metrics}
            for subset, values in report["subsets"].items()
            for quantity, metrics in values.items()
            if quantity != "points"
        ]
    )
    typer.echo(f"{report['dataset']} ({report['split']}): {report['points']} points")
    typer.echo(
        f"parameters {report['parameters']}, "
        f"inference {report['inference_seconds_per_million']:.3f} s per million samples"
    )
    typer.echo(table.to_string(index=False, float_format=lambda v: f"{v:.3e}"))
    if "detection" in report:
        detection = pd.DataFrame(report["detection"]).T.rename_axis("threshold").reset_index()
        typer.echo("\nvortex detection (predicted residual vorticity norm > threshold)")
        typer.echo(detection.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    app()
