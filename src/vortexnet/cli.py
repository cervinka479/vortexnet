"""Command-line interface. Installed as the ``vortexnet`` command."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
import yaml

from vortexnet.config import config_hash, load_config

app = typer.Typer(no_args_is_help=True, add_completion=False)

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


if __name__ == "__main__":
    app()
