"""Loading configs from YAML: template inheritance (``extends``) and CLI overrides (``--set``)."""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml

from vortexnet.config.schema import ExperimentConfig

EXTENDS_KEY = "extends"
_SCIENTIFIC = re.compile(r"^[+-]?\d+(\.\d*)?[eE][+-]?\d+$")


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a new dict with ``override`` applied on top of ``base``.

    Nested dicts are merged recursively; any other value (including lists) in ``override``
    replaces the one in ``base``. Neither input is modified.
    """
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def parse_override(item: str) -> tuple[list[str], Any]:
    """Split ``"a.b.c=value"`` into ``(["a", "b", "c"], parsed_value)``.

    The value is parsed as YAML, plus plain scientific notation such as ``1e-3`` (a string
    in YAML 1.1). So ``[64, 64]`` is a list, ``null`` None and ``true`` a bool.
    Raises ``ValueError`` when there is no ``=`` or the key is empty.
    """
    key, sep, raw_value = item.partition("=")
    if not sep or not key:
        raise ValueError(f"override must look like key.path=value, got {item!r}")
    keys = key.split(".")
    if any(not part for part in keys):
        raise ValueError(f"empty segment in override key {key!r}")
    value = yaml.safe_load(raw_value)
    if isinstance(value, str) and _SCIENTIFIC.match(value):
        value = float(value)
    return keys, value


def set_path(data: dict[str, Any], keys: list[str], value: Any) -> None:
    """Set ``value`` at the nested key path in ``data`` in place, creating dicts as needed.

    Raises ``TypeError`` if an intermediate key holds a non-dict value.
    """
    node = data
    for key in keys[:-1]:
        child = node.setdefault(key, {})
        if not isinstance(child, dict):
            raise TypeError(f"cannot descend into {key!r}: holds {type(child).__name__}")
        node = child
    node[keys[-1]] = value


def load_raw(path: Path) -> dict[str, Any]:
    """Read a YAML file and resolve its ``extends`` chain into one plain dict.

    ``extends`` is a path relative to the file that contains it. Parents are loaded first and
    the child is deep-merged on top; the ``extends`` key itself is dropped from the result.
    Raises ``ValueError`` on an inheritance cycle.
    """
    return _load_raw(Path(path).resolve(), seen=set())


def _load_raw(path: Path, seen: set[Path]) -> dict[str, Any]:
    if path in seen:
        raise ValueError(f"config inheritance cycle at {path}")
    seen.add(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent_ref = data.pop(EXTENDS_KEY, None)
    if parent_ref is None:
        return data
    parent = _load_raw((path.parent / parent_ref).resolve(), seen)
    return deep_merge(parent, data)


def load_config(path: Path, overrides: Iterable[str] = ()) -> ExperimentConfig:
    """Load, inherit, override and validate a config file.

    Overrides use the ``key.path=value`` syntax of :func:`parse_override` and are applied
    before validation, so a typo in a key is rejected like any unknown field.
    """
    raw = load_raw(path)
    for item in overrides:
        keys, value = parse_override(item)
        set_path(raw, keys, value)
    return ExperimentConfig.model_validate(raw)


def dump_config(config: ExperimentConfig, path: Path) -> None:
    """Write the resolved config as YAML, preserving field order and ``Path`` values as strings."""
    data = config.model_dump(mode="json")
    Path(path).write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
