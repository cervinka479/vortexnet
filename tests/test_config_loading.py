"""Specification of the config loader. Implement ``vortexnet.config.loading`` until these pass."""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from vortexnet.config import ExperimentConfig, dump_config, load_config
from vortexnet.config.loading import deep_merge, load_raw, parse_override, set_path

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def write_yaml(path: Path, data: dict) -> Path:
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


BASE = {
    "name": "base",
    "data": {
        "csv": "d.csv",
        "features": ["a", "b"],
        "targets": [{"name": "y", "columns": ["y1"]}],
    },
    "model": {"hidden": [16, 16], "dropout": 0.1},
    "training": {"epochs": 5, "batch_size": 8, "optimizer": {"lr": 0.01}},
}


# -- deep_merge -----------------------------------------------------------------------------


def test_deep_merge_merges_nested_dicts_and_replaces_lists() -> None:
    base = {"a": {"x": 1, "y": 2}, "l": [1, 2, 3], "k": "keep"}
    override = {"a": {"y": 20, "z": 30}, "l": [9]}
    merged = deep_merge(base, override)
    assert merged == {"a": {"x": 1, "y": 20, "z": 30}, "l": [9], "k": "keep"}
    assert base == {"a": {"x": 1, "y": 2}, "l": [1, 2, 3], "k": "keep"}
    assert override == {"a": {"y": 20, "z": 30}, "l": [9]}


def test_deep_merge_dict_replaces_scalar_and_vice_versa() -> None:
    assert deep_merge({"a": 1}, {"a": {"b": 2}}) == {"a": {"b": 2}}
    assert deep_merge({"a": {"b": 2}}, {"a": None}) == {"a": None}


# -- parse_override / set_path --------------------------------------------------------------


@pytest.mark.parametrize(
    ("item", "keys", "value"),
    [
        ("training.seed=123", ["training", "seed"], 123),
        ("training.optimizer.lr=1e-3", ["training", "optimizer", "lr"], 1e-3),
        ("model.hidden=[64, 64]", ["model", "hidden"], [64, 64]),
        ("training.scheduler=null", ["training", "scheduler"], None),
        ("name=tdm_res_v2", ["name"], "tdm_res_v2"),
        ("data.csv=data/x=y.csv", ["data", "csv"], "data/x=y.csv"),
        ("model.activation='relu'", ["model", "activation"], "relu"),
    ],
)
def test_parse_override(item: str, keys: list[str], value) -> None:
    assert parse_override(item) == (keys, value)


@pytest.mark.parametrize("item", ["training.seed", "=5", "training..seed=1"])
def test_parse_override_rejects_malformed(item: str) -> None:
    with pytest.raises(ValueError):
        parse_override(item)


def test_set_path_creates_intermediate_dicts() -> None:
    data: dict = {"training": {"epochs": 1}}
    set_path(data, ["training", "optimizer", "lr"], 0.5)
    set_path(data, ["name"], "n")
    assert data == {"training": {"epochs": 1, "optimizer": {"lr": 0.5}}, "name": "n"}


def test_set_path_refuses_to_descend_into_non_dict() -> None:
    with pytest.raises(TypeError):
        set_path({"training": {"epochs": 1}}, ["training", "epochs", "x"], 2)


# -- load_raw / extends ----------------------------------------------------------------------


def test_load_raw_without_extends_returns_file_content(tmp_path: Path) -> None:
    path = write_yaml(tmp_path / "a.yaml", BASE)
    assert load_raw(path) == BASE


def test_load_raw_resolves_extends_relative_to_file(tmp_path: Path) -> None:
    (tmp_path / "exp").mkdir()
    write_yaml(tmp_path / "base.yaml", BASE)
    child = {"extends": "../base.yaml", "name": "child", "model": {"dropout": 0.0}}
    raw = load_raw(write_yaml(tmp_path / "exp" / "child.yaml", child))
    assert "extends" not in raw
    assert raw["name"] == "child"
    assert raw["model"] == {"hidden": [16, 16], "dropout": 0.0}
    assert raw["training"] == BASE["training"]


def test_load_raw_supports_multi_level_inheritance(tmp_path: Path) -> None:
    write_yaml(tmp_path / "a.yaml", BASE)
    write_yaml(tmp_path / "b.yaml", {"extends": "a.yaml", "training": {"epochs": 50}})
    raw = load_raw(write_yaml(tmp_path / "c.yaml", {"extends": "b.yaml", "name": "c"}))
    assert raw["name"] == "c"
    assert raw["training"]["epochs"] == 50
    assert raw["training"]["batch_size"] == 8


def test_load_raw_detects_cycle(tmp_path: Path) -> None:
    write_yaml(tmp_path / "a.yaml", {"extends": "b.yaml"})
    write_yaml(tmp_path / "b.yaml", {"extends": "a.yaml"})
    with pytest.raises(ValueError, match="cycle"):
        load_raw(tmp_path / "a.yaml")


# -- load_config -----------------------------------------------------------------------------


def test_load_config_applies_overrides_before_validation(tmp_path: Path) -> None:
    path = write_yaml(tmp_path / "a.yaml", BASE)
    cfg = load_config(path, ["training.seed=7", "model.hidden=[4]", "name=over"])
    assert isinstance(cfg, ExperimentConfig)
    assert cfg.training.seed == 7
    assert cfg.model.hidden == [4]
    assert cfg.name == "over"


def test_load_config_rejects_override_of_unknown_key(tmp_path: Path) -> None:
    path = write_yaml(tmp_path / "a.yaml", BASE)
    with pytest.raises(ValidationError):
        load_config(path, ["training.seeed=7"])


def test_load_config_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.yaml")


# -- dump_config -----------------------------------------------------------------------------


def test_dump_config_roundtrips(tmp_path: Path) -> None:
    cfg = load_config(write_yaml(tmp_path / "a.yaml", BASE))
    out = tmp_path / "resolved.yaml"
    dump_config(cfg, out)
    text = out.read_text(encoding="utf-8")
    assert text.startswith("name: base\n")
    assert load_config(out) == cfg


# -- shipped configs -------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["tdm_res.yaml", "tdm_res_shear.yaml"])
def test_shipped_configs_are_valid(name: str) -> None:
    cfg = load_config(CONFIGS / name)
    assert cfg.n_features == 9
    assert cfg.name == name.removesuffix(".yaml")


def test_variant_b_adds_shear_group() -> None:
    cfg = load_config(CONFIGS / "tdm_res_shear.yaml")
    assert [g.name for g in cfg.data.targets] == ["res_strain", "res_vort", "shear"]
    assert cfg.n_outputs == 18
    assert cfg.loss.consistency_weight == 1.0
