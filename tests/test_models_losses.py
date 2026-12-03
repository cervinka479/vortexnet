from pathlib import Path

import pytest
import torch

from vortexnet.config import DataConfig, LossConfig, ModelConfig, load_config
from vortexnet.data.derived import TENSOR_SUFFIXES
from vortexnet.losses import GroupedLoss
from vortexnet.models import MLP, build_model, count_parameters

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
A = [f"A_{s}" for s in TENSOR_SUFFIXES]
RES = [f"res_{s}" for s in TENSOR_SUFFIXES]
SHEAR = [f"shear_{s}" for s in TENSOR_SUFFIXES]


def data_config(targets: list[dict]) -> DataConfig:
    return DataConfig(csv="unused.csv", features=A, targets=targets)


def test_mlp_shape_and_parameter_count() -> None:
    model = build_model(ModelConfig(hidden=[16, 8]), n_in=9, n_out=18)
    assert isinstance(model, MLP)
    assert model(torch.zeros(5, 9)).shape == (5, 18)
    assert count_parameters(model) == (9 * 16 + 16) + (16 * 8 + 8) + (8 * 18 + 18)


def test_mlp_dropout_layers_only_when_enabled() -> None:
    without = build_model(ModelConfig(hidden=[4]), 2, 1)
    with_dropout = build_model(ModelConfig(hidden=[4], dropout=0.5), 2, 1)
    assert not any(isinstance(m, torch.nn.Dropout) for m in without.modules())
    assert any(isinstance(m, torch.nn.Dropout) for m in with_dropout.modules())


def test_grouped_loss_weights_group_means() -> None:
    data = data_config(
        [
            {"name": "a", "columns": RES[:6], "weight": 1.0},
            {"name": "b", "columns": RES[6:], "weight": 3.0},
        ]
    )
    loss = GroupedLoss(LossConfig(), data)
    target = torch.zeros(4, 9)
    prediction = torch.zeros(4, 9)
    prediction[:, :6] = 1.0
    prediction[:, 6:] = 2.0
    total, parts = loss(prediction, target, torch.zeros(4, 9))
    assert parts["a"].item() == pytest.approx(1.0)
    assert parts["b"].item() == pytest.approx(4.0)
    assert total.item() == pytest.approx(1.0 * 1.0 + 3.0 * 4.0)
    assert "consistency" not in parts


def test_consistency_penalty_is_zero_for_exact_decomposition_and_order_independent() -> None:
    targets = [
        {"name": "shear", "columns": SHEAR},
        {"name": "res", "columns": list(reversed(RES))},
    ]
    loss = GroupedLoss(LossConfig(consistency_weight=2.0), data_config(targets))
    x = torch.randn(8, 9)
    res = torch.randn(8, 9)
    shear = x - res
    exact = torch.cat([shear, res.flip(1)], dim=1)
    total, parts = loss(exact, exact, x)
    assert parts["consistency"].item() == pytest.approx(0.0, abs=1e-12)
    assert total.item() == pytest.approx(0.0, abs=1e-12)

    broken = exact.clone()
    broken[:, 0] += 3.0
    total, parts = loss(broken, broken, x)
    assert parts["consistency"].item() == pytest.approx(9.0 / 9, rel=1e-5)
    assert total.item() == pytest.approx(2.0 * 1.0, rel=1e-5)


def test_consistency_requires_shear_targets() -> None:
    data = data_config([{"name": "res", "columns": RES}])
    with pytest.raises(ValueError, match="shear_11"):
        GroupedLoss(LossConfig(consistency_weight=1.0), data)


def test_loss_backpropagates_through_model() -> None:
    cfg = load_config(CONFIGS / "tdm_res_shear.yaml")
    model = build_model(cfg.model, cfg.n_features, cfg.n_outputs)
    loss = GroupedLoss(cfg.loss, cfg.data)
    x = torch.randn(16, cfg.n_features)
    total, parts = loss(model(x), torch.randn(16, cfg.n_outputs), x)
    total.backward()
    assert set(parts) == {"res_strain", "res_vort", "shear", "consistency"}
    assert all(p.grad is not None for p in model.parameters())
