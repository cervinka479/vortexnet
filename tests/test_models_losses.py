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


def test_norm_penalty_compares_norms_of_predicted_and_target_tensors() -> None:
    data = data_config([{"name": "res", "columns": RES}])
    loss = GroupedLoss(LossConfig(norm_weight=3.0), data)
    a = torch.rand(6, 9)
    target = torch.zeros(6, 9)
    target[:, 0] = 2.0

    total, parts = loss(target.clone(), target, a)
    assert parts["norms"].item() == pytest.approx(0.0, abs=1e-9)
    assert total.item() == pytest.approx(0.0, abs=1e-9)

    prediction = torch.zeros(6, 9)
    prediction[:, 0] = -2.0
    prediction[:, 1] = 1.0
    total, parts = loss(prediction, target, a)
    shear_true = torch.linalg.vector_norm(_full(a - target), dim=1)
    shear_pred = torch.linalg.vector_norm(_full(a - prediction), dim=1)
    expected = ((2**0.5 - 0.0) ** 2 + 0.0 + (shear_pred - shear_true) ** 2).mean() / 3
    assert parts["norms"].item() == pytest.approx(expected.item(), rel=1e-4)
    assert total.item() == pytest.approx((16 + 1) / 9 + 3.0 * expected.item(), rel=1e-4)


def _full(packed: torch.Tensor) -> torch.Tensor:
    """Unpacked 3x3 tensors flattened to (n, 9), for an independent Frobenius norm."""
    m = packed.reshape(-1, 3, 3).transpose(1, 2)
    upper, lower = torch.triu(m, 1), torch.tril(m, -1)
    full = torch.triu(m) + upper.transpose(1, 2) + lower - lower.transpose(1, 2)
    return full.reshape(-1, 9)


def test_norm_penalty_works_for_shear_targets_and_has_finite_gradient_at_zero() -> None:
    data = data_config([{"name": "shear", "columns": SHEAR}])
    loss = GroupedLoss(LossConfig(norm_weight=1.0), data)
    a = torch.rand(4, 9)
    prediction = a.clone().requires_grad_()
    total, parts = loss(prediction, torch.zeros(4, 9), a)
    total.backward()
    assert torch.isfinite(prediction.grad).all()
    assert parts["norms"].item() > 0


def test_norm_penalty_requires_tensor_targets() -> None:
    data = data_config([{"name": "norms", "columns": ["res_vort", "res_strain"]}])
    with pytest.raises(ValueError, match="full residual or shear tensor"):
        GroupedLoss(LossConfig(norm_weight=1.0), data)


STRAIN = ["res_11", "res_22", "res_33", "res_12", "res_13", "res_23"]
VORT = ["res_21", "res_31", "res_32"]
GROUPS = [{"name": "res_strain", "columns": STRAIN}, {"name": "res_vort", "columns": VORT}]


def test_relative_weighting_is_a_weighted_mean_with_inverse_target_power() -> None:
    loss = GroupedLoss(LossConfig(weighting="relative", relative_floor=0.1), data_config(GROUPS))
    target = torch.zeros(2, 9)
    target[1, 6:] = 0.3
    prediction = target.clone()
    prediction[:, 6:] += torch.tensor([[0.1], [0.2]])

    _, parts = loss(prediction, target, torch.rand(2, 9))
    weights = torch.tensor([1 / 0.01, 1 / (0.09 + 0.01)])
    expected = (weights * torch.tensor([0.01, 0.04])).sum() / weights.sum()
    assert parts["res_vort"].item() == pytest.approx(expected.item(), rel=1e-5)
    assert parts["res_strain"].item() == pytest.approx(0.0, abs=1e-12)


def test_vortex_weighting_emphasises_samples_with_residual_vorticity() -> None:
    loss = GroupedLoss(LossConfig(weighting="vortex", vortex_weight=3.0), data_config(GROUPS))
    target = torch.zeros(2, 9)
    target[1, 7] = 0.5
    prediction = target.clone()
    prediction[0, :6] += 0.1
    prediction[1, :6] += 0.2

    _, parts = loss(prediction, target, torch.rand(2, 9))
    assert parts["res_strain"].item() == pytest.approx((0.01 + 3 * 0.04) / 4, rel=1e-5)


def test_weighting_none_matches_plain_mean_and_vortex_needs_tensor_targets() -> None:
    plain = GroupedLoss(LossConfig(), data_config(GROUPS))
    uniform = GroupedLoss(LossConfig(weighting="vortex", vortex_weight=1.0), data_config(GROUPS))
    prediction, target, a = torch.rand(8, 9), torch.rand(8, 9), torch.rand(8, 9)
    assert uniform(prediction, target, a)[0].item() == pytest.approx(
        plain(prediction, target, a)[0].item(), rel=1e-5
    )
    norms = data_config([{"name": "norms", "columns": ["res_vort", "res_strain"]}])
    with pytest.raises(ValueError, match="full residual or shear tensor"):
        GroupedLoss(LossConfig(weighting="vortex"), norms)
