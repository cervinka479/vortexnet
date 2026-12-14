import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from vortexnet.config import ExperimentConfig
from vortexnet.evaluation import (
    evaluate_model,
    evaluate_run,
    predicted_quantities,
    tensor_quantities,
)
from vortexnet.tdm import A_COLUMNS, RES_COLUMNS, SHEAR_COLUMNS, tdm_norms
from vortexnet.training import fit, run_dir

NORMS = ["res_vort", "res_strain", "shear_norm"]


def toy_tensors(n: int = 300) -> tuple[torch.Tensor, torch.Tensor]:
    """Packed gradients and a made-up residual; the second half has zero residual vorticity."""
    rng = np.random.default_rng(0)
    a = rng.uniform(-1, 1, (n, 9)).astype(np.float32)
    res = 0.5 * a
    res[n // 2 :, [1, 2, 5]] = 0.0
    return torch.from_numpy(a), torch.from_numpy(res)


def unpack(packed: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    m = packed.numpy().reshape(-1, 3, 3).swapaxes(1, 2)
    upper = np.triu(m, 1)
    lower = np.tril(m, -1)
    return np.triu(m) + upper.swapaxes(1, 2), lower - lower.swapaxes(1, 2)


def test_norms_match_frobenius_norms_of_unpacked_tensors() -> None:
    a, res = toy_tensors()
    shear = a - res
    norms = tdm_norms(res, shear)
    res_sym, res_antisym = unpack(res)
    shear_sym, shear_antisym = unpack(shear)
    expected = {
        "res_vort_norm": np.linalg.norm(res_antisym, axis=(1, 2)),
        "res_strain_norm": np.linalg.norm(res_sym, axis=(1, 2)),
        "shear_norm": np.linalg.norm(shear_sym + shear_antisym, axis=(1, 2)),
    }
    for name, value in expected.items():
        np.testing.assert_allclose(norms[name][:, 0].numpy(), value, rtol=1e-5, atol=1e-6)


def test_missing_tensor_follows_from_identity() -> None:
    a, res = toy_tensors()
    truth = tensor_quantities(res, a - res)
    from_res = predicted_quantities(res, a, RES_COLUMNS)
    from_shear = predicted_quantities(a - res, a, SHEAR_COLUMNS)
    for name, value in truth.items():
        torch.testing.assert_close(from_res[name], value)
        torch.testing.assert_close(from_shear[name], value, atol=1e-6, rtol=1e-5)


def test_predicted_tensors_are_used_as_given_when_both_are_present() -> None:
    a, res = toy_tensors()
    wrong_shear = torch.zeros_like(a)
    quantities = predicted_quantities(
        torch.cat([wrong_shear, res], dim=1), a, SHEAR_COLUMNS + RES_COLUMNS
    )
    torch.testing.assert_close(quantities["shear"], wrong_shear)
    torch.testing.assert_close(quantities["res_vort"], res[:, [1, 2, 5]])


def test_norm_model_is_evaluated_on_norms_only() -> None:
    a, _ = toy_tensors()
    prediction = torch.rand(len(a), 3)
    quantities = predicted_quantities(prediction, a, NORMS)
    assert set(quantities) == {"res_vort_norm", "res_strain_norm", "shear_norm"}
    torch.testing.assert_close(quantities["shear_norm"], prediction[:, [2]])


def test_unsupported_targets_are_rejected() -> None:
    a, _ = toy_tensors()
    with pytest.raises(ValueError, match="neither"):
        predicted_quantities(torch.rand(len(a), 2), a, ["res_11", "alpha"])


class Scaled(nn.Module):
    def __init__(self, factor: float) -> None:
        super().__init__()
        self.factor = factor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.factor * x


def test_metrics_and_subsets() -> None:
    a, res = toy_tensors(300)
    exact = evaluate_model(Scaled(0.5), a, a, res, RES_COLUMNS, batch_size=64)["subsets"]
    assert [exact[s]["points"] for s in ("all", "vortex", "no_vortex")] == [300, 150, 150]
    assert exact["vortex"]["res_vort"]["mse"] == pytest.approx(0.0, abs=1e-12)
    assert exact["no_vortex"]["res_strain"]["relative_rmse"] == pytest.approx(0.0, abs=1e-6)

    off = evaluate_model(Scaled(0.55), a, a, res, RES_COLUMNS, batch_size=64)["subsets"]
    assert off["vortex"]["res_vort"]["relative_rmse"] == pytest.approx(0.1, rel=1e-4)
    assert off["vortex"]["res_strain"]["relative_rmse"] == pytest.approx(0.1, rel=1e-4)
    assert off["no_vortex"]["res_vort"]["relative_rmse"] is None
    assert off["no_vortex"]["res_vort"]["mse"] > 0
    expected = float(((0.05 * a[:, [0, 4, 8, 3, 6, 7]]) ** 2).mean())
    assert off["all"]["res_strain"]["mse"] == pytest.approx(expected, rel=1e-4)


class VorticityNorm(nn.Module):
    """Predicts the three norms; residual vorticity is a fixed list, the rest zero."""

    def __init__(self, res_vort: list[float]) -> None:
        super().__init__()
        self.res_vort = torch.tensor(res_vort)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(len(x), 3)
        out[:, 0] = self.res_vort[: len(x)]
        return out


def test_vortex_detection_scores() -> None:
    a, res = toy_tensors(8)
    model = VorticityNorm([0.5, 0.5, 0.5, 0.0, 0.5, 0.0, 0.0, 0.0])
    report = evaluate_model(model, a, a, res, NORMS, thresholds=(0.1, 0.9))
    scores = report["detection"]["0.1"]
    assert scores["precision"] == pytest.approx(3 / 4)
    assert scores["recall"] == pytest.approx(3 / 4)
    assert scores["f1"] == pytest.approx(3 / 4)
    assert scores["accuracy"] == pytest.approx(6 / 8)
    nothing = report["detection"]["0.9"]
    assert nothing["precision"] is None and nothing["recall"] == 0.0
    assert nothing["accuracy"] == pytest.approx(4 / 8)


def test_detection_is_left_out_without_vorticity_norm() -> None:
    a, res = toy_tensors(8)
    report = evaluate_model(VorticityNorm([0.0] * 8), a, a, res, ["shear_norm", "x", "y"])
    assert "detection" not in report


@pytest.fixture
def config(tmp_path: Path) -> ExperimentConfig:
    a, res = toy_tensors(400)
    columns = {name: a[:, i].numpy() for i, name in enumerate(A_COLUMNS)}
    columns |= {name: res[:, i].numpy() for i, name in enumerate(RES_COLUMNS)}
    csv = tmp_path / "toy.csv"
    pd.DataFrame(columns).to_csv(csv, index=False)
    return ExperimentConfig.model_validate(
        {
            "name": "toy",
            "output_dir": tmp_path / "outputs",
            "data": {
                "csv": csv,
                "features": A_COLUMNS,
                "targets": [{"name": "res", "columns": RES_COLUMNS}],
                "test_fraction": 0.25,
            },
            "model": {"hidden": [16]},
            "training": {"epochs": 5, "batch_size": 64, "seed": 1, "device": "cpu"},
        }
    )


def test_evaluate_run_on_test_split_agrees_with_training_metrics(config: ExperimentConfig) -> None:
    result = fit(config)
    report = evaluate_run(run_dir(config), device="cpu")
    assert report["split"] == "test" and report["points"] == 100
    assert report["inference_seconds_per_million"] > 0
    everything = report["subsets"]["all"]
    combined = (6 * everything["res_strain"]["mse"] + 3 * everything["res_vort"]["mse"]) / 9
    assert combined == pytest.approx(result.metrics["test"]["res"], rel=1e-4)
    saved = json.loads((run_dir(config) / "eval" / "test.json").read_text())
    assert saved["subsets"]["all"]["shear"]["mse"] == pytest.approx(combined, rel=1e-4)


def test_evaluate_run_on_another_dataset(config: ExperimentConfig, tmp_path: Path) -> None:
    fit(config)
    a, res = toy_tensors(50)
    other = tmp_path / "practical.csv"
    columns = {name: a[:, i].numpy() for i, name in enumerate(A_COLUMNS)}
    columns |= {name: res[:, i].numpy() for i, name in enumerate(RES_COLUMNS)}
    columns["scale"] = np.ones(50)
    pd.DataFrame(columns).to_csv(other, index=False)
    report = evaluate_run(run_dir(config), csv=other, device="cpu")
    assert report["split"] == "all" and report["points"] == 50
    assert (run_dir(config) / "eval" / "practical.json").exists()
