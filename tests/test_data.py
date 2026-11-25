from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from vortexnet.config import DataConfig
from vortexnet.data import batches, load_data, split_indices
from vortexnet.data.cache import load_columns
from vortexnet.data.derived import TENSOR_SUFFIXES

N = 200


@pytest.fixture
def csv(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    cols = {f"A_{s}": rng.uniform(-1, 1, N) for s in TENSOR_SUFFIXES}
    cols |= {f"res_{s}": rng.uniform(-1, 1, N) for s in TENSOR_SUFFIXES}
    path = tmp_path / "toy.csv"
    pd.DataFrame(cols).to_csv(path, index=False)
    return path


def data_config(csv: Path, **extra) -> DataConfig:
    return DataConfig(
        csv=csv,
        features=[f"A_{s}" for s in TENSOR_SUFFIXES],
        targets=[
            {"name": "res", "columns": [f"res_{s}" for s in TENSOR_SUFFIXES]},
            {"name": "shear", "columns": [f"shear_{s}" for s in TENSOR_SUFFIXES]},
        ],
        **extra,
    )


def test_load_columns_caches_and_respects_order(csv: Path) -> None:
    first = load_columns(csv, ["res_11", "A_11"])
    cache_files = list((csv.parent / ".cache").glob("*.npy"))
    assert len(cache_files) == 1
    assert first.dtype == np.float32 and first.shape == (N, 2)
    frame = pd.read_csv(csv)
    np.testing.assert_allclose(first[:, 0], frame["res_11"], rtol=1e-6)
    np.testing.assert_array_equal(load_columns(csv, ["res_11", "A_11"]), first)
    load_columns(csv, ["A_11"], n_rows=10)
    assert len(list((csv.parent / ".cache").glob("*.npy"))) == 2


def test_split_is_disjoint_complete_and_seeded() -> None:
    train, val, test = split_indices(1000, 0.1, 0.2, seed=1)
    assert (len(train), len(val), len(test)) == (700, 100, 200)
    assert sorted(np.concatenate([train, val, test])) == list(range(1000))
    again = split_indices(1000, 0.1, 0.2, seed=1)
    other = split_indices(1000, 0.1, 0.2, seed=2)
    assert all(np.array_equal(a, b) for a, b in zip((train, val, test), again, strict=True))
    assert not np.array_equal(train, other[0])


def test_load_data_shapes_slices_and_derived_shear(csv: Path) -> None:
    bundle = load_data(data_config(csv))
    assert (len(bundle.train), len(bundle.val), len(bundle.test)) == (160, 20, 20)
    assert bundle.train.x.shape == (160, 9) and bundle.train.y.shape == (160, 18)
    assert bundle.target_slices == {"res": slice(0, 9), "shear": slice(9, 18)}
    res = bundle.train.y[:, bundle.target_slices["res"]]
    shear = bundle.train.y[:, bundle.target_slices["shear"]]
    torch.testing.assert_close(bundle.train.x, res + shear, atol=1e-6, rtol=0)
    assert set(bundle.stats) == set(bundle.features + bundle.targets)


def test_load_data_unknown_column_fails(csv: Path) -> None:
    config = DataConfig(csv=csv, features=["A_11"], targets=[{"name": "y", "columns": ["nope"]}])
    with pytest.raises(KeyError, match="nope"):
        load_data(config)


def test_batches_cover_every_row_once(csv: Path) -> None:
    split = load_data(data_config(csv)).train
    plain = list(batches(split, 64))
    assert [len(x) for x, _ in plain] == [64, 64, 32]
    gen = torch.Generator().manual_seed(0)
    shuffled = torch.cat([x for x, _ in batches(split, 64, shuffle=True, generator=gen)])
    assert not torch.equal(shuffled, split.x)
    torch.testing.assert_close(shuffled.sum(0), split.x.sum(0), atol=1e-4, rtol=0)
