# VortexNet

Lightweight PyTorch framework for training, sweeping and evaluating small neural networks on
tabular CFD data. It was built for research on **flow-structure identification from the
velocity-gradient tensor**: a network receives the nine components of the gradient and predicts
the tensors of its triple decomposition (shear, residual strain, residual vorticity) that are
otherwise found by an expensive search over reference frames.

One YAML file describes an experiment, one command runs it, and every run leaves the same
self-describing directory behind.

```bash
uv run vortexnet train configs/tdm_res.yaml --plot
```

<p align="center">
  <img src="assets/training.png" width="620" alt="Training curves written by vortexnet train --plot">
</p>
<p align="center"><em>
  <code>training.png</code> is redrawn while the run is in progress: total loss, loss per target
  group, learning rate.
</em></p>

## Why

VortexNet is a from-scratch rewrite of [MathCAS](https://github.com/cervinka479/MathCAS). It keeps
what worked and fixes what made research slow: data re-read every epoch, logic trapped in
notebooks, Windows-only tooling, no tests.

| | |
|---|---|
| **Plain PyTorch** | A thin training loop with callbacks. No Lightning, no Hydra; the whole package is about 1,800 lines. |
| **Fast on tabular data** | The CSV is converted once to a binary cache, the whole dataset lives on the GPU and batches are taken by indexing. A 9M-row epoch of a 200k-parameter MLP takes about 2.5 s on a laptop RTX 4060. |
| **Strict configs** | YAML validated by pydantic: unknown keys, typos and out-of-range values are rejected before anything runs. Inheritance with `extends`, overrides with `--set`. |
| **Reproducible runs** | Seeded split and training, resolved config and its hash stored with every run, finished runs never overwritten by accident. |
| **Sweeps built in** | Grids over any config value and over seeds, resumable, with mean ± std tables. |
| **Physics-aware** | Named target groups, losses that use the identity `pack(A) = res + shear`, evaluation in vortex and non-vortex points, vortex detection scores. |
| **Extensible** | Models, losses and derived columns are registered plug-ins. |
| **Cross-platform** | Everything is Python and `pathlib`; no shell scripts in the workflow. |

## Pipeline

```mermaid
flowchart LR
    Y[YAML config<br/>extends + --set] --> V[validation<br/>pydantic]
    C[CSV dataset] --> B[binary cache<br/>.npy]
    V --> F[fit]
    B --> F
    F --> R[run directory<br/>config, history, best.pt, metrics]
    R --> E[evaluate<br/>errors, detection, timing]
    R --> P[plot<br/>training curves]
    S[sweep file<br/>grid x seeds] --> F
    R --> T[sweep tables<br/>runs.csv, summary.csv]
```

## Installation

Python 3.12 managed with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/cervinka479/vortexnet.git
cd vortexnet
uv sync                 # creates .venv from uv.lock, downloads Python 3.12 if needed
uv run pytest           # 75 tests
```

The default PyPI `torch` wheel is CUDA-enabled on Linux. On Windows or CPU-only machines see the
[PyTorch install selector](https://pytorch.org/get-started/locally/) for the matching index.

## Data

Datasets are plain CSV files with a header and are not part of the repository. The example
configs expect the format produced by the triple-decomposition generator:

| Columns | Meaning |
|---|---|
| `A_11, A_21, A_31, A_12, …, A_33` | velocity gradient, deviatoric and scaled to max \|A_ij\| = 1, packed as symmetric and antisymmetric parts, column-major |
| `res_11, …, res_33` | residual tensor of the triple decomposition in the same packing |
| `res_vort, res_strain, shear_norm` | Frobenius norms of residual vorticity, residual strain and shear |

Columns that follow from others are computed at load time and can be used in a config like any
CSV column, for example `shear_ij = A_ij − res_ij`.

On first use the selected columns are written to a `.npy` cache next to the data, keyed by file,
columns and modification time; later runs read only the cache.

## Command line

```
 Usage: vortexnet [OPTIONS] COMMAND [ARGS]...

 VortexNet: train, sweep and evaluate small networks on velocity-gradient data.

╭─ Commands ───────────────────────────────────────────────────────────────────╮
│ show-config  Resolve a config (inheritance + overrides), validate it and     │
│              print the result.                                               │
│ train        Train the experiment described by a config and write the run to │
│              its output directory.                                           │
│ sweep        Run every combination of a sweep file, skipping finished runs,  │
│              and tabulate results.                                           │
│ plot         Draw the training curves of a run: training.pdf, or a live      │
│              training.png with --watch.                                      │
│ evaluate     Evaluate a trained run on its test split or on another dataset  │
│              in the same format.                                             │
╰──────────────────────────────────────────────────────────────────────────────╯
```

| Command | Example |
|---|---|
| `show-config` | `uv run vortexnet show-config configs/tdm_res.yaml --set model.hidden=[256,256]` |
| `train` | `uv run vortexnet train configs/tdm_res.yaml --set training.seed=7 --plot` |
| `sweep` | `uv run vortexnet sweep configs/sweeps/example.yaml --plot` |
| `plot` | `uv run vortexnet plot outputs/tdm_res/seed_42 --watch 2` |
| `evaluate` | `uv run vortexnet evaluate outputs/tdm_res/seed_42 --data data/other.csv` |

Every command has `--help`.

### Train

```console
$ uv run vortexnet train configs/tdm_res.yaml
12:23:03 loading cached columns from data/.cache/tdm_train_uniform_100K-30cd5b6d0d5941ce.npy
12:23:03 column A_11         mean=+0.0007 std=0.5237
...
12:23:05 run tdm_res  hash dbb8fe33ed1e  device cuda  params 35465  train/val/test 80000/10000/10000
12:23:05 epoch    1  train 5.028e-02  val 3.176e-02  best 3.176e-02@1  lr 1.0e-03  0.42s
12:23:05 epoch    2  train 2.962e-02  val 2.743e-02  best 2.743e-02@2  lr 1.0e-03  0.02s
12:23:05 epoch    3  train 2.657e-02  val 2.494e-02  best 2.494e-02@3  lr 1.0e-03  0.02s
...
run saved to outputs/tdm_res/seed_42
```

Every run writes the same directory:

```
outputs/<name>/seed_<seed>/
├── config.yaml      fully resolved config, enough to repeat the run
├── history.json     per-epoch losses (total and per target group) and learning rate
├── best.pt          weights with the lowest validation loss
├── metrics.json     parameters, best epoch, training time, validation and test losses
├── training.pdf     training curves (with --plot)
└── eval/            reports written by `vortexnet evaluate`
```

A finished run is not repeated unless `--overwrite` is given.

### Evaluate

`evaluate` converts whatever the network predicts to a common set of quantities, so models with
different outputs can be compared: a network that predicts only the residual tensor gets its
shear from `pack(A) − res`, and the three norms follow from the tensors. Errors are reported for
all points, for points with non-zero residual vorticity (`vortex`) and for the rest.

```console
$ uv run vortexnet evaluate outputs/tdm_res/seed_42
data/tdm_train_uniform_100K.csv (test): 10000 points
parameters 35465, inference 0.030 s per million samples
   subset  points        quantity       mse  relative_rmse
      all   10000      res_strain 2.585e-03      2.192e-01
      all   10000        res_vort 1.378e-03      2.983e-01
      all   10000           shear 2.183e-03      1.311e-01
      all   10000   res_vort_norm 4.001e-03      2.075e-01
      ...
   vortex    4619        res_vort 2.882e-03      2.932e-01
   vortex    4619           shear 3.017e-03      1.394e-01
      ...

vortex detection (predicted residual vorticity norm > threshold)
threshold  precision  recall     f1  accuracy
    0.001     0.4619  1.0000 0.6320    0.4620
     0.01     0.4958  0.9807 0.6587    0.5305
     0.03     0.8391  0.8244 0.8317    0.8459
      0.1     0.9989  0.6060 0.7543    0.8177
```

The numbers above come from the small default example (35k parameters, 100k samples, three
seconds of training) and only illustrate the output. `--data other.csv` evaluates the same
weights on any dataset in the same format; the full report is stored as JSON in `eval/`.

### Sweep

A sweep file names experiment configs, fixed overrides and a grid. Every combination is one run;
finished runs are skipped, so an interrupted sweep is simply started again.

```yaml
# configs/sweeps/example.yaml: 2 network sizes x 3 seeds
name: example
configs: [../tdm_res.yaml]
set:
  training.epochs: 50
grid:
  model.hidden: [[64, 64], [128, 128, 128]]
  training.seed: [1, 2, 3]
```

```bash
uv run vortexnet sweep configs/sweeps/example.yaml
```

`outputs/sweeps/example/` then holds `runs.csv` (one row per run) and `summary.csv` (mean and
standard deviation over seeds). An excerpt of the summary of the example above:

| name | parameters | runs | test/total (mean ± std) | test/res_strain | test/res_vort |
|---|---|---|---|---|---|
| `tdm_res-hidden64x64` | 5,385 | 3 | 5.34e-3 ± 0.14e-3 | 3.53e-3 | 1.81e-3 |
| `tdm_res-hidden128x128x128` | 35,465 | 3 | 4.16e-3 ± 0.06e-3 | 2.72e-3 | 1.45e-3 |

## Configuration

An experiment is one YAML file. Shared defaults live in a base file, experiments inherit from it
with `extends` and change only what differs:

```yaml
# configs/base.yaml (abridged)
name: base
data:
  csv: data/tdm_train_uniform_100K.csv
  features: [A_11, A_21, A_31, A_12, A_22, A_32, A_13, A_23, A_33]
  targets:
    - name: res_strain
      columns: [res_11, res_22, res_33, res_12, res_13, res_23]
    - name: res_vort
      columns: [res_21, res_31, res_32]
  val_fraction: 0.1
  test_fraction: 0.1
model:
  type: mlp
  hidden: [128, 128, 128]
  activation: relu
loss:
  type: mse
training:
  epochs: 100
  batch_size: 4096
  seed: 42
  optimizer: {type: adam, lr: 1.0e-3}
  scheduler: {type: plateau, patience: 5, factor: 0.5}
  early_stopping: {patience: 15}
```

```yaml
# configs/tdm_res_shear.yaml: predict residual and shear tensors jointly
extends: base.yaml
name: tdm_res_shear
data:
  targets:
    - {name: res_strain, columns: [res_11, res_22, res_33, res_12, res_13, res_23]}
    - {name: res_vort, columns: [res_21, res_31, res_32]}
    - {name: shear, columns: [shear_11, shear_21, shear_31, shear_12, shear_22, shear_32, shear_13, shear_23, shear_33]}
loss:
  consistency_weight: 1.0
```

- **Target groups.** Targets are named groups of columns. Each group gets its own loss term,
  weight and curve in the logs; layer sizes follow from the column lists.
- **Overrides.** `--set key.path=value` changes any value from the command line and is validated
  like the file itself.
- **Split.** `data.split_seed` is separate from `training.seed`, so runs with different seeds
  share the same test set.

### Loss options

| Key | Effect |
|---|---|
| `loss.type` | element-wise base loss: `mse` or `huber` |
| `targets[].weight` | weight of a target group in the total loss |
| `loss.consistency_weight` | penalty on the violation of `pack(A) = res + shear` when both tensors are predicted |
| `loss.norm_weight` | additional loss on the three Frobenius norms implied by the predicted tensors |
| `loss.weighting: relative` | per-sample weight `1 / (mean(target²) + relative_floor²)`: relative instead of absolute error |
| `loss.weighting: vortex` | samples with non-zero residual vorticity weighted by `vortex_weight` |

## Extending

Models, element-wise losses and derived columns are registered by name:

```python
from torch import nn
from vortexnet.models import register_model

@register_model("my_net")
class MyNet(nn.Module):
    def __init__(self, config, n_in: int, n_out: int) -> None:
        ...
```

```python
from vortexnet.losses import register_loss

@register_loss("abs")
def absolute_error(prediction, target):
    return (prediction - target).abs()
```

```python
import numpy as np
from vortexnet.data.derived import register

register("a_trace", ("A_11", "A_22", "A_33"), lambda a, b, c: a + b + c)
```

A new model or loss name also has to be added to the corresponding `Literal` in
`config/schema.py`, which is what keeps configs with typos from running.

Training behaviour is extended with callbacks (`on_epoch_end`, `on_train_end`); checkpointing,
early stopping, history, console output and the live plot are all implemented this way.

## Python API

The CLI is a thin layer over functions that can be called from scripts:

```python
from vortexnet.config import load_config
from vortexnet.evaluation import evaluate_run
from vortexnet.training import fit

config = load_config("configs/tdm_res.yaml", overrides=["training.seed=7"])
result = fit(config, plot=True)
print(result.metrics["test"])

report = evaluate_run("outputs/tdm_res/seed_7", csv="data/other.csv")
print(report["subsets"]["vortex"]["res_vort"])
```

## Layout

```
src/vortexnet/
├── config/        schema (pydantic) and loading (extends, overrides)
├── data/          CSV cache, derived columns, split, batching
├── models.py      model registry, MLP
├── losses.py      loss registry, grouped loss, weighting, physics penalties
├── tdm.py         triple-decomposition helpers shared by losses and evaluation
├── training.py    fit, callbacks
├── sweep.py       grids, resumable sweeps, result tables
├── evaluation.py  errors per subset, vortex detection, inference time
├── plotting.py    training curves
└── cli.py         command line
configs/           base config, example experiments, example sweep
tests/             pytest
```

## Development

```bash
uv run pytest           # tests
uv run ruff check .     # lint
uv run ruff format .    # format
```

## License

MIT, see [LICENSE](LICENSE).
