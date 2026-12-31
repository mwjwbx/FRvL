# Train FRvL and reconstruct a masked trajectory

Run these commands in the repository root after installing `requirements.txt`.
The training launcher uses the [coordinate encoders](../frvl/coordinates), the [continuous decoder](../frvl/autoencoder.py) and the [DiT, ControlNet and ECI implementation](../frvl/flow.py) in this repository. It consolidates the window, query and flow-matching routines from the research scripts `trainFAE_rep`, `trainGen_uncond` and `trainGen_cond` into a portable training loop. It trains fresh models. Its output files are separate from the archived [checkpoint releases](../CHECKPOINTS.md).

## CPU test

```bash
python -m training.smoke
python -m training.smoke --all
```

The first command solves three small periodic Burgers trajectories. Two are used to train the three networks. The third supplies a 5% sample for sequential and parallel inference. The sequential test also evaluates the physical loss with a fixed weight of 0.1. The second command adds small synthetic tensor tests for the two-dimensional profiles. Both commands use temporary directories and check numerical execution only.

## Full-size Burgers example with a short training budget

```bash
python -m datasets.burgers --samples 3 --frames 28 --output data/all.npy
python - <<'PY'
import numpy as np
x = np.load("data/all.npy")
np.save("data/train.npy", x[:2])
keep = np.random.default_rng(42).random(x[-1].shape) < .05
np.save("data/obs.npy", np.where(keep, x[-1], np.nan))
PY
python -m training.train burgers data/train.npy runs/example --train-only --epochs 1 --batch 1 --batches 2 --queries 128
python -m training.infer runs/example data/obs.npy runs/example/field.npy --steps 2 --iterations 2 --physics .1
```

The example exercises full network dimensions with two minibatches per stage. Use a new directory for each run. Increase the budgets for scientific use. The sampler receives a single measured field in physical units, with NaN at missing points, including future times to be predicted. The output has the same axes and units. Use `--parallel` for joint correction before continuation. The default is sequential. The finite-volume option in this entry point supports Burgers. For the two-dimensional examples the physical weight is zero.

## Training data

Supply floating-point NPY arrays of complete trajectories. The loader memory-maps the array. The [data generators](../datasets/README.md) produce the three scalar layouts below. The velocity experiment requires an external pair of velocity components.

| Profile | Axes of training array | Window length | Shift | Coarsening factors |
|---|---|---:|---:|---|
| `burgers` | N × 1024 × T | 16 | 4 | 1, 2 |
| `kol2d` | N × 64 × 64 × T | 16 | 8 | 1, 2, 4 |
| `cylinder2d` | N × 128 × 128 × T | 8 | 4 | 1, 2, 4 |
| `velocity` | N × 2 × 256 × 256 × T | 32 | — | 1 |

Provide at least one window plus its shift. Exclude all extrapolation intervals from the input training array. The default trajectory partition is 90% training, 5% validation and 5% test with seed 42 and requires at least 20 trajectories. The launcher reserves both holdouts before extracting windows and records their IDs. It saves the latest epoch of each stage. Use `--train-only` for a previously separated training file. New splits can differ from historical experiment IDs.

```bash
python -m training.train burgers data/burgers.npy runs/burgers --device cuda
python -m training.train kol2d data/kol.npy runs/kol --device cuda
python -m training.train cylinder2d data/wake.npy runs/wake --device cuda
python -m training.train velocity data/velocity.npy runs/velocity --device cuda
```

[Model settings](models.py) give the published network dimensions, learning rates, epoch counts, minibatch sizes and condition noise. [Training](train.py) visits every valid start time. It chooses a grid uniformly per minibatch, interpolates all space and time axes together and draws up to 4,096 decoder queries without replacement. It fits the posterior mean with squared field error and adds the KL term only for velocity. The DiT learns the finest-grid latent distribution. The branch copies and freezes the trained backbone, then learns from the earlier window on a randomly chosen grid and the later window on the finest grid. The velocity experiment ends after fitting the prior.

Use `--encoder patch` for the historical single-grid scalar variant. It follows the released patch configurations, including the 12-sample Burgers shift. Keep all files from one run together. A run contains `run.json`, `ae.pt`, `prior.pt` and, for the scalar fields, `branch.pt`. The JSON records the effective model recipe, command options and trajectory IDs. Tensor dictionaries load strictly. The inference launcher checks that the branch retains the frozen prior. The downloadable models have their own normalization and metadata. Use the [release examples](../README.md) for those models.

## Kolmogorov physical consistency with archived weights

The separate [Fourier example](../frvl/kolmogorov.py) uses the archived scalar 64 × 64 model and the protocol of Table 8. It reads physical vorticity in a 67-frame segment and the known time-independent forcing. To construct an input from a complete reference trajectory, save the trajectory as an array of shape [64,64,T] with the initial state at index 0, and its forcing as [64,64]. Use float32 in physical units.

```bash
python -m frvl.archive kol2d-autoencoder conditional-kol2d --inspect
python - <<'PY'
import numpy as np
from frvl.kolmogorov import table_mask
u = np.load("trajectory.npy")
force = np.load("forcing.npy")
start = 200
segment = u[..., start-17:start+50]
mask = table_mask("boundary")
np.savez("input.npz", observed=np.where(mask, segment, np.nan), force=force)
PY
python -m frvl.kolmogorov input.npz off.npy --device cuda --physics 0
python -m frvl.kolmogorov input.npz on.npy  --device cuda --physics 0.1
python -m unittest discover -s tests -p test_kolmogorov.py
```

The first 17 frames are fully observed. The remaining 50 carry only the two outer layers per edge or the samples selected by `table_mask("random")`. The latter leaves 2,024 target observations. The table uses target start indices 150 and 200, a spacing of 0.502, seed 42, 40 flow steps and an L-BFGS limit of 28. The reported errors are the mean of the three individual relative L2 errors on the 50 target frames, for trajectories 475–477. Reproducing these numbers requires the original trajectories and forcing. The tuning trajectory 481 with spacing 0.501 is excluded. For a short execution check, append `--steps 2 --iterations 1` to both commands.

The sampler differentiates through the decoder and the velocity recovered by Poisson inversion. It samples every second spatial point, truncates the residual at wavenumber five and averages the seven trapezoidal steps between local indices 8 and 15. From the second generated window onward, the interval from previous index 15 to current index 8 receives equal weight as a separate group. The physical coefficient multiplies this loss directly. The earlier `frvl.sparse` command keeps its original defaults.
