# FRvL

Flow reconstruction and prediction from sparse space-time observations via latent ECI sampling.

[Training and inference](training/README.md) · [Coordinate models](#coordinate-models) · [Burgers example](#run-a-two-window-burgers-reconstruction) · [Blind forecast](#blind-burgers-forecast) · [Checkpoint catalog](CHECKPOINTS.md) · [Data generators](datasets/README.md) · [2D inference](#two-dimensional-examples) · [Physical diagnostics](#physical-diagnostics)

## Sparse reconstruction in motion

Read each row from left to right. The first panel shows the observed samples, the second the FRvL reconstruction, the third the corresponding reference and the fourth the pointwise absolute error. These three archived runs use approximately 5% random measurements. The previews show every second frame. The videos retain all 200 frames at 20 fps. The scale stays fixed throughout each sequence.

### Burgers velocity

[![Burgers velocity animation showing observations, reconstruction, reference and absolute error](media/burgers.gif)](media/burgers.mp4)

[Full-resolution MP4 · 200 frames](https://raw.githubusercontent.com/mwjwbx/FRvL/main/media/burgers.mp4)

### Kolmogorov vorticity

[![Kolmogorov vorticity animation showing observations, reconstruction, reference and absolute error](media/kolmogorov.gif)](media/kolmogorov.mp4)

[Full-resolution MP4 · 200 frames](https://raw.githubusercontent.com/mwjwbx/FRvL/main/media/kolmogorov.mp4)

### Cylinder wake

[![Cylinder wake animation showing observations, reconstruction, reference and absolute error](media/cylinder.gif)](media/cylinder.mp4)

[Full-resolution MP4 · 200 frames](https://raw.githubusercontent.com/mwjwbx/FRvL/main/media/cylinder.mp4)

The movies are archived experiment outputs from the Burgers random layout and the two matched random-sensor comparisons. The demonstration below uses a separate generated input.

## Run a two-window Burgers reconstruction

Use Python 3.10 or newer. From the root of a fresh clone, run

```bash
python -m pip install -r requirements.txt
python -m frvl.download
python -m frvl.demo
```

The [Burgers checkpoints](https://github.com/mwjwbx/FRvL/releases/tag/burgers-v1) contain only inference tensors. The downloader verifies each file against the SHA-256 in [the configuration](frvl/burgers.json). Loading is strict. The script works on CPU or with `--device cuda`.

The example integrates one periodic trajectory and observes a random 5% of its space-time sites. Two windows of 16 frames overlap by four frames. A separate dense-window check exercises the encoder and standalone prior. The sparse sampler uses only masked values and its own conditional checkpoint, which includes the frozen backbone. It never receives the dense check's latent code. Its output file contains `truth`, `mask` and `prediction` in physical units with shape [1024, 28].

```bash
python -m frvl.demo --physics 0.2 --steps 3 --iterations 4 --output physics.npz
python -m frvl.demo --input my_trajectory.npy --output reconstruction.npz
```

The optional weight activates the finite-volume penalty during guided updates. The first command uses a small smoke-test budget. Supply a finite array of shape [1024, T], T at least 16, sampled at intervals of 0.01. Keep the original normalization statistics. The demo uses a generated initial condition, so its relative error measures this example only.

## Blind Burgers forecast

[Protocol and batch commands](experiments/README.md) · [Forecast code](frvl/extrapolate.py)

After downloading the Burgers weights, run a paired comparison on one new periodic solution.

```bash
python -m frvl.extrapolate --device cuda --case 20261231 --output runs/20261231 --physics 0.2 0.02 0.005
```

The sampler receives 16 frames ending at time 2.00. All later values, including those at both ends of the grid, are withheld. The script writes the predicted fields and scores only the next 50 frames. The zero-weight control runs automatically. Use `--device cpu` if CUDA is unavailable.

## Training

Use the [training guide](training/README.md) to train a window autoencoder, fit its latent prior and learn a previous-window branch with the backbone frozen. The guide includes data shapes, trajectory splits and separate commands for training and sparse inference. For a quick CPU test of the four profiles, run

```bash
python -m training.smoke --all
```

For the physical consistency experiments see the [Burgers sampler](frvl/extrapolate.py) and the [Kolmogorov vorticity example](training/README.md#kolmogorov-physical-consistency-with-archived-weights).

## Coordinate models

[Download the coordinate models](https://github.com/mwjwbx/FRvL/releases/tag/coordinates-v1) for Burgers, Kolmogorov vorticity and the cylinder wake. Each set includes a window autoencoder, a prior and a conditional generator. From the repository root run

```bash
python -m frvl.archive --tag coordinates-v1 --inspect
python -m frvl.coordinate_models all
```

The check runs the encoder, evaluates both latent velocities, and decodes point queries. Each generator is paired to its exact autoencoder by a fingerprint of the weights. These three sets come from separate training runs. The sparse demos use their original patch encoders. See the [model catalog](CHECKPOINTS.md) for the configuration and scope of each release.

The original implementation draws on [FunDiff](https://github.com/sifanexisted/fundiff) for the function autoencoder design. The article describes the data protocols and the associated methods.

## Two-dimensional examples

For sparse reconstruction on a generated Kolmogorov trajectory, run

```bash
python -m frvl.archive kol2d-autoencoder conditional-kol2d --inspect
python -m datasets.kolmogorov --frames 24 --duration 11.5 --output kol.npy
python -m frvl.sparse kol2d kol.npy --fraction .05 --frames 24 --output kol-reconstruction.npz
```

For the cylinder case first follow the [solver setup](datasets/README.md), then run

```bash
python -m frvl.archive cylinder2d-autoencoder conditional-cylinder2d --inspect
python -m datasets.cylinder --frames 12 --duration 1.2 --output wake.npy
python -m frvl.sparse cylinder2d wake.npy --fraction .05 --frames 12 --output wake-reconstruction.npz
```

The input is vorticity in physical units with axes [sample,x,y,time] or [x,y,time]. Each command reconstructs two overlapping windows. The previous-window model contains its backbone. The two-dimensional examples use observation and overlap guidance with zero physics weight. The full fields are used to generate and score the observations. The sampler receives only the masked data. For actual sparse measurements, store unobserved values as NaNs and omit `--fraction`. Files contain the observation mask, values, valid spatial cells and reconstruction. The dense evaluation example additionally saves the reference.

For a single dense window without the conditional generator, use

```bash
python -m frvl.download --fields
python -m frvl.reconstruct kol2d kol.npy --output kol-decoded.npy
```

See the [checkpoint catalog](CHECKPOINTS.md) for release tags, SHA-256 checks, model pairings and known gaps. The examples use small optimization budgets to demonstrate the pipeline. Their metrics apply to their inputs and settings only.

## Physical diagnostics

[diagnostics.py](frvl/diagnostics.py) provides functions for saved vorticity sequences. The first returns kinetic energy and relative velocity error on complete nonzero Fourier shells of the periodic unit square. The second takes a wake signal, recording interval, cylinder diameter and inlet speed. It removes the mean, applies a Hann window and returns the one-sided power spectral density, dominant nonzero frequency and Strouhal number.

```python
import numpy as np
from frvl.diagnostics import shells, wake

with np.load("kol-reconstruction.npz") as d:
    k, reference_energy, predicted_energy, velocity_error = shells(d["truth"], d["prediction"])
```

For a 200-frame wake on the 128 by 128 grid, use `wake(field[64, 64, 50:200], dt, diameter, inlet)` for each method with the same trajectory parameters and probe. Use the inlet speed of that trajectory. The short cylinder example above is too brief to measure a reliable shedding frequency.

For the regional comparison, call `wake_region(field[..., 50:200], dt=0.1)` from `frvl.diagnostics` on each 200-frame wake. It evaluates the periodogram separately at 2,501 grid sites from one to four diameters downstream and up to one diameter from the centreline. It then averages power at each frequency. The relative spectral discrepancy is the sum of absolute differences over positive frequencies divided by the sum of reference powers on the same bins.

### Measurement noise and conservation

For a reconstruction with a fully observed history, align the reference and prediction at the same starting frame. Use time as the last axis. The noise comparison evaluates the next 50 frames while intermittent or coarse measurements continue. Pass a spatial boolean mask with `valid=fluid` to exclude a solid body.

```python
from frvl.diagnostics import post_history_error, noise_response, mean_vorticity_error

# One pair of aligned arrays with 17 complete frames followed by 50 target frames.
score = post_history_error(reference, prediction, history=17, frames=50)
# Group these scores by noise level and trial for one flow, layout and sampler.
# Rows correspond to 0.1%, 0.5%, 1% and 2% of the clean measurement standard deviation.
medians, percent_change = noise_response(scores_by_level_and_trial)
```

For periodic vorticity with zero-mean forcing, compare the predicted and reference spatial means at each time. On a separate forecast interval, call `by_frame, average = mean_vorticity_error(reference, prediction)` with the two forecast arrays only. Report the full-field relative error alongside this diagnostic, since positive and negative errors can cancel in the spatial mean.

### Temporal constraint for intermittent wake imaging

`refine_wake_piv(decoded, acquired, lag=5, weight=20.0)` in [diagnostics.py](frvl/diagnostics.py) accepts reconstructed fields with time last and a boolean vector marking frames with measurements. For the 50-frame wake interval with one PIV image every four frames, use `acquired = np.arange(50) % 4 == 0`. Each fluid site is treated separately. The decoded values at PIV times stay fixed. All other times minimize the sum of squared deviations from the original reconstruction plus a penalty on squared second differences at the specified lag.

The defaults come from an earlier interval of the same wake. The mean autocorrelation of centered reconstructions on frames 151–190 peaked at lag five among lags 1–12. A second difference and weight 20 minimized mean relative error on 40 calibration runs. Both sampling modes then used the same settings on frames 201–250. Each centered difference uses decoded values on both sides of its central time. This requires the complete interval and precludes causal forecasting. Reassess the recurrence if the trajectory, flow parameters or time resolution change.

## Repository map

| Location | Contents |
|---|---|
| [training](training/README.md) | Window training, flow matching and inference with new models |
| [frvl/coordinate_models.py](frvl/coordinate_models.py) | Matched coordinate models and strict loading checks |
| [frvl/kolmogorov.py](frvl/kolmogorov.py) | Vorticity transport on the periodic grid and across window boundaries |
| [frvl/demo.py](frvl/demo.py) | Masked Burgers inference with optional finite-volume guidance |
| [frvl/extrapolate.py](frvl/extrapolate.py) | Blind paired forecasts with a separate random stream for control volumes |
| [frvl/flow.py](frvl/flow.py) | Conditional latent generator, endpoint corrections and overlap penalties |
| [frvl/coordinates](frvl/coordinates) | Separate coordinate encoders with global aggregation, continuous local tokens and query decoding |
| [frvl/reconstruct.py](frvl/reconstruct.py) | Chunked decoding of dense 2D fields |
| [frvl/archive.py](frvl/archive.py) | Resumable checkpoint downloads and verification |
| [frvl/sparse.py](frvl/sparse.py) | Sparse Kolmogorov and cylinder vorticity reconstruction |
| [datasets](datasets) | Periodic Burgers, forced Kolmogorov vorticity and cylinder-wake scripts |
| [tests](tests) | CPU model and numerical checks |

Run `python -m unittest discover -s tests -v` after downloading the Burgers weights. Run `python -m frvl.coordinate_models all` to check the nine trained coordinate-model files separately.
