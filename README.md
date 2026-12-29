# FRvL

Flow reconstruction and prediction from sparse space-time observations via latent ECI sampling.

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

## Scope

These are historical Burgers checkpoints. The supplied encoder uses patch tokens and a Perceiver. The global and local coordinate branches in the full FRvL design use a different encoder. These weights do not establish reproduction of the full benchmark tables. Neither training data nor optimizer state is included.

The original implementation draws on [FunDiff](https://github.com/sifanexisted/fundiff) for the function autoencoder design. The article describes the data protocols and the associated methods.

## Two-dimensional examples

```bash
python -m frvl.download --fields
python -m datasets.kolmogorov --frames 16 --duration 1.5 --output kol.npy
python -m frvl.reconstruct kol2d kol.npy --output kol-decoded.npy
```

The [2D release](https://github.com/mwjwbx/FRvL/releases/tag/fields-v1) provides historical Kolmogorov and cylinder **autoencoders**. These two models take complete input windows. They do not supply the sparse 2D flow priors. [Dataset instructions](datasets/README.md) cover initial conditions, the pinned external cylinder solver, axis order, and the difference between example fields and archived test cases.

## Repository map

| Location | Contents |
|---|---|
| [frvl/demo.py](frvl/demo.py) | Masked Burgers inference with optional finite-volume guidance |
| [frvl/flow.py](frvl/flow.py) | Conditional latent generator, endpoint corrections and overlap penalties |
| [frvl/coordinates](frvl/coordinates) | Separate coordinate encoders with global aggregation, continuous local tokens and query decoding |
| [frvl/reconstruct.py](frvl/reconstruct.py) | Chunked decoding of dense 2D fields |
| [datasets](datasets) | Periodic Burgers, forced Kolmogorov vorticity and cylinder-wake scripts |
| [tests](tests) | CPU model and numerical checks |

Run `python -m unittest discover -s tests -v` after downloading the Burgers weights. The coordinate model test exercises randomly initialized layers with a separate configuration. It must never be used to interpret the patch checkpoints as trained coordinate-encoder weights.
