# FRvL

Flow reconstruction and prediction from sparse space-time observations via latent ECI sampling.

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
