# Checkpoints

The [machine-readable catalog](frvl/checkpoints.json) lists 74 artifacts, including alternate model sizes, observation schedules and split-specific comparisons. A single trained model can have many stored parameters. We count a tensor dictionary or one complete Orbax step directory as one artifact, irrespective of its number of download parts.

| Release | Artifacts | Contents |
|---|---:|---|
| [coordinates-v1](https://github.com/mwjwbx/FRvL/releases/tag/coordinates-v1) | 9 | Matched autoencoder, prior and conditional model for each of the three scalar fields |
| [fundiff-alternates-v1](https://github.com/mwjwbx/FRvL/releases/tag/fundiff-alternates-v1) | 3 | Additional Kolmogorov comparison checkpoints at the saved validation steps |
| [burgers-v1](https://github.com/mwjwbx/FRvL/releases/tag/burgers-v1) | 3 | Burgers encoder and decoder, prior and previous-window model |
| [fields-v1](https://github.com/mwjwbx/FRvL/releases/tag/fields-v1) | 2 | Kolmogorov and cylinder vorticity autoencoders |
| [models-v1](https://github.com/mwjwbx/FRvL/releases/tag/models-v1) | 16 | Seven latent priors, five conditional models and four additional autoencoders |
| [baselines-v1](https://github.com/mwjwbx/FRvL/releases/tag/baselines-v1) | 25 | FNO, S3GM, LMFM, ECI and physical-space controls |
| [fundiff-v1](https://github.com/mwjwbx/FRvL/releases/tag/fundiff-v1) | 15 | FunDiff FAE and DiT trees for Burgers, Kolmogorov and cylinder experiments |
| [burgers-multires-v1](https://github.com/mwjwbx/FRvL/releases/tag/burgers-multires-v1) | 1 | Separate Burgers autoencoder trained on two grids |

## Select a download

From the repository root, run any of the following commands after installing the dependencies. The full archive occupies 14,955,734,015 bytes. Allow extra disk space for a temporary copy of the largest selected file.

```bash
python -m frvl.archive --list
python -m frvl.archive --tag coordinates-v1 --inspect
python -m frvl.coordinate_models all
python -m frvl.archive --tag fundiff-alternates-v1 --inspect
python -m frvl.archive burgers-multires --inspect
python -m frvl.multires
python -m frvl.archive kol2d-autoencoder conditional-kol2d --inspect
python -m frvl.archive cylinder2d-autoencoder conditional-cylinder2d --inspect
python -m frvl.archive --tag models-v1 --inspect
python -m frvl.archive --all --inspect
python -m frvl.archive --all --offline --inspect
```

By default files are placed in `weights/`. The downloader checks each part, assembles the pieces in order and verifies the whole file against the catalog. Rerun the same command to reuse complete parts. An existing file with an unexpected digest must be moved aside first. Use `--directory PATH` to choose a different destination. The offline command checks local copies without network access.

PyTorch files are tensor dictionaries for inference. Load them with `torch.load(path, weights_only=True, map_location="cpu")`. SHA-256 values refer to the exported dictionaries. Where present, `original_sha256` identifies the original training file before removal of extra state. The ZIP files preserve the Orbax metadata, index and shards together. Unpack each into its own directory before using the matching FunDiff configuration. Two archives can have the same step number and different data splits.

## Pairing and validation

- The Burgers demo uses all three files from burgers-v1. Its shape and scaling parameters are in [burgers.json](frvl/burgers.json).
- Each conditional file includes the backbone. Its `config.prior` key identifies the matching architecture in the catalog. Use the corresponding prior's `config.autoencoder` entry to find the decoder. For example, `conditional-kol2d` uses the architecture of `prior-kol2d_B` and the decoder from `kol2d-autoencoder`. No separate prior file is needed for the sparse 2D demo.
- Run `python -m frvl.check_models all` after downloading models-v1 to exercise strict parameter loading and a small CPU forward pass for all 16 models. Provide one or more individual names to test a subset. See [the main instructions](README.md) for end-to-end examples.
- The comparison archive supports integrity checks. Its S3GM files cover several window lengths and strides, FNO includes separate boundary-condition variants, and the direct generators are physical-space controls. The original comparison training and evaluation environments are outside this repository. The ZIP inspection tests the tree and CRCs. It does not run a JAX restoration.

## Coordinate-model runs

The names `coordinates-burgers1d`, `coordinates-kol2d` and `coordinates-cylinder2d` identify three separate training runs. Append `-autoencoder`, `-prior` and `-conditional` to obtain the three names for each flow. For example,

```bash
python -m frvl.archive coordinates-kol2d-autoencoder coordinates-kol2d-prior coordinates-kol2d-conditional --inspect
python -m frvl.coordinate_models kol2d
```

Each window code has shape 256 × 128. The generator has four DiT blocks with width 256 and eight heads. The loader checks the original encoder fingerprint and equality of the frozen backbone in the two generators before running inference. The catalog includes the field normalization, spatial range and time grid. The cylinder training run used a historical grid for which convergence was not verified.

The coordinate models have different training settings from the archived benchmark runs. For the original sparse examples use the matching patch models listed above. The standalone Burgers multiresolution autoencoder at epoch 200 accepts 1024 × 16 and 512 × 8 fields. Its training representation weight was 0.001. Its validation covers the two forward passes only.

## FunDiff comparison runs

For new tests, the following table pairs models using the recorded training job, field shape and data split. The historical evaluation and the archived validation selection used different steps in the first three rows. The original DiT 4410 and FAE 55260 and 240600 files have not been recovered. The alternatives cannot establish the corresponding published scores. The [pairing metadata](frvl/fundiff_pairs.json) gives the split, layer sizes and identifiers.

| Experiment | Evaluated FAE / DiT | Available FAE / DiT |
|---|---|---|
| Kolmogorov velocity, trajectory split | 10620 / 4410 | 10620 / 6165 |
| Kolmogorov velocity, frame split | 55260 / 7335 | 54720 / 7335 |
| Kolmogorov vorticity, frame split | 240600 / 97227 | 151848 / 97227 |
| Cylinder, main comparison | 229881 / 4921 | 229881 / 4921 |
| Cylinder, alternate split | 207385 / 87875 | 207385 / 87875 |

For the first three pairs, the internal step numbers and all numeric arrays in the six archived trees were checked with TensorStore. The comparison scripts require their respective training environments. POD requires a basis fitted to the selected training data.
