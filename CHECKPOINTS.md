# Checkpoints

The [machine-readable catalog](frvl/checkpoints.json) lists 62 artifacts, including alternate model sizes, observation schedules and split-specific comparisons. A single trained model can have many stored parameters. We count a tensor dictionary or one complete Orbax step directory as one artifact, irrespective of its number of download parts.

| Release | Artifacts | Contents |
|---|---:|---|
| [burgers-v1](https://github.com/mwjwbx/FRvL/releases/tag/burgers-v1) | 3 | Burgers encoder and decoder, prior and previous-window model |
| [fields-v1](https://github.com/mwjwbx/FRvL/releases/tag/fields-v1) | 2 | Kolmogorov and cylinder vorticity autoencoders |
| [models-v1](https://github.com/mwjwbx/FRvL/releases/tag/models-v1) | 16 | Seven latent priors, five conditional models and four additional autoencoders |
| [baselines-v1](https://github.com/mwjwbx/FRvL/releases/tag/baselines-v1) | 25 | FNO, S3GM, LMFM, ECI and physical-space controls |
| [fundiff-v1](https://github.com/mwjwbx/FRvL/releases/tag/fundiff-v1) | 15 | FunDiff FAE and DiT trees for Burgers, Kolmogorov and cylinder experiments |
| [burgers-multires-v1](https://github.com/mwjwbx/FRvL/releases/tag/burgers-multires-v1) | 1 | Separate Burgers autoencoder trained on two grids |

## Select a download

From the repository root, run any of the following commands after installing the dependencies. The full archive occupies 14,028,484,922 bytes. Allow extra disk space for a temporary copy of the largest selected file.

```bash
python -m frvl.archive --list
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

## Scope of the archive

The three demonstrations use historical patch encoders. The coordinate encoder in the source tree has a separate architecture. Its structural test uses random initialization. The separate Burgers representation run was recovered from the training archive at epoch 200. Its paired grids are 1024 × 16 and 512 × 8, with a representation weight of 0.001. It uses a patch encoder. We verified both forward passes, but cannot attribute any specific table entry to that file. Keep the original Burgers prior paired with its own encoder and decoder. The missing FunDiff pairs below cannot be reconstructed by picking a nearby step.

| FunDiff experiment | FAE step | DiT step | Available from this release |
|---|---:|---:|---|
| Kolmogorov velocity, trajectory split | 10620 | 4410 | FAE only |
| Kolmogorov velocity, alternate split | 55260 | 7335 | DiT only |
| Kolmogorov vorticity, alternate split | 240600 | 97227 | DiT only |
| Cylinder, main comparison | 229881 | 4921 | Both |
| Cylinder, alternate split | 207385 | 87875 | Both |

The archive also contains additional Burgers and Kolmogorov configurations. POD requires a basis fitted to the training data. The archived LLS comparison has no separate trained checkpoint in the collection. These releases support inference and inspection of the retained models. They do not establish complete reproduction of every table or video.
