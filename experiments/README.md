# Temporal extrapolation of periodic Burgers solutions

This experiment uses the historical patch encoder, its conditional checkpoint and the periodic solver in this repository. It tests a time interval beyond the training horizon with the same equation, domain and viscosity. It cannot establish transfer to new equations or geometries.

## Reproduce the comparison

Run these commands at the repository root. The output directories are local. The sampler also supports CPU inference, which can be slow.

```bash
python -m pip install -r requirements.txt
python -m frvl.download
for case in 20261231 20261232 20261233 20261234 20261235 20261236 20261237 20261238
do
    python -m frvl.extrapolate --device cuda --case "$case" --output "runs/$case" --physics 0.2 0.02 0.005 || exit 1
done
python experiments/compare.py runs
```

Each case ID seeds a different initial condition. The separate development case 20261230 is excluded. All eight evaluation runs use sampler seed 42. Device, library versions and floating-point precision can affect the optimizer trajectory.

| Setting | Value |
|---|---|
| PDE | Periodic viscous Burgers on [-1, 1), viscosity 0.001 |
| Reference grid | 1024 cells, solver step 0.0005, stored interval 0.01 |
| Input | All grid points from 1.85 through 2.00, inclusive |
| Blind forecast | All grid points from 2.01 through 2.50, inclusive, with no future boundary data |
| Sampling | Sequential windows of 16 frames, four overlapping frames |
| Guidance | 40 flow steps per window, two guided updates, L-BFGS limit 30 with the release annealing schedule |
| Finite volumes | 32 interior and 16 cross-window samples, separate random generator |
| Primary comparison | Fixed physical coefficient 0.2 versus zero at the same inference budget |
| Exploratory comparisons | Coefficients 0.02 and 0.005, each versus the same control |

The sampler receives only a copy of the input history and a NaN-filled forecast region. It uses checkpoint normalization. At each guided update the selected coefficient weights the normalized finite-volume term. The generator used to sample control volumes is independent of latent and overlap sampling. The script checks that the control-volume stream advances only in positive-weight runs and that paired runs end with the same shared generator state.

Each case writes `forecast.npz` with the history, reference tail and all predicted tails in physical units, plus `scores.csv` with run settings and scores. The main score is the Euclidean norm of the error across the entire forecast divided by the reference norm over the same entries. The last-frame score is secondary. The summary uses an equal weight for each initial condition and reports paired changes. Negative changes indicate lower errors. This is a separate experiment with a reduced optimization budget, independent of the archived reconstruction tables.

The reported percentage change divides the difference of mean errors by the mean control error. The percentile interval resamples eight paired trajectories with replacement 50,000 times using NumPy seed 42. These descriptive intervals reflect initial-condition variation for a single sampler seed. They do not estimate variability across sampler seeds.
