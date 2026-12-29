# Rebuilding example fields

Use the repository root as the working directory. All four generators write new numerical solutions. They are intended for checking the data pipeline and exercising inference. They do not regenerate the published train/test IDs or guarantee the same floating-point trajectories as the archived datasets.

## Periodic Burgers velocity

```bash
python -m datasets.burgers --samples 2 --output data/burgers.npy
python -m datasets.burgers_long --num_samples 1 --output data/long.h5
```

The first command draws low-mode initial conditions and returns [N,1024,201] at 0.01 time intervals. It uses the project's semi-implicit spectral solver and a PDEBench-style initial ensemble. For the original reference data see [PDEBench](https://github.com/pdebench/PDEBench). The archived long-sequence generator uses its own initial ensemble and writes [N,1024,403] in HDF5. Viscosity is 0.001 on the periodic interval [-1,1].

To reconstruct one window pair using the first dataset, run

```bash
python -c "import numpy as np; np.save('example.npy',np.load('data/burgers.npy')[0,:,:28])"
python -m frvl.demo --input example.npy
```

## Forced periodic vorticity

```bash
python -m datasets.kolmogorov --frames 16 --duration 1.5 --output data/kol.npy
python -m frvl.reconstruct kol2d data/kol.npy --output kol-decoded.npy
```

This short test uses the 64 × 64 native spatial grid. The generator defaults to 200 frames over 100 time units, with viscosity 0.0001, a stationary diagonal sine forcing and a Gaussian random field with alpha 2.5 and tau 7. The initial frame is included. The integrating-factor RK4 solver rounds the substep count per interval to keep output times exact. Gaussian spectrum follows the [Fourier neural operator data generator](https://github.com/zongyi-li/fourier_neural_operator). Use --device cuda for a compatible GPU.

## Cylinder wake

Use Python 3.10 and a separate Taichi dependency. The external solver is pinned to the same source as the archived solver. It is fetched from [takah29/2d-fluid-simulator](https://github.com/takah29/2d-fluid-simulator).

```bash
python -m pip install 'taichi==1.6.0'
git clone https://github.com/takah29/2d-fluid-simulator.git vendor/2d-fluid-simulator
git -C vendor/2d-fluid-simulator checkout ebd5d75f91a5361a5d616615805811accacf2f13
python -m datasets.cylinder --frames 8 --duration .8 --output data/wake.npy
python -m frvl.reconstruct cylinder2d data/wake.npy --output wake-decoded.npy
```

The historical padded CIP–MAC configuration uses a nominal obstacle centre (0.2,0.5), radius 0.08, a unit square and Re 1000. The geometry is discretized in integer cells. Fixed time steps and a centre crop follow the historical convention. The first frame is saved after advancing the flow. Consult the accompanying metadata for actual times and inlet speeds. These examples are not a grid-convergence study. The default is 200 outputs over 20 nominal time units. The example above uses eight early frames only.

The 2D files use [sample,x,y,time]. The two optional decoders require the weights downloaded by `python -m frvl.download --fields`.
