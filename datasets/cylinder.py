"""Historical padded CIP–MAC cylinder generator. Requires the external Taichi solver."""

from pathlib import Path
import argparse
import sys
import numpy as np
import taichi as ti

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vendor" / "2d-fluid-simulator"))
from fs import boundary_condition as bc_module
from fs.solver import CipMacSolver
from fs.fluid_simulator import FluidSimulator
from fs.pressure_updater import RedBlackSorPressureUpdater


@ti.kernel
def compute_vorticity(v: ti.template(), vort: ti.template(), dx: float):
    for i, j in vort:
        if i <= 0 or i >= v.shape[0] - 1 or j <= 0 or j >= v.shape[1] - 1:
            vort[i, j] = 0.0
        else:
            div_dx_v = (v[i + 1, j].y - v[i - 1, j].y) / (2 * dx)
            div_dy_u = (v[i, j + 1].x - v[i, j - 1].x) / (2 * dx)
            vort[i, j] = div_dx_v - div_dy_u


def generate_sample(
    res_x=128,
    res_y=128,
    num_frames=100,
    inflow_velocity=1.0,
    reynolds_num=1000.0,
    time_max=50.0,
    time_warmup=20.0,
    cy_x_phys=0.25,
    cy_y_phys=0.5,
    cy_r_phys=0.1,
):
    dx = 1.0 / res_y
    dt = 0.05 / res_y

    pad_x = res_x // 4
    sim_res_x = res_x + 2 * pad_x
    sim_res_y = res_y

    bc_array = np.zeros((sim_res_x, sim_res_y, 2), dtype=np.float32)
    bc_mask = np.zeros((sim_res_x, sim_res_y), dtype=np.uint8)

    bc_array[0:2, :] = np.array([inflow_velocity, 0.0])
    bc_mask[0:2, :] = 2

    bc_array[-2:, :] = np.array([0.0, 0.0])
    bc_mask[-2:, :] = 3

    bc_array[:, 0:2] = np.array([0.0, 0.0])
    bc_mask[:, 0:2] = 1
    bc_array[:, -2:] = np.array([0.0, 0.0])
    bc_mask[:, -2:] = 1

    cy_x = int(res_x * cy_x_phys) + pad_x
    cy_y = int(res_y * cy_y_phys)
    cy_r = int(res_y * cy_r_phys)
    for i in range(sim_res_x):
        for j in range(sim_res_y):
            if (i - cy_x) ** 2 + (j - cy_y) ** 2 <= cy_r**2:
                bc_mask[i, j] = 1
                bc_array[i, j] = np.array([0.0, 0.0])

    bc = bc_module.BoundaryCondition(bc_array, bc_mask)

    pressure_updater = RedBlackSorPressureUpdater(bc, dt, dx, relaxation_factor=1.3, n_iter=2)

    solver = CipMacSolver(
        boundary_condition=bc,
        pressure_updater=pressure_updater,
        dt=dt,
        dx=dx,
        re=reynolds_num,
        vorticity_confinement=None,
    )
    bc.set_velocity_boundary_condition(solver.v.current)

    fluid_sim = FluidSimulator(solver=solver)

    vort_field = ti.field(dtype=ti.f32, shape=(sim_res_x, sim_res_y))
    vorticity_frames = []

    steps_per_frame = max(1, int((time_max / num_frames) / dt))

    warmup_steps = int(time_warmup / dt)
    for _ in range(warmup_steps):
        fluid_sim.step()

    frames_generated = []
    for frame in range(num_frames):
        for _ in range(steps_per_frame):
            fluid_sim.step()

        actual_solver = fluid_sim._solver
        compute_vorticity(actual_solver.v.current, vort_field, dx)
        vorticity = vort_field.to_numpy()

        cropped_vorticity = vorticity[pad_x : pad_x + res_x, :]
        frames_generated.append(cropped_vorticity)

    return np.stack(frames_generated, axis=-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("wake.npy"))
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--frames", type=int, default=200)
    parser.add_argument("--duration", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    if min(args.samples, args.frames) < 1 or args.size < 32 or args.duration <= 0:
        parser.error("Require a positive duration and counts and size >= 32")
    ti.init(arch=ti.gpu if args.gpu else ti.cpu, cpu_max_num_threads=4)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = np.lib.format.open_memmap(
        args.output,
        mode="w+",
        dtype="float32",
        shape=(args.samples, args.size, args.size, args.frames),
    )
    speeds = np.random.default_rng(args.seed).uniform(0.5, 1.5, args.samples)
    for i, speed in enumerate(speeds):
        fields[i] = generate_sample(
            args.size, args.size, args.frames, float(speed), 1000.0, args.duration, 0.0, 0.2, 0.5, 0.08
        )
        if not np.isfinite(fields[i]).all():
            raise FloatingPointError(f"Nonfinite wake {i}")
        fields.flush()
    dt = 0.05 / args.size
    interval = max(1, int((args.duration / args.frames) / dt)) * dt
    np.savez(
        args.output.with_suffix(".metadata.npz"),
        inlet=speeds,
        times=np.arange(1, args.frames + 1) * interval,
    )


if __name__ == "__main__":
    main()
