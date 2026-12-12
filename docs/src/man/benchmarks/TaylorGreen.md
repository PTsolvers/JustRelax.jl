# Taylor-Green vortex (3D)

## Problem and reference

Steady 3D Stokes flow with constant viscosity, driven by a body force that makes the
Taylor-Green-type velocity field below an exact solution. It checks the convergence
order of the 3D staggered discretization. The setup follows the FVCA8 Stokes
benchmark: P.-E. Angeli, M.-A. Puscas, G. Fauchet, A. Cartalade, *FVCA8 benchmark
for the Stokes and Navier-Stokes equations with the TrioCFD code – benchmark
session* (2017), HAL cea-02434556.

```math
\begin{aligned}
v_x &= -2\cos(2\pi x)\sin(2\pi y)\sin(2\pi z), \\
v_y &= \sin(2\pi x)\cos(2\pi y)\sin(2\pi z), \\
v_z &= \sin(2\pi x)\sin(2\pi y)\cos(2\pi z), \\
P &= -6\pi\sin(2\pi x)\sin(2\pi y)\sin(2\pi z).
\end{aligned}
```

## Setup

| Item | Value |
|---|---|
| Domain | ``[0, 1]^3`` |
| Viscosity | ``\eta = 1`` |
| Body force | ``f_x = 36\pi^2\cos(2\pi x)\sin(2\pi y)\sin(2\pi z)``, ``f_y = f_z = 0`` |
| Boundary conditions | Analytical velocity prescribed on all six faces |
| Pressure | Defined up to a constant; compared with the mean removed |

## How to run

DYREL script: `miniapps/DYREL3D/benchmarks/taylor_green/TaylorGreen_DYREL.jl`,
driven by `miniapps/DYREL3D/benchmarks/RunStokesDYRELBench3D.jl` (set
`benchmark = :taylorGreen` and `nx, ny, nz`):

```sh
julia --project=miniapps --startup-file=no miniapps/DYREL3D/benchmarks/RunStokesDYRELBench3D.jl
```

`error_norms(stokes, geometry)` returns the L2 errors of ``P``, ``v_x``, ``v_y``, ``v_z``.
The APT version is `miniapps/benchmarks/stokes3D/taylor_green/TaylorGreen.jl`
(driver `miniapps/benchmarks/stokes3D/RunStokesBench3D.jl`).

## Results

![Taylor-Green vortex at 32³ cells on the plane x = 0.5: numerical and analytical vertical velocity and pressure agree, the absolute errors are below 2e-4 for the velocity and 7e-3 for the pressure](../../assets/benchmark_taylor_green_fields.png)

![L2 error against grid spacing for pressure and the three velocity components at 8³, 16³ and 32³ cells: all four decrease at second order](../../assets/benchmark_taylor_green_convergence.png)

Discrete L2 errors ``\sqrt{\sum e^2\,\Delta V}``:

| Cells | ``P`` | ``v_x`` | ``v_y`` | ``v_z`` | DYREL iterations |
|---|---|---|---|---|---|
| 8³ | 3.67e-1 | 1.60e-2 | 8.37e-3 | 8.37e-3 | 520 |
| 16³ | 9.26e-2 | 3.62e-3 | 1.88e-3 | 1.88e-3 | 1040 |
| 32³ | 2.34e-2 | 8.69e-4 | 4.47e-4 | 4.47e-4 | 1740 |

Measured order between 16³ and 32³: 1.99 for pressure, 2.06–2.07 for velocity.

## Notes

DYREL solver, tolerance ``10^{-8}``, resolutions 8³, 16³, 32³, CPU backend (Threads),
single process.
