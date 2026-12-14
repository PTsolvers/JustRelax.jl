# SolKz (2D)

## Problem and reference

Incompressible Stokes flow with a viscosity that increases smoothly and exponentially
with height by a factor of ``10^6``, driven by a sinusoidal density field. The
analytical solution is that of S. Zhong, *Analytic solutions for Stokes' flow with
lateral variations in viscosity*, Geophysical Journal International 124 (1996), 18–28,
[doi:10.1111/j.1365-246X.1996.tb06349.x](https://doi.org/10.1111/j.1365-246X.1996.tb06349.x),
evaluated with `ExactFieldSolutions.jl`.

## Setup

| Item | Value |
|---|---|
| Domain | ``[0, 1]^2`` |
| Viscosity | ``\eta = \exp(y \ln 10^6)`` |
| Density | ``\rho = -\sin(2y)\cos(3\pi x)``, with ``g = 1`` |
| Boundary conditions | Free slip on all four walls |
| Pressure | Defined up to a constant; compared with the mean removed |

## How to run

```sh
julia --project=miniapps --startup-file=no miniapps/DYREL2D/solkz/SolKz_DYREL.jl
```

For a resolution sweep, set `benchmark = :solkz` in
`miniapps/DYREL2D/RunStokesBench2D_DYREL.jl`.

## Results

![SolKz at 127 × 127 cells: numerical and analytical vertical velocity and pressure, and their absolute difference](../../assets/benchmark_solkz_fields.png)

![SolKz L2 error against grid spacing for pressure and both velocity components](../../assets/benchmark_solkz_convergence.png)

Discrete L2 errors ``\sqrt{\sum e^2\,\Delta A}``, computed by `Li_error` in
`miniapps/benchmarks/stokes2D/solkz/vizSolKz.jl`:

| Cells | ``P`` | ``v_x`` | ``v_y`` | DYREL iterations |
|---|---|---|---|---|
| 15² | 4.71e-3 | 1.81e-7 | 4.54e-7 | 8300 |
| 31² | 1.14e-3 | 8.85e-8 | 1.19e-7 | 18700 |
| 63² | 2.76e-4 | 2.56e-8 | 2.95e-8 | 34400 |
| 127² | 6.83e-5 | 6.56e-9 | 7.27e-9 | 73600 |

Measured order between 63² and 127²: 1.94 and 1.99 for the velocity, 1.99 for the
pressure.

## Notes

DYREL solver, CPU backend, single process. All solves reach the requested tolerance of
``10^{-7}``.
