# SolCx (2D)

## Problem and reference

Incompressible Stokes flow with a vertical viscosity jump of ``10^6`` in the middle of
the box, driven by a sinusoidal density field. It tests the discretization and the
solver at a large, grid-aligned viscosity contrast. The analytical solution is that of
S. Zhong, *Analytic solutions for Stokes' flow with lateral variations in viscosity*,
Geophysical Journal International 124 (1996), 18–28,
[doi:10.1111/j.1365-246X.1996.tb06349.x](https://doi.org/10.1111/j.1365-246X.1996.tb06349.x),
evaluated with `ExactFieldSolutions.jl`.

## Setup

| Item | Value |
|---|---|
| Domain | ``[0, 1]^2`` |
| Viscosity | 1 for ``x < 0.5`` (phase 1), ``10^6`` for ``x > 0.5`` (phase 2) |
| Phase ratios | Fraction of each control volume (the cell for a center, the dual cell clipped at the walls for a vertex) on either side of ``x = 0.5``; `compute_viscosity!` mixes the phases harmonically |
| Density | ``\rho = \sin(\pi y)\cos(\pi x)``, with ``g = 1`` |
| Boundary conditions | Free slip on all four walls |
| Pressure | Defined up to a constant; compared with the mean removed |

## How to run

```sh
julia --project=miniapps --startup-file=no miniapps/DYREL2D/solcx/SolCx_DYREL.jl
```

For a resolution sweep, set `benchmark = :solcx` in
`miniapps/DYREL2D/RunStokesBench2D_DYREL.jl`.

## Results

![SolCx at 127 × 127 cells: numerical and analytical vertical velocity and pressure, and their absolute difference, which is largest next to the viscosity jump at x = 0.5](../../assets/benchmark_solcx_fields.png)

![SolCx L2 error against grid spacing for pressure and both velocity components](../../assets/benchmark_solcx_convergence.png)

Discrete L2 errors ``\sqrt{\sum e^2\,\Delta A}``, computed by `solcx_error` in
`miniapps/benchmarks/stokes2D/solcx/vizSolCx.jl`. With an even number of cells, the jump
lies on cell faces, and the vertices on it are half in each phase:

| Cells | ``P`` | ``v_x`` | ``v_y`` | DYREL iterations |
|---|---|---|---|---|
| 32² | 2.77e-4 | 1.03e-5 | 1.74e-5 | 1800 |
| 64² | 6.96e-5 | 2.60e-6 | 4.39e-6 | 2700 |
| 128² | 1.74e-5 | 6.50e-7 | 1.10e-6 | 5500 |
| 256² | 4.36e-6 | 1.63e-7 | 2.75e-7 | 25100 |

Measured order: 2.00 for ``v_x``, ``v_y`` and ``P`` at every step (1.99 from 32² to 64²).

With an odd number of cells, the jump halves the middle column of cells:

| Cells | ``P`` | ``v_x`` | ``v_y`` | DYREL iterations |
|---|---|---|---|---|
| 31² | 3.00e-3 | 6.26e-6 | 6.30e-6 | 4200 |
| 63² | 1.40e-3 | 1.52e-6 | 1.53e-6 | 7100 |
| 127² | 6.76e-4 | 3.74e-7 | 3.76e-7 | 12600 |
| 255² | 3.32e-4 | 9.27e-8 | 9.32e-8 | 25500 |

Measured order: 2.00 for both velocity components at every step; 1.08, 1.04 and 1.02
for the pressure. On these grids the pressure discontinuity at ``x = 0.5`` passes through
the centers of the middle column, where the pressure is stored.

## Notes

DYREL solver, CPU backend, single process; every solve above reaches the requested
tolerance of ``10^{-7}``. The miniapp scales the numerical penalty by the local
viscosity (`global_penalty = false`), because a penalty scaled by the domain-mean
viscosity does not reach ``10^{-7}`` at ``\Delta\eta = 10^6``.
