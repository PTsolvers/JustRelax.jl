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
`miniapps/DYREL2D/RunStokesBench2D_DYREL.jl`. The tables and figures below come from
`docs/figures/makie/sol_benchmarks.jl` (see `docs/figures/README.md`).

## Results

![SolCx at 128 × 128 cells: numerical and analytical vertical velocity and pressure, and their absolute difference, which is largest next to the viscosity jump at x = 0.5](../../assets/benchmark_solcx_fields.png)

![SolCx L1 error against grid spacing for pressure and both velocity components, on even grids (solid) and odd grids (dashed)](../../assets/benchmark_solcx_convergence.png)

Discrete L1 errors ``\sum |e|\,\Delta A``. With an even number of cells, the jump lies on
cell faces, and the vertices on it are half in each phase:

| Cells | ``P`` | ``v_x`` | ``v_y`` | DYREL iterations |
|---|---|---|---|---|
| 16² | 8.91e-4 | 2.29e-5 | 3.67e-5 | 1000 |
| 32² | 2.25e-4 | 5.92e-6 | 9.49e-6 | 1600 |
| 64² | 5.65e-5 | 1.49e-6 | 2.39e-6 | 2400 |
| 128² | 1.41e-5 | 3.74e-7 | 5.99e-7 | 4200 |
| 256² | 3.58e-6 | 9.35e-8 | 1.50e-7 | 14100 |

The velocity and the pressure converge at second order (2.00 and 1.98 from 128² to 256²).

With an odd number of cells, the jump halves the middle column of cells:

| Cells | ``P`` | ``v_x`` | ``v_y`` | DYREL iterations |
|---|---|---|---|---|
| 15² | 4.22e-3 | 1.44e-5 | 1.39e-5 | 1300 |
| 31² | 1.83e-3 | 3.42e-6 | 3.29e-6 | 2000 |
| 63² | 8.54e-4 | 8.32e-7 | 7.97e-7 | 3400 |
| 127² | 4.12e-4 | 2.05e-7 | 1.96e-7 | 6300 |
| 255² | 2.03e-4 | 5.08e-8 | 4.87e-8 | 13400 |

The velocity converges at second order (2.00 from 127² to 255²) and the pressure at first
order (1.02). On these grids the pressure discontinuity at ``x = 0.5`` passes through the
centers of the middle column, where the pressure is stored.

The sweep stops at 256²: at 512² the solver tolerance of ``10^{-7}`` exceeds the pressure
discretization error, which then decreases at order 1.4 only.

## Notes

DYREL solver, tolerance ``10^{-7}``, CPU backend, single process. The miniapp scales the
penalty with the local viscosity (`global_penalty = false`) and accelerates the pressure
update (`anderson_PH = 3`). With `global_penalty = true`, which scales the penalty with
the mean viscosity, the solve does not reach ``10^{-7}`` at ``\Delta\eta = 10^6``.
