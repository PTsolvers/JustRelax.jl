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
| Viscosity | 1 for ``x \le 0.5``, ``10^6`` for ``x > 0.5``, sampled at cell centers without smoothing |
| Density | ``\rho = \sin(\pi y)\cos(\pi x)``, with ``g = 1`` |
| Boundary conditions | Free slip on all four walls |
| Pressure | Defined up to a constant; compared with the mean removed |

## How to run

```sh
julia --project=miniapps --startup-file=no miniapps/DYREL2D/solcx/SolCx_DYREL.jl
```

For a resolution sweep, set `benchmark = :solcx` in
`miniapps/DYREL2D/RunStokesBench2D_DYREL.jl`. The keyword `n_smooth` of `solCx_DYREL`
applies that many Laplacian smoothing passes to the viscosity jump; the default is 0.

## Results

![SolCx at 127 × 127 cells: numerical and analytical vertical velocity and pressure, and their absolute difference, which is largest next to the viscosity jump at x = 0.5](../../assets/benchmark_solcx_fields.png)

![SolCx L2 error against grid spacing for pressure and both velocity components](../../assets/benchmark_solcx_convergence.png)

Discrete L2 errors ``\sqrt{\sum e^2\,\Delta A}``, computed by `solcx_error` in
`miniapps/benchmarks/stokes2D/solcx/vizSolCx.jl`. With an odd number of cells, the jump
at ``x = 0.5`` lies at the center of the middle column of cells:

| Cells | ``P`` | ``v_x`` | ``v_y`` | DYREL iterations |
|---|---|---|---|---|
| 31² | 3.00e-3 | 6.26e-6 | 6.30e-6 | 4100 |
| 63² | 1.40e-3 | 1.52e-6 | 1.53e-6 | 7100 |
| 127² | 6.76e-4 | 3.74e-7 | 3.76e-7 | 12700 |
| 255² | 3.32e-4 | 9.27e-8 | 9.31e-8 | 25700 |

Measured order: 2.00 for both velocity components at every step; 1.08, 1.04 and 1.02
for the pressure.

With an even number of cells, the jump lies on cell faces:

| Cells | ``P`` | ``v_x`` | ``v_y`` | DYREL iterations |
|---|---|---|---|---|
| 32² | 2.89e-3 | 8.57e-5 | 1.86e-4 | 3700 |
| 64² | 1.43e-3 | 4.29e-5 | 9.21e-5 | 7000 |
| 128² | 7.09e-4 | 2.14e-5 | 4.58e-5 | 12600 |

Measured order: 1.00 for ``v_x``, 1.01 for ``v_y``, 1.02 and 1.01 for the pressure.

Grids with the jump at a cell center give second-order velocity; grids with the jump on
cell faces give first-order velocity, with errors 10 to 100 times larger at comparable
resolution. The pressure converges at first order on both.

Five smoothing passes (`n_smooth = 5`) increase the error at 63² to 1.37e-2 (``P``),
3.25e-4 (``v_x``) and 6.85e-4 (``v_y``), with 8800 iterations.

## Notes

DYREL solver, CPU backend, single process; every solve above reaches the requested
tolerance of ``10^{-7}``. The miniapp scales the numerical penalty by the local
viscosity (`global_penalty = false`), because a penalty scaled by the domain-mean
viscosity does not reach ``10^{-7}`` at ``\Delta\eta = 10^6``.
