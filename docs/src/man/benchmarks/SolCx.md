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
| Viscosity | 1 for ``x \le 0.5``, ``10^6`` for ``x > 0.5``, smoothed over a few cells |
| Density | ``\rho = \sin(\pi y)\cos(\pi x)``, with ``g = 1`` |
| Boundary conditions | Free slip on all four walls |
| Pressure | Defined up to a constant; compared with the mean removed |

## How to run

```sh
julia --project=miniapps --startup-file=no miniapps/DYREL2D/solcx/SolCx_DYREL.jl
```

For a resolution sweep, set `benchmark = :solcx` in
`miniapps/DYREL2D/RunStokesBench2D_DYREL.jl`. That driver plots L1 errors; the results
below are L2 errors. The APT version is `miniapps/benchmarks/stokes2D/solcx/SolCx.jl`.

## Results

![SolCx at 127 × 127 cells: numerical and analytical vertical velocity and pressure, and their absolute difference, which is largest next to the viscosity jump at x = 0.5](../../assets/benchmark_solcx_fields.png)

![SolCx L2 error against grid spacing for pressure and both velocity components: all decrease at slightly less than first order](../../assets/benchmark_solcx_convergence.png)

Discrete L2 errors ``\sqrt{\sum e^2\,\Delta A}``:

| Cells | ``P`` | ``v_x`` | ``v_y`` | DYREL iterations |
|---|---|---|---|---|
| 15² | 3.13e-2 | 5.41e-4 | 1.14e-3 | 17900 |
| 31² | 2.28e-2 | 4.80e-4 | 1.01e-3 | 96100 |
| 63² | 1.37e-2 | 3.25e-4 | 6.85e-4 | 222200 |
| 127² | 7.72e-3 | 1.87e-4 | 3.96e-4 | 535400 |

Measured order between 63² and 127²: 0.78–0.79 for the velocity, 0.82 for the pressure.

The miniapp applies five smoothing passes to the viscosity jump. The smoothed zone is a
fixed number of cells wide, so it narrows in proportion to the grid spacing and limits
the convergence to first order at best. It also explains the velocity error at 127²:
the stiff half effectively starts a few cells to the left of ``x = 0.5``.

## Notes

DYREL solver, tolerance ``10^{-5}``, CPU backend, single process. At 63² a tolerance of
``10^{-7}`` was not reached within ``5000\,n_x`` iterations, and the errors at that
point agree with the values above to four digits.
