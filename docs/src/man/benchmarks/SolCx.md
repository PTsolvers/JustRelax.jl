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
| Viscosity | 1 for ``x \le 0.5``, ``10^6`` for ``x > 0.5`` |
| Density | ``\rho = \sin(\pi y)\cos(\pi x)``, with ``g = 1`` |
| Boundary conditions | Free slip on all four walls |
| Pressure | Defined up to a constant; compared with the mean removed |

## How to run

```sh
julia --project=miniapps --startup-file=no miniapps/DYREL2D/solcx/SolCx_DYREL.jl
```

For a resolution sweep, set `benchmark = :solcx` in
`miniapps/DYREL2D/RunStokesBench2D_DYREL.jl`.
`docs/figures/makie/sol_benchmarks.jl` prints the errors up to 256²; add cell counts to its
`ns` for the other grids.

## Results

![SolCx at 128 × 128 cells: numerical and analytical vertical velocity and pressure, and their absolute difference, which is largest next to the viscosity jump at x = 0.5](../../assets/benchmark_solcx_fields.png)

![SolCx L1 error against grid spacing for pressure and both velocity components: all decrease at first order](../../assets/benchmark_solcx_convergence.png)

Discrete L1 errors ``\sum |e|\,\Delta A``:

| Cells | ``P`` | ``v_x`` | ``v_y`` | DYREL iterations |
|---|---|---|---|---|
| 16² | 4.96e-3 | 9.67e-5 | 2.02e-4 | 1200 |
| 32² | 2.41e-3 | 4.92e-5 | 9.93e-5 | 2000 |
| 64² | 1.19e-3 | 2.47e-5 | 4.91e-5 | 3300 |
| 128² | 5.90e-4 | 1.23e-5 | 2.44e-5 | 6100 |
| 256² | 2.94e-4 | 6.17e-6 | 1.22e-5 | 14100 |
| 512² | 1.47e-4 | 3.09e-6 | 6.08e-6 | 25800 |

The velocity and the pressure converge at first order, as found for the same viscosity
contrast by T. Duretz et al., *Discretization errors and free surface stabilization in
the finite difference and marker-in-cell method for applied geodynamics: A numerical
study*, Geochemistry, Geophysics, Geosystems 12 (2011), Q07004,
[doi:10.1029/2011GC003567](https://doi.org/10.1029/2011GC003567).

The order depends on where the viscosity jump falls on the grid. With an even number of
cells, as in the table, it lies on cell faces. With an odd number it passes through the
pressure nodes, and the velocity becomes second-order accurate while the pressure stays
first order. Duretz et al. (2011) report the same special case.

| Cells | ``P`` | ``v_x`` | ``v_y`` |
|---|---|---|---|
| 63² | 8.54e-4 | 8.32e-7 | 7.97e-7 |
| 127² | 4.13e-4 | 2.05e-7 | 1.96e-7 |

## Notes

DYREL solver, tolerance ``10^{-7}``, CPU backend, single process. The miniapp scales the
penalty with the local viscosity (`global_penalty = false`) and accelerates the pressure
update (`anderson_PH = 3`). With `global_penalty = true`, which scales the penalty with
the mean viscosity, the solve at 64² does not reach ``10^{-6}`` within 300,000 iterations.
