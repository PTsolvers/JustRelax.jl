# SolKz (2D)

## Problem and reference

Incompressible Stokes flow with a viscosity that increases smoothly and exponentially
with height by a factor of ``10^6``, driven by a sinusoidal density field. The setup is
that of T. Duretz et al. (2011),
[doi:10.1029/2011GC003567](https://doi.org/10.1029/2011GC003567), who take the analytical
solution from J. Revenaugh and B. Parsons, *Dynamic topography and gravity anomalies for
fluid layers whose viscosity varies exponentially with depth*, Geophysical Journal
International 90 (1987), 349–368,
[doi:10.1111/j.1365-246X.1987.tb00731.x](https://doi.org/10.1111/j.1365-246X.1987.tb00731.x).
It is evaluated with `ExactFieldSolutions.jl`.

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
`docs/figures/makie/sol_benchmarks.jl` prints the errors up to 256²; add cell counts to its
`ns` for the finer grids.

## Results

![SolKz at 128 × 128 cells: numerical and analytical vertical velocity and pressure, and their absolute difference](../../assets/benchmark_solkz_fields.png)

![SolKz L1 error against grid spacing for pressure and both velocity components: all decrease at second order](../../assets/benchmark_solkz_convergence.png)

Discrete L1 errors ``\sum |e|\,\Delta A``:

| Cells | ``P`` | ``v_x`` | ``v_y`` | DYREL iterations |
|---|---|---|---|---|
| 16² | 2.23e-3 | 9.03e-8 | 2.36e-7 | 900 |
| 32² | 5.69e-4 | 3.82e-8 | 6.37e-8 | 1400 |
| 64² | 1.43e-4 | 1.00e-8 | 1.64e-8 | 1700 |
| 128² | 3.58e-5 | 2.55e-9 | 4.12e-9 | 2600 |
| 256² | 8.96e-6 | 6.41e-10 | 1.03e-9 | 4700 |
| 512² | 2.24e-6 | 1.61e-10 | 2.58e-10 | 9900 |
| 1024² | 5.59e-7 | 4.01e-11 | 6.45e-11 | 18100 |

The velocity and the pressure converge at second order, as found by Duretz et al. (2011).

## Notes

DYREL solver, tolerance ``10^{-7}``, CPU backend, single process. The miniapp scales the
penalty with the local viscosity (`global_penalty = false`) and accelerates the pressure
update (`anderson_PH = 3`).
