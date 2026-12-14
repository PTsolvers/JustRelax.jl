# Viscous inclusion, SolVi (2D and 3D)

## Problem and reference

A stiff circular inclusion in a weaker matrix under pure shear. The viscosity jump does
not follow the grid, so the test measures how the staggered discretization handles a
discontinuous viscosity and pressure. The analytical solution is that of D. W. Schmid
and Y. Y. Podladchikov, *Analytical solutions for deformable elliptical inclusions in
general shear*, Geophysical Journal International 155 (2003), 269–288,
[doi:10.1046/j.1365-246X.2003.02042.x](https://doi.org/10.1046/j.1365-246X.2003.02042.x),
evaluated with `ExactFieldSolutions.jl`. The viscosity contrast and the boundary
conditions follow T. Duretz et al. (2011),
[doi:10.1029/2011GC003567](https://doi.org/10.1029/2011GC003567).

## Setup

| Item | Value |
|---|---|
| Domain | ``[0, 2]^2``, inclusion of radius 0.2 at the center |
| Viscosity | Matrix 1, inclusion ``10^3`` |
| Body force | None |
| Boundary conditions | Analytical velocity prescribed on all four walls, for a background strain rate of 1 |
| Pressure | Compared with the mean removed |

The analytical solution is for an infinite matrix. Prescribing it on the walls removes
the finite-domain error that free-slip walls would add.

## How to run

```sh
julia --project=miniapps --startup-file=no miniapps/DYREL2D/solvi/SolVi_DYREL.jl
```

For a resolution sweep, set `benchmark = :solvi` in
`miniapps/DYREL2D/RunStokesBench2D_DYREL.jl`.
`docs/figures/makie/sol_benchmarks.jl` prints the errors up to 256²; add cell counts to its
`ns` for the finer grids.

## Results

![SolVi at 256 × 256 cells: numerical and analytical vertical velocity and pressure, and their absolute difference, which is concentrated at the inclusion boundary](../../assets/benchmark_solvi_fields.png)

![SolVi L1 error against grid spacing for pressure and both velocity components](../../assets/benchmark_solvi_convergence.png)

Discrete L1 errors ``\sum |e|\,\Delta A``. The two velocity components have the
same error by symmetry.

| Cells | ``P`` | ``v_x``, ``v_y`` | DYREL iterations |
|---|---|---|---|
| 16² | 6.14e-1 | 4.27e-2 | 1000 |
| 32² | 7.03e-1 | 1.60e-2 | 1900 |
| 64² | 3.07e-1 | 6.03e-3 | 1900 |
| 128² | 1.31e-1 | 2.55e-3 | 2800 |
| 256² | 1.04e-1 | 1.60e-3 | 5200 |
| 512² | 4.76e-2 | 6.78e-4 | 8200 |
| 1024² | 2.05e-2 | 2.19e-4 | 15800 |

The order between two successive grids varies because the staircase that represents the
circle changes with the resolution. Between 64² and 1024² the mean order is 1.2 for the
velocity and 1.0 for the pressure. The pressure error is concentrated in the cells along
the inclusion boundary, where the analytical pressure is discontinuous. The inclusion
radius spans fewer than two cells at 16² and about three at 32², too few to show
convergence of the pressure.

## Stiff sphere in 3D

`miniapps/DYREL3D/benchmarks/solvi/SolVi_DYREL_3D.jl` replaces the circle with a sphere
``10^3`` times more viscous than the matrix, under the far-field velocity
``(x, y, -2z)``. The analytical velocity is again prescribed on every wall. Set `benchmark = :solvi` in
`miniapps/DYREL3D/benchmarks/RunStokesDYRELBench3D.jl` to run it. The strain
rate inside the sphere is uniform. This follows from the elastic solution, which also holds
for incompressible viscous flow, of J. D. Eshelby, *The determination of the
elastic field of an ellipsoidal inclusion, and related problems*, Proceedings of the
Royal Society of London A 241 (1957), 376–396,
[doi:10.1098/rspa.1957.0133](https://doi.org/10.1098/rspa.1957.0133).

Discrete L1 errors ``\sum |e|\,\Delta V`` for a sphere of radius 0.4 in the domain
``[0, 2]^3``; ``v_x`` and ``v_y`` have the same error by symmetry:

| Cells | ``P`` | ``v_x``, ``v_y`` | ``v_z`` | DYREL iterations |
|---|---|---|---|---|
| 16³ | 5.96e-1 | 1.17e-2 | 1.39e-2 | 380 |
| 32³ | 5.96e-1 | 9.50e-3 | 1.27e-2 | 560 |
| 64³ | 3.17e-1 | 3.38e-3 | 4.75e-3 | 1340 |

The accelerated pseudo-transient version, `miniapps/benchmarks/stokes3D/solvi/SolVi3D.jl`,
averages the viscosity arithmetically from the cell centers to the edges. This enlarges a
stiff sphere: at 64³ the error is 3.63e-2 for ``v_x`` and 2.43 for ``P``.

## Notes

DYREL solver, tolerance ``10^{-8}``, CPU backend, single process. Each cell center and
vertex is assigned entirely to the matrix or to the inclusion. The miniapp scales the
penalty with the local viscosity (`global_penalty = false`) and accelerates the pressure
update (`anderson_PH = 3`).
