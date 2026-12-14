# Viscous inclusion, SolVi (2D)

## Problem and reference

A weak circular inclusion in a stiffer matrix under pure shear. The viscosity jump does
not follow the grid, so the test measures how the staggered discretization handles a
discontinuous viscosity and pressure. The analytical solution is that of D. W. Schmid
and Y. Y. Podladchikov, *Analytical solutions for deformable elliptical inclusions in
general shear*, Geophysical Journal International 155 (2003), 269–288,
[doi:10.1046/j.1365-246X.2003.02042.x](https://doi.org/10.1046/j.1365-246X.2003.02042.x),
evaluated with `ExactFieldSolutions.jl`.

## Setup

| Item | Value |
|---|---|
| Domain | ``[0, 2]^2``, inclusion of radius 0.2 at the centre |
| Viscosity | Matrix 1, inclusion ``10^{-3}`` |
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
`miniapps/DYREL2D/RunStokesBench2D_DYREL.jl`. The 3D version is
`miniapps/DYREL3D/benchmarks/solvi/SolVi_DYREL_3D.jl`.

## Results

![SolVi at 255 × 255 cells: numerical and analytical vertical velocity and pressure, and their absolute difference, which is concentrated at the inclusion boundary](../../assets/benchmark_solvi_fields.png)

![SolVi L2 error against grid spacing for pressure and both velocity components](../../assets/benchmark_solvi_convergence.png)

Discrete L2 errors ``\sqrt{\sum e^2\,\Delta A}``, computed by `Li_error` in
`miniapps/benchmarks/stokes2D/solvi/vizSolVi.jl`. The two velocity components have the
same error by symmetry.

| Cells | ``P`` | ``v_x``, ``v_y`` | DYREL iterations |
|---|---|---|---|
| 15² | 3.40e-1 | 3.20e-2 | 1400 |
| 31² | 5.36e-1 | 3.23e-2 | 3700 |
| 63² | 2.48e-1 | 8.90e-3 | 5300 |
| 127² | 1.37e-1 | 3.32e-3 | 8500 |
| 255² | 1.09e-1 | 1.60e-3 | 14500 |

Measured order of the velocity error: 1.82 (31² to 63²), 1.41 (63² to 127²) and 1.05
(127² to 255²); of the pressure error: 1.09, 0.84 and 0.33. The inclusion is only 3 cells
wide at 15² and 6 at 31², too few to show convergence. The velocity tends to first
order, as expected for a viscosity discontinuity that does not follow the grid. The
pressure converges more slowly, because its jump at the inclusion boundary is
under-resolved on any regular grid.

## Notes

DYREL solver, tolerance ``10^{-8}``, CPU backend, single process. Each cell centre and
vertex is assigned entirely to the matrix or to the inclusion.
