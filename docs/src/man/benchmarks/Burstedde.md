# Burstedde (3D)

## Problem and reference

Incompressible Stokes flow in a cube with a smoothly varying viscosity and a body force
chosen so that the polynomial solution below is exact. Reference: C. Burstedde,
G. Stadler, L. Alisic, L. C. Wilcox, E. Tan, M. Gurnis, O. Ghattas, *Large-scale adaptive
mantle convection simulation*, Geophysical Journal International 192 (2013), 889–906,
[doi:10.1093/gji/ggs070](https://doi.org/10.1093/gji/ggs070).

```math
\begin{aligned}
v_x &= x + x^2 + xy + x^3 y, \\
v_y &= y + xy + y^2 + x^2 y^2, \\
v_z &= -2z - 3xz - 3yz - 5x^2 y z, \\
P &= xyz + x^3 y^3 z - 5/32.
\end{aligned}
```

## Setup

| Item | Value |
|---|---|
| Domain | ``[0, 1]^3`` |
| Viscosity | ``\eta = \exp\left(1 - \beta\left[x(1-x) + y(1-y) + z(1-z)\right]\right)``, ``\beta = 10`` (contrast of about 1800) |
| Body force | ``\nabla P - \nabla\cdot(2\eta\dot{\varepsilon})``, evaluated analytically |
| Boundary conditions | Analytical velocity prescribed on all six faces |
| Pressure | Defined up to a constant; compared with the mean removed |

## How to run

Set `benchmark = :Burstedde` and `nx, ny, nz` in the driver, then run

```sh
julia --project=miniapps --startup-file=no miniapps/DYREL3D/benchmarks/RunStokesDYRELBench3D.jl
```

`error_norms(stokes, geometry)` returns the L2 errors of ``P``, ``v_x``, ``v_y``, ``v_z``.

## Results

![Burstedde benchmark at 32³ cells on the plane x = 0.484: numerical and analytical vertical velocity and pressure, and their absolute difference; the largest pressure errors are in the cells along two upper edges of the box](../../assets/benchmark_burstedde_fields.png)

![Burstedde L2 error against grid spacing for pressure and the three velocity components at 8³, 16³ and 32³ cells](../../assets/benchmark_burstedde_convergence.png)

Discrete L2 errors ``\sqrt{\sum e^2\,\Delta V}``:

| Cells | ``P`` | ``v_x`` | ``v_y`` | ``v_z`` | DYREL iterations |
|---|---|---|---|---|---|
| 8³ | 1.35e-1 | 2.90e-2 | 2.80e-2 | 3.66e-2 | 1573 |
| 16³ | 5.11e-2 | 5.76e-3 | 5.51e-3 | 7.04e-3 | 3963 |
| 32³ | 1.42e-2 | 1.20e-3 | 1.15e-3 | 1.44e-3 | 9449 |

Measured order between 16³ and 32³: 2.26–2.29 for the velocity and 1.85 for the pressure.
The pressure error is largest in the cells along the edges of the box, where the viscosity
is highest. The shear stresses on the walls use the viscosity extrapolated from the two
nearest pairs of cells.

The figures are made by `docs/figures/makie/burstedde.jl`.

## Notes

DYREL solver, tolerance ``10^{-8}``, CPU backend, single process.
