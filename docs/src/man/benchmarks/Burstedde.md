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
The APT version is `miniapps/benchmarks/stokes3D/burstedde/Burstedde.jl`
(driver `miniapps/benchmarks/stokes3D/RunStokesBench3D.jl`).

## Results

![Burstedde benchmark at 32³ cells on the plane x = 0.484: numerical and analytical vertical velocity and pressure, and their absolute difference; the pressure error is concentrated at two upper edges of the box](../../assets/benchmark_burstedde_fields.png)

![Burstedde L2 error against grid spacing for pressure and the three velocity components at 8³, 16³ and 32³ cells](../../assets/benchmark_burstedde_convergence.png)

Discrete L2 errors ``\sqrt{\sum e^2\,\Delta V}``:

| Cells | ``P`` | ``v_x`` | ``v_y`` | ``v_z`` | DYREL iterations |
|---|---|---|---|---|---|
| 8³ | 2.18e-1 | 5.05e-2 | 4.67e-2 | 6.26e-2 | 1494 |
| 16³ | 1.51e-1 | 1.92e-2 | 1.71e-2 | 2.17e-2 | 4210 |
| 32³ | 7.76e-2 | 6.03e-3 | 5.30e-3 | 6.52e-3 | 9831 |

Measured order between 16³ and 32³: 1.67–1.73 for the velocity and 0.96 for the pressure.
Both orders are still increasing with resolution. The pressure error is concentrated at
the edges of the box, where the viscosity is high and its value on the boundary is
taken from the adjacent cells only.

## Notes

DYREL solver, tolerance ``10^{-8}``, CPU backend, single process.
