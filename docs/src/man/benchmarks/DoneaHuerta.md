# Donea & Huerta manufactured solution (2D)

## Problem and reference

Constant-viscosity Stokes flow in a closed box, driven by a polynomial body force chosen
so that the velocity and pressure below are an exact solution. It checks the convergence
order of the discretization with no-slip walls. Reference: J. Donea and A. Huerta,
*Finite Element Methods for Flow Problems*, Wiley (2003),
[doi:10.1002/0470013826](https://doi.org/10.1002/0470013826).

```math
\begin{aligned}
v_x &= x^2(1-x)^2(2y - 6y^2 + 4y^3), \\
v_y &= -y^2(1-y)^2(2x - 6x^2 + 4x^3), \\
P &= x(1-x) - 1/6.
\end{aligned}
```

## Setup

| Item | Value |
|---|---|
| Domain | ``[0, 1]^2`` |
| Viscosity | ``\eta = 1`` |
| Body force | ``\nabla P - \nabla^2 \mathbf{v}``, evaluated analytically |
| Boundary conditions | No slip on all four walls |
| Pressure | Defined up to a constant; compared with zero mean |

## How to run

```sh
julia --project=miniapps --startup-file=no miniapps/DYREL2D/donea_huerta/DoneaHuerta_DYREL.jl
```

The script runs one 64² model; `donea_huerta_convergence()` runs the resolution sweep
below.

## Results

![Donea and Huerta benchmark at 64 × 64 cells: numerical horizontal velocity, vertical velocity and pressure](../../assets/benchmark_donea_huerta_fields.png)

![Donea and Huerta L2 error against grid spacing for pressure and both velocity components: all decrease at second order](../../assets/benchmark_donea_huerta_convergence.png)

Discrete L2 errors ``\sqrt{\sum e^2\,\Delta A}``. The two velocity components have the
same error by symmetry.

| Cells | ``P`` | ``v_x``, ``v_y`` | DYREL iterations |
|---|---|---|---|
| 16² | 5.26e-4 | 9.84e-5 | 3100 |
| 32² | 1.38e-4 | 2.52e-5 | 4400 |
| 64² | 3.49e-5 | 6.34e-6 | 7600 |
| 128² | 8.76e-6 | 1.59e-6 | 12100 |

Measured order between 64² and 128²: 2.00 for both velocity and pressure.

## Notes

DYREL solver, tolerance ``10^{-9}``, CPU backend, single process.
