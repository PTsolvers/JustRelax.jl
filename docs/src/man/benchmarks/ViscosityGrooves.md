# Viscosity grooves (2D)

## Problem and reference

A manufactured solution in which the viscosity drops to low values along narrow curved
bands. The setup is that of the
[ASPECT viscosity grooves benchmark](https://aspect-documentation.readthedocs.io/en/latest/user/benchmarks/benchmarks/viscosity_grooves/doc/viscosity_grooves.html),
designed by D. May. The solution is

```math
\begin{aligned}
V_x &= x^3y + x^2 + xy + x, \\
V_y &= -\tfrac{3}{2}x^2y^2 - 2xy - \tfrac{1}{2}y^2 - y, \\
P &= x^2y^2 + xy + 5, \qquad \eta = 1 + \epsilon - \sin P,
\end{aligned}
```

with the body force that makes it satisfy the Stokes equations.

## Setup

| Item | Value (non-dimensional) |
|---|---|
| Domain | ``L \times L`` with ``L`` = 1, 2, or 3; larger boxes contain more grooves |
| Viscosity | ``\epsilon = 0.1``, so ``\eta`` lies between 0.1 and 2.1 |
| Boundary conditions | Exact velocity on every wall |

## How to run

```sh
julia --project=miniapps --startup-file=no miniapps/DYREL2D/variable_viscosity/VariableViscosity_DYREL.jl
```

The script runs this benchmark, with ``L = 1``, and the [layered flow](LayeredFlow.md).

## Results

![Viscosity field with curved low-viscosity bands in the largest box, and L2 errors of velocity and pressure against resolution for three box sizes](../../assets/benchmark_viscosity_grooves.png)

L2 errors of ``V_x`` and ``P``:

| Cells | ``V_x``, ``L=1`` | ``P``, ``L=1`` | ``V_x``, ``L=2`` | ``P``, ``L=2`` | ``V_x``, ``L=3`` | ``P``, ``L=3`` |
|---|---|---|---|---|---|---|
| 16² | 9.7e-5 | 4.3e-3 | 3.2e-1 | 3.8 | 73 | 600 |
| 32² | 2.3e-5 | 1.1e-3 | 6.2e-2 | 8.4e-1 | 10 | 130 |
| 64² | 5.4e-6 | 2.9e-4 | 1.5e-2 | 2.2e-1 | 1.4 | 20 |
| 128² | 1.3e-6 | 7.9e-5 | 3.5e-3 | 5.5e-2 | 3.2e-1 | 4.2 |

The error in ``V_y`` is of the same order as in ``V_x``. Velocity and pressure converge at
second order for ``L = 1`` and ``L = 2``. For ``L = 3`` the coarse grids do not resolve the
grooves, and the errors are large; they approach second order on the finest grids.

## Notes

DYREL solver, tolerance ``10^{-9}``, CPU backend, single process. The viscosity is
prescribed at the cell centers and vertices. The velocities on the walls are corrected for
their small net flux, so that the discrete incompressible problem has a solution.
