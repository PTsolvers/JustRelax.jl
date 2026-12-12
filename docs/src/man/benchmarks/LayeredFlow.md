# Layered flow with a viscosity contrast (2D)

## Problem and reference

A horizontal shear flow crosses a viscosity step of adjustable width. The setup and the
exact solution are those of the
[ASPECT layered flow benchmark](https://aspect-documentation.readthedocs.io/en/latest/user/benchmarks/benchmarks/layeredflow/doc/layeredflow.html)
(C. Thieulot). The viscosity is

```math
\eta(y) = \left[\frac{1}{\pi}\arctan\left(\frac{y - y_0}{\beta}\right) + \frac{1}{2} + \epsilon\right]^{-1}.
```

The shear stress is constant, so ``V_x`` is the integral of ``1/\eta`` from the bottom,
scaled to 1 at the top.

## Setup

| Item | Value (non-dimensional) |
|---|---|
| Domain | ``[0, 1] \times [-1, 1]``, periodic in ``x`` |
| Viscosity | ``y_0 = 1/3``, ``\epsilon = 0.05``, ``\beta = 0.1`` or 0.01 |
| Boundary conditions | ``V_x = 0`` at the bottom, ``V_x = 1`` at the top |

## How to run

```sh
julia --project=miniapps --startup-file=no miniapps/DYREL2D/variable_viscosity/VariableViscosity_DYREL.jl
```

The script runs this benchmark and the [viscosity grooves](ViscosityGrooves.md).

## Results

![Velocity profiles for two widths of the viscosity step, and L2 error against resolution with a second-order slope](../../assets/benchmark_layered_flow.png)

L2 error of ``V_x``:

| Cells in ``y`` | ``\beta = 0.1`` | ``\beta = 0.01`` |
|---|---|---|
| 32 | 2.7e-4 | 3.6e-3 |
| 64 | 6.8e-5 | 6.5e-4 |
| 128 | 1.7e-5 | 8.5e-5 |
| 256 | 4.2e-6 | 1.4e-5 |

The wide step converges at second order. The narrow one is thinner than a cell on the
coarse grids and has larger errors, which fall at least as fast.

## Notes

DYREL solver, tolerance ``10^{-9}``, 8 cells in ``x``, CPU backend, single process. The
viscosity is prescribed at the cell centers and vertices.
