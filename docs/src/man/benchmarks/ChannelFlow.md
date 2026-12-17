# Power-law channel flow (2D)

## Problem and reference

A power-law fluid flows between two fixed plates, driven by a uniform pressure gradient.
The viscosity varies strongly across the channel, so the benchmark tests the nonlinear
iterations. The problem is a textbook one (D. L. Turcotte and G. Schubert,
*Geodynamics*, Cambridge University Press); a similar case is in the Newton solver
benchmark set of ASPECT.

With ``\dot\varepsilon = (\tau/\eta_0)^m``, driving force ``f``, and a channel of unit
width, the velocity is

```math
V_x(y) = \frac{2}{m + 1}\left(\frac{f}{\eta_0}\right)^m
\left[\left(\tfrac{1}{2}\right)^{m+1} - \left|y - \tfrac{1}{2}\right|^{m+1}\right].
```

## Setup

| Item | Value (non-dimensional) |
|---|---|
| Domain | 1 × 1, periodic in ``x`` |
| Boundary conditions | No slip at the top and bottom |
| Driving force | ``f = 1`` along ``x``, as a body force |
| Rheology | ``\eta_0 = 0.25``, stress exponent ``m = 1`` (Newtonian) or ``m = 3`` |
| Viscosity limit | ``10^3``; the viscosity is infinite at the channel centre for ``m > 1`` |

## How to run

```sh
julia --project=miniapps --startup-file=no miniapps/DYREL2D/channel_flow/PowerLawChannel_DYREL.jl
```

## Results

![Velocity profiles of a Newtonian and a power-law fluid with the analytical solutions, and relative error against resolution with a second-order slope](../../assets/benchmark_channel_flow.png)

Relative L2 error of ``V_x``:

| Cells across the channel | ``m = 1`` | ``m = 3`` |
|---|---|---|
| 16 | 5.3e-3 | 2.2e-2 |
| 32 | 1.3e-3 | 5.4e-3 |
| 64 | 3.3e-4 | 1.4e-3 |
| 128 | not run | 3.4e-4 |

Both fluids converge at second order.

## Notes

DYREL solver, tolerance ``10^{-8}``, 8 cells along the channel, CPU backend, single
process. The power-law runs need many more iterations than the Newtonian ones: the one
with 128 cells takes more than 400,000.
