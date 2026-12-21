# Viscoelastoplastic simple shear (2D)

## Problem and reference

A homogeneous block is sheared at a constant rate. The stress follows the Maxwell curve
until it reaches the yield stress, then stays on a plateau. The setup is adapted from the
[ASPECT simple shear benchmark](https://github.com/geodynamics/aspect/tree/main/benchmarks/viscoelastic_plastic_simple_shear),
which keeps the stress below yield; here the block yields, so plasticity is tested too.

With strain rate ``\dot\varepsilon``, yield stress ``\tau_y``, regularisation viscosity
``\eta_{vp}``, and yield time ``t_y``, the shear stress is

```math
\tau(t) =
\begin{cases}
2\eta\dot\varepsilon\left(1 - e^{-Gt/\eta}\right) & t \le t_y, \\
\tau_\infty + (\tau_y - \tau_\infty)\, e^{-G(1/\eta + 1/\eta_{vp})(t - t_y)} & t > t_y,
\end{cases}
\qquad
\tau_\infty = \frac{2\dot\varepsilon + \tau_y/\eta_{vp}}{1/\eta + 1/\eta_{vp}}.
```

## Setup

| Item | Value (non-dimensional) |
|---|---|
| Domain | 1 × 1, periodic in ``x`` |
| Viscosity, shear modulus | ``\eta = 1``, ``G = 1`` |
| Yield stress | ``\tau_y = 1.6`` at zero pressure, friction angle 30° |
| Regularisation viscosity | ``\eta_{vp} = 0.01`` |
| Strain rate | ``\dot\varepsilon = 1``, imposed by the top and bottom velocities |
| Time | 0 to 2.5; yield at ``t_y = 1.61`` |

## How to run

From a Julia session started with `julia --project=miniapps --startup-file=no`:

```julia
include("miniapps/DYREL2D/shear_band/ShearBand2D_DYREL_SimpleShearPeriodic.jl")
igg = IGG(init_global_grid(16, 16, 1; init_MPI = true)...)
main(igg; nx = 16, ny = 16, Gi = 1.0, figdir = "simple_shear")
```

`Gi` is the shear modulus of a central inclusion; `Gi = 1` makes the block homogeneous.
Run as a script, the miniapp uses a weaker inclusion, `Gi = 0.5`, and forms a shear band.

## Results

![Shear stress against time with the analytical solution, and maximum error against time step with a first-order slope](../../assets/benchmark_simple_shear.png)

| Cells | Time step | Maximum error in ``\tau_{xy}`` |
|---|---|---|
| 16² | 1/12 | 0.0296 |
| 16² | 1/24 | 0.0151 |
| 16² | 1/48 | 0.0076 |
| 32² | 1/48 | 0.0076 |
| 16² | 1/96 | 0.0038 |

The error falls in proportion to the time step and does not depend on the grid. It comes
from the stress build-up before yield; the plateau matches
``\tau_\infty = 1.60396`` to within ``10^{-7}`` in every run.

## Notes

DYREL solver, tolerance ``10^{-6}``, CPU backend, single process.
