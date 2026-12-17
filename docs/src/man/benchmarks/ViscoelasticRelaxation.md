# Viscoelastic stress relaxation (2D)

## Problem and reference

A homogeneous Maxwell material at rest starts with a uniform deviatoric stress
``\tau_{xx} = -\tau_{yy} = \tau_0``. With no deformation, the stress decays as

```math
\tau_{xx}(t) = \tau_0 \exp\left(-\frac{G t}{\eta}\right).
```

The test isolates the stress-history term of the viscoelastic rheology. The setup follows
the [ASPECT viscoelastic benchmarks](https://aspect-documentation.readthedocs.io/en/latest/user/benchmarks/index.html).

## Setup

| Item | Value |
|---|---|
| Domain | 100 km × 100 km, 32² cells |
| Viscosity | ``\eta = 10^{22}`` Pa s |
| Shear modulus | ``G = 10^{10}`` Pa (Maxwell time ``\eta/G`` = 31.7 kyr) |
| Initial stress | ``\tau_0`` = 20 MPa |
| Boundary conditions | Free slip on all four walls, no gravity |
| Time | 250 kyr with a fixed step of 1 kyr |

## How to run

```sh
julia --project=miniapps --startup-file=no miniapps/DYREL2D/viscoelastic_relaxation/ViscoelasticRelaxation_DYREL.jl
```

## Results

![Deviatoric stress against time: the DYREL solution follows the analytical exponential decay from 20 MPa to almost zero at 250 kyr](../../assets/benchmark_viscoelastic_relaxation.png)

The solution is uniform in space, so the error depends only on the time step:

| ``\Delta t`` [kyr] | ``\max_t \lvert\tau_{xx} - \tau_{xx}^{\mathrm{exact}}\rvert / \tau_0`` |
|---|---|
| 4 | 2.21e-2 |
| 2 | 1.13e-2 |
| 1 | 5.73e-3 |
| 0.5 | 2.88e-3 |

Halving the step halves the error, the first-order convergence expected of the implicit
Euler stress update.

## Notes

DYREL solver, tolerance ``10^{-8}``, CPU backend, single process.
