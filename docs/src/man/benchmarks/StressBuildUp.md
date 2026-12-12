# Viscoelastic stress build-up (2D)

## Problem and reference

A homogeneous Maxwell material, initially free of stress, is deformed in pure shear at a
constant strain rate ``\dot\varepsilon``. The deviatoric stress rises toward the viscous
limit ``2\eta\dot\varepsilon`` as

```math
\tau(t) = 2\eta\dot\varepsilon\left[1 - \exp\left(-\frac{G t}{\eta}\right)\right].
```

The [stress relaxation benchmark](ViscoelasticRelaxation.md) tests the opposite process,
the decay of an initial stress. ASPECT has an equivalent
[stress build-up benchmark](https://aspect-documentation.readthedocs.io/en/latest/user/benchmarks/benchmarks/viscoelastic_stress_build_up/README.html).

## Setup

| Item | Value |
|---|---|
| Domain | 100 km × 100 km, 64² cells |
| Viscosity | ``\eta = 10^{22}`` Pa s |
| Shear modulus | ``G = 10^{10}`` Pa (Maxwell time ``\eta/G`` = 31.7 kyr) |
| Strain rate | ``\dot\varepsilon = 10^{-14}`` s⁻¹, so ``2\eta\dot\varepsilon`` = 200 MPa |
| Boundary conditions | Pure-shear velocity with free slip on all four walls, no gravity |
| Time | 500 kyr; steps of 0.05 kyr up to 10 kyr and 1 kyr afterwards |

## How to run

```sh
julia --project=miniapps --startup-file=no miniapps/DYREL2D/elastic_buildup/Elastic_BuildUp_DYREL.jl
```

The APT version is `miniapps/benchmarks/stokes2D/elastic_buildup/Elastic_BuildUp.jl`.

## Results

![Deviatoric stress against time: the DYREL solution and the analytical curve rise together toward 200 MPa](../../assets/benchmark_stress_buildup.png)

| ``t`` [kyr] | DYREL [MPa] | Analytical [MPa] |
|---|---|---|
| 10 | 54.09 | 54.13 |
| 60 | 169.14 | 169.89 |
| 160 | 198.62 | 198.72 |
| 500 | 200.00 | 200.00 |

The largest difference over the whole run is 0.42 % of the viscous limit. It occurs after
10 kyr, when the time step increases from 0.05 to 1 kyr.

## Notes

DYREL solver, tolerance ``10^{-6}``, CPU backend, single process.
