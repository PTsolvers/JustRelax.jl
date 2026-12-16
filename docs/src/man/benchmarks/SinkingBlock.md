# Sinking block (2D)

## Problem and reference

A dense square block sinks in a viscous fluid. One instantaneous Stokes solve gives the
velocity at the centre of the block. Velocity scales with the density contrast
``\delta\rho`` and with the inverse of the fluid viscosity ``\eta_1``, so
``|v_y|\,\eta_1/\delta\rho`` depends only on the viscosity ratio ``\eta_2/\eta_1``
between block and fluid. The benchmark checks this scaling and the behaviour of the
solver across viscosity contrasts. There is no analytical solution.

The setup is that of T. Gerya, *Introduction to Numerical Geodynamic Modelling*, Cambridge
University Press (2010),
[doi:10.1017/CBO9780511809101](https://doi.org/10.1017/CBO9780511809101). The
[ASPECT version](https://aspect-documentation.readthedocs.io/en/latest/user/benchmarks/index.html)
uses a 512 km box with a 128 km block, so its velocities are not directly comparable.

## Setup

| Item | Value |
|---|---|
| Domain | 500 km × 500 km |
| Block | 100 km × 100 km, centred 100 km below the top |
| Density | Fluid 3200 kg/m³, block heavier by ``\delta\rho`` = 25 or 100 kg/m³; ``g`` = 9.81 m/s² |
| Viscosity | Fluid ``\eta_1 = 10^{21}`` Pa s, block ``\eta_2 = 10^{19}``–``10^{25}`` Pa s |
| Boundary conditions | Free slip on all four walls |

## How to run

```sh
julia --project=miniapps --startup-file=no miniapps/DYREL2D/sinking_block/SinkingBlock2D.jl
```

The script runs one 128² model with ``\eta_2 = 10^{23}`` Pa s and prints the block
velocity; `sinking_block2D` takes `δρ` and `η_block` as keyword arguments.

## Results

![Vertical velocity at 128 × 128 cells for a block 100 times more viscous than the fluid: the block sinks as a unit and return flow rises along the sides](../../assets/benchmark_sinking_block_fields.png)

![Scaled block velocity against viscosity ratio at three resolutions](../../assets/benchmark_sinking_block_velocity.png)

Scaled velocity ``|v_y|\,\eta_1/\delta\rho`` in ``10^9`` m³ s⁻² for
``\delta\rho`` = 100 kg/m³:

| ``\eta_2/\eta_1`` | 32² | 64² | 128² |
|---|---|---|---|
| 10⁻² | 15.07 | 14.37 | 14.25 |
| 10⁻¹ | 12.11 | 12.36 | 12.25 |
| 1 | 7.97 | 8.20 | 8.22 |
| 10 | 5.12 | 5.00 | 4.88 |
| 10² | 4.20 | 3.97 | 3.82 |
| 10³ | 4.03 | 3.79 | 3.68 |
| 10⁴ | 4.04 | 3.79 | 3.66 |

At 64², the results for ``\delta\rho`` = 25 and 100 kg/m³ collapse onto the same curve
within 0.8 %. The velocity becomes nearly independent of the viscosity ratio for stiff
blocks, which move rigidly. From 64² to 128² it changes by at most 3.8 %, most for stiff
blocks.

## Notes

DYREL solver, tolerance ``10^{-6}``, CPU backend, single process. Material is carried by
particles, and cells cut by the block boundary mix both phases. The particles start at
random positions within each cell, so repeated runs differ: by up to 3 % at 32² and by
less than 1 % at 64².
