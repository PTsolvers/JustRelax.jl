# Rayleigh-Taylor instability (2D)

## Problem and reference

A dense layer lies on a lighter one, and the interface has a small sinusoidal
perturbation of amplitude ``\Delta``. The velocity of the interface at the start of the
instability is compared with the linear stability analysis of H. Ramberg, *Instability of
layered systems in the field of gravity. I*, Physics of the Earth and Planetary Interiors
1 (1968), 427–447,
[doi:10.1016/0031-9201(68)90014-9](https://doi.org/10.1016/0031-9201(68)90014-9):

```math
\frac{v_y}{\Delta} = -K\,\frac{(\rho_1 - \rho_2)\,h_2\,g}{2\eta_2},
```

where the growth factor ``K`` depends on the viscosity ratio and on
``\phi_i = 2\pi h_i/\lambda``; the miniapp evaluates it in `ramberg_K`. The setup follows
the ASPECT `rayleigh_taylor_instability` benchmark.

## Setup

| Item | Value |
|---|---|
| Domain | 512 km × 512 km, layers of equal thickness ``h_1 = h_2`` = 256 km |
| Density | ``\rho_1`` = 3300 kg/m³ (top), ``\rho_2`` = 3000 kg/m³ (bottom), ``g`` = 10 m/s² |
| Viscosity | ``\eta_1 = 10^{21}`` Pa s, ``\eta_2 = 10^{20}``–``10^{23}`` Pa s |
| Perturbation | ``\Delta`` = 3 km, ``\lambda`` = 64, 128 and 256 km |
| Boundary conditions | Free slip on the sides, no slip at the top and bottom |

One instantaneous Stokes solve per model. The interface is represented by the volume
fraction of each phase in a cell.

## How to run

```sh
julia --project=miniapps --startup-file=no miniapps/DYREL2D/rayleigh_taylor/RayleighTaylorRamberg_DYREL.jl
```

The script runs one 128² model with ``\lambda`` = 256 km; `rayleigh_taylor_sweep(; nx = 256)`
runs the parameter sweep below.

## Results

![Vertical velocity for a wavelength of 256 km and equal viscosities: alternating upwellings and downwellings centred on the interface](../../assets/benchmark_rayleigh_taylor_fields.png)

![Interface velocity against φ₁ for four viscosity ratios at 256 × 256 cells: numerical values plotted on the curves of Ramberg (1968)](../../assets/benchmark_rayleigh_taylor_growth.png)

Relative difference from the analytical interface velocity at 256²:

| ``\eta_2/\eta_1`` | ``\lambda`` = 64 km | ``\lambda`` = 128 km | ``\lambda`` = 256 km |
|---|---|---|---|
| 0.1 | -0.7 % | -0.5 % | -0.2 % |
| 1 | -2.2 % | -0.6 % | -0.2 % |
| 10 | -0.7 % | -0.5 % | -0.2 % |
| 100 | +2.9 % | -0.3 % | -0.1 % |

The perturbation amplitude must be resolved: at 128² it is smaller than one cell (4 km),
and the difference for ``\eta_2/\eta_1 = 100`` and ``\lambda`` = 64 km grows to 37 %.

## Notes

DYREL solver, tolerance ``10^{-8}``, CPU backend, single process.
