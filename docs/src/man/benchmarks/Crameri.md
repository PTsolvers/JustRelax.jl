# Crameri et al.: relaxation of topography (2D)

## Problem and reference

A stiff lid over a weaker mantle carries a cosine-shaped topography, which relaxes under
its own weight. This is case 1 of F. Crameri et al., *A comparison of numerical surface
topography calculations in geodynamic modelling: an evaluation of the 'sticky air'
method*, Geophysical Journal International 189 (2012), 38–54,
[doi:10.1111/j.1365-246X.2012.05388.x](https://doi.org/10.1111/j.1365-246X.2012.05388.x).
It tests the free surface. For small topography the maximum elevation decays as

```math
h(t) = h_0 \exp\left(-\frac{t}{14.825\ \mathrm{kyr}}\right), \qquad h_0 = 7\ \mathrm{km}.
```

The decay time is the one used in the
[ASPECT version](https://github.com/geodynamics/aspect/blob/main/benchmarks/crameri_et_al/case_1/crameri_benchmark_1.prm).

## Setup

| Item | Value |
|---|---|
| Domain | 2800 km × 700 km of rock, with 100 km of air above |
| Lid | 100 km thick, ``\eta = 10^{23}`` Pa s |
| Mantle | ``\eta = 10^{21}`` Pa s |
| Density | 3300 kg/m³ in lid and mantle; ``g`` = 10 m/s² |
| Initial topography | ``h_0\cos(2\pi x/2800\ \mathrm{km})`` |
| Boundary conditions | Free slip on the sides, no slip at the bottom, free surface |
| Time | 100 kyr with a fixed step of 1 kyr |

The air is not part of the solve: [variational Stokes](../variational_stokes.md) removes
it, and a marker chain tracks the surface.

## How to run

```sh
julia --project=miniapps --startup-file=no miniapps/DYREL2D/free_surface_stabilization/Crameri2D_case1_DYREL.jl
```

## Results

![Maximum topography against time: numerical values and the analytical exponential decay from 7 km](../../assets/benchmark_crameri_case1.png)

RESULTS_PENDING

## Notes

Variational DYREL solver, tolerance ``10^{-6}``, CPU backend, single process.
