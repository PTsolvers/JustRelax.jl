# van Keken thermochemical convection (2D)

## Problem and reference

A light layer below a denser one rises as a plume along one wall, in an isothermal,
isoviscous Rayleigh-Taylor instability. The reference is P. E. van Keken, S. D. King,
H. Schmeling, U. R. Christensen, D. Neumeister, M.-P. Doin, *A comparison of methods for
the modeling of thermochemical convection*, Journal of Geophysical Research 102 (1997),
22477–22495, [doi:10.1029/97JB01353](https://doi.org/10.1029/97JB01353).

The codes in that study agree on the first overturn. Later, smaller instabilities depend
on the method, so the comparison here is limited to the first peak of the
root-mean-square velocity.

## Setup

| Item | Value |
|---|---|
| Domain | ``[0, 0.9142] \times [0, 1]`` |
| Interface | ``y = 0.2 + 0.02\cos(\pi x/0.9142)`` |
| Density | 1 below the interface, 2 above, with ``g = 1`` |
| Viscosity | ``\eta = 1`` in both layers |
| Boundary conditions | No slip at the top and bottom, free slip on the sides |
| Time | 0 to 2000 |

## How to run

```sh
julia --project=miniapps --startup-file=no miniapps/DYREL2D/VanKeken/VanKeken_DYREL.jl 64
```

The argument is the number of cells in each direction. The APT version is
`miniapps/benchmarks/stokes2D/VanKeken/VanKeken.jl`.

## Results

![Root-mean-square velocity against time at three resolutions, with the published first peak marked](../../assets/benchmark_van_keken.png)

RESULTS_PENDING

## Notes

DYREL solver, tolerance ``10^{-8}``, particles advected with a second-order Runge-Kutta
scheme, CPU backend, single process.
