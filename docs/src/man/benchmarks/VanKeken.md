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

The argument is the number of cells in each direction.

## Results

![Density at 64² cells and t = 207, just before the first peak: the light layer rises as a plume along the left wall and thins away from it, and the root-mean-square velocity up to that time](../../assets/benchmark_van_keken_field.png)

![Root-mean-square velocity against time at three resolutions, with a close-up of the first peak and the range of the published values](../../assets/benchmark_van_keken.png)

First peak of the root-mean-square velocity:

| Cells | Time steps to t = 2000 | Peak ``V_{rms}`` | Time of the peak |
|---|---|---|---|
| 32² | 183 | 0.003280 | 239.7 |
| 64² | 396 | 0.003207 | 223.8 |
| 128² | 808 | 0.003143 | 216.3 |
| Published | | 0.00289–0.00310 | 206–216 |

The published range covers the four codes of the 1997 study, as tabulated in the
[fieldstone notes](https://github.com/cedrict/fieldstone/blob/master/benchmark_vaks97.tex).
From 64² to 128² the time of the peak moves half as much as from 32² to 64²; the change in
height is similar in both steps and no larger than the scatter between 32² runs (see the
notes). At 128² the peak is at the late end of the published range, and its height is 1.4%
above it.

From t = 0 to 41, ``V_{rms}`` grows at a rate of 0.0106 at 128², against
0.01094 from linear theory for an infinitesimal perturbation and 0.0110–0.0125 in the
published runs.

The second peak, near t = 900–1000, has not converged at these resolutions.

## Notes

DYREL solver, tolerance ``10^{-8}``, particles advected with a second-order Runge-Kutta
scheme, CPU backend, single process. The time step follows the Courant condition, so it
shrinks with the cell size: the table shows the combined error in space and time.
The particles start at random positions, so repeated runs differ: three further 32² runs
gave peaks of 0.003300 to 0.003330 at t = 237.7 to 244.7, after 178 to 217 time steps,
and a further 64² run gave 0.003205 at t = 223.2, after 399 time steps.

The regression test `test/test_VanKeken.jl` runs the same setup at 32² up to t = 300 and
checks the height and time of the first peak to within 5%.
