# Crameri et al.: surface topography (2D)

Cases 1 and 2 of F. Crameri et al., *A comparison of numerical surface
topography calculations in geodynamic modelling: an evaluation of the 'sticky air'
method*, Geophysical Journal International 189 (2012), 38–54,
[doi:10.1111/j.1365-246X.2012.05388.x](https://doi.org/10.1111/j.1365-246X.2012.05388.x),
test the free surface. Both have a 100 km thick stiff lid over a weaker mantle.

## Case 1: relaxation of topography

### Problem and reference

A stiff lid over a weaker mantle carries a cosine-shaped topography, which relaxes under
its own weight. For small topography the maximum elevation decays as

```math
h(t) = h_0 \exp\left(-\frac{t}{14.825\ \mathrm{kyr}}\right), \qquad h_0 = 7\ \mathrm{km}.
```

The decay time is the one used in the
[ASPECT version](https://github.com/geodynamics/aspect/blob/main/benchmarks/crameri_et_al/case_1/crameri_benchmark_1.prm).

### Setup

| Item | Value |
|---|---|
| Domain | 2800 km × 700 km of rock, with 100 km of air above |
| Lid | 100 km thick, ``\eta = 10^{23}`` Pa s |
| Mantle | ``\eta = 10^{21}`` Pa s |
| Density | 3300 kg/m³ in lid and mantle; ``g`` = 10 m/s² |
| Initial topography | ``h_0\cos(2\pi x/2800\ \mathrm{km})`` |
| Boundary conditions | Free slip on the sides, no slip at the bottom, free surface |
| Time | 100 kyr with a fixed step of 0.5 to 2 kyr; the script uses 1 kyr |

The air is not part of the solve: [variational Stokes](../variational_stokes.md) removes
it, and a marker chain tracks the surface.

### How to run

```sh
julia --project=miniapps --startup-file=no miniapps/DYREL2D/free_surface_stabilization/Crameri2D_DYREL.jl
```

### Results

![Maximum topography against time: numerical values and the analytical exponential decay from 7 km](../../assets/benchmark_crameri_case1.png)

The figure is the 256 × 128 run with a 0.5 kyr step. Errors are against the analytical
decay, over the whole run and at 14 kyr, where the analytical height is 2723 m:

| Cells | Time step | Maximum error | Error at 14 kyr |
|---|---|---|---|
| 64 × 32 | 1 kyr | 63 m | 49 m |
| 128 × 64 | 2 kyr | 99 m | 96 m |
| 128 × 64 | 1 kyr | 49 m | 48 m |
| 128 × 64 | 0.5 kyr | 42 m | 26 m |
| 256 × 128 | 1 kyr | 91 m | 88 m |
| 256 × 128 | 0.5 kyr | 56 m | 53 m |

The numerical topography follows the analytical curve to within 1.4% of the initial 7 km
in every run. It is too high, which is what the stabilization would give: the
free-surface term treats the surface motion implicitly, which is first-order accurate in
time and slows the decay.

The error falls with the time step but not with the cell size: at equal steps the
256 × 128 runs are less accurate than the 128 × 64 runs. The table therefore shows
agreement with the solution, not grid convergence. The late decay is also too slow: at 100 kyr
the runs retain 20–36 m, against 8 m in the analytical solution.

### Notes

Variational DYREL solver, tolerance ``10^{-6}``, CPU backend, single process.
Repeated runs are not identical: two 64 × 32 runs gave maximum
errors of 63 m and 79 m.

## Case 2: dynamic topography above a rising plume

### Problem and reference

A buoyant, weak sphere rises from 400 km depth, flattens below the lid, and lifts the
surface. The maximum topography is compared with the free-surface curves of UNDERWORLD,
SULEC and MILAMIN_VEP in Crameri et al. (2012), as distributed with the
[ASPECT version](https://github.com/geodynamics/aspect/tree/main/benchmarks/crameri_et_al/case_2).
They peak at 818–843 m between 15.8 and 16.8 Myr.

### Setup

| Item | Value |
|---|---|
| Domain | 2800 km × 700 km of rock, with 100 km of air above |
| Lid | 100 km thick, ``\eta = 10^{23}`` Pa s, 3300 kg/m³ |
| Mantle | ``\eta = 10^{21}`` Pa s, 3300 kg/m³ |
| Plume | Radius 50 km, centered at x = 1400 km and 400 km depth; ``\eta = 10^{20}`` Pa s, 3200 kg/m³ |
| Gravity | ``g`` = 10 m/s² |
| Initial topography | Flat |
| Boundary conditions | Free slip on the sides, no slip at the bottom, free surface |
| Time | 20 Myr with a fixed step of 100 kyr |

### How to run

```sh
julia --project=miniapps --startup-file=no miniapps/DYREL2D/free_surface_stabilization/Crameri2D_DYREL.jl 2
```

### Results

![Vertical velocity at 20 Myr, with the free surface as a black line](../../assets/benchmark_crameri_case2_fields.png)

![Maximum topography against time: variational DYREL and the published free-surface codes](../../assets/benchmark_crameri_case2.png)

The figures are the 128 × 64 run with a 100 kyr step. Maximum topography in meters:

| Time [Myr] | UNDERWORLD | SULEC | MILAMIN_VEP | Figure run | Four runs |
|---|---|---|---|---|---|
| 0.2 | 224 | 224 | 223 | 241 | 241–244 |
| 1 | 287 | 286 | 284 | 314 | 295–327 |
| 2 | 342 | 341 | 337 | 343 | 338–365 |
| 5 | 506 | 506 | 515 | 486 | 478–488 |
| 10 | 730 | 735 | 748 | 679 | 676–697 |
| 15 | 814 | 834 | 838 | 795 | 782–804 |
| 20 | 803 | 823 | 832 | 816 | 791–816 |
| Peak | 818 | 843 | 842 | 818 | 804–818 |
| Time of peak [Myr] | 15.8 | 16.6 | 16.8 | 18.3 | 16.8–19.8 |

"Four runs" are three runs with a 100 kyr step and one with a 50 kyr step, all at
128 × 64. The peak is at most the lowest published peak (818 m) and 3–5% below the
highest, and it is reached on a flatter curve that tops out up to 3 Myr later. At 1 Myr
the topography is up to 15% too high; between 5 and 15 Myr it is 1–10% too low. Grid
convergence has not been checked.

### Notes

Variational DYREL solver, tolerance ``10^{-6}``, CPU backend, single process.
Repeated runs are not identical; the table shows the spread. Some runs show
step-to-step jumps of the maximum topography of about 10 m after the plume head reaches
the lid, and the surface above the plume carries a grid-scale roughness of a few tens of
meters.
