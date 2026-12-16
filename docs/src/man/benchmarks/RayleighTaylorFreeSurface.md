# Rayleigh-Taylor instability with a free surface (2D)

## Problem and reference

A dense layer below a free surface sinks into a lighter, weaker mantle. A free surface
reacts much faster than the interior flow, so an explicit update with too large a time
step overshoots and the surface oscillates with growing amplitude: the "drunken sailor"
instability. The setup follows B. J. P. Kaus, H. Mühlhaus, D. A. May, *A stabilization
algorithm for geodynamic numerical simulations with a free surface*, Physics of the Earth
and Planetary Interiors 181 (2010), 12–20,
[doi:10.1016/j.pepi.2010.04.007](https://doi.org/10.1016/j.pepi.2010.04.007).

The benchmark checks that the free-surface stabilization allows time steps that are
unstable without it, and does not change the solution.

## Setup

| Item | Value |
|---|---|
| Domain | 500 km × 500 km of rock, with 100 km of air above |
| Dense layer | 3300 kg/m³, ``\eta = 10^{21}`` Pa s |
| Mantle | 3200 kg/m³, ``\eta = 10^{20}`` Pa s |
| Base of the dense layer | Depth ``95 - 5\sin(\pi x/500\ \mathrm{km})`` km |
| Boundary conditions | Free slip on the sides, no slip at the bottom, free surface |
| Resolution | 64 × 64 cells, fixed time step |

The air is not part of the solve: [variational Stokes](../variational_stokes.md) removes
it, and a marker chain tracks the surface.

## How to run

```sh
julia --project=miniapps --startup-file=no miniapps/DYREL2D/free_surface_stabilization/RayleighTaylor2D_VariationalDYREL.jl
```

The script adapts the time step to the flow. The runs below call `main` with
`fixed_dt = true`, the time step `dt` in seconds, and `free_surface` set to `true` or
`false` to switch the stabilization.

## Results

![Material phases and velocity at 500 kyr in the stabilized run with a 10 kyr step: air above y = -100 km (dark), the dense layer below it (light gray), the mantle (white), the marker chain at the surface (red line), and velocity vectors showing the flow that pulls the dense layer down at the sides](../../assets/benchmark_rayleigh_taylor_free_surface_field.png)

![Highest surface elevation against time with and without stabilization, and depth of the dense layer against time](../../assets/benchmark_rayleigh_taylor_free_surface.png)

Highest surface elevation:

| Stabilization | Time step | 90 kyr | 500 kyr | 2 Myr |
|---|---|---|---|---|
| Off | 10 kyr | failed | failed | failed |
| Off | 2.5 kyr | 69 m | 89 m | not run |
| On | 5 kyr | 65 m | 84 m | 190 m |
| On | 10 kyr | 66 m | 85 m | 191 m |

Without stabilization the 10 kyr step diverges within a few steps, and the solver stops at
the ninth. With it, the same step stays stable to the end of the run at 5 Myr. At 500 kyr
its topography is within 5% of the unstabilized run with a step four times smaller, and
the depth of the dense layer is within 0.1%.

## Notes

Variational DYREL solver, tolerance ``10^{-6}``, CPU backend, single process. The curves
are not compared with the published ones point by point. The particles start at random
positions, so repeated runs differ slightly: a second stabilized run with a 10 kyr step
gave 69 m at 90 kyr and 87 m at 500 kyr.
