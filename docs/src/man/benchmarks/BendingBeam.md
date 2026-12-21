# Viscoelastic bending beam (2D)

## Problem and reference

A dense viscoelastic beam, clamped to the left wall, sits in a light viscous fluid. Gravity
bends it for 50 kyr and is then switched off; the beam recovers the stored elastic
deflection. The beam has a Maxwell time of 3.2 Myr, so it is nearly elastic over the run,
while the fluid (Maxwell time 0.32 yr) is viscous and sets how fast the beam moves.

The setup is that of B.2.3 in T. Keller, D. A. May and B. J. P. Kaus, *Numerical modelling
of magma dynamics coupled to tectonic deformation of lithosphere and crust*, Geophys. J. Int.
195 (2013), 1406–1422, [doi:10.1093/gji/ggt306](https://doi.org/10.1093/gji/ggt306), with
the dimensions, densities and time stepping of the ASPECT `viscoelastic_bending_beam`
benchmark ([parameter file](https://github.com/geodynamics/aspect/tree/main/benchmarks/viscoelastic_bending_beam)).
Neither publishes a deflection curve: Keller et al. (2013) state that the beam returns to
its initial position, and the ASPECT parameter file that it recovers over about 500 kyr.
The comparison here is therefore qualitative. As a scale, the tip deflection of a clamped
elastic beam under the uniform load ``q = \Delta\rho\,g\,h``, with plane-strain modulus
``E' = 2G/(1-\nu)`` and a Timoshenko shear correction, is

```math
w_{\mathrm{el}} = \frac{q L^4}{8 E' I} + \frac{q L^2}{2 \kappa G h} = 319.8\ \mathrm{m},
\qquad I = \frac{h^3}{12},\ \kappa = \frac{5}{6};
```

the fluid limits how much of it the beam reaches in 50 kyr.

## Setup

| Item | Value |
|---|---|
| Domain | 7.5 km × 5 km |
| Beam | ``0 \le x \le L = 4.5`` km, ``2.5 \le y \le 3`` km (thickness ``h`` = 0.5 km) |
| Density | Beam 3300 kg/m³, fluid 2800 kg/m³; ``g`` = 10 m/s² until 50 kyr, then 0 |
| Viscosity | Beam ``10^{24}`` Pa s, fluid ``10^{18}`` Pa s |
| Shear modulus | Beam ``10^{10}`` Pa, fluid ``10^{11}`` Pa; Poisson ratio 0.49 |
| Boundary conditions | No slip on the left wall, free slip on the other three |
| Time | 500 kyr; ``\Delta t = \min(5\ \mathrm{kyr},\ 2\Delta t_{\mathrm{prev}},\ 0.5\,\Delta x/\max\lvert\mathbf{v}\rvert)``, restarting from 10 yr at 0 and 50 kyr |

Particles carry the two phases and the deviatoric stress; the stress is advected and
rotated with them (`rotate_stress!`, `stress2grid!`). Gravity is switched off by passing a
second set of material parameters with ``g = 0`` to the solver. A passive marker on the beam
axis at the tip, ``(L, 2.75\ \mathrm{km})``, records the tip deflection.

## How to run

```sh
julia --project=miniapps --startup-file=no miniapps/benchmarks/stokes2D/bending_beam/BendingBeam2D_DYREL.jl
```

The script runs a 75 × 50 model (the ASPECT resolution) to 500 kyr and writes the tip
deflection and the two figures below; an argument sets the vertical resolution, e.g.
`... BendingBeam2D_DYREL.jl 30`.

## Results

![Deviatoric stress τxx at 50, 150 and 500 kyr on 75 × 50 cells, with the beam outline in black and its initial position dashed: the beam bends down with tension on top and compression below near the clamp, then straightens as the stress decays](../../assets/benchmark_bending_beam_fields.png)

![Tip deflection against time: the deflection grows almost linearly to 292 m at 50 kyr, below the static elastic deflection of 320 m, then decays toward 40 m at 500 kyr](../../assets/benchmark_bending_beam_tip.png)

On 75 × 50 cells the beam bends to 292.3 m at 50 kyr, 91 % of ``w_{\mathrm{el}}``: drag in the
fluid limits the bending rate, so the beam does not reach static equilibrium in 50 kyr. The
tip keeps moving down for about 1 kyr after gravity is removed (maximum 294.8 m at 51.3 kyr)
while the curvature near the clamp relaxes, then rises. At 500 kyr the tip deflection is
40.2 m: 86.3 % of the maximum deflection is recovered, and the beam is nearly free of stress.

The residual deflection is larger than the viscous creep of the beam explains. With
elastic strain decaying at the Maxwell rate, creep leaves a permanent deflection of about
``\int w\,dt/\tau_M`` = 15.3 m, where ``\tau_M = \eta/G`` = 3.2 Myr; the model keeps 40.2 m.
The recovery also depends strongly on resolution, while the bending phase does not:

| Cells | ``w`` at 50 kyr [m] | ``w`` at 100 kyr [m] | ``w`` at 150 kyr [m] | ``w`` at 300 kyr [m] |
|---|---|---|---|---|
| 45 × 30 | 286.8 | 260.7 | – | – |
| 75 × 50 | 292.3 | 192.3 | 124.7 | 53.5 |
| 90 × 60 | 284.5 | 160.3 | 91.6 | 34.8 |

The beam is 3, 5 and 6 cells thick on these grids. A plausible cause is the cells cut by
the beam surface, where the phase viscosities are averaged harmonically: they are weak and
viscous, which thins the elastic beam and lets part of its stress relax; this was not
tested. The recovered fraction at 500 kyr is therefore not converged; the trend suggests that
the 75 × 50 run overestimates the residual deflection. Keller et al. (2013) report full
recovery at 300 × 200 elements.

## Notes

DYREL solver with the default (global) penalty, Anderson acceleration of the pressure update
(`anderson_PH = 3`), tolerance ``10^{-5}``; CPU backend with 3 threads, single process. With
the local penalty (`global_penalty = false`) the pressure residual stalled near
``1.2 \times 10^{-6}`` at a tolerance of ``10^{-6}``. Tolerances of ``10^{-5}`` and ``10^{-6}``
give tip deflections within 0.04 % over the first 8 kyr. The 75 × 50 run takes 116 time
steps and about 29 minutes; each step takes 5 400–90 600 DYREL iterations (median 34 500). All
solves converge; the script stops if one does not.

The elasticity is slightly compressible (Poisson ratio 0.49): with 0.5 the first solve did
not converge. The time step is capped at 5 kyr instead of the 1 kyr of ASPECT; on 45 × 30
cells the two caps give tip deflections within 1.7 % up to 100 kyr. The 45 × 30 and 90 × 60 runs
were stopped at 100 and 305 kyr. The particles start at random positions, fixed by the
`seed` keyword.
