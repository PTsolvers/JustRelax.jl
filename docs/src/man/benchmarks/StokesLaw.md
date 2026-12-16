# Stokes' law (3D)

## Problem and reference

A sphere of radius ``r`` and excess density ``\Delta\rho`` sinks through a fluid of
viscosity ``\eta``. In an unbounded fluid a rigid sphere sinks at the velocity of Stokes'
law, ``V_S = 2\Delta\rho\,g\,r^2/(9\eta)`` (G. G. Stokes, *On the effect of the internal
friction of fluids on the motion of pendulums*, Transactions of the Cambridge
Philosophical Society 9 (1851), 8–106). A fluid sphere of viscosity ``\lambda\eta``
sinks faster, at the Hadamard-Rybczynski velocity (J. Hadamard, C. R. Acad. Sci. Paris
152 (1911), 1735–1738; W. Rybczynski, Bull. Int. Acad. Sci. Cracovie A (1911), 40–46):

```math
V_{HR} = \frac{2\Delta\rho\,g\,r^2}{9\eta}\,\frac{3(1 + \lambda)}{2 + 3\lambda}.
```

The model is a cube of side ``L`` with free-slip walls, which slow the sphere. To first
order in ``r/L`` the walls act on the sphere through the image flow of a point force at
the center of the cube, and

```math
\frac{V}{V_{HR}} = 1 - K_w\,\frac{r}{L}\,\frac{2 + 3\lambda}{3(1 + \lambda)} + O\!\left(\frac{r^3}{L^3}\right),
\qquad K_w = 3.0125.
```

The free-slip walls are mirror planes, so the image system is a lattice of point forces
with period ``L`` in the horizontal directions and alternating sign every ``L`` in the
vertical. ``K_w`` is the Fourier sum of this lattice minus the free-space Stokeslet. The
same sum for a fully periodic lattice gives ``1.7601\,(4\pi/3)^{1/3} = 2.837``, the
coefficient of H. Hasimoto, *On the periodic fundamental solutions of the Stokes equations
and their application to viscous flow past a cubic array of spheres*, Journal of Fluid
Mechanics 5 (1959), 317–328,
[doi:10.1017/S0022112059000222](https://doi.org/10.1017/S0022112059000222). The factor
``(2 + 3\lambda)/(3(1 + \lambda))`` converts the image velocity, which depends on the
force on the sphere, into a fraction of ``V_{HR}``.

The sinking velocity is the volume average of ``V_z`` over the sphere. It equals the
translation velocity of a rigid or a fluid sphere, because the normal velocity on the
sphere surface is that of the translating sphere.

## Setup

| Item | Value (non-dimensional) |
|---|---|
| Domain | Cube ``[-L/2, L/2]^3``, ``L/r`` = 4, 6, 8, 12, 16 |
| Sphere | Radius ``r = 1`` at the center, excess density ``\Delta\rho\,g = 1`` |
| Viscosity | Fluid ``\eta = 1``, sphere ``\lambda\eta`` with ``\lambda`` = 1 or 100 |
| Boundary conditions | Free slip on all six faces |
| Grid | Uniform, 4 cells per sphere radius (``n = 4L/r`` cells per direction) |

Stokes' law gives ``V_S = 2/9`` in these units. The fluid has zero density, so ``\rho g``
is the buoyancy of the sphere only. Each cell carries the volume fraction of the sphere,
sampled with 4³ points, which sets the cell's density and viscosity. One instantaneous
Stokes solve per model.

## How to run

```sh
julia --project=miniapps --startup-file=no miniapps/benchmarks/stokes3D/stokes_law/StokesLaw_DYREL.jl
```

The script solves one 48³ model with ``L/r = 8`` and ``\lambda = 1``.
`stokes_law_sweep()` runs the box-size sweep below; set `Ls` and `λs` to change it.

## Results

![Vertical velocity on the plane y = 0 through a sphere with λ = 1 in a box with L/r = 8 at 48³ cells: the sphere and a column of fluid above and below it sink, and the fluid returns upward near the walls](../../assets/benchmark_stokes_law_fields.png)

The model of the figure (48³ cells, 6 cells per radius, ``L/r = 8``, ``\lambda = 1``) sinks
at ``V = 0.18285``; the first-order prediction is ``0.18299`` (−0.07 %). The neglected
wall terms and the discretization error have opposite signs here (see below), so this
agreement is closer than either error alone.

![Sinking velocity divided by the Hadamard-Rybczynski velocity against r/L for λ = 1 and λ = 100 at 4 cells per radius: the points approach the first-order wall correction lines as r/L decreases](../../assets/benchmark_stokes_law_walls.png)

``V/V_{HR}`` at 4 cells per radius, against the first-order wall correction:

| ``L/r`` | Cells | ``\lambda = 1`` | First order | Difference | ``\lambda = 100`` | First order | Difference | DYREL iterations (``\lambda`` = 1 / 100) |
|---|---|---|---|---|---|---|---|---|
| 4 | 16³ | 0.4006 | 0.3724 | +7.6 % | 0.3309 | 0.2494 | +33 % | 2000 / 10100 |
| 6 | 24³ | 0.5837 | 0.5816 | +0.4 % | 0.5312 | 0.4996 | +6.3 % | 2700 / 19000 |
| 8 | 32³ | 0.6823 | 0.6862 | −0.6 % | 0.6444 | 0.6247 | +3.2 % | 2700 / 25200 |
| 12 | 48³ | 0.7841 | 0.7908 | −0.8 % | 0.7637 | 0.7498 | +1.9 % | 4500 / 32100 |
| 16 | 64³ | 0.8359 | 0.8431 | −0.9 % | 0.8250 | 0.8123 | +1.6 % | 4500 / 34600 |

In small boxes the ``O(r^3/L^3)`` wall terms are large, more so for the nearly rigid
sphere. For ``L/r \ge 8`` the remaining difference is the discretization error of a sphere
resolved by 4 cells per radius. At ``L/r = 4`` it is, relative to a first-order
extrapolation in the cell size:

| Cells per radius | ``\lambda = 1`` | ``\lambda = 100`` |
|---|---|---|
| 4 | −2.7 % | +2.9 % |
| 6 | −1.6 % | +1.8 % |
| 8 | −1.0 % | +1.3 % |
| 12 | −0.7 % | +0.8 % |

The velocity converges at first order in the cell size, from below for ``\lambda = 1`` and
from above for ``\lambda = 100``. At 100 × the fluid viscosity the sphere is nearly
rigid: ``V_{HR}`` is 0.3 % above ``V_S``.

## Notes

DYREL solver, tolerance ``10^{-8}``, CPU backend (Threads), single process. The
48³ model takes about 1 minute with 8 threads; the full sweep took about 3 hours on a
shared, heavily loaded machine, most of it for ``\lambda = 100``, which needs 5–9 times as many iterations
than ``\lambda = 1``.

Differences from the
[ASPECT Stokes' law benchmark](https://aspect-documentation.readthedocs.io/en/latest/user/cookbooks/cookbooks/stokes/doc/stokes.html):
ASPECT uses a 2890 km cube with free-slip walls, a sphere of radius 200 km with
``\Delta\rho`` = 100 kg/m³ on a background density of 3300 kg/m³, and the same viscosity
(``10^{22}`` Pa s) inside and outside the sphere (``\lambda = 1``, ``L/r = 14.45``), on an
adaptively refined mesh. It reports 8.865 × 10⁻¹⁰ m/s against Stokes' law,
8.72 × 10⁻¹⁰ m/s, and attributes the difference to the viscous sphere, the finite box
and the mesh. For that setup ``V_{HR}`` is 1.2 ``V_S`` = 10.46 × 10⁻¹⁰ m/s and the
first-order wall factor is 0.826, giving 8.65 × 10⁻¹⁰ m/s: the two corrections nearly
cancel, and the ASPECT value is 2.5 % above the corrected one. Here the box size and the
viscosity ratio are varied, so both corrections are tested separately, on a uniform grid,
in non-dimensional units, and with zero fluid density.
