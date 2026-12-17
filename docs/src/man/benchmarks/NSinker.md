# NSinker (3D)

## Problem and reference

``n`` dense, highly viscous spheres sit at random positions in a unit cube. The viscosity and
density fields are smooth, so the problem tests how the solver copes with large viscosity
contrasts rather than with the discretization of sharp interfaces. There is no analytical
solution; the quantity of interest is the cost of the solve against the viscosity contrast.

The problem is that of D. A. May, J. Brown and L. Le Pourhiet, *A scalable, matrix-free
multigrid preconditioner for finite element discretizations of heterogeneous Stokes flow*,
Computer Methods in Applied Mechanics and Engineering 290 (2015), 496–523,
[doi:10.1016/j.cma.2015.03.014](https://doi.org/10.1016/j.cma.2015.03.014), also used by
J. Rudi, G. Stadler and O. Ghattas, *Weighted BFBT preconditioner for Stokes flow problems
with highly heterogeneous viscosity*, SIAM Journal on Scientific Computing 39 (2017),
S272–S297, [doi:10.1137/16M108450X](https://doi.org/10.1137/16M108450X). The definition here
is that of the ASPECT `benchmarks/nsinker` material model. With ``c_s`` the sinker centers,

```math
\chi(\mathbf{x}) = \prod_{s=1}^{n}\left(1 - \exp\!\left(-\delta\,\max\!\left(0, |\mathbf{x} - \mathbf{c}_s| - \tfrac{\omega}{2}\right)^2\right)\right),
\qquad \delta = 200,\ \omega = 0.1,
```

```math
\eta = \left(\sqrt{R} - \frac{1}{\sqrt{R}}\right)(1 - \chi) + \frac{1}{\sqrt{R}}, \qquad
\rho g = 10\,(1 - \chi),
```

so ``\eta`` ranges from ``1/\sqrt{R}`` away from the sinkers to ``\sqrt{R}`` inside them
(contrast ``R``), and gravity points along ``-z``.

## Setup

| Item | Value (non-dimensional) |
|---|---|
| Domain | Unit cube ``[0, 1]^3`` |
| Sinkers | First ``n`` of the 75 ASPECT centers; ``n = 8`` unless stated |
| Viscosity, buoyancy | As above, evaluated at the cell centers; ``R = 10^2`` to ``10^8`` |
| Boundary conditions | No slip on all six faces (free slip for comparison) |
| Grid | Uniform, 32³ cells unless stated |

The viscosity and ``\rho g`` are written directly to the grid
(`solve_DYREL!(...; update_material = false, linear_viscosity = true)`); there are no
particles or phases. One instantaneous, incompressible Stokes solve per model.

## How to run

```sh
julia --project=miniapps --startup-file=no miniapps/benchmarks/stokes3D/nsinker/NSinker_DYREL.jl
```

The script solves the 32³ model with ``R = 10^4`` and plots the figure below.
`nsinker_DYREL(; nx, R, n_sinkers, no_slip, global_penalty, anderson_PH)` solves one
model and throws an error if DYREL does not converge; `nsinker_study()` runs all the
models below, records non-converged solves instead, and plots the iteration counts.

## Results

![Plane y = 0.48 of the 32³ model with R = 10⁴: log₁₀ η shows a sinker in the upper half and the smooth halo around it; Vz shows the sinker and the fluid below it moving down, and return flow on the left](../../assets/benchmark_nsinker_fields.png)

The arrows are the in-plane velocity ``(V_x, V_z)``.

![DYREL iterations against R at 32³ for four penalty variants: all grow with R; the global penalty with Anderson acceleration needs the fewest iterations and the local penalty without Anderson acceleration the most](../../assets/benchmark_nsinker_iterations.png)

DYREL iterations at 32³ and 8 sinkers, tolerance ``10^{-6}``, cap 128 000 iterations:

| ``R`` | Global penalty | Global, `anderson_PH = 3` | Local penalty | Local, `anderson_PH = 3` |
|---|---|---|---|---|
| ``10^2`` | 10 200 | 4 700 | 10 200 | 4 600 |
| ``10^4`` | 16 700 | 8 200 | 60 600 | 17 400 |
| ``10^6`` | 30 300 | 19 800 | 104 400 | 36 600 |
| ``10^8`` | 55 900 | 43 400 | 124 200 | 66 600 |

All solves reach the tolerance. With the global penalty the iteration count grows
roughly as ``R^{0.12}``. For ``R \ge 10^4`` the local penalty
(`DYREL(...; global_penalty = false)`), which scales the penalty with the local instead of
the mean viscosity, converges much more slowly unless the pressure update uses Anderson
acceleration, and even then it needs more iterations than the default global penalty at 32³.
Without Anderson acceleration, the local penalty at ``R = 10^8`` converges just below the
cap. Anderson acceleration halves the iteration count of the global penalty at
``R \le 10^4``.

At ``R = 10^4``, against resolution and number of sinkers:

| Model | Global penalty | Local, `anderson_PH = 3` |
|---|---|---|
| 16³ | 10 200 | 9 200 |
| 24³ | 13 500 | 14 300 |
| 32³ | 16 700 | 17 400 |
| 48³ | 22 200 | 21 500 |
| 4 sinkers | 35 900 | 2 400 |
| 16 sinkers | 15 500 | 19 700 |
| 32 sinkers | 12 300 | 45 700 |
| Free slip | 13 400 | 27 700 |

The iteration count grows less than linearly with the number of cells per direction,
roughly as its 0.7 (global penalty) to 0.8 (local penalty) power. Its dependence on the
number of sinkers differs between the penalty variants: with the global penalty, which
scales with the mean viscosity, 4 sinkers (all four touch or nearly touch a wall) take the
most iterations.

## Notes

DYREL solver, tolerance ``10^{-6}``, CPU backend with 3 threads, single process. A 32³
iteration took 2.5–5 ms on a shared machine, so wall times are not comparable between
runs: the 32³ solves took 10 s (4 sinkers, local penalty with Anderson acceleration) to
7 minutes (``R = 10^6``, local penalty without Anderson acceleration), the 48³ solves about
4 minutes.

Differences from the ASPECT setup: ASPECT solves the 8-sinker model with ``R = 10^4`` on
a 16³ mesh of ``Q_2 \times Q_1`` elements with GMRES and a block AMG preconditioner, to a
relative tolerance of ``10^{-6}``. Here the grid is a staggered finite-difference grid,
the viscosity is sampled at the cell centers and averaged harmonically onto the cell edges,
and DYREL's tolerance is a residual scaled by the stress and velocity magnitudes, so the
iteration counts are not comparable with those of a Krylov solver.
