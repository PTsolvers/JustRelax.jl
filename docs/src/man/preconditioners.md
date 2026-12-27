# Preconditioners

[`solve_DYREL!`](@ref JustRelax.JustRelax2D.solve_DYREL!) and
[`solve_VariationalDYREL!`](@ref JustRelax.JustRelax2D.solve_VariationalDYREL!) find the
velocity by iteration. A preconditioner lowers the number of iterations, and the converged
solution stays the same within the tolerance. [`Jacobi`](@ref JustRelax.Jacobi) is the default,
and [`FSAI`](@ref JustRelax.FSAI) and [`BPX`](@ref JustRelax.BPX) are alternatives.

## What a preconditioner does

Between two pressure updates, DYREL solves the momentum balance for the velocity
$\boldsymbol{v}$, a large linear or linearized system

```math
A\,\boldsymbol{v} = \boldsymbol{b}, \qquad R = \boldsymbol{b} - A\,\boldsymbol{v},
```

where the momentum operator $A$ contains the viscosities, the grid spacing and the pressure
penalty, and $R$ is the residual. Each iteration computes $R$ and corrects the velocity with
$M R$, where the preconditioner $M$ is a cheap approximation of $A^{-1}$. The iteration count
grows roughly with the square root of the condition number

```math
\kappa = \frac{\lambda_{\max}(M A)}{\lambda_{\min}(M A)} ,
```

the ratio of the largest to the smallest eigenvalue. Finer grids and larger viscosity
contrasts increase $\kappa$, and a better $M$ lowers it.

![Two rows of tick marks on a logarithmic eigenvalue axis. With Jacobi the eigenvalues span 6.2e-5 to 3.8, with FSAI 1.6e-4 to 3.1. A dashed line marks the bound 4 to the right of both](../assets/preconditioner_spectrum.svg)

*Computed eigenvalues of $M A$ for the SolVi benchmark on 32 × 32 cells, a circular inclusion 1000 times weaker than its surroundings, with `GlobalPenalty()`. Both spectra stay below the bound 4. FSAI raises the smallest eigenvalue, and $\kappa$ falls from 62,000 to 19,000.*

## Jacobi

`Jacobi()` divides each residual by the diagonal entry $D$ of its momentum row, so
$M = D^{-1}$. This removes most of the difference in scale between stiff and weak regions.
Each velocity node $i$ has its own pseudo-time step

```math
\Delta\tau_i = \frac{2\,\mathrm{CFL}}{\sqrt{\lambda_{\max,i}}},
```

with $\lambda_{\max,i}$ a bound computed from the entries of row $i$. The damping follows
from an estimate of the smallest eigenvalue, which the solver updates every `nout` iterations.

## FSAI

`FSAI()` is a factorized sparse approximate inverse. It uses the coupling between neighboring
nodes, which Jacobi ignores:

```math
M = G^{\mathsf T} G\,S ,
```

where $S$ holds the control volumes of the nodes. A row of $G$ holds a velocity node $i$ and
its west and south neighbors of the same component. With $d$ the diagonal entries of $S D$ and
$-a_W$, $-a_S$ the entries of $S A$ between node $i$ and these neighbors, the row has a closed form:

```math
G_{ii} = \Bigl(d_i - \frac{a_W^2}{d_W} - \frac{a_S^2}{d_S}\Bigr)^{-1/2},
\qquad
G_{iW} = \frac{a_W}{d_W}\,G_{ii},
\qquad
G_{iS} = \frac{a_S}{d_S}\,G_{ii} .
```

![Horizontal velocity nodes on a staggered grid. Left: a row of G uses node i and its neighbors W and S. Right: a row of GᵀG uses node i and W, S, E, N, SE and NW](../assets/preconditioner_stencil.svg)

*Nodes that contribute to the correction of node $i$, shown for the horizontal velocity. Applying $G$ and then $G^{\mathsf T}$ reaches seven nodes. SE and NW are among them, SW and NE are not.*

In 3D a row of $G$ also holds the bottom neighbor B, with $-a_B$ its entry of $S A$: the pivot
becomes $d_i - a_W^2/d_W - a_S^2/d_S - a_B^2/d_B$, and $G_{iB} = (a_B/d_B)\,G_{ii}$.

All nodes share one pseudo-time step, $\Delta\tau^2 = 4\,\mathrm{CFL}^2/\lambda_{\max}$, with
the bound $\lambda_{\max} = 4$ in 2D and 6 in 3D. The velocity then moves along a direction $\boldsymbol{w}$ that
remembers earlier corrections,

```math
\boldsymbol{w} \leftarrow \frac{k-1}{k+2}\,\boldsymbol{w} + M R ,
```

where $k$ counts the iterations since the last restart. Every 10 iterations the solver checks
the direction and restarts the momentum ($k = 1$) if $\boldsymbol{w}$ points against the
residual, or if the residual norm exceeds twice its smallest value since the last restart. The
second test limits the momentum where non-associated plasticity makes $A$ nonsymmetric. The solver
rebuilds $G$ once a viscosity has changed by more than 10 %.

One application takes one small stencil pass in 2D and two in 3D instead of a division, and one
more halo exchange per iteration under MPI. `FSAI()` stores eight more velocity-sized arrays in 2D,
eighteen in 3D, and a copy of the center and vertex viscosities.

## BPX

Jacobi and FSAI exchange information only between nearby nodes. They remove errors with a
wavelength of a few cells quickly and errors that span many cells slowly, and a finer grid puts
more cells into every wavelength. `BPX()`, named after Bramble, Pasciak and Xu, adds corrections
from a hierarchy of coarser grids, each with half the cells of the previous one along each axis.
An error that spans 64 cells of the fine grid spans 8 cells three grids further down, where a
diagonal scaling reduces it well. The preconditioner is a sum over the grids $\ell$, with the fine
grid as $\ell = 1$:

```math
M = D^{-1} + \sum_{\ell \ge 2} P_\ell\, C_\ell\, P_\ell^{\mathsf T} S .
```

![The residual R goes to three grids with 16 × 16, 8 × 8 and 4 × 4 cells. Each grid scales it, by the inverse of D on the fine grid and by C₂ and C₃ on the coarser ones. The interpolated results add up to M R](../assets/preconditioner_levels.svg)

*One application of `BPX()` on 16 × 16 cells. All grids start from the same residual, which the fine grid uses unchanged, and their corrections are added.*

- **Transfers.** $P_\ell$ interpolates a velocity linearly from grid $\ell$ to the fine grid. Its transpose
  $P_\ell^{\mathsf T}$ collects the residual with the same weights. The weights follow from the
  vertex coordinates, so they contain the refinement of a nonuniform grid. If the number of cells is
  odd, the last coarse cell holds three finer ones.
- **Coarse diagonals.** $C_\ell$ holds the inverse diagonal that the momentum operator has on grid
  $\ell$, with viscosities averaged from the finer grid. An average can hide stiff rock next to a
  viscosity jump, so a second diagonal, computed from the operator on the next finer grid, limits
  the correction there.
- **Free surfaces and prescribed velocities.** A coarse velocity node between two cells without rock
  gets no correction. Next to nodes inside the domain whose velocity is prescribed (`dirichlet`),
  $C_\ell$ is smaller, because the correction is cut off there.

The iteration is the one of `FSAI()`, but $\lambda_{\max}$ is an estimate from ten steps of the
Lanczos method instead of the constant 4 or 6. The solver rebuilds the coarse grids and repeats the
estimate once a viscosity has changed by more than a factor of 1.5. In between, it shortens the
pseudo-time step if a viscosity grows. With the free-surface stabilization, the solver adds a margin
for the horizontal part of that term to $\lambda_{\max}$, and stops with an error if the margin exceeds a tenth
of the estimate, which happens at large time steps. In that case, reduce the time step or `free_surface`.

One application adds a restriction and an interpolation per coarser grid to the work of Jacobi. In
2D CPU benchmarks, an iteration typically took 1.1 to 1.4 times as long as with `FSAI()` on grids 256 cells
wide, and 1.4 to 2.4 times on 64 × 64 cells or fewer. Under MPI, every coarser grid adds one halo exchange per iteration.
In 2D, `BPX()` stores eleven arrays of about the size of the grid and six smaller ones per coarser grid,
about 15 % more memory than `FSAI()`. In 3D it stores thirteen, nine of them velocity-sized, and eight smaller
ones per coarser grid. A coarser grid has an eighth of the cells, so all of them together add about 10 %, and
on 64³ cells `BPX()` needs about a quarter less memory than `FSAI()`.

## Selecting a preconditioner

The choice is a keyword of the [`DYREL`](@ref JustRelax.JustRelax2D.DYREL) constructor. The solver call does not change:

```julia
dyrel = DYREL(
    backend, stokes, rheology, phase_ratios, grid.di, dt;
    preconditioner = FSAI(),
)

out = solve_DYREL!(
    stokes, ρg, dyrel, flow_bcs, phase_ratios,
    rheology, args, grid, dt, igg;
    linear_viscosity = true,
)
out.iter  # iterations of this solve
```

`BPX()` is passed in the same way and uses as many grids as the resolution allows.
`BPX(; nlevels = 4)` limits their number to four, the fine grid included.

For `solve_VariationalDYREL!`, pass the `RockRatio` after `phase_ratios`, as described in
[Variational DYREL](@ref).

| | `Jacobi()` | `FSAI()` | `BPX()` |
|:---|:---|:---|:---|
| `solve_DYREL!` | 2D, 3D | 2D, 3D, without a free surface | 2D, 3D, without a free surface |
| `solve_VariationalDYREL!`, free surface included | 2D, 3D | 2D, 3D | 2D, 3D |
| Nonuniform grids | as the solver | as the solver | as the solver |
| Periodic boundaries | as the solver | as the solver, at least 3 cells along a periodic direction | on one rank |
| Several MPI ranks | yes | yes | yes, with suitable local sizes |

Unsupported combinations throw an `ArgumentError`. The iteration count of `FSAI()` does not depend
on the number of ranks, up to round-off. The same holds for `BPX()` as long as the number of grids
stays the same, with or without the free-surface stabilization.

On one rank, `BPX()` accepts any number of cells and coarsens until an axis has fewer than 8. A periodic
direction is coarsened only while its number of cells is even, so that no coarse cell spans the seam; with an
odd number there are no coarser grids. On several ranks, where `BPX()` rejects periodic boundaries, the local
grid size decides how many grids there are:

- Along an axis divided among ranks, the number $n$ of local cells, which includes the overlap of 2, must be
  even and at least 6. An undivided axis needs at least 8 cells. Otherwise there is no coarser grid, and
  the constructor throws an `ArgumentError`.
- Each further grid halves $n - 2$. Sizes $n = m\,2^k + 2$ with a small $m$ give the most grids: 130
  local cells allow seven, 126 only three. In 3D with all
  three axes divided, 18, 34 and 66 local cells per axis give four, five and six grids, but 16, 32 and 64
  only two.
- Call `DYREL` after `init_global_grid`, because the coarse grids copy the layout of the ranks.

## Which one to use

Keep `Jacobi()` for a free surface in `solve_DYREL!`. For other models, try `FSAI()`; in 2D, try
`BPX()` on grids finer than about 64 × 64 cells. In 3D, `BPX()` took the fewest iterations in all five models
[measured below](@ref "BPX in 3D").

On 32 × 32 cells and with the default penalty, `FSAI()` compares with `Jacobi()` as follows, in iterations
of the 2D solvers:

| Setup | `Jacobi()` | `FSAI()` | Change |
|:---|---:|---:|---:|
| SolCx | 2700 | 1100 | −59 % |
| SolVi | 2800 | 1700 | −39 % |
| Shear band, 10 steps | 19650 | 14200 | −28 % |
| Free surface, linear, 2 steps | 3700 | 2000 | −46 % |
| Free surface, power law, 2 steps | 3220 | 1600 | −50 % |

In 3D the gain is smaller and not uniform. On 4 CPU threads, with an inclusion 1000 times
stiffer or weaker than its surroundings:

| Setup | Cells | `Jacobi()` iterations, time | `FSAI()` iterations, time |
|:---|---:|---:|---:|
| SolVi | 32³ | 660, 3.0 s | 500, 2.3 s |
| SolVi | 48³ | 820, 9.1 s | 780, 8.4 s |
| Stiff inclusion, off center | 32³ | 39240, 149 s | 29820, 97 s |
| Stiff inclusion, off center | 48³ | 38040, 411 s | 42320, 487 s |
| Weak inclusion, off center | 32³ | 1960, 7.1 s | 1780, 7.1 s |
| Weak inclusion, off center | 48³ | 2560, 27.9 s | 1880, 17.7 s |
| Shear band, 16 steps | 24³ | 11050, 26 s | 6150, 16 s |
| Shear band, 16 steps | 32³ | 11950, 42 s | 8050, 39 s |

With one viscosity, as in the Taylor–Green benchmark, `FSAI()` takes as many iterations as
`Jacobi()`. An iteration with `FSAI()` costs more, so compare run times on your own model and
hardware before a long run.

In 2D, the gain of `BPX()` grows with the resolution. These iteration counts are from a CPU with 4
threads and one rank, on uniform grids without a free surface and with `penalty = GlobalPenalty()`:

| Setup | Cells | `Jacobi()` | `FSAI()` | `BPX()` | `FSAI()` / `BPX()` |
|:---|:---|---:|---:|---:|---:|
| SolCx-type viscosity jump of 1000 | 128 × 128 | 21960 | 15340 | 1780 | 8.6 |
| | 256 × 256 | 40320 | 30980 | 1760 | 17.6 |
| Inclusion 1000 times stiffer, off center | 128 × 128 | 24500 | 17960 | 1440 | 12.5 |
| | 256 × 256 | 49300 | 35880 | 1760 | 20.4 |
| Shear band, 15 steps | 128 × 128 | 69490 | 48820 | 11820 | 4.1 |
| Subduction, viscoelastoplastic, 5 steps | 256 × 128 | 50300 | 27100 | 7600 | 3.6 |
| Power-law inclusion | 64 × 64 | 5770 | 4000 | 4050 | 1.0 |

![Iterations against resolution. From 64 × 32 to 256 × 128 cells, Jacobi rises from 14100 to 50300, FSAI from 7900 to 27100, and BPX from 5900 to 7600](../assets/preconditioner_resolution.svg)

*Iterations of five time steps of the viscoelastoplastic subduction model in the table, on logarithmic axes.*

`BPX()` also takes fewer iterations below a free surface, in `solve_VariationalDYREL!` with the free-surface
stabilization. The first model is an inclusion 100 times stiffer than its surroundings, solved with
`BPX(; nlevels = 4)`. The second has a region of prescribed velocity inside the domain. These counts are from one
CPU rank, with a convergence check every 20 iterations:

| Setup | Cells | `FSAI()` | `BPX()` | `FSAI()` / `BPX()` |
|:---|:---|---:|---:|---:|
| Curved surface, first step | 66 × 66 | 2460 | 1160 | 2.1 |
| | 130 × 130 | 3500 | 1560 | 2.2 |
| Subduction, 5 steps | 64 × 32 | 4180 | 2540 | 1.6 |
| | 128 × 64 | 8400 | 3440 | 2.4 |
| | 256 × 128 | 19580 | 3980 | 4.9 |

With periodic boundaries the counts of `BPX()` also stay flat as the grid is refined. Simple shear on a grid
periodic along x, with a viscosity ratio of 100 along that direction, takes these iterations in `solve_DYREL!`
with the default penalty:

| Cells | `Jacobi()` | `FSAI()` | `BPX()` |
|:---|---:|---:|---:|
| 32 × 32 | 7750 | 4850 | 2500 |
| 64 × 64 | 13800 | 7800 | 2450 |
| 128 × 128 | 24600 | 13400 | 2600 |

In 2D, `BPX()` gains less, or nothing, in two situations:

- **Small grids.** On 64 × 64 cells or fewer, the saved iterations can be too few to pay for the
  coarse grids. The power-law inclusion on 64 × 64 cells takes as many iterations as with `FSAI()`, and
  each one costs more.
- **Strongly refined grids.** On 256 × 256 cells refined vertically toward the center of the box, with
  the largest cells about 32 times higher than the smallest, the SolCx-type model takes 11580
  iterations with `BPX()` and 83480 with `FSAI()`, a ratio of 7.2 instead of 17.6. For an inclusion
  1000 times weaker than its surroundings, refinement lowers the ratio from 8.2 to 3.7.

For strong inclusions, prefer `GlobalPenalty()` to `LocalPenalty()` with `BPX()` too. On 128 × 128 cells, an inclusion 1000 times
weaker than its surroundings takes 7 pressure updates with the global penalty and 226 with the local one, and
one 1000 times stiffer takes 6 and 33.

On 258 × 258 cells, the SolCx-type model takes 1920 iterations with `BPX()` on 1, 2 and 4 CPU ranks, and the
stiff inclusion 1560.

A free surface with a vertical step can keep the solve from converging. With the step at 55 % of the width,
neither `FSAI()` nor `BPX()` converged on 34 × 34 and 130 × 130 cells, and both did on 66 × 66.

An iteration with `FSAI()` or `BPX()` costs more than one with `Jacobi()`, so compare run times on your
own model and hardware before a long run.

Two cases call for `Jacobi()` instead of `FSAI()`:

- **Mirror-symmetric models with a stiff inclusion and `global_penalty = false`.** The SolVi
  setup with a centered inclusion 1000 times stiffer than its surroundings takes 3900
  iterations with `FSAI()` and 2200 with `Jacobi()`. `Jacobi()` preserves the symmetry and
  never excites the slow translation and rotation of the inclusion. The stencil of `FSAI()` has
  a preferred direction and excites them. With the inclusion off center, `FSAI()` took fewer
  iterations in every case measured.
- **An isolated cut cell.** In the variational solver, a single cell of rock that touches no
  other rock leaves $G$ undefined, and the solver stops with an error. Larger patches of rock
  surrounded by air are not detected. With any preconditioner, the solve does not converge
  if gravity acts on such a patch and the free-surface stabilization is off.

### BPX in 3D

These iteration counts are from a CPU with 4 threads and one rank, on uniform grids of 32³ cells with the default
penalty. The viscosity contrast is 1000 in the first four models, solved with `solve_DYREL!` and `ϵ = 1e-8`. The
last one, solved with `solve_VariationalDYREL!` and `ϵ = 1e-9`, has a curved surface, the free-surface
stabilization and two rock phases whose viscosities differ by a factor of 100:

| Setup | `Jacobi()` | `FSAI()` | `BPX()` | `FSAI()` / `BPX()` |
|:---|---:|---:|---:|---:|
| Stiff inclusion, off center | 12260 | 8780 | 3240 | 2.7 |
| Weak inclusion, off center | 6360 | 2920 | 1840 | 1.6 |
| Stiff horizontal layer | 5180 | 3560 | 1120 | 3.2 |
| Stiff inclusion, periodic along x and y | 13380 | 9960 | 3460 | 2.9 |
| Curved free surface | 1900 | 1560 | 1220 | 1.3 |

## What is proven

The bound $\lambda_{\max}(M A) \le 4$ in 2D is machine-checked in Lean, as
`Operator.eigenvalue_le_four` for Jacobi and `FSAIBound.eigenvalue_le_four` for FSAI, in
[`verification/`](https://github.com/PTsolvers/JustRelax.jl/tree/main/verification).
`FSAIPeriodic.eigenvalue_le_four` gives the same bound for FSAI on periodic grids. In 3D the bound
is 6, as `Operator3D.eigenvalue_le_six` for Jacobi and `FSAIBound3D.eigenvalue_le_six` for FSAI,
on bounded and periodic grids. The proof
leaves out the horizontal part of the free-surface stabilization, which makes $A$ nonsymmetric.
Convergence of the restarted iteration is not proven.

For `BPX()`, $\lambda_{\max}$ is an estimate, and tests rather than a proof show that it is large enough. The
Lean files prove several properties of the preconditioner. `BPX.multilevel_posDef` states that $M S^{-1}$ is
symmetric positive definite for positive diagonals and any interpolation.
`BPXTransfers.RVx_eq_transpose` and `BPXTransfers.RVy_eq_transpose` state, for uniform spacing, an even number of
cells and walls on both sides, that the restriction of each velocity component is the transpose of its interpolation.
`BPXPeriodic.Rcyc_eq_transpose` states the same for the wrapped tables of a periodic direction, on any grid
with at least two coarse cells, and `BPXPeriodic.kronecker_eq_transpose` carries it to both velocity components
for any mix of periodic and bounded directions. In 3D, `BPX3D.kronecker3_eq_transpose` does so for the three
velocity components.

See also [Using the APT method with auto tuned damping coefficients](@ref) for the solver
around the preconditioner, its tolerance and its other options.
