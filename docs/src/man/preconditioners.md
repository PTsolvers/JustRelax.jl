# Preconditioners

[`solve_DYREL!`](@ref JustRelax.JustRelax2D.solve_DYREL!) and
[`solve_VariationalDYREL!`](@ref JustRelax.JustRelax2D.solve_VariationalDYREL!) find the
velocity by iteration. A preconditioner lowers the number of iterations, and the converged
solution stays the same within the tolerance. [`Jacobi`](@ref JustRelax.Jacobi) is the default,
and [`FSAI`](@ref JustRelax.FSAI) is an alternative.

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

For `solve_VariationalDYREL!`, pass the `RockRatio` after `phase_ratios`, as described in
[Variational DYREL](@ref).

| | `Jacobi()` | `FSAI()` |
|:---|:---|:---|
| `solve_DYREL!` | 2D, 3D | 2D, 3D, without a free surface |
| `solve_VariationalDYREL!`, free surface included | 2D, 3D | 2D, 3D |
| Nonuniform grids | as the solver | as the solver |
| Periodic boundaries | as the solver | as the solver, at least 3 cells along a periodic direction |
| Several MPI ranks | yes | yes |

Unsupported combinations throw an `ArgumentError`. The iteration count of `FSAI()` does not depend
on the number of ranks, up to round-off.

## Which one to use

Keep `Jacobi()` for a free surface in `solve_DYREL!`. For other models, try `FSAI()`. On
32 × 32 cells and with the default penalty, the 2D solvers take these iterations:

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

Two cases call for `Jacobi()` in 2D as well:

- **Mirror-symmetric models with a stiff inclusion and `global_penalty = false`.** The SolVi
  setup with a centered inclusion 1000 times stiffer than its surroundings takes 3900
  iterations with `FSAI()` and 2200 with `Jacobi()`. `Jacobi()` preserves the symmetry and
  never excites the slow translation and rotation of the inclusion. The stencil of `FSAI()` has
  a preferred direction and excites them. With the inclusion off center, `FSAI()` took fewer
  iterations in every case measured.
- **An isolated cut cell.** In the variational solver, a single cell of rock that touches no
  other rock leaves $G$ undefined, and the solver stops with an error. Larger patches of rock
  surrounded by air are not detected. With either preconditioner, the solve does not converge
  if gravity acts on such a patch and the free-surface stabilization is off.

## What is proven

The bound $\lambda_{\max}(M A) \le 4$ in 2D is machine-checked in Lean, as
`Operator.eigenvalue_le_four` for Jacobi and `FSAIBound.eigenvalue_le_four` for FSAI, in
[`verification/`](https://github.com/PTsolvers/JustRelax.jl/tree/main/verification).
`FSAIPeriodic.eigenvalue_le_four` gives the same bound for FSAI on periodic grids. In 3D the bound
is 6, as `Operator3D.eigenvalue_le_six` for Jacobi and `FSAIBound3D.eigenvalue_le_six` for FSAI,
on bounded and periodic grids. The proof
leaves out the horizontal part of the free-surface stabilization, which makes $A$ nonsymmetric.
Convergence of the restarted iteration is not proven.

See also [Using the APT method with auto tuned damping coefficients](@ref) for the solver
around the preconditioner, its tolerance and its other options.
