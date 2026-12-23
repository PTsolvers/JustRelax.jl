# Using the APT method with auto tuned damping coefficients

> [!WARNING]
> This solver is experimental. Standard and variational DYREL support 2D and 3D.
> The 3D variational path requires a uniform, nonperiodic grid. See also
> [variational Stokes](./variational_stokes.md).

Instead of using the Accelerated Pseudo-Transient method, where the damping
coefficients are constant throughout the PT iterations (as in [Räss et al.,
2022](https://doi.org/10.5194/gmd-15-5757-2022)), we can use a self-tuning
version of APT based on [Duretz et al. (2026)](https://doi.org/10.5194/gmd-19-5343-2026),
published in *Geoscientific Model Development*.

## Usage

To use this solver, only two changes are needed with respect to the scripts using the APT solver described in previous examples:

1. The `PTStokesCoeffs` object containing the arrays needed for the standard APT solver is not needed anymore, and needs to be replaced by the `DYREL` object that contains all the new arrays that are needed for the self-tuned APT method. This means we need to change this line
```julia
pt_stokes = PTStokesCoeffs(li, di; ϵ_abs = 1.0e-6, ϵ_rel = 1.0e-6, CFL = 0.95 / √2)
```
by this one
```julia
dyrel = DYREL(backend, stokes, rheology, phase_ratios, di, dt; ϵ=1e-6)
```

The tolerance `ϵ` applies to dimensionless errors, so it means the same in every model and set of units. The momentum and continuity residuals are

```math
R_i = \frac{\partial \tau_{ij}}{\partial x_j} - \frac{\partial (P + \Delta P_\psi)}{\partial x_i} - \rho g_i,
\qquad
R_P = -\nabla \cdot \boldsymbol{v} - \frac{P - P^{0}}{K\,\Delta t} + \frac{Q}{\Delta t},
```

where $\Delta P_\psi$ is the pressure correction of plastic dilation, $K$ the bulk modulus, $P^{0}$ the pressure of the previous time step and $Q$ a volumetric source. Let $\lVert \cdot \rVert$ denote the root-mean-square value over the entries that the solve updates: each MPI overlap entry counts on one rank only, the momentum norm leaves out prescribed velocities, and the continuity norm leaves out the top row of cells when the free-surface closure is active. With $L$ the largest domain length, the momentum, continuity and viscosity errors are

```math
e_{v_i} = \frac{L\,\lVert R_i \rVert}{\sigma},
\qquad
e_P = \frac{L\,\lVert R_P \rVert}{V},
\qquad
e_\eta = \frac{1}{\nu}\,\Bigl\lVert \log\frac{\eta^{k}}{\eta^{k-1}} \Bigr\rVert,
```

where $\nu$ is `viscosity_relaxation` and $\eta^{k}$ the viscosity after the update of Powell--Hestenes pass $k$. The viscosity error is the larger of the values at cell centers and at vertices, and it is zero for a linear rheology. The stress and velocity scales are

```math
\sigma = \max\!\Bigl(\max \tau_{II},\ \min\!\Bigl(1, \frac{10\,\varepsilon_m}{\epsilon}\frac{L}{\Delta x_{\min}}\Bigr)\sigma_{\mathrm{ref}}\Bigr),
\qquad
V = \max\!\Bigl(\max_i \hat v_i,\ \min\!\Bigl(1, \frac{10\,\varepsilon_m}{\epsilon}\Bigr)\frac{\sigma_{\mathrm{ref}} L}{\eta_{\max}}\Bigr),
```

where $\varepsilon_m$ is the machine epsilon, $\Delta x_{\min}$ the smallest grid spacing, $\eta_{\max}$ the largest cell viscosity, and $\hat v_i = \max(v_i^{\max} - v_i^{\min}, |v_i^{\max}|, |v_i^{\min}|)$ the magnitude of velocity component $i$, so a uniform translation has a nonzero scale. The deviatoric stress, rather than the pressure, sets $\sigma$, because the pressure span under gravity is lithostatic and would loosen `ϵ` by the ratio of the two. The floor reference $\sigma_{\mathrm{ref}}$ is the largest $\tau_{II}$ or pressure span $P^{\max} - P^{\min}$ that the solve has met so far, so a field at rest, or one that decays to rest, has finite errors. A scale that is still zero is replaced by 1. A solve converges after at least one pressure update, once

```math
\max\bigl(e_{v_1}, \dots, e_{v_d},\ e_P,\ e_\eta\bigr) < \epsilon .
```

The `global_penalty` constructor keyword selects how DYREL scales its numerical
pressure penalty. It defaults to `true`, using mean finite viscosity across the
domain (and MPI ranks when MPI is initialized). Set `global_penalty = false` to
scale the penalty with local viscosity:

```julia
dyrel = DYREL(backend, stokes, rheology, phase_ratios, di, dt; global_penalty = false)
```

This switch applies to standard and variational DYREL. In the variational solver,
the rock-fraction correction remains applied to the penalty in both modes.

> [!NOTE]
> Note that the `DYREL` arrays need the effective viscosity of the model, so
> `DYREL` must be instantiated *after* an effective-viscosity guess is available.

2. The last change requires changing the solver function call to the following:
```julia
solve_DYREL!(
    stokes,
    ρg,
    dyrel,
    flow_bcs,
    phase_ratios,
    rheology,
    args,
    di,
    dt,
    igg;
    kwargs = (;
        iterMax              = 50.0e3,
        nout                 = 10,
        rel_drop             = 0.1,
        λ_relaxation_PH      = 1,
        λ_relaxation_DR      = 1,
        verbose_PH           = false,
        verbose_DR           = false,
        viscosity_relaxation = 1,
        linear_viscosity     = true,
        viscosity_cutoff     = (-Inf, Inf),
        free_surface         = false,
    )
);
```
where the solver keyword arguments are:
- `iterMax` $\rightarrow$ maximum number of total iterations.
- `nout` $\rightarrow$ damping coefficients are re-computed every `nout` iterations.
- `rel_drop` $\rightarrow$ the tolerance of each inner dynamic relaxation loop is `max(rel_drop · errV, ϵ)`, where `errV` is the momentum error at the start of the Powell--Hestenes iteration.
- `λ_relaxation_PH` $\rightarrow$ relaxation coefficient for the plastic multiplier ($\cdot\lambda$) during the inner Powell-Hesteness loop. `λ_relaxation_PH=1` means no relaxation.
- `λ_relaxation_DR` $\rightarrow$ relaxation coefficient for the plastic multiplier ($\cdot\lambda$) during the inner Dynamic Relaxation loop. `λ_relaxation_DR=1` means no relaxation.
- `verbose_PH` $\rightarrow$ print solver metrics during the inner Powell--Hestenes loop.
- `verbose_DR` $\rightarrow$ print solver metrics during the inner Dynamic Relaxation loop.
- `viscosity_relaxation` $\rightarrow$ relaxation coefficient $\nu$ for the viscosity, applied in log space: $\eta \leftarrow \eta_{old}^{1-\nu}\,\eta_{new}^{\nu}$, so stiffening and weakening by the same factor relax equally fast. `viscosity_relaxation=1` means no relaxation.
- `linear_viscosity` $\rightarrow$ if the rheology is linear (viscosity will not be updated during the solver iterations).
- `viscosity_cutoff` $\rightarrow$ viscosity is clamped so that `viscosity_cutoff[1]` $\leq \eta \leq$ `viscosity_cutoff[2]`.
- `free_surface` $\rightarrow$ include the [free-surface stabilization](@ref "Free-surface stabilization") in the momentum residual, the vertical diagonal preconditioner `Dy` and its Gershgorin row bound. The default is `false`.
- `anderson_PH` $\rightarrow$ depth $m$ of the Anderson acceleration of the Powell--Hestenes pressure update. The default `0` takes the plain update.

## Preconditioners

The `preconditioner` keyword of the `DYREL` constructor selects how the velocity
iteration is preconditioned:

```julia
dyrel = DYREL(backend, stokes, rheology, phase_ratios, di, dt; preconditioner = FSAI())
```

- `Jacobi()`, the default, scales each momentum row by its diagonal. Each velocity
  node has its own pseudo-time step and damping. It works with every DYREL solver,
  grid and boundary condition.
- `FSAI()` uses a factorized sparse approximate inverse, which couples each velocity
  node to its neighbors of the same component. One pseudo-time step,
  $\Delta\tau^2 = 4\,\mathrm{CFL}^2/\lambda_{\max}$ with $\lambda_{\max} = 4$, applies to all
  nodes, and the momentum restarts whenever it points against the residual. The
  factor is rebuilt once the viscosity changes by more than 10 %.

On the SolCx, SolVi and shear-band tests at 32 × 32 cells, `FSAI()` takes 13--28 %
fewer iterations than `Jacobi()` and converges to the same solution. With the local
penalty (`global_penalty = false`) it can take several times more iterations than `Jacobi()`
on a mirror-symmetric model with a stiff inclusion, such as a centered inclusion in pure
shear with a viscosity contrast of 1000 or more: `Jacobi()` preserves the symmetry and never excites the
slow translation and rotation of the inclusion, while the factor has a preferred direction
and does. It stores ten more face arrays and two viscosity copies.

| | `Jacobi()` | `FSAI()` |
|---|---|---|
| `solve_DYREL!` | 2D, 3D | 2D, without a free surface |
| `solve_VariationalDYREL!`, free surface included | 2D, 3D | 2D |
| Nonuniform grids | as the solver | yes |
| Periodic boundaries | as the solver | no |
| Several MPI ranks | yes | yes, one more halo exchange per iteration |

Unsupported combinations throw an `ArgumentError`. With `FSAI()` the iteration count does
not depend on the number of ranks, up to round-off.

The bound $\lambda_{\max} = 4$ is proven for the supported 2D cases, with one exception: the
horizontal part of the free-surface stabilization, which makes the operator nonsymmetric.
Convergence with restarted momentum is not proven. The solver stops with an error if the
factor does not exist because a single cut cell has no connection to the rest of the rock;
use `Jacobi()` in that case.
Larger patches of rock surrounded by air are not detected. With either preconditioner, the
solve does not converge if gravity acts on such a patch and the stabilization is off.

With either preconditioner, the solver stops with an error if the momentum error exceeds 1000
times its smallest value in the same velocity solve. Then use a smaller `CFL`, a smaller time
step if the free-surface stabilization is on, or the other preconditioner.

## Anderson acceleration of the Powell--Hestenes loop

The Powell--Hestenes loop updates the pressure as a fixed-point iteration,
$P_{k+1} = P_k + f_k$ with $f_k = \omega\,\gamma_\mathrm{eff}\,R_P(P_k)$, where
$\omega$ is `pressure_relaxation`. With a pressure-dependent yield function
(Drucker--Prager with $\phi > 0$) the plastic return reads the pressure that this
loop updates once per pass, and the loop converges only linearly: plastic time
steps can need tens of passes where elastic ones need a few.

`anderson_PH = m` replaces the plain step by type-II Anderson acceleration
([Walker & Ni, 2011](https://doi.org/10.1137/10078356X)) over the last $m$
passes. With the differences $\Delta X = [P_j - P_{j-1}]$ and
$\Delta F = [f_j - f_{j-1}]$,

```math
\theta = \arg\min_\theta \lVert f_k - \Delta F\,\theta \rVert_2,
\qquad
P_{k+1} = P_k + f_k - (\Delta X + \Delta F)\,\theta .
```

The step vanishes with $R_P$, so the converged solution is the one of the plain
update; only the path to it changes. The history restarts at every solver call
and whenever the Powell--Hestenes error grows from one pass to the next, so the
pass after such a growth takes the plain step. In `solve_VariationalDYREL!` the
acceleration mixes the whole pressure update of a pass, including the
volumetric-mode relaxation, and its inner products run over the active pressure
cells only.

The tensile cap of `DruckerPragerCap` opens cells, and that volume change must
relieve the pressure within a pass. Its return mapping in the velocity solve
therefore reads the pressure after the pending update,
$P_k + \gamma_\mathrm{eff}\,R_P$, so the opening does not take many passes to
develop. The converged solution is the same, because $R_P$ vanishes there. Laws
without a cap read $P_k$.

The acceleration pays off for plastic models: `anderson_PH = 3` is a good
starting point, and the plastic DYREL miniapps use it. For viscous or elastic
models the plain update already converges in a few passes, so keep the default.
Each level of depth stores two extra pressure-sized arrays.

```julia
solve_DYREL!(
    stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, dt, igg;
    anderson_PH = 3,
)
```

![Error against iteration count for one plastic time step of the shear-band benchmark: the accelerated pseudo-transient solver decays steadily and reaches the tolerance after about 1500 iterations, DYREL after about 1300 with a sawtooth from its Powell–Hestenes pressure updates, and DYREL with Anderson acceleration after about 900](../assets/residual_convergence.svg)

*Error history of one plastic time step of the 32 × 32 shear-band benchmark, each solver measured by its own convergence criterion against the tolerance 10⁻⁶ (dashed).*

## Variational DYREL

Free surfaces represented by a `RockRatio` use the dedicated 2D/3D entry point
`solve_VariationalDYREL!`. It combines DYREL's Powell--Hestenes and dynamic
relaxation iteration with the volume-weighted operator of Larionov, Batty, and
Bridson (2017): center fractions weight pressure and normal stress, vertex
fractions weight shear stress, and face fractions weight momentum rows.

```julia
ϕ = RockRatio(backend, ni)
update_rock_ratio!(ϕ, phase_ratios, air_phase)
dyrel = DYREL(backend, stokes, rheology, phase_ratios, ϕ, grid.di, dt; ϵ = 1.0e-6)

solve_VariationalDYREL!(
    stokes, ρg, dyrel, flow_bcs, phase_ratios, ϕ,
    rheology, args, grid, dt, igg;
    air_phase = air_phase,
    linear_viscosity = true,
    free_surface = true,
    pressure_relaxation = 0.5,
    verbose_PH = false,
    verbose_DR = false,
)
```

The constructor and solver must receive the same `RockRatio`. Zero-volume
pressure and velocity rows are eliminated, positive sliver faces use a bounded
face mass, and changing the mask between calls resets the dynamic-relaxation
history. `air_phase` excludes the air phase from material averages, while
`pressure_relaxation` damps the Powell--Hestenes pressure update; its default is
`1`. The solver accepts either a `Geometry{2}`, a `Geometry{3}`, or a legacy uniform-spacing tuple,
and takes its options either as the plain keywords above or bundled as a single
`kwargs = (; ...)` NamedTuple.
The 3D variational path requires a uniform, nonperiodic grid. Its shear stresses
live on `yz`, `xz`, and `xy` edges. The Gershgorin diagonal and row bound use
the Maxwell viscosity `η / (1 + η / (G * dt))` at cell centers and each shear
edge, with the phase ratios and harmonic creep-viscosity averages used by the
stress update. Bulk elasticity enters through `ηb = Kb * dt` and `γ_eff`.

Standard `solve_DYREL!` remains available for unweighted problems.

`solve_VariationalDYREL!` also accepts `surface_pressure = Pload`, either a real
scalar or a cell-centered real field on the same backend as `stokes.P`.
Positive pressure compresses the embedded rock–air interface. Both the outer
PH residual and the inner DR update include the same prescribed load. It is
independent of the `free_surface` stabilization keyword and requires
`flow_bcs.free_surface = false`. See
[Prescribed surface pressure](./variational_stokes.md#Prescribed-surface-pressure)
for the mask operator, prescribed-field extension, and update lifecycle.

A velocity row whose preconditioner diagonal comes out zero is decoupled from
its neighbours and is preconditioned with the identity. A diagonal that comes
out negative or non-finite is not: it means the free-surface term is large
enough to invert the row, or that a degenerate phase sample produced a
non-finite viscosity, and it is propagated as `NaN` so the solve reports a
failure rather than continuing with an arbitrary substitute. Reaching it with
`free_surface = true` indicates the timestep is too large for the density
contrast at the surface.

See [variational Stokes](./variational_stokes.md) for marker-chain ordering,
mask construction, and the mathematical reference.

## Examples

Examples of a set of miniapps using this solver can be found in [this folder](https://github.com/PTsolvers/JustRelax.jl/tree/main/miniapps/DYREL2D).

## Reference

Duretz, T., de Montserrat, A., Sevilla, R., Räss, L., Utkin, I., and Spang, A.
(2026). Automatic tuning of iterative pseudo-transient solvers for modeling
the deformation of heterogeneous media. *Geoscientific Model Development*, 19,
5343–5362. [https://doi.org/10.5194/gmd-19-5343-2026](https://doi.org/10.5194/gmd-19-5343-2026).
