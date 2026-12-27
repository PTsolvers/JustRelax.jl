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

The `penalty` keyword of the constructor selects the numerical penalty; see [Selecting the penalty](@ref).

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

## Selecting the penalty

The solver couples pressure and velocity through a penalty $\gamma_\mathrm{eff}$, the harmonic combination of
$K\,\Delta t$ and the numerical penalty $\gamma_\mathrm{num} = \gamma_\mathrm{fact}\,\eta_\gamma$. The `penalty`
keyword of the constructor selects the viscosity $\eta_\gamma$. It changes the number of iterations, and the converged
solution stays the same within the tolerance:

```julia
dyrel = DYREL(backend, stokes, rheology, phase_ratios, di, dt; penalty = GlobalPenalty())
```

| `penalty` | $\eta_\gamma$ of a cell | When to use |
|---|---|---|
| `GlobalPenalty()` | $A$ | a sharp viscosity jump encloses a region, such as a stiff or weak inclusion |
| `LocalPenalty()` | $\eta$ | the viscosity varies smoothly or is nonlinear, or a jump crosses the whole domain |
| `BoundedPenalty()` (default) | $\min(A, \max(30\,\eta_\mathrm{loc}, 10\,H))$ | all other models, in particular when the better of the two is unknown |

$A$ and $H$ are the arithmetic and harmonic means of the finite cell viscosities of the domain, on all MPI ranks.
$\eta_\mathrm{loc}$ is the largest viscosity of the cell and its four vertices in 2D, and the cell viscosity in 3D. A cell of
infinite viscosity uses $A$ in every mode. The choice makes no difference where $K\,\Delta t \ll \gamma_\mathrm{num}$.

- `GlobalPenalty()` uses one viscosity for the whole domain, the mean $A$, so the penalty is uniform. It converges
  slowly when a viscosity jump crosses the domain.
- `LocalPenalty()` uses the viscosity of each cell, so the penalty jumps with the viscosity at an interface. It converges
  slowly when a jump encloses a region, such as an inclusion.
- `BoundedPenalty()` uses 30 times the local viscosity, limited from below by $10\,H$ and from above by $A$. A cell with
  $\eta_\mathrm{loc} \geq A/30$ has the penalty of the global mode, and weaker cells have a smaller one that does not
  fall below $10\,H$.

A mismatched mode can be expensive: with a 1000 times weaker inclusion on 32 × 32 cells and `Jacobi()`, the global,
local and bounded modes take 3620, 30540 and 2320 iterations. With a viscosity jump of 1000 across the domain they take
3560, 800 and 1420, so `BoundedPenalty()` is not always the fastest.

The factors 30 and 10 are tuned on 2D CPU models. `BoundedPenalty()` accepts refined grids and periodic boundaries, but
its iteration counts are not validated there. $A$ and $H$ count every cell once, whatever its size, so refining a region
gives its viscosity more weight.

The modes apply to standard and variational DYREL. In the variational solver, the rock-fraction correction applies to
the penalty in every mode, and `BoundedPenalty()` leaves the void out of $\eta_\mathrm{loc}$, $A$ and $H$.
`global_penalty = true` and `global_penalty = false` select `GlobalPenalty()` and `LocalPenalty()`.

## Selecting the preconditioner

The `preconditioner` keyword of the `DYREL` constructor selects how the velocity
iteration is preconditioned. `Jacobi()` is the default and works with every DYREL solver, grid
and boundary condition. `FSAI()` usually takes fewer iterations in 2D:

```julia
dyrel = DYREL(backend, stokes, rheology, phase_ratios, di, dt; preconditioner = FSAI())
```

[Preconditioners](@ref) explains `Jacobi()`, `FSAI()` and `BPX()`, when to use which, and what each supports.
`BPX()` adds corrections from coarser grids, which removes slow long-wavelength errors. It supports the
same problems as `FSAI()`, in 2D and 3D, except periodic boundaries on several MPI ranks. On several ranks it
also needs suitable local grid sizes. With the free-surface stabilization, `BPX()` stops with an error if the time step is too large.

With any preconditioner, the solver stops with an error if the momentum error exceeds 1000
times its smallest value in the same velocity solve. Then use a smaller `CFL`, a smaller time
step if the free-surface stabilization is on, or another preconditioner.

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

The free-surface stabilization resists a uniform uplift of the surface, so the
constant pressure mode relaxes slowly in the Powell--Hestenes loop. With
`free_surface` nonzero, both DYREL solvers therefore correct the mean pressure
after each pass with a secant step on the mean continuity residual, taken only
when the constant mode carries most of the residual.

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
