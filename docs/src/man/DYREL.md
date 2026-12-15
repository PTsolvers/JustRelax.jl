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

### Adjoint backends

Gradients come from the adjoint of the 2D variational solver, `solve_VariationalDYREL!`;
`solve_DYREL!` has no adjoint. For a problem without air, give it a `RockRatio` filled with
ones. The adjoint uses the same backend as the forward solve.
Load `CUDA` or `AMDGPU` before `JustRelax`, then allocate both the forward and adjoint
states on that backend:

```julia
stokes = StokesArrays(backend, ni, flow_bcs)
stokes_ad = AdjointStokesArrays(backend, ni, flow_bcs)
gradients = material_controls(backend, ni, (:ρ0,); nphases = length(rheology))
```

Here `backend` is `CPUBackend`, `CUDABackend`, or `AMDGPUBackend`. Pass `stokes_ad`
as the second argument of `solve_VariationalDYREL!` with `adjoint = true` and an `observation`.
Weighted observations must store their weights on the same backend as the solver arrays.

Each entry of `gradients` holds `center`, the discrete derivative of the objective with
respect to every cell's parameter value, and `per_area`, the same derivative divided by the
cell area. `center` scales with the cell size, so on a non-uniform grid it is largest where
the cells are largest; plot or compare `per_area` instead.
The adjoint kernels differentiate pointwise operations with Enzyme on the selected backend.

### Cost of the adjoint solve

`solve_VariationalDYREL!` returns, among its fields, the forward iterations `iter` and the
forward's starting and final errors `err0` and `err`. With `adjoint = true`, its `adjoint`
field holds

```julia
(; stokes_ad, sweeps, time, time_sensitivities, err0, err, ϵ, converged)
```

`sweeps` counts applications of the adjoint operator, `time` is the wall time of the adjoint
solve, and `time_sensitivities` that of the sensitivity pass that follows it. Two ratios
compare the adjoint with the forward:

- the sweep ratio `adjoint.sweeps / iter`;
- the efficiency `(t_fwd + adjoint.time) / t_fwd`, as defined by Ghelichkhan et al. (2024). It
  is 2 when the adjoint costs as much as the forward solve, and the sensitivity pass is not
  part of it. The forward time `t_fwd` comes from a `SolverTimer` passed as `timer`: its
  record of the call, minus `adjoint.time` and `adjoint.time_sensitivities`.

`miniapps/Adjoint2D/benchmark/AdjointEfficiency2D.jl` prints both, per time step, for the
in-repository adjoint benchmarks.

### Krylov inner solver for the adjoint

The adjoint is a linear system, so its velocity solve does not need dynamic relaxation. By
default each pressure pass of the adjoint solves its velocity system with BiCGStab,
preconditioned by the diagonal of the adjoint operator. That diagonal is probed once per solve:
about 50 reverse sweeps apply the operator to unit vectors five rows apart, which do not share a
stencil. It differs from the forward DYREL diagonal, a Gershgorin bound on the secant viscosity,
where the adjoint's consistent tangent is softer, as in yielded cells; on an Andes subduction
state it saved 17 % of the adjoint sweeps. `adjoint_kwargs = (; diagonal = :gershgorin)` uses
the forward diagonal instead. Damped dynamic relaxation remains available, with the forward
diagonal:

```julia
adjoint_kwargs = (; inner_solver = :dr)
```

BiCGStab needs no damping or eigenvalue estimates and does not require a symmetric Jacobian,
so it also suits nonlinear viscosity and non-associated plasticity, where the relaxation can
need many more iterations than the forward solve. The pressure passes, the stopping criterion
and the sensitivities are unchanged. `iterMax_DR` and `total_iterMax` count reverse sweeps,
two per BiCGStab iteration. The adjoint inner tolerance `rel_drop` defaults to `0.1`,
whatever the forward solve uses.

A few very slow modes can cost BiCGStab most of its sweeps, for example the rigid motions of a
stiff body that a weak layer separates from its surroundings. Such modes dominate what an
inexact velocity solve leaves behind, so the solver can recycle its own work to remove them:

```julia
adjoint_kwargs = (; outer_solver = :ph, deflation = 16)  # deflation needs the PH loop
```

keeps the solution increments of the last 16 pressure passes and deflates them from the
BiCGStab iteration. This needs no extra reverse sweeps, but each sweep then costs 16 more dot
products and vector updates, and the vectors use the memory of 32 velocity fields. The
default is `deflation = 0`.

### Local penalty for the adjoint

The adjoint uses its own numerical penalty, set through `adjoint_kwargs`:

```julia
adjoint_kwargs = (; penalty_scaling = :local)   # the default: penalty_factor = 20.0 with FGMRES
adjoint_kwargs = (; penalty_scaling = :global)  # the forward penalty
# Include this keyword in solve_VariationalDYREL!(...; adjoint = true, ...).
```

With the default `:local`, the numerical scale is `penalty_factor * η` at each cell, where
`η` is the converged forward viscosity. The factor defaults to `20.0` with the default
`outer_solver = :fgmres` and to `320.0` with `outer_solver = :ph`. It must be finite
and positive and can only be specified with `:local`. `penalty_scaling = :global` inherits
the converged forward penalty unchanged.

For incompressible full-rock cells the effective penalty is `penalty_factor * η / 2`.
For finite bulk viscosity it retains the forward solver's harmonic combination with `Kb * dt`;
the variational solver also retains the rock-fraction weighting and eliminated cells.
The adjoint rebuilds its diagonal preconditioner, eigenvalue bounds and pseudo-time steps,
including free-surface stabilization and the nonlinear constitutive tangent correction.
The physical viscosity, bulk viscosity and forward DYREL state are unchanged.

With the Powell–Hestenes loop the penalty also sets the pressure step, so a small factor
(about 20) is fastest in connected weak zones with large viscosity contrasts, while a pressure
objective inside an enclosed weak region favors a large factor or the global penalty. FGMRES
scales the pressure step by the cellwise Schur complement instead, and the default factor
converged in every tested case (Andes subduction, Dora Maira collision, plastic shear); a
factor of 1 was cheaper on Andes but stalled with plasticity.
The penalty stays fixed during each adjoint solve.

Each FGMRES step is preconditioned by one pressure pass of `precond_sweeps` inner sweeps
(default `300`). On large grids such a pass is too short to carry a correction across the
domain and the restarted iteration stalls, so a restart cycle (`restart = 30` steps) that does not halve the
error doubles the pass length, up to `16 * precond_sweeps`. Solves that converge at the
initial length are unaffected.
## Reference

Duretz, T., de Montserrat, A., Sevilla, R., Räss, L., Utkin, I., and Spang, A.
(2026). Automatic tuning of iterative pseudo-transient solvers for modeling
the deformation of heterogeneous media. *Geoscientific Model Development*, 19,
5343–5362. [https://doi.org/10.5194/gmd-19-5343-2026](https://doi.org/10.5194/gmd-19-5343-2026).
