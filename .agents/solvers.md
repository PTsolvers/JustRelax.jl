# Solvers

Companion to [`AGENTS.md`](../AGENTS.md). Covers the four solver families, what they
expect, and how their iteration loops are structured. Calling conventions are in
[`api.md`](api.md), field layout in [`grid.md`](grid.md), distributed behavior in
[`mpi.md`](mpi.md). Read [maths.md](maths.md) before changing equations,
constitutive behavior, solver coefficients, or convergence definitions; it maps
mathematical conventions and assumptions to source and verification cases.

All solvers are matrix-free accelerated pseudo-transient (APT) iterations: the steady
equations are augmented with pseudo-time derivatives and relaxed to a fixed point. They
mutate their state container in place and return a named tuple of iteration counts and
residual histories.

## Availability

| Solver | 2D | 3D | GPU 2D | GPU 3D |
|--------|----|----|--------|--------|
| `solve!` (Stokes) | ✓ | ✓ | ✓ | ✓ |
| `solve_VariationalStokes!` | ✓ | ✓ | ✓ | ✓ |
| `solve_DYREL!`, `solve_VariationalDYREL!` | ✓ | ✓ | ✓ | ✓ |
| `heatdiffusion_PT!` | ✓ | ✓ | ✓ | ✓ |

The 3D variational methods (`solve_VariationalStokes!`, `solve_VariationalDYREL!`)
require a uniform grid; 3D `solve_VariationalDYREL!` also rejects periodic boundaries.
Both variational solvers accept `surface_pressure` (prescribed load on the embedded
rock–air interface, `flow_bcs.free_surface = false`).

## `solve!` — standard Stokes

`src/stokes/Stokes2D.jl`, `src/stokes/Stokes3D.jl`.

```julia
solve!(stokes, pt_stokes, grid, flow_bcs, ρg, phase_ratios, rheology, args, dt, igg;
       kwargs = (; iterMax = 50e3, nout = 500, viscosity_cutoff = (-Inf, Inf)))
```

`kwargs` is a **required** keyword and must be a NamedTuple (see [`api.md`](api.md)).
Three argument forms dispatch on the sixth positional argument:

| Sixth argument | Problem |
|----------------|---------|
| `phase_ratios::JustPIC.PhaseRatios`, then `rheology`, `args` | multi-phase visco-elasto-plastic (the general form) |
| `rheology::MaterialParams`, then `args` | single-phase visco-elasto-plastic |
| `G`, `K` in 2D; `K`, `G` in 3D | linear visco-elastic, constant moduli |

`grid` may be replaced by the spacing `di` alone (an `NTuple` or NamedTuple); this routes
through `JustRelax.legacy_uniform_grid`, which rebuilds a uniform `Geometry` — under MPI it
reconstructs the *global* domain from `nx_g()`/`ny_g()`/`nz_g()`.

Keywords: `iterMax = 50e3`, `iterMin = 1e2`, `nout = 500`, `viscosity_cutoff = (-Inf, Inf)`,
`viscosity_relaxation = 1e-2`, `λ_relaxation = 1`, `strain_increment = false`,
`free_surface = false`, `b_width = (4, 4, 0)`, `verbose = true`. Defaults differ slightly
between the four forms — read the method you are calling.

One iteration, in order:

1. `compute_∇V!` — divergence of the velocity field.
2. pressure update — compressibility-penalized PT step (`src/stokes/PressureKernels.jl`).
3. strain rates, then the visco-elastic stress update with the Maxwell model and the
   Powell–Hestenes plastic multiplier `λ` (`src/stokes/StressKernels.jl`,
   `src/rheology/StressUpdate.jl`): the trial stress of each location's owned components,
   a halo exchange of its shear entries, then the return mapping on the trial tensor at
   centers and at vertices or edges (convention in [maths.md](maths.md#governing-balances-and-constitutive-state)).
4. viscosity update from `rheology` + `phase_ratios`, clamped by `viscosity_cutoff` and
   relaxed by `viscosity_relaxation`.
5. velocity update from the momentum residual, scaled by the local PT viscosity `ηdτ/ητ`
   (`src/stokes/VelocityKernels.jl`), then `flow_bcs!` and `update_halo!`.

`ητ` is the local-maxima-smoothed preconditioner built by `compute_maxloc!`; it is
halo-exchanged once before the loop and after each viscosity update. In 2D APT it also bounds
the vertex viscosity `ηv` at each cell's corners (valid corners only with a `RockRatio`), which
the stress update uses and which can exceed every neighboring center `η`.

Convergence is checked every `nout` iterations on

```
errs = (‖Rx‖ / √((nx_g()-2)*(ny_g()-1)), ‖Ry‖ / √((nx_g()-1)*(ny_g()-2)), ‖RP‖ / √(nx_g()*ny_g()))
err  = maximum(errs)
```

with `‖·‖` a global (`norm_mpi`) L2 norm. The loop stops when `err/err_it1 < ϵ_rel` or
`err < ϵ_abs`, both from `pt_stokes`, after at least `iterMin` iterations. Some methods
normalize instead by the pressure range and `grid.max_li`; the linear methods use a
`while iter < 2 || (...)` guard rather than `iterMin`.

## `solve_VariationalStokes!` — free surface via a rock-ratio mask

`src/variational_stokes/Stokes2D.jl`, `Stokes3D.jl`.

```julia
solve_VariationalStokes!(stokes, pt_stokes, grid, flow_bcs, ρg, phase_ratios, ϕ,
                         rheology, args, dt, igg;
                         air_phase = 1, viscosity_cutoff = (1e18, 1e24))
```

Accepts plain keywords or a bundled `kwargs = (; ...)`.

`ϕ::RockRatio` carries volume fractions on centers, vertices, and faces. Center fractions
weight pressure and normal stress, vertex fractions weight shear stress, and face fractions
weight the momentum rows; a row whose fraction vanishes is **eliminated**, not solved with
air properties. That is what lets a sticky-air free surface work without tracking the
surface explicitly. Refresh the mask each step with
`update_rock_ratio!(ϕ, phase_ratios, air_phase)`.

Extra keywords beyond `solve!`: `air_phase::Integer = 0` (phase excluded from material
averages; `0` disables), `strain_increment = false` (accumulate strain increments, for
large deformation), `λ_relaxation = 1`, `free_surface = false`.

Pressure convention: a cell whose center fraction is invalid has its pressure degree of
freedom eliminated, and `compute_variational_P!` sets `P[i,j] = RP[i,j] = 0` there. So
`stokes.P` is *not* a physical field outside the rock — mask it before plotting, comparing,
or integrating, and do not seed it with a lithostatic profile in the air.

## `solve_DYREL!` / `solve_VariationalDYREL!` — self-tuned dynamic relaxation

`src/DYREL/`, 2D and 3D (3D variational: uniform, nonperiodic grid).

```julia
dyrel = DYREL(backend, stokes, rheology, phase_ratios, di, dt)      # before the time loop
solve_DYREL!(stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, dt, igg;
             iterMax_PH = 1e3, total_iterMax = 50e3)
```

Note the argument order differs from `solve!`: `ρg` and `dyrel` come second and third, and
`grid` comes after `args`. The variational form inserts `ϕ::RockRatio` after
`phase_ratios`, and its `DYREL` state must be constructed with the same `ϕ`.

Instead of fixed PT damping, DYREL estimates the largest eigenvalue of the iteration
operator from Gershgorin bounds (`src/DYREL/Gershgorin.jl`, `Gershgorin_VS.jl`) and
recomputes per-node pseudo-time steps `dτVx/dτVy` and damping `βV`, `αV`, `cV` at every
inner residual check (`nout`). With a nonlinear viscosity, which changes every inner
iteration, the bound is also recomputed as soon as any viscosity has risen 1.5× above the
value it was computed from (`viscosity_outgrew_bound`); a stale bound makes the step too
large and the iteration diverges. This removes CFL/damping hand-tuning for strongly
heterogeneous or non-linear rheologies.

`DYREL(...; penalty)` selects the viscosity scale of the numerical penalty by dispatch
(`penalty_viscosity`): `GlobalPenalty()` the mean finite viscosity, `LocalPenalty()` the cell
viscosity, `BoundedPenalty()` (default) `min(A, max(30 η_loc, 10 H))` with `η_loc` over the cell and its 2D vertices
and `A`, `H` the arithmetic and harmonic means. `global_penalty = true/false` selects the first two.
Under MPI the means are reduced across ranks. Only `BoundedPenalty` leaves void cells out of them.

`DYREL(...; preconditioner)` selects the velocity iteration through the type of
`dyrel.preconditioner` (`src/preconditioner/`). `_solve_DYREL!` and `_solve_VariationalDYREL!`
pack their locals in `ctx` and call the hooks `setup!(pc, ctx)`, `inner_step!(pc, ctx, iter)` and
`check!(pc, ctx, σ_scale) -> errV`; the variational solver also calls
`start_pass!(pc, ctx)` before each velocity solve, because the free-surface stabilization follows
the density. `ctx.ϕ` is the `RockRatio` or `nothing` and selects the masked kernels by dispatch.
`Jacobi()` (default) is the per-node scheme above. Its smallest-eigenvalue estimate is weighted by
`D`, and on nonuniform grids by the control volumes too.

`FSAI()` runs the global-step iteration of `accelerated.jl` (`dτ² = 4CFL²/λmax`, `λmax = 4` in 2D, 6 in 3D,
momentum restarted when it opposes the residual or the residual norm doubles, rebuild once the viscosity changes by 1.1×); a preconditioner for it
implements `build!`, `update!`, `rebuild_factor` and `preconditioner_name`. Its state
arrays are shaped like the velocity, so that `update_halo!` applies to them. `state.R` holds the
residual times the control volume (the diagonal during a build), and the error norm uses the raw
residual in place of `D·R`. `inner_step!` writes the raw residual only on the iterations whose
momentum test or `check!` reads it, so it relies on `check!` coming every `ctx.nout` iterations.
`update!` applies `GᵀG` in one pass in 2D, and in two with `G S R` in `state.W` in 3D. In
the factor, prescribed, eliminated (void) and out-of-domain rows have an infinite diagonal, which
removes them and the couplings to them. A row of `G` holds a node and its west and south neighbors
in 2D (`fsai.jl`), and also its bottom neighbor in 3D (`fsai3D.jl`, included in the 3D modules only).
FSAI runs on one or several ranks ([`mpi.md`](mpi.md)); a free surface needs the variational solver.
On a periodic axis its pattern wraps: the first row takes the last one as its lower neighbor
(`prev_row`, `next_row`), which needs at least 3
cells along that axis; `periodic_rows` reads the periodic directions from the shape of the
momentum-row arrays. The constructor and `validate` reject the rest before the solver changes any
field. `λmax ≤ 4` is proven in 2D (`verification/JustRelax/FSAIBound.lean`, and
`FSAIPeriodic.lean` for periodic axes) and `λmax ≤ 6` in 3D (`FSAIBound3D.eigenvalue_le_six`), except
for the horizontal free-surface stabilization, and
convergence of the restarted momentum is not.

With any preconditioner, `lowest_error` stops both solvers with an error when the momentum error
at a check exceeds `RESIDUAL_GROWTH_LIMIT` times its smallest value in the same velocity solve. It
uses the reduced error of the check, so every rank stops at the same iteration.

`BPX()` runs the same iteration with `M = Jacobi + Σ P_ℓ C_ℓ P_ℓᵀ` (`src/preconditioner/bpx.jl`): linear
interpolation, its exact transpose as restriction, and rediscretized coarse diagonals that are at least
1.25 times the Galerkin diagonal, which keeps `λmax` below 9 in the tests, viscosity jumps included. Coarse rows between two void cells get no
correction, because the coarse coefficients miss the stiffness their interpolation reaches. All stencils are
products of 1D tables computed on the host, which hold walls, spacing and the merged last cell of odd
grids. `λmax` comes from ten Lanczos steps at each build (viscosity change 1.5×); `limit_step!` shrinks the
step until then. With a free surface, `add_surface_shift!` adds a bound of the eigenvalue shift by the horizontal
stabilization and errors where it exceeds `SURFACE_SHIFT_LIMIT` times the estimate. The 3D form (`bpx3D.jl`) stores no edge viscosity: the coarse diagonals take the harmonic mean of the four
cells around an edge, from cell arrays with two extra layers per side. Along a periodic axis
(one rank only) the tables wrap, the seam is the last face of every grid, and coarsening needs an even cell count. On several ranks each level is a
global grid of its own; the local tables are slices of the global ones, and `set_table!` errors when a stencil reads an
entry that neither the rank nor the exchange supplies. `restrict_residual!` exchanges once per level, and the
interpolation covers the halo. `coarse_sizes` sets the depth from the local size, so rank-count comparisons
need equal `nlevels`. Gathering the small levels on all ranks would remove their exchanges; it is not implemented.

The loop is two-level: an outer Powell–Hestenes loop on the pressure/plastic multiplier
(`iterMax_PH`, `λ_relaxation_PH`, `pressure_relaxation`) around an inner dynamic-relaxation
loop on velocity (`iterMax_DR`, `λ_relaxation_DR`, `rel_drop`), with `total_iterMax`
bounding the sum. `verbose_PH` and `verbose_DR` control the two progress streams
separately. `linear_viscosity = true` skips the non-linear viscosity update.
With `free_surface ≠ 0` each PH pass ends with a secant shift of the mean pressure
(`correct_pressure_mean!`), because the stabilization makes the constant pressure mode slow.
Each solve allocates the trial-stress scratch arrays once (`trial_buffers(stokes)`).

## `heatdiffusion_PT!` — pseudo-transient thermal diffusion

`src/thermal_diffusion/DiffusionPT_solver.jl`.

```julia
heatdiffusion_PT!(thermal, pt_thermal, thermal_bc, rheology, args, dt, grid;
                  kwargs = (; igg, phase = phase_ratios, iterMax = 10e3, nout = 1e2, verbose = true))
```

`kwargs` is required here too. Two argument forms: precomputed `K::AbstractArray`,
`ρCp::AbstractArray`, or `rheology` + `args` (a NamedTuple, typically `(; T, P)`) with
optional `phase`. Entries of `args` sized like the thermal cell centers are read directly;
larger entries are offset by one to skip their ghost nodes.

Solves `∂T/∂t = ∇·(K∇T)/ρCp + H`. Each iteration computes the damped fluxes `qT` scaled by
`θr_dτ`, then advances `T` with the flux divergence and the source term scaled by `dτ_ρ`,
applies `thermal_bcs!` and `update_halo!(thermal.T)`. Convergence is
`norm_mpi(thermal.ResT) / √(prod(global grid size)) < pt_thermal.ϵ`.

Passing `stokes` refreshes `thermal.adiabatic` before the loop; passing `phase` recomputes
the PT coefficients from the local phase ratios each iteration. Shear heating comes from
`compute_shear_heating!` (`src/thermal_diffusion/ShearHeating.jl`).

## Editing a solver

- Kernels go in `src/common.jl` or a file it includes; the 2D and 3D kernel files are
  strictly separated and must not cross-include.
- A change to shared iteration structure affects every CPU/GPU dimension module
  that includes it. Inspect the six module headers rather than assuming symmetry;
  see [backends.md](backends.md).
- Solvers assume `stokes`, `thermal`, `ρg`, and `phase_ratios` are all on the same backend.
  Mixing raises a `MethodError` at the trait dispatch, which is the intended behavior.
- Convergence-affecting changes need a miniapp or benchmark run, not just unit tests; see
  `miniapps/benchmarks/`.
