# Miniapps and numerical benchmarks

Read before creating, modifying, or running a model. Sources:
[`miniapps/README.md`](../miniapps/README.md),
[`miniapps/Project.toml`](../miniapps/Project.toml), and
[`docs/make.jl`](../docs/make.jl). Example paths below are relative to `miniapps/`.

Miniapps are runnable models and benchmarks, and the source of the documentation's examples. Running and validating them: [justrelax-miniapps-and-benchmarks](skills/justrelax-miniapps-and-benchmarks/SKILL.md); writing a new one: [justrelax-new-miniapp](skills/justrelax-new-miniapp/SKILL.md).

- New or modified numerical setups should select CPU, CUDA, or AMDGPU through
  `ENV["JULIA_JUSTRELAX_BACKEND"]` where the solver supports them. Existing
  scripts also use constants or flags; inspect their headers before running. Keep allocation, initialization, solver calls, diagnostics, and output compatible with the selected backend. Use kernels/broadcasts for device data and explicit host copies for plotting and I/O; never rely on scalar indexing or `@allowscalar`.
- All miniapps share the environment `miniapps/Project.toml`: `julia --project=miniapps --startup-file=no <script>`. Its `[sources]` entry is `JustRelax = {path = ".."}`. Verify the resolved
  package path before relying on a local change. On Julia versions that do not
  honor `[sources]`, use `Pkg.develop(path=".")` from the repository root in the
  miniapps environment. Review resulting environment edits and remove only
  setup edits you caused; preserve pre-existing changes.
- Follow the closest existing script: `backend` / `backend_JP` constants with the alternatives shown, `@init_parallel_stencil` for that backend, a `main(igg; nx, ny, …)` function, then `nx`/`ny` and the `IGG(init_global_grid(nx, ny, 1; init_MPI = true)...)` guard at the bottom. Keep the default resolution small enough for a smoke test.
- Figures, VTK and checkpoints go to a script-created directory (`figdir`, `figs*`). Never commit output.
- Import what the script uses. `using JustRelax, JustRelax.JustRelax2D` (or `3D`) already brings in ImplicitGlobalGrid and JustPIC names.
- When a public signature, keyword or solver changes, update every affected miniapp (PR checklist): `rg -l <name> miniapps/`.
- Do not hard-code machine-specific paths.

## Representative starting points

These are source-inspected examples, not a list of scripts verified to run in the
current environment. Read the actual header, included files, and bottom driver;
existing examples can retain legacy calls or require unavailable resources.

| Purpose | Starting source | What to inspect before running |
|---|---|---|
| Pure conduction | [diffusion2D.jl](../miniapps/benchmarks/thermal_diffusion/diffusion/diffusion2D.jl) | `isCUDA`, final `diffusion_2D()` call, internal `ttot/dt` controls; no plot dependency in this script |
| Analytic Stokes comparison | [SolCx.jl](../miniapps/benchmarks/stokes2D/solcx/SolCx.jl) | Included implementation, not a standalone initialized driver; analytic reference, normalization and material contrast |
| Elastic memory | [Elastic_BuildUp.jl](../miniapps/benchmarks/stokes2D/elastic_buildup/Elastic_BuildUp.jl) | Included implementation; physical time step, old stress state, constitutive parameters, plotting dependencies |
| DYREL plastic shear | [ShearBand2D_DYREL.jl](../miniapps/DYREL2D/shear_band/ShearBand2D_DYREL.jl) | Bottom driver overrides `main` resolution; physical loop is internal; figures are written during the loop |
| Particles and thermal coupling | [Layered_convection2D.jl](../miniapps/convection/Particles2D/Layered_convection2D.jl) | Rheology include, particle fields, physical-time stopping condition, plotting/checkpoint cadence |
| Variational free surface | [RayleighTaylor2D_VariationalStokes.jl](../miniapps/benchmarks/stokes2D/free_surface_stabilization/RayleighTaylor2D_VariationalStokes.jl) | Geometry/mask updates, material fractions, free-surface/load options, and output |

For 3D, MPI, or other physics use [the miniapp index](../miniapps/README.md) and
the closest family, then confirm the current solver restrictions in
[solvers.md](solvers.md). A file suffix or example location is not proof of device,
restart, or multi-rank support.
The SolCx and elastic implementations rely on the environment established by
[RunStokesBench2D.jl](../miniapps/benchmarks/stokes2D/RunStokesBench2D.jl). Inspect
its `benchmark`, `runtype`, and resolution controls; running an implementation
file alone is not equivalent to selecting its case in the initialized driver.

## Bounded runs and dependencies

- Check the entry call as well as function defaults: `nx`, `ny`, `nz`, time-loop
  count or physical end time, `dt`, inner/outer iteration budgets, and output
  cadence. For example, the DYREL shear-band driver supplies `128 × 256` even
  though `main` defaults to `64 × 64`. Reducing grid size alone does not bound a
  simulation that stops by physical time or emits every-step figures.
- Use explicit parameters or an existing smoke mode when available. Legacy scripts
  often execute at top-level on `include`; do not include one merely to discover
  its functions and then accidentally execute its production driver. For a new
  model expose the resolution, step/end-time limit, output switches, and output
  directory through the entry function. Do not invent CLI flags the script lacks.
- If a temporary smoke adaptation is needed, preserve the original setup and local
  includes, record the exact changes, and keep incidental run edits out of the final
  patch. Do not strip out physical coupling just to obtain a successful exit.
- Inspect `Pkg.activate`, working-directory assumptions, `@__DIR__` includes, input
  datasets, and graphics imports before execution. Some examples activate
  `miniapps` using a relative path, so launch from the repository root.
- Plotting can be unconditional even when VTK is disabled. A headless run needs a
  supported plotting path or explicit plot switch; do not assume `do_vtk=false`
  suppresses figures. Keep diagnostics valid when plots are off. Resource or input
  failures are not automatically solver regressions.
- Use a distinct output directory; inspect whether checkpoint paths are replaced
  on each save. Report actual bounded work completed, not an intended run length.

## Coupling and state ownership

There is no universal ordering for every miniapp. Before moving a step, map the
selected model's dependencies and identify which routine advances each state:

| State/dependency | Questions to resolve in the selected model |
|---|---|
| Physical history | Who saves/restores old stress, pressure, temperature, plastic history, and physical time? Which work belongs once per physical step rather than once per pseudo-iteration? |
| Material properties | Which temperature/pressure/phase state feeds viscosity and buoyancy? Are properties deliberately lagged or recomputed? |
| Thermal/flow split | Which velocity and `dt` drive heating, diffusion, advection, and stress rotation? Is the time-step bound global under MPI? |
| Particle state | Which fields accompany particles during advection, cell reassignment, injection, and grid transfer? Are phases and stresses transferred consistently? |
| Embedded surface | When do phase ratios, marker geometry, and `RockRatio` become consistent again before the next solve? |
| Boundaries and halos | Which fields need BCs and halo exchange after each update, including fields interpolated back from particles? |

For a concrete example, `Layered_convection2D.jl` transfers particle temperature
to the grid, refreshes properties, solves flow, chooses a time step, rotates
particle stresses, solves thermal diffusion, updates particle thermal state,
advects/reassigns/injects particles, refreshes phase ratios, and transfers stress
back to the grid. Trace the implementation for its exact ordering; do not impose
this split on another model. A copied script's existing calls are not proof that
all of its coupling or MPI choices are appropriate for the new case.

## Restart and reproducible evidence

Restart requires the complete physical state used by the chosen model, not just
a temperature or pressure snapshot. Inventory grid/geometry, field history,
particles and their phase/stress/temperature/history fields, surface state,
physical time, `dt`, step index, and material parameters. Identify which derived
arrays can be rebuilt and which state cannot. Verify the writer/loader contract
in [JLD2.jl](../src/IO/JLD2.jl) and the actual model; legacy restart examples are
references to inspect, not guaranteed compatible loaders. Rank-specific JLD2
checkpoints require the same domain decomposition; see [mpi.md](mpi.md).

Validate restart by comparing a short uninterrupted run with a split save/reload
run using appropriate tolerances and the same setup. Check physical diagnostics
and carried state, not just successful deserialization.

For each meaningful run, record the exact command and working directory, commit
and local run edits, environment/package versions, backend/device, threads/ranks,
grid, units/scales, material/BC parameters, physical duration/steps, solver
tolerances/budgets, random seed where used, output location, and diagnostics with
their reference/tolerance. Distinguish setup-only, smoke, numerical comparison,
restart comparison, and production results. Capture the relevant result in
`HANDOFF.md` without copying raw logs or large output files.

[benchmarking/](../benchmarking/README.md) is a separate environment for
fixed-iteration solver performance measurements. Its warmup, sample setup, and
metadata differ from an end-to-end miniapp's compilation, plotting, I/O, and
convergence costs. Select that harness for throughput/allocation work; use matched
miniapp problems for accuracy and convergence comparisons. Never describe a
faster under-converged solve as a numerical improvement.

## Literate-sourced miniapps

`benchmarks/thermal_diffusion/diffusion/diffusion2D_periodic.jl`, `benchmarks/stokes2D/shear_band/ShearBand2D.jl` and `benchmarks/stokes2D/Blankenbach2D/Benchmark2D_sgd.jl` generate documentation pages through `docs/make.jl`; editing them changes the page. In them:

- Open with a `#` title and a short description of what the model does and how to run it.
- A single `#` comment becomes rendered markdown (narrative). Use `##` for a comment that must stay inside the code block.
- Let the code speak: keep narrative concise, and put a heading before each stage (`# ### Model domain`, `# ### Material properties`, …).
- Interleave a figure with setup only when it explains the geometry, initial condition or rheology.
