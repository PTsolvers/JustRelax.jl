---
name: justrelax-new-miniapp
description: Create or adapt a JustRelax.jl simulation miniapp, including physical setup, bounded run controls, coupled state, and numerical validation; use for new models or reproducing published cases.
---

# New miniapp

Read [mathematical guidance](../../maths.md) when selecting physics, units,
constitutive laws, signs, or numerical validation. Distinguish a model setup
that runs from a model that reproduces the intended physical problem.

Set up a model in stages and check each stage before adding the next. Conventions for the finished script: [miniapp conventions](../../miniapps.md). Running existing ones: [`justrelax-miniapps-and-benchmarks`](../justrelax-miniapps-and-benchmarks/SKILL.md).

## Step 1: Understand the case

- **Reproducing a paper:** extract *all* parameters — domain, resolution, physical constants, rheology and its units, boundary and initial conditions, forcing, duration, outputs. Check parameter tables, figure captions and coordinate conventions.
- **New case:** infer the science goal from the request and existing setup. Resolve
  geometry/dimension, physics, rheology, units, run length, and diagnostics. Ask
  only for missing scientific choices that materially affect the model; continue
  independent preparation while awaiting them.

## Step 2: Choose the solver and dimension

| Need | Entry point | Notes |
|---|---|---|
| Visco-elasto-plastic Stokes, no free surface | `solve!` | fixed PT damping from `PTStokesCoeffs` |
| Embedded rock–air free surface | `solve_VariationalStokes!` | needs a `RockRatio` consistent with the chosen surface/phase representation |
| Strong heterogeneity or non-linear rheology, hand-tuned damping fails | `solve_DYREL!` / `solve_VariationalDYREL!` | self-tuned; needs a `DYREL` state built before the time loop |
| Heat only / thermal evolution | `heatdiffusion_PT!` | `ThermalArrays` has a ghost ring |

Which dimensions and backends a solver exists for is defined by the `include` lines in `src/JustRelax_CPU.jl` and `ext/JustRelax{CUDA,AMDGPU}Ext.jl` (for instance 3D `solve_VariationalDYREL!` requires a uniform, nonperiodic grid). Solver arguments differ between families — read the docstring, and see `.agents/solvers.md`.

## Step 3: Start from the closest miniapp

Use the shared [representative starting points](../../miniapps.md#representative-starting-points)
and `miniapps/README.md`. Read the selected script's includes and actual driver;
copying it does not establish that its API, backend, MPI, or restart paths work.

Put the new script beside its relatives in `miniapps/<family>/<case>/`.

## Step 4: Geometry — check immediately

- `ni = (nx, ny[, nz])` is the number of **cells**; `grid = Geometry(ni, li; origin)`; `(; xci, xvi) = grid`. Build it after `init_global_grid` when running under MPI.
- Print or plot the extents, `di`, and the vertical orientation (the last dimension points up). Compare with the paper's figures.

## Step 5: Phases, rheology, boundary conditions

- Phases and rheology come from GeoParams `SetMaterialParams` and JustPIC particles/
  `PhaseRatios`. Inspect the phase distribution with a supported plot or numerical
  summaries; keep this check usable without an interactive graphics session.
- Enabled `no_slip`, `free_slip`, and `periodic` conditions are mutually exclusive
  per face. A face that is false everywhere is left untouched by `flow_bcs!`.
  Periodic faces come in pairs; check incompatible free-surface options in the
  constructors. Apply `flow_bcs!` / `thermal_bcs!` and required halos.
- Map the model's [coupling and state ownership](../../miniapps.md#coupling-and-state-ownership)
  before writing its physical time loop. Identify old-state advancement, material
  refresh, flow/thermal splitting, stress rotation, particle transfers and mask
  updates. Preserve the intended physical state across pseudo-iterations.

## Step 6: Initial conditions — verify

- `extrema` of `T`, viscosity, `ρg`, velocity look physical; plot the spatial distribution.
- `thermal.T` includes a ghost ring: the interior aligned with `xci` is `T[2:end-1, 2:end-1]`.
- With variational solvers `stokes.P` is not a physical field outside the rock. Mask it before plotting or comparing, and do not seed it with a lithostatic profile in the air.

## Step 7: Short test run

- Use [bounded run controls](../../miniapps.md#bounded-runs-and-dependencies):
  explicit resolution, physical steps/end time, solver budgets, plot/output
  switches, and a distinct output directory. Ensure the final driver uses them.
- Start on CPU where applicable. Check field finiteness, solver termination,
  residual behavior, phase distribution, and flow/thermal direction. A deliberately
  truncated solve is a smoke result, not a converged physical solution.
- Check graphics/input dependencies before launching. If adding restart support,
  inventory saved state and compare uninterrupted versus save/reload runs under
  the shared [restart contract](../../miniapps.md#restart-and-reproducible-evidence).

## Step 8: Progressive validation

Run a short simulation at moderate resolution, visualize, and compare with the analytical solution or the paper's early-time figures: flow direction and magnitude, stress and strain-rate patterns, temperature evolution.

## Step 9: Production run and comparison

Prepare full-resolution parameters and diagnostics. Run full duration only when
that cost is within the requested scope and resources; otherwise record the smoke
run and the remaining production command. When reproducing a paper, match its figure format, colormaps, axis ranges and snapshot times.

## Step 10: Finish

- Format with Runic; keep output directories out of git.
- A benchmark with a published reference is worth a small fast test in `test/` ([testing](../../testing.md)).
- A tutorial-style script that should appear in the docs uses the Literate conventions in [miniapp conventions](../../miniapps.md) and is added to `docs/make.jl` and its `pages`.

## Common problems

- **NaN blow-up:** time step too large (`compute_dt`), extreme viscosity contrast (set `viscosity_cutoff`), unstable initial conditions, too few pseudo-transient iterations (`iterMax`), inconsistent units.
- **Nothing happens:** inspect forcing/BCs, phase-ratio and mask refresh, initial
  equilibrium, and the actual run controls. All-false flow BCs leave faces
  untouched and are not by themselves a bug.
- **Wrong orientation:** the vertical axis is the last dimension and points up; check gravity against the chosen buoyancy convention and neighbouring model.
- **GPU:** scalar indexing of device arrays (build on host, or use kernels), `Array(…)` before plotting, unsupported or type-unstable kernel calls; CellArrays need `CPUCellArray` for host access.
- **Slow convergence:** inspect residual components, property scales, plastic
  updates, boundary/mask consistency, and the iteration history before changing
  solver, budgets, or damping. Preserve accuracy targets in any comparison.

## Completion and continuity

Report the requested outcome, checks actually performed (including backend and
MPI ranks where relevant), and unresolved limitations. Update root `HANDOFF.md`
with meaningful changes, decisions, results, blockers, and next steps. Skill
discovery alone does not authorize commits, pushes, publishing, or messages.
Use the shared run record to report actual entry parameters, physical duration,
comparison/tolerance, output, and any unvalidated production or restart settings.
