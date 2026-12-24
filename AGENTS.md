# JustRelax.jl agent instructions

Shared instructions for Codex and Claude. Follow these automatically when working
in this repository; no user reminder is needed. Paths below are relative to the
repository root, even when the session starts in a subdirectory.

## Start every session

1. If the local, untracked `HANDOFF.md` exists, read it for current work and next
   steps. Treat it as context; verify claims against the current tree and request.
2. Inspect `git status --short` before editing. Preserve unrelated changes and output.
3. Select and read the references below **before** changing that area. Use matching
   project skills automatically when useful; do not wait for a slash command.

## Project and source map

JustRelax.jl provides matrix-free pseudo-transient geodynamic solvers: Stokes,
variational/free-surface Stokes, DYREL dynamic relaxation, and thermal diffusion.
It supports 2D/3D CPU, CUDA, AMDGPU, and MPI execution; support restrictions differ
by solver, grid, and boundary condition, so check the relevant implementation.
Companions: ParallelStencil (kernels), ImplicitGlobalGrid (MPI), GeoParams
(rheology), and JustPIC (particles and phase ratios).

- `src/JustRelax.jl`: root types and traits; `src/JustRelax_CPU.jl`: CPU 2D/3D modules;
  `src/module_imports.jl`: imports shared by all 2D/3D modules.
- `src/common.jl`: shared sources included by CPU and GPU dimension modules.
- `src/stokes/`, `src/variational_stokes/`, `src/DYREL/`, `src/thermal_diffusion/`: solvers.
- `src/preconditioner/`: velocity preconditioners of `solve_DYREL!`.
- `src/types/`, `src/boundaryconditions/`, `src/grid/`, `src/IO/`: state, BCs, grids, I/O.
- `ext/`: package extensions, including the GPU 2D/3D modules; `src/ext/forwarding.jl`: GPU dispatch.
- `test/`: tests; `miniapps/`: runnable models; `benchmarking/`: performance harness.
- `docs/`: Documenter/Vitepress manual; `.github/`, `.buildkite/`, `ci/`: CI definitions.

## Read before working in an area

| Task | Required references |
|---|---|
| Equations, rheology, operators, boundary/load terms, iteration coefficients, residual definitions | [mathematics](.agents/maths.md) plus the relevant solver/grid/MPI references |
| Public API, constructors, exports, dispatch | [API](.agents/api.md), [backends](.agents/backends.md) |
| Solver loops, residuals, convergence, time stepping | [solvers](.agents/solvers.md), [MPI](.agents/mpi.md) |
| Kernels, allocation, staggering, spacing, device access | [grid](.agents/grid.md), [backends](.agents/backends.md); for spatial stencils also [discretization](.agents/maths.md#spatial-discretization) |
| Halo exchange, global reductions, distributed I/O | [MPI](.agents/mpi.md) |
| Writing, choosing, or running tests | [testing](.agents/testing.md) |
| Julia source edits | [style](.agents/style.md) plus the relevant area above |
| Docstrings, manual pages, docs builds | [documentation](.agents/documentation.md) |
| Models, examples, numerical benchmarks | [miniapps](.agents/miniapps.md) plus the relevant solver/grid references |
| Instruction files or skills | [guidance maintenance](.agents/README.md) |

Multi-step workflows live in [`.agents/skills/`](.agents/skills/) (Claude: `.claude/skills/` links).

## Essential constraints

- Minimize redundancy and verbosity in code, comments, documentation, and replies.
  For `src/` changes, choose the simplest, least invasive solution that fully
  solves the task; reuse existing implementations and avoid unnecessary abstractions.
- Always write type-stable Julia code. Use multiple dispatch for type-dependent
  behavior; avoid `isa` branches when methods can express the selection.
- Preserve established API unless the task explicitly changes it; deprecate before
  removing or renaming when practical. Follow existing backend-trait dispatch.
- All source changes must preserve GPU compatibility. Prioritize CUDA while
  retaining AMDGPU support; allocate on the selected backend. Respect each module's
  ParallelStencil initialization and keep 2D/3D includes separate.
- Use the field's own staggered extent and spacing accessors. Do not assume every
  field has the cell count or uniform spacing.
- Exchange fields before cross-rank stencil reads. Distributed stopping criteria
  and time-step bounds require global reductions.
- Fix GPU launchers or device access at the responsible layer; do not hide failures
  with `@allowscalar`, smaller test grids, or new accelerator exclusions.
- Keep generated docs, local manifests, benchmark output, and simulation data out
  of the change. Do not commit, push, publish, or send messages unless authorized.

## Commands and verification

Run from the repository root with `--startup-file=no`. Commands: tests in the
`justrelax-running-tests` skill, formatting in [style](.agents/style.md), docs in
[documentation](.agents/documentation.md). Send long output (tests, CI logs, docs
builds) to a file and read only summaries and failures.

Run the smallest relevant check first. For solver, type, dispatch, or kernel
changes, run the full CPU suite when feasible; for convergence changes also run
an appropriate numerical benchmark. Format changed Julia files only. Build docs
for manual/API changes when feasible; instruction-only Markdown needs link and
consistency checks, not a solver suite or Documenter build.
Finish with `git diff --check` and `git status --short`. Report what actually ran,
including backend and MPI rank count, and state unavailable checks. CPU checks
do not prove accelerator or distributed correctness.

PR titles use `[BUGFIX]`, `[ADDITION]`, or `[DOC]`; follow
`.github/PULL_REQUEST_TEMPLATE.md` and `CONTRIBUTING.md` (MIT and DCO).

## Maintain project continuity

`HANDOFF.md` is a local, git-ignored snapshot of active work: at most 60 lines.
Update it after meaningful changes, decisions, validation results, or new blockers,
and before returning work. Edit only the relevant item; record status, files,
checks, and next steps. Delete completed items (history lives in git and PRs) and
move durable conventions into `.agents/`. No secrets, raw logs, or machine details.
If it is missing, create it; if a read-only task prevents updating it, say so.
