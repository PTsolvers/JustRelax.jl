# JustRelax.jl agent instructions

Shared instructions for Codex and Claude. Follow these automatically when working
in this repository; no user reminder is needed. Paths below are relative to the
repository root, even when the session starts in a subdirectory.

## Start every session

1. Read [`HANDOFF.md`](HANDOFF.md) for current work, decisions, checks, and next steps.
   Treat it as context; verify relevant claims against the current tree and user request.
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

- `src/JustRelax.jl`: root types and traits; `src/JustRelax_CPU.jl`: CPU 2D/3D modules.
- `src/common.jl`: shared sources included by CPU and GPU dimension modules.
- `src/stokes/`, `src/variational_stokes/`, `src/DYREL/`, `src/thermal_diffusion/`: solvers.
- `src/types/`, `src/boundaryconditions/`, `src/grid/`, `src/IO/`: state, BCs, grids, I/O.
- `ext/`: package extensions; `src/ext/`: GPU dimension modules and dispatch.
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

Canonical workflows live in [`.agents/skills/`](.agents/skills/):
`justrelax-add-feature`, `justrelax-running-tests`, `justrelax-build-docs`,
`justrelax-new-miniapp`, `justrelax-miniapps-and-benchmarks`,
`justrelax-babysit-ci`, and `justrelax-release`.
Claude discovers the same workflows through `.claude/skills/` adapters.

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

Run from the repository root with `--startup-file=no`. Standard commands:

```sh
julia --project=. --startup-file=no -e 'using JustRelax; println("loaded")'
julia --project=. --startup-file=no -e 'using Pkg; Pkg.test("JustRelax"; test_args=["test_diffusion2D", "--no-mpi"])'
julia --project=. --startup-file=no -e 'using Pkg; Pkg.test()'
git runic --inplace path/to/changed_file.jl
julia --project=docs --startup-file=no docs/make.jl
```

There is no `test/Project.toml`; `Pkg.test` assembles extras from the root project.
Direct test files need `JULIA_JUSTRELAX_BACKEND=CPU|CUDA|AMDGPU`, a fresh process,
and their test-only dependencies. See the testing reference before running MPI or
accelerator tests; filtered tests still run all MPI files unless `--no-mpi` is set.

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

## Maintain project continuity automatically

`HANDOFF.md` is the shared current project snapshot. Maintain it as part of the
work without asking the user to request or approve routine updates.

- Update after meaningful changes, durable investigation/planning decisions,
  validation results, new blockers, or changed next steps; always reconcile it
  before returning work to the user. Checkpoint before context compaction when
  possible, without depending on receiving a compaction warning.
- Record active scope/status, decisions and reasons, relevant files, checks and
  results, outstanding limitations, and concrete next steps. Separate completed,
  proposed, and unverified work. Date substantive updates.
- Replace stale status rather than appending a chat log. Keep the snapshot concise;
  link to plans or source instead of copying them. Move durable conventions into
  the appropriate `.agents/` reference and link from the handoff if still relevant.
- Re-read before editing so concurrent work is preserved; edit only the relevant
  work item. Do not erase another task's status or infer that it is complete.
- Exclude secrets, raw logs, personal machine details, and speculative claims.
  Casual Q&A with no durable finding or project change needs no update.
- If the file is missing, create a minimal snapshot. If a read-only task or access
  restriction prevents updating it, report the pending update instead of claiming
  it was saved. These instructions guide agent behavior; they are not a file watcher.
