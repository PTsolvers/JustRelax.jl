# Project handoff

Updated: 2026-12-04

## Active work: shared agent guidance

Status: implementation complete; static validation and a fresh-context subagent
discovery check passed. Standalone client behavior remains unverified because
the CLI smoke checks could not start usable sessions.
User authorized saving and implementing the plan. No solver source changed.
Plan: [AGENT_GUIDANCE_PLAN.md](AGENT_GUIDANCE_PLAN.md).

Decisions:

- `AGENTS.md` is canonical; `CLAUDE.md` imports it for compatible Claude startup.
- Shared references and canonical skills live under `.agents/`; Claude skill
  adapters link to them. Static backend/kernel facts belong in references.
- Handoff read/update rules live in `AGENTS.md` and apply without user reminders.

Completed: plan and startup/continuity wiring saved. Consolidated Claude rules
into shared backend/kernel, style, testing, docs/docstrings, and miniapp references;
corrected API/solver/MPI guidance. Migrated seven namespaced workflows into
`.agents/skills/` and replaced Claude copies with relative directory links.
Maintenance/discovery guidance is in [`.agents/README.md`](.agents/README.md).
Cleanup audit: all 20 superseded Claude rule/skill files are absent, with no
leftover copies or empty instruction directories. Replaced stale rule/workflow
link labels with current shared names. Retained the requested implementation
plan, active shared guidance, seven working adapters, and personal local settings.

Validation:

- Source audit, canonical Markdown local links, all seven skill names/metadata,
  named test-map entries, adapter targets, and whitespace checks passed. YAML
  frontmatter parsed successfully with Ruby's standard YAML library. The bundled
  Python skill validator was unavailable because PyYAML is absent; no dependency
  was added. Documenter `@ref` examples are not filesystem links.
- Codex CLI 0.167.0, repository-root read-only ephemeral smoke check: initialization
  failed with sandbox permission errors for client state/app-server setup. It did
  not reach a model response; startup loading/skill selection is not established.
- Claude Code 2.1.325, `src/DYREL/` read-only smoke check: exited with “Not logged
  in”. Used read tools only, no session persistence, and disabled MCP discovery
  for this probe. It did not reach a model response.
- Fresh-context subagent check (no conversation history), requested by the user:
  initial context contained project startup instructions and metadata for all
  seven `justrelax-*` skills. Without being told instruction filenames, it read
  `HANDOFF.md`, selected testing/docs/backend/grid references and the test skill,
  and checked relevant source. Correctly identified current work/validation gaps,
  a CPU diffusion prefix command with `--no-mpi`, the Blankenbach Literate source,
  and launcher investigation without shrinking failure-exposing tests. This
  proves discovery/selection in the delegated environment, not standalone CLI
  or Claude startup. It performed no edits or test runs; the parent recorded
  the result here automatically under the handoff contract.
- No Julia tests, accelerator/MPI runs, or Documenter build: instruction-only
  changes do not need them. No commits, pushes, or external messages performed.

Remaining acceptance: in usable authenticated standalone client sessions, run
the root and subdirectory checks in [`.agents/README.md`](.agents/README.md),
including observed handoff maintenance. Subagent discovery passed; standalone
loading and selection remain unverified. Windows checkouts need working symlink support for Claude's
skill adapters; this was not exercised here. There are no remaining local edits
required by the current plan; do not mark live acceptance as passed without evidence.

## Active work: source simplification (2026-12-03)

User authorized starting the source-simplification plan (`SRC_SIMPLIFICATION_PLAN.md`,
kept local, not in the repository).
All six plan-table stages done (seven implementation batches); deferred items below
remain open. This does not complete the earlier source/miniapp audit.

Changed `src/types/type_conversions.jl` and
`src/thermal_diffusion/DiffusionPT_solver.jl`: removed an unused copy assignment,
commented alternative, redundant comments, two unused spacing locals, and
identical flux-launch branches. Net reduction: 30 source lines. Preserved public
and numerical contracts, kernel arguments, iteration/halo order, and comments
explaining MPI ownership/halos. No abstractions, dependencies, or new tests.

Validation before and after: Julia 1.13.4, CPU, one rank;
`test_arrays_conversions` 17/17, `test_diffusion2D` 76/76, active
`test_diffusion3D` nonuniform-grid check 1/1. The existing larger 3D regression
is commented out; it was not run. Direct unchanged test files used the root
environment and installed Suppressor on `JULIA_LOAD_PATH` for diffusion.
Initial sandbox depot writes required approved access. Filtered `Pkg.test`
could not reuse the stale manifest and was stopped during re-resolution/network
fetching; no project or manifest was edited. Full suite not completed.
Runic passed through its direct file-formatting API (the installed git shim
targets a missing Julia and does not accept `--inplace`). Whitespace/scope checks
passed. CUDA/AMDGPU packages are unavailable in this environment; no accelerator,
multi-rank MPI, benchmark, or docs build run. No docstrings or equations changed.

Second batch: comment-only cleanup of `src/stokes/Stokes2D.jl`, `Stokes3D.jl`,
and the matching files under `src/variational_stokes/`. Removed disabled residual
and viscosity experiments, inactive communication wrappers, commented logging
conditions, duplicate file banners, and repetitive narration. Preserved active
communication, all docstrings, and mathematical/MPI/grid/GPU rationale.
Net reduction: 113 lines (143 cumulative across both batches).
Validation: Julia 1.13.4 parsed expressions, including docstrings, equal before
and after for all four files after removing line-number metadata; Runic and
whitespace/scope checks passed. No additional runtime tests for this comment-only
batch; the CPU test results above apply to the first batch only.

Third batch (same four Stokes files): removed unused `wtime0` timing in 2D (never
returned; 3D still returns `time`/`av_time`), unused `η0`/`do_visc`/`Vx_on_Vy`
allocations, the `relλ` alias, an unused `di`, a duplicated `ητ` setup in the 2D
`MaterialParams` method, dead 3D `di`/`isa NamedTuple` lines (now
`grid._di.center`), the `cont` counter (`[end]`), and `- 0` factors; returns use
`(; iter, ...)`. Net reduction: 117 lines (260 cumulative). Large 2D diff is
mostly re-indentation from dropping `@elapsed begin`; review with `git diff -w`.
Validation before/after, Julia 1.13.4, CPU, one rank, direct test files run
from `test/` (they `push!(LOAD_PATH, "..")`): `test_stokes_kernels2D/3D`,
`solcx`, `solkz`, `elastic_buildup`, `solvi3D`, `shearband2D`,
`variational_free_surface`, `surface_pressure2D/3D`, `variational_stokes3D` and
`variational_stokes_3D` all pass with equal counts; logs identical apart from
timings and the free-surface rotation metric, which varies ~1e-16 run-to-run
on identical code (three runs: 2.84–2.99e-16). No GPU/MPI/benchmark runs.

Deferred findings (behavior changes, not cleanup): residual normalizations differ between 2D (√count) and the 3D methods (count,
differing per-component counts; variational 3D mixes both and its velocity
weights ignore `ϕ`, unlike 2D); `strain_increment = true` has no test, so the
duplicated stress-update branches were not merged.

Fourth batch (`src/DYREL/solver.jl`, `solver_VS.jl`): removed duplicated
`err`/`iter` initialization, unused `di`/`di_center`/`itg`, commented-out code and
narration; `err_min = min(...)`; one-line `errV0`/`errPt0` resets; moved the
`velocity_dofs` comment to its function; corrected the `solver_VS.jl` header (entry
point is `solve_VariationalDYREL!`); `air_phase = air_phase` → `air_phase` in the
variational solvers. Net reduction: 47 lines (307 cumulative). All 12 DYREL tests
plus four variational tests pass before/after with identical output (free-surface
rotation metric again within its ~1e-16 noise).

Behavior fix (user-requested, separate from cleanup): 3D `solve_VariationalStokes!`
now takes `λ_relaxation` (default `1`) instead of hard-coding `0.2`; docstring and
`.agents/solvers.md` updated. Validation (CPU, one rank): the three 3D variational
tests pass with unchanged counts (none is plastic). Scratch check on a yielding
sinking sphere (2087 plastic cells, 300 iterations): two `λ_relaxation = 1` runs give
identical `λ`; `0.2` differs (max |Δλ| 0.76). No regression test added.

Default change (user-requested, 2026-12-04, separate from cleanup): `λ_relaxation`
now defaults to `1` (no relaxation) in 2D/3D `solve!` and 2D `solve_VariationalStokes!`
(was `0.2`), matching 3D variational Stokes and DYREL; docstrings and
`.agents/solvers.md` updated. Full CPU rerun with the new default: all 73 non-MPI files (`test_VanKeken` excluded) and all
13 MPI files at 2 ranks pass; the plastic tests that rely on the default (shear band
incl. DPCap/softening, cap tensile, WENO5, stokes kernels 2D/3D, thermal stresses)
keep their test counts. Miniapp check, CPU, 2 threads, `λ_relaxation` 0.2 vs 1 (scratch
copies without plotting): `ShearBand2D_softening` (64², 100 steps) 371k vs 361k PT
iterations, no step at `iterMax`, final fields equal to ~1e-6 of max; `ShearBand3D`
(32³, 32 steps, particles seeded, since JustPIC places them with `rand()`) identical
iterations per step, stress within 2e-4 and λ/plastic strain within 1% (relative L2);
a repeated seeded run is bit-identical. Default change kept in PR #585.

Fifth batch: deleted commented-out code across ten files (disabled pressure kernels
in `variational_stokes/PressureKernels.jl`, old `isvalid_*` helpers in `mask.jl`, a
disabled generated viscosity function, `# @inbounds begin`/`# end` wrappers in DYREL
kernels, and old alternatives in `Utils.jl`, `StressUpdate.jl`, `Viscosity.jl`, DYREL
`stress_kernels.jl`, `constructors/weno.jl`); removed the redundant docstring on the
CPU backend-forwarding `solve_VariationalStokes!`. Net reduction: 298 lines (603
cumulative, including the `λ_relaxation` fix). All ten comment-only files parse to
the same code as HEAD (line numbers stripped); diff is deletion-only. After the
docstring edit `test_surface_pressure2D` and `test_variational_operators_2D` pass.

Deferred with reason: dispatched helper for `getindex_NamedTuple` (`Utils.jl`): the
`isa` branch is compile-time resolved and inferable; a rewrite touches ~33 device
call sites for cosmetic gain and needs GPU compile verification. Shared 2D residual
history helper: call sites differ in print condition, NaN check and `maximum` vs
`maximum_mpi`; extraction would need parameters for each difference.

Sixth batch (kernel/dispatch review; AST scans for dead functions, arity-unreachable
methods, unused local closures and unused kernel arguments). Removed unused local
averaging closures (`harm_*` in standard `compute_V!`, `av` in `compute_τ_vertex!`,
`av_xa`/`av_ya` in variational `compute_Vx!`/`compute_Vy!`, `gather` in
`compute_viscosity_kernel!`); dead kernels `tensor_invariant_center!` and
`update_V_damping_DR_V!`; dead masked 3D `_av`/`_av_a`, 2D `isvalid_velocity` and
`velocity_dofs(::Val{N})` methods; the unused `EVol_pl` argument from all six
`update_stresses_center_vertex[_ps]!` kernels and the unused `phase_vertex` from the
two 3D ones (call sites in src and in `test_stokes_kernels2D/3D`,
`test_variational_stokes3D` updated). Net reduction: 73 lines (676 cumulative).
Validation, CPU, one rank: 12 solver tests pass with logs identical to the
previous batch (free-surface rotation within its noise); after the test call-site
updates `test_stokes_kernels2D/3D` (1510/1510, 3786/3786 kernel checks) and
`test_variational_stokes3D` pass with counts equal to earlier runs.
Not changed (dispatch-relevant, splatted, or test-facing): `rheology`/`phase_ratio`/
`melt_fraction` in `compute_RP_kernel!`, `Vx`(`Vy`) in `compute_PH_residual_V!` and
`compute_Res!`, `xci`/`di` in PhaseRatios kernels, `ϕ` in variational
`compute_viscosity_kernel!`, `args` in `compute_P!`, `melt_fraction` in
`compute_P_kernel!`, `EVol_pl`/`args` in `compute_τ_nonlinear!`. The 19-argument
`compute_τ_nonlinear!` and `update_viscosity_εII!` methods are only called by tests.

Behavior fix (user-requested, separate from cleanup): standard 2D `solve!`
(phase-ratio form) and 2D `solve_VariationalStokes!` now gate residual printing on
`verbose` like the other `solve!` methods (rank 0; always printed at `iterMax`).
Validation, CPU, one rank: unsuppressed scratch copies of `test_sinking_block` and
`test_variational_free_surface` print 0 residual lines with `verbose = false` and
2 / 28 with `verbose = true`; all pass. `test_shearband2D`, `_DPCap`,
`test_cap_tensile_grid2D`, `test_sinking_block`, `test_surface_pressure2D` and
`test_variational_free_surface` pass (the tests suppress output, so they cannot
detect the change). No regression test added.

Seventh batch (internal docstrings, 2026-12-04): AST scan of all 224 `src` docstrings
for duplicates and for documented signatures that disagree with their method. No
identical docstrings; the near-duplicate public 2D/3D solver docstrings stay, since
each dimension module owns its own function. Corrected stale docstrings:
`adiabatic_heating!` (no `grid` argument), variational `compute_V!`/`compute_Vx!`/
`compute_Vy!` (2D: `_di_center, _di_vertex`; 3D: `_di, dt`) and 2D
`compute_strain_rate!` (`_di_vertex, _di_vx, _di_vy`);
`compute_bulk_viscosity_and_penalty!` (`ηb = Kb·dt` always; `γ_num` uses local `η`
unless `global_penalty`); `update_α_β!`/`update_dτV_α_β!` (formulas instead of
restated types; `cV` is the damping coefficient, not a preconditioner diagonal);
`DYREL!` (variational form with `ϕ`, `ρgy`); `DYREL` signature gains
`global_penalty`. Removed one commented-out `thermal_bcs!` line. Net: 15 lines
(691 cumulative). Docstring-stripped ASTs equal HEAD apart from the batch-6
closure removals; the package loads and the docstrings render. Docs build not run
(only `adiabatic_heating!` is on an API page; its signature line changed).
Left as is: remaining scan hits are optional/vararg forms (`isvalid_*` `inds...`,
`getindex_NamedTuple`, `GeometryAnnulus`, backend-first constructors).

Full CPU validation (2026-12-04): `TestEnv.activate()` fails offline (local Manifest pins JustPIC 0.7.16 < compat 0.7.18), so every `test/test_*.jl` ran directly on CPU. 73/74 non-MPI files pass; `test_VanKeken` fails independently of this work (passes the removed `ϵ` keyword to `PTStokesCoeffs`; `runtests.jl` excludes it). All 13 MPI files pass at 2 ranks. No GPU runs, no docs build.

PR #585 (2026-12-04, open; one PR with separate commits, text approved by the user): branch
`simplify-solver-sources` off `origin/main` with signed-off commits:
the behavior-preserving cleanup, then the 3D variational `λ_relaxation` keyword, the
`verbose` fix, and the `λ_relaxation = 1` default, plus this handoff. The plan file stays
local; the code commits' files match the main checkout's working tree byte for byte;
Runic `--check` passes on all changed Julia files.

Next: PR #585 review and CI. Deferred items above
(residual-normalization differences, `strain_increment` branch merge,
`getindex_NamedTuple` dispatch, remaining unused kernel arguments) are separate
work. Keep bug fixes separate and preserve unrelated work.

## Other work to preserve

The initial tree contains unrelated untracked simulations, figures/scripts, model
directories, and a thermal solver backup. They are outside this task; do not add,
delete, overwrite, or infer their completion status.

PR #584 (2026-12-04, open, branch `gitignore-local-work`): `.gitignore` allowlists the
twelve tracked top-level folders and ignores all other top-level folders and root `*.jl`.
The same rules are also applied, uncommitted, to the main checkout's `.gitignore`.

## Active work: mathematical guidance

User authorized implementation. Status: reference and automatic task/workflow
routing complete; static checks and fresh-context discovery/source assessment passed.
Scope: instructions only; no numerical changes.
The reference connects conventions, assumptions, invariants, and equations to
implementation and tests; derivations remain in the manual and iteration order
in `solvers.md`.

Verified examples: momentum subtracts supplied `ρg`; 2D strain uses `div(v)/3`;
plastic gradients handle engineering/tensor shear conversion; standard pressure
residual includes physical-time compressibility and optional thermal expansion.
Found documentation disagreements to flag explicitly: variational manual strain
weights differ from current kernels/tests, and a displayed thermal flux formula
uses a temperature sum where the kernel uses a difference. This is not a full
mathematical correctness audit and does not authorize changing solver behavior.

Created `.agents/maths.md` with source/test mappings and a mathematical change
checklist. Added routing in `AGENTS.md`, solver/grid/testing references, and feature,
test, miniapp, and benchmark workflows; added a fresh-session scenario to the
maintenance guide. Checked 23 Markdown files, 170 local links, seven adapters and
their relative links, and whitespace. Source-audited representative equations
against kernels and regression cases; no simulations or docs build were run.

Fresh-context subagent received the startup routing but not the maths reference
body. Without a filename hint, it read `maths.md` and relevant sources, correctly
identified the consequences of changing the 2D trace factor, weighting active
variational strains, and taking a diagonal magnitude. It found no contradiction
in the sampled mathematical guidance. Added its source-confirmed cautions about
the manual's pressure-weighting discrepancy and hydrostatic regression offsets,
plus a nonzero-divergence affine case that distinguishes trace conventions.
Its concern about the test map's `src/mask/` row was checked: that directory still
implements the generic mask, and the map separately covers variational kernels;
no deletion or remapping was needed.

No remaining local implementation work for this request. Standalone-client and
accelerator/MPI checks remain outside what this instruction-only audit proves.
No simulations, Julia tests, or Documenter build were run; no solver or manual
source was changed. Known manual discrepancies are recorded, not repaired or
treated as proof of numerical correctness.

Spatial-discretization follow-up: user requested explicit coverage beyond layout.
Added a dedicated section in `maths.md` with geometric and actual 2D array-index
stencils, centre/face/edge placement, thermal flux-divergence composition,
nonuniform spacing selection, interpolation/mask and boundary/periodic/MPI
contracts, and limits of accuracy claims. Distinguished WENO reconstruction from
the centred Stokes/conduction scheme. Linked directly from `AGENTS.md` and
`grid.md`, and corrected the momentum residual kernel name to `compute_Res!`.
Source checked against MiniKernels, Cartesian geometry, Stokes and diffusion
kernels, masked helpers, and relevant test cases. No numerical code changed.
Validation: local Markdown links, new section anchors, seven skill adapters, and
`git diff --check` passed. No simulations or Documenter build were needed or run.

## Completed follow-up: miniapp skill refresh

User authorized refreshing the skills. Updated `justrelax-new-miniapp` and
`justrelax-miniapps-and-benchmarks`, including discovery descriptions, bounded
run preparation, coupling/state ownership, restart comparisons, and reproducible
evidence. Corrected misleading BC/debugging shortcuts and consolidated starting
examples in `.agents/miniapps.md` instead of duplicating a second catalog.

Shared miniapp guidance now covers source-inspected starting points, actual
driver overrides, entry-function versus top-level execution, plotting/input/output
requirements, old-state/particle/phase/mask dependencies, restart completeness,
and numerical versus fixed-iteration performance validation. SolCx and elastic
implementations are explicitly distinguished from their initialized benchmark
driver. Source checks included diffusion, DYREL shear, coupled convection,
restart code and checkpoint API, and the performance harness.

Validation: local links/section anchors, all seven canonical skill metadata blocks
(YAML), Claude adapter targets/content and relative links, and whitespace passed.
No miniapp, Julia test, or docs build was run; source inspection does not establish
that legacy examples execute correctly. No numerical or model source changed.

## Shared implementation preferences

User requested explicit rules for concise, nonredundant work; simplest and least
invasive `src/` changes; always type-stable Julia; GPU compatibility prioritizing
CUDA while preserving AMDGPU; and multiple dispatch instead of avoidable `isa`
branches. Added these to `AGENTS.md` and the shared style/backend references so
both clients receive them. Instruction-only change; no numerical code modified.

## Publication and pending audit

User authorized a PR for all agent-guidance changes against `main` from
`codex/unify-agent-guidance`. Scope includes shared instructions, references,
skills/adapters, implementation plan, and handoff; excludes personal settings,
simulation files, and numerical source. Final pre-PR checks passed for 23 Markdown
files, 204 local links/anchors, seven skill YAML blocks, adapters, and whitespace.
Fresh-subagent discovery passed; standalone-client limitations remain above.
Published as [PR #583](https://github.com/PTsolvers/JustRelax.jl/pull/583),
`[DOC] Unify Codex and Claude project guidance`, following the repository template.
The signed-off implementation commit is `871e6053`. The branch was pushed;
the GitHub connector lacked PR-create permission, so the local GitHub CLI created
the PR successfully. The follow-up handoff publication record is committed on
the same branch. CI results have not been audited for this PR.

The requested `src/`/`miniapps/` rules audit was interrupted by this PR request.
Only an initial inventory/pattern scan was performed (89 source and 176 miniapp
Julia files); there is no completed audit or compliance verdict. Resume that
separately after publishing this instruction-only PR.

## PR #573 review (2026-12-03)

Reviewed velocity-box changes at `ddfe4610` using ponytail-review and
caveman-review; inspected connected solvers, boundary/mask helpers, backend
imports, tests, miniapps, and resolved review threads. No fixes applied. User
authorized publication; posted a COMMENT review with three inline findings:
[review](https://github.com/PTsolvers/JustRelax.jl/pull/573#pullrequestreview-6165825196).
The connector lacked write permission; the authenticated GitHub CLI submitted it.
Review findings: periodic seam constraints are skipped by
initialization but remove their momentum residual, allowing false convergence;
`constant=nothing` with a mask silently prescribes mask values; the variational
miniapp checkpoint omits its evolving marker chain.

Validation used an isolated temporary source archive and a copy of the existing
local manifest. The new velocity test's assertions were unchanged; only its
Suppressor import/output wrapper was removed to use available dependencies.
CPU, one rank: 18 constructor and 16 solver assertions passed. Additional
reproductions: seam-only requested velocity 1 returned `converged=true`, zero
iterations, and velocity 0; a null constant with an all-one mask imposed 1.
Initial sandbox MPI initialization failed; rerun with approved access passed.
No full suite, GPU, multi-rank, or full miniapp runs. Next: address the reported
findings and add edge-case regressions; the separate broad source/miniapp audit
above remains incomplete.
