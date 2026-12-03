# Project handoff

Updated: 2026-12-03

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

## Other work to preserve

The initial tree contains unrelated untracked simulations, figures/scripts, model
directories, and a thermal solver backup. They are outside this task; do not add,
delete, overwrite, or infer their completion status.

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
