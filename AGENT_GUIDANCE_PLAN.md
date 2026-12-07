# Shared agent guidance plan

Agreed scope: unify JustRelax.jl's Codex and Claude project instructions, refresh
them against the repository, and maintain project continuity without user reminders.
This file records the implementation plan; current status belongs in `HANDOFF.md`.

## 1. Startup and continuity

- Keep root `AGENTS.md` as the canonical startup instructions for both tools.
- Add root `CLAUDE.md` with an `@AGENTS.md` import for Claude compatibility.
- Require agents to read root `HANDOFF.md` on startup and update it autonomously
  after meaningful changes, decisions, checks, blockers, and before handoff.
- Keep startup context compact; route tasks to relevant references and skills.
- Document loading limits, repository-root discovery, and client verification.

## 2. Shared references

- Audit existing instructions against source, `test/runtests.jl`, environments,
  `docs/make.jl`, and CI configuration.
- Retain and correct API, solver, grid, and MPI references.
- Consolidate Claude rules into shared backend/kernel, style, testing,
  documentation/docstring, and miniapp references under `.agents/`.
- Remove conflicting GPU test exclusions, test-grid workarounds, stale commands,
  blanket API dispatch rules, and assumptions about local tools or hardware.
- Explain requirements, existing exceptions, prerequisites, and verification limits.

## 3. Shared workflows

- Move canonical skills to `.agents/skills/justrelax-<task>/SKILL.md`.
- Expose those same directories through relative links under `.claude/skills/`.
- Merge overlapping documentation skills and move static backend/kernel facts
  into shared references rather than duplicating them as workflows.
- Retain focused feature, testing, docs, miniapp creation, benchmark, CI, and
  release workflows with precise triggers and completion conditions.
- Keep external mutations within the user's authorization; no automatic commits,
  pushes, registrations, or messages merely because a workflow is discovered.

## 4. Maintenance and validation

- Add `.agents/README.md` describing ownership, maintenance, skill migration,
  loading behavior, and fresh-session smoke checks for both clients.
- Check local links, imports, skill metadata, adapters, stale references, and
  `git diff --check`; review the final scope against the initial working tree.
- Validate fresh sessions from the root and a subdirectory when clients are
  available. Use kernel, convergence, test-selection, and documentation prompts
  without telling the agents to read instructions. Record unavailable checks.
- Do not run Julia solver tests or the Documenter build for instruction-only
  changes; validate documented commands against their implementations instead.
- Add automation only if it detects a concrete recurring failure reliably.

## Handoff contract

`AGENTS.md` owns the update rules. `HANDOFF.md` is a concise, current project
snapshot: active work, decisions, changed areas, validation, blockers, next steps.
Planning and investigation count when they establish durable context. Replace
stale status; do not accumulate chat transcripts, raw logs, secrets, or personal
machine details. Preserve unrelated active work and distinguish proposals from
completed or verified work. Put lasting conventions in shared references.

## Acceptance

- Both tools have a supported startup entry point and discover the same skills.
- Relevant deep guidance is selected without a user reminder.
- Every migrated constraint has one canonical home; adapters contain no policy.
- `HANDOFF.md` is seeded and updated during this implementation.
- Validation results distinguish static checks from actual client behavior.
- Unrelated simulations, environments, generated output, and user changes remain
  untouched. No commits or external changes are part of this task.
