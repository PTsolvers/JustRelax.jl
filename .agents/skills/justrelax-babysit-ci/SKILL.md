---
name: justrelax-babysit-ci
description: Inspect, monitor, diagnose, or fix JustRelax.jl CI for a branch or PR across GitHub Actions, Buildkite, and CSCS pipelines.
---

# Diagnose and monitor CI

Start with the current branch/PR and exact commit. Read live run results through
available connectors or `gh`. Local configuration describes intended coverage,
not proof that a job ran. Read [testing](../../testing.md),
[backends](../../backends.md), or [MPI](../../mpi.md) as the failure requires.
Paths below are relative to the repository root.

## Coverage sources

| System | Source and caveats |
|---|---|
| GitHub CPU | `.github/workflows/ci.yml`; inspect matrix and allowed failures |
| Runic | `.github/workflows/format_check.yml`; formatting differences are posted as a PR comment and do not alone fail the job |
| Spelling/dependencies | `SpellCheck.yml`, `Dependency.yml` under `.github/workflows/` |
| Documentation | `.github/workflows/Documenter.yml`; read new warnings as well as status |
| Buildkite GPU | `.buildkite/pipeline.yml`, `.buildkite/run_tests.yml`; path gates, soft-failed setup, CUDA/AMDGPU tests and performance jobs |
| CSCS CUDA/MPI | `ci/cscs-gh200.yml`; test list is explicit, inspect current rank/resource configuration |
| CSCS AMDGPU | `ci/cscs-mi300.yml`; currently runs with `--no-mpi` |

## Workflow

1. Inspect `git status --short` and branch. Useful read-only commands:

   ```sh
   git branch --show-current
   gh run list --branch <branch> --limit 5
   gh pr checks <PR_NUMBER>
   gh run view <RUN_ID> --log-failed > "${TMPDIR:-/tmp}/ci.log"  # then grep; logs are long
   ```

2. Read failing logs before acting. Distinguish code failures, setup failures,
   timeouts, allowed failures, and checks that never ran. Prefer supported log/API
   tools over assumptions about rendered Buildkite pages or undocumented endpoints.
   Lack of access is a coverage limitation.
3. Fix demonstrated issues within the authorized scope in the working tree.
   Mechanical cases include formatting, spelling, omitted applicable imports,
   and missing API-page sources. Numerical/GPU/MPI failures need evidence and a
   focused reproduction; continue diagnosis when the fix needs judgment.
   Do not mask launch failures with smaller test grids, scalar-index allowances,
   changed reference values, or new GPU exclusions. For new source imports check
   every module that includes the affected shared code.
4. Retry only when logs support a transient cause and CI mutation is authorized.
   After a second identical failure, diagnose or report the external blocker.
   Unrelated failures and timeouts are not by themselves evidence of flakiness.
   Do not make empty commits to trigger CI. Read Buildkite path gates before
   assuming a push will start accelerator jobs.
5. Commit/push only when the user authorized them; existing authorization carries
   forward. Otherwise finish and validate the local fix without an upfront push
   approval question. Preserve unrelated changes; never force-push or rewrite
   history. Do not post comments or send messages without explicit authorization.
6. Recheck the exact resulting commit. Report status separately for each system,
   distinguishing pending/skipped/unavailable from passed, and update `HANDOFF.md`.

Completion: requested checks inspected and failures explained or fixed with evidence;
any inaccessible, pending, or unresolved checks are recorded. A read-only audit
allows inspection, not code edits or retries. Skill discovery alone does not
expand the user's authorization.
