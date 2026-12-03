---
name: justrelax-release
description: Releasing a new JustRelax.jl version — pre-release checks, version and compat bumps, JuliaRegistrator, TagBot. Use when preparing or asked about a release.
---

# Releasing

JustRelax.jl is registered in the Julia General registry; releases use `main`.
Prepare reviewable changes first. Merge, push, registration comments, and publication
require user authorization; workflow discovery alone authorizes none. Existing
authorization carries forward. Preparation is not a published release.

## Before bumping

1. **CI is green on `main`** across all three systems: GitHub Actions (CPU tests, Runic, typos, docs), Buildkite CUDA and AMDGPU, and the CSCS GH200 pipeline if solver code changed. See the `justrelax-babysit-ci` skill.
2. **Docs build** and public-API changes carry docstrings and manual updates (`justrelax-build-docs` skill).
3. **`[compat]` is current.** The tightly coupled companions are GeoParams and JustPIC (both PTsolvers), plus ParallelStencil and ImplicitGlobalGrid; a JustRelax release often follows a compat bump for one of them. Dependabot handles GitHub Actions, not Julia compat, so compat bumps are manual or come from CompatHelper-style PRs. The `julia` compat range should match the CI matrix (`lts` and `1`).

## Steps

1. Read the current version and agree the requested release scope. Prepare the
   version bump and notes; under Julia's pre-1.0 conventions a minor bump may
   change compatibility, so identify breaking changes and consumer impact.
2. Once merging/pushing is authorized, land the bump on `main` using the project's
   review process. Do not treat missing or pending CI as green.
3. When registration is authorized, comment on that version-bump commit:

   ```
   @JuliaRegistrator register

   Release notes:
   - …
   ```

   Breaking changes to exported API must appear in the release notes.
4. JuliaRegistrator opens the General-registry PR. Once it merges, **TagBot** (`.github/workflows/TagBot.yml`) creates the tag and GitHub release. Do not create tags by hand.

## Notes

- `CITATION.cff` and `.zenodo.json` have their own validation workflows (`cff-validator.yml`, `cffconvert.yml`, `validate_zenodo.yml`); update them if the authors change. A release also triggers Zenodo archiving through the repository's Zenodo integration.

## Completion and continuity

Report the requested outcome, checks actually performed (including backend and
MPI ranks where relevant), and unresolved limitations. Update root `HANDOFF.md`
with meaningful changes, decisions, results, blockers, and next steps. Skill
discovery alone does not authorize commits, pushes, publishing, or messages.
