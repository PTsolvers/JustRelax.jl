---
name: justrelax-build-docs
description: Edit or validate JustRelax.jl manual pages, docstrings, API references, or the Documenter/Vitepress build. Excludes agent-instruction Markdown.
---

# Build documentation

Read [documentation and docstrings](../../documentation.md) for source ownership,
generated pages, API lists, and warning policy. Run commands from the repository root.

## Steps

1. **First time only** — make the docs environment use the local checkout:

   ```sh
   julia --project=docs --startup-file=no -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
   ```

2. **Build** (the Vitepress theme needs Node, which DocumenterVitepress supplies through `NodeJS_jll`; expect a slow first build):

   ```sh
   julia --project=docs --startup-file=no docs/make.jl
   ```

   The site lands in `docs/build/`. Build when feasible for manual/API changes. Agent-instruction Markdown does not
   need this build. Record dependency or resource limits if unavailable.
   `docs/make.jl` calls `deploydocs`; use a local environment without deployment
   credentials, and do not trigger publishing CI merely to validate documentation.

3. **Triage the output.**
   - `:missing_docs` and `:cross_references` are warn-only in `docs/make.jl`, but do not add new ones. For a missing docstring on a new export: write it, then make sure the source file is listed in the `Pages` of the matching `docs/src/man/api/*.md` `@autodocs` block.
   - Real failures: a Literate generation error (the three miniapps use `execute = false`, so this does not validate their runtime), a page missing from `pages`, malformed `@autodocs`/`@ref` syntax.

4. **Review what the build rewrote.** `git status docs/src`. The build regenerates `man/license.md`, `security.md`, `authors.md`, `code_of_conduct.md`, `contributing.md` (from the repo-root files) and the Literate pages `man/diffusion2D_periodic.md`, `man/benchmarks/ShearBand2D.md`, `man/benchmarks/Blankenbach.md` (from miniapps). Edit the sources, not these pages, and commit a regenerated page only when its source changed.

5. **Never commit** `docs/build/`, `docs/site/` or `docs/Manifest*.toml`.

## Layout

- `docs/src/index.md`, `docs/src/man/` — user guide, equations, examples, API reference (`man/api/`), developer guide (`man/developer.md`).
- `docs/make.jl` — page list, generated pages, `checkdocs = :exports`, `modules = [JustRelax, JustRelax2D, JustRelax3D, DataIO]`.
- `docs/paper/` — the JOSS paper; separate from the user docs.
- Deployment: `.github/workflows/Documenter.yml`; PR previews are removed by `DocPreviewCleanup.yml`.

## Notes

- When the exported API changes, update the docstring and the relevant `docs/src/man/` page in the same PR.
- A new user-visible feature usually deserves a mention in the manual page for its area (boundary conditions, backend, grid generation, …) and, for a solver, in `man/developer.md` if it changes how solvers are added.

## Completion and continuity

Report the requested outcome, checks actually performed (including backend and
MPI ranks where relevant), and unresolved limitations. Update root `HANDOFF.md`
with meaningful changes, decisions, results, blockers, and next steps. Skill
discovery alone does not authorize commits, pushes, publishing, or messages.
