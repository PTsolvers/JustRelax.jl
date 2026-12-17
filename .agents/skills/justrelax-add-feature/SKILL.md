---
name: justrelax-add-feature
description: Checklist for adding a solver, public function, kernel, boundary condition or material behavior to JustRelax.jl without breaking the 2D/3D, CPU/GPU and MPI module structure. Use when adding or wiring new functionality.
---

# Add a feature

For new or changed equations, constitutive laws, operators, boundary/load terms,
or solver coefficients, read [mathematical guidance](../../maths.md) first and
identify the assumptions and independent numerical evidence the feature needs.

Read the deep reference for the area first: `.agents/solvers.md` (iteration loops), `.agents/api.md` (dispatch, exports), `.agents/grid.md` (field layout), `.agents/mpi.md` (halos, reductions), plus the "Adding …" sections of `docs/src/man/developer.md`. Read the shared [backends](../../backends.md), [testing](../../testing.md),
and [documentation](../../documentation.md) references as applicable; both agents
route from `AGENTS.md`. Paths in prose are repository-root relative.

Most model rheology needs **no** JustRelax change: define phases with GeoParams `SetMaterialParams` in the miniapp and pass `rheology` and `PhaseRatios` to `compute_viscosity!`, `compute_ρg!` and the solver. Add code under `src/rheology/` only for a new derived field or solver-side evaluation.

## Checklist

1. **Pick the home.** Start from the closest existing family: `src/stokes/`, `src/variational_stokes/`, `src/DYREL/`, `src/thermal_diffusion/`, `src/rheology/` or `src/boundaryconditions/`. Code independent of both dimension and device goes in `src/common.jl` or a file it includes. Keep 2D and 3D entry points separate.
2. **Write the kernels** to [kernel constraints](../../backends.md): `@parallel` / `@parallel_indices (I...)`, `@idx` launches, `@dxi`-style spacing access, MiniKernels helpers, GPU-safe, no scalar indexing. Copy the nearest existing kernel.
3. **Wire numerical dispatch** ([API](../../api.md)): backend-dispatched entry
   points dispatch on `ModuleTrait` (tagged constructors on `Type{ModuleBackend}`)
   in shared code and reach the GPU modules through `src/ext/forwarding.jl`.
   Constructors, scalar helpers, and host-only utilities do not all need this
   pattern. Prefer `kwargs...` + `flatten_solver_kwargs` for new
   solver entry points; preserve existing callers.
4. **Update the module imports** ([backends](../../backends.md)). If shared code uses a name from the root `JustRelax` module or from JustPIC, import it in `src/module_imports.jl`, which all six dimension modules include. Check with `rg -n <name> src/module_imports.jl src/JustRelax_CPU.jl ext/`. A miss is a GPU-only `UndefVarError`.
5. **Include the files.** A new source file is included through `src/common.jl` or the appropriate solver
   source. Do not include it again in a GPU module if shared includes already reach it. Verify against each module's `include` lines.
6. **Export** shared names in `src/common.jl`, cross-dimensional types in the root
   module, and solver-specific names in applicable dimension modules. Check each
   module that provides the new API.
7. **Document.** Docstring per [docstrings](../../documentation.md); add the new source file to the `Pages` of the matching `docs/src/man/api/*.md` page; update the relevant manual page. See the `justrelax-build-docs` skill.
8. **Test** ([testing](../../testing.md)). A focused `test/test_<name>.jl` (auto-collected). Use small meaningful grids, retaining irregular sizes that expose launch rounding.
   Fix device access/launch limits rather than shrinking tests or adding GPU
   exclusions. Leave new tests in isolated workers unless shared initialization
   and cleanup have been verified safe. A halo change needs an MPI test that also passes on one rank.
9. **Miniapp.** Update affected miniapps; add one for a new solver or physics ([`justrelax-new-miniapp`](../justrelax-new-miniapp/SKILL.md)). A convergence-affecting change needs a benchmark run, not just unit tests ([`justrelax-miniapps-and-benchmarks`](../justrelax-miniapps-and-benchmarks/SKILL.md)).
10. **Format and spelling.** `git runic --inplace` on the changed Julia files only; CI also runs `typos`.
11. **Verify** in this order: the smallest relevant test → the full CPU suite for solver, type, dispatch or kernel changes ([`justrelax-running-tests`](../justrelax-running-tests/SKILL.md)) → docs build for public-API or docs changes → `git diff --check` and `git status` (no unrelated files).
12. **Report** exactly which backends and rank counts you ran. CPU-only validation does not establish accelerator or MPI correctness.

## Conventions

- Files: follow existing naming. Types use `PascalCase`, functions `snake_case`,
  mutating functions end with `!`; `_impl` denotes the implementation behind an
  entry point ([style](../../style.md)).
- Do not break the public API; deprecate first.
- Backend-generic code allocates through the backend tag, never with a plain `Array`.
- New dependencies go in `[deps]` **and** `[compat]` of the root `Project.toml`; device and plotting packages stay weakdeps behind the extensions, and `GLMakie` must never appear in the root `Project.toml` (CI's `Check Dependencies` fails on it). A test-only package goes in `[extras]` and `[targets]`.
- New boundary conditions: add the type or kernel under `src/boundaryconditions/`, include it through `BoundaryConditions.jl`, validate incompatible face combinations in the constructor, and apply through `flow_bcs!` / `thermal_bcs!`.

## PR

Title starts with `[BUGFIX]`, `[ADDITION]` or `[DOC]`. Fill in `.github/PULL_REQUEST_TEMPLATE.md`: tests added or updated, miniapps updated, no public-API break, docs added, Runic formatting.

## Completion and continuity

Report the requested outcome, checks actually performed (including backend and
MPI ranks where relevant), and unresolved limitations. Update root `HANDOFF.md`
with meaningful changes, decisions, results, blockers, and next steps. Skill
discovery alone does not authorize commits, pushes, publishing, or messages.
