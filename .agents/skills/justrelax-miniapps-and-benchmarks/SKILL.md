---
name: justrelax-miniapps-and-benchmarks
description: Select and run bounded JustRelax.jl miniapp checks for numerical, coupling, convergence, or restart changes; distinguish these from fixed-iteration performance benchmarks.
---

# Miniapps and benchmarks

Use [mathematical guidance](../../maths.md) to choose relevant limiting cases and
accuracy comparisons; iteration convergence alone does not establish accuracy.

`miniapps/` holds full model setups that share one environment, `miniapps/Project.toml`. `miniapps/README.md` is a starting index; inspect directories for newer cases. To write a new one see [`justrelax-new-miniapp`](../justrelax-new-miniapp/SKILL.md); conventions are in [miniapp conventions](../../miniapps.md).

## Layout

- `benchmarks/stokes2D/`, `benchmarks/stokes3D/` — validation cases with known or published solutions: SolCx, SolKz, SolVi, Burstedde, Taylor–Green, Blankenbach, VanKeken, shear bands, elastic build-up, sinking block, sticky-air subduction, free-surface stabilization, shear heating. `RunStokesBench2D.jl` and `RunStokesBench3D.jl` dispatch across the suite.
- `benchmarks/thermal_diffusion/`, `benchmarks/thermal_stress/` — heat-equation and thermo-mechanical cases.
- `convection/` — mantle convection: `Particles2D`, `Particles2D_nonDim`, `Particles3D`, `RisingBlob3D`, `Plume3D`, `WENO5`.
- `subduction/` — `2D/` and `3D/` subduction models (set up with GeophysicalModelGenerator).
- `DYREL2D/`, `DYREL3D/` — the same families run with the self-tuned DYREL solver (shear band, convection, free surface, subduction, volcano, sinking block, Taylor–Green, Kelvin–Helmholtz, plume, …).

## Select and bound the run

1. Establish whether the request concerns setup, physical accuracy, convergence,
   restart, or throughput. Use the shared [starting points](../../miniapps.md#representative-starting-points)
   and the physics map below; inspect current source instead of relying on names.
2. Read the header, includes, entry call, physical loop, and output code. Record the
   actual backend, grid, duration/step bound, iteration budgets, and plot cadence.
   Follow [bounded runs](../../miniapps.md#bounded-runs-and-dependencies); a small
   function default can be overridden by the bottom driver, and `include` can run it.
3. Check environment resolution, inputs, plotting support, and a separate output
   directory before launching. Preserve user changes and record temporary run edits.
4. For coupled physics or restart changes, map [state ownership](../../miniapps.md#coupling-and-state-ownership)
   and use the [restart comparison](../../miniapps.md#restart-and-reproducible-evidence)
   where applicable. Do not bypass a coupling step merely to obtain a passing run.

## Launch the selected setup

From the repository root:

```bash
julia --project=miniapps --startup-file=no -e 'using Pkg; Pkg.instantiate()'    # once
julia --project=miniapps --startup-file=no miniapps/benchmarks/stokes2D/shear_band/ShearBand2D.jl
```

- **Local checkout.** `[sources]` uses `JustRelax = {path = ".."}`. Check resolution:
  `julia --project=miniapps --startup-file=no -e 'using JustRelax; println(pathof(JustRelax))'`.
  If the Julia version or existing manifest does not resolve this checkout, use
  `julia --project=miniapps --startup-file=no -e 'using Pkg; Pkg.develop(path=".")'`.
  Review resulting environment edits; remove only incidental setup edits you caused
  and preserve pre-existing changes.
- **Backend.** Scripts select it with constants near the top (`backend`, `backend_JP`, in some scripts an `isCUDA` flag); read the header before running. Use a device only if it is functional (`CUDA.functional()`); otherwise the CPU run is what you can verify locally, and you should say so.
- **MPI variants** (`*_MPI.jl`): launch with an MPI launcher, e.g. `mpiexec -n 2 julia --project=miniapps --startup-file=no <script>`.
- **Cost.** Bound the actual physical loop and solver work through supported
  parameters or a recorded temporary adaptation. A script may stop by physical
  end time rather than an `nt` parameter. Preserve required coupling and report
  truncated or unconverged work explicitly.
- **Output** (figures via Makie, VTK via WriteVTK, checkpoints via JLD2/HDF5) goes to a directory the script creates (`figdir`, `figs*`). Do not commit it.

## Which miniapp validates what

| Change | Run |
|---|---|
| Stokes solver or rheology | `benchmarks/stokes2D` analytic cases (`solcx`, `solkz`, `solvi`), `shear_band/` for plasticity, `elastic_buildup/` for elasticity; plus `test_shearband2D` |
| 3D Stokes | `benchmarks/stokes3D` (`solvi`, `burstedde`, `taylor_green`, `shear_band`) |
| Variational / free surface | `benchmarks/stokes2D/free_surface_stabilization/` (Crameri, Rayleigh–Taylor, plume) plus `test_variational_free_surface` |
| DYREL | the matching `DYREL2D/` / `DYREL3D/` script plus `test_dyrel*` |
| Thermal solver | `benchmarks/thermal_diffusion`, `test_Blankenbach`, `test_VanKeken` (community benchmarks with published reference values) |
| Advection / WENO | `convection/WENO5`, `test_WENO5` |
| Particle / phase-ratio coupling | `convection/Particles2D`, `test_VanKeken` |
| Halo exchange, MPI | the `_MPI` variants of the shear-band and diffusion cases |

A convergence-affecting change needs a miniapp or benchmark run, not only unit tests. Report which script, at what resolution, on which backend and rank count.

## Evaluate and report

Check numerical diagnostics against an independent/reference solution or a matched
baseline, with units and tolerances stated. Compare like grids, physical intervals,
BCs, material parameters, and convergence targets. Check actual termination and
field state; successful execution or finite residuals alone do not prove accuracy.
Use the shared [reproducible run record](../../miniapps.md#restart-and-reproducible-evidence).

For performance work, use [the benchmarking environment](../../../benchmarking/README.md)
and its documented setup/runner instead of timing a plotting miniapp once.
That harness uses fixed iteration counts and validates outside timed regions;
its throughput result does not establish time to a converged physical solution.
Record setup/compilation, plotting, I/O, hardware, and thread/rank differences when
they affect an end-to-end timing comparison. Do not run full production merely
because a bounded validation was requested.

## Documentation pages

Three miniapps are the source of documentation pages through Literate.jl (`docs/make.jl`); editing them changes the page. See [miniapp conventions](../../miniapps.md) and the `justrelax-build-docs` skill.

## Completion and continuity

Report the requested outcome, checks actually performed (including backend and
MPI ranks where relevant), and unresolved limitations. Update root `HANDOFF.md`
with meaningful changes, decisions, results, blockers, and next steps. Skill
discovery alone does not authorize commits, pushes, publishing, or messages.
