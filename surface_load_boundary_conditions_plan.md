# Surface-load pressure boundary conditions for variational Stokes

## Objective

Implement prescribed normal traction on the embedded rock–air interface using
the existing `RockRatio` masks. Cover:

- `solve_VariationalStokes!` in 2D and 3D.
- `solve_VariationalDYREL!` in 2D.

For outward rock normal **n**, define positive `Pload` as compression:

\[
(\boldsymbol{\tau}-P\mathbf I)\mathbf n=-P_{\rm load}\mathbf n.
\]

Larionov, Batty, and Bridson (2017) describe the boundary-work term in §4.1
and its discrete mask-based form in §5.1, equations (22)–(23):
[Variational Stokes: A Unified Pressure-Viscosity Solver for Accurate Viscous Liquids](https://cs.uwaterloo.ca/~c2batty/papers/Larionov2017/Larionov2017.pdf).

## 1. Derive the load term with the repository's sign conventions

Let \(G\) be the ordinary staggered pressure gradient,
\(W_p=\operatorname{diag}(\phi.center)\), and \(W_v\) the appropriate
velocity-face fractions. For the current momentum residual, which contains
\(-G(W_pP)\), the prescribed-pressure contribution should be

\[
\boxed{\mathbf f_{\rm load}=G(W_pP_{\rm load})-W_vG(P_{\rm load}).}
\]

This is the liquid-fraction equivalent of the paper's air-fraction expression,
with the sign adapted to JustRelax's residual.

For constant loading, it reduces to \(P_{\rm load}G\phi\), directed into the
rock. The second term is essential for variable loading: it removes the
unwanted interior pressure-gradient force.

Before implementation, verify this derivation against the current pressure-row
elimination rules. Positive-fraction cells can have their pressure eliminated
when an adjacent velocity face is inactive; the load must respect that reduced
system.

## 2. Add a small, explicit solver API

Proposed usage:

```julia
solve_VariationalStokes!(...; surface_pressure = Pload)
solve_VariationalDYREL!(...; surface_pressure = Pload)
```

Support:

- `nothing`: existing unloaded behavior.
- A scalar: uniform pressure.
- A backend-compatible, cell-centered array shaped like `stokes.P`: spatially
  varying pressure.

The array represents a prescribed field extended smoothly through the
interface stencil. Document that filling only air cells or only cut cells
introduces an artificial discontinuity.

Keep `stokes.P` as the solved pressure used by rheology and compressibility.
Keep external loading distinct from pore pressure `Pf`.

Preserve existing calling conventions, including plain keywords and bundled
`kwargs`, and existing backend-trait dispatch.

## 3. Implement shared load stencils beside the variational operators

Extend [`src/variational_stokes/MiniKernels.jl`](src/variational_stokes/MiniKernels.jl)
with internal helpers for the load expression.

- Use center fractions inside the weighted gradient.
- Use the corresponding `ϕ.Vx`, `ϕ.Vy`, or `ϕ.Vz` fraction outside the ordinary
  gradient.
- Reuse grid-spacing accessors and DYREL's periodic wrapping.
- Apply the source only to retained velocity rows.
- Do not multiply the source by another rock fraction or divide it by the
  bounded face mass; existing velocity preconditioning handles that scaling.

## 4. Wire the source into every relevant momentum path

| Path | Required change |
| --- | --- |
| Variational Stokes | Include loading in velocity updates and stored momentum residuals in [`VelocityKernels.jl`](src/variational_stokes/VelocityKernels.jl). |
| Variational DYREL | Include the identical source in both outer PH residuals and inner DR updates in [`velocity_kernels_VS.jl`](src/DYREL/velocity_kernels_VS.jl). |
| Solver setup | Validate shape/backend, prepare prescribed data, and synchronize halos before neighboring reads. |
| Moving surfaces | Recompute mask-dependent loading each solve after updating `RockRatio`. |

Thread the keyword through:

- [`src/variational_stokes/Stokes2D.jl`](src/variational_stokes/Stokes2D.jl).
- [`src/variational_stokes/Stokes3D.jl`](src/variational_stokes/Stokes3D.jl).
- [`src/DYREL/solver_VS.jl`](src/DYREL/solver_VS.jl).

Hold the prescribed load fixed during a solve. It changes the forcing, so it
should not require changing DYREL's operator bounds or damping formulas.

Keep loading independent of the solver's `free_surface` stabilization keyword.
Also handle compatibility with `flow_bcs.free_surface`, whose current box-top
stress treatment assumes zero traction; see
[`src/boundaryconditions/free_surface.jl`](src/boundaryconditions/free_surface.jl).

## 5. Prove the behavior with focused tests

- **Zero load:** reproduce existing results.
- **Uniform load:** an incompressible hydrostatic column stays at rest while
  retained pressure gains the expected offset; test several subcell surface
  positions.
- **Interior cancellation:** varying `Pload` produces zero load contribution in
  fully rock-filled stencils.
- **Interface direction:** inclined and curved masks produce normal compression,
  including horizontal components.
- **Independent operator check:** compare kernels with a small explicitly
  assembled reference.
- **Solver agreement:** PT and DYREL converge to the same loaded solution.
- **Execution coverage:** nonuniform 2D grids, uniform 3D grids, two-rank MPI
  with an interface crossing the partition, and available CUDA/AMDGPU backends.

Measure cut-cell accuracy under refinement, accounting for the existing
pressure-elimination approximation. Report which accelerator and MPI checks
were actually run.

Existing tests to extend or use as patterns:

- [`test/test_variational_operators_2D.jl`](test/test_variational_operators_2D.jl).
- [`test/test_variational_free_surface.jl`](test/test_variational_free_surface.jl).
- [`test/test_variational_dyrel.jl`](test/test_variational_dyrel.jl).
- [`test/test_variational_stokes3D.jl`](test/test_variational_stokes3D.jl).
- [`test/test_variational_stokes_3D.jl`](test/test_variational_stokes_3D.jl).

## 6. Add one benchmark and document the contract

Add a sinusoidal surface-pressure miniapp to verify deformation direction,
pressure response, convergence, and grid refinement. Update the
[variational Stokes guide](docs/src/man/variational_stokes.md) and
[DYREL guide](docs/src/man/DYREL.md) with:

- The pressure sign convention.
- The prescribed-field extension through the interface stencil.
- The update lifecycle for changing loads and moving masks.
- The interaction with free-surface stabilization and box-top conditions.

Finish with focused tests, the full CPU suite when feasible, Runic on changed
Julia files, a documentation build when feasible, and `git diff --check`.
Preserve unrelated working-tree changes.

## First milestone and scope

Deliver the shared operator plus constant-load and variable-load cancellation
tests first. These establish the signs, weights, and reduced-space treatment
before wiring all solver paths.

The initial implementation covers prescribed normal pressure loading. General
deviatoric traction, load-dependent implicit coupling, and changes to the
standard non-variational solvers are outside this plan.
