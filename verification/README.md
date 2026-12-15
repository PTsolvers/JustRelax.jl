# Formal verification

This Lean project proves exact-arithmetic properties of the staggered finite-difference
operators of [`src/MiniKernels.jl`](../src/MiniKernels.jl) on nonuniform grids built by
[`src/grid/Cartesian.jl`](../src/grid/Cartesian.jl). It adds no Julia runtime dependencies.
Lean (`lean-toolchain`) and mathlib (`lakefile.toml`) are pinned; `lake-manifest.json` locks
transitive dependencies.

## Run

Install [elan](https://lean-lang.org/install/manual/), then from this directory:

```sh
lake exe cache get Mathlib.Algebra.BigOperators.Intervals Mathlib.Algebra.Order.Field.Basic Mathlib.Tactic.FieldSimp Mathlib.Tactic.LinearCombination Mathlib.Tactic.Linarith Mathlib.Tactic.Ring Mathlib.Algebra.BigOperators.Ring.Finset Mathlib.Algebra.Order.BigOperators.Group.Finset Mathlib.Tactic.Positivity Mathlib.LinearAlgebra.Matrix.Gershgorin Mathlib.Tactic.NormNum Mathlib.Analysis.SpecialFunctions.Log.Basic Mathlib.Analysis.Complex.Basic Mathlib.Analysis.SpecialFunctions.Pow.Real Mathlib.Analysis.SpecialFunctions.Complex.Arg Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv Mathlib.Analysis.Calculus.Deriv.Pow Mathlib.Analysis.Calculus.Deriv.Mul Mathlib.LinearAlgebra.Matrix.Trace Mathlib.LinearAlgebra.Matrix.Determinant.Basic Mathlib.Data.Matrix.Mul Mathlib.Tactic.FinCases Mathlib.Analysis.Calculus.FDeriv.Add Mathlib.Analysis.Calculus.FDeriv.Prod
lake build
lake check
lake exe exportOperators > ../test/fixtures/lean_operators.tsv
lake exe exportAverages > ../test/fixtures/lean_averages.tsv
git diff --exit-code -- ../test/fixtures
```

`lake check` replays the proofs through the kernel and rejects any axiom other than `propext`,
`Quot.sound` and `Classical.choice`, which includes unfinished proofs (`sorry`). Its sandbox
requires Linux and `bubblewrap`; on macOS use `lake check --inadvisably-no-sandbox` on a
trusted checkout. CI (`.github/workflows/FormalVerification.yml`) runs the sandboxed command
and fails if a regenerated fixture differs from the committed one.

Julia tests do not need Lean. `test/test_mini_kernels.jl` includes
`test/helpers_lean_operators.jl`, which reads the committed fixture. To run it from the
repository root:

```sh
julia --startup-file=no --project=. test/test_mini_kernels.jl
```

## Model and source correspondence

`JustRelax/Grid.lean` models one axis with 0-based indices (Lean `i` is Julia `i + 1`). A grid
of `n` cells has nodes `x 0 < … < x n` (`StrictNodes x n`), over any field with a strict linear
order.

| Lean | Julia |
| --- | --- |
| `width x i = x (i+1) - x i` | `di.vertex[1][i+1]` (`diff(xvi[1])`) |
| `center x i` | `xci[1][i+1]`, the midpoint of the cell |
| `cdist x j = center x (j+1) - center x j` | `di.center[1][j+1]` (`diff(xci[1])`) |
| `dxi x v i` | `_d_xi(A, _di.vertex[1][i+1], i+1, j)`: node values to cell `i` |
| `dxa x p j` | `_d_xa(A, _di.center[1][j+1], j+1, j)`: cell values to interior node `j+1` |
| `div2 x y u v i j` | `div(u, v, _di.vertex[1][i], _di.vertex[2][j], i+1, j+1)` |
| `pdist x n j` | `di.center[1][j+1]`; entry `n` is the seam, `(width 0 + width (n-1)) / 2` |
| `dxaw x p n j` | `_d_xa_wrap(A, _di.center[1][j+1], j+1, j)`: cell values to face `j+1`, wrapping onto cell 1 |

The spacing each operator receives is the one the 2D Stokes kernels pass
(`src/stokes/VelocityKernels.jl`): `compute_∇V!` and `compute_strain_rate!` call `_d_xi`
with `@dx(_di.vertex, i)`, and the `Vx` update of `compute_V!` calls `_d_xa` with
`@dx(_di.center, i)`. Both multiply the difference by the stored inverse spacing, as the model
does. The `y` operators (`_d_yi`, `_d_ya`) are the same model along the second index.
`div2` composes `dxi` independently on x and y face velocities, matching
`src/MiniKernels.jl`. `div2_affine` proves exact cell divergence for arbitrary
strictly increasing tensor-product nodes. The Julia bridge checks production `div`
on every cell of the rational fixture grids in Float32 and Float64, including the
grid endpoints and asymmetric affine components.

## Properties

| Theorem | Guarantee |
| --- | --- |
| `width_pos`, `cdist_pos` | Cell widths and interior center-to-center distances are positive. |
| `dxi_affine` | `dxi` of `a + b x` is `b` in every cell. |
| `dxa_affine` | `dxa` of `a + b · center` is `b` at every interior node. |
| `dxi_telescope` | `Σ_i width_i · (dxi v)_i = v n - v 0`. |
| `summation_by_parts` | On `n + 1` cells, `Σ_i width_i (dxi v)_i p_i = v(n+1) p_n - v_0 p_0 - Σ_j cdist_j v_(j+1) (dxa p)_j`. |
| `pdist_seam` | The seam entry of `pdist` is the distance from the last cell center to the first one translated by the domain length (the periodic ghost center). |
| `pdist_pos` | Every `pdist` entry, seam included, is positive. |
| `periodic_summation_by_parts` | If `v(n+1) = v_0`, `Σ_i width_i (dxi v)_i p_i = -Σ_j pdist_j v_(j+1) (dxaw p)_j` over all `n + 1` faces, with no boundary term. |

`summation_by_parts` states `dxi = -dxaᵀ` in the inner products weighted by cell width (cells)
and by center-to-center distance (interior nodes), up to the boundary term. With these weights
the identity holds on every nonuniform grid; no other spacing choice is needed. The periodic
identity holds for any positive seam weight, so `pdist_seam`, not adjointness, is what fixes the
seam spacing.

## Reference cases

`ExportOperators.lean` evaluates `dxi` and `dxa` over exact rationals on four nonuniform
grids (geometric stretching, local refinement, irregular spacing, two cells) and three fields
(affine, quadratic, cubic), giving 12 cases, and also lists `pdist` and `dxaw` on every face.
The Julia test builds the production `Geometry` from the node coordinates in `Float32` and
`Float64`, checks `di.center` against `pdist`, applies `_d_xi`, `_d_yi`, `_d_xa`, `_d_ya`,
`_d_xa_wrap` and `_d_ya_wrap` with the spacing the kernels use, and compares with an absolute tolerance
scaled by precision, value magnitude, and the smallest spacing. That tolerance is a test
bound, not a proved rounding bound.

When an operator or its spacing changes intentionally, update the model, regenerate the
fixture, and review its diff.

## Stencil averages

`JustRelax/Averages.lean` models the arithmetic (`arith`) and harmonic (`harm`) means of
`src/MiniKernels.jl` over any finite stencil; its header maps each 2D/3D `_av*` and `_harm*`
helper to a stencil size (2, 4 or 8 cells).

| Theorem | Guarantee |
| --- | --- |
| `arith_const`, `harm_const` | Both means of a constant are that constant. |
| `card_sq_le_sum_mul_sum_inv` | `n² ≤ (Σ a)(Σ 1/a)` for positive `a` (AM–HM without square roots). |
| `harm_arith_bounds` | `min ≤ harm ≤ arith ≤ max` for positive values. |
| `corner_average_bilinear` | The four-corner average of a bilinear field is its value at the cell center, on any nonuniform cell. |
| `center_average_affine_error` | The unweighted average of two neighboring cell centers misses an affine field `a + b x` at the node between them by `b (width (j+1) - width j) / 4`. |

`ExportAverages.lean` writes seven stencils of 2, 4 and 8 positive rationals, including
contrasts of up to 10⁹, with their exact means to `test/fixtures/lean_averages.tsv`.
`test/helpers_lean_averages.jl` tiles each stencil periodically so every 2D and 3D helper
of that stencil size sees exactly those values, and compares in `Float32` and `Float64` with
a relative tolerance of `4 n eps`.

## Wall ghosts and plane strain

`JustRelax/Ghosts.lean`: with the ghost mirrored across the wall (`ghost_centers`,
`src/grid/Grid.jl`) and set to `-v1`, the linear no-slip profile vanishes at the wall and the
ghost difference is its exact wall gradient on any spacing (`no_slip_wall_value`,
`no_slip_wall_gradient`); the mirror position is also necessary (`no_slip_needs_mirror`). A
free-slip ghost gives zero wall gradient. `plane_strain_zz` shows the 2D deviatoric strain rate
(`∇V/3` subtracted) has out-of-plane component `-(εxx + εyy)`, the one GeoParams'
`second_invariant(xx, yy, xy)` reconstructs. `test_bc_kernels2D` checks the production
no-slip wall values on a nonuniform grid.

## Gershgorin estimates

`JustRelax/Gershgorin.lean`: `eigenvalue_norm_le_row_sum` (from mathlib's Gershgorin circle
theorem) bounds every eigenvalue of `D⁻¹ A` by some row's estimate `λ`. `assembled_row` shows
the 1D normal-stress row `dxa(η dxi v)` on a nonuniform axis has neighbor coefficients
`η_E / (cdist · width_E)` and `η_W / (cdist · width_W)`, whose sum `dRow` is the production
diagonal of `_Gershgorin_Stokes{2,3}D_SchurComplement!`; `row_abs_sum` gives `λ = 2` for it.
`row_spacing_underestimates` exhibits a grid on which a diagonal built from the row spacing
alone makes the true scaled row sum `9/4` exceed the estimate. The Julia tests
`test_dyrel_kernels` (2D closed form on a stretched grid) and `test_dyrel_kernels_3D`
(assembled-operator row sums on a stretched grid) check the production kernels.

## Variational hydrostatics

`JustRelax/Hydrostatic.lean` models the `Vy` momentum rows of a column under a flat free
surface that fills a fraction `f` of its cell. Weighting the body force by the face fraction
`ϕ.Vy`, as `_face_body_force` (`src/variational_stokes/MiniKernels.jl`) does, gives the exact
deep pressure whether the cut cell's pressure is solved or pinned (`face_weights_active`,
`face_weights_pinned`). The average of the cell weights is exact only while the cut cell is
solved (`cell_weights_active`) and short by `ρ g h f / 2` once it is pinned
(`cell_weights_pinned`); a mixture density counts the rock fraction twice
(`mixture_density_active`). `test_variational_free_surface` (section B) and
`test_variational_dyrel` (hydrostatic cut cells) check the production column.

## Air exclusion from material averages

`JustRelax/AirPhase.lean` models `viscosity_phase_ratio` (`src/rheology/Viscosity.jl`), which
the variational solvers apply to every phase average: `renorm` sets the air fraction to zero
and divides the rest by the rock fraction. The corrected fractions sum to one (`renorm_sum`),
the corrected average is the rock-only weighted mean (`mix_renorm`), the rock's own value in a
cell of one rock phase and air (`mix_renorm_pair`), and lies between the rock values
(`mix_renorm_bounds`), so no air property reaches a cut cell. Mixing the air in instead leaves
the returned stress outside the yield surface by `(1 - f) (τ - τy)`
(`mixed_stress_overshoot`, `mixed_stress_outside_yield`), scales `ΔPψ` and `α` by the rock
fraction (`mixed_dilution`), and, once the operator weights the cell by `ϕ` again, counts that
fraction twice (`double_count`). For the Gershgorin bound, `ηve_ratio` gives the factor
`1 + η / (G dt)` by which a diagonal built from `η` (the air's `G = ∞`) exceeds one built from
the rock's `ηve`. `test_variational_dyrel` (mixed rock–air grids) and `test_cap_tensile_grid2D`
(DYREL return mapping with air) check the production kernels; the air-mixed branches of the
Lean statements are the `air_phase = 0` cases of those tests.

## Conduction

`JustRelax/Conduction.lean`: the width-weighted flux divergence telescopes to the net boundary
flux (`budget`), so no-flux walls and a periodic seam whose two copies carry the same flux
conserve heat, and prescribed fluxes change it by exactly their difference. With fluxes
`-k · dxa T` (`pdist` at the seam) and `k ≥ 0` the scheme is dissipative (`no_flux_dissipates`,
`periodic_dissipates`). `test_diffusion2D` checks that the production seam copies agree at the
`pdist` spacing.

## Return mapping

`JustRelax/ReturnMapping.lean` models `compute_dτ_pl` on the second invariant. The relaxed
multiplier has the single fixed point `F / (dτ_r η + η_reg + volume)` (`fixed_point`) and stays
nonnegative (`relaxed_nonneg`). There the corrected stress exceeds the yield stress by exactly
`(η_reg + volume) λ` (`consistency`) and keeps the trial direction (`no_overshoot`); it reaches
zero stress only when `τy = η_reg + volume = 0`. `test_stokes_kernels2D` checks both the
unregularized and the regularized fixed point.

## Tensile cap

`Cap.lean` models the cap geometry of `GeoParams.compute_tensile_cap` used by
`src/rheology/CapReturnMapping.jl`. The junction lies on both the cone and the circle, and their
gradients agree there (`junction`). Along the whole switching ray from the cap center through the
junction the two yield branches give the same value (`yield_continuous_on_switch`), and the two
flow branches the same coefficients `Aτ = 1/2`, `Ap = sin Ψ` (`flow_continuous_on_switch`), so
the branch selectors switch without a jump. Hydrostatic tension returns in closed form,
`λ = a (pT - P) / (ηvp + Kb dt a b)`, onto `F = ηvp λ` with `λ ≥ 0` (`hydrostatic`).
`test_cap_return_mapping` sweeps arcs across both switches and checks the closed form for dilatant
flow.

## WENO5

`Weno.lean` models the face reconstruction of `src/advection/weno5.jl` with the constants of
`src/types/constructors/weno.jl`, reading point values as cell averages. Each upwind candidate
reproduces a quadratic at the face (`candUp_quadratic`) and the ideal weights reproduce a quartic
(`ideal_quartic`). Because the nonlinear weights are convex (`betas_nonneg`, `alphas_pos`,
`weights_convex`, for both variants), the flux difference translates quadratic point values
exactly with any weights per face (`quadratic_derivative_exact`); higher degrees are exact only
when the weights are ideal. The downwind reconstruction mirrors the upwind one
(`down_mirrors_up`). `test_weno5_kernels` checks the quartic, the mirror and the weights.

## Principal stresses

`PrincipalStress.lean` models the 2D `principal_stresses_eigen!` (`src/stokes/PrincipalStresses.jl`),
with Julia's `atan(y, x)` read as `Complex.arg`. `σ1 = a + b` and `σ2 = a - b` are the roots of
the characteristic polynomial (`charpoly`), ordered (`order`), with the tensor's trace and
determinant (`trace`, `det`). The angle satisfies `b cos 2θ = (τ11 - τ22)/2` and
`b sin 2θ = τ12`, including the isotropic case `b = 0` (`twoθ_spec`), so `e1` and `e2` are the
eigenvectors of `σ1` and `σ2` (`eigvecs`). `test_stokes_kernels2D` compares the production
kernel with `LinearAlgebra.eigen`.

## Stress rotation

`Rotation.lean` models the GeoParams 0.10 rotations that `rotate_stress_particles!`
(`src/stress_rotation/stress_rotation_particles.jl`) calls. In 2D, `tensor_rotation` is the
conjugation `R τ Rᵀ` by a counterclockwise rotation (`rot2_eq_conj`), which keeps the trace,
determinant and `τxx² + τyy² + 2τxy²` (`rot2_invariants`). With `θ = ω dt` and the vorticity
`ω = (∂x Vy - ∂y Vx)/2` of `compute_vorticity!`, its rate at `dt = 0` is the Jaumann rate `Wτ - τW`
(`rot2_jaumann`), which fixes the sign convention. In 3D the Euler–Rodrigues matrix of a unit axis
is orthogonal (`rodrigues_orthogonal`), so the trace, `tr τ²` and determinant are preserved
(`conj_invariants`). About the `z` axis it reduces to the 2D rotation (`rot3_z_reduces`). Passing
`2ω` makes its angle and axis those of the 2D rotation by `ω dt` (`rot3_angle_matches_2D`).
`test_stress_rotation2D` and `test_stress_rotation3D` check the production kernels.

## Stokes saddle point

`Stokes.lean` lifts `summation_by_parts` to 2D tensor-product grids. Cells are weighted by area,
`Vx` faces by `cdist x · width y` and `Vy` faces by `width x · cdist y`. When the normal
velocity vanishes on all walls (free slip or no slip), the cell divergence `div2` against `P`
equals minus the face velocities against the pressure gradient `dxa` (`grad_div_adjoint`). With
`x` periodic it does the same with `pdist` and `dxaw` across the seam
(`grad_div_adjoint_periodic`). The discrete divergence is therefore the negative adjoint of the
pressure gradient, and the Stokes saddle-point operator is symmetric on any nonuniform grid.

## Viscosity relaxation

`Continuation.lean` models `continuation_log` (`src/Utils.jl`), the weighted geometric mean
`exp((1 - ν) log x_old + ν log x_new)`. It is positive (`cont_pos`). It returns `x_old` at
`ν = 0` and `x_new` at `ν = 1`, the value of the `isone(ν)` shortcut (`cont_zero`, `cont_one`).
It moves monotonically from `x_old` toward `x_new` as `ν` grows (`cont_mono`, `cont_anti`), so
for `ν ∈ [0, 1]` it never leaves the interval between them (`cont_between`). Julia's `clamp`
then keeps the viscosity in the cutoff (`clampJ_mem`), as `src/rheology/Viscosity.jl` relies on.

## DYREL step stability

`Dyrel.lean` models `damped_update_V` on one eigenmode `λ` of `D⁻¹A` (written `μ`, since `λ` is
a Lean keyword), with `α` and `β` from `_update_α_β!`. Every eigenvalue of the step is a root of
`z² - (1 + α - β dτ λ) z + α` (`eig_charpoly`). A Jury criterion (`jury`) then gives modulus
below 1 whenever `c, dτ, λ > 0` and `λ dτ² < 4` (`stable`). For `λ dτ² > 4` there is a real
eigenvalue below `-1` (`unstable`). The step `dτ = 2 CFL/√λmax` of `_update_dτV_α_β!` meets the
condition for every `0 < λ ≤ λmax` when `CFL < 1` (`cfl_condition`), and `λmax` bounds `λ` by
`eigenvalue_norm_le_row_sum`. The argument is modal: it assumes one `dτ` and one `c` for the whole
operator, while the solver uses per-node values. `test_dyrel_kernels` builds the step from the
production `update_dτV_α_β!` and `damped_update_V` and checks the spectral radius on both sides
of `λ dτ² = 4`.

## Adjoint

`Adjoint.lean` covers the three identities the DYREL adjoint (`src/DYREL/adjoint/`) relies on.
`gradient`: if `A u = f`, `Aᵀ ψ = g` and the perturbed state solves `(A + δA) u' = f + δf`,
then `g·(u' - u) = ψ·(δf - δA u')` exactly; to first order this is the material gradient
`ψᵀ(∂f/∂p - ∂A/∂p u)` of `sensitivities_adjoint.jl`. `implicit_step`: if `x(θ)` is a root of
`r(x, θ) = 0` with invertible `∂ₓr`, the step `x₀ - (∂ₓr)⁻¹(r(x₀, θ) - r₀)` of
`cap_return_mapping`, with `x₀`, `(∂ₓr)⁻¹` and `r₀` from the inactive Newton solve held fixed,
has the derivative of the root, `-(∂ₓr)⁻¹ ∂θr`. The theorem assumes an exact root; the solver's
Newton tolerance is not covered. `relaxed_fixed_point` and `frozen_relaxed_step`: the relaxed
multiplier update `λ ← (1 - ω) λ + ω G(θ)` converges to `λ = G(θ)` with derivative `G'`, while
one update differentiated with the old `λ` held fixed gives `ω G'`; hence the adjoint
differentiates with `λ_relaxation = 1`. `test_adjoint_dot_product.jl` and
`test_adjoint_gradients*.jl` check the production pullbacks and gradients numerically.

## Adjoint parallel reverse

`AdjointKernels.lean` checks that the one-launch reverses of `src/DYREL/adjoint/` cannot race.
`color_groups` of `reverse_colored!` puts every point in exactly one color (`color_partition`).
Two points of one color touch different cells: their clamped stencils `{k - 1, k}`
(`race_free_clamped`, `_clamped_index`) and, for any offset, their stencils wrapped onto `m`
periodic cells (`race_free_periodic`), for every `n ≤ m + 1` points (`periodic_prefix_fits`);
the 2D colors are products (`product_disjoint`). `old_coloring_races` is the coloring before
the periodic adjustment, which put vertices 1 and 3 of 3 periodic cells in one color.
The boundary reverse of `enzyme_flow_bcs!` launches every boundary point at once. Assignments
`V[d] ← a V[s]` commute when neither writes what the other touches (`assign_comm`), which holds
when each array keys its entries by one coordinate equal to the point index (`keyed_comm`):
free slip, no slip and periodic boundaries in one direction. Periodic boundaries in both x and
y key `Vx` both ways, and two corner assignments of one launch do not commute
(`doubly_periodic_races`). The model covers index sets, not the Enzyme code itself.
## Adiabatic heating

`Adiabatic.lean` models `adiabatic_heating!` (`src/thermal_diffusion/DiffusionPT_kernels.jl`)
along one axis: `α ((P - P0) / Δt + u ∂P/∂x)`, with `u` the mean of the cell's two face
velocities and `∂P/∂x` from `advected_pressure`, whose spacings are `pdist`. The three-point
difference is exact for a quadratic at the middle point for any two positive spacings
(`d3_quadratic`). On the grid this makes the gradient exact for a pressure quadratic in the cell
centers in every interior cell (`grad_interior`) and, on a periodic axis, in both seam cells when
the wrapped neighbor is translated by the domain length (`grad_seam_first`, `grad_seam_last`).
At a non-periodic boundary the one-sided difference is exact for an affine pressure
(`grad_wall`). The face mean is exact for an affine velocity (`faceMean_affine`). Where the
gradient is exact, the heating term equals `α DP/Dt` at the new time for a pressure affine in
time (`heating_exact`). In 2D and 3D each axis is this model with the transverse indices fixed.
`test_thermal_kernels2D` checks the production kernel on uniform and nonuniform grids, including
the periodic seam.

## Free-surface velocity boundary condition

`FreeSurface.lean` first models a closure that the solvers do not use, and shows that it is
unstable: `τzz := P` in the top cell, then `Vz_top = Vz_below + (divh/2 + 3τzz/(4η)) dz`, with the
Powell–Hestenes update `P ← P + γ RP`, `RP = -∇·V` for `ηb = ∞` (`src/DYREL/solver.jl`). The
top-cell divergence becomes
`3/2 divh + 3P/(4η)` (`topDiv_vzTop`). One update multiplies the top-cell pressure by
`1 - 3γ/(4η)` (`phStep_eq`), whose modulus exceeds 1 exactly for `γ > 8η/3`
(`one_lt_abs_gain_iff`). Between closed side walls the weighted top-row pressure is multiplied by
that factor on every pass and grows without bound, whatever the velocity solves return
(`weighted_sum_iterate`, `weighted_sum_unbounded`); for
`miniapps/DYREL3D/free_surface_stabilization/RayleighTaylor3D_DYREL.jl` at 16³ the factor is
`-802499` (`rt3d_gain`). The `rt3d_*_mode_*` theorems show a top-row velocity instability at
`CFL = 0.99` that is conditional on two inputs taken as given: the mode's Rayleigh quotient and
the row bound `2 + 2dx/dy + 2dx/dz`.

The closure of `src/boundaryconditions/free_surface.jl` takes `Vz_top = Vz_below - divh dz` from continuity and
`P_top = τzz + ρg (dz/2 + dt Vz_top)` from the momentum balance of the half cell above the cell
center, with `dt = 0` without stabilization; this is LaMEM's `open_top_bound` with the top unknowns
eliminated. The top cell is then divergence-free for every velocity field (`topDiv_vzTopC`), the
surface traction is zero (`halfCellRes_pTopC`), and the converged pressure differs from that of the
`τzz := P` closure by exactly the load (`phStep_fixed_iff`, `pTopC_sub_fixed_point`).

With the top closed (`free_surface = false`), each pass keeps the `A/γ`-weighted pressure sum,
`A` the cell volume, at its initial value, because the volume-weighted divergence of a closed box
sums to zero (`phPass_level`, `ph_level_fixed`, `closed_box_divergence_2D`,
`closed_box_divergence_3D`). The initial guess therefore sets the pressure level
(`ph_level_offset`); in the 3D Rayleigh–Taylor miniapp `init_P!` measures depth from the top of the
air, which leaves the 2.59 GPa offset of the closed-box runs. The closure pins the level: a column
whose pressure differences have zero vertical gradient and zero top value vanishes
(`column_pinned`).

Under the closure the top row's horizontal momentum equations see the free-slip deviatoric stress
plus `2η divh` (`sigmah_closure`), and the face below the top cell sees only the load
(`sigmaz_closure`). The closure's cell form is the BC-off cell form with `Vz_top` eliminated
(`cellForm_top`, `cellForm_top_2D`), symmetric and nonnegative (`topForm_symm`,
`topForm_nonneg`). Symmetry also needs zero shear stress on the surface vertices: with the
free-slip ghost `∂Vx/∂z = 0` they carry `ηs ∂Vz_top/∂x`, and the coefficients coupling a top-row
`Vx` and the `Vz` below differ unless `ηs = 0` (`rowX_mirror_vzb`, `rowZ_vx`,
`mirror_symmetric_iff`), while zero surface shear makes them equal (`rowX_zero_vzb`).

`Stokes3D.lean` sums the staggered 3D momentum operator by parts on a nonuniform tensor grid, and
`FreeSurface3D.lean` applies it to the closure (`pairing_eq`). With free-slip side walls, zero
shear on the surface, bottom wall stress `κ V` and the stabilization load `ρg dt Vz_top`, the
operator paired with any admissible test field is `-energy` (`closure_pairing`, with
`edge_family` for the three shear families). The energy is symmetric (`energy_symm`), nonnegative
(`energy_nonneg`) and, for `η, γ > 0`, zero only for the zero field (`energy_eq_zero`), so the
closure operator is symmetric positive definite, including with `dt ≠ 0` when `ρg dt ≥ 0`.
DYREL with per-node damping and the per-node steps `dτ_k = 2 CFL / √λ_k` contracts every mode of
such an operator when each `λ_k` bounds `Σ_j |A_kj| / D_k` (`dyrel_nodes_stable`, via
`quad_le_rowsum` and `Dyrel.jury`). For `γ ≥ 8η/3` in the top cells each closure entry is bounded
by the entry `src/DYREL/Gershgorin.jl` computes for that position (`normal_entry_le`,
`cross_entry_le`, `shear_entry_le`); `γ ≥ 2η` is not enough (`two_eta_insufficient`). Taken as
given: that the kernels compute the stresses `closure_pairing` assumes from the velocities, and
the identification of the grid energy with the matrix `A` of `dyrel_nodes_stable`.

`FSSA.lean` covers the free-surface stabilization term `θ dt (Vn min(∂n(ρg), 0) + Vh·∇h(ρg))` of
the normal momentum rows. For an interface inside the control volume of a face the normal part is
the exact change of `-av(ρg)` when the interface moves by `Vn dt` (`cvLoad_shift`). It adds
`θ fsDiag` to the diagonal (`res_eq`), the pseudo-time step with `free_surface_pseudotime` takes
it at the new velocity without moving the fixed point (`ptStep_implicit`, `ptStep_fixed_iff`), and
`apply_free_surface_diagonal!` stores the row bound of the stabilized row (`rowsum_update`,
`lam_le`). An unclipped gradient loses the diagonal once `dt ≥ a / G` where density increases
upward (`diag_nonpos_iff`); the clipped one keeps it (`diag_clip_pos`). The horizontal part raises
the absolute row sum by `θ dt Σ w |g|` (`horizontal_rowsum`). In a cut cell the face below the
surface cell carries the share `1 - f` of the density jump, and taking over the share of a face
above that is not a degree of freedom restores the whole jump (`face_below_share`, `handdown`).
One time step of a surface mode with relaxation rate `k` multiplies its amplitude by
`amp θ (k dt)` (`step_eq`): stable for every `dt` exactly when `θ ≥ 1/2` (`abs_amp_lt_one`,
`amp_le_neg_one`), sign-preserving for every `dt` only at `θ = 1` (`amp_neg_iff`, `amp_one_pos`),
second-order accurate only at `θ = 1/2` (`amp_expansion`), and slower than the exact decay at
`θ = 1` (`exp_lt_amp_one`).

## Enthalpy formulation

`Enthalpy.lean` models one cell of the enthalpy formulation of `heatdiffusion_PT!`
(`src/thermal_diffusion/`): the stored energy `ΔE` of `enthalpy_change`, the capacity
`max(secant, tangent, previous)` of `compute_pt_thermal_arrays!`, and the step
`T + dτ R / (1 + dτ c / Δt)` of the enthalpy `update_T!`.

| Theorem | Guarantee |
| --- | --- |
| `update_fixed_iff` | The update leaves `T` unchanged exactly when the residual vanishes. |
| `update_error`, `gain_mem` | In a cell with fixed fluxes and sources, the update multiplies the error by a gain in `[0, 1]` when the capacity bounds the secant slope `m` of `ΔE` toward the solution. |
| `no_overshoot` | Under that bound the update moves toward the solution without crossing it, for every pseudo-time step. |
| `contracts_iff` | The linearized update contracts for every pseudo-time step if and only if `m ≤ 2c`. |
| `capacity_contracts` | The `max` capacity always meets that condition with `m = ∂E/∂T`. |
| `secant_const`, `capacity_const`, `updates_agree` | With constant `ρ`, `Cp` and no latent heat, the capacity is `ρCp` and the enthalpy update equals the temperature-formulation `update_T!`. |
| `converged_budget` | When every residual vanishes, `Σ width · ΔE / Δt = Σ width · S` minus the net boundary flux. |
| `enthalpy_telescopes` | With constant `ρ`, the enthalpy changes of successive steps sum to the change over all of them, for any `h` and `ϕ`. |
| `tempStorage_path_dependent` | The temperature-formulation storage with `ρCp(T)` is not a function of state. |

The fluxes of a cell depend on its neighbors, so the cell-local theorems describe the update
with the neighbors held fixed, not the coupled iteration. `test_enthalpy_formulation2D` and
`test_enthalpy_formulation3D` check the production solver for energy conservation and for
agreement with the temperature formulation.

## Residual norms and stopping tests

`Residuals.lean` and `DyrelStop.lean` model the residual norms and stopping tests of the Stokes
solvers (`src/Utils.jl`, `src/DYREL/solver.jl`, `src/DYREL/solver_VS.jl`,
`src/stokes/Stokes2D.jl`). Residuals are vectors over a finite index set, masks are finite sets,
and the stencils are abstract. Two theorems are counterexamples: one shows why the viscosity
residual must count owned cells only, and one shows what APT's relative test accepts.

| Theorem | Guarantee or counterexample |
| --- | --- |
| `rms_eq_zero_iff`, `dyrelConverged_mono`, `dyrelConverged_eq_zero_iff` | A masked RMS norm is zero exactly when its residual vanishes on the counted entries; the combined DYREL test is monotone and zero exactly when every norm is. |
| `rms_congr`, `sumSq_union_zero`, `rms_empty_clamped`, `rms_const`, `rms_global_count` | Masked-out entries are ignored, and a uniform residual reads the same at any count or rock fraction. |
| `errV_invariant`, `errPt_invariant`, `viscRes_invariant` | The momentum, continuity and viscosity measures are invariant under a consistent change of units. |
| `owned_sum`, `rms_partition`, `owned_ranges_abut` | Owned-cell sums equal the single-rank value for any partition into ranks. |
| `preconditioned_raw`, `rms_preconditioned`, `inner_outer_gap`, `inner_contract` | `D·R` is the unpreconditioned residual; at fixed stress and `RP`, the inner residual equals the next outer one only for `pressure_relaxation = 1`. |
| `dyrel_eq_stokesError` | APT and DYREL measure the same normalized quantities. |
| `dyrelConverged_continuity`, `pressure_error`, `errPt_bound` | An accepted DYREL state has a continuity error below `ϵ` for every time step and resolution, which bounds its pressure error by `η κ ϵ V / (β² lx)`. |
| `stressScale_homogeneous_of_ref`, `nextRef_ge`, `nextRef_homogeneous`, `stressScale_floor` | The floor reference is the largest stress of the solve: it moves with the stress unit, never decreases, and keeps a positive floor for an iterate that decays to a zero solution. |
| `valueScale_uniform`, `valueScale_ge` | A rigid translation has the velocity scale of its speed; any field's scale bounds its largest magnitude. |
| `held_sum_double`, `viscosity_residual_decomposition` | Counterexample: a viscosity residual summed over every held cell counts the overlap on each rank holding it, so its mask must select owned cells. |
| `norm_trim_tiles_iff` | `norm_trim` tiles the domain across ranks only for an overlap of 2, which `solve_VariationalDYREL!` requires. |
| `apt_relative_accepts_any` | Counterexample: APT's relative branch accepts any absolute error once the first check is large. |

The "residual norms and stopping tests" testset in `test/test_Utils.jl` evaluates the RMS-norm,
scale, `stokes_error` and viscosity-residual guarantees on the production functions; the
partition, combined-test and inner-contract theorems have no Julia counterpart test.

## Trust boundary

The proofs certify the Lean definitions. The correspondence with Julia is checked by review
and, on selected inputs, by the fixture test. Not verified: floating-point rounding, Julia
or ParallelStencil code generation, GPU execution, MPI halo exchange, boundary-condition
ghost values, and the 2D/3D kernels beyond the operators listed above.
