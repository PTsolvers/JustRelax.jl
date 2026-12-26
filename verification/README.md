# Formal verification

This Lean project proves exact-arithmetic properties of the staggered finite-difference
operators of [`src/MiniKernels.jl`](../src/MiniKernels.jl) on nonuniform grids built by
[`src/grid/Cartesian.jl`](../src/grid/Cartesian.jl). It adds no Julia runtime dependencies.
Lean (`lean-toolchain`) and mathlib (`lakefile.toml`) are pinned; `lake-manifest.json` locks
transitive dependencies.

## Run

Install [elan](https://lean-lang.org/install/manual/), then from this directory:

```sh
lake exe cache get Mathlib.Algebra.BigOperators.Intervals Mathlib.Algebra.Order.Field.Basic Mathlib.Tactic.FieldSimp Mathlib.Tactic.LinearCombination Mathlib.Tactic.Linarith Mathlib.Tactic.Ring Mathlib.Algebra.BigOperators.Ring.Finset Mathlib.Algebra.Order.BigOperators.Group.Finset Mathlib.Tactic.Positivity Mathlib.LinearAlgebra.Matrix.Gershgorin Mathlib.Tactic.NormNum Mathlib.Analysis.SpecialFunctions.Log.Basic Mathlib.Analysis.Complex.Basic Mathlib.Analysis.SpecialFunctions.Pow.Real Mathlib.Analysis.SpecialFunctions.Complex.Arg Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv Mathlib.Analysis.Calculus.Deriv.Pow Mathlib.Analysis.Calculus.Deriv.Mul Mathlib.LinearAlgebra.Matrix.Trace Mathlib.LinearAlgebra.Matrix.Determinant.Basic Mathlib.Data.Matrix.Mul Mathlib.Tactic.FinCases Mathlib.Algebra.Order.Chebyshev Mathlib.Analysis.Matrix.PosDef Mathlib.Analysis.Matrix.Order Mathlib.LinearAlgebra.Matrix.Charpoly.Coeff Mathlib.LinearAlgebra.Matrix.Charpoly.Eigs Mathlib.Tactic.IntervalCases Mathlib.Algebra.BigOperators.Field Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds Mathlib.Analysis.Normed.Algebra.GelfandFormula Mathlib.Analysis.Matrix.Normed Mathlib.Analysis.Complex.Norm Mathlib.Tactic.SplitIfs Mathlib.Analysis.SpecialFunctions.Trigonometric.Chebyshev.RootsExtrema Mathlib.LinearAlgebra.Matrix.Kronecker Mathlib.Algebra.Order.Star.Real Mathlib.Order.Interval.Finset.Fin Mathlib.Tactic.Module
lake build
lake check
lake exe exportOperators > ../test/fixtures/lean_operators.tsv
lake exe exportAverages > ../test/fixtures/lean_averages.tsv
lake exe exportPreconditioners > ../test/fixtures/lean_preconditioners.tsv
lake exe exportOperators3D > ../test/fixtures/lean_operators_3D.tsv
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
a relative tolerance of `4 n eps`. The four-cell stencils also check the edge viscosities
`harm_clamped`, `harm_clamped_*` and, bitwise, `harm_inv_clamped_*` of
`src/stokes/StressKernels.jl`. The `valid-*` rows hold four-cell stencils with a validity mask
and `avValid` (`TrialStress.lean`); the helper compares them with `av_valid`,
`av_valid_yz`, `av_valid_xz` and `av_valid_xy` on a `RockRatio` whose masked cells have zero
rock fraction.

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
unregularized and the regularized fixed point. The theorems hold for any positive `dτ_r η`, so they
also cover `plastic_correction` (`src/rheology/CapReturnMapping.jl`), which the stress kernels
call with `η_ve` in its place; `TrialStress.lean` applies them to the trial stress.

## Trial stresses

`TrialStress.lean` models the trial stresses of the stress kernels: `visco_elastic`,
`visco_elastic_trial`, `trial_stress`, `trial_viscosity`, `_av_valid`
(`src/rheology/StressUpdate.jl`), the APT relaxation of `update_stresses_center_vertex_ps!` and
`edge_stress_APT!`, the edge viscosities `harm_clamped_*`, `harm_inv_clamped_*`
(`src/stokes/StressKernels.jl`), and the owner dissipation of `compute_shear_heating!`
(`src/thermal_diffusion/ShearHeating.jl`), with `g = inv(G dt)` as the Julia code takes it. A
mixed point has one trial: the viscosity `η` of the location (a harmonic phase mean) and the
arithmetic phase mean `Ḡ` of the shear modulus.

| Theorem | Guarantee |
| --- | --- |
| `ηve_pos`, `ηve_le`, `ηve_zero`, `ηve_le_Gdt`, `ηve_series` | `0 < η_ve ≤ η`, `η_ve ≤ G dt`, `η_ve = η` for `G = ∞`; `η_ve = η G dt / (η + G dt)` (`ηve_eq_airPhase`: the Gershgorin `ηve`). |
| `η_sub_ηve`, `Gdt_sub_ηve` | The distances to the viscous and elastic limits, `η² / (η + G dt)` and `(G dt)² / (η + G dt)`. |
| `trialViscosity_single`, `trialViscosity_nonneg` | `η / η_ve - 1 = η / (G dt)`; the `a = η inv(Ḡ dt)` of `trial_viscosity`, with `Ḡ = Gmix`, is nonnegative for nonnegative fractions and moduli. |
| `ηve_concave` | `η_ve` is concave in `G dt`: the `η_ve` of `Ḡ`, which the stress kernels and the Gershgorin `_ηve` share, is at least the mean of the phase values `η_ve,p`. |
| `aptStep_sub_target`, `aptFactor_mem`, `aptStep_fixed_iff`, `aptStep_iterate` | For `θ ≥ 0`, `a > -1` and fixed `ε_pl`, the APT step contracts toward `T - 2 (η / (1 + a)) ε_pl` by `θ / (θ + a + 1) < 1`; that target is its only fixed point, for every `θ`. |
| `aptTarget_trialViscosity`, `aptTarget_viscosityRatio` | With `a = η inv(Ḡ dt)` from `trial_viscosity` (equivalently `η / η_ve - 1`), the target is the return `T - 2 η_ve ε_pl`. |
| `owner_mean_uniform`, `reader_minus_owner` | The mean of four equal owners is the owner trial; a reader that multiplies the owners' strain rate by its own `η_ve,c` is off by `2 ε (η_ve,c - η_ve,w)`. |
| `readerRatio_eq`, `readerRatio_strictMono`, `readerRatio_bounds`, `reader_stress_Gdt` | For a reader with a longer Maxwell time than its owners, the ratio of the two rules grows strictly with `dt` from `G_c / G_w` toward `η_c / η_w`, and the reader's stress lies in `[G_c dt ε, 2 G_c dt ε]` while `G_c dt ≤ η_c`. |
| `avValid_all`, `avValid_none`, `avValid_eq_arith`, `avValid_bounds` | `_av_valid` is the plain four-cell mean when all cells are valid, zero when none is, and otherwise the mean of the valid cells, bounded by their extremes. |
| `zeroFill_mean` | A mean over four owners with zero at the masked ones is `n/4` times the mean of the `n` valid ones. |
| `dp_return` | With `λ = (T_II - C) / (η_ve + η_reg)` and `∂Q/∂τ = T / (2 T_II)`, for any positively homogeneous invariant: `τ_II = T_II - η_ve λ` and `F(τ) = η_reg λ ≥ 0`, zero for `η_reg = 0`. |
| `nonowner_trial_eq`, `nonowner_return_eq` | In a uniform field the trial tensor of a non-owner is the owner's, so any return mapping gives the same result at both. |
| `mixed_trial`, `mixed_equal_cohesion`, `mixed_cohesion_contrast` | The mixed-phase yielding cases of `test/test_trial_stress_contrast.jl` in exact rationals, each phase returning the common trial with its own cohesion: `Ḡ = 5/8`, `η_ve = 5/13`, `T = 20/13`; with `C = 3/5`, `λ = 61/25`, `τ = 3/5` (`η_vp = 0`) and `122/115`, `26/23` (`η_vp = 1/2`); with `C = (3/5, 9/5)`, `61/50`, `139/130` and `61/115`, `399/299`. |
| `averaged_parameters_differ` | A model the code does not use, one return with the phase-mean cohesion, ends `17/299` higher at `η_vp = 1/2`. |
| `owner_dissipation`, `owner_dissipation_nonneg`, `shearTerm_nonneg` | An owner whose stress satisfies `τ = T - 2 η_ve ε_pl` dissipates `2 τ (ε - ε_el) = τ²/η + 2 τ ε_pl`, nonnegative when `τ ε_pl ≥ 0`, and so does the mean over the owners. |
| `contrast_shear_heating`, `uniform_shear_heating` | The cases of `test/test_shear_heating.jl`: across a viscosity contrast the owner mean is `109/50` while the product of means is `-97/50`; uniform viscous fields heat by `39/4` (2D) and `24` (3D). |
| `harm4_eq_harmInv4`, `harm4_eq_harm`, `harm4_bounds` | The edge viscosity from values and from stored reciprocals is the same harmonic mean, between the minimum and the arithmetic mean. Bitwise equality in floating point is not proved. |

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

## Preconditioners

These modules cover the preconditioned velocity solve of `src/preconditioner/`. `S` is the diagonal
matrix of control volumes, `D` the diagonal of the solver and `A` the momentum operator. On a
nonuniform grid only `S A` is symmetric.

`Operator.lean` models the linear part of the 2D momentum residual with variable viscosity, the
penalty `γ_eff`, separate spacings per axis, wall ghosts, prescribed velocities, rock fractions,
eliminated rows and the vertical free-surface term. `S A` is a symmetric form of strain rates
(`energy`, `form_symm`), and every eigenvalue of `D⁻¹A` lies in `[0, 4]` (`form_le`,
`eigenvalue_le_four`). `D` is the one `Gershgorin.jl` and `Gershgorin_VS.jl` compute. It differs from
`diag(A)` next to walls and in cut cells, and the theorem allows for that. The horizontal
free-surface term `θΔt Vx ∂x(ρg)` is excluded: `S A` is not symmetric with it and no bound holds for
all density jumps, since on 2 by 2 cells every real number is an eigenvalue for some jump
(`advection_eigenvalue`). `nonsymmetric_eigenvalue` in `Jacobi.lean` bounds the shift by its row and
column sums.

`FSAI.lean` and `FSAIBound.lean` cover `M = Gᵀ G S` with the factor of `fsai_factor!`: the pivot is
positive (`pivot_pos`), a row satisfies `(G K)_{ij} = 0` on its off-diagonal pattern (`row_mul`) and
gives a unit diagonal of `G K Gᵀ` (`row_unit`). Here `K` is the matrix the factor is built from. Next
to a no-slip wall the operator has twice the wall entry of `K`, and `diag(G S A Gᵀ)` lies in `[1, 2]`
(`noslip_diag`). Every eigenvalue of `M A` is at most 4 (`FSAIBound.eigenvalue_le_four`), under the
conditions of the Jacobi bound and positive pivots.

`FSAIPivot.lean` writes the pivot as a sum of nonnegative terms (`pivot_eq`). It is zero iff the
unknown and the west and south neighbors it couples to are coupled to nothing else, including walls,
prescribed or eliminated neighbors and the free surface (`operator_pivot_eq_zero_iff`). The operator
is then singular (`operator_singular`). The converse fails: a larger isolated patch of rock is
singular with positive pivots.

In 3D the constant is 6 instead of 4 for both preconditioners. `Operator3D.lean` models the operator on
a wrapped tensor-product grid with walls, which covers periodic directions, and `Box3D.lean` writes it
out on a bounded box with the differences of `Grid.lean`. The bound is `max(4, 6 γ / (γ + 4/3 η))` over
the cells (`Operator3D.eigenvalue_le`), and 6 is the best constant for all penalties
(`Box3D.six_sharp`). With `γ = 20 η` and three cells per direction an eigenvalue is already above 4
(`Box3D.default_penalty`). `Gershgorin3D.lean` shows that the row sums of the solver bound the spectrum
too, and that they exceed 6 on anisotropic cells. `FSAIBound3D.lean` treats a factor whose rows hold a
node and its west, south and bottom neighbors, the factor of `fsai_factor3D!`, and gives the bound 6
(`FSAIBound3D.eigenvalue_le_six`) that its pseudo-time step uses. Neither bound covers the
horizontal free-surface term (`Box3D.advection_eigenvalue`). Without the third velocity component the
FSAI constant is 4 for any penalty (`FSAIBound3D.eigenvalue_le_four_planar`). `FSAIPeriodic.lean`
applies this to the 2D operator on a wrapped grid, one cell layer in z: the factor of `fsai_factor!`
on periodic axes, whose first row takes the last one as its west or south neighbor
(`FSAIPeriodic.eigenvalue_le_four`).

`FSSAShift.lean` bounds the effect of the horizontal free-surface term `E`, which the bounds above
leave out, on bounded 2D grids. The real parts of the eigenvalues of `D⁻¹(A − E)` move by at most
`ε = √(R K)/2` and the imaginary parts are at most `ε` (`eigenvalue_shift`), with `R` and `K` the
largest row sums of `|E|` over the diagonal for the vertical and horizontal velocity rows; for `M`
the shift is `χ ε` (`fsai_eigenvalue_shift`). If `δ = θ dt J √(ω (Lx² + Ly²/4)) / (4 η₀) < 1`, with
`J` the largest total horizontal jump of `ρg` along a cell row, every eigenvalue has a positive real
part (`eigenvalue_sector`, `fsai_eigenvalue_sector`); `critical_example` has eigenvalue 0 with only
this condition violated. The condition requires a positive viscosity in every cell.

`FusedUpdate.lean` models a pass that updates the velocity while later rows read it through `E`. Its
fixed points are those of the exact iteration for every traversal order (`fixed_iff_exact`), the
reported residual differs from the true one by `E` applied to the velocity change already made
(`resY_sub_exact`), and two traversal orders give different iterates (`sweeps_differ`). With the
stabilization on, the solver therefore updates the horizontal velocities after the pass
(`update_horizontal_V!`), which is the exact iteration.

`MirrorSymmetry.lean` shows that an iteration whose preconditioner commutes with a reflection keeps a
mirror-symmetric problem symmetric (`run_symmetric`, `jacobi_symmetric`), so only eigenvalues with a
symmetric eigenvector set its rate (`symmetric_rate`). The factor of `M` does not commute with the
reflection of a 2×2 grid (`fsai_breaks_symmetry`); the average `(M + P M P)/2` does and stays positive
definite (`avg_commute`, `avg_posDef`).

`Decomposition.lean` shows that one exchange of `S R` per iteration is enough for `z = Gᵀ G S R` on several
ranks, if the forward pass runs one row into the east and north halo (`fsai2_one_exchange`), and that the
south-east and north-west corners of the halo are needed (`fsai2_corner_SE_necessary`,
`fsai2_corner_NW_necessary`).

`BPX.lean` treats the preconditioner `M = (F + Σ P_ℓ B_ℓ P_ℓᵀ) S` of `BPX()`, with a positive definite fine
level `F` and positive diagonals `B_ℓ`; the solver takes the inverse diagonal of `S A` for `F`.
`BPXTransfers.lean` holds the 1D interpolation tables, with walls, nonuniform spacing and a merged last cell,
and proves on uniform grids that the restriction is the transpose of the prolongation (`RVx_eq_transpose`,
`RVy_eq_transpose`). `BPXBound.lean` bounds `λmax` without an eigenvalue iteration; the bound is several
times the true value, so the solver estimates `λmax` with Lanczos steps instead. That the estimate lies above
`λmax` is tested, not proven. The BPX part of `Decomposition.lean` gives the halo exchanges that several
ranks need (`bpx_partition_independent`, `bpx_overlap_independent`).

`BPXPeriodic.lean` covers the interpolation tables of a periodic axis (`periodic_axis_rows`) with an even number
`2n` of fine cells or faces, the seam last. Faces and cells share one table that wraps the coarse indices into
`1, …, n`; the coarse centers continue across the seam translated by the domain length. For any fractions and
`n ≥ 2` the restriction is the transpose of the prolongation (`cyclicChild_eq`, `Rcyc_eq_transpose`), also in 2D
with any mix of periodic and bounded directions (`kronecker_eq_transpose`). On any grid with increasing vertices
the weights lie in `[0, 1]` and every row adds to 1 (`ptCell_mem`, `rowSum_cyclic`, `cyclicCells_substochastic`,
`cyclicFaces_substochastic`); on a uniform grid the cell weights are 3/4 and 1/4, the seam rows included
(`ptCell_uniform_odd`, `ptCell_uniform_even`). `BPXPeriodic.bpx_eigenvalue_le` is the bound of
`BPXBound.bpx_eigenvalue_le` on the doubly periodic grid of `FSAIPeriodic.lean`. The mass, stiffness and mean
tables of `periodic_axis_rows`, which build the coarse diagonals, are not covered.

`BPX3D.lean` covers the transfers of `src/preconditioner/bpx3D.jl`. Every 3D stencil `table_sum(A, x, y, z)` is
the product of three of the 1D tables above, one per axis, and applies their Kronecker product
(`stencilSum3_eq_mulVec`). The restriction is the transpose of the prolongation (`kronecker3_eq_transpose`),
and the rows of the prolongation are nonnegative and add to at most 1 (`kronecker3_substochastic`), whenever
this holds along each axis: for any mix of periodic and bounded axes, with or without a merged last cell.
`BPX3D.bpx_eigenvalue_le` is the bound of `BPXPeriodic.bpx_eigenvalue_le` on the wrapped 3D grid of
`Operator3D.lean`, with the constant 6 of `FSAIBound3D.eigenvalue_le_six` for a fine level with the FSAI factor.
`BPX3D.bpx_overlap_independent` gives the halo exchange of `Decomposition.bpx_overlap_independent` for any number
of axes and every velocity component; the reach it assumes is proven for the tables of a uniform bounded grid
(`restrict_dependsOn`, `prolong_dependsOn`). `BPX.lean`, `BPXBound.lean` except for `BPXBound.bpx_eigenvalue_le`, and
`BPXDiagonal.lean` except for its statements about tables make no assumption on the dimension. The coarse
coefficients and diagonals of `bpx3D.jl` are not covered.

`BPXDiagonal.lean` covers two rules of `bpx_diagonal!`. The part `e ≥ 0` of the fine diagonal that the
coefficients of the levels miss is restricted with the weights of `P`, not with their squares. The result
bounds the energy `Σ e v²` of every interpolated `v` over any number of levels (`energy_extra_le`), because
the rows of `P` are nonnegative and add to at most 1. The interpolation tables satisfy this on any grid with
free-slip or no-slip walls (`coordFaces_substochastic`, `coordCells_substochastic`, and the merged variants).
For the links to rows without an unknown, this `e` covers the energy of cutting off the shape of a coarse
unknown (`cut_shape_energy_le`), which has a single velocity component. The second rule gives some coarse rows
no correction. This keeps `M S⁻¹` positive definite and does not raise `λmax(M A)` (`dropped_posDef`,
`eigenvalue_le_of_dropped`), and the remaining rows alone enter the bound of `λmax`
(`eigenvalue_le_of_dominated`). A comparison of diagonals enters that bound with the number `m` of coarse
unknowns that a square of the energy touches (`eigenvalue_le_of_diagonal`); without this factor the statement is
false (`diagonal_not_sufficient`).

`RankIndependence.lean` states when a stencil evaluated per MPI rank on exchanged halos equals the
one-rank result on the points a rank owns (`rank_independent_iff`), with the exact halo widths
(`exch_correct_iff`) and corner values from exchanging one axis after the other (`exch2_corner`). The
horizontal free-surface gradient is right exactly when the local and global wall predicates agree
(`faceGrad_wall_iff`); computing it with the local predicate differs across a rank boundary
(`fssa_default_wrong`, `fssa_vertical_wrong`). The extension of the velocity into the air reads the four
direct neighbors and is complete after one pass (`extend_idem`, `extend_ranks`). The model is 2D.

| Theorem | File | Guarantee |
| --- | --- | --- |
| `support_bound`, `support_bound_eigenvalue` | `Jacobi` | A sum of squares with at most `m` entries each is at most `m` times its diagonal. |
| `jacobi_charpoly` | `Jacobi` | All eigenvalues of `D⁻¹A` are real and positive if `S A` is positive definite. |
| `weighted_rayleigh_eigenvalues` | `Jacobi` | `xᵀSAx / xᵀSDx` stays inside the spectrum of `D⁻¹A`. |
| `unweighted_rayleigh_counterexample`, `missing_volume_weight_counterexample` | `Jacobi` | Without the weight `D`, or without `S`, the quotient can leave the spectrum on both sides. |
| `fsai_charpoly` | `FSAI` | All eigenvalues of `M A` are real and positive for every invertible `G`. |
| `multilevel_posSemidef`, `multilevel_posDef_of_fine` | `BPX` | `Σ P_ℓ B_ℓ P_ℓᵀ` is positive semidefinite, and positive definite together with a positive definite fine level. |
| `multilevel_posDef` | `BPX` | The same for a diagonal fine level, the case of the solver. |
| `energy_restrict_le`, `energy_extra_le` | `BPXDiagonal` | `Pᵀ diag(e) P ⪯ diag(Pᵀ e)` for `e ≥ 0` and rows of `P` that are nonnegative with a sum of at most 1, over one or any number of levels. |
| `kronecker3_eq_transpose`, `kronecker3_substochastic` | `BPX3D` | Transposed 1D transfers give transposed 3D transfers, and 1D weights that are nonnegative with row sums of at most 1 give such 3D weights. |
| `BPX3D.bpx_eigenvalue_le` | `BPX3D` | `λmax(M A) ≤ 6 + Σ m_ℓ ρ_ℓ` in 3D with an FSAI fine level, for periodic and bounded axes. |
| `BPX3D.bpx_overlap_independent` | `BPX3D` | With an overlap of 2 and one residual exchange per level, every rank computes the global correction, in any dimension. |
| `squared_weights_underestimate` | `BPXDiagonal` | Over two levels, squared weights give 5/16 for an energy of 9/16. |
| `eigenvalue_le_of_dominated` | `BPXDiagonal` | `λmax(M A) ≤ φ + Σ κ_ℓ` if `S A ⪯ φ diag(d)` and `P_ℓᵀ S A P_ℓ ⪯ κ_ℓ diag(c_ℓ)` on the rows with a correction. |
| `eigenvalue_le_of_diagonal` | `BPXDiagonal` | The same with `κ_ℓ = m_ℓ ρ_ℓ` if `(P_ℓᵀ S A P_ℓ)ᵢᵢ ≤ ρ_ℓ c_ℓᵢ` in these rows. |
| `dominated_of_rowSum` | `BPXDiagonal` | The same `κ_ℓ` from absolute row sums, `Σⱼ abs((P_ℓᵀ S A P_ℓ)ᵢⱼ) ≤ κ_ℓ c_ℓᵢ`. |
| `eigenvalue_le_of_dropped` | `BPXDiagonal` | Setting entries of the coarse inverse diagonals to zero does not raise `λmax(M A)`. |
| `momentum_stable_iff` | `Accelerated` | For constant `0 ≤ m < 1` a mode `μ` is stable iff `0 < β μ < 2 (1 + m)`. |
| `solver_step_stable` | `Accelerated` | The step from `Λ = μmax` with `0 < CFL < 1` is stable for every mode. |

Not proven: convergence with the iteration-dependent momentum `(k-1)/(k+2)` and its restarts, any
condition number, and a positive lower bound on the pivots.

Also not proven: that the coarse diagonals of `BPX()` satisfy the hypothesis of `eigenvalue_le_of_diagonal`
with a moderate `ρ_ℓ`. They come from averaged coefficients, whose energy no theorem compares with that of the
fine grid. Only the resulting `λmax` is measured: in the tested models its Lanczos estimate is at most about 6
with a global penalty, and 8 to 9 with a local one on 128 × 128 cells. The proven bound adds up over the levels
and does not explain values this small.

`Reference.lean` holds computable rational versions of the operator, the diagonal, the factor and its
application, each proven equal to the real definition the theorems above are about (`rowX_cast`,
`rowY_cast`, `advection_cast`, `diagX_cast`, `diagY_cast`, `gSq_cast`, `coupling_cast`, `applyM_cast`,
`applySA_cast`). `opCoeffs` and `diagCoeffs` build the coefficients from viscosity, `G dt`, penalty, rock
fractions and `ρg`; they satisfy the hypotheses of the eigenvalue bounds (`opCoeffs_nonneg`,
`opCoeffs_le`). That these two follow the Julia kernels, masks included, rests on the reference data only.

`ExportPreconditioners.lean` evaluates them on 23 problems of 4×4 to 8×6 cells with random nonuniform
spacings, viscosities (contrast up to 7680) and penalties: all 16 combinations of free-slip and no-slip
walls, prescribed velocities, a density load with free-surface stabilization, and rock fractions with cut
cells and eliminated rows. The square root of the factor is avoided by exporting `g²`, `g·gW` and `g·gS`;
`M r` and `M A V` are rational. `test/test_preconditioner_reference.jl` runs the production kernels on
these inputs, which `Float64` holds exactly, and compares with a relative tolerance of `1e-13`, scaled by
the sum of the absolute terms of an entry and by the cancellation in the pivot. The `transfer-*` rows hold
prolongation matrices of `BPXTransfers.lean` and `BPXPeriodic.lean` for 2 to 4 coarse cells or faces, which the
test compares with the tables of `BPX()`. The `transfer3D-*` rows hold the 3D prolongation matrices of the three
velocity components (`Px`, `Py`, `Pz`) between 4, 5 and 6 cells and 2, 2 and 3: one periodic nonuniform axis, one
nonuniform axis with a merged last cell and one uniform axis, in three orders. `test/test_preconditioner_reference_3D.jl`
compares them with the matrices of `bpx_prolong!` and `bpx_restrict!`, probed with unit vectors.

`Reference3D.lean` holds the rational versions for the 3D `Jacobi` iteration: the rows of the operator
(`rowX_cast`, `rowY_cast`, `rowZ_cast`, `advection_cast`), the diagonal (`diagX_cast`, `diagY_cast`,
`diagZ_cast`) and the row sums behind the pseudo-time steps (`sumX_cast`, `sumY_cast`, `sumZ_cast`), each
equal to the definition in `Box3D.lean` or `Gershgorin3D.lean`. `abs_advection_le` shows that the row sum
of the horizontal free-surface term bounds that term. The coefficients (`opCoeffs`: harmonic edge
viscosities, `G dt`, penalty, rock fractions and masks, `ρg`) satisfy the hypotheses of the eigenvalue
bounds (`opCoeffs_nonneg`); that they follow the Julia kernels rests on the reference data only.

`ExportOperators3D.lean` evaluates them on 14 problems of 36 to 64 cells with random nonuniform
spacings, viscosities and penalties: each no-slip wall on its own, all walls free-slip, all no-slip, a
density load with free-surface stabilization, and rock fractions with cut cells and eliminated rows.
It also writes the 3D FSAI factor with the pattern {self, W, S, B} (`g²`, `g·gW`, `g·gS`, `g·gB`),
`M r`, and `M A V` without a density load. They are evaluated in the export program from the closed form
of `FSAIBound3D.pivotP_three`, with no theorem tying them to `FSAIBound3D`; the couplings are the terms of
`diagX`, `diagY` and `diagZ` for the lower neighbors. The two problems with random rock fractions have a
zero pivot, so their operator is singular (`FSAIBound3D.operator_singular`) and they have no factor; the
Julia build has to stop with an error there.
`test/test_preconditioner_reference_3D.jl` compares the production kernels with them as in 2D.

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
