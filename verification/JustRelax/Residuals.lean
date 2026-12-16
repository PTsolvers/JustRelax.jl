module

public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Algebra.BigOperators.Ring.Finset
public import Mathlib.Algebra.Order.BigOperators.Group.Finset
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Positivity
public import Mathlib.Tactic.NormNum
public import JustRelax.DyrelStop

@[expose] public section

/-!
Residual norms and stopping tests of the Stokes solvers, in exact arithmetic over `ℝ`. Unless a
file is named, the Julia function is in `src/Utils.jl`.

| Lean | Julia |
| --- | --- |
| `sumSq S r` | `masked_norm_mpi(mask, A)^2`; `S` = entries with `mask = true` |
| `rms S r n` | `masked_rms_mpi(mask, A, n)` |
| `S.card`, `max S.card 1` | `masked_count_mpi`, `free_count_mpi` |
| `owned_sum`, `rms_partition` | `sum_mpi` weighted by `owned_cells` |
| `ownedHi`, `ownedLo` | `owned_range` inside `owned_cells` |
| `norm_trim_tiles_iff` | `norm_trim` in `_solve_VariationalDYREL!`, `src/DYREL/solver_VS.jl` |
| `valueScale lo hi` | `masked_value_scale` |
| `stressScale c τ P n ϵ` | `stress_scale(τ_max, max(σ_ref, σ_visc), lx_dx, ϵ)`, `c = 10eps`, `P` = `max(σ_ref, σ_visc)` |
| `velocityScale c v P lx n η ϵ` | `continuity_velocity_scale` |
| `nextRef r τ P` | the update of `σ_ref` in `residual_scales` |
| `viscousStress η v dx` | one cell of `masked_viscous_velocity(η, V, weightP) * lx_dx / lx` (`σ_visc`) |
| `stokesError` | `stokes_error` (APT solvers) |
| `dyrelError` | `err` from `errV` and `errPt` in `_solve_DYREL!` and `_solve_VariationalDYREL!` |
| `dyrelConverged` | the convergence test `err < ϵ` of both DYREL solvers |
| `aptAccepts` | the loop condition `rel_err > ϵ_rel && err > ϵ_abs` of `_solve!`, `src/stokes/Stokes2D.jl` |
| `innerTol` | `dyrel_inner_tolerance`, `src/DYREL/solver.jl` |
| `innerResidual`, `outerResidual` | `compute_DR_residual_update_V!` / `compute_PH_residual_V!`, `src/DYREL/velocity_kernels.jl` |
| `viscRes S a b ν` | `viscosity_residual`, `src/DYREL/solver.jl` |

Two-dimensional forms are stated where the code takes a maximum over components; the 3D forms
add one more `max` argument and follow identically.
-/
namespace JustRelax.Residuals

open Finset

variable {ι κ : Type*}

/-! ## Masked RMS norms -/

/-- Sum of squares of the selected entries: `masked_norm_mpi(mask, A)^2`. -/
def sumSq (S : Finset ι) (r : ι → ℝ) : ℝ := ∑ i ∈ S, r i ^ 2

/-- `masked_rms_mpi(mask, A, n)`. -/
noncomputable def rms (S : Finset ι) (r : ι → ℝ) (n : ℝ) : ℝ :=
  Real.sqrt (sumSq S r) / Real.sqrt n

theorem sumSq_nonneg (S : Finset ι) (r : ι → ℝ) : 0 ≤ sumSq S r :=
  Finset.sum_nonneg fun i _ => sq_nonneg (r i)

/-- Property 1: with a positive count, the norm is zero exactly when the residual vanishes on
every counted entry. -/
theorem rms_eq_zero_iff {S : Finset ι} {r : ι → ℝ} {n : ℝ} (hn : 0 < n) :
    rms S r n = 0 ↔ ∀ i ∈ S, r i = 0 := by
  have hs : Real.sqrt n ≠ 0 := (Real.sqrt_pos.2 hn).ne'
  unfold rms
  rw [div_eq_zero_iff, or_iff_left hs, Real.sqrt_eq_zero (sumSq_nonneg S r), sumSq,
    Finset.sum_eq_zero_iff_of_nonneg (fun i _ => sq_nonneg (r i))]
  simp

/-- Property 5: entries outside the mask (void, eliminated, other ranks' overlap) do not affect
the norm. -/
theorem rms_congr {S : Finset ι} {r r' : ι → ℝ} (n : ℝ) (h : ∀ i ∈ S, r i = r' i) :
    rms S r n = rms S r' n := by
  unfold rms sumSq
  rw [Finset.sum_congr rfl fun i hi => by rw [h i hi]]

/-- Property 3: a uniform residual `a` on the counted entries has the value `|a|`, for any
number of entries (resolution, dimension, rock fraction). -/
theorem rms_const {S : Finset ι} {r : ι → ℝ} {a : ℝ} (hS : S.Nonempty)
    (h : ∀ i ∈ S, r i = a) : rms S r S.card = |a| := by
  have hc : (0 : ℝ) < S.card := by exact_mod_cast hS.card_pos
  have hsum : sumSq S r = S.card * a ^ 2 := by
    rw [sumSq, Finset.sum_congr rfl (fun i hi => by rw [h i hi]), Finset.sum_const,
      nsmul_eq_mul]
  rw [rms, hsum, Real.sqrt_mul hc.le, Real.sqrt_sq_eq_abs,
    mul_div_cancel_left₀ _ (Real.sqrt_pos.2 hc).ne']

/-- The pre-PR divisor (the global DOF count `N`) scales a uniform residual on `S` by
`√(|S| / N)`: by the rock fraction in the variational solvers. -/
theorem rms_global_count {S : Finset ι} {r : ι → ℝ} {a N : ℝ} (h : ∀ i ∈ S, r i = a) :
    rms S r N = |a| * Real.sqrt (S.card / N) := by
  have hsum : sumSq S r = S.card * a ^ 2 := by
    rw [sumSq, Finset.sum_congr rfl (fun i hi => by rw [h i hi]), Finset.sum_const,
      nsmul_eq_mul]
  rw [rms, hsum, Real.sqrt_mul (by positivity), Real.sqrt_sq_eq_abs,
    Real.sqrt_div (by positivity)]
  ring

/-- Property 3, failing side: a residual `a` on one entry and zero on the others reads
`|a| / √|S|`, so a fixed `ϵ` admits a localized defect that grows like `√|S|` with resolution. -/
theorem rms_single {S : Finset ι} {r : ι → ℝ} {a : ℝ} {i₀ : ι} (hi₀ : i₀ ∈ S)
    (h₀ : r i₀ = a) (h : ∀ i ∈ S, i ≠ i₀ → r i = 0) :
    rms S r S.card = |a| / Real.sqrt S.card := by
  have hsum : sumSq S r = a ^ 2 := by
    rw [sumSq, Finset.sum_eq_single_of_mem i₀ hi₀ (fun i hi hne => by rw [h i hi hne]; ring), h₀]
  rw [rms, hsum, Real.sqrt_sq_eq_abs]

/-- Homogeneity of the norm, used by the unit-invariance theorems. -/
theorem rms_smul (S : Finset ι) (r : ι → ℝ) (n k : ℝ) :
    rms S (fun i => k * r i) n = |k| * rms S r n := by
  have hsum : sumSq S (fun i => k * r i) = k ^ 2 * sumSq S r := by
    rw [sumSq, sumSq, Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
  rw [rms, rms, hsum, Real.sqrt_mul (sq_nonneg k), Real.sqrt_sq_eq_abs, mul_div_assoc]

/-- `exclude_dirichlet`: rows whose residual is zero by construction add nothing to the sum, so
counting them (`|S ∪ D|`) would dilute the norm; `free_count_mpi` counts `S` only. -/
theorem sumSq_union_zero {S D : Finset ι} {r : ι → ℝ} [DecidableEq ι] (hd : Disjoint S D)
    (h : ∀ i ∈ D, r i = 0) : sumSq (S ∪ D) r = sumSq S r := by
  rw [sumSq, Finset.sum_union hd, Finset.sum_eq_zero (s := D) (fun i hi => by rw [h i hi]; ring),
    add_zero, sumSq]

/-- `free_count_mpi` clamps an empty free set to one: an all-Dirichlet component has norm 0. -/
theorem rms_empty_clamped (r : ι → ℝ) : rms (∅ : Finset ι) r (max ((∅ : Finset ι).card) 1) = 0 := by
  simp [rms, sumSq]

/-! ## Decomposition independence (property 4) -/

/-- Owned sets that are pairwise disjoint: the global sum is the sum of the per-rank sums. -/
theorem owned_sum [DecidableEq ι] {P : Finset κ} (own : κ → Finset ι)
    (hdisj : (P : Set κ).PairwiseDisjoint own) (f : ι → ℝ) :
    ∑ p ∈ P, ∑ i ∈ own p, f i = ∑ i ∈ P.biUnion own, f i :=
  (Finset.sum_biUnion hdisj).symm

/-- The MPI norm (`Allreduce` of owned sums of squares and owned counts) equals the norm of the
union of the owned sets, for any number of ranks. -/
theorem rms_partition [DecidableEq ι] {P : Finset κ} (own : κ → Finset ι)
    (hdisj : (P : Set κ).PairwiseDisjoint own) (r : ι → ℝ) :
    Real.sqrt (∑ p ∈ P, sumSq (own p) r) / Real.sqrt (∑ p ∈ P, ((own p).card : ℝ)) =
      rms (P.biUnion own) r (P.biUnion own).card := by
  unfold rms sumSq
  rw [owned_sum own hdisj, Finset.card_biUnion hdisj]
  push_cast; rfl

/-- `owned_range`: the last global index owned by a rank with start `o`, size `s` and `ns`
layers shared with the rank above, plus one. -/
def ownedHi (o s ns : ℕ) : ℕ := o + s - ns / 2
/-- First global index owned by the rank above, whose start is `o + s - ns`. -/
def ownedLo (o s ns : ℕ) : ℕ := (o + s - ns) + (ns - ns / 2)

/-- Consecutive ranks' owned ranges abut for every overlap width, so `owned_cells` tiles the
global axis and `rms_partition` applies. -/
theorem owned_ranges_abut (o s ns : ℕ) (h : ns ≤ s) : ownedHi o s ns = ownedLo o s ns := by
  unfold ownedHi ownedLo; omega

/-- `norm_trim` keeps local entries `2:(end-1)` transversally and `2:end`
along the component, i.e. it assumes `ns = 2` transversal and `ns = 1` along. With the
`ImplicitGlobalGrid` overlap `ov`, a cell array shares `ov` layers and a momentum-row array
along its own direction `ov - 1`. The ranges abut on both axes exactly when `ov = 2`, and
`_solve_VariationalDYREL!` throws for any other overlap. -/
theorem norm_trim_tiles_iff (o s ov : ℕ) (_hov : 1 ≤ ov) (hs : ov + 1 ≤ s) :
    (o + s - 1 = (o + s - ov) + 1 ∧ o + s = (o + s - (ov - 1)) + 1) ↔ ov = 2 := by
  omega

/-- A sum over each rank's held entries counts the overlap twice. -/
theorem held_sum_double [DecidableEq ι] (A B : Finset ι) (f : ι → ℝ) :
    ∑ i ∈ A, f i + ∑ i ∈ B, f i = ∑ i ∈ A ∪ B, f i + ∑ i ∈ A ∩ B, f i :=
  (Finset.sum_union_inter).symm

/-- Property 4 holds for `viscosity_residual` only with a mask restricted
to `owned_cells`. A mask that selects every held entry fails: global log-ratios `(0, 1, 0)` on
cells `{0, 1, 2}`, held as `{0, 1}` and `{1, 2}` by two ranks, give mean square `1/2` instead of
the single-rank `1/3`. -/
theorem viscosity_residual_decomposition :
    let f : ℕ → ℝ := fun i => if i = 1 then 1 else 0
    (sumSq {0, 1} f + sumSq {1, 2} f) / (((({0, 1} : Finset ℕ)).card : ℝ) + ({1, 2} : Finset ℕ).card) ≠
      sumSq ({0, 1} ∪ {1, 2}) f / (({0, 1} ∪ {1, 2} : Finset ℕ).card : ℝ) := by
  intro f
  have hu : ({0, 1} ∪ {1, 2} : Finset ℕ) = {0, 1, 2} := by decide
  rw [hu]
  simp [f, sumSq, Finset.card_insert_of_notMem]
  norm_num

/-! ## Scales and unit invariance (property 2) -/

/-- `masked_value_scale(mask, A)` from the extrema `lo ≤ hi`. -/
noncomputable def valueScale (lo hi : ℝ) : ℝ := if lo ≤ hi then max (hi - lo) (max |hi| |lo|) else 0

/-- `stress_scale(τ_max, σ_ref, lx_dx, ϵ)` with `c = 10eps` (the finiteness check omitted); `τ` is
`stress_component_maximum`, any nonnegative stress. -/
noncomputable def stressScale (c τ P n ϵ : ℝ) : ℝ :=
  if max τ (min 1 (c / ϵ * n) * P) = 0 then 1 else max τ (min 1 (c / ϵ * n) * P)

/-- `continuity_velocity_scale(Vscale, σ_ref, lx, lx_dx, η_max, ϵ)`. -/
noncomputable def velocityScale (c v P lx n η ϵ : ℝ) : ℝ :=
  if max v (min 1 (c / ϵ * n) * P * lx / η) = 0 then 1 else max v (min 1 (c / ϵ * n) * P * lx / η)

/-- The `iszero(σ)` fallback of `stress_scale` is unreachable for a positive reference, however
small: the floor is positive. -/
theorem stressScale_pos {c τ P n ϵ : ℝ} (hc : 0 < c) (hϵ : 0 < ϵ) (hn : 0 < n) (_hτ : 0 ≤ τ)
    (hP : 0 < P) : stressScale c τ P n ϵ = max τ (min 1 (c / ϵ * n) * P) ∧
      0 < stressScale c τ P n ϵ := by
  have hf : 0 < min 1 (c / ϵ * n) * P := mul_pos (lt_min one_pos (by positivity)) hP
  have hpos : 0 < max τ (min 1 (c / ϵ * n) * P) := lt_of_lt_of_le hf (le_max_right _ _)
  unfold stressScale; rw [ite_eq_right hpos.ne']; exact ⟨rfl, hpos⟩

/-- Stress units: `stress_scale` is homogeneous of degree one in `(τ_max, Pspan)`. -/
theorem stressScale_homogeneous {c τ P n ϵ k : ℝ} (hk : 0 < k)
    (h0 : max τ (min 1 (c / ϵ * n) * P) ≠ 0) :
    stressScale c (k * τ) (k * P) n ϵ = k * stressScale c τ P n ϵ := by
  have e : max (k * τ) (min 1 (c / ϵ * n) * (k * P)) = k * max τ (min 1 (c / ϵ * n) * P) := by
    rw [mul_max_of_nonneg _ _ hk.le]; ring_nf
  unfold stressScale; rw [e, ite_eq_right h0, ite_eq_right (mul_ne_zero hk.ne' h0)]

/-- Stress units: with any positive reference, however small, the stress scale moves with the
stress unit. -/
theorem stressScale_homogeneous_of_ref {c τ P n ϵ k : ℝ} (hc : 0 < c) (hϵ : 0 < ϵ) (hn : 0 < n)
    (hτ : 0 ≤ τ) (hP : 0 < P) (hk : 0 < k) :
    stressScale c (k * τ) (k * P) n ϵ = k * stressScale c τ P n ϵ := by
  have h := stressScale_pos hc hϵ hn hτ hP
  exact stressScale_homogeneous hk (h.1 ▸ h.2.ne')

/-- The floor reference `σ_ref ← max(σ_ref, τ_max, Pspan)` of `residual_scales`. -/
noncomputable def nextRef (r τ P : ℝ) : ℝ := max r (max τ P)

/-- The reference never decreases during a solve. -/
theorem nextRef_ge (r τ P : ℝ) : r ≤ nextRef r τ P := le_max_left _ _

/-- The reference moves with the stress unit. -/
theorem nextRef_homogeneous {k : ℝ} (hk : 0 ≤ k) (r τ P : ℝ) :
    nextRef (k * r) (k * τ) (k * P) = k * nextRef r τ P := by
  unfold nextRef; rw [mul_max_of_nonneg _ _ hk, mul_max_of_nonneg _ _ hk]

/-- An iterate that decays to a zero solution (`τ → 0`, span `→ 0`) keeps the stress floor of the
largest stress the solve has met, so its dimensionless error can fall below `ϵ`. -/
theorem stressScale_floor {c τ R n ϵ : ℝ} (hc : 0 < c) (hϵ : 0 < ϵ) (hn : 0 < n) (hτ : 0 ≤ τ)
    (hR : 0 < R) : min 1 (c / ϵ * n) * R ≤ stressScale c τ R n ϵ := by
  rw [(stressScale_pos hc hϵ hn hτ hR).1]; exact le_max_right _ _

/-- The viscous stress `η·|V|/dx` of one cell, the operand of `σ_visc` in `residual_scales`. -/
noncomputable def viscousStress (η v dx : ℝ) : ℝ := η * |v| / dx

/-- Stress units: the viscous stress moves by `ks` (the viscosity carries `ks · kT`, the velocity
`kL / kT`, the spacing `kL`). -/
theorem viscousStress_homogeneous {η v dx ks kL kT : ℝ} (hL : 0 < kL) (hT : 0 < kT)
    (hdx : dx ≠ 0) :
    viscousStress (ks * kT * η) (kL / kT * v) (kL * dx) = ks * viscousStress η v dx := by
  unfold viscousStress; rw [abs_mul, abs_of_pos (div_pos hL hT)]; field_simp

/-- A stress-free motion (`τ_max = 0`) with a positive viscous stress has the stress scale of its
floor reference `max(σ_ref, σ_visc)`, not the `iszero` fallback. -/
theorem stressScale_viscous {c R σv n ϵ : ℝ} (hc : 0 < c) (hϵ : 0 < ϵ) (hn : 0 < n)
    (hv : 0 < σv) : stressScale c 0 (max R σv) n ϵ = min 1 (c / ϵ * n) * max R σv ∧
      0 < stressScale c 0 (max R σv) n ϵ := by
  have hP : 0 < max R σv := lt_max_of_lt_right hv
  have h := stressScale_pos hc hϵ hn le_rfl hP
  have hf : 0 ≤ min 1 (c / ϵ * n) * max R σv :=
    mul_nonneg (le_min zero_le_one (by positivity)) hP.le
  exact ⟨by rw [h.1, max_eq_right hf], h.2⟩

/-- Stress units: the stress scale with the floor reference `max(σ_ref, σ_visc)` moves with the
stress unit. -/
theorem stressScale_homogeneous_viscous {c τ R σv n ϵ k : ℝ} (hc : 0 < c) (hϵ : 0 < ϵ)
    (hn : 0 < n) (hτ : 0 ≤ τ) (hv : 0 < σv) (hk : 0 < k) :
    stressScale c (k * τ) (max (k * R) (k * σv)) n ϵ = k * stressScale c τ (max R σv) n ϵ := by
  rw [← mul_max_of_nonneg _ _ hk.le]
  exact stressScale_homogeneous_of_ref hc hϵ hn hτ (lt_max_of_lt_right hv) hk

/-- A stress-free rigid motion with a momentum residual of roundoff `e·σ_visc/dx` (`e` the
machine epsilon, `c = 10e`) has the dimensionless momentum error `ϵ/10` while the floor factor
`10e/ϵ·lx/dx` is below one: the roundoff residual passes the test `err < ϵ`. -/
theorem rigid_roundoff_error {e ϵ σv lx dx : ℝ} (he : 0 < e) (hϵ : 0 < ϵ) (hv : 0 < σv)
    (hlx : 0 < lx) (hdx : 0 < dx) (hf : 10 * e / ϵ * (lx / dx) ≤ 1) :
    e * σv / dx * lx / stressScale (10 * e) 0 σv (lx / dx) ϵ = ϵ / 10 := by
  have h := (stressScale_pos (c := 10 * e) (by positivity) hϵ (div_pos hlx hdx) le_rfl hv).1
  have hpos : 0 ≤ min 1 (10 * e / ϵ * (lx / dx)) * σv :=
    mul_nonneg (le_min zero_le_one (by positivity)) hv.le
  rw [h, max_eq_right hpos, min_eq_right hf]; field_simp

/-- Velocity units: with stress unit `ks`, length unit `kL`, time unit `kT`, the velocity scale
moves by `kL / kT` (the viscosity carries `ks · kT`). -/
theorem velocityScale_homogeneous {c v P lx n η ϵ ks kL kT : ℝ} (hs : 0 < ks) (hL : 0 < kL)
    (hT : 0 < kT) (hη : η ≠ 0) (h0 : max v (min 1 (c / ϵ * n) * P * lx / η) ≠ 0) :
    velocityScale c (kL / kT * v) (ks * P) (kL * lx) n (ks * kT * η) ϵ =
      kL / kT * velocityScale c v P lx n η ϵ := by
  have hk : 0 < kL / kT := div_pos hL hT
  have e : max (kL / kT * v) (min 1 (c / ϵ * n) * (ks * P) * (kL * lx) / (ks * kT * η)) =
      kL / kT * max v (min 1 (c / ϵ * n) * P * lx / η) := by
    rw [mul_max_of_nonneg _ _ hk.le]; congr 1; field_simp
  unfold velocityScale; rw [e, ite_eq_right h0, ite_eq_right (mul_ne_zero hk.ne' h0)]

/-- The momentum error `rms(R)·lx/σ` is invariant: `R` carries `ks / kL`, `lx` carries `kL`,
`σ` carries `ks`. -/
theorem errV_invariant (S : Finset ι) (R : ι → ℝ) (n lx σ : ℝ) {ks kL : ℝ} (hs : 0 < ks)
    (hL : 0 < kL) :
    rms S (fun i => ks / kL * R i) n * (kL * lx) / (ks * σ) = rms S R n * lx / σ := by
  rw [rms_smul, abs_of_pos (div_pos hs hL)]
  by_cases hσ : σ = 0
  · simp [hσ]
  · field_simp

/-- The continuity error `rms(RP)·lx/V` is invariant: `RP` carries `1 / kT`. -/
theorem errPt_invariant (S : Finset ι) (RP : ι → ℝ) (n lx V : ℝ) {kL kT : ℝ} (hL : 0 < kL)
    (hT : 0 < kT) :
    rms S (fun i => 1 / kT * RP i) n * (kL * lx) / (kL / kT * V) = rms S RP n * lx / V := by
  rw [rms_smul, abs_of_pos (one_div_pos.2 hT)]
  by_cases hV : V = 0
  · simp [hV]
  · field_simp

/-- `masked_value_scale` of a uniform field is its magnitude: a rigid translation `V ≡ c` gets the
velocity scale `|c|`. -/
theorem valueScale_uniform (c : ℝ) : valueScale c c = |c| := by
  unfold valueScale; rw [ite_eq_left le_rfl, sub_self, max_self]; exact max_eq_right (abs_nonneg c)

/-- The scale bounds the largest magnitude of the field. -/
theorem valueScale_ge {lo hi : ℝ} (h : lo ≤ hi) : max |hi| |lo| ≤ valueScale lo hi := by
  unfold valueScale; rw [ite_eq_left h]; exact le_max_right _ _

/-! ## Combined stopping tests (properties 1, 7) -/

/-- `stokes_error((R1, R2, RP), lx, (σ, V))`. -/
noncomputable def stokesError (r1 r2 rP lx σ V : ℝ) : ℝ := max (max r1 r2 * lx / σ) (rP * lx / V)

/-- `maximum((errV..., errPt))` of the DYREL solvers, without `errη`. -/
noncomputable def dyrelError (r1 r2 rP lx σ V : ℝ) : ℝ :=
  max (max (r1 * lx / σ) (r2 * lx / σ)) (rP * lx / V)

/-- Property 7: DYREL and APT normalize the momentum and continuity residuals identically. -/
theorem dyrel_eq_stokesError {r1 r2 rP lx σ V : ℝ} (hlx : 0 ≤ lx) (hσ : 0 < σ) :
    dyrelError r1 r2 rP lx σ V = stokesError r1 r2 rP lx σ V := by
  unfold dyrelError stokesError; congr 1
  rcases le_total r1 r2 with h | h
  · rw [max_eq_right h, max_eq_right (by gcongr)]
  · rw [max_eq_left h, max_eq_left (by gcongr)]

/-- `err = maximum((errV..., errPt, errη))`; a DYREL solve converges once it is below `ϵ`. -/
noncomputable def dyrelConverged (e1 e2 eP eη : ℝ) : ℝ := max (max e1 e2) (max eP eη)

/-- Property 1: the DYREL test is monotone in every component. -/
theorem dyrelConverged_mono {e1 e2 eP eη f1 f2 fP fη : ℝ} (h1 : e1 ≤ f1) (h2 : e2 ≤ f2)
    (hP : eP ≤ fP) (hη : eη ≤ fη) : dyrelConverged e1 e2 eP eη ≤ dyrelConverged f1 f2 fP fη :=
  max_le_max (max_le_max h1 h2) (max_le_max hP hη)

/-- Property 1: with nonnegative norms, the DYREL error is zero exactly when every norm is. -/
theorem dyrelConverged_eq_zero_iff {e1 e2 eP eη : ℝ} (h1 : 0 ≤ e1) (h2 : 0 ≤ e2) (hP : 0 ≤ eP)
    (hη : 0 ≤ eη) : dyrelConverged e1 e2 eP eη = 0 ↔ e1 = 0 ∧ e2 = 0 ∧ eP = 0 ∧ eη = 0 := by
  unfold dyrelConverged
  constructor
  · intro h
    have k1 : e1 ≤ 0 := h ▸ le_trans (le_max_left _ _) (le_max_left _ _)
    have k2 : e2 ≤ 0 := h ▸ le_trans (le_max_right _ _) (le_max_left _ _)
    have kP : eP ≤ 0 := h ▸ le_trans (le_max_left _ _) (le_max_right _ _)
    have kη : eη ≤ 0 := h ▸ le_trans (le_max_right _ _) (le_max_right _ _)
    exact ⟨by linarith, by linarith, by linarith, by linarith⟩
  · rintro ⟨rfl, rfl, rfl, rfl⟩; simp

/-- Property 3: an accepted state has a continuity error below `ϵ`, whatever the time step and
the resolution; `DyrelStop.errPt_bound` turns this into a bound on the pressure error. -/
theorem dyrelConverged_continuity {e1 e2 eP eη ϵ : ℝ} (h : dyrelConverged e1 e2 eP eη < ϵ) :
    eP < ϵ :=
  lt_of_le_of_lt (le_trans (le_max_left _ _) (le_max_right _ _)) h

/-- The APT solvers stop when `rel_err ≤ ϵ_rel ∨ err ≤ ϵ_abs`. -/
def aptAccepts (ϵr ϵa err relErr : ℝ) : Prop := relErr ≤ ϵr ∨ err ≤ ϵa

/-- Property 7, failing: the relative branch accepts any absolute error `E` once the first
check read `E / ϵ_rel`; DYREL has no relative branch. -/
theorem apt_relative_accepts_any {ϵr E : ℝ} (hϵ : 0 < ϵr) (ϵa : ℝ) :
    aptAccepts ϵr ϵa E (E / (E / ϵr)) := by
  left
  by_cases hE : E = 0
  · simp [hE, hϵ.le]
  · have e : E / (E / ϵr) = ϵr := by field_simp
    rw [e]

/-! ## Inner versus outer residual (property 6) -/

/-- `D · (R / D) = R`: the stored preconditioned residual times `D` is the unpreconditioned one. -/
theorem preconditioned_raw {D R : ℝ} (hD : D ≠ 0) : D * (R / D) = R := mul_div_cancel₀ R hD

theorem rms_preconditioned {S : Finset ι} {D R : ι → ℝ} (n : ℝ) (hD : ∀ i ∈ S, D i ≠ 0) :
    rms S (fun i => D i * (R i / D i)) n = rms S R n :=
  rms_congr n fun i hi => preconditioned_raw (hD i hi)

/-- Inner (DR) momentum row with pressure `P + θc`, `θc = γ RP + ΔPψ`, the gradient being linear:
`f` collects the pressure-free terms and `ΔPψ`, `gP = (∇P)ᵢ`, `gr = (∇RP)ᵢ`. -/
def innerResidual (f gP gr γ : ℝ) : ℝ := f - (gP + γ * gr)
/-- Outer (PH) row after the update `P ← P + ω γ RP` (`pressure_relaxation = ω`). -/
def outerResidual (f gP gr γ ω : ℝ) : ℝ := f - (gP + ω * γ * gr)

/-- The inner residual differs from the current outer one by `γ ∇RP` and from the next outer one
by `(1 - ω) γ ∇RP`. -/
theorem inner_outer_gap (f gP gr γ ω : ℝ) :
    outerResidual f gP gr γ 0 - innerResidual f gP gr γ = γ * gr ∧
      outerResidual f gP gr γ ω - innerResidual f gP gr γ = (1 - ω) * γ * gr := by
  unfold outerResidual innerResidual; constructor <;> ring

/-- The inner residual is the next outer one on every row exactly when `ω = 1` (the default,
without Anderson mixing) or `∇RP = 0`. -/
theorem inner_eq_next_outer_iff {S : Finset ι} {f gP gr : ι → ℝ} {γ ω : ℝ} (hγ : γ ≠ 0) :
    (∀ i ∈ S, outerResidual (f i) (gP i) (gr i) γ ω = innerResidual (f i) (gP i) (gr i) γ) ↔
      (ω = 1 ∨ ∀ i ∈ S, gr i = 0) := by
  unfold outerResidual innerResidual
  constructor
  · intro h
    by_cases hω : ω = 1
    · exact Or.inl hω
    · right; intro i hi
      have := h i hi
      have h' : (1 - ω) * γ * gr i = 0 := by linarith
      rcases mul_eq_zero.1 h' with h'' | h''
      · rcases mul_eq_zero.1 h'' with h3 | h3
        · exact absurd (by linarith) hω
        · exact absurd h3 hγ
      · exact h''
  · rintro (rfl | h) i hi
    · ring
    · rw [h i hi]; ring

/-- `dyrel_inner_tolerance(errV, rel_drop, ϵ) = max(maximum(errV) · rel_drop, ϵ)`. -/
noncomputable def innerTol (e1 e2 ρ ϵ : ℝ) : ℝ := max (max e1 e2 * ρ) ϵ

/-- Inner/outer contract: if the inner loop exits on `err_vel ≤ ϵ_vel`, `ω = 1`, and the outer
check keeps the stress scale `σ`, the next outer momentum error is at most
`max(rel_drop · errV, ϵ)` and at least `ϵ` is never demanded of the inner loop. The rows share
`f`, `gP` and `gr`: the outer check sees the stress and `RP` of the inner exit state. The code
meets this for a linear rheology up to the damped velocity step that follows the last inner
residual evaluation; a viscosity refresh or plastic relaxation in the outer pass changes `f`. -/
theorem inner_contract {S : Finset ι} {f gP gr : ι → ℝ} {γ n lx σ e1 e2 ρ ϵ : ℝ}
    (hexit : rms S (fun i => innerResidual (f i) (gP i) (gr i) γ) n * lx / σ ≤ innerTol e1 e2 ρ ϵ) :
    rms S (fun i => outerResidual (f i) (gP i) (gr i) γ 1) n * lx / σ ≤ innerTol e1 e2 ρ ϵ ∧
      ϵ ≤ innerTol e1 e2 ρ ϵ := by
  refine ⟨?_, le_max_right _ _⟩
  rw [rms_congr n (fun i _ => (by unfold outerResidual innerResidual; ring :
    outerResidual (f i) (gP i) (gr i) γ 1 = innerResidual (f i) (gP i) (gr i) γ))]
  exact hexit

/-! ## Viscosity residual -/

/-- `viscosity_residual(η_new, η_old, ν[, mask])` over the counted set `S`. -/
noncomputable def viscRes (S : Finset ι) (a b : ι → ℝ) (ν : ℝ) : ℝ :=
  rms S (fun i => Real.log (a i / b i)) S.card / ν

/-- `errη` is unit-invariant: a common viscosity unit cancels in every ratio. -/
theorem viscRes_invariant (S : Finset ι) (a b : ι → ℝ) (ν : ℝ) {k : ℝ} (hk : k ≠ 0) :
    viscRes S (fun i => k * a i) (fun i => k * b i) ν = viscRes S a b ν := by
  unfold viscRes
  congr 1
  exact rms_congr _ fun i _ => by rw [mul_div_mul_left _ _ hk]

/-- With the relaxed update `log η_new = log η_old + ν L` (positive viscosities, `ν > 0`),
`errη` is the RMS of the unrelaxed log-defect `L = log(h(τ)/η)`, as the comment claims. -/
theorem viscRes_relaxed {S : Finset ι} {a b L : ι → ℝ} {ν : ℝ} (hν : 0 < ν)
    (ha : ∀ i ∈ S, 0 < a i) (hb : ∀ i ∈ S, 0 < b i)
    (hrel : ∀ i ∈ S, Real.log (a i) = Real.log (b i) + ν * L i) :
    viscRes S a b ν = rms S L S.card := by
  unfold viscRes
  rw [rms_congr (r' := fun i => ν * L i) _ (fun i hi => by
      rw [Real.log_div (ha i hi).ne' (hb i hi).ne', hrel i hi]; ring),
    rms_smul, abs_of_pos hν]
  field_simp

end JustRelax.Residuals
