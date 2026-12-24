module

public import Mathlib.Analysis.Complex.Basic
public import Mathlib.LinearAlgebra.Matrix.Charpoly.Coeff
public import Mathlib.LinearAlgebra.Matrix.Charpoly.Eigs
public import Mathlib.Tactic.FinCases
public import JustRelax.Dyrel

@[expose] public section

/-!
# Momentum iteration

Convention, as in `inner_step!` and `update!` of `src/preconditioner/`: the residual is evaluated
at the velocity before the update, then

    v ← m v + M r(x),   x ← x + β v      (the new `v`).

On an eigenmode of the preconditioned operator `M A` with eigenvalue `μ` the error obeys
`M r = -μ x`, so

    v' = m v - μ x,   x' = x + β v' = β m v + (1 - β μ) x.

The iteration matrix `iterationMatrix m β μ` acts on `(v, x)`. It has determinant `m` and trace
`1 + m - β μ`. "Stable" means that all its complex eigenvalues lie in the open unit disk.

The coefficients `m`, `β` are constant here. The solver uses `m = (k-1)/(k+2)`, which changes every
iteration, and restarts; a product of different stable matrices need not be stable, so these
theorems do not prove convergence of that iteration.
-/

namespace JustRelax.Accelerated

open Matrix Polynomial

/-- One step on `(v, x)` for a mode with eigenvalue `μ`. -/
def step (m β μ : ℝ) (p : ℝ × ℝ) : ℝ × ℝ :=
  let v := m * p.1 - μ * p.2
  (v, p.2 + β * v)

/-- Matrix of `step` on `(v, x)`. -/
def iterationMatrix (m β μ : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  !![m, -μ; β * m, 1 - β * μ]

theorem step_eq_mulVec (m β μ v x : ℝ) :
    ![(step m β μ (v, x)).1, (step m β μ (v, x)).2] = iterationMatrix m β μ *ᵥ ![v, x] := by
  ext i
  fin_cases i <;> simp [step, iterationMatrix, mulVec, dotProduct, Fin.sum_univ_two] <;> ring

/-- The vector iteration on an eigenvector `u` of `B = M A` is `step` on its coefficients. -/
theorem mode_step {n : Type*} [Fintype n] {B : Matrix n n ℝ} {u : n → ℝ} {μ : ℝ}
    (hu : B *ᵥ u = μ • u) (m β v x : ℝ) :
    m • (v • u) - B *ᵥ (x • u) = (step m β μ (v, x)).1 • u ∧
      x • u + β • (m • (v • u) - B *ᵥ (x • u)) = (step m β μ (v, x)).2 • u := by
  rw [mulVec_smul, hu]
  constructor <;> ext i <;> simp [step] <;> ring

/-- All complex eigenvalues of the iteration matrix lie in the open unit disk. -/
def Stable (m β μ : ℝ) : Prop :=
  ∀ z ∈ spectrum ℂ ((iterationMatrix m β μ).map (algebraMap ℝ ℂ)), ‖z‖ < 1

/-- The eigenvalues are the roots of `z² - (1 + m - β μ) z + m`. -/
theorem mem_spectrum_iff {m β μ : ℝ} {z : ℂ} :
    z ∈ spectrum ℂ ((iterationMatrix m β μ).map (algebraMap ℝ ℂ)) ↔
      z ^ 2 - ((1 + m - β * μ : ℝ) : ℂ) * z + (m : ℂ) = 0 := by
  rw [mem_spectrum_iff_isRoot_charpoly, IsRoot.def, charpoly_fin_two]
  simp only [trace_fin_two, det_fin_two, iterationMatrix, map_apply, of_apply, cons_val', cons_val_zero,
    cons_val_one, cons_val_fin_one, eval_add, eval_sub, eval_mul, eval_pow, eval_X, eval_C,
    Complex.coe_algebraMap]
  push_cast
  constructor <;> intro h <;> linear_combination h

/-- `p(1) ≤ 0` gives a real root `≥ 1`. -/
theorem root_ge_one {T D : ℝ} (h : 1 - T + D ≤ 0) : ∃ z : ℝ, 1 ≤ z ∧ z ^ 2 - T * z + D = 0 := by
  have hΔ : 0 ≤ T ^ 2 - 4 * D := by nlinarith [sq_nonneg (T - 2)]
  refine ⟨(T + √(T ^ 2 - 4 * D)) / 2, ?_, ?_⟩
  · have : 2 - T ≤ √(T ^ 2 - 4 * D) := Real.le_sqrt_of_sq_le (by nlinarith)
    linarith
  · linear_combination Real.sq_sqrt hΔ / 4

/-- **Momentum recurrence.** For `0 ≤ m < 1` the iteration on a mode with eigenvalue `μ` is stable
if and only if `0 < β μ < 2 (1 + m)`. -/
theorem momentum_stable_iff {m β μ : ℝ} (hm0 : 0 ≤ m) (hm1 : m < 1) :
    Stable m β μ ↔ 0 < β * μ ∧ β * μ < 2 * (1 + m) := by
  constructor
  · intro h
    constructor
    · by_contra hc
      obtain ⟨z, hz, hr⟩ := root_ge_one (T := 1 + m - β * μ) (D := m) (by linarith)
      have := h (z : ℂ) (mem_spectrum_iff.mpr (by exact_mod_cast hr))
      rw [Complex.norm_real, Real.norm_eq_abs, abs_lt] at this
      linarith
    · by_contra hc
      obtain ⟨z, hz, hr⟩ := root_ge_one (T := -(1 + m - β * μ)) (D := m) (by linarith)
      have hr' : (-z) ^ 2 - (1 + m - β * μ) * (-z) + m = 0 := by linear_combination hr
      have := h ((-z : ℝ) : ℂ) (mem_spectrum_iff.mpr (by exact_mod_cast hr'))
      rw [Complex.norm_real, Real.norm_eq_abs, abs_lt] at this
      linarith
  · rintro ⟨h0, h2⟩ z hz
    refine Dyrel.jury ?_ ?_ ?_ (mem_spectrum_iff.mp hz)
    · rw [abs_lt]; constructor <;> linarith
    · linarith
    · linarith

/-- Stability of all modes: if the eigenvalues satisfy `0 < μ i ≤ μmax` with `μmax` attained and
`β > 0`, every mode is stable if and only if `β μmax < 2 (1 + m)`. -/
theorem momentum_stable_all_iff {ι : Type*} {m β μmax : ℝ} {μ : ι → ℝ} (hm0 : 0 ≤ m) (hm1 : m < 1)
    (hβ : 0 < β) (hμ : ∀ i, 0 < μ i) (hle : ∀ i, μ i ≤ μmax) (hmax : ∃ i, μ i = μmax) :
    (∀ i, Stable m β (μ i)) ↔ β * μmax < 2 * (1 + m) := by
  constructor
  · intro h
    obtain ⟨i, rfl⟩ := hmax
    exact ((momentum_stable_iff hm0 hm1).mp (h i)).2
  · intro h i
    exact (momentum_stable_iff hm0 hm1).mpr
      ⟨mul_pos hβ (hμ i), (mul_le_mul_of_nonneg_left (hle i) hβ.le).trans_lt h⟩

/-- With `β = dτ² (1 + m) / 2` and `dτ² = 4 CFL² / Λ`, where `Λ > 0` is the solver's estimate of the
largest eigenvalue, a mode `μ > 0` is stable if and only if `CFL² μ < Λ`. An estimate that is too
small by a factor above `CFL²` is therefore tolerated, and a smaller one is not. -/
theorem solver_step_stable_iff {m CFL Λ μ : ℝ} (hm0 : 0 ≤ m) (hm1 : m < 1) (hC : 0 < CFL)
    (hΛ : 0 < Λ) (hμ : 0 < μ) :
    Stable m (4 * CFL ^ 2 / Λ * (1 + m) / 2) μ ↔ CFL ^ 2 * μ < Λ := by
  have hm : 0 < 1 + m := by linarith
  have e : 4 * CFL ^ 2 / Λ * (1 + m) / 2 * μ = 2 * (1 + m) * (CFL ^ 2 * μ / Λ) := by
    field_simp; ring
  rw [momentum_stable_iff hm0 hm1, e]
  constructor
  · rintro ⟨-, h⟩
    have : CFL ^ 2 * μ / Λ < 1 := by nlinarith
    rwa [div_lt_one hΛ] at this
  · intro h
    have : CFL ^ 2 * μ / Λ < 1 := (div_lt_one hΛ).mpr h
    exact ⟨by positivity, by nlinarith⟩

/-- The solver's step, `β = dτ² (1 + m) / 2` with `dτ² = 4 CFL² / μmax`, is stable for every
`0 < μ ≤ μmax` when `0 < CFL < 1` and `0 ≤ m < 1`. -/
theorem solver_step_stable {m CFL μmax μ : ℝ} (hm0 : 0 ≤ m) (hm1 : m < 1) (hC : 0 < CFL)
    (hC1 : CFL < 1) (hμ : 0 < μ) (hle : μ ≤ μmax) :
    Stable m (4 * CFL ^ 2 / μmax * (1 + m) / 2) μ := by
  refine (solver_step_stable_iff hm0 hm1 hC (hμ.trans_le hle) hμ).mpr ?_
  have : CFL ^ 2 < 1 := by nlinarith
  nlinarith

end JustRelax.Accelerated
