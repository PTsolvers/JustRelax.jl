module

public import Mathlib.Analysis.Complex.Basic
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.LinearCombination
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Positivity

@[expose] public section

/-!
Stability of the DYREL damped velocity update, in exact arithmetic.

`compute_DR_residual_update_V!` (`src/DYREL/velocity_kernels.jl`) sets the scaled residual
`R = (f - A V) / D`, then `damped_update_V` updates `w ← α w + R` and `V ← V + β dτ w`, with
`β = 2dτ / (2 + c dτ)` and `α = (2 - c dτ) / (2 + c dτ)` (`_update_α_β!`, `src/DYREL/Gershgorin.jl`).
On an eigenmode of `D⁻¹ A` with eigenvalue `λ` the error `(w, v)` evolves by

    w' = α w - λ v,   v' = v + β dτ w',

with `μ` for `λ` (a Lean keyword), whose iteration matrix has determinant `α` and trace `1 + α - β dτ λ`. The step is stable on that
mode exactly when `λ dτ² < 4` (for `c, dτ, λ > 0`). `_update_dτV_α_β!` takes
`dτ = 2 CFL / √λmax` from the Gershgorin bound `λmax ≥ λ` (`Gershgorin.lean`), which meets the
condition for `CFL < 1`.

The modal argument assumes one `dτ` and one `c` for the whole operator. The solver uses per-node
values, which these theorems do not cover.
-/
namespace JustRelax.Dyrel

noncomputable def β (c dτ : ℝ) : ℝ := 2 * dτ / (2 + c * dτ)
noncomputable def α (c dτ : ℝ) : ℝ := (2 - c * dτ) / (2 + c * dτ)

/-- Trace of the modal iteration matrix. -/
noncomputable def tr (c dτ μ : ℝ) : ℝ := 1 + α c dτ - β c dτ * dτ * μ

/-- One damped step on a mode: `w' = α w - μ v`, `v' = v + β dτ w'`. -/
noncomputable def step (c dτ μ : ℝ) (w v : ℂ) : ℂ × ℂ :=
  (α c dτ * w - μ * v, v + β c dτ * dτ * (α c dτ * w - μ * v))

/-- Every eigenvalue of the step is a root of `z² - tr z + α`. -/
theorem eig_charpoly {c dτ μ : ℝ} (hμ : μ ≠ 0) {w v z : ℂ} (hne : (w, v) ≠ (0, 0))
    (h : step c dτ μ w v = (z * w, z * v)) :
    z ^ 2 - (tr c dτ μ : ℂ) * z + (α c dτ : ℂ) = 0 := by
  simp only [step, Prod.mk.injEq] at h
  obtain ⟨h1, h2⟩ := h
  have hw : w ≠ 0 := by
    intro hw
    subst hw
    have : (μ : ℂ) * v = 0 := by linear_combination -h1
    have hv : v = 0 := (mul_eq_zero.mp this).resolve_left (by exact_mod_cast hμ)
    exact hne (by rw [hv])
  have : (z ^ 2 - (tr c dτ μ : ℂ) * z + (α c dτ : ℂ)) * w = 0 := by
    simp only [tr]; push_cast
    linear_combination (μ : ℂ) * h2 + (1 - z - μ * (β c dτ * dτ : ℂ)) * h1
  exact (mul_eq_zero.mp this).resolve_right hw

/-- Jury criterion for a real monic quadratic: `|D| < 1`, `p(1) > 0` and `p(-1) > 0` put every
complex root of `p z = z² - T z + D` strictly inside the unit circle. -/
theorem jury {T D : ℝ} (hD : |D| < 1) (hp1 : 0 < 1 - T + D) (hm1 : 0 < 1 + T + D) {z : ℂ}
    (hz : z ^ 2 - (T : ℂ) * z + (D : ℂ) = 0) : ‖z‖ < 1 := by
  have hre := congrArg Complex.re hz
  have him := congrArg Complex.im hz
  simp [pow_two] at hre him
  have hD' := abs_lt.mp hD
  rw [Complex.norm_def, Real.sqrt_lt' one_pos, Complex.normSq_apply, one_pow]
  by_cases hb : z.im = 0
  · rw [hb] at hre ⊢
    have hsq : z.re * z.re < 1 := by
      by_contra hc
      rw [not_lt] at hc
      rcases le_or_gt 0 z.re with ha | ha
      · have : 1 ≤ z.re := by nlinarith
        nlinarith
      · have : z.re ≤ -1 := by nlinarith
        nlinarith
    linarith
  · have ha : 2 * z.re = T := by
      have : z.im * (2 * z.re - T) = 0 := by linear_combination him
      linarith [(mul_eq_zero.mp this).resolve_left hb]
    nlinarith

/-- `1 + tr + α`, the value at `z = -1`, is `(8 - 2 μ dτ²) / (2 + c dτ)`. -/
theorem at_minus_one {c dτ : ℝ} (μ : ℝ) (h : 0 < 2 + c * dτ) :
    1 + tr c dτ μ + α c dτ = (8 - 2 * μ * dτ ^ 2) / (2 + c * dτ) := by
  unfold tr α β
  field_simp
  ring

/-- `1 - tr + α`, the value at `z = 1`, is `β dτ μ`. -/
theorem at_one (c dτ μ : ℝ) : 1 - tr c dτ μ + α c dτ = β c dτ * dτ * μ := by
  unfold tr; ring

/-- Stability: for `c, dτ, μ > 0` and `μ dτ² < 4` every eigenvalue of the step has modulus
below 1. -/
theorem stable {c dτ μ : ℝ} (hc : 0 < c) (hdτ : 0 < dτ) (hμ : 0 < μ) (h4 : μ * dτ ^ 2 < 4)
    {w v z : ℂ} (hne : (w, v) ≠ (0, 0)) (h : step c dτ μ w v = (z * w, z * v)) : ‖z‖ < 1 := by
  have hden : 0 < 2 + c * dτ := by positivity
  have hcd : 0 < c * dτ := by positivity
  refine jury ?_ ?_ ?_ (eig_charpoly hμ.ne' hne h)
  · rw [abs_lt, α, lt_div_iff₀ hden, div_lt_iff₀ hden]; constructor <;> linarith
  · rw [at_one, β]; positivity
  · rw [at_minus_one μ hden]; apply div_pos <;> linarith

/-- Instability: for `μ dτ² > 4` the step has a real eigenvalue below `-1`. -/
theorem unstable {c dτ μ : ℝ} (hc : 0 ≤ c) (hdτ : 0 < dτ) (h4 : 4 < μ * dτ ^ 2) :
    ∃ z : ℝ, z < -1 ∧ ∃ w v : ℂ, (w, v) ≠ (0, 0) ∧ step c dτ μ w v = (z * w, z * v) := by
  have hden : 0 < 2 + c * dτ := by positivity
  set T := tr c dτ μ
  set D := α c dτ
  have hm1 : 1 + T + D < 0 := by
    rw [at_minus_one μ hden]; exact div_neg_of_neg_of_pos (by linarith) hden
  have hΔ : 0 ≤ T ^ 2 - 4 * D := by nlinarith [sq_nonneg (T + 2)]
  set z := (T - √(T ^ 2 - 4 * D)) / 2
  have hs := Real.sq_sqrt hΔ
  have hroot : z ^ 2 - T * z + D = 0 := by simp only [z]; linear_combination hs / 4
  have hz : z < -1 := by
    simp only [z]
    have : T + 2 < √(T ^ 2 - 4 * D) := by
      rcases lt_or_ge (T + 2) 0 with h | h
      · linarith [Real.sqrt_nonneg (T ^ 2 - 4 * D)]
      · rw [Real.lt_sqrt h]; linarith
    linarith
  refine ⟨z, hz, (z : ℂ) - 1, (β c dτ * dτ * z : ℝ), ?_, ?_⟩
  · intro h0
    have := congrArg (fun p => Complex.re p.1) h0
    simp at this
    linarith
  · have hroot' : (z : ℂ) ^ 2 - (T : ℂ) * z + (D : ℂ) = 0 := by exact_mod_cast hroot
    simp only [step, Prod.mk.injEq, T, D, tr] at hroot' ⊢
    push_cast at hroot' ⊢
    constructor
    · linear_combination (-1 : ℂ) * hroot'
    · linear_combination (-(β c dτ * dτ : ℂ)) * hroot'

/-- The pseudo-time step `dτ = 2 CFL / √μmax` of `_update_dτV_α_β!` satisfies `μ dτ² < 4` for
every eigenvalue `0 < μ ≤ μmax` when `0 < CFL < 1`. -/
theorem cfl_condition {μ μmax CFL : ℝ} (hμ : 0 < μ) (hle : μ ≤ μmax) (h0 : 0 < CFL)
    (h1 : CFL < 1) : μ * (2 * CFL / √μmax) ^ 2 < 4 := by
  have hm : 0 < μmax := lt_of_lt_of_le hμ hle
  rw [div_pow, Real.sq_sqrt hm.le, mul_div_assoc', div_lt_iff₀ hm]
  have hC : CFL ^ 2 < 1 := by nlinarith
  nlinarith [mul_lt_mul_of_pos_left hC hμ]

end JustRelax.Dyrel
