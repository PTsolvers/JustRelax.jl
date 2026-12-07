module

public import Mathlib.Algebra.Order.Field.Basic
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.LinearCombination
public import Mathlib.Tactic.Ring

@[expose] public section

/-!
Drucker–Prager return mapping of `compute_dτ_pl` (`src/rheology/StressUpdate.jl`), in exact
arithmetic, on the second invariant.

The trial stress has invariant `t = τII_trial > τy ≥ 0`, so `F = t - τy > 0`. The correction
subtracts `2 dτ_r η λ ∂Q/∂τ = (a λ / t) τ_trial` with `a = dτ_r η > 0`, a multiple of the trial
stress; the invariant is positively homogeneous, so the corrected invariant is `t - a λ`
whenever `a λ ≤ t`. The multiplier is relaxed, `λ = ν λ₀ + (1 - ν) F / (a + r)`, with
`r = η_reg + volume ≥ 0`.
-/
namespace JustRelax.ReturnMapping

variable {K : Type*} [Field K] [LinearOrder K] [IsStrictOrderedRing K]

/-- The relaxed update `λ ↦ ν λ + (1 - ν) F / (a + r)` with `ν ≠ 1` has the single fixed point
`F / (a + r)`. -/
theorem fixed_point (ν F d lam : K) (hν : ν ≠ 1) (h : lam = ν * lam + (1 - ν) * (F / d)) :
    lam = F / d := by
  have h1 : (1 - ν) ≠ 0 := sub_ne_zero.mpr (Ne.symm hν)
  have : (1 - ν) * (lam - F / d) = 0 := by linear_combination h
  rcases mul_eq_zero.mp this with h2 | h2
  · exact absurd h2 h1
  · linear_combination h2

/-- Consistency at the fixed point: the corrected stress violates the yield surface by exactly
the regularization, `F(τ_c) = (η_reg + volume) λ`. -/
theorem consistency (t τy a r : K) (ha : 0 < a) (hr : 0 ≤ r) :
    let lam := (t - τy) / (a + r)
    (t - a * lam) - τy = r * lam := by
  intro lam
  have hd : a + r ≠ 0 := (add_pos_of_pos_of_nonneg ha hr).ne'
  simp only [lam]
  field_simp
  ring

/-- At the fixed point the multiplier is positive and the correction does not overshoot: the
corrected invariant is `τy + r λ ≥ 0`, so the corrected stress keeps the trial direction. It
reaches zero only for a cohesionless, unregularized yield surface (`τy = r = 0`). -/
theorem no_overshoot (t τy a r : K) (hτy : 0 ≤ τy) (hF : τy < t) (ha : 0 < a) (hr : 0 ≤ r) :
    let lam := (t - τy) / (a + r)
    0 < lam ∧ t - a * lam = τy + r * lam ∧ 0 ≤ t - a * lam := by
  intro lam
  have hlam : 0 < lam := div_pos (sub_pos.mpr hF) (add_pos_of_pos_of_nonneg ha hr)
  have hc : t - a * lam = τy + r * lam := by
    have := consistency t τy a r ha hr
    simp only at this
    linear_combination this
  exact ⟨hlam, hc, hc ▸ add_nonneg hτy (mul_nonneg hr hlam.le)⟩

/-- The relaxed multiplier stays nonnegative from a nonnegative start, for `0 ≤ ν ≤ 1`. -/
theorem relaxed_nonneg (ν lam0 F d : K) (hν0 : 0 ≤ ν) (hν1 : ν ≤ 1) (hlam : 0 ≤ lam0) (hF : 0 ≤ F)
    (hd : 0 < d) : 0 ≤ ν * lam0 + (1 - ν) * (F / d) :=
  add_nonneg (mul_nonneg hν0 hlam) (mul_nonneg (sub_nonneg.mpr hν1) (div_nonneg hF hd.le))

end JustRelax.ReturnMapping
