module

public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Positivity

@[expose] public section

/-!
Log-space viscosity relaxation, in exact arithmetic.

`continuation_log(x_new, x_old, ν)` (`src/Utils.jl`) returns
`exp((1 - ν) log x_old + ν log x_new)`, or `x_new` exactly when `ν = 1`; the viscosity update
(`src/rheology/Viscosity.jl`) relaxes the new viscosity with it and then clamps it to the
cutoff. For positive viscosities and `ν ∈ [0, 1]` the step is a weighted geometric mean.
-/
namespace JustRelax.Continuation

open Real

/-- `continuation_log(xn, xo, ν)`. -/
noncomputable def cont (xn xo ν : ℝ) : ℝ := exp ((1 - ν) * log xo + ν * log xn)

theorem cont_pos (xn xo ν : ℝ) : 0 < cont xn xo ν := exp_pos _

theorem cont_zero {xo : ℝ} (xn : ℝ) (ho : 0 < xo) : cont xn xo 0 = xo := by
  simp [cont, exp_log ho]

/-- The `isone(ν)` shortcut returns the value the formula has at `ν = 1`. -/
theorem cont_one {xn : ℝ} (xo : ℝ) (hn : 0 < xn) : cont xn xo 1 = xn := by
  simp [cont, exp_log hn]

/-- For `xo ≤ xn` the relaxed value lies in `[xo, xn]` and grows with `ν`. -/
theorem cont_mono {xn xo ν₁ ν₂ : ℝ} (ho : 0 < xo) (hle : xo ≤ xn) (h : ν₁ ≤ ν₂) :
    cont xn xo ν₁ ≤ cont xn xo ν₂ := by
  have hl : log xo ≤ log xn := log_le_log ho hle
  unfold cont
  apply exp_le_exp.mpr
  nlinarith

/-- For `xn ≤ xo` the relaxed value decreases with `ν`. -/
theorem cont_anti {xn xo ν₁ ν₂ : ℝ} (hn : 0 < xn) (hle : xn ≤ xo) (h : ν₁ ≤ ν₂) :
    cont xn xo ν₂ ≤ cont xn xo ν₁ := by
  have hl : log xn ≤ log xo := log_le_log hn hle
  unfold cont
  apply exp_le_exp.mpr
  nlinarith

/-- For `ν ∈ [0, 1]` the relaxed value lies between the old and the new value. -/
theorem cont_between {xn xo ν : ℝ} (hn : 0 < xn) (ho : 0 < xo) (h0 : 0 ≤ ν) (h1 : ν ≤ 1) :
    min xo xn ≤ cont xn xo ν ∧ cont xn xo ν ≤ max xo xn := by
  rcases le_total xo xn with hle | hle
  · rw [min_eq_left hle, max_eq_right hle]
    have a := cont_mono ho hle h0
    have b := cont_mono ho hle h1
    rw [cont_zero xn ho] at a
    rw [cont_one xo hn] at b
    exact ⟨a, b⟩
  · rw [min_eq_right hle, max_eq_left hle]
    have a := cont_anti hn hle h1
    have b := cont_anti hn hle h0
    rw [cont_one xo hn] at a
    rw [cont_zero xn ho] at b
    exact ⟨a, b⟩

/-- Julia's `clamp(x, lo, hi)`. -/
noncomputable def clampJ (x lo hi : ℝ) : ℝ := if hi < x then hi else if x < lo then lo else x

/-- After the clamp the viscosity lies in the cutoff interval. -/
theorem clampJ_mem {lo hi : ℝ} (x : ℝ) (h : lo ≤ hi) : lo ≤ clampJ x lo hi ∧ clampJ x lo hi ≤ hi := by
  unfold clampJ
  split_ifs <;> constructor <;> linarith

end JustRelax.Continuation
