module

public import Mathlib.Algebra.BigOperators.Field
public import Mathlib.Algebra.BigOperators.Ring.Finset
public import Mathlib.Algebra.Order.BigOperators.Group.Finset
public import Mathlib.Algebra.Order.Field.Basic
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Positivity
public import Mathlib.Tactic.Ring

@[expose] public section

/-!
Air exclusion from the phase averages of the variational solvers, in exact arithmetic.

A cell holds the phase fractions `w` of the phases `s`, with air `a ∈ s`. `fn_ratio` is the
phase average `mix`. `viscosity_phase_ratio(air_phase, w)` (`src/rheology/Viscosity.jl`)
replaces `w` by `renorm`: air set to zero, the rock phases divided by their total. The
variational solvers (`src/variational_stokes/`, `src/DYREL/*_VS.jl`, `variational3D.jl`)
average every material property with `renorm`, so a cut cell carries rock properties only
and the rock-volume weight `ϕ` enters once, through the operator.
-/
namespace JustRelax.AirPhase

variable {ι K : Type*} [Field K] [DecidableEq ι] {s : Finset ι} {a : ι} {w q : ι → K}

/-- `fn_ratio`: the phase-weighted average of a property `q`. -/
def mix (s : Finset ι) (w q : ι → K) : K := ∑ i ∈ s, w i * q i

/-- The rock fraction of the cell: every phase but air. -/
def rock (s : Finset ι) (a : ι) (w : ι → K) : K := ∑ i ∈ s.erase a, w i

/-- `correct_phase_ratio`: air set to zero, the other phases divided by the rock fraction. -/
def renorm (s : Finset ι) (a : ι) (w : ι → K) (i : ι) : K :=
  if i = a then 0 else w i / rock s a w

theorem renorm_air : renorm s a w a = 0 := by
  simp [renorm]

/-- The corrected fractions sum to one whenever the cell holds rock. -/
theorem renorm_sum (ha : a ∈ s) (h : rock s a w ≠ 0) : ∑ i ∈ s, renorm s a w i = 1 := by
  rw [← Finset.add_sum_erase s _ ha]
  have hs : ∑ i ∈ s.erase a, renorm s a w i = (∑ i ∈ s.erase a, w i) / rock s a w := by
    rw [Finset.sum_div]
    exact Finset.sum_congr rfl fun i hi => by
      rw [renorm, ite_eq_right (Finset.ne_of_mem_erase hi)]
  rw [hs, renorm_air, zero_add]
  exact div_self h

/-- The corrected average is the rock-only weighted mean. -/
theorem mix_renorm (ha : a ∈ s) :
    mix s (renorm s a w) q = mix (s.erase a) w q / rock s a w := by
  unfold mix
  rw [← Finset.add_sum_erase s _ ha, Finset.sum_div, renorm_air, zero_mul, zero_add]
  exact Finset.sum_congr rfl fun i hi => by
    rw [renorm, ite_eq_right (Finset.ne_of_mem_erase hi), div_mul_eq_mul_div]

/-- A cell of one rock phase `r` and air: the corrected average is the rock's own value. -/
theorem mix_renorm_pair {r : ι} (h : r ≠ a) (hw : w r ≠ 0) :
    mix {r, a} (renorm {r, a} a w) q = q r := by
  have he : ({r, a} : Finset ι).erase a = {r} := by
    ext x
    simp only [Finset.mem_erase, Finset.mem_insert, Finset.mem_singleton]
    constructor
    · rintro ⟨hx, hx' | hx'⟩
      · exact hx'
      · exact absurd hx' hx
    · rintro rfl
      exact ⟨h, Or.inl rfl⟩
  rw [mix_renorm (by simp)]
  simp only [mix, rock, he, Finset.sum_singleton]
  exact mul_div_cancel_left₀ (q r) hw

section Ordered

variable [LinearOrder K] [IsStrictOrderedRing K]

/-- With nonnegative fractions the corrected average lies between the rock values: no air
property (`Kb = ∞`, `G = ∞`, `α = 0`, zero strength) can enter it. -/
theorem mix_renorm_bounds (ha : a ∈ s) (hw : ∀ i ∈ s, 0 ≤ w i) (hr : 0 < rock s a w) {m M : K}
    (hlo : ∀ i ∈ s.erase a, m ≤ q i) (hhi : ∀ i ∈ s.erase a, q i ≤ M) :
    m ≤ mix s (renorm s a w) q ∧ mix s (renorm s a w) q ≤ M := by
  rw [mix_renorm ha]
  unfold mix
  constructor
  · rw [le_div_iff₀ hr, rock, Finset.mul_sum]
    exact Finset.sum_le_sum fun i hi => by
      rw [mul_comm]
      exact mul_le_mul_of_nonneg_left (hlo i hi) (hw i (Finset.mem_of_mem_erase hi))
  · rw [div_le_iff₀ hr, rock, Finset.mul_sum]
    exact Finset.sum_le_sum fun i hi => by
      rw [mul_comm M]
      exact mul_le_mul_of_nonneg_left (hhi i hi) (hw i (Finset.mem_of_mem_erase hi))

/-- `compute_stress_DYREL!` on a cell of rock fraction `f` and air `1 - f`: the rock's share is
returned to its yield stress `τy`, the air's keeps the trial stress `τ`. Averaged by the raw
fractions, the cell stress overshoots the yield stress by `(1 - f) (τ - τy)`; with `renorm`
(`mix_renorm_pair`) it is `τy`. -/
theorem mixed_stress_overshoot (f τ τy : K) :
    f * τy + (1 - f) * τ - τy = (1 - f) * (τ - τy) := by
  ring

theorem mixed_stress_outside_yield {f τ τy : K} (hf : f < 1) (hτ : τy < τ) :
    τy < f * τy + (1 - f) * τ := by
  nlinarith [mul_pos (sub_pos.mpr hf) (sub_pos.mpr hτ)]

end Ordered

/-- A property the air lacks (`ΔPψ`, `α`) is scaled by the rock fraction when air is mixed in. -/
theorem mixed_dilution (f x : K) : f * x + (1 - f) * 0 = f * x := by
  ring

/-- Weighting an air-diluted average by the rock fraction again counts that fraction twice:
the result misses `f · rock` by `f (1 - f) (air - rock)`. -/
theorem double_count (f rockValue airValue : K) :
    f * (f * rockValue + (1 - f) * airValue) - f * rockValue =
      f * (1 - f) * (airValue - rockValue) := by
  ring

section Gershgorin

variable [LinearOrder K] [IsStrictOrderedRing K]

/-- The viscoelastic viscosity `η / (1 + η / (G dt))` of `_ηve` (`src/DYREL/Gershgorin.jl`). -/
def ηve (η G dt : K) : K := η / (1 + η / (G * dt))

/-- The Gershgorin diagonal built from `η` instead of `ηve` is too large by `1 + η / (G dt)`:
the factor the air's `G = ∞` removes from the bound of a cut cell. -/
theorem ηve_ratio {η G dt : K} (hη : 0 < η) :
    η / ηve η G dt = 1 + η / (G * dt) := by
  rw [ηve, div_div_eq_mul_div, mul_div_cancel_left₀ _ hη.ne']

theorem ηve_le {η G dt : K} (hη : 0 < η) (hG : 0 < G) (hdt : 0 < dt) : ηve η G dt ≤ η := by
  have : 0 ≤ η / (G * dt) := by positivity
  exact div_le_self hη.le (by linarith)

end Gershgorin

end JustRelax.AirPhase
