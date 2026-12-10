module

public import Mathlib.Algebra.BigOperators.Intervals
public import Mathlib.Algebra.Order.Field.Basic
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.NormNum
public import Mathlib.Tactic.Ring
public import JustRelax.Conduction

@[expose] public section

/-!
The enthalpy formulation of `heatdiffusion_PT!` (`src/thermal_diffusion/`), in exact arithmetic.

`enthalpy_change` (`DiffusionPT_GeoParams.jl`) stores
`ΔE = ρ(Told) [h(T) - h(Told) + Q_L (ϕ(T) - ϕ(Told))]` in a cell. `compute_pt_thermal_arrays!`
(`DiffusionPT_coefficients.jl`) sets the capacity to the largest of the secant `ΔE / (T - Told)`,
the tangent `∂E/∂T`, and the capacity of the previous iteration. The enthalpy `update_T!`
(`DiffusionPT_kernels.jl`) takes the step `T + dτ R / (1 + dτ c / Δt)` from the residual
`R = -ΔE / Δt - div q + S`; `idt` is `1 / Δt`. The temperature-formulation `update_T!` is
`updateTemp`, with `F = -div q + S`.

In a cell whose fluxes and sources are held fixed, `R(T) = -idt · m · (T - T*)`, where `T*` is
the temperature that zeroes the residual and `m` is the secant slope of `ΔE` between `T` and
`T*`, or `∂E/∂T` when the update is linearized about `T*`.
-/
namespace JustRelax.Enthalpy

open JustRelax.Grid JustRelax.Conduction

variable {K : Type*} [Field K]

/-- Enthalpy change per unit volume of one phase, `enthalpy_change`. -/
def enthalpyChange (ρ QL : K) (h ϕ : K → K) (T Told : K) : K :=
  ρ * (h T - h Told + QL * (ϕ T - ϕ Told))

/-- Enthalpy update of `update_T!`. -/
def update (dτ c idt T R : K) : K := T + dτ * R / (1 + dτ * c * idt)

/-- Temperature-formulation update of `update_T!`, with `F = -div q + S`. -/
def updateTemp (dτ ρCp idt T Told F : K) : K :=
  (dτ * (F + Told * ρCp * idt) + T) / (1 + dτ * ρCp * idt)

/-- Error amplification of one update: `update - T* = gain · (T - T*)`. -/
def gain (dτ idt c m : K) : K := (1 + dτ * idt * (c - m)) / (1 + dτ * idt * c)

/-- Storage of the temperature formulation, with `ρCp` at the new temperature. -/
def tempStorage (ρCp : K → K) (T Told : K) : K := ρCp T * (T - Told)

/-- Capacity of `compute_pt_thermal_arrays!`: secant, tangent, previous iteration. -/
def capacity {L : Type*} [LinearOrder L] (sec tan prev : L) : L := max (max sec tan) prev

/-- With constant `ρ` and `Cp` and no latent heat, the capacity stays `ρ Cp` in every iteration
of a solve that starts it at `0`. -/
theorem capacity_const {L : Type*} [LinearOrder L] {ρCp prev : L} (hprev : prev ≤ ρCp) :
    capacity ρCp ρCp prev = ρCp := by
  simp [capacity, hprev]

/-- With `R = -idt · m · (T - T*)`, the update multiplies the error by `gain`. -/
theorem update_error {dτ c idt m T Tstar : K} (hden : 1 + dτ * c * idt ≠ 0) :
    update dτ c idt T (-(idt * m) * (T - Tstar)) - Tstar = gain dτ idt c m * (T - Tstar) := by
  have hden' : 1 + dτ * idt * c ≠ 0 := by rwa [mul_right_comm]
  unfold update gain
  field_simp
  ring

/-- With constant `ρ` and `Cp` and no latent heat, the secant is `ρ Cp`. -/
theorem secant_const {ρ Cp h0 T Told : K} (ϕ : K → K) (hT : T ≠ Told) :
    enthalpyChange ρ 0 (fun T => h0 + Cp * T) ϕ T Told / (T - Told) = ρ * Cp := by
  have : T - Told ≠ 0 := sub_ne_zero.mpr hT
  unfold enthalpyChange
  field_simp
  ring

/-- With constant `ρ` and `Cp` and no latent heat, the enthalpy update is the
temperature-formulation update. -/
theorem updates_agree {dτ ρ Cp h0 idt T Told F : K} (ϕ : K → K)
    (hden : 1 + dτ * (ρ * Cp) * idt ≠ 0) :
    update dτ (ρ * Cp) idt T (-(enthalpyChange ρ 0 (fun T => h0 + Cp * T) ϕ T Told) * idt + F) =
      updateTemp dτ (ρ * Cp) idt T Told F := by
  unfold update updateTemp enthalpyChange
  rw [eq_div_iff hden, add_mul, div_mul_cancel₀ _ hden]
  ring

/-- With constant `ρ`, the enthalpy changes of successive steps sum to the change over all of
them, for any `h` and `ϕ`: the stored energy is a function of state. -/
theorem enthalpy_telescopes (ρ QL : K) (h ϕ : K → K) (T : ℕ → K) (N : ℕ) :
    ∑ k ∈ Finset.range N, enthalpyChange ρ QL h ϕ (T (k + 1)) (T k) =
      enthalpyChange ρ QL h ϕ (T N) (T 0) := by
  have hk : ∀ k, enthalpyChange ρ QL h ϕ (T (k + 1)) (T k) =
      ρ * (h (T (k + 1)) + QL * ϕ (T (k + 1))) - ρ * (h (T k) + QL * ϕ (T k)) := by
    intro k
    unfold enthalpyChange
    ring
  simp_rw [hk]
  rw [Finset.sum_range_sub (fun k => ρ * (h (T k) + QL * ϕ (T k)))]
  unfold enthalpyChange
  ring

section Ordered

variable [LinearOrder K] [IsStrictOrderedRing K]

/-- The update leaves `T` unchanged exactly when the residual vanishes. -/
theorem update_fixed_iff {dτ c idt T R : K} (hdτ : dτ ≠ 0) (hden : 1 + dτ * c * idt ≠ 0) :
    update dτ c idt T R = T ↔ R = 0 := by
  unfold update
  constructor
  · intro h
    have h' : dτ * R / (1 + dτ * c * idt) = 0 := by linarith
    rcases div_eq_zero_iff.mp h' with h'' | h''
    · exact (mul_eq_zero.mp h'').resolve_left hdτ
    · exact absurd h'' hden
  · intro h
    simp [h]

/-- If the capacity bounds the slope, `0 ≤ m ≤ c`, the gain lies in `[0, 1]`. -/
theorem gain_mem {dτ idt c m : K} (hdτ : 0 < dτ) (hidt : 0 < idt) (hm : 0 ≤ m) (hmc : m ≤ c) :
    0 ≤ gain dτ idt c m ∧ gain dτ idt c m ≤ 1 := by
  have ha : 0 < dτ * idt := mul_pos hdτ hidt
  have hc : 0 ≤ dτ * idt * c := mul_nonneg ha.le (hm.trans hmc)
  have hcm : 0 ≤ dτ * idt * (c - m) := mul_nonneg ha.le (sub_nonneg.mpr hmc)
  have ham : 0 ≤ dτ * idt * m := mul_nonneg ha.le hm
  have hD : 0 < 1 + dτ * idt * c := by linarith
  unfold gain
  refine ⟨div_nonneg (by linarith) hD.le, (div_le_one hD).mpr ?_⟩
  linarith [show dτ * idt * (c - m) = dτ * idt * c - dτ * idt * m by ring]

/-- No overshoot: if the capacity bounds the secant slope toward `T*`, the update moves
toward `T*` without crossing it, for every pseudo-time step. -/
theorem no_overshoot {dτ c idt m T Tstar : K} (hdτ : 0 < dτ) (hidt : 0 < idt) (hm : 0 ≤ m)
    (hmc : m ≤ c) :
    |update dτ c idt T (-(idt * m) * (T - Tstar)) - Tstar| ≤ |T - Tstar| ∧
      0 ≤ (update dτ c idt T (-(idt * m) * (T - Tstar)) - Tstar) * (T - Tstar) := by
  have hden : 1 + dτ * c * idt ≠ 0 := by
    have : 0 ≤ dτ * c * idt := mul_nonneg (mul_nonneg hdτ.le (hm.trans hmc)) hidt.le
    exact (by linarith : (0 : K) < 1 + dτ * c * idt).ne'
  obtain ⟨hg0, hg1⟩ := gain_mem hdτ hidt hm hmc
  rw [update_error hden, abs_mul, abs_of_nonneg hg0, mul_assoc]
  exact ⟨mul_le_of_le_one_left (abs_nonneg _) hg1, mul_nonneg hg0 (mul_self_nonneg _)⟩

/-- The linearized update contracts for every pseudo-time step if and only if the capacity is
at least half the slope `∂E/∂T`. -/
theorem contracts_iff {idt c m : K} (hidt : 0 < idt) (hm : 0 < m) (hc : 0 < c) :
    (∀ dτ, 0 < dτ → |gain dτ idt c m| < 1) ↔ m ≤ 2 * c := by
  constructor
  · intro h
    by_contra hlt
    have hd : 0 < m - 2 * c := by linarith [not_le.mp hlt]
    have hdτ : 0 < 2 / (idt * (m - 2 * c)) := by positivity
    have hg : gain (2 / (idt * (m - 2 * c))) idt c m = -1 := by
      have hD : 1 + 2 / (idt * (m - 2 * c)) * idt * c ≠ 0 := by
        have : 0 ≤ 2 / (idt * (m - 2 * c)) * idt * c := by positivity
        linarith
      unfold gain
      rw [div_eq_iff hD]
      field_simp
      ring
    have := h _ hdτ
    rw [hg, abs_neg, abs_one] at this
    exact lt_irrefl _ this
  · intro hmc dτ hdτ
    have ha : 0 < dτ * idt := mul_pos hdτ hidt
    have hac : 0 < dτ * idt * c := mul_pos ha hc
    have ham : 0 < dτ * idt * m := mul_pos ha hm
    have ham2 : dτ * idt * m ≤ dτ * idt * (2 * c) := mul_le_mul_of_nonneg_left hmc ha.le
    have hD : 0 < 1 + dτ * idt * c := by linarith
    unfold gain
    rw [abs_lt, lt_div_iff₀ hD, div_lt_one hD]
    constructor <;> nlinarith

/-- The capacity of `compute_pt_thermal_arrays!` makes the linearized update contract for
every pseudo-time step, whatever the secant and the previous capacity. -/
theorem capacity_contracts {idt sec tan prev : K} (hidt : 0 < idt) (htan : 0 < tan) :
    ∀ dτ, 0 < dτ → |gain dτ idt (capacity sec tan prev) tan| < 1 := by
  have hle : tan ≤ capacity sec tan prev := (le_max_right sec tan).trans (le_max_left _ prev)
  exact (contracts_iff hidt htan (htan.trans_le hle)).mpr (by linarith)

/-- A converged step balances energy: on an axis of `n` cells whose residuals
`-ΔE / Δt - div q + S` all vanish, `Σ width · ΔE / Δt = Σ width · S - (q n - q 0)`. -/
theorem converged_budget {x : ℕ → K} {n : ℕ} (hx : StrictNodes x n) (ΔE S q : ℕ → K) (idt : K)
    (hR : ∀ i < n, -(ΔE i) * idt - dxi x q i + S i = 0) :
    ∑ i ∈ Finset.range n, width x i * ΔE i * idt =
      ∑ i ∈ Finset.range n, width x i * S i - (q n - q 0) := by
  rw [← budget hx q, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i hi => ?_
  have := hR i (Finset.mem_range.mp hi)
  linear_combination (-(width x i)) * this

/-- The temperature-formulation storage is not a function of state when `ρCp` depends on `T`:
with `ρCp = 1 + T`, one step from `0` to `2` stores `6`, two steps through `1` store `5`. -/
theorem tempStorage_path_dependent :
    tempStorage (fun T : ℚ => 1 + T) 2 0 ≠
      tempStorage (fun T : ℚ => 1 + T) 1 0 + tempStorage (fun T : ℚ => 1 + T) 2 1 := by
  norm_num [tempStorage]

end Ordered

end JustRelax.Enthalpy
