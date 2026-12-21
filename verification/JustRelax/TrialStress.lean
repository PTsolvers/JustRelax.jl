module

public import Mathlib.Algebra.BigOperators.Fin
public import Mathlib.Algebra.BigOperators.Ring.Finset
public import Mathlib.Algebra.Order.BigOperators.Group.Finset
public import Mathlib.Algebra.Order.Field.Basic
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.LinearCombination
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.NormNum
public import Mathlib.Tactic.Positivity
public import Mathlib.Tactic.Ring
public import JustRelax.Averages
public import JustRelax.AirPhase
public import JustRelax.ReturnMapping

@[expose] public section

/-!
Visco-elastic trial stresses of the stress kernels, in exact arithmetic.

Every staggered location forms the trial stress `T = 2 η_ve (ε + τ_o / (2 Ḡ dt))` of the
components it owns (`trial_stress`, `visco_elastic`, `visco_elastic_trial`,
`src/rheology/StressUpdate.jl`), with the viscosity `η` of the location (a harmonic phase mean,
computed by the caller), the arithmetic phase mean `Ḡ = Σ_p r_p G_p` of the shear modulus and
`η_ve = η / (1 + η / (Ḡ dt))`. Other locations take the mean of the trial stresses of the
owners (`av_clamped`, `av_valid`, `_av_valid`), and the return mapping acts on that trial
tensor (`plastic_correction`, `src/rheology/CapReturnMapping.jl`): each phase returns it with
its own plastic law and the results are summed by phase ratio (`compute_local_stress`,
`src/DYREL/stress_kernels.jl`). APT relaxes each stored component toward the result
(`update_stresses_center_vertex_ps!`, `edge_stress_APT!`, `src/stokes/StressKernels.jl`) with
`dτ_r = 1 / (θ + a + 1)` and `a = η / (Ḡ dt)` from `trial_viscosity`. Shear heating
(`src/thermal_diffusion/ShearHeating.jl`) takes the mean of the owners' own dissipations.

The Julia functions take `inv(G dt)`, written `g` here, so that `G = Inf` gives `g = 0` and
`η_ve = η`. The statements are over an ordered field; floating-point rounding is not modeled.
-/
namespace JustRelax.TrialStress

open Finset

variable {ι K : Type*} [Field K] [LinearOrder K] [IsStrictOrderedRing K]

/-! ### Visco-elastic viscosity -/

/-- `visco_elastic`: `η / (1 + η * inv(G dt))` with `g = inv(G dt)`. -/
def ηve (η g : K) : K := η / (1 + η * g)

omit [LinearOrder K] [IsStrictOrderedRing K] in
/-- The same viscosity as the Gershgorin `ηve` of `AirPhase`. -/
theorem ηve_eq_airPhase (η G dt : K) : ηve η (G * dt)⁻¹ = AirPhase.ηve η G dt := by
  simp [ηve, AirPhase.ηve, div_eq_mul_inv]

theorem ηve_pos {η g : K} (hη : 0 < η) (hg : 0 ≤ g) : 0 < ηve η g := by
  unfold ηve; positivity

theorem ηve_le {η g : K} (hη : 0 < η) (hg : 0 ≤ g) : ηve η g ≤ η :=
  div_le_self hη.le (by nlinarith)

omit [LinearOrder K] [IsStrictOrderedRing K] in
/-- An infinite shear modulus (`inv(G dt) = 0`) leaves the viscosity unchanged. -/
theorem ηve_zero (η : K) : ηve η 0 = η := by
  simp [ηve]

/-- Viscous and elastic elements in series: `η_ve = η G dt / (η + G dt)`. -/
theorem ηve_series {η x : K} (hη : 0 < η) (hx : 0 < x) : ηve η x⁻¹ = η * x / (η + x) := by
  unfold ηve
  have : (0 : K) < η + x := by linarith
  field_simp
  ring

theorem ηve_le_Gdt {η x : K} (hη : 0 < η) (hx : 0 < x) : ηve η x⁻¹ ≤ x := by
  rw [ηve_series hη hx, div_le_iff₀ (by linarith)]
  nlinarith

/-- Distance to the viscous limit: `η - η_ve = η² / (η + G dt)`, which vanishes as `G dt → ∞`. -/
theorem η_sub_ηve {η x : K} (hη : 0 < η) (hx : 0 < x) : η - ηve η x⁻¹ = η ^ 2 / (η + x) := by
  rw [ηve_series hη hx]
  have : (0 : K) < η + x := by linarith
  field_simp
  ring

/-- Distance to the elastic limit: `G dt - η_ve = (G dt)² / (η + G dt)`, which vanishes as
`η → ∞`. -/
theorem Gdt_sub_ηve {η x : K} (hη : 0 < η) (hx : 0 < x) : x - ηve η x⁻¹ = x ^ 2 / (η + x) := by
  rw [ηve_series hη hx]
  have : (0 : K) < η + x := by linarith
  field_simp
  ring

/-- `trial_viscosity` for a single phase: `η / η_ve - 1 = η / (G dt)`. -/
theorem trialViscosity_single {η g : K} (hη : 0 < η) (hg : 0 ≤ g) : η / ηve η g - 1 = η * g := by
  have h : (0 : K) < 1 + η * g := by nlinarith
  unfold ηve
  field_simp
  ring

/-- The arithmetic phase mean `Ḡ = Σ_p r_p G_p` of the shear modulus (`fn_ratio`). -/
def Gmix (s : Finset ι) (r G : ι → K) : K := ∑ p ∈ s, r p * G p

/-- `trial_viscosity` returns `a = η inv(Ḡ dt)`, nonnegative for nonnegative fractions and
moduli. -/
theorem trialViscosity_nonneg {s : Finset ι} {r G : ι → K} {η dt : K} (hr : ∀ p ∈ s, 0 ≤ r p)
    (hG : ∀ p ∈ s, 0 ≤ G p) (hη : 0 ≤ η) (hdt : 0 ≤ dt) : 0 ≤ η * (Gmix s r G * dt)⁻¹ := by
  have : 0 ≤ Gmix s r G := Finset.sum_nonneg fun p hp => mul_nonneg (hr p hp) (hG p hp)
  positivity

/-- `η_ve` is concave in `G dt`: for two phases, the `η_ve` of the mean modulus `Ḡ`, which the
stress kernels and the Gershgorin `_ηve` (`src/DYREL/Gershgorin.jl`) both use, is at least the
mean of the phase values `η_ve,p`. The gap is
`η² r (1 - r) (x₁ - x₂)² / ((η + x₁)(η + x₂)(η + r x₁ + (1 - r) x₂))`. -/
theorem ηve_concave {η x₁ x₂ r : K} (hη : 0 < η) (hx₁ : 0 < x₁) (hx₂ : 0 < x₂) (hr0 : 0 ≤ r)
    (hr1 : r ≤ 1) :
    r * ηve η x₁⁻¹ + (1 - r) * ηve η x₂⁻¹ ≤ ηve η (r * x₁ + (1 - r) * x₂)⁻¹ := by
  have hx : 0 < r * x₁ + (1 - r) * x₂ := by
    rcases le_total x₁ x₂ with h | h
    · nlinarith [mul_nonneg (sub_nonneg.mpr hr1) (sub_nonneg.mpr h)]
    · nlinarith [mul_nonneg hr0 (sub_nonneg.mpr h)]
  rw [ηve_series hη hx₁, ηve_series hη hx₂, ηve_series hη hx]
  have h₁ : (0 : K) < η + x₁ := by linarith
  have h₂ : (0 : K) < η + x₂ := by linarith
  have h₃ : (0 : K) < η + (r * x₁ + (1 - r) * x₂) := by linarith
  have key : η * (r * x₁ + (1 - r) * x₂) / (η + (r * x₁ + (1 - r) * x₂)) -
      (r * (η * x₁ / (η + x₁)) + (1 - r) * (η * x₂ / (η + x₂))) =
      η ^ 2 * r * (1 - r) * (x₁ - x₂) ^ 2 /
        ((η + x₁) * (η + x₂) * (η + (r * x₁ + (1 - r) * x₂))) := by
    field_simp
    ring
  have : 0 ≤ η ^ 2 * r * (1 - r) * (x₁ - x₂) ^ 2 /
      ((η + x₁) * (η + x₂) * (η + (r * x₁ + (1 - r) * x₂))) := by
    have : 0 ≤ 1 - r := by linarith
    positivity
  linarith

/-! ### APT relaxation toward the returned trial stress -/

/-- One APT pseudo-time step of a stored component `τ`:
`τ + dτ_r ((1 + a)(T - τ) - 2 η ε_pl)` with `dτ_r = 1 / (θ + a + 1)`. -/
def aptStep (θ a η T εpl τ : K) : K := τ + (θ + a + 1)⁻¹ * ((1 + a) * (T - τ) - 2 * η * εpl)

/-- The stress the step relaxes toward, `T - 2 (η / (1 + a)) ε_pl`. -/
def aptTarget (a η T εpl : K) : K := T - 2 * (η / (1 + a)) * εpl

/-- The step contracts the distance to its target by `θ / (θ + a + 1)`, for fixed `ε_pl`. -/
theorem aptStep_sub_target {θ a : K} (η T εpl τ : K) (hθ : 0 ≤ θ) (ha : -1 < a) :
    aptStep θ a η T εpl τ - aptTarget a η T εpl =
      θ / (θ + a + 1) * (τ - aptTarget a η T εpl) := by
  have h1 : (1 + a) ≠ 0 := by linarith
  have h2 : (θ + a + 1) ≠ 0 := by linarith
  unfold aptStep aptTarget
  field_simp
  ring

theorem aptFactor_mem {θ a : K} (hθ : 0 ≤ θ) (ha : -1 < a) :
    0 ≤ θ / (θ + a + 1) ∧ θ / (θ + a + 1) < 1 := by
  have h : 0 < θ + a + 1 := by linarith
  exact ⟨div_nonneg hθ h.le, (div_lt_one h).mpr (by linarith)⟩

/-- The target is the only fixed point, whatever `θ`. -/
theorem aptStep_fixed_iff {θ a : K} (η T εpl τ : K) (hθ : 0 ≤ θ) (ha : -1 < a) :
    aptStep θ a η T εpl τ = τ ↔ τ = aptTarget a η T εpl := by
  have hd := aptStep_sub_target η T εpl τ hθ ha
  have h1 : 1 - θ / (θ + a + 1) ≠ 0 := (sub_pos.mpr (aptFactor_mem hθ ha).2).ne'
  constructor
  · intro h
    rw [h] at hd
    have : (1 - θ / (θ + a + 1)) * (τ - aptTarget a η T εpl) = 0 := by linear_combination hd
    rcases mul_eq_zero.mp this with h2 | h2
    · exact absurd h2 h1
    · linear_combination h2
  · intro h
    subst h
    have := aptStep_sub_target η T εpl (aptTarget a η T εpl) hθ ha
    rw [sub_self, mul_zero] at this
    linear_combination this

/-- `n` steps from `τ₀` leave `(θ / (θ + a + 1))ⁿ` of the initial distance to the target. -/
theorem aptStep_iterate {θ a : K} (η T εpl : K) (hθ : 0 ≤ θ) (ha : -1 < a) (n : ℕ) (τ₀ : K) :
    (aptStep θ a η T εpl)^[n] τ₀ - aptTarget a η T εpl =
      (θ / (θ + a + 1)) ^ n * (τ₀ - aptTarget a η T εpl) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Function.iterate_succ_apply', aptStep_sub_target η T εpl _ hθ ha, ih, pow_succ]
    ring

/-- With `a = η / η_ve - 1`, the target is the return `T - 2 η_ve ε_pl` of `plastic_correction`
on the trial stress. -/
theorem aptTarget_viscosityRatio {η ηv : K} (T εpl : K) (hη : η ≠ 0) :
    aptTarget (η / ηv - 1) η T εpl = T - 2 * ηv * εpl := by
  unfold aptTarget
  have : 1 + (η / ηv - 1) = η / ηv := by ring
  rw [this, div_div_eq_mul_div, mul_div_cancel_left₀ _ hη]

omit [LinearOrder K] [IsStrictOrderedRing K] in
/-- With `a = η inv(Ḡ dt)` as `trial_viscosity` returns it, the target is `T - 2 η_ve ε_pl`. -/
theorem aptTarget_trialViscosity (η g T εpl : K) :
    aptTarget (η * g) η T εpl = T - 2 * ηve η g * εpl := by
  simp [aptTarget, ηve, add_comm]

/-! ### Trial stress and the mean of the owners -/

/-- `visco_elastic_trial`: `2 η_ve (ε + τ_o inv(G dt) / 2)` of one component. -/
def trial (η g ε τo : K) : K := 2 * ηve η g * (ε + τo * (g / 2))

/-- `trial_stress` written with the Maxwell form `2 η_ve ε + η_ve / (G dt) τ_o`. -/
theorem trial_maxwell (η g ε τo : K) : trial η g ε τo = 2 * ηve η g * ε + ηve η g * g * τo := by
  unfold trial; ring

/-- Consistency: where every owner holds the same material, strain rate and old stress, the
mean of their trial stresses (`av_clamped`, `_av_valid`, the center's mean of its four vertices
or edges) is the trial stress the reader would form itself. -/
theorem owner_mean_uniform (η g ε τo : K) :
    (trial η g ε τo + trial η g ε τo + trial η g ε τo + trial η g ε τo) / 4 = trial η g ε τo := by
  ring

/-- The rule the owner mean replaces: a reader of viscosity `η_c` and modulus `G_c`
(`x_c = G_c dt`) multiplied the mean strain rate of its owners by its own `2 η_ve`. Without
old stress, at a point whose owners all have `η_w`, `G_w` and strain rate `ε`, the two rules
differ by `2 ε (η_ve,c - η_ve,w)`. -/
theorem reader_minus_owner (ηc xc ηw xw ε : K) :
    trial ηc xc⁻¹ ε 0 - (trial ηw xw⁻¹ ε 0 + trial ηw xw⁻¹ ε 0 + trial ηw xw⁻¹ ε 0 +
      trial ηw xw⁻¹ ε 0) / 4 = 2 * ε * (ηve ηc xc⁻¹ - ηve ηw xw⁻¹) := by
  unfold trial; ring

/-- Ratio of the reader's rule to the owner mean, `η_ve(η_c, G_c) / η_ve(η_w, G_w)`. -/
def readerRatio (ηc Gc ηw Gw dt : K) : K := ηve ηc (Gc * dt)⁻¹ / ηve ηw (Gw * dt)⁻¹

theorem readerRatio_eq {ηc Gc ηw Gw dt : K} (hηc : 0 < ηc) (hGc : 0 < Gc) (hηw : 0 < ηw)
    (hGw : 0 < Gw) (hdt : 0 < dt) :
    readerRatio ηc Gc ηw Gw dt = ηc * Gc * (ηw + Gw * dt) / (ηw * Gw * (ηc + Gc * dt)) := by
  unfold readerRatio
  have hc : 0 < Gc * dt := mul_pos hGc hdt
  have hw : 0 < Gw * dt := mul_pos hGw hdt
  rw [ηve_series hηc hc, ηve_series hηw hw]
  have : (0 : K) < ηc + Gc * dt := by linarith
  have : (0 : K) < ηw + Gw * dt := by linarith
  field_simp

/-- Where the reader relaxes more slowly than its owners (`η_c / G_c > η_w / G_w`, a stiff
point among weak ones), the ratio grows strictly with `dt`. -/
theorem readerRatio_strictMono {ηc Gc ηw Gw dt₁ dt₂ : K} (hηc : 0 < ηc) (hGc : 0 < Gc)
    (hηw : 0 < ηw) (hGw : 0 < Gw) (hdt₁ : 0 < dt₁) (hdt : dt₁ < dt₂)
    (hstiff : ηw * Gc < ηc * Gw) :
    readerRatio ηc Gc ηw Gw dt₁ < readerRatio ηc Gc ηw Gw dt₂ := by
  have hdt₂ : 0 < dt₂ := hdt₁.trans hdt
  rw [readerRatio_eq hηc hGc hηw hGw hdt₁, readerRatio_eq hηc hGc hηw hGw hdt₂,
    div_lt_div_iff₀ (by positivity) (by positivity)]
  have hk : 0 < ηc * Gc * (ηw * Gw) := by positivity
  have hd : 0 < (dt₂ - dt₁) * (ηc * Gw - ηw * Gc) := mul_pos (by linarith) (by linarith)
  nlinarith [mul_pos hk hd]

/-- Between its limits: the ratio of the moduli as `dt → 0` and of the viscosities as
`dt → ∞`. -/
theorem readerRatio_bounds {ηc Gc ηw Gw dt : K} (hηc : 0 < ηc) (hGc : 0 < Gc) (hηw : 0 < ηw)
    (hGw : 0 < Gw) (hdt : 0 < dt) (hstiff : ηw * Gc < ηc * Gw) :
    Gc / Gw < readerRatio ηc Gc ηw Gw dt ∧ readerRatio ηc Gc ηw Gw dt < ηc / ηw := by
  rw [readerRatio_eq hηc hGc hηw hGw hdt]
  have hk : 0 < ηc * Gc * dt := by positivity
  constructor
  · rw [div_lt_div_iff₀ hGw (by positivity)]
    nlinarith [mul_pos hk (sub_pos.mpr hstiff), mul_pos hGc hGw]
  · rw [div_lt_div_iff₀ (by positivity) hηw]
    have hk' : 0 < ηw * Gw * dt := by positivity
    nlinarith [mul_pos (mul_pos hηc hηw) (mul_pos hdt (sub_pos.mpr hstiff))]

/-- The reader's own stress `2 η_ve,c ε` is at most `2 G_c dt ε`, and at least half of it while
`G_c dt ≤ η_c`: in a stiff reader it scales with `dt`, whatever its owners carry. -/
theorem reader_stress_Gdt {ηc x ε : K} (hηc : 0 < ηc) (hx : 0 < x) (hε : 0 ≤ ε) (hxη : x ≤ ηc) :
    x * ε ≤ trial ηc x⁻¹ ε 0 ∧ trial ηc x⁻¹ ε 0 ≤ 2 * x * ε := by
  have hle := ηve_le_Gdt hηc hx
  have hhalf : x / 2 ≤ ηve ηc x⁻¹ := by
    rw [ηve_series hηc hx, le_div_iff₀ (by linarith)]
    nlinarith
  unfold trial
  constructor <;> nlinarith

/-! ### Mean over the valid cells -/

/-- `_av_valid` (`src/rheology/StressUpdate.jl`) on the cells `c 0 … c 3`, which may repeat
where `clamped_indices` clamps at a wall: the sum of `ifelse(valid, A, 0)` over the count of
valid cells, and zero when none is. -/
def avValid (A : ι → K) (valid : ι → Bool) (c : Fin 4 → ι) : K :=
  if (∑ k, if valid (c k) then (1 : K) else 0) = 0 then 0
  else (∑ k, if valid (c k) then A (c k) else 0) / ∑ k, if valid (c k) then (1 : K) else 0

/-- The valid positions of the stencil. -/
def validSet (valid : ι → Bool) (c : Fin 4 → ι) : Finset (Fin 4) := univ.filter fun k => valid (c k)

omit [LinearOrder K] [IsStrictOrderedRing K] in
theorem count_eq (valid : ι → Bool) (c : Fin 4 → ι) :
    (∑ k, if valid (c k) then (1 : K) else 0) = (validSet valid c).card := by
  rw [validSet, Finset.card_filter]
  push_cast
  rfl

omit [LinearOrder K] [IsStrictOrderedRing K] in
theorem sum_eq (A : ι → K) (valid : ι → Bool) (c : Fin 4 → ι) :
    (∑ k, if valid (c k) then A (c k) else 0) = ∑ k ∈ validSet valid c, A (c k) := by
  rw [validSet, Finset.sum_filter]

/-- With at least one valid cell, the arithmetic mean of the valid ones. -/
theorem avValid_eq_arith (A : ι → K) (valid : ι → Bool) (c : Fin 4 → ι)
    (h : (validSet valid c).Nonempty) :
    avValid A valid c = Averages.arith (validSet valid c) (fun k => A (c k)) := by
  have hn : ((validSet valid c).card : K) ≠ 0 := Nat.cast_ne_zero.mpr h.card_pos.ne'
  simp only [avValid, count_eq, sum_eq, hn, Averages.arith, ↓reduceIte]

/-- All four valid: the plain mean `0.25 (A₁ + A₂ + A₃ + A₄)` of `av_clamped`, which
`av_valid` returns for `ϕ = nothing`. -/
theorem avValid_all (A : ι → K) (valid : ι → Bool) (c : Fin 4 → ι) (h : ∀ k, valid (c k)) :
    avValid A valid c = (A (c 0) + A (c 1) + A (c 2) + A (c 3)) / 4 := by
  simp [avValid, h, Fin.sum_univ_four]

omit [IsStrictOrderedRing K] in
/-- No valid cell: zero. -/
theorem avValid_none (A : ι → K) (valid : ι → Bool) (c : Fin 4 → ι) (h : ∀ k, valid (c k) = false) :
    avValid A valid c = 0 := by
  simp [avValid, h]

/-- A convex combination of the valid values: bounded by any bounds of them. -/
theorem avValid_bounds (A : ι → K) (valid : ι → Bool) (c : Fin 4 → ι)
    (h : (validSet valid c).Nonempty) {m M : K}
    (hlo : ∀ k ∈ validSet valid c, m ≤ A (c k)) (hhi : ∀ k ∈ validSet valid c, A (c k) ≤ M) :
    m ≤ avValid A valid c ∧ avValid A valid c ≤ M := by
  rw [avValid_eq_arith A valid c h]
  have hn : (0 : K) < (validSet valid c).card := Nat.cast_pos.mpr h.card_pos
  refine ⟨?_, Averages.arith_le _ h _ hhi⟩
  unfold Averages.arith
  rw [le_div_iff₀ hn]
  calc m * (validSet valid c).card = ∑ _k ∈ validSet valid c, m := by
        simp [Finset.sum_const, nsmul_eq_mul, mul_comm]
    _ ≤ ∑ k ∈ validSet valid c, A (c k) := Finset.sum_le_sum hlo

/-- A center's shear component in the variational DYREL kernel, `av(τ_trial.xy)`, divides by
four with masked owners carrying zero: `n / 4` times the mean of the `n` valid owners. -/
theorem zeroFill_mean (A : ι → K) (valid : ι → Bool) (c : Fin 4 → ι) :
    (∑ k, if valid (c k) then A (c k) else 0) / 4 =
      ((validSet valid c).card / 4 : K) * avValid A valid c := by
  rcases (validSet valid c).eq_empty_or_nonempty with he | hne
  · rw [sum_eq, he]; simp
  · have hn : ((validSet valid c).card : K) ≠ 0 := Nat.cast_ne_zero.mpr hne.card_pos.ne'
    rw [avValid_eq_arith A valid c hne, Averages.arith, sum_eq]
    field_simp

/-! ### Drucker–Prager return on the trial stress -/

/-- The multiplier of `plastic_correction` for Drucker–Prager with `ϕ = ψ = 0` and no
relaxation (`relλ = 1`): `λ = F(T) / (η_ve + η_reg)` with `F(T) = T_II - C`. -/
def lamDP (t C ηv ηreg : K) : K := (t - C) / (ηv + ηreg)

/-- The returned invariant `T_II - η_ve λ`. -/
def retDP (t C ηv ηreg : K) : K := t - ηv * lamDP t C ηv ηreg

/-- The return `τ = T - 2 η_ve λ ∂Q/∂τ` with `∂Q/∂τ = T / (2 T_II)`. `II` is any positively
homogeneous invariant, as the second invariant is. Then `τ_II = T_II - η_ve λ`, the stress
violates the yield surface by exactly `F(τ) = η_reg λ ≥ 0`, and lies on it for `η_reg = 0`. -/
theorem dp_return {n : ℕ} (II : (Fin n → K) → K) (hII : ∀ (a : K), 0 ≤ a → ∀ x, II (a • x) = a * II x)
    (T : Fin n → K) {C ηv ηreg : K} (hC : 0 ≤ C) (hF : C < II T) (hηv : 0 < ηv) (hreg : 0 ≤ ηreg) :
    II (T - (2 * ηv * lamDP (II T) C ηv ηreg) • ((2 * II T)⁻¹ • T)) = retDP (II T) C ηv ηreg ∧
      retDP (II T) C ηv ηreg - C = ηreg * lamDP (II T) C ηv ηreg ∧
      0 ≤ ηreg * lamDP (II T) C ηv ηreg ∧
      (ηreg = 0 → retDP (II T) C ηv ηreg - C = 0) := by
  set t := II T
  have ht : 0 < t := lt_of_le_of_lt hC hF
  obtain ⟨hlam, hc, hnn⟩ := ReturnMapping.no_overshoot t C ηv ηreg hC hF hηv hreg
  have hcons := ReturnMapping.consistency t C ηv ηreg hηv hreg
  simp only at hlam hc hnn hcons
  have hscale : T - (2 * ηv * lamDP t C ηv ηreg) • ((2 * t)⁻¹ • T) =
      (1 - ηv * lamDP t C ηv ηreg / t) • T := by
    ext k
    simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
    field_simp
  have hfac : 0 ≤ 1 - ηv * lamDP t C ηv ηreg / t := by
    rw [sub_nonneg, div_le_one ht]
    unfold lamDP; linarith
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [hscale, hII _ hfac, retDP, sub_mul, one_mul, div_mul_cancel₀ _ ht.ne']
  · unfold retDP lamDP; linear_combination hcons
  · exact mul_nonneg hreg hlam.le
  · intro h0
    unfold retDP lamDP; rw [h0] at hcons ⊢; linear_combination hcons

/-! ### Owners and non-owners

In a uniform field every owner of a component forms the same trial stress, so the trial tensor
of a non-owner, whose entries are means of four owners, is the owner's tensor, and any return
mapping (here any function of the tensor) gives the same result at both. -/

theorem nonowner_trial_eq {n : ℕ} (T : Fin n → K) :
    (fun i => (T i + T i + T i + T i) / 4) = T := by
  funext i; ring

theorem nonowner_return_eq {n : ℕ} {β : Type*} (R : (Fin n → K) → β) (T : Fin n → K) :
    R (fun i => (T i + T i + T i + T i) / 4) = R T := by
  rw [nonowner_trial_eq]

/-! ### The mixed-phase yielding cases of `test/test_trial_stress_contrast.jl`

Simple shear `ε̇xy = 2` at a point of two phases, 50/50, with `η = 1`, `dt = 1`, `G = 1` and `1/4`,
`ϕ = ψ = 0`, no old stress, and the same `η_vp` in both phases. One trial with `Ḡ = 5/8`.
A Drucker–Prager law with `ϕ = 0` returns a pure-shear trial `T` along its own direction with
`λ = max(T - C, 0) / (η_ve + η_vp)` (`plastic_correction` returns zero for `F ≤ 0`) and
`τ = T - η_ve λ`. Each phase returns the common trial with its own cohesion and the results are
weighted by the phase ratios (`compute_local_stress`, `src/DYREL/stress_kernels.jl`). -/

/-- Multiplier of a pure-shear Drucker–Prager return with `ϕ = ψ = 0`, zero when `T ≤ C`. -/
def lamY (T C ηv ηvp : ℚ) : ℚ := max (T - C) 0 / (ηv + ηvp)

/-- The returned stress `T - η_ve λ`. -/
def retY (T C ηv ηvp : ℚ) : ℚ := T - ηv * lamY T C ηv ηvp

/-- `Ḡ`, `η_ve` and the trial of the test point. -/
def Gbar : ℚ := Gmix univ (fun _ : Fin 2 => 1 / 2) ![1, 1 / 4]
def ηvT : ℚ := ηve 1 (Gbar * 1)⁻¹
def TT : ℚ := trial 1 (Gbar * 1)⁻¹ 2 0

theorem mixed_trial : Gbar = 5 / 8 ∧ ηvT = 5 / 13 ∧ TT = 20 / 13 := by
  have hG : Gbar = 5 / 8 := by simp [Gbar, Gmix, Fin.sum_univ_two]; norm_num
  refine ⟨hG, ?_, ?_⟩ <;> simp [ηvT, TT, trial, ηve, hG] <;> norm_num

/-- The phase-ratio weighted returns of the common trial, one per cohesion. -/
def mixLam (C₁ C₂ ηvp : ℚ) : ℚ := 1 / 2 * lamY TT C₁ ηvT ηvp + 1 / 2 * lamY TT C₂ ηvT ηvp
def mixTau (C₁ C₂ ηvp : ℚ) : ℚ := 1 / 2 * retY TT C₁ ηvT ηvp + 1 / 2 * retY TT C₂ ηvT ηvp

/-- Equal cohesions `C = 3/5`. -/
theorem mixed_equal_cohesion :
    mixLam (3 / 5) (3 / 5) 0 = 61 / 25 ∧ mixTau (3 / 5) (3 / 5) 0 = 3 / 5 ∧
    mixLam (3 / 5) (3 / 5) (1 / 2) = 122 / 115 ∧ mixTau (3 / 5) (3 / 5) (1 / 2) = 26 / 23 := by
  obtain ⟨-, hv, hT⟩ := mixed_trial
  simp only [mixLam, mixTau, retY, lamY, hv, hT]
  norm_num

/-- Cohesions `(3/5, 9/5)`: phase 2 does not yield (`T = 20/13 < 9/5`), so only phase 1 returns. -/
theorem mixed_cohesion_contrast :
    mixLam (3 / 5) (9 / 5) 0 = 61 / 50 ∧ mixTau (3 / 5) (9 / 5) 0 = 139 / 130 ∧
    mixLam (3 / 5) (9 / 5) (1 / 2) = 61 / 115 ∧ mixTau (3 / 5) (9 / 5) (1 / 2) = 399 / 299 := by
  obtain ⟨-, hv, hT⟩ := mixed_trial
  simp only [mixLam, mixTau, retY, lamY, hv, hT]
  norm_num

/-- A model the code does not use: one return of the trial with the phase means of the plastic
parameters (cohesion `6/5`) gives `τ = 32/23` at `η_vp = 1/2`, `17/299` above the per-phase
return. -/
theorem averaged_parameters_differ :
    retY TT (1 / 2 * (3 / 5) + 1 / 2 * (9 / 5)) ηvT (1 / 2) = 32 / 23 ∧
    retY TT (1 / 2 * (3 / 5) + 1 / 2 * (9 / 5)) ηvT (1 / 2) - mixTau (3 / 5) (9 / 5) (1 / 2) =
      17 / 299 := by
  obtain ⟨-, hv, hT⟩ := mixed_trial
  simp only [mixTau, retY, lamY, hv, hT]
  norm_num

/-! ### Shear heating

`dissipation` of `src/thermal_diffusion/ShearHeating.jl`: `τ (ε - (τ - τ_o) inv(G dt) / 2)` of one
component. A cell adds it for its normal components and, for each shear component, half the sum
over the four owners, which is twice their mean. -/

/-- `dissipation` of one component, with `g = inv(G dt)`. -/
def dissipation (τ τo ε g : K) : K := τ * (ε - (τ - τo) * g / 2)

/-- The shear term of a cell: half the sum of its four owners' dissipations. -/
def shearTerm (τ τo ε g : Fin 4 → K) : K := (∑ k, dissipation (τ k) (τo k) (ε k) (g k)) / 2

/-- A stress that satisfies its constitutive update, `τ = T - 2 η_ve ε_pl`, dissipates
`2 τ (ε - ε_el) = τ² / η + 2 τ ε_pl`. -/
theorem owner_dissipation {η g : K} (ε τo εpl : K) (hη : 0 < η) (hg : 0 ≤ g) :
    let τ := trial η g ε τo - 2 * ηve η g * εpl
    2 * dissipation τ τo ε g = τ ^ 2 / η + 2 * τ * εpl := by
  intro τ
  have h : (0 : K) < 1 + η * g := by nlinarith
  simp only [τ, dissipation, trial, ηve]
  field_simp
  ring

/-- Hence nonnegative when the plastic strain rate does not oppose the stress, `τ ε_pl ≥ 0`. -/
theorem owner_dissipation_nonneg {η g : K} (ε τo εpl : K) (hη : 0 < η) (hg : 0 ≤ g)
    (hpl : 0 ≤ (trial η g ε τo - 2 * ηve η g * εpl) * εpl) :
    0 ≤ dissipation (trial η g ε τo - 2 * ηve η g * εpl) τo ε g := by
  have h := owner_dissipation ε τo εpl hη hg
  simp only at h
  have : 0 ≤ (trial η g ε τo - 2 * ηve η g * εpl) ^ 2 / η := by positivity
  nlinarith

/-- The shear term of a cell whose four owners each satisfy their update is nonnegative. -/
theorem shearTerm_nonneg (η g ε τo εpl : Fin 4 → K) (hη : ∀ k, 0 < η k) (hg : ∀ k, 0 ≤ g k)
    (hpl : ∀ k, 0 ≤ (trial (η k) (g k) (ε k) (τo k) - 2 * ηve (η k) (g k) * εpl k) * εpl k) :
    0 ≤ shearTerm (fun k => trial (η k) (g k) (ε k) (τo k) - 2 * ηve (η k) (g k) * εpl k) τo ε g := by
  unfold shearTerm
  exact div_nonneg (Finset.sum_nonneg fun k _ =>
    owner_dissipation_nonneg (ε k) (τo k) (εpl k) (hη k) (hg k) (hpl k)) (by norm_num)

/-- The viscous cell of `test/test_shear_heating.jl` across a contrast, `G = ∞`: owner
viscosities `(1, 1, 100, 100)` and strain rates `(1, 1, -3/100, -3/100)` give stresses
`(2, 2, -6, -6)`; the mean owner dissipation is `109/50`, while twice the product of the mean
stress and the mean strain rate is negative, `-97/50`. -/
theorem contrast_shear_heating :
    shearTerm ![(2 : ℚ), 2, -6, -6] ![2, 2, -6, -6] ![1, 1, -3 / 100, -3 / 100] 0 = 109 / 50 ∧
    2 * ((2 + 2 - 6 - 6) / 4 : ℚ) * ((1 + 1 - 3 / 100 - 3 / 100) / 4) = -97 / 50 := by
  simp [shearTerm, dissipation, Fin.sum_univ_four]
  norm_num

/-- Uniform viscous fields, `G = ∞`, `η = 3`, `τ = 2 η ε`: in 2D, normals `(1/2, -1/2)` and shear
`3/4` heat by `39/4`; in 3D, normals `(1/2, -1/4, -1/4)` and shears `(3/4, -1/2, 1)` by `24`. -/
theorem uniform_shear_heating :
    let d := fun e : ℚ => dissipation (2 * 3 * e) (2 * 3 * e) e 0
    let sh := fun e : ℚ => shearTerm (fun _ => 2 * 3 * e) (fun _ => 2 * 3 * e) (fun _ => e) 0
    d (1 / 2) + d (-1 / 2) + sh (3 / 4) = 39 / 4 ∧
      d (1 / 2) + d (-1 / 4) + d (-1 / 4) + sh (3 / 4) + sh (-1 / 2) + sh 1 = 24 := by
  simp [shearTerm, dissipation]
  norm_num

/-! ### Harmonic edge viscosity -/

/-- `harm_clamped_yz`, `_xz`, `_xy` (`src/stokes/StressKernels.jl`): `4 / Σ 1/η` over the four
cells around an edge. -/
def harm4 (η : Fin 4 → K) : K := 4 / ∑ k, (η k)⁻¹

/-- `harm_inv_clamped_yz`, `_xz`, `_xy`: the same mean from stored reciprocals, `4 / Σ η⁻¹`. -/
def harmInv4 (ηinv : Fin 4 → K) : K := 4 / ∑ k, ηinv k

omit [LinearOrder K] [IsStrictOrderedRing K] in
/-- In exact arithmetic the two forms agree when `ηinv = 1 ./ η`. This is not a statement about
floating point: bitwise equality also needs the same rounded reciprocals and the same summation
order, which the Julia definitions keep but which is not proved here. -/
theorem harm4_eq_harmInv4 (η : Fin 4 → K) : harm4 η = harmInv4 fun k => (η k)⁻¹ := rfl

omit [LinearOrder K] [IsStrictOrderedRing K] in
/-- Both are the harmonic mean `harm` of `Averages`, with the outer inverse. -/
theorem harm4_eq_harm (η : Fin 4 → K) : harm4 η = Averages.harm univ η := by
  simp [harm4, Averages.harm]

theorem harm4_bounds (η : Fin 4 → K) {m M : K} (hm : 0 < m) (hlo : ∀ k, m ≤ η k)
    (hhi : ∀ k, η k ≤ M) :
    m ≤ harm4 η ∧ harm4 η ≤ Averages.arith univ η ∧ Averages.arith univ η ≤ M := by
  rw [harm4_eq_harm]
  exact Averages.harm_arith_bounds univ univ_nonempty η hm (fun k _ => hlo k) (fun k _ => hhi k)

end JustRelax.TrialStress
