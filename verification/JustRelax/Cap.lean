module

public import Mathlib.Algebra.Order.Field.Basic
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.LinearCombination
public import Mathlib.Tactic.Positivity
public import Mathlib.Tactic.Ring

@[expose] public section

/-!
Geometry of the smooth tensile cap (`GeoParams.compute_tensile_cap`, Popov et al. 2025) used by
`cap_return_mapping` (`src/rheology/CapReturnMapping.jl`), in exact arithmetic.

With `k = sin ϕ`, `kq = sin Ψ`, `c = C cos ϕ`, `a = √(1 + k²)` and `b = √(1 + kq²)`, the yield
function is the cone `τ - k P - c` beyond the switching ray from the cap center `(py, 0)` through
the junction `(pd, τd)`, and the circle `a (√(τ² + (P - py)²) - Ry)` before it. The flow
potential has the same shape with `kq`, `b` and center `pq`. Square roots are passed as
hypotheses `0 ≤ R`, `R² = …`.
-/
namespace JustRelax.Cap

variable {K : Type*} [Field K] [LinearOrder K] [IsStrictOrderedRing K]

/-- Cap center. -/
def py (k c pT a : K) : K := (pT + c / a) / (1 - k / a)
/-- Cap radius. -/
def Ry (k c pT a : K) : K := py k c pT a - pT
/-- Junction pressure. -/
def pd (k c pT a : K) : K := py k c pT a - Ry k c pT a * (k / a)
/-- Junction stress, on the cone. -/
def τd (k c pT a : K) : K := k * pd k c pT a + c
/-- Flow-potential center. -/
def pq (k kq c pT a : K) : K := pd k c pT a + kq * τd k c pT a

theorem a_ne_k (k a : K) (ha : a ^ 2 = 1 + k ^ 2) : a - k ≠ 0 := by
  intro h
  have : a = k := by linear_combination h
  subst this
  have : (0 : K) = 1 := by linear_combination ha
  exact zero_ne_one this

/-- The junction lies on the circle, and the circle's outward normal there, scaled by `a`, is the
cone's gradient `(1, -k)`: the yield function is continuously differentiable at the junction. -/
theorem junction (k c pT a : K) (ha : a ^ 2 = 1 + k ^ 2) (ha0 : 0 < a) :
    a * τd k c pT a = Ry k c pT a ∧ a * (pd k c pT a - py k c pT a) = -k * Ry k c pT a ∧
      τd k c pT a ^ 2 + (pd k c pT a - py k c pT a) ^ 2 = Ry k c pT a ^ 2 := by
  have hak := a_ne_k k a ha
  have hpy : py k c pT a * (a - k) = pT * a + c := by
    simp only [py]
    have : (1 : K) - k / a = (a - k) / a := by field_simp
    rw [this]
    field_simp
  have hRy : Ry k c pT a * a = k * py k c pT a + c := by
    simp only [Ry]; linear_combination hpy
  have h1 : a * τd k c pT a = Ry k c pT a := by
    simp only [τd, pd]
    have : a * (k * (py k c pT a - Ry k c pT a * (k / a)) + c) =
        a * (k * py k c pT a + c) - Ry k c pT a * k ^ 2 := by field_simp; ring
    rw [this]
    linear_combination Ry k c pT a * ha - a * hRy
  have h2 : a * (pd k c pT a - py k c pT a) = -k * Ry k c pT a := by
    simp only [pd]; field_simp; ring
  refine ⟨h1, h2, ?_⟩
  have ha2 : a ^ 2 ≠ 0 := by positivity
  have e : (a * τd k c pT a) ^ 2 + (a * (pd k c pT a - py k c pT a)) ^ 2 =
      a ^ 2 * Ry k c pT a ^ 2 := by
    rw [h1, h2]; linear_combination -(Ry k c pT a ^ 2) * ha
  apply mul_left_cancel₀ ha2
  linear_combination e

/-- Along the whole switching ray `(py, 0) + t (pd - py, τd)`, `t ≥ 0`, the cone and circle
values agree: the yield function is continuous wherever the branch selector flips. -/
theorem yield_continuous_on_switch (k c pT a t R : K) (ha : a ^ 2 = 1 + k ^ 2) (ha0 : 0 < a)
    (ht : 0 ≤ t) (hRy : 0 ≤ Ry k c pT a) (hR : 0 ≤ R)
    (hR2 : R ^ 2 = (t * τd k c pT a) ^ 2 +
      (py k c pT a + t * (pd k c pT a - py k c pT a) - py k c pT a) ^ 2) :
    t * τd k c pT a - k * (py k c pT a + t * (pd k c pT a - py k c pT a)) - c =
      a * (R - Ry k c pT a) := by
  obtain ⟨h1, h2, h3⟩ := junction k c pT a ha ha0
  have hR' : R = t * Ry k c pT a := by
    refine (sq_eq_sq₀ hR (mul_nonneg ht hRy)).1 ?_
    rw [hR2]; linear_combination t ^ 2 * h3
  have hlin : τd k c pT a - k * (pd k c pT a - py k c pT a) = a * Ry k c pT a := by
    apply mul_left_cancel₀ ha0.ne'
    linear_combination h1 - k * h2 - Ry k c pT a * ha
  have hτd : τd k c pT a = k * pd k c pT a + c := rfl
  rw [hR']
  linear_combination (t - 1) * hlin + hτd

/-- On the flow switching ray `(pq, 0) + t (pd - pq, τd)`, `t > 0`, the circle's coefficients
`Aτ = b τ / (2 Rq)` and `Ap = -b (P - pq) / Rq` (`_Aτ_Ap`) equal the cone's `(1/2, kq)`: the
flow direction is continuous where the branch selector flips. -/
theorem flow_continuous_on_switch (k kq c pT a b t Rq : K) (hb : b ^ 2 = 1 + kq ^ 2) (hb0 : 0 < b)
    (ht : 0 < t) (hτd : 0 < τd k c pT a) (hR : 0 ≤ Rq)
    (hR2 : Rq ^ 2 = (t * τd k c pT a) ^ 2 +
      (pq k kq c pT a + t * (pd k c pT a - pq k kq c pT a) - pq k kq c pT a) ^ 2) :
    b * (t * τd k c pT a) / (2 * Rq) = 1 / 2 ∧
      -b * (pq k kq c pT a + t * (pd k c pT a - pq k kq c pT a) - pq k kq c pT a) / Rq = kq := by
  have hpq : pd k c pT a - pq k kq c pT a = -kq * τd k c pT a := by simp only [pq]; ring
  have hR' : Rq = t * τd k c pT a * b := by
    refine (sq_eq_sq₀ hR (by positivity)).1 ?_
    rw [hR2, add_sub_cancel_left, hpq]
    linear_combination -((t * τd k c pT a) ^ 2) * hb
  rw [add_sub_cancel_left, hpq, hR']
  have : t * τd k c pT a ≠ 0 := by positivity
  refine ⟨by field_simp, by field_simp⟩

/-- Hydrostatic tension below `pT` returns onto the cap in closed form: with flow coefficient
`Ap = b` and `λ = a (pT - P) / (ηvp + Kdt a b)`, the corrected pressure `P' = P + Kdt λ b`
satisfies the Perzyna consistency `F(0, P') = ηvp λ`, `λ ≥ 0` and `P' ≤ pT`. -/
theorem hydrostatic (k c pT a P ηvp Kdt b R : K) (ha0 : 0 < a)
    (hη : 0 ≤ ηvp) (hden : 0 < ηvp + Kdt * a * b) (hP : P ≤ pT)
    (hRy : 0 ≤ Ry k c pT a) (hR : 0 ≤ R)
    (hR2 : R ^ 2 = (P + Kdt * (a * (pT - P) / (ηvp + Kdt * a * b)) * b - py k c pT a) ^ 2) :
    let lam := a * (pT - P) / (ηvp + Kdt * a * b)
    a * (R - Ry k c pT a) = ηvp * lam ∧ 0 ≤ lam ∧ P + Kdt * lam * b ≤ pT := by
  intro lam
  have hgap : pT - (P + Kdt * lam * b) = ηvp * (pT - P) / (ηvp + Kdt * a * b) := by
    simp only [lam]; field_simp; ring
  have hgap0 : 0 ≤ pT - (P + Kdt * lam * b) := by
    rw [hgap]; have := sub_nonneg.2 hP; positivity
  have hR' : R = py k c pT a - (P + Kdt * lam * b) := by
    refine (sq_eq_sq₀ hR ?_).1 ?_
    · have : py k c pT a - (P + Kdt * lam * b) = Ry k c pT a + (pT - (P + Kdt * lam * b)) := by
        simp only [Ry]; ring
      rw [this]; exact add_nonneg hRy hgap0
    · rw [hR2]; ring
  refine ⟨?_, by simp only [lam]; have := sub_nonneg.2 hP; positivity, by linear_combination hgap0⟩
  rw [hR']
  simp only [Ry]
  have : py k c pT a - (P + Kdt * lam * b) - (py k c pT a - pT) = pT - (P + Kdt * lam * b) := by ring
  rw [this, hgap]
  simp only [lam]
  field_simp

end JustRelax.Cap
