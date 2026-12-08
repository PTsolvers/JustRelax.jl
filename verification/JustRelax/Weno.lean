module

public import Mathlib.Algebra.Order.Field.Basic
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.LinearCombination
public import Mathlib.Tactic.Positivity
public import Mathlib.Tactic.Ring

@[expose] public section

/-!
The WENO5 face reconstruction of `src/advection/weno5.jl` with the constants of
`src/types/constructors/weno.jl`, in exact arithmetic, on a unit-spaced axis.

`WENO_flux_upwind_x` at node `i` reconstructs the flux at face `i + 1/2` from the point values
`u1, …, u5 = u (i - 2), …, u (i + 2)`, read as cell averages of a primitive-like function `h`;
`weno_rhs` differences two such faces. Each candidate `s_k` is exact for quadratic `h`, the
ideal weights `d_k` combine them to an exact quartic reconstruction, and the nonlinear weights
`w_k = α_k / Σ α` are convex for both the Jiang–Shu (`Val(1)`) and Z (`Val(2)`) variants.
-/
namespace JustRelax.Weno

variable {K : Type*} [Field K] [LinearOrder K] [IsStrictOrderedRing K]

/-- Upwind candidates (`stencil_candidate_upwind`). -/
def candUp (u1 u2 u3 u4 u5 : K) : K × K × K :=
  (1/3 * u1 - 7/6 * u2 + 11/6 * u3, -(1/6) * u2 + 5/6 * u3 + 1/3 * u4,
    1/3 * u3 + 5/6 * u4 - 1/6 * u5)

/-- Downwind candidates (`stencil_candidate_downwind`). -/
def candDown (u1 u2 u3 u4 u5 : K) : K × K × K :=
  (-(1/6) * u1 + 5/6 * u2 + 1/3 * u3, 1/3 * u2 + 5/6 * u3 - 1/6 * u4,
    11/6 * u3 - 7/6 * u4 + 1/3 * u5)

/-- Smoothness indicators (`weno_betas`). -/
def betas (u1 u2 u3 u4 u5 : K) : K × K × K :=
  (13/12 * (u1 - 2*u2 + u3)^2 + 1/4 * (u1 - 4*u2 + 3*u3)^2,
    13/12 * (u2 - 2*u3 + u4)^2 + 1/4 * (u2 - u4)^2,
    13/12 * (u3 - 2*u4 + u5)^2 + 1/4 * (3*u3 - 4*u4 + u5)^2)

/-- Cell average over `[j - 1/2, j + 1/2]` of `h x = a + b x + c x² + d x³ + e x⁴`. -/
def avg (a b c d e j : K) : K :=
  a + b * j + c * (j^2 + 1/12) + d * (j^3 + j/4) + e * (j^4 + j^2/2 + 1/80)

/-- `h x = a + b x + c x² + d x³ + e x⁴`. -/
def poly (a b c d e x : K) : K := a + b * x + c * x^2 + d * x^3 + e * x^4

/-- The downwind reconstruction is the upwind one mirrored: reversed stencil, reversed
candidates, reversed smoothness indicators, and `d_kR = d_(2-k)L`. -/
theorem down_mirrors_up (u1 u2 u3 u4 u5 : K) :
    candDown u1 u2 u3 u4 u5 =
        ((candUp u5 u4 u3 u2 u1).2.2, (candUp u5 u4 u3 u2 u1).2.1, (candUp u5 u4 u3 u2 u1).1) ∧
      betas u1 u2 u3 u4 u5 =
        ((betas u5 u4 u3 u2 u1).2.2, (betas u5 u4 u3 u2 u1).2.1, (betas u5 u4 u3 u2 u1).1) := by
  simp only [candDown, candUp, betas, Prod.mk.injEq]
  refine ⟨⟨by ring, by ring, by ring⟩, by ring, by ring, by ring⟩

/-- Smoothness indicators are nonnegative. -/
theorem betas_nonneg (u1 u2 u3 u4 u5 : K) :
    0 ≤ (betas u1 u2 u3 u4 u5).1 ∧ 0 ≤ (betas u1 u2 u3 u4 u5).2.1 ∧
      0 ≤ (betas u1 u2 u3 u4 u5).2.2 := by
  simp only [betas]
  refine ⟨by positivity, by positivity, by positivity⟩

/-- Jiang–Shu and Z alphas are positive for `β ≥ 0`, `ϵ > 0`, `d > 0`. -/
theorem alphas_pos (d β ϵ τ : K) (hd : 0 < d) (hβ : 0 ≤ β) (hϵ : 0 < ϵ) :
    0 < d * (β + ϵ)⁻¹ ^ 2 ∧ 0 < d * (1 + (τ * (β + ϵ)⁻¹) ^ 2) := by
  have : 0 < β + ϵ := add_pos_of_nonneg_of_pos hβ hϵ
  exact ⟨by positivity, by positivity⟩

/-- Positive alphas give convex weights. -/
theorem weights_convex (α0 α1 α2 : K) (h0 : 0 < α0) (h1 : 0 < α1) (h2 : 0 < α2) :
    let s := (α0 + α1 + α2)⁻¹
    0 ≤ α0 * s ∧ 0 ≤ α1 * s ∧ 0 ≤ α2 * s ∧ α0 * s + α1 * s + α2 * s = 1 := by
  intro s
  have hs : 0 < α0 + α1 + α2 := add_pos (add_pos h0 h1) h2
  refine ⟨by positivity, by positivity, by positivity, ?_⟩
  simp only [s]
  field_simp

/-- Every upwind candidate reproduces a quadratic `h` at face `i + 1/2` from its cell averages. -/
theorem candUp_quadratic (a b c i : K) :
    let u j := avg a b c 0 0 j
    let s := candUp (u (i-2)) (u (i-1)) (u i) (u (i+1)) (u (i+2))
    s.1 = poly a b c 0 0 (i + 1/2) ∧ s.2.1 = poly a b c 0 0 (i + 1/2) ∧
      s.2.2 = poly a b c 0 0 (i + 1/2) := by
  simp only [candUp, avg, poly]
  refine ⟨by ring, by ring, by ring⟩

/-- The ideal weights `(1/10, 3/5, 3/10)` reproduce a quartic `h` at face `i + 1/2`. -/
theorem ideal_quartic (a b c d e i : K) :
    let u j := avg a b c d e j
    let s := candUp (u (i-2)) (u (i-1)) (u i) (u (i+1)) (u (i+2))
    1/10 * s.1 + 3/5 * s.2.1 + 3/10 * s.2.2 = poly a b c d e (i + 1/2) := by
  simp only [candUp, avg, poly]
  ring

/-- Point values of a quadratic are translated exactly, whatever convex weights each face
uses: with `u j = p + q j + r j²` the WENO flux difference across node `i` is `u' i`. -/
theorem quadratic_derivative_exact (p q r i : K) (w v : K × K × K)
    (hw : w.1 + w.2.1 + w.2.2 = 1) (hv : v.1 + v.2.1 + v.2.2 = 1) :
    let u j := p + q * j + r * j^2
    let F k (w : K × K × K) :=
      let s := candUp (u (k-2)) (u (k-1)) (u k) (u (k+1)) (u (k+2))
      w.1 * s.1 + w.2.1 * s.2.1 + w.2.2 * s.2.2
    F i w - F (i - 1) v = q + 2 * r * i := by
  intro u F
  -- `u` is the cell average of `h x = (p - r/12) + q x + r x²`.
  have hu : ∀ j, u j = avg (p - r/12) q r 0 0 j := fun j => by simp only [u, avg]; ring
  have key : ∀ (k : K) (w : K × K × K), w.1 + w.2.1 + w.2.2 = 1 →
      F k w = poly (p - r/12) q r 0 0 (k + 1/2) := by
    intro k w hw
    obtain ⟨h1, h2, h3⟩ := candUp_quadratic (p - r/12) q r k
    simp only [F, hu] at *
    rw [h1, h2, h3]
    linear_combination (poly (p - r/12) q r 0 0 (k + 1/2)) * hw
  rw [key i w hw, key (i - 1) v hv]
  simp only [poly]
  ring

end JustRelax.Weno
