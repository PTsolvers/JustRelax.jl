module

public import JustRelax.BPX
public import JustRelax.FSAIBound
public import JustRelax.Jacobi
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Chebyshev.RootsExtrema

@[expose] public section

/-!
# Upper bounds on the largest eigenvalue of the BPX-preconditioned operator

`K = S A` is symmetric positive semidefinite and `N = Σ_ℓ C_ℓ C_ℓᵀ`, with `C = Gᵀ` for an FSAI fine level and
`C_ℓ = P_ℓ B_ℓ^{1/2}` for a level with the diagonal `B_ℓ`. The eigenvalues are those of `N K = M A`.

* `additive_bound`, `eigenvalue_le_additive`: the bounds of the levels add up.
* `support_level`, `l1_level`: bounds of one level from local sums over the squares of `K`.
* `block_bound`: a bound from the couplings between pairs of levels.
* `bpx_eigenvalue_le`, `bpx_eigenvalue_le_of_galerkin`: the bounds for BPX with an FSAI fine level.
* `ritz_certificate`, `krylov_certificate`: how far a Ritz value of `k` Lanczos steps can lie below the largest
  eigenvalue, given the share of the start vector in its eigenvector.
-/

namespace JustRelax.BPXBound

open Matrix Finset JustRelax.Jacobi JustRelax.BPX

section Levels

variable {n L : Type*} [Fintype n] [Fintype L] {κ : L → Type*} [∀ l, Fintype (κ l)]

/-- `(xᵀ K y)² ≤ (xᵀ K x) (yᵀ K y)` for a symmetric positive semidefinite `K`. -/
theorem cauchy {K : Matrix n n ℝ} (hK : K.PosSemidef) (x y : n → ℝ) :
    (x ⬝ᵥ (K *ᵥ y)) ^ 2 ≤ (x ⬝ᵥ (K *ᵥ x)) * (y ⬝ᵥ (K *ᵥ y)) := by
  have hs : y ⬝ᵥ (K *ᵥ x) = x ⬝ᵥ (K *ᵥ y) := by
    have hT : Kᵀ = K := by simpa [conjTranspose_eq_transpose_of_trivial] using hK.1.eq
    rw [dotProduct_mulVec, ← mulVec_transpose, hT, dotProduct_comm]
  have h : ∀ t : ℝ, 0 ≤ (y ⬝ᵥ (K *ᵥ y)) * (t * t) + (2 * (x ⬝ᵥ (K *ᵥ y))) * t + x ⬝ᵥ (K *ᵥ x) := by
    intro t
    have := hK.dotProduct_mulVec_nonneg (x + t • y)
    simp only [star_trivial, mulVec_add, mulVec_smul, dotProduct_add, add_dotProduct,
      dotProduct_smul, smul_dotProduct, smul_eq_mul, hs] at this
    linarith
  have := discrim_le_zero h
  unfold discrim at this
  linarith

/-- **Duality.** If `C = [C_1 … C_L]` maps `u` to an energy of at most `t |u|²`, then
`Σ_ℓ |C_ℓᵀ K x|² ≤ t xᵀ K x`. -/
theorem dual_bound {K : Matrix n n ℝ} (hK : K.PosSemidef) (C : ∀ l, Matrix n (κ l) ℝ) {t : ℝ}
    (ht : 0 ≤ t)
    (h : ∀ u : ∀ l, κ l → ℝ, (∑ l, C l *ᵥ u l) ⬝ᵥ (K *ᵥ ∑ l, C l *ᵥ u l) ≤ t * ∑ l, u l ⬝ᵥ u l)
    (x : n → ℝ) :
    ∑ l, ((C l)ᵀ *ᵥ (K *ᵥ x)) ⬝ᵥ ((C l)ᵀ *ᵥ (K *ᵥ x)) ≤ t * (x ⬝ᵥ (K *ᵥ x)) := by
  set u : ∀ l, κ l → ℝ := fun l => (C l)ᵀ *ᵥ (K *ᵥ x)
  set q := ∑ l, u l ⬝ᵥ u l with hq
  have e : (∑ l, C l *ᵥ u l) ⬝ᵥ (K *ᵥ x) = q := by
    rw [sum_dotProduct, hq]
    refine sum_congr rfl fun l _ => ?_
    rw [dotProduct_comm, dotProduct_mulVec, ← mulVec_transpose]
  have hE : 0 ≤ x ⬝ᵥ (K *ᵥ x) := by simpa using hK.dotProduct_mulVec_nonneg x
  have h2 := (cauchy hK (∑ l, C l *ᵥ u l) x).trans (mul_le_mul_of_nonneg_right (h u) hE)
  rw [e] at h2
  have hq0 : 0 ≤ q := sum_nonneg fun l _ => sum_nonneg fun i _ => mul_self_nonneg _
  rcases hq0.eq_or_lt with h0 | h0
  · exact h0.symm.le.trans (mul_nonneg ht hE)
  · exact le_of_mul_le_mul_left (by linarith : q * q ≤ q * (t * (x ⬝ᵥ (K *ᵥ x)))) h0

/-- `dual_bound` for one level. -/
theorem dual_bound_one {k : Type*} [Fintype k] {K : Matrix n n ℝ} (hK : K.PosSemidef)
    (C : Matrix n k ℝ) {t : ℝ} (ht : 0 ≤ t)
    (h : ∀ u : k → ℝ, (C *ᵥ u) ⬝ᵥ (K *ᵥ (C *ᵥ u)) ≤ t * (u ⬝ᵥ u)) (x : n → ℝ) :
    (Cᵀ *ᵥ (K *ᵥ x)) ⬝ᵥ (Cᵀ *ᵥ (K *ᵥ x)) ≤ t * (x ⬝ᵥ (K *ᵥ x)) := by
  simpa using dual_bound (L := Unit) hK (fun _ => C) ht (fun u => by simpa using h (u ())) x

/-- **Levels add up.** If level `ℓ` alone has the bound `μ ℓ`, all levels together have `Σ_ℓ μ ℓ`. -/
theorem additive_bound {K : Matrix n n ℝ} (hK : K.PosSemidef) (C : ∀ l, Matrix n (κ l) ℝ)
    {μ : L → ℝ} (hμ : ∀ l, 0 ≤ μ l)
    (h : ∀ l (u : κ l → ℝ), (C l *ᵥ u) ⬝ᵥ (K *ᵥ (C l *ᵥ u)) ≤ μ l * (u ⬝ᵥ u)) (x : n → ℝ) :
    ∑ l, ((C l)ᵀ *ᵥ (K *ᵥ x)) ⬝ᵥ ((C l)ᵀ *ᵥ (K *ᵥ x)) ≤ (∑ l, μ l) * (x ⬝ᵥ (K *ᵥ x)) := by
  rw [sum_mul]
  exact sum_le_sum fun l _ => dual_bound_one hK (C l) (hμ l) (h l) x

/-- **Couplings between levels.** Let `ν k l` bound the coupling of the levels `k` and `l`. Positive level
weights `w` with `Σ_l ν k l w l ≤ t w k` give the bound `t`; the best `t` is the spectral radius of `ν`. -/
theorem block_bound {K : Matrix n n ℝ} (hK : K.PosSemidef) (C : ∀ l, Matrix n (κ l) ℝ)
    {ν : L → L → ℝ} (hν : ∀ k l, 0 ≤ ν k l) (hs : ∀ k l, ν k l = ν l k)
    (h : ∀ k l (u : κ k → ℝ) (v : κ l → ℝ),
      (C k *ᵥ u) ⬝ᵥ (K *ᵥ (C l *ᵥ v)) ≤ ν k l * (√(u ⬝ᵥ u) * √(v ⬝ᵥ v)))
    {w : L → ℝ} (hw : ∀ l, 0 < w l) {t : ℝ} (ht : 0 ≤ t) (hp : ∀ k, ∑ l, ν k l * w l ≤ t * w k)
    (x : n → ℝ) :
    ∑ l, ((C l)ᵀ *ᵥ (K *ᵥ x)) ⬝ᵥ ((C l)ᵀ *ᵥ (K *ᵥ x)) ≤ t * (x ⬝ᵥ (K *ᵥ x)) := by
  refine dual_bound hK C ht (fun u => ?_) x
  set a : L → ℝ := fun l => √(u l ⬝ᵥ u l) with ha
  have ha2 : ∀ l, a l ^ 2 = u l ⬝ᵥ u l := fun l => Real.sq_sqrt (sum_nonneg fun i _ => mul_self_nonneg _)
  have h1 : (∑ l, C l *ᵥ u l) ⬝ᵥ (K *ᵥ ∑ l, C l *ᵥ u l) ≤ ∑ k, ∑ l, ν k l * (a k * a l) := by
    rw [mulVec_sum, sum_dotProduct]
    refine sum_le_sum fun k _ => ?_
    rw [dotProduct_sum]
    exact sum_le_sum fun l _ => h k l _ _
  have h2 : ∀ k l, ν k l * (a k * a l) ≤
      (ν k l * w l * (a k ^ 2 / w k) + ν l k * w k * (a l ^ 2 / w l)) / 2 := by
    intro k l
    rw [hs l k]
    have hk := hw k
    have hl := hw l
    have : a k * a l ≤ (w l * (a k ^ 2 / w k) + w k * (a l ^ 2 / w l)) / 2 := by
      have e : (w l * (a k ^ 2 / w k) + w k * (a l ^ 2 / w l)) / 2 - a k * a l =
          (w l * a k - w k * a l) ^ 2 / (2 * w k * w l) := by
        field_simp
        ring
      have : 0 ≤ (w l * a k - w k * a l) ^ 2 / (2 * w k * w l) := by positivity
      linarith
    calc _ ≤ ν k l * ((w l * (a k ^ 2 / w k) + w k * (a l ^ 2 / w l)) / 2) :=
          mul_le_mul_of_nonneg_left this (hν k l)
      _ = _ := by ring
  have h3 : ∑ k, ∑ l, ν k l * w l * (a k ^ 2 / w k) ≤ t * ∑ k, a k ^ 2 := by
    rw [mul_sum]
    refine sum_le_sum fun k _ => ?_
    rw [← sum_mul]
    have hk := hw k
    calc _ ≤ t * w k * (a k ^ 2 / w k) := mul_le_mul_of_nonneg_right (hp k) (by positivity)
      _ = _ := by field_simp
  have h4 : ∑ k, ∑ l, ν l k * w k * (a l ^ 2 / w l) = ∑ k, ∑ l, ν k l * w l * (a k ^ 2 / w k) :=
    sum_comm
  have h5 : ∑ k, ∑ l, (ν k l * w l * (a k ^ 2 / w k) + ν l k * w k * (a l ^ 2 / w l)) / 2 =
      ∑ k, ∑ l, ν k l * w l * (a k ^ 2 / w k) := by
    simp only [← sum_div, sum_add_distrib, h4]
    ring
  have h6 := sum_le_sum fun k (_ : k ∈ univ) => sum_le_sum fun l (_ : l ∈ univ) => h2 k l
  rw [h5] at h6
  simp only [← ha2]
  exact h1.trans (h6.trans h3)

/-- A bound on `Σ_ℓ |C_ℓᵀ K x|²`, the energy `(K x)ᵀ N (K x)`, bounds every eigenvalue of `N K`. -/
theorem eigenvalue_le {K N : Matrix n n ℝ} (hK : K.PosSemidef) {t : ℝ} (ht : 0 ≤ t)
    (h : ∀ x : n → ℝ, (K *ᵥ x) ⬝ᵥ (N *ᵥ (K *ᵥ x)) ≤ t * (x ⬝ᵥ (K *ᵥ x)))
    {μ : ℝ} {x : n → ℝ} (hx : x ≠ 0) (he : (N * K) *ᵥ x = μ • x) : μ ≤ t := by
  have h1 := h x
  rw [mulVec_mulVec, he, dotProduct_smul, smul_eq_mul, dotProduct_comm] at h1
  have hE : 0 ≤ x ⬝ᵥ (K *ᵥ x) := by simpa using hK.dotProduct_mulVec_nonneg x
  rcases hE.eq_or_lt with h0 | h0
  · have h2 : K *ᵥ x = 0 := hK.dotProduct_mulVec_zero_iff.mp (by simpa using h0.symm)
    rw [← mulVec_mulVec, h2, mulVec_zero] at he
    rcases smul_eq_zero.mp he.symm with h3 | h3
    · rwa [h3]
    · exact absurd h3 hx
  · exact le_of_mul_le_mul_right h1 h0

end Levels

section OneLevel

variable {n E k : Type*} [Fintype n] [DecidableEq n] [Fintype E] [Fintype k] [DecidableEq k]

omit [DecidableEq n] [DecidableEq k] in
theorem quad_level (c : E → ℝ) (v : E → n → ℝ) (P : Matrix n k ℝ) (w : k → ℝ) :
    (P *ᵥ w) ⬝ᵥ (sumOfSquares c v *ᵥ (P *ᵥ w)) =
      w ⬝ᵥ (sumOfSquares c (fun e => v e ᵥ* P) *ᵥ w) := by
  rw [quad_sumOfSquares, quad_sumOfSquares]
  exact sum_congr rfl fun e _ => by rw [dotProduct_mulVec]

/-- The diagonal of the Galerkin operator `Pᵀ K P`. -/
def galerkinDiag (c : E → ℝ) (v : E → n → ℝ) (P : Matrix n k ℝ) (i : k) : ℝ :=
  ∑ e, c e * (v e ᵥ* P) i ^ 2

omit [DecidableEq n] [Fintype k] [DecidableEq k] in
theorem galerkinDiag_eq (c : E → ℝ) (v : E → n → ℝ) (P : Matrix n k ℝ) (i : k) :
    galerkinDiag c v P i = (Pᵀ * sumOfSquares c v * P) i i := by
  have : (Pᵀ * sumOfSquares c v * P) i i = P.col i ⬝ᵥ (sumOfSquares c v *ᵥ P.col i) := by
    rw [Matrix.mul_assoc, Matrix.mul_apply]
    rfl
  rw [this, quad_sumOfSquares]
  rfl

omit [DecidableEq n] in
/-- **Support bound of a level.** If every square touches at most `m` unknowns of the level and the diagonal `b`
is at most `ρ` over the Galerkin diagonal, the level has the bound `m ρ`. -/
theorem support_level (c : E → ℝ) (v : E → n → ℝ) (P : Matrix n k ℝ) {b : k → ℝ} (m : ℕ) {ρ : ℝ}
    (hc : ∀ e, 0 ≤ c e) (hb : ∀ i, 0 ≤ b i)
    (hm : ∀ e, (univ.filter fun i => (v e ᵥ* P) i ≠ 0).card ≤ m)
    (hρ : ∀ i, b i * galerkinDiag c v P i ≤ ρ) (u : k → ℝ) :
    ((P * diagonal fun i => √(b i)) *ᵥ u) ⬝ᵥ
      (sumOfSquares c v *ᵥ ((P * diagonal fun i => √(b i)) *ᵥ u)) ≤ m * ρ * (u ⬝ᵥ u) := by
  rw [← mulVec_mulVec, quad_level]
  refine (support_bound c _ m hc hm _).trans ?_
  rw [mul_assoc]
  refine mul_le_mul_of_nonneg_left ?_ m.cast_nonneg
  rw [dotProduct, mul_sum]
  refine sum_le_sum fun i _ => ?_
  rw [diag_sumOfSquares, mulVec_diagonal, mul_pow, Real.sq_sqrt (hb i)]
  have := mul_le_mul_of_nonneg_right (hρ i) (mul_self_nonneg (u i))
  unfold galerkinDiag at this
  linarith

omit [DecidableEq n] in
/-- **Row-sum bound of a level.** One sweep over the squares: every square adds `c |vᵢ| Σⱼ |vⱼ|` to each unknown `i`
it touches, and the largest of these sums times `b` bounds the level. -/
theorem l1_level (c : E → ℝ) (v : E → n → ℝ) (P : Matrix n k ℝ) {b : k → ℝ} {ρ : ℝ}
    (hc : ∀ e, 0 ≤ c e) (hb : ∀ i, 0 ≤ b i)
    (hρ : ∀ i, b i * ∑ e, c e * (|(v e ᵥ* P) i| * ∑ j, |(v e ᵥ* P) j|) ≤ ρ) (u : k → ℝ) :
    ((P * diagonal fun i => √(b i)) *ᵥ u) ⬝ᵥ
      (sumOfSquares c v *ᵥ ((P * diagonal fun i => √(b i)) *ᵥ u)) ≤ ρ * (u ⬝ᵥ u) := by
  rw [← mulVec_mulVec, quad_level, quad_sumOfSquares]
  set z := (diagonal fun i => √(b i)) *ᵥ u with hz
  have hz2 : ∀ i, z i ^ 2 = b i * (u i * u i) := by
    intro i
    rw [hz, mulVec_diagonal, mul_pow, Real.sq_sqrt (hb i)]; ring
  have key : ∀ f : k → ℝ, (f ⬝ᵥ z) ^ 2 ≤ (∑ j, |f j|) * ∑ i, |f i| * z i ^ 2 := by
    intro f
    refine sum_sq_le_sum_mul_sum_of_sq_le_mul _ (fun i _ => abs_nonneg _)
      (fun i _ => by positivity) fun i _ => ?_
    rw [mul_pow, ← mul_assoc, abs_mul_abs_self]
    exact (by ring : f i ^ 2 * z i ^ 2 = f i * f i * z i ^ 2).le
  calc _ ≤ ∑ e, c e * ((∑ j, |(v e ᵥ* P) j|) * ∑ i, |(v e ᵥ* P) i| * z i ^ 2) :=
        sum_le_sum fun e _ => mul_le_mul_of_nonneg_left (key _) (hc e)
    _ = ∑ i, (b i * ∑ e, c e * (|(v e ᵥ* P) i| * ∑ j, |(v e ᵥ* P) j|)) * (u i * u i) := by
        simp only [hz2]
        have e1 : ∀ e, c e * ((∑ j, |(v e ᵥ* P) j|) * ∑ i, |(v e ᵥ* P) i| * (b i * (u i * u i))) =
            ∑ i, b i * (c e * (|(v e ᵥ* P) i| * ∑ j, |(v e ᵥ* P) j|)) * (u i * u i) := by
          intro e
          rw [mul_sum, mul_sum]
          exact sum_congr rfl fun i _ => by ring
        simp only [e1]
        rw [sum_comm]
        exact sum_congr rfl fun i _ => by rw [mul_sum, sum_mul]
    _ ≤ _ := by
        rw [dotProduct, mul_sum]
        exact sum_le_sum fun i _ => mul_le_mul_of_nonneg_right (hρ i) (mul_self_nonneg _)

end OneLevel

section BPX

variable {n L E : Type*} [Fintype n] [DecidableEq n] [Fintype L] [Fintype E]
  {κ : L → Type*} [∀ l, Fintype (κ l)] [∀ l, DecidableEq (κ l)]

omit [Fintype n] [DecidableEq n] in
theorem sumOfSquares_posSemidef {c : E → ℝ} (hc : ∀ e, 0 ≤ c e) (v : E → n → ℝ) :
    (sumOfSquares c v).PosSemidef := by
  refine posSemidef_sum _ fun e _ => PosSemidef.smul ?_ (hc e)
  simpa using posSemidef_vecMulVec_self_star (v e)

omit [DecidableEq n] in
/-- **Additive bound for BPX.** With the fine level `Gᵀ G` bounded by `φ` and the coarse levels by `μ ℓ`, every
eigenvalue of `M A`, `M = (Gᵀ G + Σ_ℓ P_ℓ B_ℓ P_ℓᵀ) S`, is at most `φ + Σ_ℓ μ ℓ`. -/
theorem eigenvalue_le_additive {G S A : Matrix n n ℝ} (hK : (S * A).PosSemidef)
    (P : ∀ l, Matrix n (κ l) ℝ) {b : ∀ l, κ l → ℝ} (hb : ∀ l i, 0 ≤ b l i) {φ : ℝ} (hφ : 0 ≤ φ)
    (hG : ∀ z, (Gᵀ *ᵥ z) ⬝ᵥ ((S * A) *ᵥ (Gᵀ *ᵥ z)) ≤ φ * (z ⬝ᵥ z)) {μ : L → ℝ} (hμ : ∀ l, 0 ≤ μ l)
    (h : ∀ l u, ((P l * diagonal fun i => √(b l i)) *ᵥ u) ⬝ᵥ
      ((S * A) *ᵥ ((P l * diagonal fun i => √(b l i)) *ᵥ u)) ≤ μ l * (u ⬝ᵥ u))
    {e : ℝ} {x : n → ℝ} (hx : x ≠ 0)
    (he : (((Gᵀ * G + multilevel P b) * S) * A) *ᵥ x = e • x) : e ≤ φ + ∑ l, μ l := by
  rw [Matrix.mul_assoc] at he
  refine eigenvalue_le hK (add_nonneg hφ (sum_nonneg fun l _ => hμ l)) (fun x => ?_) hx he
  have h1 := dual_bound_one hK Gᵀ hφ hG x
  have h2 := additive_bound hK (fun l => P l * diagonal fun i => √(b l i)) hμ h x
  set y := (S * A) *ᵥ x
  have e1 : y ⬝ᵥ ((Gᵀ * G) *ᵥ y) = (Gᵀᵀ *ᵥ y) ⬝ᵥ (Gᵀᵀ *ᵥ y) := by
    rw [← mulVec_mulVec, dotProduct_mulVec, ← mulVec_transpose, transpose_transpose]
  have e2 : ∀ l, y ⬝ᵥ ((P l * diagonal (b l) * (P l)ᵀ) *ᵥ y) =
      ((P l * diagonal fun i => √(b l i))ᵀ *ᵥ y) ⬝ᵥ ((P l * diagonal fun i => √(b l i))ᵀ *ᵥ y) := by
    intro l
    have : P l * diagonal (b l) * (P l)ᵀ =
        (P l * diagonal fun i => √(b l i)) * (P l * diagonal fun i => √(b l i))ᵀ := by
      rw [transpose_mul, diagonal_transpose, Matrix.mul_assoc, Matrix.mul_assoc,
        ← Matrix.mul_assoc (diagonal _) (diagonal _), diagonal_mul_diagonal]
      congr 3
      funext i
      exact (Real.mul_self_sqrt (hb l i)).symm
    rw [this, ← mulVec_mulVec, dotProduct_mulVec, ← mulVec_transpose]
  rw [add_mulVec, dotProduct_add, multilevel, sum_mulVec, dotProduct_sum, add_mul, e1]
  simp only [e2]
  exact add_le_add h1 h2

open JustRelax.Grid JustRelax.Operator JustRelax.FSAI JustRelax.FSAIBound in
/-- **BPX with the FSAI fine level of the momentum operator.** `K = S A` is the matrix of the momentum form, `G` the
matrix of `fsai_forward!`, and `c`, `v` any squares of `K`. With at most `m ℓ` unknowns of level `ℓ` in a square and
`ρ ℓ` the largest ratio of the Galerkin diagonal to the diagonal in use, `λmax(M A) ≤ 4 + Σ_ℓ m ℓ ρ ℓ`. -/
theorem bpx_eigenvalue_le {N M : ℕ} {x y : ℕ → ℝ} {r : Walls} {a β : Coeffs} {act : Node N M → Prop}
    [DecidablePred act] (hx : StrictNodes x (N + 1)) (hy : StrictNodes y (M + 1))
    (ha : a.Nonneg) (hβ : β.Nonneg) (hab : a.Le β) (hr : r.Admissible)
    (hD : ∀ s, 0 < SD x y β act s)
    (hp : ∀ s, act s → 0 < pivotSum (lower x y β act) (SD x y β act) s)
    {G S A : Matrix (Node N M) (Node N M) ℝ} (hG : ∀ z, Gᵀ *ᵥ z = backward x y β act z)
    {c : E → ℝ} {v : E → Node N M → ℝ} (hc : ∀ e, 0 ≤ c e) (hK : S * A = sumOfSquares c v)
    (hform : ∀ X, X ⬝ᵥ ((S * A) *ᵥ X) = form x y N M r a (uOf X) (vOf X) (uOf X) (vOf X))
    (P : ∀ l, Matrix (Node N M) (κ l) ℝ) {b : ∀ l, κ l → ℝ} (hb : ∀ l i, 0 ≤ b l i)
    {m : L → ℕ} {ρ : L → ℝ} (hρ0 : ∀ l, 0 ≤ ρ l)
    (hm : ∀ l e, (univ.filter fun i => (v e ᵥ* P l) i ≠ 0).card ≤ m l)
    (hρ : ∀ l i, b l i * galerkinDiag c v (P l) i ≤ ρ l) {μ : ℝ} {X : Node N M → ℝ} (hX : X ≠ 0)
    (he : (((Gᵀ * G + multilevel P b) * S) * A) *ᵥ X = μ • X) :
    μ ≤ 4 + ∑ l, m l * ρ l := by
  refine eigenvalue_le_additive (hK ▸ sumOfSquares_posSemidef hc v) P hb (by norm_num) (fun z => ?_)
    (fun l => mul_nonneg (m l).cast_nonneg (hρ0 l)) (fun l u => ?_) hX he
  · rw [hform, hG]
    refine (form_backward_le hx hy ha hβ hab hr hD hp z).trans_eq ?_
    simp only [dotProduct, pow_two]
  · rw [hK]
    exact support_level c v (P l) (m l) hc (hb l) (hm l) (hρ l) u

omit [DecidableEq n] in
/-- **A bound that does not depend on the coefficients.** If the diagonal of every coarse level is at least the
Galerkin diagonal, `b ℓ i ≤ 1 / (P_ℓᵀ K P_ℓ)ᵢᵢ`, then `λmax(M A) ≤ φ + Σ_ℓ m ℓ`, with `φ` the bound of the fine
level. -/
theorem bpx_eigenvalue_le_of_galerkin {G S A : Matrix n n ℝ} {c : E → ℝ} {v : E → n → ℝ}
    (hc : ∀ e, 0 ≤ c e) (hK : S * A = sumOfSquares c v) (P : ∀ l, Matrix n (κ l) ℝ)
    {b : ∀ l, κ l → ℝ} (hb : ∀ l i, 0 ≤ b l i) {φ : ℝ} (hφ : 0 ≤ φ)
    (hG : ∀ z, (Gᵀ *ᵥ z) ⬝ᵥ ((S * A) *ᵥ (Gᵀ *ᵥ z)) ≤ φ * (z ⬝ᵥ z)) {m : L → ℕ}
    (hm : ∀ l e, (univ.filter fun i => (v e ᵥ* P l) i ≠ 0).card ≤ m l)
    (hg : ∀ l i, 0 < galerkinDiag c v (P l) i) (hd : ∀ l i, b l i ≤ (galerkinDiag c v (P l) i)⁻¹)
    {μ : ℝ} {x : n → ℝ} (hx : x ≠ 0)
    (he : (((Gᵀ * G + multilevel P b) * S) * A) *ᵥ x = μ • x) : μ ≤ φ + ∑ l, (m l : ℝ) := by
  refine eigenvalue_le_additive (hK ▸ sumOfSquares_posSemidef hc v) P hb hφ hG
    (fun l => (m l).cast_nonneg) (fun l u => ?_) hx he
  rw [hK]
  have h1 : ∀ i, b l i * galerkinDiag c v (P l) i ≤ 1 := fun i =>
    (mul_le_mul_of_nonneg_right (hd l i) (hg l i).le).trans_eq (inv_mul_cancel₀ (hg l i).ne')
  simpa using support_level c v (P l) (m l) hc (hb l) (hm l) h1 u

end BPX

/-! ### Lanczos

After `k + 1` steps from the start vector `s`, the largest Ritz value `θ` bounds the Rayleigh quotient of every
`f(H) s` with a polynomial `f` of degree at most `k`. `H` is symmetric and similar to `M A`. -/

section Lanczos

open Polynomial Polynomial.Chebyshev

/-- **Certificate of a Ritz value** in the coordinates of the eigenvectors: eigenvalues `lam i ≥ 0` and squared
components `p i` of the start vector. If `Σ p < ε T_k(1 + 2ε)² p j`, then `lam j ≤ (1 + ε) θ`. -/
theorem ritz_certificate {ι : Type*} [Fintype ι] {lam p : ι → ℝ} (hl : ∀ i, 0 ≤ lam i)
    (hp : ∀ i, 0 ≤ p i) {θ : ℝ} (hθ : 0 < θ) (k : ℕ)
    (hritz : ∀ f : ℝ[X], f.natDegree ≤ k →
      ∑ i, f.eval (lam i) ^ 2 * lam i * p i ≤ θ * ∑ i, f.eval (lam i) ^ 2 * p i)
    (j : ι) {ε : ℝ} (hε : 0 < ε) (h : ∑ i, p i < ε * (T ℝ k).eval (1 + 2 * ε) ^ 2 * p j) :
    lam j ≤ (1 + ε) * θ := by
  by_contra hlt
  push Not at hlt
  have h1ε : 0 < 1 + ε := by linarith
  set θ' := lam j / (1 + ε) with hθ'
  have h1 : θ < θ' := by rw [hθ', lt_div_iff₀ h1ε]; linarith
  have h0 : 0 < θ' := hθ.trans h1
  -- the Chebyshev polynomial scaled from `[0, θ']`
  set f : ℝ[X] := (T ℝ k).comp (C (2 / θ') * X - 1) with hf
  have hdeg : f.natDegree ≤ k := by
    refine natDegree_comp_le.trans ?_
    have h2 : (C (2 / θ') * X - 1 : ℝ[X]).natDegree ≤ 1 := by compute_degree
    have h3 : (T ℝ (k : ℤ)).natDegree = k := by simp [natDegree_T]
    rw [h3]
    exact (Nat.mul_le_mul_left k h2).trans_eq (mul_one k)
  have hev : ∀ t, f.eval t = (T ℝ k).eval (2 / θ' * t - 1) := by intro t; simp [hf, eval_comp]
  have hj : f.eval (lam j) = (T ℝ k).eval (1 + 2 * ε) := by
    rw [hev]
    congr 1
    have : lam j = (1 + ε) * θ' := by rw [hθ']; field_simp
    rw [this]; field_simp; ring
  have hsmall : ∀ i, lam i ≤ θ' → f.eval (lam i) ^ 2 ≤ 1 := by
    intro i hi
    rw [hev, sq_le_one_iff_abs_le_one]
    refine abs_eval_T_real_le_one _ (abs_le.mpr ⟨?_, ?_⟩)
    · have : 0 ≤ 2 / θ' * lam i := mul_nonneg (by positivity) (hl i)
      linarith
    · have : 2 / θ' * lam i ≤ 2 / θ' * θ' := mul_le_mul_of_nonneg_left hi (by positivity)
      rw [div_mul_cancel₀ _ h0.ne'] at this
      linarith
  have hR := hritz f hdeg
  rw [mul_sum] at hR
  have hterm : ∀ i, -(θ * p i) ≤
      f.eval (lam i) ^ 2 * lam i * p i - θ * (f.eval (lam i) ^ 2 * p i) := by
    intro i
    have e : f.eval (lam i) ^ 2 * lam i * p i - θ * (f.eval (lam i) ^ 2 * p i) =
        f.eval (lam i) ^ 2 * p i * (lam i - θ) := by ring
    rw [e]
    have hfp := mul_nonneg (sq_nonneg (f.eval (lam i))) (hp i)
    have hθp := mul_nonneg hθ.le (hp i)
    rcases le_or_gt θ (lam i) with h2 | h2
    · have := mul_nonneg hfp (sub_nonneg.mpr h2)
      linarith
    · have h3 := mul_le_mul_of_nonneg_right (hsmall i (h2.trans h1).le) (hp i)
      have h4 : f.eval (lam i) ^ 2 * p i * (θ - lam i) ≤ p i * θ :=
        mul_le_mul (by linarith) (by linarith [hl i]) (by linarith) (hp i)
      linarith
  have hsum : ∑ i, (f.eval (lam i) ^ 2 * lam i * p i - θ * (f.eval (lam i) ^ 2 * p i)) ≤ 0 := by
    rw [sum_sub_distrib]; linarith
  classical
  rw [← add_sum_erase _ _ (mem_univ j)] at hsum
  have h5 := sum_le_sum fun i (_ : i ∈ univ.erase j) => hterm i
  rw [sum_neg_distrib, ← mul_sum] at h5
  have h6 : ∑ i ∈ univ.erase j, p i ≤ ∑ i, p i :=
    sum_le_sum_of_subset_of_nonneg (erase_subset _ _) fun i _ _ => hp i
  have h7 : θ * (ε * (T ℝ k).eval (1 + 2 * ε) ^ 2 * p j) ≤
      f.eval (lam j) ^ 2 * lam j * p j - θ * (f.eval (lam j) ^ 2 * p j) := by
    rw [hj]
    have : ε * θ ≤ lam j - θ := by linarith
    have := mul_le_mul_of_nonneg_left this
      (mul_nonneg (sq_nonneg ((T ℝ k).eval (1 + 2 * ε))) (hp j))
    linarith
  have h8 := mul_le_mul_of_nonneg_left h6 hθ.le
  have h9 := mul_lt_mul_of_pos_left h hθ
  linarith

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- `ritz_certificate` for a symmetric positive semidefinite matrix `H` and the start vector `s`. `Uᵀ s` holds the
components of `s` in the eigenvectors, the columns of `U`. -/
theorem krylov_certificate {H : Matrix n n ℝ} (hH : H.PosSemidef) (s : n → ℝ) {θ : ℝ} (hθ : 0 < θ)
    (k : ℕ)
    (hritz : ∀ f : ℝ[X], f.natDegree ≤ k →
      (aeval H f *ᵥ s) ⬝ᵥ (H *ᵥ (aeval H f *ᵥ s)) ≤ θ * ((aeval H f *ᵥ s) ⬝ᵥ (aeval H f *ᵥ s)))
    (j : n) {ε : ℝ} (hε : 0 < ε)
    (h : s ⬝ᵥ s < ε * (T ℝ k).eval (1 + 2 * ε) ^ 2 *
      (((hH.1.eigenvectorUnitary : Matrix n n ℝ)ᵀ *ᵥ s) j) ^ 2) :
    hH.1.eigenvalues j ≤ (1 + ε) * θ := by
  set U : Matrix n n ℝ := (hH.1.eigenvectorUnitary : Matrix n n ℝ) with hU
  have hUU : U * Uᵀ = 1 := by
    have := Unitary.coe_mul_star_self hH.1.eigenvectorUnitary
    simpa [star_eq_conjTranspose, conjTranspose_eq_transpose_of_trivial] using this
  have hUU' : Uᵀ * U = 1 := mul_eq_one_comm.mp hUU
  have hdot : ∀ a b : n → ℝ, a ⬝ᵥ b = (Uᵀ *ᵥ a) ⬝ᵥ (Uᵀ *ᵥ b) := by
    intro a b
    rw [dotProduct_mulVec, ← mulVec_transpose, transpose_transpose, mulVec_mulVec, hUU, one_mulVec]
  have hdiag : ∀ (a : n → ℝ) i, (Uᵀ *ᵥ (H *ᵥ a)) i = hH.1.eigenvalues i * (Uᵀ *ᵥ a) i := by
    intro a i
    have h1 : H = U * diagonal hH.1.eigenvalues * Uᵀ := by
      have := hH.1.spectral_theorem
      simpa [Unitary.conjStarAlgAut_apply, star_eq_conjTranspose,
        conjTranspose_eq_transpose_of_trivial, Function.comp_def] using this
    have h2 : Uᵀ * H = diagonal hH.1.eigenvalues * Uᵀ := by
      nth_rewrite 1 [h1]
      rw [← Matrix.mul_assoc, ← Matrix.mul_assoc, hUU', Matrix.one_mul]
    rw [mulVec_mulVec, h2, ← mulVec_mulVec, mulVec_diagonal]
  have hpoly : ∀ (f : ℝ[X]) i,
      (Uᵀ *ᵥ (aeval H f *ᵥ s)) i = f.eval (hH.1.eigenvalues i) * (Uᵀ *ᵥ s) i := by
    intro f
    induction f using Polynomial.induction_on' with
    | add f g hf hg =>
      intro i
      rw [map_add, add_mulVec, mulVec_add, Pi.add_apply, hf, hg, eval_add, add_mul]
    | monomial m c =>
      intro i
      have hpow : ∀ m : ℕ, (Uᵀ *ᵥ (H ^ m *ᵥ s)) i = hH.1.eigenvalues i ^ m * (Uᵀ *ᵥ s) i := by
        intro m
        induction m with
        | zero => simp
        | succ m ih => rw [pow_succ', ← mulVec_mulVec, hdiag, ih]; ring
      rw [aeval_monomial, eval_monomial, ← Algebra.smul_def, smul_mulVec, mulVec_smul, Pi.smul_apply,
        hpow, smul_eq_mul, mul_assoc]
  refine ritz_certificate (p := fun i => (Uᵀ *ᵥ s) i ^ 2) hH.eigenvalues_nonneg
    (fun i => sq_nonneg _) hθ k (fun f hf => ?_) j hε ?_
  · have := hritz f hf
    rw [hdot, hdot (aeval H f *ᵥ s) (aeval H f *ᵥ s)] at this
    simp only [dotProduct, hdiag, hpoly] at this
    convert this using 1
    · exact sum_congr rfl fun i _ => by ring
    · congr 1
      exact sum_congr rfl fun i _ => by ring
  · rw [hdot] at h
    simpa only [dotProduct, ← pow_two] using h

end Lanczos

end JustRelax.BPXBound
