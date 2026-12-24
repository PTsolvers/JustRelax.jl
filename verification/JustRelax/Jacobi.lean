module

public import JustRelax.SymmScale
public import Mathlib.Algebra.Order.Chebyshev

@[expose] public section

/-!
# Jacobi preconditioner

`D = diag(A)` scales the momentum operator `A`. On a nonuniform grid `A` itself is not symmetric;
`S A` is, with `S` the positive diagonal matrix of control volumes.

* `support_bound`: the largest eigenvalue of `D⁻¹K` is at most the support size of the terms.
* `jacobi_similarity`, `jacobi_charpoly`: `D⁻¹A` has real positive eigenvalues.
* `weighted_rayleigh`, `weighted_rayleigh_eigenvalues`: the Rayleigh quotient that stays inside the
  spectrum, with two counterexamples for quotients that miss a weight.
* `nonsymmetric_eigenvalue`: how far a nonsymmetric term, such as the horizontal free-surface
  stabilization (`Operator.advection`), can move the eigenvalues.

`Operator.eigenvalue_le_four` proves the bound `λmax ≤ 4` for the momentum operator.
-/

namespace JustRelax.Jacobi

open Matrix Polynomial JustRelax.SymmScale

variable {n E : Type*} [Fintype n] [DecidableEq n] [Fintype E]

section SupportBound

/-- The matrix `K = Σₑ cₑ vₑ vₑᵀ`. -/
def sumOfSquares (c : E → ℝ) (v : E → n → ℝ) : Matrix n n ℝ :=
  ∑ e, c e • vecMulVec (v e) (v e)

omit [DecidableEq n] in
/-- `xᵀ K x = Σₑ cₑ (vₑ · x)²`. -/
theorem quad_sumOfSquares (c : E → ℝ) (v : E → n → ℝ) (x : n → ℝ) :
    x ⬝ᵥ (sumOfSquares c v *ᵥ x) = ∑ e, c e * (v e ⬝ᵥ x) ^ 2 := by
  simp only [sumOfSquares, sum_mulVec, dotProduct_sum, smul_mulVec, dotProduct_smul, smul_eq_mul]
  refine Finset.sum_congr rfl fun e _ => ?_
  rw [vecMulVec_mulVec]
  simp only [dotProduct_smul, op_smul_eq_smul, smul_eq_mul, dotProduct_comm x (v e)]
  ring

omit [Fintype n] [DecidableEq n] in
theorem diag_sumOfSquares (c : E → ℝ) (v : E → n → ℝ) (i : n) :
    sumOfSquares c v i i = ∑ e, c e * v e i ^ 2 := by
  simp [sumOfSquares, Matrix.sum_apply, vecMulVec_apply, pow_two]

omit [DecidableEq n] in
/-- **Support bound.** If `K = Σₑ cₑ vₑ vₑᵀ` with `cₑ ≥ 0` and every `vₑ` has at most `m` nonzero
entries, then `xᵀ K x ≤ m · Σᵢ Kᵢᵢ xᵢ²` for every `x`. -/
theorem support_bound (c : E → ℝ) (v : E → n → ℝ) (m : ℕ) (hc : ∀ e, 0 ≤ c e)
    (hv : ∀ e, (Finset.univ.filter fun i => v e i ≠ 0).card ≤ m) (x : n → ℝ) :
    x ⬝ᵥ (sumOfSquares c v *ᵥ x) ≤ m * ∑ i, sumOfSquares c v i i * x i ^ 2 := by
  have key : ∀ e, (v e ⬝ᵥ x) ^ 2 ≤ m * ∑ i, v e i ^ 2 * x i ^ 2 := by
    intro e
    set s := Finset.univ.filter fun i => v e i ≠ 0
    have h1 : v e ⬝ᵥ x = ∑ i ∈ s, v e i * x i := by
      rw [dotProduct, Finset.sum_filter_of_ne]
      intro i _ h h0
      exact h (by rw [h0, zero_mul])
    have h2 : ∑ i ∈ s, (v e i * x i) ^ 2 ≤ ∑ i, v e i ^ 2 * x i ^ 2 := by
      simp only [mul_pow]
      exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _)
        fun i _ _ => by positivity
    have h3 : 0 ≤ ∑ i, v e i ^ 2 * x i ^ 2 := Finset.sum_nonneg fun i _ => by positivity
    calc (v e ⬝ᵥ x) ^ 2 = (∑ i ∈ s, v e i * x i) ^ 2 := by rw [h1]
      _ ≤ s.card * ∑ i ∈ s, (v e i * x i) ^ 2 := sq_sum_le_card_mul_sum_sq
      _ ≤ s.card * ∑ i, v e i ^ 2 * x i ^ 2 := by gcongr
      _ ≤ m * ∑ i, v e i ^ 2 * x i ^ 2 := by
          have : (s.card : ℝ) ≤ m := by exact_mod_cast hv e
          gcongr
  rw [quad_sumOfSquares]
  calc ∑ e, c e * (v e ⬝ᵥ x) ^ 2
      ≤ ∑ e, c e * (m * ∑ i, v e i ^ 2 * x i ^ 2) :=
        Finset.sum_le_sum fun e _ => mul_le_mul_of_nonneg_left (key e) (hc e)
    _ = m * ∑ i, sumOfSquares c v i i * x i ^ 2 := by
        simp only [diag_sumOfSquares, Finset.mul_sum, Finset.sum_mul]
        rw [Finset.sum_comm]
        exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun e _ => by ring

/-- The support bound with `D = diag(K)`: `xᵀ K x ≤ m · xᵀ D x`. -/
theorem support_bound_diag (c : E → ℝ) (v : E → n → ℝ) (m : ℕ) (hc : ∀ e, 0 ≤ c e)
    (hv : ∀ e, (Finset.univ.filter fun i => v e i ≠ 0).card ≤ m) (x : n → ℝ) :
    x ⬝ᵥ (sumOfSquares c v *ᵥ x)
      ≤ m * (x ⬝ᵥ (diagonal (sumOfSquares c v).diag *ᵥ x)) := by
  refine (support_bound c v m hc hv x).trans_eq ?_
  simp only [dotProduct, mulVec_diagonal, diag_apply]
  congr 1
  exact Finset.sum_congr rfl fun i _ => by ring

/-- `λmax(D⁻¹K) ≤ m`: every eigenvalue `μ` of `D⁻¹K`, `D = diag(K)` positive, is at most `m`. -/
theorem support_bound_eigenvalue (c : E → ℝ) (v : E → n → ℝ) (m : ℕ) (hc : ∀ e, 0 ≤ c e)
    (hv : ∀ e, (Finset.univ.filter fun i => v e i ≠ 0).card ≤ m)
    (hD : ∀ i, 0 < sumOfSquares c v i i) {μ : ℝ} {x : n → ℝ} (hx : x ≠ 0)
    (h : (diagonal (fun i => (sumOfSquares c v i i)⁻¹) * sumOfSquares c v) *ᵥ x = μ • x) :
    μ ≤ m := by
  set K := sumOfSquares c v
  have hK : ∀ i, (K *ᵥ x) i = μ * (K i i * x i) := by
    intro i
    have := congrFun h i
    rw [← mulVec_mulVec, mulVec_diagonal, Pi.smul_apply, smul_eq_mul] at this
    have h0 := (hD i).ne'
    field_simp at this
    linarith
  have hq : x ⬝ᵥ (K *ᵥ x) = μ * ∑ i, K i i * x i ^ 2 := by
    simp only [dotProduct, hK, Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring
  have hpos : 0 < ∑ i, K i i * x i ^ 2 := by
    obtain ⟨i, hi⟩ := Function.ne_iff.mp hx
    refine Finset.sum_pos' (fun j _ => mul_nonneg (hD j).le (sq_nonneg _)) ⟨i, Finset.mem_univ _, ?_⟩
    exact mul_pos (hD i) (by have : x i ≠ 0 := hi; positivity)
  have := support_bound c v m hc hv x
  rw [hq] at this
  exact le_of_mul_le_mul_right this hpos

end SupportBound

section Similarity

/-- **Weighted symmetry, Jacobi.** For positive diagonal `S = diagonal s`, `D = diagonal d` and any
`A`, with `W = S D`: `W^{1/2} (D⁻¹A) W^{-1/2} = W^{-1/2} (S A) W^{-1/2}`. -/
theorem jacobi_similarity {s d : n → ℝ} (hs : ∀ i, 0 < s i) (hd : ∀ i, 0 < d i)
    (A : Matrix n n ℝ) :
    diagonal (fun i => √(s i * d i)) * ((diagonal d)⁻¹ * A) * (diagonal fun i => √(s i * d i))⁻¹
      = symmScale (fun i => s i * d i) (diagonal s * A) := by
  have hw : ∀ i, 0 < s i * d i := fun i => mul_pos (hs i) (hd i)
  have inv_diag : ∀ {f : n → ℝ}, (∀ i, 0 < f i) → (diagonal f)⁻¹ = diagonal fun i => (f i)⁻¹ := by
    intro f hf
    refine inv_eq_right_inv ?_
    rw [diagonal_mul_diagonal, ← diagonal_one]
    congr 1; ext i; exact mul_inv_cancel₀ (hf i).ne'
  rw [inv_diag hd, inv_diag fun i => Real.sqrt_pos.mpr (hw i)]
  ext i j
  simp only [symmScale_apply, mul_diagonal, diagonal_mul]
  have h1 := (Real.sqrt_pos.mpr (hw i)).ne'
  have h2 := (hd i).ne'
  have h3 : √(s i * d i) * √(s i * d i) = s i * d i := Real.mul_self_sqrt (hw i).le
  have h4 : √(s i * d i) * (d i)⁻¹ = (√(s i * d i))⁻¹ * s i := by
    field_simp
    rw [pow_two, h3]
  rw [← mul_assoc, h4, mul_assoc _ (s i)]

/-- If `S A` is symmetric positive definite, the right side of `jacobi_similarity` is too. -/
theorem jacobi_similar_posDef {s d : n → ℝ} (hs : ∀ i, 0 < s i) (hd : ∀ i, 0 < d i)
    {A : Matrix n n ℝ} (hA : (diagonal s * A).PosDef) :
    (symmScale (fun i => s i * d i) (diagonal s * A)).PosDef :=
  symmScale_posDef (fun i => mul_pos (hs i) (hd i)) hA

/-- If `S A` is symmetric positive definite and `D` is positive diagonal, all eigenvalues of
`D⁻¹A` are real and positive. -/
theorem jacobi_charpoly {s d : n → ℝ} (hs : ∀ i, 0 < s i) (hd : ∀ i, 0 < d i)
    {A : Matrix n n ℝ} (hA : (diagonal s * A).PosDef) :
    ∃ e : n → ℝ, (∀ i, 0 < e i) ∧ ((diagonal d)⁻¹ * A).charpoly = ∏ i, (X - C (e i)) := by
  refine charpoly_of_similar ?_ (jacobi_similar_posDef hs hd hA) (jacobi_similarity hs hd A)
  rw [isUnit_diagonal, Pi.isUnit_iff]
  exact fun i => (Real.sqrt_pos.mpr (mul_pos (hs i) (hd i))).ne'.isUnit

end Similarity

section Rayleigh

/-- **Weighted Rayleigh quotient.** If `a D ≤ K ≤ b D` in the Loewner order, `D` positive diagonal,
then `a ≤ xᵀKx / xᵀDx ≤ b` for every `x ≠ 0`. -/
theorem weighted_rayleigh {d : n → ℝ} (hd : ∀ i, 0 < d i) {K : Matrix n n ℝ} {a b : ℝ}
    (ha : (K - a • diagonal d).PosSemidef) (hb : (b • diagonal d - K).PosSemidef)
    {x : n → ℝ} (hx : x ≠ 0) :
    a ≤ x ⬝ᵥ (K *ᵥ x) / x ⬝ᵥ (diagonal d *ᵥ x) ∧
      x ⬝ᵥ (K *ᵥ x) / x ⬝ᵥ (diagonal d *ᵥ x) ≤ b := by
  have hpos : 0 < x ⬝ᵥ (diagonal d *ᵥ x) := by
    simpa using (PosDef.diagonal hd).dotProduct_mulVec_pos hx
  have h1 := ha.dotProduct_mulVec_nonneg x
  have h2 := hb.dotProduct_mulVec_nonneg x
  simp only [star_trivial, sub_mulVec, smul_mulVec, dotProduct_sub, dotProduct_smul,
    smul_eq_mul] at h1 h2
  rw [le_div_iff₀ hpos, div_le_iff₀ hpos]
  constructor <;> linarith

/-- The weighted Rayleigh quotient of the operator `D⁻¹A` when only `S A` is symmetric: if all
eigenvalues of `D⁻¹A` lie in `[a, b]`, then so does `xᵀ S A x / xᵀ S D x` for every `x ≠ 0`. With a
uniform weight `S = 1` this is `xᵀAx / xᵀDx`. -/
theorem weighted_rayleigh_eigenvalues {s d : n → ℝ} (hs : ∀ i, 0 < s i) (hd : ∀ i, 0 < d i)
    {A : Matrix n n ℝ} (hA : (diagonal s * A).IsHermitian) {a b : ℝ}
    (hab : ∀ (μ : ℝ) (v : n → ℝ), v ≠ 0 → ((diagonal d)⁻¹ * A) *ᵥ v = μ • v → a ≤ μ ∧ μ ≤ b)
    {x : n → ℝ} (hx : x ≠ 0) :
    a ≤ x ⬝ᵥ ((diagonal s * A) *ᵥ x) / x ⬝ᵥ (diagonal (fun i => s i * d i) *ᵥ x) ∧
      x ⬝ᵥ ((diagonal s * A) *ᵥ x) / x ⬝ᵥ (diagonal (fun i => s i * d i) *ᵥ x) ≤ b := by
  have hw : ∀ i, 0 < s i * d i := fun i => mul_pos (hs i) (hd i)
  have hu : IsUnit (diagonal d : Matrix n n ℝ).det := by
    rw [det_diagonal]; exact (Finset.prod_pos fun i _ => hd i).ne'.isUnit
  have hgen : ∀ (μ : ℝ) (v : n → ℝ), v ≠ 0 →
      (diagonal s * A) *ᵥ v = μ • (diagonal (fun i => s i * d i) *ᵥ v) → a ≤ μ ∧ μ ≤ b := by
    intro μ v hv h
    refine hab μ v hv ?_
    have hAv : A *ᵥ v = diagonal d *ᵥ (μ • v) := by
      ext i
      have := congrFun h i
      simp only [← mulVec_mulVec, mulVec_diagonal, Pi.smul_apply, smul_eq_mul] at this ⊢
      exact mul_left_cancel₀ (hs i).ne' (by linarith)
    rw [← mulVec_mulVec, hAv, mulVec_mulVec, nonsing_inv_mul _ hu, one_mulVec]
  refine weighted_rayleigh hw (loewner_of_eigenvalues hw hA fun μ v hv h => (hgen μ v hv h).1) ?_ hx
  have := loewner_of_eigenvalues (K := -(diagonal s * A)) (a := -b) hw hA.neg fun μ v hv h => by
    have h' : (diagonal s * A) *ᵥ v = (-μ) • (diagonal (fun i => s i * d i) *ᵥ v) := by
      rw [neg_smul, ← h, neg_mulVec, neg_neg]
    linarith [(hgen _ v hv h').2]
  convert this using 1
  rw [neg_smul]; abel

/-- The symmetric positive definite matrix of `unweighted_rayleigh_counterexample`. -/
def K₁ : Matrix (Fin 2) (Fin 2) ℝ := !![4, 1; 1, 1]

/-- **The unweighted quotient leaves the spectrum.** For `K = [4 1; 1 1]` and `D = diag(K)` the
eigenvalues of `D⁻¹K` are `1/2` and `3/2`, and `D/2 ≤ K ≤ 3D/2`. The quotient `xᵀD⁻¹Kx / xᵀx` is
`13/8 > 3/2` at `x = (1, 1)` and `3/8 < 1/2` at `x = (1, -1)`. -/
theorem unweighted_rayleigh_counterexample :
    let D : Matrix (Fin 2) (Fin 2) ℝ := diagonal ![4, 1]
    let Di : Matrix (Fin 2) (Fin 2) ℝ := diagonal ![1 / 4, 1]
    K₁.PosDef ∧ Di * D = 1 ∧
      (Di * K₁) *ᵥ ![1, -2] = (1 / 2 : ℝ) • ![1, -2] ∧
      (Di * K₁) *ᵥ ![1, 2] = (3 / 2 : ℝ) • ![1, 2] ∧
      (K₁ - (1 / 2 : ℝ) • D).PosSemidef ∧ ((3 / 2 : ℝ) • D - K₁).PosSemidef ∧
      ![1, 1] ⬝ᵥ ((Di * K₁) *ᵥ ![1, 1]) / (![1, 1] ⬝ᵥ ![1, 1]) = (13 / 8 : ℝ) ∧
      ![1, -1] ⬝ᵥ ((Di * K₁) *ᵥ ![1, -1]) / (![1, -1] ⬝ᵥ ![1, -1]) = (3 / 8 : ℝ) := by
  intro D Di
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · refine PosDef.of_dotProduct_mulVec_pos ?_ ?_
    · ext i j; fin_cases i <;> fin_cases j <;> simp [K₁]
    · intro x hx
      have : x 0 ≠ 0 ∨ x 1 ≠ 0 := by
        by_contra h
        push Not at h
        exact hx (by ext i; fin_cases i <;> simp [h.1, h.2])
      have e : star x ⬝ᵥ (K₁ *ᵥ x) = 3 * x 0 ^ 2 + (x 0 + x 1) ^ 2 := by
        simp [K₁, dotProduct, mulVec, Fin.sum_univ_two]; ring
      rw [e]
      rcases this with h | h
      · positivity
      · by_cases h0 : x 0 = 0
        · rw [h0]; simp only [zero_add]; positivity
        · positivity
  · ext i j; fin_cases i <;> fin_cases j <;> simp [Di, D]
  · ext i; fin_cases i <;> simp [Di, K₁, mulVec, dotProduct, Fin.sum_univ_two] <;> norm_num
  · ext i; fin_cases i <;> simp [Di, K₁, mulVec, dotProduct, Fin.sum_univ_two] <;> norm_num
  · refine PosSemidef.of_dotProduct_mulVec_nonneg ?_ fun x => ?_
    · ext i j; fin_cases i <;> fin_cases j <;> simp [K₁, D]
    · have : star x ⬝ᵥ ((K₁ - (1 / 2 : ℝ) • D) *ᵥ x) = (2 * x 0 + x 1) ^ 2 / 2 := by
        simp [K₁, D, dotProduct, mulVec, Fin.sum_univ_two]; ring
      rw [this]; positivity
  · refine PosSemidef.of_dotProduct_mulVec_nonneg ?_ fun x => ?_
    · ext i j; fin_cases i <;> fin_cases j <;> simp [K₁, D]
    · have : star x ⬝ᵥ (((3 / 2 : ℝ) • D - K₁) *ᵥ x) = (2 * x 0 - x 1) ^ 2 / 2 := by
        simp [K₁, D, dotProduct, mulVec, Fin.sum_univ_two]; ring
      rw [this]; positivity
  · simp [Di, K₁, mulVec, dotProduct, Fin.sum_univ_two]; norm_num
  · simp [Di, K₁, mulVec, dotProduct, Fin.sum_univ_two]; norm_num

/-- **The weight `D` alone is not enough when `A` is not symmetric.** For `A = [3 1; 4 3]`,
`S = diag(4, 1)` the product `S A` is symmetric, `D = diag(A) = 3 I`, and the eigenvalues of `D⁻¹A`
are `1/3` and `5/3`. The quotient `xᵀAx / xᵀDx` is `11/6 > 5/3` at `x = (1, 1)` and `1/6 < 1/3` at
`x = (1, -1)`. -/
theorem missing_volume_weight_counterexample :
    let A : Matrix (Fin 2) (Fin 2) ℝ := !![3, 1; 4, 3]
    let S : Matrix (Fin 2) (Fin 2) ℝ := diagonal ![4, 1]
    let D : Matrix (Fin 2) (Fin 2) ℝ := diagonal ![3, 3]
    let Di : Matrix (Fin 2) (Fin 2) ℝ := diagonal ![1 / 3, 1 / 3]
    (S * A).PosDef ∧ Di * D = 1 ∧
      (Di * A) *ᵥ ![1, -2] = (1 / 3 : ℝ) • ![1, -2] ∧
      (Di * A) *ᵥ ![1, 2] = (5 / 3 : ℝ) • ![1, 2] ∧
      ![1, 1] ⬝ᵥ (A *ᵥ ![1, 1]) / (![1, 1] ⬝ᵥ (D *ᵥ ![1, 1])) = (11 / 6 : ℝ) ∧
      ![1, -1] ⬝ᵥ (A *ᵥ ![1, -1]) / (![1, -1] ⬝ᵥ (D *ᵥ ![1, -1])) = (1 / 6 : ℝ) := by
  intro A S D Di
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · refine PosDef.of_dotProduct_mulVec_pos ?_ ?_
    · ext i j; fin_cases i <;> fin_cases j <;> simp [A, S]
    · intro x hx
      have : x 0 ≠ 0 ∨ x 1 ≠ 0 := by
        by_contra h
        push Not at h
        exact hx (by ext i; fin_cases i <;> simp [h.1, h.2])
      have e : star x ⬝ᵥ ((S * A) *ᵥ x) = 8 * x 0 ^ 2 + (2 * x 0 + 2 * x 1) ^ 2 - x 1 ^ 2 := by
        simp [A, S, dotProduct, mulVec, Fin.sum_univ_two]; ring
      rw [e]
      rcases this with h | h
      · nlinarith [sq_nonneg (3 * x 1 + 4 * x 0), sq_pos_of_ne_zero h]
      · nlinarith [sq_nonneg (3 * x 0 + x 1), sq_pos_of_ne_zero h, sq_nonneg (x 0),
          sq_nonneg (12 * x 0 + 4 * x 1)]
  · ext i j; fin_cases i <;> fin_cases j <;> simp [Di, D]
  · ext i; fin_cases i <;> simp [Di, A, mulVec, dotProduct, Fin.sum_univ_two] <;> norm_num
  · ext i; fin_cases i <;> simp [Di, A, mulVec, dotProduct, Fin.sum_univ_two] <;> norm_num
  · simp [A, D, mulVec, dotProduct, Fin.sum_univ_two]; norm_num
  · simp [A, D, mulVec, dotProduct, Fin.sum_univ_two]; norm_num

end Rayleigh

section Nonsymmetric

omit [DecidableEq n] in
/-- `|aᵀ C b| ≤ ½ Σᵢ (Σⱼ |Cᵢⱼ|) aᵢ² + ½ Σⱼ (Σᵢ |Cᵢⱼ|) bⱼ²`. -/
theorem abs_bilin_le (C : Matrix n n ℝ) (a b : n → ℝ) :
    |a ⬝ᵥ (C *ᵥ b)| ≤ (∑ i, (∑ j, |C i j|) * a i ^ 2 + ∑ j, (∑ i, |C i j|) * b j ^ 2) / 2 := by
  have h : ∀ i j, |a i * (C i j * b j)| ≤ (|C i j| * a i ^ 2 + |C i j| * b j ^ 2) / 2 := by
    intro i j
    rw [abs_mul, abs_mul, ← sq_abs (a i), ← sq_abs (b j)]
    nlinarith [mul_nonneg (abs_nonneg (C i j)) (sq_nonneg (|a i| - |b j|))]
  calc |a ⬝ᵥ (C *ᵥ b)| = |∑ i, ∑ j, a i * (C i j * b j)| := by
        simp only [dotProduct, mulVec, Finset.mul_sum]
    _ ≤ ∑ i, ∑ j, |a i * (C i j * b j)| :=
        (Finset.abs_sum_le_sum_abs _ _).trans
          (Finset.sum_le_sum fun i _ => Finset.abs_sum_le_sum_abs _ _)
    _ ≤ ∑ i, ∑ j, (|C i j| * a i ^ 2 + |C i j| * b j ^ 2) / 2 :=
        Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => h i j
    _ = _ := by
        simp only [← Finset.sum_div, Finset.sum_add_distrib, Finset.sum_mul]
        rw [Finset.sum_comm (f := fun i j => |C i j| * b j ^ 2)]

omit [DecidableEq n] in
/-- **Eigenvalues with a nonsymmetric term.** Let `λ₀ xᵀDx ≤ xᵀKx ≤ Λ xᵀDx` for a symmetric `K` and a
positive diagonal `D`, and let `κ` bound `(Σⱼ |Cᵢⱼ| + Σⱼ |Cⱼᵢ|) / (2 Dᵢ)` over the rows. Every
eigenvalue `p + i q` of `D⁻¹(K + C)`, with eigenvector `a + i b`, satisfies `λ₀ - κ ≤ p ≤ Λ + κ` and
`|q| ≤ κ`. -/
theorem nonsymmetric_eigenvalue {K C : Matrix n n ℝ} {d : n → ℝ} (hK : K.IsHermitian)
    (hd : ∀ i, 0 < d i) {lo hi κ p q : ℝ}
    (hlo : ∀ x : n → ℝ, lo * ∑ i, d i * x i ^ 2 ≤ x ⬝ᵥ (K *ᵥ x))
    (hhi : ∀ x : n → ℝ, x ⬝ᵥ (K *ᵥ x) ≤ hi * ∑ i, d i * x i ^ 2)
    (hκ : ∀ i, ∑ j, |C i j| + ∑ j, |C j i| ≤ 2 * κ * d i) {a b : n → ℝ} (hne : a ≠ 0 ∨ b ≠ 0)
    (ha : ∀ i, ((K + C) *ᵥ a) i = d i * (p * a i - q * b i))
    (hb : ∀ i, ((K + C) *ᵥ b) i = d i * (p * b i + q * a i)) :
    lo - κ ≤ p ∧ p ≤ hi + κ ∧ |q| ≤ κ := by
  have sym : a ⬝ᵥ (K *ᵥ b) = b ⬝ᵥ (K *ᵥ a) := by
    rw [dotProduct_mulVec, ← mulVec_transpose, dotProduct_comm,
      ← conjTranspose_eq_transpose_of_trivial, hK.eq]
  set A := ∑ i, d i * a i ^ 2
  set B := ∑ i, d i * b i ^ 2
  have nn : ∀ x : n → ℝ, 0 ≤ ∑ i, d i * x i ^ 2 := fun x =>
    Finset.sum_nonneg fun i _ => mul_nonneg (hd i).le (sq_nonneg _)
  have pos : ∀ x : n → ℝ, x ≠ 0 → 0 < ∑ i, d i * x i ^ 2 := by
    intro x hx
    obtain ⟨i, hi⟩ := Function.ne_iff.mp hx
    have : x i ≠ 0 := hi
    exact Finset.sum_pos' (fun j _ => mul_nonneg (hd j).le (sq_nonneg _))
      ⟨i, Finset.mem_univ _, mul_pos (hd i) (by positivity)⟩
  have hAB : 0 < A + B := by
    rcases hne with h | h
    · linarith [pos a h, nn b]
    · linarith [pos b h, nn a]
  have expand : ∀ x y z : n → ℝ, ∀ s t : ℝ, (∀ i, ((K + C) *ᵥ y) i = d i * (s * y i + t * z i)) →
      x ⬝ᵥ (K *ᵥ y) + x ⬝ᵥ (C *ᵥ y) = s * ∑ i, d i * (x i * y i) + t * ∑ i, d i * (x i * z i) := by
    intro x y z s t h
    rw [← dotProduct_add, ← add_mulVec]
    simp only [dotProduct, h, Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  have ha' : ∀ i, ((K + C) *ᵥ a) i = d i * (p * a i + -q * b i) := fun i => by rw [ha]; ring
  have e1 := expand a a b p (-q) ha'
  have e2 := expand b b a p q hb
  have e3 := expand a b a p q hb
  have e4 := expand b a b p (-q) ha'
  have sA : ∑ i, d i * (a i * a i) = A := Finset.sum_congr rfl fun i _ => by ring
  have sB : ∑ i, d i * (b i * b i) = B := Finset.sum_congr rfl fun i _ => by ring
  have sC : ∑ i, d i * (a i * b i) = ∑ i, d i * (b i * a i) :=
    Finset.sum_congr rfl fun i _ => by ring
  have hsum : ∀ x : n → ℝ, ∑ i, (∑ j, |C i j|) * x i ^ 2 + ∑ j, (∑ i, |C i j|) * x j ^ 2 ≤
      2 * κ * ∑ i, d i * x i ^ 2 := by
    intro x
    rw [← Finset.sum_add_distrib, Finset.mul_sum]
    refine Finset.sum_le_sum fun i _ => ?_
    nlinarith [mul_le_mul_of_nonneg_right (hκ i) (sq_nonneg (x i))]
  have ca := abs_le.mp ((abs_bilin_le C a a).trans (div_le_div_of_nonneg_right (hsum a) two_pos.le))
  have cb := abs_le.mp ((abs_bilin_le C b b).trans (div_le_div_of_nonneg_right (hsum b) two_pos.le))
  have hp : p * (A + B) = a ⬝ᵥ (K *ᵥ a) + b ⬝ᵥ (K *ᵥ b) + (a ⬝ᵥ (C *ᵥ a) + b ⬝ᵥ (C *ᵥ b)) := by
    rw [sA] at e1; rw [sB] at e2; rw [sC] at e1
    linarith
  have hq : q * (A + B) = a ⬝ᵥ (C *ᵥ b) - b ⬝ᵥ (C *ᵥ a) := by
    rw [sA] at e3; rw [sB] at e4; rw [sC] at e3
    linarith
  have hqa := abs_le.mp (abs_bilin_le C a b)
  have hqb := abs_le.mp (abs_bilin_le C b a)
  have ha2 := hsum a
  have hb2 := hsum b
  have l1 := hlo a; have l2 := hlo b; have u1 := hhi a; have u2 := hhi b
  refine ⟨le_of_mul_le_mul_right ?_ hAB, le_of_mul_le_mul_right ?_ hAB, abs_le.mpr
    ⟨le_of_mul_le_mul_right ?_ hAB, le_of_mul_le_mul_right ?_ hAB⟩⟩
  · rw [hp]; linarith [ca.1, cb.1]
  · rw [hp]; linarith [ca.2, cb.2]
  · rw [hq]; linarith [hqa.1, hqb.2]
  · rw [hq]; linarith [hqa.2, hqb.1]

end Nonsymmetric

end JustRelax.Jacobi
