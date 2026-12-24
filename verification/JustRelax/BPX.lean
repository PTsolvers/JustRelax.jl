module

public import JustRelax.FSAI

@[expose] public section

/-!
# BPX preconditioner

The additive multilevel operator `N = Σ_ℓ P_ℓ B_ℓ P_ℓᵀ`, with prolongations `P_ℓ` from the unknowns
`κ ℓ` of level `ℓ` to the fine unknowns `n`. The preconditioner is `M = N S`.

The solver has a diagonal fine level (`multilevel_posDef`). `multilevel_posDef_of_fine` and
`multilevel_charpoly` also cover a fine level that is not diagonal, such as the FSAI factor `B = Gᵀ G`.
-/

namespace JustRelax.BPX

open Matrix Polynomial JustRelax.FSAI JustRelax.SymmScale

variable {n L : Type*} [Fintype n] [DecidableEq n] [Fintype L]
  {κ : L → Type*} [∀ l, Fintype (κ l)] [∀ l, DecidableEq (κ l)]

/-- `Σ_ℓ P_ℓ B_ℓ P_ℓᵀ` with diagonal `B_ℓ = diagonal (b ℓ)`. -/
def multilevel (P : ∀ l, Matrix n (κ l) ℝ) (b : ∀ l, κ l → ℝ) : Matrix n n ℝ :=
  ∑ l, P l * diagonal (b l) * (P l)ᵀ

omit [Fintype n] [DecidableEq n] in
theorem level_posSemidef {k : Type*} [Fintype k] [DecidableEq k] (P : Matrix n k ℝ) {b : k → ℝ}
    (hb : ∀ i, 0 < b i) : (P * diagonal b * Pᵀ).PosSemidef := by
  simpa [conjTranspose_eq_transpose_of_trivial] using
    (PosSemidef.diagonal fun i => (hb i).le).mul_mul_conjTranspose_same P

omit [Fintype n] [DecidableEq n] in
/-- **Additive multilevel operator.** `Σ_ℓ P_ℓ B_ℓ P_ℓᵀ` with positive diagonal `B_ℓ` and arbitrary
rectangular `P_ℓ` is symmetric positive semidefinite. -/
theorem multilevel_posSemidef (P : ∀ l, Matrix n (κ l) ℝ) {b : ∀ l, κ l → ℝ}
    (hb : ∀ l i, 0 < b l i) : (multilevel P b).PosSemidef :=
  posSemidef_sum _ fun l _ => level_posSemidef (P l) (hb l)

omit [Fintype n] [DecidableEq n] in
/-- A symmetric positive definite fine-level operator `F` plus the coarse levels is symmetric
positive definite. -/
theorem multilevel_posDef_of_fine {F : Matrix n n ℝ} (hF : F.PosDef)
    (P : ∀ l, Matrix n (κ l) ℝ) {b : ∀ l, κ l → ℝ} (hb : ∀ l i, 0 < b l i) :
    (F + multilevel P b).PosDef :=
  hF.add_posSemidef (multilevel_posSemidef P hb)

omit [Fintype n] in
/-- `Σ_ℓ P_ℓ B_ℓ P_ℓᵀ` is symmetric positive definite if one level `l₀` has the fine unknowns and
`P = 1`. The equivalence `σ` identifies the unknowns of `l₀` with `n`. -/
theorem multilevel_posDef (P : ∀ l, Matrix n (κ l) ℝ) {b : ∀ l, κ l → ℝ}
    (hb : ∀ l i, 0 < b l i) (l₀ : L) (σ : n ≃ κ l₀)
    (hP : P l₀ = (1 : Matrix (κ l₀) (κ l₀) ℝ).submatrix σ id) : (multilevel P b).PosDef := by
  classical
  have h0 : (P l₀ * diagonal (b l₀) * (P l₀)ᵀ).PosDef := by
    have : P l₀ * diagonal (b l₀) * (P l₀)ᵀ = diagonal fun i => b l₀ (σ i) := by
      ext i j
      rw [hP, Matrix.mul_apply]
      by_cases hij : i = j <;> simp [mul_diagonal, Matrix.one_apply, hij]
    rw [this]
    exact PosDef.diagonal fun i => hb l₀ (σ i)
  rw [multilevel, ← Finset.add_sum_erase _ _ (Finset.mem_univ l₀)]
  exact h0.add_posSemidef (posSemidef_sum _ fun l _ => level_posSemidef (P l) (hb l))

open scoped MatrixOrder in
/-- A symmetric positive definite matrix is `Cᵀ C` with `C` invertible. -/
theorem exists_factor {N : Matrix n n ℝ} (hN : N.PosDef) :
    ∃ C : Matrix n n ℝ, IsUnit C ∧ N = Cᵀ * C := by
  obtain ⟨C, hC⟩ := CStarAlgebra.nonneg_iff_eq_star_mul_self.mp hN.posSemidef.nonneg
  have hC' : N = Cᵀ * C := by
    rw [hC, star_eq_conjTranspose, conjTranspose_eq_transpose_of_trivial]
  refine ⟨C, ?_, hC'⟩
  have := hN.det_pos
  rw [hC', det_mul, det_transpose] at this
  rw [isUnit_iff_isUnit_det]
  exact (left_ne_zero_of_mul this.ne').isUnit

/-- Weighted symmetry for `M = N S` with any symmetric positive definite `N`: if `S A` is symmetric
positive definite, all eigenvalues of `M A` are real and positive. -/
theorem spd_preconditioner_charpoly {N S A : Matrix n n ℝ} (hN : N.PosDef) (hA : (S * A).PosDef) :
    ∃ e : n → ℝ, (∀ i, 0 < e i) ∧ ((N * S) * A).charpoly = ∏ i, (X - C (e i)) := by
  obtain ⟨F, hF, rfl⟩ := exists_factor hN
  exact fsai_charpoly hF hA

/-- BPX with an FSAI fine level, `M = (Gᵀ G + Σ_ℓ P_ℓ B_ℓ P_ℓᵀ) S`: if `S A` is symmetric positive
definite and `G` is invertible, all eigenvalues of `M A` are real and positive. -/
theorem multilevel_charpoly {G S A : Matrix n n ℝ} (hG : IsUnit G)
    (P : ∀ l, Matrix n (κ l) ℝ) {b : ∀ l, κ l → ℝ} (hb : ∀ l i, 0 < b l i)
    (hA : (S * A).PosDef) :
    ∃ e : n → ℝ, (∀ i, 0 < e i) ∧
      (((Gᵀ * G + multilevel P b) * S) * A).charpoly = ∏ i, (X - C (e i)) := by
  refine spd_preconditioner_charpoly (multilevel_posDef_of_fine ?_ P hb) hA
  simpa [conjTranspose_eq_transpose_of_trivial] using
    PosDef.conjTranspose_mul_self G (mulVec_injective_of_isUnit hG)

end JustRelax.BPX
