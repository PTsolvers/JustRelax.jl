module

public import Mathlib.Analysis.Matrix.PosDef
public import Mathlib.Analysis.Matrix.Order
public import Mathlib.LinearAlgebra.Matrix.Charpoly.Coeff

@[expose] public section

/-!
# Shared facts on symmetric matrices and diagonal scalings

All matrices are real, on a finite index type `n`. `Matrix.PosDef` and `Matrix.PosSemidef` include
symmetry. A positive diagonal matrix is `diagonal d` with `∀ i, 0 < d i`.
-/

namespace JustRelax.SymmScale

open Matrix Polynomial

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- The symmetrically scaled matrix `D^{-1/2} K D^{-1/2}` for `D = diagonal d`. -/
noncomputable def symmScale (d : n → ℝ) (K : Matrix n n ℝ) : Matrix n n ℝ :=
  diagonal (fun i => (√(d i))⁻¹) * K * diagonal (fun i => (√(d i))⁻¹)

theorem symmScale_apply (d : n → ℝ) (K : Matrix n n ℝ) (i j : n) :
    symmScale d K i j = (√(d i))⁻¹ * K i j * (√(d j))⁻¹ := by
  simp [symmScale, mul_diagonal, diagonal_mul]

theorem symmScale_isHermitian (d : n → ℝ) {K : Matrix n n ℝ} (hK : K.IsHermitian) :
    (symmScale d K).IsHermitian := by
  ext i j
  have := hK.apply i j
  simp only [star_trivial] at this
  simp only [conjTranspose_apply, symmScale_apply, star_trivial, this]
  ring

/-- `D^{-1/2} K D^{-1/2}` is symmetric positive definite if `K` is and `D` is positive. -/
theorem symmScale_posDef {d : n → ℝ} (hd : ∀ i, 0 < d i) {K : Matrix n n ℝ} (hK : K.PosDef) :
    (symmScale d K).PosDef := by
  have hu : IsUnit (diagonal (fun i => (√(d i))⁻¹) : Matrix n n ℝ) := by
    rw [isUnit_diagonal, Pi.isUnit_iff]
    exact fun i => (inv_pos.mpr (Real.sqrt_pos.mpr (hd i))).ne'.isUnit
  have := hK.conjTranspose_mul_mul_same (mulVec_injective_of_isUnit hu)
  simpa [symmScale, diagonal_conjTranspose] using this

/-- A matrix `B` with `T B T⁻¹ = H`, `T` invertible and `H` symmetric positive definite, has only
real positive eigenvalues: its characteristic polynomial is a product of `X - e i` with
`e i > 0`. -/
theorem charpoly_of_similar {B H T : Matrix n n ℝ} (hT : IsUnit T) (hH : H.PosDef)
    (h : T * B * T⁻¹ = H) :
    ∃ e : n → ℝ, (∀ i, 0 < e i) ∧ B.charpoly = ∏ i, (X - C (e i)) := by
  refine ⟨hH.1.eigenvalues, hH.eigenvalues_pos, ?_⟩
  have h1 : H.charpoly = B.charpoly := by
    obtain ⟨U, rfl⟩ := hT
    rw [← h, charpoly_units_conj]
  rw [← h1, hH.1.charpoly_eq]
  simp

/-- Bounds on the generalized eigenvalues give a bound in the Loewner order: if `K` is symmetric,
`D = diagonal d` is positive and every `μ` with `K v = μ D v`, `v ≠ 0`, satisfies `a ≤ μ`, then
`K - a D` is positive semidefinite. -/
theorem loewner_of_eigenvalues {d : n → ℝ} (hd : ∀ i, 0 < d i) {K : Matrix n n ℝ}
    (hK : K.IsHermitian) {a : ℝ}
    (h : ∀ (μ : ℝ) (v : n → ℝ), v ≠ 0 → K *ᵥ v = μ • (diagonal d *ᵥ v) → a ≤ μ) :
    (K - a • diagonal d).PosSemidef := by
  have hs : ∀ i, 0 < √(d i) := fun i => Real.sqrt_pos.mpr (hd i)
  have hsq : ∀ i, √(d i) * √(d i) = d i := fun i => Real.mul_self_sqrt (hd i).le
  set L := K - a • diagonal d with hL
  have hLh : L.IsHermitian := hK.sub (by
    ext i j
    by_cases hij : i = j
    · simp [hij]
    · simp [hij, Ne.symm hij])
  have hH := symmScale_isHermitian d hLh
  have hback : L = (diagonal fun i => √(d i))ᴴ * symmScale d L * diagonal fun i => √(d i) := by
    ext i j
    have hi := (hs i).ne'
    have hj := (hs j).ne'
    rw [diagonal_conjTranspose, mul_diagonal, diagonal_mul, symmScale_apply]
    simp only [star_trivial]
    field_simp
  rw [hback]
  refine PosSemidef.conjTranspose_mul_mul_same (hH.posSemidef_iff_eigenvalues_nonneg.mpr ?_) _
  intro k
  set u : n → ℝ := ⇑(hH.eigenvectorBasis k) with hu
  have hune : u ≠ 0 := by
    intro h0
    have : hH.eigenvectorBasis k = 0 := by
      ext i; exact congrFun h0 i
    exact hH.eigenvectorBasis.orthonormal.ne_zero k this
  have he : symmScale d L *ᵥ u = hH.eigenvalues k • u := hH.mulVec_eigenvectorBasis k
  set v : n → ℝ := fun i => (√(d i))⁻¹ * u i with hv
  have hvne : v ≠ 0 := by
    intro h0
    apply hune
    ext i
    have := congrFun h0 i
    simpa [hv, (hs i).ne'] using this
  have hLv : ∀ i, (L *ᵥ v) i = hH.eigenvalues k * (d i * v i) := by
    intro i
    have hi := congrFun he i
    have : (symmScale d L *ᵥ u) i = (√(d i))⁻¹ * (L *ᵥ v) i := by
      simp only [mulVec, dotProduct, symmScale_apply, hv, Finset.mul_sum]
      exact Finset.sum_congr rfl fun j _ => by ring
    rw [this, Pi.smul_apply, smul_eq_mul] at hi
    have h3 := (hs i).ne'
    have h4 : (L *ᵥ v) i = √(d i) * (hH.eigenvalues k * u i) := by
      rw [← hi]; field_simp
    rw [h4]
    simp only [hv]
    nth_rewrite 2 [← hsq i]
    field_simp
  have hKv : K *ᵥ v = (a + hH.eigenvalues k) • (diagonal d *ᵥ v) := by
    ext i
    have := hLv i
    simp only [hL, sub_mulVec, smul_mulVec, Pi.sub_apply, Pi.smul_apply, smul_eq_mul,
      mulVec_diagonal] at this
    simp only [Pi.smul_apply, smul_eq_mul, mulVec_diagonal]
    linarith
  have := h _ v hvne hKv
  simpa using this

end JustRelax.SymmScale
