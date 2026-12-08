module

public import Mathlib.LinearAlgebra.Matrix.Gershgorin
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.NormNum
public import Mathlib.Tactic.Ring
public import JustRelax.Grid

@[expose] public section

/-!
Gershgorin bounds of the DYREL preconditioned momentum operator
(`src/DYREL/Gershgorin.jl`, `Gershgorin_VS.jl`), in exact arithmetic.

DYREL damps `D⁻¹ A` with the diagonal `D` and the eigenvalue estimate
`λ = (|a_kk| + Σ_{j ≠ k} |a_kj|) / D_k` of every row `k`. `eigenvalue_norm_le_row_sum` is the
Gershgorin statement it relies on. The rest models one normal-stress row on a nonuniform axis,
the term `∂x (η ∂x v)` of the `Vx` momentum equation: `dxi` takes face velocities to cells,
the cell viscosity multiplies, `dxa` takes the cell stresses back to the face.
-/
namespace JustRelax.Gershgorin

open JustRelax.Grid

/-- Every eigenvalue of a square matrix is bounded in norm by the absolute row sum of some row.
Applied to `D⁻¹ A`, that row sum is the DYREL estimate `λ` of the row. -/
theorem eigenvalue_norm_le_row_sum {K n : Type*} [NormedField K] [Fintype n] [DecidableEq n]
    (A : Matrix n n K) {μ : K} (hμ : Module.End.HasEigenvalue (Matrix.toLin' A) μ) :
    ∃ k, ‖μ‖ ≤ ‖A k k‖ + ∑ j ∈ Finset.univ.erase k, ‖A k j‖ := by
  obtain ⟨k, hk⟩ := eigenvalue_mem_ball hμ
  refine ⟨k, ?_⟩
  rw [Metric.mem_closedBall, dist_eq_norm] at hk
  calc ‖μ‖ = ‖(μ - A k k) + A k k‖ := by rw [sub_add_cancel]
    _ ≤ ‖μ - A k k‖ + ‖A k k‖ := norm_add_le _ _
    _ ≤ _ := by linarith

variable {K : Type*} [Field K]

/-- Coefficient of the eastern face velocity in the row of interior face `j + 1`:
`η (j + 1) / (cdist j · width (j + 1))`. -/
def cE (x η : ℕ → K) (j : ℕ) : K := η (j + 1) / (cdist x j * width x (j + 1))

/-- Coefficient of the western face velocity in the row of interior face `j + 1`:
`η j / (cdist j · width j)`. -/
def cW (x η : ℕ → K) (j : ℕ) : K := η j / (cdist x j * width x j)

/-- The production diagonal of the row: `Dx` in `_Gershgorin_Stokes2D_SchurComplement!` and
`_Gershgorin_Stokes3D_SchurComplement!` sums each neighbor coefficient with its own spacing. -/
def dRow (x η : ℕ → K) (j : ℕ) : K := cE x η j + cW x η j

/-- A diagonal built with the row spacing for both neighbors, `(η_W + η_E) / cdist²`. -/
def dRowSpacing (x η : ℕ → K) (j : ℕ) : K := (η j + η (j + 1)) / (cdist x j * cdist x j)

section Ordered

variable [LinearOrder K] [IsStrictOrderedRing K] {x : ℕ → K} {n : ℕ}

/-- The assembled row: `dxa` of `η · dxi v` at interior face `j + 1` is the three-point stencil
with off-diagonal coefficients `cE`, `cW` and diagonal `-(cE + cW)`. -/
theorem assembled_row (hx : StrictNodes x n) (η v : ℕ → K) {j : ℕ} (hj : j + 1 < n) :
    dxa x (fun k => η k * dxi x v k) j =
      cE x η j * v (j + 2) + cW x η j * v j - dRow x η j * v (j + 1) := by
  have h0 := (width_pos hx (i := j) (by omega)).ne'
  have h1 := (width_pos hx (i := j + 1) hj).ne'
  have hc := (cdist_pos hx hj).ne'
  simp only [dxa, dxi, dRow, cE, cW]
  field_simp
  ring

/-- With nonnegative viscosities the row's absolute sum is `2 D`, so the scaled estimate
`λ = (|a_jj| + |cE| + |cW|) / D` is exactly 2 whenever `D` is the true diagonal. -/
theorem row_abs_sum (hx : StrictNodes x n) (η : ℕ → K) (hη : ∀ k, 0 ≤ η k) {j : ℕ}
    (hj : j + 1 < n) :
    |(-dRow x η j)| + |cE x η j| + |cW x η j| = 2 * dRow x η j := by
  have h0 := width_pos hx (i := j) (by omega)
  have h1 := width_pos hx (i := j + 1) hj
  have hc := cdist_pos hx hj
  have hE : 0 ≤ cE x η j := div_nonneg (hη _) (mul_pos hc h1).le
  have hW : 0 ≤ cW x η j := div_nonneg (hη _) (mul_pos hc h0).le
  have hD : 0 ≤ dRow x η j := add_nonneg hE hW
  rw [abs_neg, abs_of_nonneg hD, abs_of_nonneg hE, abs_of_nonneg hW]
  unfold dRow
  ring

end Ordered

/-- On the nodes `0, 1, 3` with unit viscosity, the row-spacing diagonal is `8/9` while the
assembled row has diagonal `1` and absolute sum `2`, so `D⁻¹ A` scaled by the row-spacing
diagonal has row sum `9/4`, above the estimate `2`: that estimate is not an upper bound. -/
theorem row_spacing_underestimates :
    let x : ℕ → ℚ := fun k => if k = 0 then 0 else if k = 1 then 1 else 3
    let η : ℕ → ℚ := fun _ => 1
    dRow x η 0 = 1 ∧ dRowSpacing x η 0 = 8 / 9 ∧ 2 * dRow x η 0 / dRowSpacing x η 0 = 9 / 4 := by
  intro x η
  simp only [dRow, dRowSpacing, cE, cW, cdist, center, width, x, η]
  norm_num

end JustRelax.Gershgorin
