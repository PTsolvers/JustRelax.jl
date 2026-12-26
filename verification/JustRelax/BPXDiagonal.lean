module

public import JustRelax.BPXBound
public import JustRelax.BPXTransfers

@[expose] public section

/-!
# Coarse diagonals of the BPX preconditioner

`bpx_diagonal!` stores the inverse of a positive diagonal `c` on every coarse level and 0 in rows without a
correction. `bpx_extra_diagonal!` computes the part `e ≥ 0` of the fine diagonal that the coefficients of the
levels miss, and every level restricts it with the weights of `P`, not with their squares.

* `energy_restrict_le`, `energy_extra_le`: the restricted `e` bounds the energy `Σ e v²` of every
  interpolated `v`, over any number of levels. The rows of `P` must be nonnegative with a sum of at most 1
  (`Substochastic`), which the interpolation tables satisfy on any grid (`coordFaces_substochastic`,
  `coordCells_substochastic` and the merged variants).
* `cut_energy_le`: `e` covers the energy of setting a velocity component to zero in rows without an unknown.
* `eigenvalue_le_of_dominated`: `λmax(M A) ≤ φ + Σ_ℓ κ ℓ` if `P_ℓᵀ S A P_ℓ ⪯ κ ℓ diag(c_ℓ)` on the rows with a
  correction.
* `dominated_of_support`, `dominated_of_rowSum`: what a comparison of diagonals or of row sums gives. The
  diagonals alone do not give `κ = 1` (`diagonal_not_sufficient`). `eigenvalue_le_of_diagonal` is the bound of
  `λmax` from the diagonals.
* `eigenvalue_le_of_le`, `eigenvalue_le_of_dropped`, `dropped_posDef`: dropping corrections does not raise
  `λmax(M A)` and keeps `M S⁻¹` positive definite.

Not proven: that the diagonals of the solver satisfy `(P_ℓᵀ S A P_ℓ)ᵢᵢ ≤ ρ ℓ c_ℓᵢ` with a moderate `ρ ℓ`. The
coefficients of a level are averages, and nothing here compares their energy with that of the fine grid.
-/

namespace JustRelax.BPXDiagonal

open Matrix Finset JustRelax.Jacobi JustRelax.BPX JustRelax.BPXBound

section Restriction

variable {n k p : Type*} [Fintype n] [Fintype k] [Fintype p]

/-- Nonnegative entries, and rows that add to at most 1. A row of a prolongation belongs to a fine unknown. -/
structure Substochastic (P : Matrix n k ℝ) : Prop where
  nonneg : ∀ i j, 0 ≤ P i j
  sum_le : ∀ i, ∑ j, P i j ≤ 1

omit [Fintype n] in
theorem Substochastic.mul {P : Matrix n k ℝ} {Q : Matrix k p ℝ} (hP : Substochastic P)
    (hQ : Substochastic Q) : Substochastic (P * Q) where
  nonneg i j := sum_nonneg fun a _ => mul_nonneg (hP.nonneg i a) (hQ.nonneg a j)
  sum_le i := by
    simp only [Matrix.mul_apply]
    rw [sum_comm]
    simp only [← mul_sum]
    exact (sum_le_sum fun a _ => mul_le_of_le_one_right (hP.nonneg i a) (hQ.sum_le a)).trans (hP.sum_le i)

omit [Fintype n] in
theorem Substochastic.one [DecidableEq k] : Substochastic (1 : Matrix k k ℝ) where
  nonneg i j := by rw [Matrix.one_apply]; split_ifs <;> norm_num
  sum_le i := by simp [Matrix.one_apply]

omit [Fintype n] in
/-- **Convexity.** `(Σ w x)² ≤ Σ w x²` for nonnegative weights with a sum of at most 1. -/
theorem sq_sum_le {w : k → ℝ} (hw : ∀ i, 0 ≤ w i) (h1 : ∑ i, w i ≤ 1) (x : k → ℝ) :
    (∑ i, w i * x i) ^ 2 ≤ ∑ i, w i * x i ^ 2 := by
  have hs : 0 ≤ ∑ i, w i * x i ^ 2 := sum_nonneg fun i _ => mul_nonneg (hw i) (sq_nonneg _)
  refine (sum_sq_le_sum_mul_sum_of_sq_le_mul _ (fun i _ => hw i)
    (fun i _ => mul_nonneg (hw i) (sq_nonneg (x i))) fun i _ => ?_).trans (mul_le_of_le_one_left hs h1)
  exact (by ring : (w i * x i) ^ 2 = w i * (w i * x i ^ 2)).le

/-- **One level.** The restricted diagonal bounds the energy of every interpolated velocity:
`Pᵀ diag(e) P ⪯ diag(Pᵀ e)`. -/
theorem energy_restrict_le {P : Matrix n k ℝ} (hP : Substochastic P) {e : n → ℝ} (he : ∀ i, 0 ≤ e i)
    (V : k → ℝ) : ∑ i, e i * (P *ᵥ V) i ^ 2 ≤ ∑ j, (Pᵀ *ᵥ e) j * V j ^ 2 := by
  calc _ ≤ ∑ i, e i * ∑ j, P i j * V j ^ 2 :=
        sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (sq_sum_le (hP.nonneg i) (hP.sum_le i) V) (he i)
    _ = _ := by
        simp only [mulVec, dotProduct, transpose_apply, mul_sum, sum_mul]
        rw [sum_comm]
        exact sum_congr rfl fun j _ => sum_congr rfl fun i _ => by ring

/-- `energy_restrict_le` for the shape of one coarse unknown, a column of `P`. -/
theorem shape_energy_le {P : Matrix n k ℝ} (hP : Substochastic P) {e : n → ℝ} (he : ∀ i, 0 ≤ e i) (j : k) :
    ∑ i, e i * P i j ^ 2 ≤ ∑ i, P i j * e i := by
  classical
  simpa [mulVec, dotProduct, Pi.single_apply, ite_pow] using energy_restrict_le hP he (Pi.single j 1)

end Restriction

section Levels

variable {κ : ℕ → Type*} [∀ l, Fintype (κ l)] [DecidableEq (κ 0)]

/-- Interpolation from level `l` to the fine grid, level 0. `P l` interpolates from level `l + 1` to `l`. -/
def toFine (P : ∀ l, Matrix (κ l) (κ (l + 1)) ℝ) : ∀ l, Matrix (κ 0) (κ l) ℝ
  | 0 => 1
  | l + 1 => toFine P l * P l

/-- `D_extra` of `bpx_diagonal!`: the fine diagonal `e`, restricted level by level. -/
def extra (P : ∀ l, Matrix (κ l) (κ (l + 1)) ℝ) (e : κ 0 → ℝ) : ∀ l, κ l → ℝ
  | 0 => e
  | l + 1 => (P l)ᵀ *ᵥ extra P e l

theorem toFine_substochastic {P : ∀ l, Matrix (κ l) (κ (l + 1)) ℝ} (hP : ∀ l, Substochastic (P l)) :
    ∀ l, Substochastic (toFine P l)
  | 0 => Substochastic.one
  | l + 1 => (toFine_substochastic hP l).mul (hP l)

/-- Restricting level by level is restricting once with the composed interpolation. -/
theorem extra_eq (P : ∀ l, Matrix (κ l) (κ (l + 1)) ℝ) (e : κ 0 → ℝ) :
    ∀ l, extra P e l = (toFine P l)ᵀ *ᵥ e
  | 0 => by simp [extra, toFine]
  | l + 1 => by rw [extra, extra_eq P e l, mulVec_mulVec, toFine, transpose_mul]

/-- **Any number of levels.** `D_extra` of level `l` bounds the energy `Σ e v²` of every velocity interpolated
from that level to the fine grid. -/
theorem energy_extra_le {P : ∀ l, Matrix (κ l) (κ (l + 1)) ℝ} (hP : ∀ l, Substochastic (P l)) {e : κ 0 → ℝ}
    (he : ∀ i, 0 ≤ e i) (l : ℕ) (V : κ l → ℝ) :
    ∑ i, e i * (toFine P l *ᵥ V) i ^ 2 ≤ ∑ j, extra P e l j * V j ^ 2 := by
  rw [extra_eq]
  exact energy_restrict_le (toFine_substochastic hP l) he V

/-- `energy_extra_le` for the shape of one unknown of level `l`. -/
theorem shape_energy_extra_le {P : ∀ l, Matrix (κ l) (κ (l + 1)) ℝ} (hP : ∀ l, Substochastic (P l))
    {e : κ 0 → ℝ} (he : ∀ i, 0 ≤ e i) (l : ℕ) (j : κ l) :
    ∑ i, e i * toFine P l i j ^ 2 ≤ extra P e l j := by
  rw [extra_eq]
  exact shape_energy_le (toFine_substochastic hP l) he j

end Levels

/-- **Squared weights are not a bound over two levels.** Faces on a uniform grid with 8, 4 and 2 cells, and
`e = 1` at the third fine face. Restricting twice with squared weights gives 5/16, the energy of the shape of
the coarsest face is 9/16, and restricting with the weights themselves gives 3/4. -/
theorem squared_weights_underestimate :
    let P₁ : Matrix (Fin 7) (Fin 3) ℚ := BPXTransfers.Pface 3
    let P₂ : Matrix (Fin 3) (Fin 1) ℚ := BPXTransfers.Pface 1
    ∑ j, P₂ j 0 ^ 2 * P₁ 2 j ^ 2 = 5 / 16 ∧ (P₁ * P₂) 2 0 ^ 2 = 9 / 16 ∧ ∑ j, P₂ j 0 * P₁ 2 j = 3 / 4 := by
  decide +kernel

section Cut

variable {n E : Type*} [Fintype n] [DecidableEq n] [Fintype E]

/-- The links to rows without an unknown, `link` in `bpx_extra_diagonal!`: link `a` with the stiffness `k a`
joins the rows `s a` and `t a`. -/
def linkDiag (s t : E → n) (k : E → ℝ) (act : n → Prop) [DecidablePred act] (i : n) : ℝ :=
  ∑ a, k a * ((if s a = i ∧ act (s a) ∧ ¬ act (t a) then 1 else 0) +
    if t a = i ∧ act (t a) ∧ ¬ act (s a) then 1 else 0)

omit [Fintype n] in
theorem linkDiag_nonneg (s t : E → n) {k : E → ℝ} (hk : ∀ a, 0 ≤ k a) (act : n → Prop) [DecidablePred act]
    (i : n) : 0 ≤ linkDiag s t k act i :=
  sum_nonneg fun a _ => mul_nonneg (hk a) (by split_ifs <;> norm_num)

/-- **Cutting off a velocity component.** Setting `w` to zero in the rows without an unknown adds at most
`Σ linkDiag w²` to the energy of the links. This is for one component: see `two_component_cut`. -/
theorem cut_energy_le (s t : E → n) {k : E → ℝ} (hk : ∀ a, 0 ≤ k a) (act : n → Prop) [DecidablePred act]
    (w : n → ℝ) :
    ∑ a, k a * ((if act (s a) then w (s a) else 0) - if act (t a) then w (t a) else 0) ^ 2 ≤
      ∑ a, k a * (w (s a) - w (t a)) ^ 2 + ∑ i, linkDiag s t k act i * w i ^ 2 := by
  have h : ∑ i, linkDiag s t k act i * w i ^ 2 =
      ∑ a, k a * ((if act (s a) ∧ ¬ act (t a) then w (s a) ^ 2 else 0) +
        if act (t a) ∧ ¬ act (s a) then w (t a) ^ 2 else 0) := by
    simp only [linkDiag, sum_mul]
    rw [sum_comm]
    refine sum_congr rfl fun a _ => ?_
    simp only [mul_assoc, ← mul_sum, add_mul, sum_add_distrib, ite_mul, one_mul, zero_mul, ite_and,
      sum_ite_eq, mem_univ, ite_true]
  rw [h, ← sum_add_distrib]
  refine sum_le_sum fun a _ => ?_
  rw [← mul_add]
  refine mul_le_mul_of_nonneg_left ?_ (hk a)
  by_cases h1 : act (s a) <;> by_cases h2 : act (t a) <;> simp [h1, h2] <;> positivity

/-- **Galerkin diagonal of a cut shape.** On level `l`, the energy of a coarse unknown's shape, set to zero in
rows without an unknown, is at most that of the uncut shape plus `D_extra`. -/
theorem cut_shape_energy_le {κ : ℕ → Type*} [∀ l, Fintype (κ l)] [DecidableEq (κ 0)]
    {P : ∀ l, Matrix (κ l) (κ (l + 1)) ℝ} (hP : ∀ l, Substochastic (P l)) (s t : E → κ 0) {k : E → ℝ}
    (hk : ∀ a, 0 ≤ k a) (act : κ 0 → Prop) [DecidablePred act] (l : ℕ) (j : κ l) :
    ∑ a, k a * ((if act (s a) then toFine P l (s a) j else 0) -
        if act (t a) then toFine P l (t a) j else 0) ^ 2 ≤
      ∑ a, k a * (toFine P l (s a) j - toFine P l (t a) j) ^ 2 + extra P (linkDiag s t k act) l j :=
  (cut_energy_le s t hk act fun i => toFine P l i j).trans <|
    add_le_add_right (shape_energy_extra_le hP (linkDiag_nonneg s t hk act) l j) _

/-- The bound of `cut_energy_le` fails for a shear strain that adds the jump `a - b` of one component, `b` in a
row without an unknown, to the jump `r` of the other. Only the diagonal is covered, since the shape of a
coarse unknown has one component. -/
theorem two_component_cut : ∃ a b r : ℝ, (a - b + r) ^ 2 + a ^ 2 < (a + r) ^ 2 :=
  ⟨0, 1, 1, by norm_num⟩

end Cut

section Dominance

variable {n k : Type*} [Fintype n] [Fintype k]

/-- `Pᵀ K P ⪯ κ diag(c)` on the coarse velocities that vanish in the rows without a correction. -/
def Dominated (K : Matrix n n ℝ) (P : Matrix n k ℝ) (act : k → Prop) (c : k → ℝ) (κ : ℝ) : Prop :=
  ∀ u : k → ℝ, (∀ i, ¬ act i → u i = 0) → (P *ᵥ u) ⬝ᵥ (K *ᵥ (P *ᵥ u)) ≤ κ * ∑ i, c i * u i ^ 2

/-- The stored inverse diagonal `d` of a level: 0 in a row without a correction. -/
noncomputable def inverseOn (act : k → Prop) [DecidablePred act] (c : k → ℝ) (i : k) : ℝ :=
  if act i then (c i)⁻¹ else 0

omit [Fintype k] in
theorem inverseOn_nonneg {act : k → Prop} [DecidablePred act] {c : k → ℝ} (hc : ∀ i, act i → 0 < c i)
    (i : k) : 0 ≤ inverseOn act c i := by
  unfold inverseOn
  split_ifs with h
  · exact (inv_pos.mpr (hc i h)).le
  · exact le_rfl

theorem Dominated.level [DecidableEq k] {K : Matrix n n ℝ} {P : Matrix n k ℝ} {act : k → Prop}
    [DecidablePred act] {c : k → ℝ} {κ : ℝ} (h : Dominated K P act c κ) (hκ : 0 ≤ κ)
    (hc : ∀ i, act i → 0 < c i) (u : k → ℝ) :
    ((P * diagonal fun i => √(inverseOn act c i)) *ᵥ u) ⬝ᵥ
      (K *ᵥ ((P * diagonal fun i => √(inverseOn act c i)) *ᵥ u)) ≤ κ * (u ⬝ᵥ u) := by
  rw [← mulVec_mulVec]
  refine (h _ fun i hi => by simp [mulVec_diagonal, inverseOn, hi]).trans
    (mul_le_mul_of_nonneg_left (sum_le_sum fun i _ => ?_) hκ)
  rw [mulVec_diagonal, mul_pow, Real.sq_sqrt (inverseOn_nonneg hc i), inverseOn]
  split_ifs with hi
  · rw [← mul_assoc, mul_inv_cancel₀ (hc i hi).ne', one_mul, pow_two]
  · simpa using mul_self_nonneg (u i)

/-- **From diagonals to the operator.** `K` is a sum of squares, each of which touches at most `m` unknowns of
the level. If `(Pᵀ K P)ᵢᵢ ≤ ρ cᵢ` in the rows with a correction, then `κ = m ρ`. -/
theorem dominated_of_support {E : Type*} [Fintype E] {c : E → ℝ} (hc : ∀ e, 0 ≤ c e) (v : E → n → ℝ)
    (P : Matrix n k ℝ) {act : k → Prop} {C : k → ℝ} {m : ℕ} {ρ : ℝ}
    (hm : ∀ e, (univ.filter fun i => (v e ᵥ* P) i ≠ 0).card ≤ m)
    (hρ : ∀ i, act i → galerkinDiag c v P i ≤ ρ * C i) : Dominated (sumOfSquares c v) P act C (m * ρ) := by
  intro u hu
  rw [quad_level, mul_assoc]
  refine (support_bound c _ m hc hm u).trans (mul_le_mul_of_nonneg_left ?_ m.cast_nonneg)
  rw [mul_sum]
  refine sum_le_sum fun i _ => ?_
  rw [diag_sumOfSquares, ← mul_assoc]
  by_cases hi : act i
  · exact mul_le_mul_of_nonneg_right (hρ i hi) (sq_nonneg _)
  · simp [hu i hi]

/-- **From row sums to the operator**, after Gershgorin. If the absolute row sums of `Pᵀ K P` over the rows with
a correction are at most `κ c`, the level is dominated with that `κ`. -/
theorem dominated_of_rowSum {K : Matrix n n ℝ} (hK : K.IsHermitian) (P : Matrix n k ℝ) {act : k → Prop}
    [DecidablePred act] {c : k → ℝ} {κ : ℝ}
    (h : ∀ i, act i → ∑ j, (if act j then |(Pᵀ * K * P) i j| else 0) ≤ κ * c i) :
    Dominated K P act c κ := by
  intro u hu
  set Q := Pᵀ * K * P with hQ
  have hKs : ∀ i j, K j i = K i j := fun i j => by simpa using hK.apply i j
  have hs : ∀ i j, Q j i = Q i j := by
    have : Qᵀ = Q := by
      rw [hQ, transpose_mul, transpose_mul, transpose_transpose, Matrix.mul_assoc,
        show Kᵀ = K from Matrix.ext fun i j => hKs i j]
    exact fun i j => congrFun (congrFun this i) j
  have e : (P *ᵥ u) ⬝ᵥ (K *ᵥ (P *ᵥ u)) = ∑ i, ∑ j, Q i j * (u i * u j) := by
    have : (P *ᵥ u) ⬝ᵥ (K *ᵥ (P *ᵥ u)) = u ⬝ᵥ (Q *ᵥ u) := by
      rw [hQ, ← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec u, vecMul_transpose]
    rw [this]
    simp only [dotProduct, mulVec, mul_sum]
    exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring
  set q : k → k → ℝ := fun i j => if act j then |Q i j| else 0
  have h1 : ∀ i j, Q i j * (u i * u j) ≤ (q i j * u i ^ 2 + q j i * u j ^ 2) / 2 := by
    intro i j
    by_cases hi : act i
    · by_cases hj : act j
      · simp only [q, hi, hj, ite_true, hs i j]
        have a1 : Q i j * (u i * u j) ≤ |Q i j| * |u i * u j| := by rw [← abs_mul]; exact le_abs_self _
        have a2 : |u i * u j| ≤ (u i ^ 2 + u j ^ 2) / 2 := by
          rw [abs_mul]
          nlinarith [sq_nonneg (|u i| - |u j|), sq_abs (u i), sq_abs (u j)]
        nlinarith [mul_le_mul_of_nonneg_left a2 (abs_nonneg (Q i j))]
      · simp [q, hj, hu j hj]
    · simp [q, hi, hu i hi]
  have h2 : ∑ i, ∑ j, (q i j * u i ^ 2 + q j i * u j ^ 2) / 2 = ∑ i, (∑ j, q i j) * u i ^ 2 := by
    have : ∑ i, ∑ j, q j i * u j ^ 2 = ∑ i, ∑ j, q i j * u i ^ 2 := sum_comm
    simp only [← sum_div, sum_add_distrib, this, sum_mul]
    ring
  rw [e, mul_sum]
  refine (sum_le_sum fun i _ => sum_le_sum fun j _ => h1 i j).trans (h2.trans_le (sum_le_sum fun i _ => ?_))
  rw [← mul_assoc]
  by_cases hi : act i
  · exact mul_le_mul_of_nonneg_right (h i hi) (sq_nonneg _)
  · simp [hu i hi]

/-- **The diagonals alone do not give `κ = 1`.** For the square `(x₁ + x₂)²`, `c = diag(K)` needs `κ = 2`, the
number of unknowns in the square, so the factor `m` of `dominated_of_support` is sharp here. -/
theorem diagonal_not_sufficient {κ : ℝ}
    (h : Dominated (sumOfSquares (fun _ : Unit => 1) fun _ => ![1, 1]) (1 : Matrix (Fin 2) (Fin 2) ℝ)
      (fun _ => True) (sumOfSquares (fun _ : Unit => 1) fun _ => ![1, 1]).diag κ) : 2 ≤ κ := by
  have := h ![1, 1] (by simp)
  rw [one_mulVec, quad_sumOfSquares] at this
  simp [Fin.sum_univ_two, diag_sumOfSquares, dotProduct] at this
  linarith

end Dominance

section Spectrum

variable {n L : Type*} [Fintype n] [DecidableEq n] [Fintype L]
  {κ : L → Type*} [∀ l, Fintype (κ l)] [∀ l, DecidableEq (κ l)]

/-- **Bound of `λmax`.** `M = (diag(d)⁻¹ + Σ_ℓ P_ℓ C_ℓ P_ℓᵀ) S`, where `C_ℓ` holds `1 / c_ℓ` in the rows `act ℓ` and 0
in the others. If `S A ⪯ φ diag(d)` and every coarse level is dominated with `μ ℓ`, then
`λmax(M A) ≤ φ + Σ_ℓ μ ℓ`. For the diagonal of the solver, `Operator.form_le` has `φ = 4`. -/
theorem eigenvalue_le_of_dominated {S A : Matrix n n ℝ} (hK : (S * A).PosSemidef) {d : n → ℝ}
    (hd : ∀ i, 0 < d i) {φ : ℝ} (hφ : 0 ≤ φ) (hfine : Dominated (S * A) 1 (fun _ => True) d φ)
    (P : ∀ l, Matrix n (κ l) ℝ) (act : ∀ l, κ l → Prop) [∀ l, DecidablePred (act l)] {c : ∀ l, κ l → ℝ}
    (hc : ∀ l i, act l i → 0 < c l i) {μ : L → ℝ} (hμ : ∀ l, 0 ≤ μ l)
    (h : ∀ l, Dominated (S * A) (P l) (act l) (c l) (μ l)) {t : ℝ} {x : n → ℝ} (hx : x ≠ 0)
    (he : (((diagonal (fun i => (d i)⁻¹) + multilevel P fun l => inverseOn (act l) (c l)) * S) * A) *ᵥ x =
      t • x) : t ≤ φ + ∑ l, μ l := by
  set G : Matrix n n ℝ := diagonal fun i => √((d i)⁻¹) with hG
  have hF : diagonal (fun i => (d i)⁻¹) = Gᵀ * G := by
    rw [hG, diagonal_transpose, diagonal_mul_diagonal]
    congr 1
    funext i
    exact (Real.mul_self_sqrt (inv_pos.mpr (hd i)).le).symm
  rw [hF] at he
  refine eigenvalue_le_additive hK P (fun l => inverseOn_nonneg (hc l)) hφ (fun z => ?_) hμ
    (fun l => (h l).level (hμ l) (hc l)) hx he
  simpa [inverseOn, hG] using hfine.level hφ (fun i _ => hd i) z

/-- **Bound of `λmax` from the diagonals.** `S A` is a sum of squares, each of which touches at most `m ℓ` unknowns
of level `ℓ`. If the Galerkin diagonal is at most `ρ ℓ c_ℓ` in the rows with a correction, then
`λmax(M A) ≤ φ + Σ_ℓ m ℓ ρ ℓ`. Nothing is required in the other rows. -/
theorem eigenvalue_le_of_diagonal {E : Type*} [Fintype E] {S A : Matrix n n ℝ} {a : E → ℝ} {v : E → n → ℝ}
    (ha : ∀ e, 0 ≤ a e) (hK : S * A = sumOfSquares a v) {d : n → ℝ} (hd : ∀ i, 0 < d i) {φ : ℝ} (hφ : 0 ≤ φ)
    (hfine : Dominated (S * A) 1 (fun _ => True) d φ) (P : ∀ l, Matrix n (κ l) ℝ) (act : ∀ l, κ l → Prop)
    [∀ l, DecidablePred (act l)] {c : ∀ l, κ l → ℝ} (hc : ∀ l i, act l i → 0 < c l i) {m : L → ℕ} {ρ : L → ℝ}
    (hρ0 : ∀ l, 0 ≤ ρ l) (hm : ∀ l e, (univ.filter fun i => (v e ᵥ* P l) i ≠ 0).card ≤ m l)
    (hρ : ∀ l i, act l i → galerkinDiag a v (P l) i ≤ ρ l * c l i) {t : ℝ} {x : n → ℝ} (hx : x ≠ 0)
    (he : (((diagonal (fun i => (d i)⁻¹) + multilevel P fun l => inverseOn (act l) (c l)) * S) * A) *ᵥ x =
      t • x) : t ≤ φ + ∑ l, m l * ρ l :=
  eigenvalue_le_of_dominated (hK ▸ sumOfSquares_posSemidef ha v) hd hφ hfine P act hc
    (fun l => mul_nonneg (m l).cast_nonneg (hρ0 l))
    (fun l => hK ▸ dominated_of_support ha v (P l) (hm l) (hρ l)) hx he

/-! ### Rows without a correction -/

omit [Fintype n] [DecidableEq n] in
/-- Smaller inverse diagonals give a smaller operator in the order of symmetric matrices. -/
theorem multilevel_mono (P : ∀ l, Matrix n (κ l) ℝ) {b b' : ∀ l, κ l → ℝ} (h : ∀ l i, b l i ≤ b' l i) :
    (multilevel P b' - multilevel P b).PosSemidef := by
  have : multilevel P b' - multilevel P b =
      ∑ l, P l * diagonal (fun i => b' l i - b l i) * (P l)ᵀ := by
    simp only [multilevel, ← sum_sub_distrib, ← Matrix.sub_mul, ← Matrix.mul_sub, diagonal_sub]
  rw [this]
  refine posSemidef_sum _ fun l _ => ?_
  simpa [conjTranspose_eq_transpose_of_trivial] using
    (PosSemidef.diagonal fun i => sub_nonneg.mpr (h l i)).mul_mul_conjTranspose_same (P l)

omit [Fintype n] [DecidableEq n] in
/-- Rows without a correction keep `M S⁻¹` symmetric positive definite: the fine level `F` has no such rows.
`n` holds the rows with an unknown. -/
theorem dropped_posDef {F : Matrix n n ℝ} (hF : F.PosDef) (P : ∀ l, Matrix n (κ l) ℝ)
    (act : ∀ l, κ l → Prop) [∀ l, DecidablePred (act l)] {c : ∀ l, κ l → ℝ}
    (hc : ∀ l i, act l i → 0 < c l i) : (F + multilevel P fun l => inverseOn (act l) (c l)).PosDef := by
  refine hF.add_posSemidef ?_
  simpa [multilevel] using multilevel_mono P (b := fun _ _ => 0) fun l => inverseOn_nonneg (hc l)

open scoped MatrixOrder in
/-- **`λmax(N K)` is monotone in `N`.** If `N ⪯ N'` and no eigenvalue of `N' K` exceeds `t`, none of `N K` does. -/
theorem eigenvalue_le_of_le {K N N' : Matrix n n ℝ} (hK : K.PosSemidef) (hN' : N'.IsHermitian)
    (hle : (N' - N).PosSemidef) {t : ℝ} (ht : 0 ≤ t)
    (h : ∀ (μ : ℝ) (x : n → ℝ), x ≠ 0 → (N' * K) *ᵥ x = μ • x → μ ≤ t)
    {μ : ℝ} {x : n → ℝ} (hx : x ≠ 0) (he : (N * K) *ᵥ x = μ • x) : μ ≤ t := by
  obtain ⟨C, hC⟩ := CStarAlgebra.nonneg_iff_eq_star_mul_self.mp hK.nonneg
  rw [star_eq_conjTranspose, conjTranspose_eq_transpose_of_trivial] at hC
  -- `C N' Cᵀ` has the nonzero eigenvalues of `N' K`
  have hH : (-(C * N' * Cᵀ)).IsHermitian := by
    have := isHermitian_mul_mul_conjTranspose C hN'
    rw [conjTranspose_eq_transpose_of_trivial] at this
    exact this.neg
  have hL := SymmScale.loewner_of_eigenvalues (d := fun _ => 1) (fun _ => one_pos) hH (a := -t) (by
    intro ν y hy hν
    have h1 : (C * N' * Cᵀ) *ᵥ y = (-ν) • y := by
      have := congrArg Neg.neg hν
      simpa [neg_mulVec] using this
    by_cases h0 : ν = 0
    · rw [h0]; linarith
    · have h2 : C *ᵥ ((N' * Cᵀ) *ᵥ y) = (-ν) • y := by rw [mulVec_mulVec, ← Matrix.mul_assoc, h1]
      have h3 : (N' * Cᵀ) *ᵥ y ≠ 0 := by
        intro h3
        rw [h3, mulVec_zero] at h2
        exact (smul_ne_zero (neg_ne_zero.mpr h0) hy) h2.symm
      have := h (-ν) _ h3 (by
        rw [hC, ← mulVec_mulVec, ← mulVec_mulVec, h2, mulVec_smul, mulVec_smul, mulVec_mulVec])
      linarith)
  refine eigenvalue_le hK ht (fun x => ?_) hx he
  have h1 := hle.dotProduct_mulVec_nonneg (K *ᵥ x)
  have h2 := hL.dotProduct_mulVec_nonneg (C *ᵥ x)
  have e1 : K *ᵥ x = Cᵀ *ᵥ (C *ᵥ x) := by rw [mulVec_mulVec, ← hC]
  have e2 : (C *ᵥ x) ⬝ᵥ ((C * N' * Cᵀ) *ᵥ (C *ᵥ x)) = (K *ᵥ x) ⬝ᵥ (N' *ᵥ (K *ᵥ x)) := by
    rw [← mulVec_mulVec, ← e1, ← mulVec_mulVec, dotProduct_mulVec, ← mulVec_transpose, ← e1]
  have e3 : (C *ᵥ x) ⬝ᵥ (C *ᵥ x) = x ⬝ᵥ (K *ᵥ x) := by
    rw [e1, dotProduct_mulVec x, vecMul_transpose]
  simp only [star_trivial, sub_mulVec, dotProduct_sub] at h1
  simp only [star_trivial, sub_mulVec, dotProduct_sub, neg_mulVec, dotProduct_neg, neg_smul, smul_mulVec,
    dotProduct_smul, smul_eq_mul, diagonal_one, one_mulVec, e2, e3] at h2
  linarith

/-- **Dropping corrections does not raise `λmax(M A)`.** `act'` marks a subset of the rows `act`, for example
those that are not between two cells without rock. -/
theorem eigenvalue_le_of_dropped {F S A : Matrix n n ℝ} (hK : (S * A).PosSemidef) (hF : F.PosDef)
    (P : ∀ l, Matrix n (κ l) ℝ) (act act' : ∀ l, κ l → Prop) [∀ l, DecidablePred (act l)]
    [∀ l, DecidablePred (act' l)] (hsub : ∀ l i, act' l i → act l i) {c : ∀ l, κ l → ℝ}
    (hc : ∀ l i, act l i → 0 < c l i) {t : ℝ} (ht : 0 ≤ t)
    (h : ∀ (μ : ℝ) (x : n → ℝ), x ≠ 0 →
      (((F + multilevel P fun l => inverseOn (act l) (c l)) * S) * A) *ᵥ x = μ • x → μ ≤ t)
    {μ : ℝ} {x : n → ℝ} (hx : x ≠ 0)
    (he : (((F + multilevel P fun l => inverseOn (act' l) (c l)) * S) * A) *ᵥ x = μ • x) : μ ≤ t := by
  simp only [Matrix.mul_assoc _ S A] at h he
  refine eigenvalue_le_of_le hK (dropped_posDef hF P act hc).1 ?_ ht h hx he
  rw [add_sub_add_left_eq_sub]
  refine multilevel_mono P fun l i => ?_
  by_cases h' : act' l i
  · simp [inverseOn, h', hsub l i h']
  · simpa [inverseOn, h'] using inverseOn_nonneg (hc l) i

end Spectrum

/-! ### The interpolation tables satisfy the hypothesis

`v` holds the coordinates of the fine vertices, as in `BPXTransfers.lean`. The ghost ratios lie in `[-1, 1]`: 1
for free slip and -1 for no slip. -/

section Tables

open BPXTransfers
open scoped Kronecker

/-- Weights in 2D are products of those along the axes. -/
theorem kronecker_substochastic {n k n' k' : Type*} [Fintype k] [Fintype k'] {P : Matrix n k ℝ}
    {Q : Matrix n' k' ℝ} (hP : Substochastic P) (hQ : Substochastic Q) : Substochastic (P ⊗ₖ Q) where
  nonneg i j := mul_nonneg (hP.nonneg _ _) (hQ.nonneg _ _)
  sum_le i := by
    simp only [kroneckerMap_apply, Fintype.sum_prod_type, ← mul_sum, ← sum_mul]
    exact (mul_le_of_le_one_left (sum_nonneg fun j _ => hQ.nonneg _ _) (hP.sum_le _)).trans (hQ.sum_le _)

theorem ofTable_substochastic {m n : ℕ} {t : ℤ → List (ℤ × ℝ)}
    (h : ∀ i : ℤ, 1 ≤ i → i ≤ m → (∀ p ∈ t i, p.1 ∈ Finset.Icc (1 : ℤ) n ∧ 0 ≤ p.2) ∧ rowSum (t i) ≤ 1) :
    Substochastic (ofTable t : Matrix (Fin m) (Fin n) ℝ) where
  nonneg i j := by
    refine List.sum_nonneg fun a ha => ?_
    obtain ⟨p, hp, rfl⟩ := List.mem_map.mp ha
    split_ifs
    · exact ((h _ (by omega) (by omega)).1 p hp).2
    · exact le_rfl
  sum_le i := by
    have h := h ((i : ℤ) + 1) (by omega) (by omega)
    rw [rowSum_eq_sum _ _ fun p hp => (h.1 p hp).1, sum_Icc_eq_sum_fin] at h
    exact h.2

theorem ghosted_weights {k n : ℤ} (hn : 1 ≤ n) (hk : k ≤ n) {s g₀ g₁ : ℝ} (hs : 0 ≤ s ∧ s ≤ 1)
    (h₀ : -1 ≤ g₀ ∧ g₀ ≤ 1) (h₁ : -1 ≤ g₁ ∧ g₁ ≤ 1) (hlow : k < 1 → 1 / 2 ≤ s) (hhigh : n ≤ k → s ≤ 1 / 2) :
    (∀ p ∈ ghosted k n s g₀ g₁, p.1 ∈ Finset.Icc 1 n ∧ 0 ≤ p.2) ∧ rowSum (ghosted k n s g₀ g₁) ≤ 1 := by
  obtain ⟨hs0, hs1⟩ := hs
  unfold ghosted
  split_ifs with a b
  · have := hlow a
    simp only [List.mem_singleton, forall_eq, Finset.mem_Icc, rowSum, List.map_cons, List.map_nil,
      List.sum_cons, List.sum_nil]
    exact ⟨⟨⟨le_rfl, hn⟩, by nlinarith⟩, by nlinarith⟩
  · have := hhigh b
    simp only [List.mem_singleton, forall_eq, Finset.mem_Icc, rowSum, List.map_cons, List.map_nil,
      List.sum_cons, List.sum_nil]
    exact ⟨⟨⟨hn, le_rfl⟩, by nlinarith⟩, by nlinarith⟩
  · simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq, Finset.mem_Icc,
      rowSum, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]
    exact ⟨⟨⟨⟨by omega, by omega⟩, by linarith⟩, ⟨by omega, by omega⟩, hs0⟩, by linarith⟩

/-- A cell inside the domain lies on the inner side of the wall, halfway between a coarse cell and its ghost. -/
theorem half_le_frac_low {w : ℤ → ℝ} {n : ℤ} (hn : 1 ≤ n) (hw : w 0 < w 1) {x : ℝ} (hx : w 0 ≤ x) :
    1 / 2 ≤ frac (center w n 0) (center w n (0 + 1)) x := by
  have e : center w n (0 + 1) = (w 0 + w 1) / 2 := by
    simp [center, mid, show ¬ n < 1 by omega]
  have e' : center w n 0 = 2 * w 0 - (w 0 + w 1) / 2 := by simp [center, mid]
  rw [e, e', frac, le_div_iff₀ (by linarith)]
  linarith

theorem frac_high_le_half {w : ℤ → ℝ} {n : ℤ} (hn : 1 ≤ n) (hw : w (n - 1) < w n) {x : ℝ} (hx : x ≤ w n) :
    frac (center w n n) (center w n (n + 1)) x ≤ 1 / 2 := by
  have e : center w n n = (w (n - 1) + w n) / 2 := by simp [center, mid, show ¬ n < 1 by omega]
  have e' : center w n (n + 1) = 2 * w n - (w (n - 1) + w n) / 2 := by
    simp [center, mid, show ¬ n + 1 < 1 by omega]
  rw [e, e', frac, div_le_iff₀ (by linarith)]
  linarith

theorem mid_mem {v : ℤ → ℝ} (hv : StrictMono v) (i : ℤ) : v (i - 1) ≤ mid v i ∧ mid v i ≤ v i := by
  have : v (i - 1) < v i := hv (by omega)
  unfold mid
  constructor <;> linarith

variable {v : ℤ → ℝ} (hv : StrictMono v) {g₀ g₁ : ℝ}
include hv

/-- **Cells, any grid.** -/
theorem coordCells_substochastic (n : ℕ) (h₀ : -1 ≤ g₀ ∧ g₀ ≤ 1) (h₁ : -1 ≤ g₁ ∧ g₁ ≤ 1) :
    Substochastic (ofTable fun i => fracParentCells (tCell v n) i n g₀ g₁ :
      Matrix (Fin (2 * n)) (Fin n) ℝ) := by
  refine ofTable_substochastic fun i hi hi' => ?_
  push_cast at hi'
  refine ghosted_weights (by omega) (by omega) (tCell_mem hv hi hi') h₀ h₁ (fun h => ?_) fun h => ?_
  · obtain rfl : i = 1 := by omega
    exact half_le_frac_low (w := coarse v) (by omega) (hv (by norm_num))
      (by simpa [coarse] using (mid_mem hv 1).1)
  · obtain rfl : i = 2 * n := by omega
    rw [tCell, show 2 * (n : ℤ) / 2 = n by omega]
    exact frac_high_le_half (w := coarse v) (by omega) (hv (by omega)) (mid_mem hv _).2

/-- **Cells, last cell merged, any grid.** -/
theorem coordCellsMerged_substochastic {n : ℕ} (hn : 2 ≤ n) (h₀ : -1 ≤ g₀ ∧ g₀ ≤ 1)
    (h₁ : -1 ≤ g₁ ∧ g₁ ≤ 1) :
    Substochastic (ofTable fun i => mergedParentCells (midBelow v n) (tCellMerged v n) i n g₀ g₁ :
      Matrix (Fin (2 * n + 1)) (Fin n) ℝ) := by
  have w : ∀ j < (n : ℤ), mergedCoarse v n j = v (2 * j) := fun j hj => by simp [mergedCoarse, hj.ne]
  have wn : mergedCoarse v n n = v (2 * n + 1) := by simp [mergedCoarse]
  refine ofTable_substochastic fun i hi hi' => ?_
  push_cast at hi'
  have hk : mergedBracket (midBelow v n) i n ≤ n := by unfold mergedBracket; split_ifs <;> omega
  refine ghosted_weights (by omega) hk (tCellMerged_mem hv (by omega) hi hi') h₀ h₁ (fun h => ?_) fun h => ?_
  · have h0 : mergedBracket (midBelow v n) i n = 0 := by
      unfold mergedBracket at h ⊢; split_ifs at h ⊢ <;> omega
    obtain rfl : i = 1 := by unfold mergedBracket at h; split_ifs at h <;> omega
    rw [tCellMerged, h0]
    refine half_le_frac_low (by omega) ?_ ?_
    · rw [w 0 (by omega), w 1 (by omega)]; exact hv (by norm_num)
    · rw [w 0 (by omega)]; simpa using (mid_mem hv 1).1
  · rw [tCellMerged, le_antisymm hk h]
    refine frac_high_le_half (by omega) ?_ ?_
    · rw [w _ (by omega), wn]; exact hv (by omega)
    · rw [wn]; exact (mid_mem hv i).2.trans (hv.monotone (by omega))

omit hv in
theorem face_weights {k n : ℤ} (hn : 1 ≤ n) (hk : 0 ≤ k) (hk' : k ≤ n) {s : ℝ} (hs : 0 ≤ s ∧ s ≤ 1) :
    (∀ p ∈ [(max k 1, if 1 ≤ k then 1 - s else 0), (min (k + 1) n, if k < n then s else 0)],
      p.1 ∈ Finset.Icc 1 n ∧ 0 ≤ p.2) ∧
    rowSum [(max k 1, if 1 ≤ k then 1 - s else 0), (min (k + 1) n, if k < n then s else 0)] ≤ 1 := by
  obtain ⟨hs0, hs1⟩ := hs
  simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq, Finset.mem_Icc,
    rowSum, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]
  refine ⟨⟨⟨⟨by omega, by omega⟩, ?_⟩, ⟨by omega, by omega⟩, ?_⟩, ?_⟩ <;> split_ifs <;> linarith

/-- **Faces, any grid.** -/
theorem coordFaces_substochastic {n : ℕ} (hn : 1 ≤ n) :
    Substochastic (ofTable fun i => fracParentFaces (tFace v) i n : Matrix (Fin (2 * n + 1)) (Fin n) ℝ) :=
  ofTable_substochastic fun i hi hi' => by
    push_cast at hi'
    exact face_weights (by omega) (by omega) (by omega) (tFace_mem hv i)

/-- **Faces, last cell merged, any grid.** -/
theorem coordFacesMerged_substochastic {n : ℕ} (hn : 1 ≤ n) :
    Substochastic (ofTable fun i => mergedParentFaces (tFaceMerged v n) i n :
      Matrix (Fin (2 * n + 2)) (Fin n) ℝ) :=
  ofTable_substochastic fun i hi hi' => by
    push_cast at hi'
    exact face_weights (by omega) (by omega) (by omega) (tFaceMerged_mem hv hi')

end Tables

end JustRelax.BPXDiagonal
