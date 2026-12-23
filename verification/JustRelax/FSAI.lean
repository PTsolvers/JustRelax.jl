module

public import JustRelax.SymmScale

@[expose] public section

/-!
# FSAI preconditioner

`M = Gᵀ G S` with `G` the approximate inverse factor and `S` the positive diagonal matrix of control
volumes. Only `S A` is symmetric.

* `fsai_similarity`, `fsai_charpoly`: `M A` has real positive eigenvalues for every invertible `G`.
* `pivot_pos`, `row_mul`, `row_unit`: the closed form of a row of `G`.
* `quad_lift_le`: the bound behind `λmax(M A) ≤ 4`, which `FSAIBound` proves.
* `noslip_diag`: what changes next to a no-slip wall, where `D` is not the diagonal of the operator.
-/

namespace JustRelax.FSAI

open Matrix Polynomial JustRelax.SymmScale

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- **Weighted symmetry, FSAI.** `(Gᵀ)⁻¹ (M A) Gᵀ = G (S A) Gᵀ` for `M = Gᵀ G S`, `G` invertible. -/
theorem fsai_similarity {G : Matrix n n ℝ} (hG : IsUnit G) (S A : Matrix n n ℝ) :
    (Gᵀ)⁻¹ * ((Gᵀ * G * S) * A) * ((Gᵀ)⁻¹)⁻¹ = G * (S * A) * Gᵀ := by
  have hu : IsUnit (Gᵀ).det := by
    rw [det_transpose]; exact (isUnit_iff_isUnit_det G).mp hG
  rw [nonsing_inv_nonsing_inv _ hu]
  simp only [← Matrix.mul_assoc]
  rw [nonsing_inv_mul _ hu, Matrix.one_mul]

/-- `G K Gᵀ` is symmetric positive definite if `K` is and `G` is invertible. -/
theorem fsai_similar_posDef {G K : Matrix n n ℝ} (hG : IsUnit G) (hK : K.PosDef) :
    (G * K * Gᵀ).PosDef := by
  simpa [conjTranspose_eq_transpose_of_trivial] using
    hK.mul_mul_conjTranspose_same (vecMul_injective_of_isUnit hG)

/-- If `S A` is symmetric positive definite and `M = Gᵀ G S` with `G` invertible, all eigenvalues
of `M A` are real and positive. -/
theorem fsai_charpoly {G S A : Matrix n n ℝ} (hG : IsUnit G) (hA : (S * A).PosDef) :
    ∃ e : n → ℝ, (∀ i, 0 < e i) ∧ ((Gᵀ * G * S) * A).charpoly = ∏ i, (X - C (e i)) := by
  refine charpoly_of_similar ?_ (fsai_similar_posDef hG hA) (fsai_similarity hG S A)
  exact isUnit_nonsing_inv_iff.mpr ((isUnit_transpose G).mpr hG)

/-! ### The row of the factor

`fsai_row` in `src/preconditioner/fsai.jl`: `d` is the diagonal of the row, `aW`, `aS` are minus its
entries for the west and south neighbors, and `dW`, `dS` the diagonals of those rows. -/

/-- `d - aW²/dW - aS²/dS`. -/
noncomputable def pivot (d aW aS dW dS : ℝ) : ℝ := d - aW * (aW / dW) - aS * (aS / dS)

/-- The diagonal entry `g`. The other two are `aW / dW * g` and `aS / dS * g`. -/
noncomputable def rowDiag (d aW aS dW dS : ℝ) : ℝ := (√(pivot d aW aS dW dS))⁻¹

/-- The row of `G` for node `r` with the neighbors `w` and `s`. -/
noncomputable def row (K : Matrix n n ℝ) (r w s : n) : n → ℝ :=
  let g := rowDiag (K r r) (-K r w) (-K r s) (K w w) (K s s)
  Pi.single r g + Pi.single w (-K r w / K w w * g) + Pi.single s (-K r s / K s s * g)

/-- The pivot is positive for a symmetric positive definite matrix without a west-south coupling. -/
theorem pivot_pos {K : Matrix n n ℝ} (hK : K.PosDef) {r w s : n} (hrw : r ≠ w) (hrs : r ≠ s)
    (h0 : K w s = 0) :
    0 < pivot (K r r) (-K r w) (-K r s) (K w w) (K s s) := by
  have sym : ∀ i j, K i j = K j i := fun i j => by simpa using hK.1.apply j i
  have hw := (hK.diag_pos (i := w)).ne'
  have hs := (hK.diag_pos (i := s)).ne'
  set z : n → ℝ := Pi.single r 1 + Pi.single w (-K r w / K w w) + Pi.single s (-K r s / K s s)
  have hz : z ≠ 0 := by
    intro h
    have := congrFun h r
    simp [z, hrw, hrs] at this
  have h := hK.dotProduct_mulVec_pos hz
  have e : star z ⬝ᵥ (K *ᵥ z) = pivot (K r r) (-K r w) (-K r s) (K w w) (K s s) := by
    simp only [star_trivial, z, mulVec_add, dotProduct_add, add_dotProduct, mulVec_single,
      single_dotProduct, Pi.smul_apply, col_apply, op_smul_eq_smul, smul_eq_mul, pivot]
    rw [sym w r, sym s r, sym s w, h0]
    field_simp
    ring
  rwa [e] at h

/-- With dominant diagonals, as `D` has, the pivot is at least `d - aW - aS`. This is zero for a node
that couples to its west and south neighbors only, so it does not bound the pivot away from zero. -/
theorem pivot_ge {d aW aS dW dS : ℝ} (hW : 0 ≤ aW) (hS : 0 ≤ aS) (hdW : 0 < dW) (hdS : 0 < dS)
    (h1 : aW ≤ dW) (h2 : aS ≤ dS) : d - aW - aS ≤ pivot d aW aS dW dS := by
  have e1 := mul_le_of_le_one_right hW ((div_le_one hdW).mpr h1)
  have e2 := mul_le_of_le_one_right hS ((div_le_one hdS).mpr h2)
  unfold pivot; linarith

/-- **FSAI conditions.** The row annihilates the west and south columns of `K`, and its entry on the
diagonal is `1/g`. -/
theorem row_mul {K : Matrix n n ℝ} (hK : K.PosDef) {r w s : n} (hrw : r ≠ w) (hrs : r ≠ s)
    (h0 : K w s = 0) :
    (row K r w s ᵥ* K) w = 0 ∧ (row K r w s ᵥ* K) s = 0 ∧
      (row K r w s ᵥ* K) r = (rowDiag (K r r) (-K r w) (-K r s) (K w w) (K s s))⁻¹ := by
  have sym : ∀ i j, K i j = K j i := fun i j => by simpa using hK.1.apply j i
  have hw := (hK.diag_pos (i := w)).ne'
  have hs := (hK.diag_pos (i := s)).ne'
  have hp := pivot_pos hK hrw hrs h0
  have hq := Real.sqrt_pos.mpr hp
  simp only [row, add_vecMul, single_vecMul, Pi.add_apply, Pi.smul_apply, row_apply, smul_eq_mul]
  rw [sym w r, sym s r, sym s w, h0]
  refine ⟨by field_simp; ring, by field_simp; ring, ?_⟩
  have e : rowDiag (K r r) (-K r w) (-K r s) (K w w) (K s s) *
      pivot (K r r) (-K r w) (-K r s) (K w w) (K s s) =
        (rowDiag (K r r) (-K r w) (-K r s) (K w w) (K s s))⁻¹ := by
    have := Real.mul_self_sqrt hp.le
    unfold rowDiag
    rw [inv_inv]
    field_simp
    rw [pow_two, this]
  rw [← e]
  unfold pivot
  ring

/-- **Unit diagonal.** `(G K Gᵀ) r r = 1` for the row built from `K` itself. -/
theorem row_unit {K : Matrix n n ℝ} (hK : K.PosDef) {r w s : n} (hrw : r ≠ w) (hrs : r ≠ s)
    (h0 : K w s = 0) : row K r w s ⬝ᵥ (K *ᵥ row K r w s) = 1 := by
  obtain ⟨h1, h2, h3⟩ := row_mul hK hrw hrs h0
  have hg : rowDiag (K r r) (-K r w) (-K r s) (K w w) (K s s) ≠ 0 :=
    (inv_pos.mpr (Real.sqrt_pos.mpr (pivot_pos hK hrw hrs h0))).ne'
  rw [dotProduct_mulVec]
  nth_rewrite 2 [row]
  simp only [dotProduct_add, dotProduct_single, h1, h2, h3, zero_mul, add_zero]
  exact inv_mul_cancel₀ hg

/-- **No-slip rows.** The solver builds the row from `D`, but the operator has the diagonal
`D + E` next to a no-slip wall, where `E` repeats the wall entry of `D`. The diagonal of `G A Gᵀ` is
then `(p + Er + (aW/dW)² Ew + (aS/dS)² Es) / p` with the pivot `p`. It lies between 1 and 2, given
that each `D` holds its own `E` next to the couplings of its row. -/
theorem noslip_diag {d aW aS dW dS Er Ew Es : ℝ} (hW : 0 ≤ aW) (hS : 0 ≤ aS) (hdW : 0 < dW)
    (hdS : 0 < dS) (hEr : 0 ≤ Er) (hEw : 0 ≤ Ew) (hEs : 0 ≤ Es) (hr : aW + aS + Er ≤ d)
    (h1 : aW + Ew ≤ dW) (h2 : aS + Es ≤ dS) (hp : 0 < pivot d aW aS dW dS) :
    1 ≤ (pivot d aW aS dW dS + Er + (aW / dW) ^ 2 * Ew + (aS / dS) ^ 2 * Es) /
        pivot d aW aS dW dS ∧
      (pivot d aW aS dW dS + Er + (aW / dW) ^ 2 * Ew + (aS / dS) ^ 2 * Es) /
        pivot d aW aS dW dS ≤ 2 := by
  have key : ∀ {a D E : ℝ}, 0 ≤ a → 0 < D → 0 ≤ E → a + E ≤ D →
      (a / D) ^ 2 * E ≤ a - a * (a / D) := by
    intro a D E ha hD hE h
    have hf0 : 0 ≤ a / D := div_nonneg ha hD.le
    have hf : a / D * D = a := div_mul_cancel₀ _ hD.ne'
    have hf1 : a / D ≤ 1 := (div_le_one hD).mpr (by linarith)
    have h3 : a / D * E ≤ a - a / D * a := by nlinarith [mul_le_mul_of_nonneg_left h hf0]
    nlinarith [mul_le_mul_of_nonneg_right hf1 (mul_nonneg hf0 hE)]
  have kW := key hW hdW hEw h1
  have kS := key hS hdS hEs h2
  rw [le_div_iff₀ hp, div_le_iff₀ hp]
  constructor
  · have : 0 ≤ (aW / dW) ^ 2 * Ew := by positivity
    have : 0 ≤ (aS / dS) ^ 2 * Es := by positivity
    linarith
  · have : Er + (aW / dW) ^ 2 * Ew + (aS / dS) ^ 2 * Es ≤ pivot d aW aS dW dS := by
      unfold pivot; linarith
    linarith

/-! ### The largest eigenvalue

`L r s ≥ 0` is minus the coupling of the row `r` to its lower neighbor `s`, `d` the diagonal the factor
is built from, and `E` the excess of the diagonal of the operator over `d`. `FSAIBound` applies the
theorem to the momentum operator. `lift L d z` is
`(1 + L D⁻¹)ᵀ z`, that is `Gᵀ` without its scaling by `(pivotSum L d)^(-1/2)`. -/

section UpperBound

omit [DecidableEq n]

/-- `(1 + L D⁻¹)ᵀ z`. -/
noncomputable def lift (L : n → n → ℝ) (d z : n → ℝ) (s : n) : ℝ := z s + (∑ r, L r s * z r) / d s

/-- `d r - Σₛ (L r s)² / d s`, the pivot of the row `r`. -/
noncomputable def pivotSum (L : n → n → ℝ) (d : n → ℝ) (r : n) : ℝ := d r - ∑ s, L r s ^ 2 / d s

/-- `xᵀ (D + E - L - Lᵀ) x`. -/
noncomputable def quad (L : n → n → ℝ) (d E x : n → ℝ) : ℝ :=
  ∑ r, (d r + E r) * x r ^ 2 - 2 * ∑ s, x s * ∑ r, L r s * x r

theorem sq_sum_add_sq_sum_abs (t : n → ℝ) : 2 * ∑ r, t r ^ 2 ≤ (∑ r, t r) ^ 2 + (∑ r, |t r|) ^ 2 := by
  have h : ∀ (s : Finset n), 2 * ∑ r ∈ s, t r ^ 2 ≤ (∑ r ∈ s, t r) ^ 2 + (∑ r ∈ s, |t r|) ^ 2 := by
    classical
    intro s
    induction s using Finset.induction_on with
    | empty => simp
    | insert a s ha ih =>
      rw [Finset.sum_insert ha, Finset.sum_insert ha, Finset.sum_insert ha]
      have h1 : |∑ r ∈ s, t r| ≤ ∑ r ∈ s, |t r| := Finset.abs_sum_le_sum_abs _ _
      have h2 : -(|t a| * ∑ r ∈ s, |t r|) ≤ t a * ∑ r ∈ s, t r := by
        have := neg_abs_le (t a * ∑ r ∈ s, t r)
        rw [abs_mul] at this
        nlinarith [mul_le_mul_of_nonneg_left h1 (abs_nonneg (t a))]
      nlinarith [sq_abs (t a)]
  exact h Finset.univ

/-- **One velocity component.** Let `L ≥ 0`, `E ≥ 0` and `E ≤ D - L - Lᵀ` as quadratic forms. Then
`(1 + F) (D + E - L - Lᵀ) (1 + F)ᵀ ≤ 2 Λ` with `F = L D⁻¹` and the pivots `Λ`.

For `E = 0` the left side is positive semidefinite with nonpositive off-diagonal entries, and
comparing `z` with `|z|` bounds such a matrix by twice its diagonal. The excess `E` is absorbed by
the same comparison. -/
theorem quad_lift_le {L : n → n → ℝ} {d E : n → ℝ} (hL : ∀ r s, 0 ≤ L r s) (hd : ∀ r, 0 < d r)
    (hE : ∀ r, 0 ≤ E r)
    (hpsd : ∀ X : n → ℝ, ∑ r, E r * X r ^ 2 ≤ quad L d (fun _ => 0) X) (z : n → ℝ) :
    quad L d E (lift L d z) ≤ 2 * ∑ r, pivotSum L d r * z r ^ 2 := by
  -- `T f = Lᵀ f`
  let T : (n → ℝ) → n → ℝ := fun f s => ∑ r, L r s * f r
  let q : (n → ℝ) → ℝ := fun f => ∑ s, (T f s ^ 2 / d s + 2 * (f s * T (fun r => T f r / d r) s) +
    2 * (T f s / d s * T (fun r => T f r / d r) s))
  have expand : ∀ f e, quad L d e (lift L d f) =
      ∑ s, d s * f s ^ 2 - q f + ∑ s, e s * lift L d f s ^ 2 := by
    intro f e
    have h1 : ∀ s, ∑ r, L r s * lift L d f r = T f s + T (fun r => T f r / d r) s := by
      intro s
      simp only [T, lift, mul_add, Finset.sum_add_distrib]
    simp only [quad, h1, q, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun s _ => ?_
    have := (hd s).ne'
    simp only [lift]
    change (d s + e s) * (f s + T f s / d s) ^ 2 -
      2 * ((f s + T f s / d s) * (T f s + T (fun r => T f r / d r) s)) = _
    field_simp
    ring
  set Z : n → ℝ := fun r => |z r|
  have Tnn : ∀ {f : n → ℝ}, (∀ r, 0 ≤ f r) → ∀ s, 0 ≤ T f s := fun hf s =>
    Finset.sum_nonneg fun r _ => mul_nonneg (hL r s) (hf r)
  have Tabs : ∀ {f g : n → ℝ}, (∀ r, |f r| ≤ g r) → ∀ s, |T f s| ≤ T g s := by
    intro f g h s
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun r _ => ?_)
    rw [abs_mul, abs_of_nonneg (hL r s)]
    exact mul_le_mul_of_nonneg_left (h r) (hL r s)
  have hy : ∀ s, |T z s| ≤ T Z s := Tabs fun r => le_rfl
  have hyd : ∀ s, |T z s / d s| ≤ T Z s / d s := fun s => by
    rw [abs_div, abs_of_pos (hd s)]; exact div_le_div_of_nonneg_right (hy s) (hd s).le
  have hw : ∀ s, |T (fun r => T z r / d r) s| ≤ T (fun r => T Z r / d r) s := Tabs hyd
  have prod : ∀ {a b A B : ℝ}, |a| ≤ A → |b| ≤ B → 0 ≤ a * b + A * B := by
    intro a b A B h1 h2
    have := neg_abs_le (a * b)
    rw [abs_mul] at this
    nlinarith [mul_le_mul h1 h2 (abs_nonneg b) ((abs_nonneg a).trans h1)]
  -- the off-diagonal part
  have hoff : 2 * ∑ r, (∑ s, L r s ^ 2 / d s) * z r ^ 2 ≤ q z + q Z := by
    have : ∑ r, (∑ s, L r s ^ 2 / d s) * z r ^ 2 = ∑ s, (∑ r, (L r s * z r) ^ 2) / d s := by
      simp only [Finset.sum_mul, Finset.sum_div]
      rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun r _ => by ring
    rw [this, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun s _ => ?_
    have h1 := sq_sum_add_sq_sum_abs fun r => L r s * z r
    have h2 : ∑ r, |L r s * z r| = T Z s :=
      Finset.sum_congr rfl fun r _ => by rw [abs_mul, abs_of_nonneg (hL r s)]
    rw [h2] at h1
    have h3 := div_le_div_of_nonneg_right h1 (hd s).le
    have h4 := prod (a := z s) (A := Z s) le_rfl (hw s)
    have h5 := prod (hyd s) (hw s)
    have h6 : 2 * ((∑ r, (L r s * z r) ^ 2) / d s) = 2 * (∑ r, (L r s * z r) ^ 2) / d s := by ring
    have h7 : (T z s ^ 2 + T Z s ^ 2) / d s = T z s ^ 2 / d s + T Z s ^ 2 / d s := add_div _ _ _
    have h8 : (∑ r, L r s * z r) = T z s := rfl
    rw [h8, h7] at h3
    rw [h6]
    linarith
  -- the hypothesis at `|z|`
  have h1 := hpsd (lift L d Z)
  have h2 : ∑ s, E s * lift L d z s ^ 2 ≤ ∑ s, E s * lift L d Z s ^ 2 := by
    refine Finset.sum_le_sum fun s _ => mul_le_mul_of_nonneg_left ?_ (hE s)
    refine sq_le_sq' ?_ ?_
    · have := neg_abs_le (z s); have := (abs_le.mp (hyd s)).1
      change -(Z s + T Z s / d s) ≤ z s + T z s / d s
      linarith
    · have := le_abs_self (z s); have := (abs_le.mp (hyd s)).2
      change z s + T z s / d s ≤ Z s + T Z s / d s
      linarith
  rw [expand] at h1 ⊢
  have h3 : ∑ s, d s * Z s ^ 2 = ∑ s, d s * z s ^ 2 :=
    Finset.sum_congr rfl fun s _ => by simp [Z]
  have h4 : ∑ r, pivotSum L d r * z r ^ 2 =
      ∑ s, d s * z s ^ 2 - ∑ r, (∑ s, L r s ^ 2 / d s) * z r ^ 2 := by
    rw [← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun r _ => by unfold pivotSum; ring
  simp only [zero_mul, Finset.sum_const_zero, add_zero] at h1
  rw [h4]
  linarith

end UpperBound

end JustRelax.FSAI
