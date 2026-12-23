module

public import JustRelax.FSAIBound

@[expose] public section

/-!
When the FSAI pivot vanishes, and a formula for it without cancellation.

`fsai_row` computes `d - aW²/dW - aS²/dS`. The diagonals `d` are sums of nonnegative couplings, one of
which is `aW` or `aS` itself, so with `rest = d - aW - aS` the pivot is

`rest + aW (dW - aW) / dW + aS (dS - aS) / dS`,

a sum of nonnegative terms.

* `pivot_eq_zero_iff`: the condition in the arguments of `fsai_row`.
* `pivotSum_eq_zero_iff`: the condition for a matrix. The pivot of a row is zero iff its unknown and
  the lower neighbors it couples to are coupled to nothing else, not even a wall, a prescribed or
  eliminated velocity, or the free surface.
* `operator_pivot_eq_zero_iff`, `operator_singular`: both statements for the 2D momentum operator,
  whose form then vanishes on a nonzero velocity.
-/
namespace JustRelax.FSAI

open Finset

/-! ### The arguments of `fsai_row` -/

/-- The pivot as a sum of nonnegative terms. -/
theorem pivot_eq {d aW aS dW dS : ℝ} (hdW : 0 < dW) (hdS : 0 < dS) :
    pivot d aW aS dW dS = (d - aW - aS) + aW * (dW - aW) / dW + aS * (dS - aS) / dS := by
  unfold pivot; field_simp; ring

/-- **Zero pivot.** With `0 ≤ aW ≤ dW`, `0 ≤ aS ≤ dS` and `aW + aS ≤ d`, the pivot is zero iff the row
has no entry besides `aW` and `aS`, and each of these is zero or the whole diagonal of its neighbor.
`aW` and `aS` are zero here if the neighbor is not an unknown (`dW = Inf` in the code). -/
theorem pivot_eq_zero_iff {d aW aS dW dS : ℝ} (hW : 0 ≤ aW) (hS : 0 ≤ aS) (hdW : 0 < dW)
    (hdS : 0 < dS) (h1 : aW ≤ dW) (h2 : aS ≤ dS) (h : aW + aS ≤ d) :
    pivot d aW aS dW dS = 0 ↔ d = aW + aS ∧ (aW = 0 ∨ aW = dW) ∧ (aS = 0 ∨ aS = dS) := by
  rw [pivot_eq hdW hdS]
  have t1 : 0 ≤ aW * (dW - aW) / dW := div_nonneg (mul_nonneg hW (by linarith)) hdW.le
  have t2 : 0 ≤ aS * (dS - aS) / dS := div_nonneg (mul_nonneg hS (by linarith)) hdS.le
  constructor
  · intro h0
    have z1 : aW * (dW - aW) / dW = 0 := by linarith
    have z2 : aS * (dS - aS) / dS = 0 := by linarith
    have key : ∀ {p q : ℝ}, 0 < q → p * (q - p) / q = 0 → p = 0 ∨ p = q := by
      intro p q hq hz
      rcases mul_eq_zero.mp ((div_eq_zero_iff.mp hz).resolve_right hq.ne') with h | h
      · exact .inl h
      · exact .inr (by linarith)
    exact ⟨by linarith, key hdW z1, key hdS z2⟩
  · rintro ⟨rfl, hw, hs⟩
    rcases hw with rfl | rfl <;> rcases hs with rfl | rfl <;> simp

/-! ### Matrices -/

section Matrix
variable {n : Type*} [Fintype n] {L : n → n → ℝ} {d : n → ℝ}

/-- What the diagonal of the row `r` holds besides the couplings between unknowns: walls, prescribed
and eliminated neighbors, the free surface. -/
noncomputable def outer (L : n → n → ℝ) (d : n → ℝ) (r : n) : ℝ :=
  d r - ∑ s, L r s - ∑ q, L q r

theorem pivotSum_eq (hd : ∀ r, 0 < d r) (r : n) :
    pivotSum L d r = outer L d r + ∑ q, L q r + ∑ s, L r s * (d s - L r s) / d s := by
  have : ∑ s, L r s * (d s - L r s) / d s = ∑ s, L r s - ∑ s, L r s ^ 2 / d s := by
    rw [← sum_sub_distrib]
    refine sum_congr rfl fun s _ => ?_
    have := (hd s).ne'
    field_simp
  rw [this, pivotSum, outer]; ring

theorem lower_le_diag (hL : ∀ r s, 0 ≤ L r s) (h : ∀ r, 0 ≤ outer L d r) (r s : n) :
    L r s ≤ d s := by
  have h1 : L r s ≤ ∑ q, L q s := single_le_sum (fun q _ => hL q s) (mem_univ r)
  have h2 : 0 ≤ ∑ t, L s t := sum_nonneg fun t _ => hL s t
  have := h s
  unfold outer at this; linarith

/-- The pivot is at least the part of the diagonal that does not belong to the lower neighbors. -/
theorem pivotSum_ge (hL : ∀ r s, 0 ≤ L r s) (hd : ∀ r, 0 < d r) (h : ∀ r, 0 ≤ outer L d r) (r : n) :
    d r - ∑ s, L r s ≤ pivotSum L d r := by
  have : 0 ≤ ∑ s, L r s * (d s - L r s) / d s := sum_nonneg fun s _ =>
    div_nonneg (mul_nonneg (hL r s) (sub_nonneg.mpr (lower_le_diag hL h r s))) (hd s).le
  rw [pivotSum_eq hd, outer]; linarith

/-- **Zero pivot.** The pivot of `r` is zero iff nothing is coupled to `r` from above, `r` has no
outer entry, and every lower neighbor `s` that `r` couples to has this coupling as its whole
diagonal. -/
theorem pivotSum_eq_zero_iff (hL : ∀ r s, 0 ≤ L r s) (hd : ∀ r, 0 < d r)
    (h : ∀ r, 0 ≤ outer L d r) (r : n) :
    pivotSum L d r = 0 ↔
      (∀ q, L q r = 0) ∧ outer L d r = 0 ∧ ∀ s, L r s ≠ 0 → d s = L r s := by
  have t : ∀ s ∈ univ, 0 ≤ L r s * (d s - L r s) / d s := fun s _ =>
    div_nonneg (mul_nonneg (hL r s) (sub_nonneg.mpr (lower_le_diag hL h r s))) (hd s).le
  have u : ∀ q ∈ univ, 0 ≤ L q r := fun q _ => hL q r
  have h0 := h r
  have h1 := sum_nonneg t
  have h2 := sum_nonneg u
  rw [pivotSum_eq hd]
  constructor
  · intro hz
    refine ⟨fun q => (sum_eq_zero_iff_of_nonneg u).mp (by linarith) q (mem_univ q), by linarith,
      fun s hs => ?_⟩
    have := (sum_eq_zero_iff_of_nonneg t).mp (by linarith) s (mem_univ s)
    rcases mul_eq_zero.mp ((div_eq_zero_iff.mp this).resolve_right (hd s).ne') with h3 | h3
    · exact absurd h3 hs
    · linarith
  · rintro ⟨z1, z2, z3⟩
    rw [z2, sum_eq_zero fun q _ => z1 q, sum_eq_zero fun s _ => ?_]
    · ring
    · by_cases hs : L r s = 0
      · simp [hs]
      · simp [z3 s hs]

/-- If the pivot of `r` is zero, the form of the factor, walls counted twice, vanishes on the vector
`Gᵀ` assigns to `r`, up to scaling. That vector is `1` at `r` and at the neighbors `r` couples to. -/
theorem quad_of_pivot_zero [DecidableEq n] {E : n → ℝ} (hL : ∀ r s, 0 ≤ L r s)
    (hd : ∀ r, 0 < d r) (hE : ∀ r, 0 ≤ E r)
    (hpsd : ∀ X : n → ℝ, ∑ r, E r * X r ^ 2 ≤ quad L d (fun _ => 0) X) {r : n}
    (h : pivotSum L d r = 0) :
    quad L d E (lift L d (Pi.single r 1)) ≤ 0 ∧ lift L d (Pi.single r 1) ≠ 0 := by
  constructor
  · have := quad_lift_le hL hd hE hpsd (Pi.single r 1)
    rwa [sum_eq_single r (fun q _ hq => by simp [hq]) (by simp), h, zero_mul, mul_zero] at this
  · intro h0
    have h1 := congrFun h0 r
    have h2 : 0 ≤ L r r / d r := div_nonneg (hL r r) (hd r).le
    have h3 : ∑ q, L q r * (Pi.single r 1 : n → ℝ) q = L r r := by
      rw [sum_eq_single r (fun q _ hq => by simp [hq]) (by simp)]; simp
    simp only [lift, h3, Pi.single_eq_same, Pi.zero_apply] at h1
    linarith

end Matrix
end JustRelax.FSAI

/-! ### The 2D momentum operator -/

namespace JustRelax.FSAIBound

open JustRelax.Grid JustRelax.Operator JustRelax.FSAI Finset

variable {N M : ℕ} {x y : ℕ → ℝ} {b : Coeffs} {act : Node N M → Prop} [DecidablePred act]

theorem sum_pred_le (n k : ℕ) {c : ℝ} (hc : 0 ≤ c) :
    ∑ i : Fin n, (if (i : ℕ) + 1 = k then c else 0) ≤ c := by
  by_cases h : ∃ i : Fin n, (i : ℕ) + 1 = k
  · obtain ⟨i, hi⟩ := h
    rw [sum_eq_single i (fun j _ hj => ite_eq_right fun h => hj (Fin.ext (by omega))) (by simp),
      ite_eq_left hi]
  · rw [sum_eq_zero fun i _ => ite_eq_right fun h' => h ⟨i, h'⟩]; exact hc

theorem sum_succ_le (n k : ℕ) {f : ℕ → ℝ} {c : ℝ}
    (h0 : 0 ≤ c) (h : k + 1 < n → f (k + 1) ≤ c) :
    ∑ i : Fin n, (if k + 1 = (i : ℕ) then f i else 0) ≤ c := by
  by_cases hk : k + 1 < n
  · rw [sum_eq_single ⟨k + 1, hk⟩ (fun j _ hj => ite_eq_right fun h => hj (Fin.ext (by simp [h])))
      (by simp)]
    simpa using h hk
  · rw [sum_eq_zero fun i _ => ite_eq_right fun h' => hk (by have := i.2; omega)]; exact h0

/-- **The diagonal holds every coupling of its row**: `d ≥ aW + aS + aE + aN`. -/
theorem outer_nonneg (hx : StrictNodes x (N + 1)) (hy : StrictNodes y (M + 1)) (hb : b.Nonneg)
    (r : Node N M) : 0 ≤ outer (lower x y b act) (SD x y b act) r := by
  have hn : ∀ i j, 0 ≤ b.g i j + 4 / 3 * b.e i j := fun i j => by
    have := hb.g i j; have := hb.e i j; positivity
  by_cases hr : act r
  swap
  · have e1 : ∀ s, lower x y b act r s = 0 := fun s => by simp [lower, hr]
    have e2 : ∀ s, lower x y b act s r = 0 := fun s => by simp [lower, hr]
    have : SD x y b act r = 1 := by rcases r with ⟨k, j⟩ | ⟨i, l⟩ <;> simp [SD, hr]
    simp [outer, e1, e2, this]
  -- unmasked couplings bound the masked ones
  have l0 : ∀ r s : Node N M, lower x y b (fun _ => True) r s = lower₀ x y b r s := fun r s => by simp [lower]
  have n0 : ∀ r s : Node N M, 0 ≤ lower₀ x y b r s := fun r s => by
    rw [← l0]; exact lower_nonneg hx hy hb r s
  have m0 : ∀ r s : Node N M, lower x y b act r s ≤ lower₀ x y b r s := fun r s => by
    unfold lower; split_ifs
    · exact le_rfl
    · exact n0 r s
  have s1 : ∑ s, lower x y b act r s ≤ ∑ s, lower₀ x y b r s := sum_le_sum fun s _ => m0 r s
  have s2 : ∑ q, lower x y b act q r ≤ ∑ q, lower₀ x y b q r := sum_le_sum fun q _ => m0 q r
  suffices ∑ s, lower₀ x y b r s + ∑ q, lower₀ x y b q r ≤ SD x y b act r by
    unfold outer; linarith
  rcases r with ⟨k, j⟩ | ⟨i, l⟩
  · have hk := k.2; have hj := j.2
    have w1 := width_pos hx (show (k : ℕ) < N + 1 by omega)
    have w2 := width_pos hx (show (k : ℕ) + 1 < N + 1 by omega)
    have wj := width_pos hy hj
    have ck := cdist_pos hx (show (k : ℕ) + 1 < N + 1 by omega)
    have vd : ∀ j' ≤ M + 1, 0 < velDist y M j' := by
      intro j' h
      cases j' with
      | zero => exact width_pos hy (by omega)
      | succ q =>
        simp only [velDist]; split_ifs with h1
        · exact width_pos hy (by omega)
        · exact cdist_pos hy (by omega)
    have vj := vd j (by omega); have vj1 := vd (j + 1) (by omega)
    have h1 := hb.h (k + 1) j; have h2 := hb.h (k + 1) (j + 1)
    have n1 := hn k j; have n2 := hn (k + 1) j
    have low : ∑ s, lower₀ x y b (.inl (k, j)) s ≤
        width y j * ((b.g k j + 4 / 3 * b.e k j) / width x k) +
          cdist x k * (b.h (k + 1) j / velDist y M j) := by
      simp only [Fintype.sum_sum_type, Fintype.sum_prod_type, lower₀, sum_const_zero, add_zero,
        sum_add_distrib]
      refine add_le_add ?_ ?_
      · rw [sum_comm, sum_eq_single j (fun q _ hq => by simp [hq]) (by simp)]
        simp only [ite_true]
        exact sum_pred_le N k (by positivity)
      · rw [sum_eq_single k (fun q _ hq => by simp [hq]) (by simp)]
        simp only [ite_true]
        have e : ∀ q : Fin (M + 1), (if (q : ℕ) + 1 = j then
            cdist x k * (b.h (k + 1) j / cdist y q) else 0) =
            if (q : ℕ) + 1 = j then cdist x k * (b.h (k + 1) j / velDist y M j) else 0 := by
          intro q
          by_cases h : (q : ℕ) + 1 = j
          · have : (q : ℕ) ≠ M := by omega
            simp only [← h, velDist, this, ite_false]
          · simp [h]
        rw [sum_congr rfl fun q _ => e q]
        exact sum_pred_le (M + 1) j (by positivity)
    have up : ∑ q, lower₀ x y b q (.inl (k, j)) ≤
        width y j * ((b.g (k + 1) j + 4 / 3 * b.e (k + 1) j) / width x (k + 1)) +
          cdist x k * (b.h (k + 1) (j + 1) / velDist y M (j + 1)) := by
      simp only [Fintype.sum_sum_type, Fintype.sum_prod_type, lower₀, sum_const_zero, add_zero,
        sum_add_distrib]
      refine add_le_add ?_ ?_
      · rw [sum_comm, sum_eq_single j (fun q _ hq => by simp [Ne.symm hq]) (by simp)]
        simp only [ite_true]
        exact sum_succ_le N k (f := fun q => width y j * ((b.g q j + 4 / 3 * b.e q j) / width x q))
          (by positivity) fun _ => le_rfl
      · rw [sum_eq_single k (fun q _ hq => by simp [Ne.symm hq]) (by simp)]
        simp only [ite_true]
        refine sum_succ_le (M + 1) j (f := fun q => cdist x k * (b.h (k + 1) q / cdist y j))
          (by positivity) fun h => ?_
        · have : (j : ℕ) ≠ M := by omega
          simp only [velDist, this, ite_false]; exact le_rfl
    have e : SD x y b act (.inl (k, j)) =
        (width y j * ((b.g k j + 4 / 3 * b.e k j) / width x k) +
          cdist x k * (b.h (k + 1) j / velDist y M j)) +
        (width y j * ((b.g (k + 1) j + 4 / 3 * b.e (k + 1) j) / width x (k + 1)) +
          cdist x k * (b.h (k + 1) (j + 1) / velDist y M (j + 1))) := by
      simp only [SD, hr, ite_true, diagX]
      field_simp; ring
    rw [e]; exact add_le_add low up
  · have hi := i.2; have hl := l.2
    have w1 := width_pos hy (show (l : ℕ) < M + 1 by omega)
    have w2 := width_pos hy (show (l : ℕ) + 1 < M + 1 by omega)
    have wj := width_pos hx hi
    have ck := cdist_pos hy (show (l : ℕ) + 1 < M + 1 by omega)
    have vd : ∀ j' ≤ N + 1, 0 < velDist x N j' := by
      intro j' h
      cases j' with
      | zero => exact width_pos hx (by omega)
      | succ q =>
        simp only [velDist]; split_ifs with h1
        · exact width_pos hx (by omega)
        · exact cdist_pos hx (by omega)
    have vj := vd i (by omega); have vj1 := vd (i + 1) (by omega)
    have h1 := hb.h i (l + 1); have h2 := hb.h (i + 1) (l + 1)
    have n1 := hn i l; have n2 := hn i (l + 1)
    have low : ∑ s, lower₀ x y b (.inr (i, l)) s ≤
        cdist y l * (b.h i (l + 1) / velDist x N i) +
          width x i * ((b.g i l + 4 / 3 * b.e i l) / width y l) := by
      simp only [Fintype.sum_sum_type, Fintype.sum_prod_type, lower₀, sum_const_zero, zero_add,
        sum_add_distrib]
      refine add_le_add ?_ ?_
      · rw [sum_comm, sum_eq_single l (fun q _ hq => by simp [hq]) (by simp)]
        simp only [ite_true]
        have e : ∀ q : Fin (N + 1), (if (q : ℕ) + 1 = i then
            cdist y l * (b.h i (l + 1) / cdist x q) else 0) =
            if (q : ℕ) + 1 = i then cdist y l * (b.h i (l + 1) / velDist x N i) else 0 := by
          intro q
          by_cases h : (q : ℕ) + 1 = i
          · have : (q : ℕ) ≠ N := by omega
            simp only [← h, velDist, this, ite_false]
          · simp [h]
        rw [sum_congr rfl fun q _ => e q]
        exact sum_pred_le (N + 1) i (by positivity)
      · rw [sum_eq_single i (fun q _ hq => by simp [hq]) (by simp)]
        simp only [ite_true]
        exact sum_pred_le M l (by positivity)
    have up : ∑ q, lower₀ x y b q (.inr (i, l)) ≤
        cdist y l * (b.h (i + 1) (l + 1) / velDist x N (i + 1)) +
          width x i * ((b.g i (l + 1) + 4 / 3 * b.e i (l + 1)) / width y (l + 1)) := by
      simp only [Fintype.sum_sum_type, Fintype.sum_prod_type, lower₀, sum_const_zero, zero_add,
        sum_add_distrib]
      refine add_le_add ?_ ?_
      · rw [sum_comm, sum_eq_single l (fun q _ hq => by simp [Ne.symm hq]) (by simp)]
        simp only [ite_true]
        refine sum_succ_le (N + 1) i (f := fun q => cdist y l * (b.h q (l + 1) / cdist x i))
          (by positivity) fun h => ?_
        · have : (i : ℕ) ≠ N := by omega
          simp only [velDist, this, ite_false]; exact le_rfl
      · rw [sum_eq_single i (fun q _ hq => by simp [Ne.symm hq]) (by simp)]
        simp only [ite_true]
        exact sum_succ_le M l (f := fun q => width x i * ((b.g i q + 4 / 3 * b.e i q) / width y q))
          (by positivity) fun _ => le_rfl
    have hc : 0 ≤ width x i * cdist y l * b.c i (l + 1) := by have := hb.c i (l + 1); positivity
    have e : SD x y b act (.inr (i, l)) =
        (cdist y l * (b.h i (l + 1) / velDist x N i) +
          width x i * ((b.g i l + 4 / 3 * b.e i l) / width y l)) +
        (cdist y l * (b.h (i + 1) (l + 1) / velDist x N (i + 1)) +
          width x i * ((b.g i (l + 1) + 4 / 3 * b.e i (l + 1)) / width y (l + 1))) +
        width x i * cdist y l * b.c i (l + 1) := by
      simp only [SD, hr, ite_true, diagY]
      field_simp; ring
    rw [e]; linarith

/-- **Zero pivots of the 2D factor.** For the diagonals and couplings of `fsai_factor!`, with rock
fractions, eliminated rows and the vertical free-surface term, the pivot of `r` is zero iff
* no unknown is coupled to `r` from the east or north,
* `r` has no entry from a wall, a prescribed or eliminated neighbor, or the free surface, and
* every west or south neighbor `r` couples to has that coupling as its whole diagonal.

Otherwise it is positive (`operator_pivot_nonneg`). -/
theorem operator_pivot_eq_zero_iff (hx : StrictNodes x (N + 1)) (hy : StrictNodes y (M + 1))
    (hb : b.Nonneg) (hD : ∀ s, 0 < SD x y b act s) (r : Node N M) :
    pivotSum (lower x y b act) (SD x y b act) r = 0 ↔
      (∀ q, lower x y b act q r = 0) ∧ outer (lower x y b act) (SD x y b act) r = 0 ∧
        ∀ s, lower x y b act r s ≠ 0 → SD x y b act s = lower x y b act r s :=
  pivotSum_eq_zero_iff (lower_nonneg hx hy hb) hD (outer_nonneg hx hy hb) r

/-- No pivot is negative. -/
theorem operator_pivot_nonneg (hx : StrictNodes x (N + 1)) (hy : StrictNodes y (M + 1))
    (hb : b.Nonneg) (hD : ∀ s, 0 < SD x y b act s) (r : Node N M) :
    0 ≤ pivotSum (lower x y b act) (SD x y b act) r := by
  have h1 := pivotSum_ge (lower_nonneg hx hy hb) hD (outer_nonneg (act := act) hx hy hb) r
  have h2 := outer_nonneg (act := act) hx hy hb r
  have h3 : 0 ≤ ∑ q, lower x y b act q r := sum_nonneg fun q _ => lower_nonneg hx hy hb q r
  unfold outer at h2; linarith

/-- **A zero pivot means a singular operator.** If the pivot of an unknown is zero, the positive
semidefinite form of `S A` vanishes on a nonzero velocity supported on the unknowns. -/
theorem operator_singular {w : Walls} {a : Coeffs} (hx : StrictNodes x (N + 1))
    (hy : StrictNodes y (M + 1)) (ha : a.Nonneg) (hb : b.Nonneg) (hab : a.Le b)
    (hw : w.Admissible) (hD : ∀ s, 0 < SD x y b act s) {r : Node N M} (hr : act r)
    (h : pivotSum (lower x y b act) (SD x y b act) r = 0) :
    ∃ X : Node N M → ℝ, X ≠ 0 ∧ (∀ s, ¬act s → X s = 0) ∧
      form x y N M w a (uOf X) (vOf X) (uOf X) (vOf X) = 0 := by
  obtain ⟨h1, h2⟩ := quad_of_pivot_zero (lower_nonneg hx hy hb) hD (exc_nonneg hx hy hb)
    (exc_le_quad hx hy hb) h
  have supp : ∀ s, ¬act s → FSAI.lift (lower x y b act) (SD x y b act) (Pi.single r 1) s = 0 := by
    intro s hs
    have : s ≠ r := fun e => hs (e ▸ hr)
    simp [FSAI.lift, lower, hs, this]
  refine ⟨_, h2, supp, le_antisymm ?_ (form_nonneg hx hy ha hw)⟩
  have := form_le_quad (b := b) (act := act) hx hy ha hab hw supp
  linarith

end JustRelax.FSAIBound
