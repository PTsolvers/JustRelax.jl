module

public import JustRelax.FSAIPivot
public import JustRelax.Operator3D

@[expose] public section

/-!
The FSAI preconditioner `M = Gᵀ G S` for the 3D momentum operator of `JustRelax.Operator3D`. A row of
`G` holds a velocity node and its lower neighbor of the same component in each of the three
directions (west, south, bottom).

* `rowP_mul`, `rowP_unit`, `pivotP_pos`: the closed form of the row for any set of lower neighbors
  without couplings among them. The row for `(d, aW, aS, aB)` is
  `g = (d - aW²/dW - aS²/dS - aB²/dB)^(-1/2)`, `gW = aW/dW g`, `gS = aS/dS g`, `gB = aB/dB g`.
* `eigenvalue_le_six`: every eigenvalue of `M A` is at most `6`, the constant of the Jacobi bound.
  `eigenvalue_le` gives the same dependence on `γ / η`.
* `eigenvalue_le_four_planar`: the bound `4` when no `Vz` is an unknown, the 2D operator on a wrapped
  grid (`FSAIPeriodic`).
* `pivot_eq_zero_iff`: when a pivot vanishes.
-/

namespace JustRelax.FSAI

open Matrix

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- `K r r - Σ_{s ∈ P} (K r s)² / K s s`. -/
noncomputable def pivotP (K : Matrix n n ℝ) (r : n) (P : Finset n) : ℝ :=
  K r r - ∑ s ∈ P, K r s ^ 2 / K s s

/-- The row of `G` for the node `r` with the lower neighbors `P`. -/
noncomputable def rowP (K : Matrix n n ℝ) (r : n) (P : Finset n) : n → ℝ :=
  (√(pivotP K r P))⁻¹ • (Pi.single r 1 - ∑ s ∈ P, Pi.single s (K r s / K s s))

omit [Fintype n] in
/-- For the pattern west, south, bottom the pivot is `d - aW²/dW - aS²/dS - aB²/dB`, with `a` minus
the matrix entries. -/
theorem pivotP_three (K : Matrix n n ℝ) (r : n) {w s b : n} (hws : w ≠ s) (hwb : w ≠ b)
    (hsb : s ≠ b) : pivotP K r {w, s, b} =
      K r r - (-K r w) ^ 2 / K w w - (-K r s) ^ 2 / K s s - (-K r b) ^ 2 / K b b := by
  rw [pivotP, Finset.sum_insert (by simp [hws, hwb]), Finset.sum_insert (by simp [hsb]),
    Finset.sum_singleton]
  ring

omit [Fintype n] in
/-- Entries of the row: `g` on the diagonal and `a / d_s * g` at a lower neighbor. -/
theorem rowP_apply (K : Matrix n n ℝ) {r : n} {P : Finset n} (hr : r ∉ P) :
    rowP K r P r = (√(pivotP K r P))⁻¹ ∧
      (∀ s ∈ P, rowP K r P s = -K r s / K s s * (√(pivotP K r P))⁻¹) ∧
      ∀ s, s ≠ r → s ∉ P → rowP K r P s = 0 := by
  have e : ∀ t, (∑ s ∈ P, Pi.single s (K r s / K s s) : n → ℝ) t =
      if t ∈ P then K r t / K t t else 0 := by
    intro t
    rw [Finset.sum_apply]
    simp only [Pi.single_apply]
    rw [Finset.sum_ite_eq]
  refine ⟨?_, fun s hs => ?_, fun s hs h => ?_⟩
  · simp [rowP, e, hr]
  · have : s ≠ r := fun h => hr (h ▸ hs)
    simp only [rowP, Pi.smul_apply, Pi.sub_apply, e, hs, ite_true, Pi.single_eq_of_ne this,
      smul_eq_mul]
    ring
  · simp [rowP, e, hs, h]

theorem unscaled_mul (K : Matrix n n ℝ) (r : n) (P : Finset n) (t : n) :
    ((Pi.single r 1 - ∑ s ∈ P, Pi.single s (K r s / K s s)) ᵥ* K) t =
      K r t - ∑ s ∈ P, K r s / K s s * K s t := by
  rw [sub_vecMul, Pi.sub_apply, sum_vecMul, Finset.sum_apply]
  simp [single_vecMul]

variable {K : Matrix n n ℝ} {r : n} {P : Finset n}

omit [Fintype n] [DecidableEq n] in
theorem unscaled_zero (hK : K.PosDef) (h0 : ∀ s ∈ P, ∀ t ∈ P, s ≠ t → K s t = 0) {t : n}
    (ht : t ∈ P) : K r t - ∑ s ∈ P, K r s / K s s * K s t = 0 := by
  rw [Finset.sum_eq_single t (fun s hs hst => by rw [h0 s hs t ht hst, mul_zero])
    (fun h => absurd ht h), div_mul_cancel₀ _ (hK.diag_pos (i := t)).ne', sub_self]

/-- **The pivot is positive** for a symmetric positive definite matrix without couplings among the
lower neighbors. -/
theorem pivotP_pos (hK : K.PosDef) (hr : r ∉ P) (h0 : ∀ s ∈ P, ∀ t ∈ P, s ≠ t → K s t = 0) :
    0 < pivotP K r P := by
  have sym : ∀ i j, K i j = K j i := fun i j => by simpa using hK.1.apply j i
  set z : n → ℝ := Pi.single r 1 - ∑ s ∈ P, Pi.single s (K r s / K s s) with hz
  have hz0 : z ≠ 0 := by
    intro h
    have h1 := congrFun h r
    rw [hz, Pi.sub_apply, Finset.sum_apply, Finset.sum_eq_zero fun s hs =>
      Pi.single_eq_of_ne (fun e : r = s => hr (e ▸ hs)) _] at h1
    simp at h1
  have h := hK.dotProduct_mulVec_pos hz0
  have e : star z ⬝ᵥ (K *ᵥ z) = pivotP K r P := by
    rw [star_trivial, dotProduct_mulVec]
    nth_rewrite 2 [hz]
    rw [dotProduct_sub, dotProduct_single, mul_one, dotProduct_sum]
    rw [Finset.sum_eq_zero fun s hs => ?_, sub_zero, hz, unscaled_mul, pivotP]
    · refine congrArg _ (Finset.sum_congr rfl fun s _ => ?_)
      rw [sym s r]; ring
    · rw [dotProduct_single, hz, unscaled_mul, unscaled_zero hK h0 hs, zero_mul]
  rwa [e] at h

/-- **FSAI conditions.** The row annihilates the columns of its lower neighbors, and its entry on the
diagonal of `G K` is `1/g`. -/
theorem rowP_mul (hK : K.PosDef) (hr : r ∉ P) (h0 : ∀ s ∈ P, ∀ t ∈ P, s ≠ t → K s t = 0) :
    (∀ t ∈ P, (rowP K r P ᵥ* K) t = 0) ∧ (rowP K r P ᵥ* K) r = √(pivotP K r P) := by
  have sym : ∀ i j, K i j = K j i := fun i j => by simpa using hK.1.apply j i
  have e : ∀ t, (rowP K r P ᵥ* K) t =
      (√(pivotP K r P))⁻¹ * (K r t - ∑ s ∈ P, K r s / K s s * K s t) := by
    intro t
    rw [rowP, smul_vecMul, Pi.smul_apply, unscaled_mul, smul_eq_mul]
  refine ⟨fun t ht => by rw [e, unscaled_zero hK h0 ht, mul_zero], ?_⟩
  have hp := pivotP_pos hK hr h0
  have : K r r - ∑ s ∈ P, K r s / K s s * K s r = pivotP K r P := by
    rw [pivotP]
    refine congrArg _ (Finset.sum_congr rfl fun s _ => ?_)
    rw [sym s r]; ring
  rw [e, this]
  have h1 := (Real.sqrt_pos.mpr hp).ne'
  field_simp
  rw [Real.sq_sqrt hp.le]

/-- **Unit diagonal.** `(G K Gᵀ) r r = 1`. -/
theorem rowP_unit (hK : K.PosDef) (hr : r ∉ P) (h0 : ∀ s ∈ P, ∀ t ∈ P, s ≠ t → K s t = 0) :
    rowP K r P ⬝ᵥ (K *ᵥ rowP K r P) = 1 := by
  obtain ⟨h1, h2⟩ := rowP_mul hK hr h0
  have hp := pivotP_pos hK hr h0
  rw [dotProduct_mulVec]
  nth_rewrite 2 [rowP]
  rw [dotProduct_smul, dotProduct_sub, dotProduct_single, dotProduct_sum,
    Finset.sum_eq_zero fun s hs => by rw [dotProduct_single, h1 s hs, zero_mul], h2, sub_zero,
    mul_one, smul_eq_mul]
  exact inv_mul_cancel₀ (Real.sqrt_pos.mpr hp).ne'

end JustRelax.FSAI

namespace JustRelax.FSAIBound3D

open JustRelax.Operator3D JustRelax.FSAI Finset

variable {ι : Type*} [Fintype ι] [DecidableEq ι]
variable (G : Grid ι) (b : Coeffs ι) (act : Node ι → Prop) [DecidablePred act]

/-- `S D`. Rows without an unknown have no couplings, and `1` in their place. -/
noncomputable def SD (n : Node ι) : ℝ := if act n then G.cv n.1 n.2 * diag G b n.1 n.2 else 1

/-- Minus the entries of the factor's matrix at the lower neighbors, before masking. -/
noncomputable def lower₀ (r s : Node ι) : ℝ :=
  if s.1 = r.1 then ∑ d, if s.2 = G.b d r.2 then K G b r.1 d r.2 else 0 else 0

/-- Minus the entries of the factor's matrix at the lower neighbors, without the couplings to rows
that hold no unknown. -/
noncomputable def lower (r s : Node ι) : ℝ := if act r ∧ act s then lower₀ G b r s else 0

/-- The wall entries of `S D`. No-slip walls count them twice in the operator. -/
noncomputable def exc (n : Node ι) : ℝ :=
  if act n then ∑ d, (wall G n.1 d n.2 * K G b n.1 d n.2 +
    wall G n.1 d (G.s d n.2) * K G b n.1 d (G.s d n.2)) else 0

variable {G b act} {X : Node ι → ℝ}

omit [DecidableEq ι] in
theorem sum_ends (d : Fin 3) (P Y : ι → ℝ) :
    ∑ i, P i * (Y i + Y (G.b d i)) = ∑ i, (P i + P (G.s d i)) * Y i := by
  simp only [mul_add, add_mul, sum_add_distrib]
  congr 1
  rw [← Equiv.sum_comp (G.s d)]
  exact sum_congr rfl fun i _ => by rw [G.b_s]

omit [DecidableEq ι] in
theorem sum_act {F : Node ι → ℝ} (hX : ∀ n, ¬act n → X n = 0) :
    ∑ n, (if act n then F n else 0) * X n ^ 2 = ∑ n, F n * X n ^ 2 :=
  sum_congr rfl fun n _ => by by_cases h : act n <;> simp [h, hX]

theorem cross_eq (hX : ∀ n, ¬act n → X n = 0) :
    ∑ s, X s * ∑ r, lower G b act r s * X r =
      ∑ c, ∑ d, ∑ i, K G b c d i * (X (c, i) * X (c, G.b d i)) := by
  simp only [mul_sum]
  rw [sum_comm]
  have e : ∀ r s, X s * (lower G b act r s * X r) = X r * (lower₀ G b r s * X s) := by
    intro r s
    by_cases hr : act r <;> by_cases hs : act s <;> simp [lower, hr, hs, hX]
    ring
  simp only [e, ← mul_sum]
  rw [Fintype.sum_prod_type]
  refine sum_congr rfl fun c _ => ?_
  rw [sum_comm (s := univ) (t := univ) (f := fun d i => K G b c d i * (X (c, i) * X (c, G.b d i)))]
  refine sum_congr rfl fun i _ => ?_
  have h : ∑ s, lower₀ G b (c, i) s * X s = ∑ d, K G b c d i * X (c, G.b d i) := by
    rw [Fintype.sum_prod_type, sum_eq_single c (fun c' _ hc => by simp [lower₀, hc]) (by simp)]
    simp only [lower₀, ite_true, sum_mul, ite_mul, zero_mul]
    rw [sum_comm]
    exact sum_congr rfl fun d _ => by rw [sum_ite_eq' univ (G.b d i)]; simp
  rw [h, mul_sum]
  exact sum_congr rfl fun d _ => by ring

/-- The form `D + t E - L - Lᵀ` of the factor as a sum of squares of differences. -/
theorem quad_eq (hU : Unknowns G act) (hX : ∀ n, ¬act n → X n = 0) (t : ℝ) :
    quad (lower G b act) (SD G b act) (fun n => t * exc G b act n) X = lap G b X t := by
  have h1 : ∑ n, SD G b act n * X n ^ 2 = ∑ c, ∑ i, G.cv c i * (diag G b c i * X (c, i) ^ 2) := by
    rw [Fintype.sum_prod_type]
    refine sum_congr rfl fun c _ => sum_congr rfl fun i _ => ?_
    by_cases h : act (c, i)
    · simp only [SD, h, ite_true]; ring
    · rw [hX _ h]; ring
  have h2 : ∑ n, exc G b act n * X n ^ 2 =
      ∑ c, ∑ d, ∑ i, wall G c d i * K G b c d i * (X (c, i) ^ 2 + X (c, G.b d i) ^ 2) := by
    simp only [exc]
    rw [sum_act hX, Fintype.sum_prod_type]
    refine sum_congr rfl fun c _ => ?_
    rw [sum_congr rfl fun d _ => sum_ends d (fun i => wall G c d i * K G b c d i)
      (fun i => X (c, i) ^ 2), sum_comm]
    exact sum_congr rfl fun i _ => by rw [← sum_mul]
  have h3 : ∑ n, (SD G b act n + t * exc G b act n) * X n ^ 2 =
      ∑ n, SD G b act n * X n ^ 2 + t * ∑ n, exc G b act n * X n ^ 2 := by
    rw [mul_sum, ← sum_add_distrib]
    exact sum_congr rfl fun n _ => by ring
  have k : ∀ c d i, (1 + t * wall G c d i) * (K G b c d i * dif G X c d i ^ 2) =
      K G b c d i * (X (c, i) ^ 2 + X (c, G.b d i) ^ 2) +
        t * (wall G c d i * K G b c d i * (X (c, i) ^ 2 + X (c, G.b d i) ^ 2)) -
        2 * (K G b c d i * (X (c, i) * X (c, G.b d i))) := by
    intro c d i
    have := wall_dif (G := G) (c := c) (d := d) (i := i) hU hX
    unfold dif at this ⊢
    linear_combination (t * K G b c d i) * this
  rw [quad, h3, h1, h2, cross_eq hX, Operator3D.sum_diag]
  simp only [lap, k, sum_add_distrib, sum_sub_distrib, ← mul_sum]
  ring

omit [Fintype ι] in
theorem lower_nonneg (hb : b.Nonneg) (r s : Node ι) : 0 ≤ lower G b act r s := by
  unfold lower lower₀
  split_ifs
  · exact sum_nonneg fun d _ => by split_ifs <;> [exact K_nonneg hb _ _ _; exact le_rfl]
  · exact le_rfl
  · exact le_rfl

omit [Fintype ι] [DecidableEq ι] in
theorem exc_nonneg (hb : b.Nonneg) (n : Node ι) : 0 ≤ exc G b act n := by
  unfold exc
  split_ifs
  · exact sum_nonneg fun d _ => add_nonneg
      (mul_nonneg (wall_bounds _ _ _).1 (K_nonneg hb _ _ _))
      (mul_nonneg (wall_bounds _ _ _).1 (K_nonneg hb _ _ _))
  · exact le_rfl

/-- The matrix of the factor dominates the wall entries. -/
theorem exc_le_quad (hU : Unknowns G act) (hb : b.Nonneg) (X : Node ι → ℝ) :
    ∑ n, exc G b act n * X n ^ 2 ≤ quad (lower G b act) (SD G b act) (fun _ => 0) X := by
  have supp : ∀ X : Node ι → ℝ, (∀ n, ¬act n → X n = 0) →
      ∑ n, exc G b act n * X n ^ 2 ≤ quad (lower G b act) (SD G b act) (fun _ => 0) X := by
    intro X hX
    -- the form is affine in `t` and nonnegative at `t = -1`
    have h0 := quad_eq (b := b) hU hX 0
    have h1 := quad_eq (b := b) hU hX (-1)
    simp only [zero_mul] at h0
    have h2 : quad (lower G b act) (SD G b act) (fun n => -1 * exc G b act n) X =
        quad (lower G b act) (SD G b act) (fun _ => 0) X - ∑ n, exc G b act n * X n ^ 2 := by
      have : ∑ n, (SD G b act n + -1 * exc G b act n) * X n ^ 2 =
          ∑ n, (SD G b act n + 0) * X n ^ 2 - ∑ n, exc G b act n * X n ^ 2 := by
        rw [← sum_sub_distrib]; exact sum_congr rfl fun n _ => by ring
      unfold quad; rw [this]; ring
    have h3 : 0 ≤ lap G b X (-1) := by
      refine sum_nonneg fun c _ => add_nonneg (sum_nonneg fun d _ => sum_nonneg fun i _ => ?_)
        (sum_nonneg fun i _ => ?_)
      · have h4 : 0 ≤ 1 + -1 * wall G c d i := by linarith [(wall_bounds (G := G) c d i).2]
        have := K_nonneg (G := G) hb c d i
        positivity
      · have := G.cv_pos c i; have := hb.f c i
        positivity
    linarith
  let X' : Node ι → ℝ := fun n => if act n then X n else 0
  have h := supp X' fun n hn => by simp [X', hn]
  have e1 : ∑ n, exc G b act n * X' n ^ 2 = ∑ n, exc G b act n * X n ^ 2 :=
    sum_congr rfl fun n _ => by by_cases hn : act n <;> simp [exc, X', hn]
  have e2 : ∑ s, X' s * ∑ r, lower G b act r s * X' r =
      ∑ s, X s * ∑ r, lower G b act r s * X r := by
    simp only [mul_sum]
    refine sum_congr rfl fun s _ => sum_congr rfl fun r _ => ?_
    by_cases hr : act r <;> by_cases hs : act s <;> simp [lower, X', hr, hs]
  have e3 : ∑ n, (SD G b act n + 0) * X' n ^ 2 ≤ ∑ n, (SD G b act n + 0) * X n ^ 2 := by
    refine sum_le_sum fun n _ => ?_
    by_cases hn : act n
    · simp [X', hn]
    · simp only [X', SD, hn, ite_false]
      nlinarith [sq_nonneg (X n)]
  rw [e1] at h
  unfold quad at h ⊢
  rw [e2] at h
  linarith

/-! ### The factor -/

/-- `g`, zero in rows without an unknown. -/
noncomputable def gDiag (G : Grid ι) (b : Coeffs ι) (act : Node ι → Prop) [DecidablePred act]
    (r : Node ι) : ℝ :=
  if act r then (√(pivotSum (lower G b act) (SD G b act) r))⁻¹ else 0

/-- `G y`. -/
noncomputable def forward (G : Grid ι) (b : Coeffs ι) (act : Node ι → Prop) [DecidablePred act]
    (y : Node ι → ℝ) (r : Node ι) : ℝ :=
  gDiag G b act r * y r + ∑ s, lower G b act r s / SD G b act s * gDiag G b act r * y s

/-- `Gᵀ z`. -/
noncomputable def backward (G : Grid ι) (b : Coeffs ι) (act : Node ι → Prop) [DecidablePred act]
    (z : Node ι → ℝ) (s : Node ι) : ℝ :=
  gDiag G b act s * z s + ∑ r, lower G b act r s / SD G b act s * gDiag G b act r * z r

theorem backward_eq (z : Node ι → ℝ) : backward G b act z =
    FSAI.lift (lower G b act) (SD G b act) fun r => gDiag G b act r * z r := by
  funext s
  unfold backward FSAI.lift
  rw [sum_div]
  congr 1
  exact sum_congr rfl fun r _ => by ring

/-- `G` and `Gᵀ` are transposes of each other. -/
theorem forward_backward (y z : Node ι → ℝ) :
    ∑ s, backward G b act z s * y s = ∑ r, z r * forward G b act y r := by
  simp only [backward, forward, add_mul, mul_add, sum_mul, mul_sum, sum_add_distrib]
  rw [sum_comm (f := fun s r => lower G b act r s / SD G b act s * gDiag G b act r * z r * y s)]
  congr 1
  · exact sum_congr rfl fun r _ => by ring
  · exact sum_congr rfl fun r _ => sum_congr rfl fun s _ => by ring

theorem backward_supp (z : Node ι → ℝ) (s : Node ι) (hs : ¬act s) :
    backward G b act z s = 0 := by
  simp [backward, gDiag, lower, hs]

variable {r : Fin 3 → Fin 3 → ι → ℝ} {a : Coeffs ι} {Λ : ℝ}

/-- `G S A Gᵀ ≤ Λ`, given the cell bound for the velocities supported on the unknowns. -/
theorem form_backward_le_of (hU : Unknowns G act) (ha : a.Nonneg) (hab : a.Le b)
    (hr : Admissible r) (h4 : 4 ≤ Λ)
    (hC : ∀ X : Node ι → ℝ, (∀ n, ¬act n → X n = 0) → CellBound G a b X Λ)
    (hD : ∀ s, 0 < SD G b act s)
    (hp : ∀ s, act s → 0 < pivotSum (lower G b act) (SD G b act) s) (z : Node ι → ℝ) :
    form G r a (backward G b act z) (backward G b act z) ≤ Λ * ∑ s, z s ^ 2 := by
  have hb := ha.of_le hab
  have hs := backward_supp (G := G) (b := b) (act := act) z
  have h1 := form_le_lap_of hU hs ha hab hr h4 (hC _ hs)
  have h1' := quad_eq (b := b) hU hs 1
  simp only [one_mul] at h1'
  have h2 := quad_lift_le (lower_nonneg (G := G) (act := act) hb) hD (exc_nonneg hb)
    (exc_le_quad hU hb) fun r => gDiag G b act r * z r
  rw [← backward_eq] at h2
  have h1'' : quad (lower G b act) (SD G b act) (exc G b act) (backward G b act z) = _ := h1'
  rw [h1''] at h2
  have h3 : ∑ s, pivotSum (lower G b act) (SD G b act) s * (gDiag G b act s * z s) ^ 2 ≤
      ∑ s, z s ^ 2 := by
    refine sum_le_sum fun s _ => ?_
    by_cases hs : act s
    · have := hp s hs
      simp only [gDiag, hs, ite_true]
      rw [mul_pow, inv_pow, Real.sq_sqrt this.le, ← mul_assoc, mul_inv_cancel₀ this.ne', one_mul]
    · simp only [gDiag, hs, ite_false, zero_mul]
      nlinarith [sq_nonneg (z s)]
  nlinarith [mul_le_mul_of_nonneg_left (h2.trans (mul_le_mul_of_nonneg_left h3 zero_le_two))
    (by linarith : 0 ≤ Λ / 2)]

/-- `G S A Gᵀ ≤ Λ` for `Λ ≥ 4` and `6 γ ≤ Λ (γ + 4/3 η)`. -/
theorem form_backward_le (hU : Unknowns G act) (ha : a.Nonneg) (hab : a.Le b) (hr : Admissible r)
    (h4 : 4 ≤ Λ) (hΛ : ∀ i, 6 * b.g i ≤ Λ * b.normal i) (hD : ∀ s, 0 < SD G b act s)
    (hp : ∀ s, act s → 0 < pivotSum (lower G b act) (SD G b act) s) (z : Node ι → ℝ) :
    form G r a (backward G b act z) (backward G b act z) ≤ Λ * ∑ s, z s ^ 2 :=
  form_backward_le_of hU ha hab hr h4 (fun _ _ => cellBound ha hab h4 hΛ) hD hp z

/-- `S A X` on the unknowns: the residual times the control volume, zero in the other rows. -/
noncomputable def applySA (G : Grid ι) (r : Fin 3 → Fin 3 → ι → ℝ) (a : Coeffs ι)
    (act : Node ι → Prop) [DecidablePred act] (X : Node ι → ℝ) (n : Node ι) : ℝ :=
  if act n then G.cv n.1 n.2 * row G r a X n.1 n.2 else 0

/-- **FSAI bound from the cell bound.** Every eigenvalue of `M A`, with `M = Gᵀ G S`, is at most
`Λ ≥ 4` if the cell terms satisfy `CellBound` for the velocities supported on the unknowns. The
diagonals and pivots of the unknowns must be positive. -/
theorem eigenvalue_le_of (hU : Unknowns G act) (ha : a.Nonneg) (hab : a.Le b) (hr : Admissible r)
    (h4 : 4 ≤ Λ) (hC : ∀ X : Node ι → ℝ, (∀ n, ¬act n → X n = 0) → CellBound G a b X Λ)
    (hD : ∀ s, 0 < SD G b act s)
    (hp : ∀ s, act s → 0 < pivotSum (lower G b act) (SD G b act) s) {μ : ℝ}
    (hX : ∀ s, ¬act s → X s = 0) (hne : X ≠ 0)
    (h : ∀ s, backward G b act (forward G b act (applySA G r a act X)) s = μ * X s) : μ ≤ Λ := by
  set y := applySA G r a act X with hy
  set z := forward G b act y with hz
  have e1 : ∀ X' : Node ι → ℝ, (∀ s, ¬act s → X' s = 0) → form G r a X X' = ∑ s, X' s * y s := by
    intro X' hX'
    rw [← energy, Fintype.sum_prod_type]
    refine sum_congr rfl fun c _ => sum_congr rfl fun i _ => ?_
    by_cases hs : act (c, i)
    · simp only [hy, applySA, hs, ite_true]; ring
    · rw [hX' _ hs]; ring
  have e2 : ∑ s, z s ^ 2 = μ * ∑ s, X s * y s := by
    have := forward_backward (G := G) (b := b) (act := act) y z
    rw [← hz] at this
    simp only [h] at this
    rw [mul_sum]
    calc ∑ s, z s ^ 2 = ∑ s, z s * z s := sum_congr rfl fun s _ => by ring
      _ = _ := this.symm
      _ = _ := sum_congr rfl fun s _ => by ring
  have e3 : form G r a (backward G b act z) (backward G b act z) = μ ^ 2 * ∑ s, X s * y s := by
    have hB : backward G b act z = fun s => μ * X s := funext h
    have hs : ∀ s, ¬act s → μ * X s = 0 := fun s hs => by rw [hX s hs, mul_zero]
    have h1 := e1 _ hs
    rw [form_symm hU hX hs] at h1
    -- `form` is linear in its second velocity
    have h2 : ∀ Y : Node ι → ℝ, form G r a Y (fun s => μ * X s) = μ * form G r a Y X := by
      intro Y
      rw [← energy, ← energy, mul_sum]
      refine sum_congr rfl fun c _ => ?_
      rw [mul_sum]
      exact sum_congr rfl fun i _ => by ring
    rw [hB, h2, h1, pow_two, mul_assoc]
    congr 1
    rw [mul_sum]
    exact sum_congr rfl fun s _ => by ring
  have h5 := form_backward_le_of hU ha hab hr h4 hC hD hp z
  rw [e3, show μ ^ 2 * ∑ s, X s * y s = μ * ∑ s, z s ^ 2 by rw [e2]; ring] at h5
  rcases (sum_nonneg fun s _ => sq_nonneg (z s) : 0 ≤ ∑ s, z s ^ 2).eq_or_lt with h0 | h0
  · have hz0 : ∀ s, z s = 0 := fun s => by
      have := (sum_eq_zero_iff_of_nonneg fun s _ => sq_nonneg (z s)).mp h0.symm s (mem_univ s)
      simpa using this
    obtain ⟨s, hs⟩ := Function.ne_iff.mp hne
    have := h s
    have hb0 : backward G b act z s = 0 := by simp [backward, hz0]
    rw [hb0] at this
    rcases mul_eq_zero.mp this.symm with h6 | h6
    · rw [h6]; linarith
    · exact absurd h6 hs
  · exact le_of_mul_le_mul_right h5 h0

/-- **FSAI bound in terms of the penalty.** Every eigenvalue of `M A`, with `M = Gᵀ G S`, is at most
`Λ` if `Λ ≥ 4` and `6 γ ≤ Λ (γ + 4/3 η)` in every cell. The diagonals and pivots of the unknowns must
be positive. -/
theorem eigenvalue_le (hU : Unknowns G act) (ha : a.Nonneg) (hab : a.Le b) (hr : Admissible r)
    (h4 : 4 ≤ Λ) (hΛ : ∀ i, 6 * b.g i ≤ Λ * b.normal i) (hD : ∀ s, 0 < SD G b act s)
    (hp : ∀ s, act s → 0 < pivotSum (lower G b act) (SD G b act) s) {μ : ℝ}
    (hX : ∀ s, ¬act s → X s = 0) (hne : X ≠ 0)
    (h : ∀ s, backward G b act (forward G b act (applySA G r a act X)) s = μ * X s) : μ ≤ Λ :=
  eigenvalue_le_of hU ha hab hr h4 (fun _ _ => cellBound ha hab h4 hΛ) hD hp hX hne h

/-- **`λmax(M A) ≤ 4` for FSAI without the third component.** If no `(2, i)` is an unknown, the
penalty does not enter the bound. This is the 2D operator on any wrapped grid: a single cell layer in
the third direction, `s 2 = 1`, and no couplings across it (`FSAIPeriodic`). -/
theorem eigenvalue_le_four_planar (hU : Unknowns G act) (ha : a.Nonneg) (hab : a.Le b)
    (hr : Admissible r) (hz : ∀ i, ¬act (2, i)) (hD : ∀ s, 0 < SD G b act s)
    (hp : ∀ s, act s → 0 < pivotSum (lower G b act) (SD G b act) s) {μ : ℝ}
    (hX : ∀ s, ¬act s → X s = 0) (hne : X ≠ 0)
    (h : ∀ s, backward G b act (forward G b act (applySA G r a act X)) s = μ * X s) : μ ≤ 4 :=
  eigenvalue_le_of hU ha hab hr le_rfl
    (fun _ hY => cellBound_planar ha hab le_rfl fun i => hY _ (hz i)) hD hp hX hne h

/-- **`λmax(M A) ≤ 6` for FSAI in 3D**, under the conditions of the Jacobi bound and positive
pivots. -/
theorem eigenvalue_le_six (hU : Unknowns G act) (ha : a.Nonneg) (hab : a.Le b) (hr : Admissible r)
    (hD : ∀ s, 0 < SD G b act s)
    (hp : ∀ s, act s → 0 < pivotSum (lower G b act) (SD G b act) s) {μ : ℝ}
    (hX : ∀ s, ¬act s → X s = 0) (hne : X ≠ 0)
    (h : ∀ s, backward G b act (forward G b act (applySA G r a act X)) s = μ * X s) : μ ≤ 6 :=
  eigenvalue_le hU ha hab hr (by norm_num) (fun i => by
    have := (ha.of_le hab).e i; unfold Coeffs.normal; linarith) hD hp hX hne h

/-! ### The pivots -/

theorem sum_lower₀ (r : Node ι) : ∑ s, lower₀ G b r s = ∑ d, K G b r.1 d r.2 := by
  rw [Fintype.sum_prod_type, sum_eq_single r.1 (fun c' _ hc => by simp [lower₀, hc]) (by simp)]
  simp only [lower₀, ite_true]
  rw [sum_comm]
  exact sum_congr rfl fun d _ => by simp

theorem sum_upper₀ (r : Node ι) : ∑ q, lower₀ G b q r = ∑ d, K G b r.1 d (G.s d r.2) := by
  rw [Fintype.sum_prod_type,
    sum_eq_single r.1 (fun c' _ hc => by simp [lower₀, Ne.symm hc]) (by simp)]
  simp only [lower₀, ite_true]
  rw [sum_comm]
  refine sum_congr rfl fun d _ => ?_
  rw [sum_eq_single (G.s d r.2) (fun i _ hi => ite_eq_right fun h => hi ?_) (by simp)]
  · simp
  · rw [h, G.s_b]

/-- The diagonal holds every coupling of its row. -/
theorem outer_nonneg (hb : b.Nonneg) (r : Node ι) :
    0 ≤ outer (lower G b act) (SD G b act) r := by
  by_cases hr : act r
  swap
  · simp [outer, lower, SD, hr]
  have n0 : ∀ r s : Node ι, 0 ≤ lower₀ G b r s := fun r s => by
    unfold lower₀; split_ifs
    · exact sum_nonneg fun d _ => by split_ifs <;> [exact K_nonneg hb _ _ _; exact le_rfl]
    · exact le_rfl
  have m0 : ∀ r s : Node ι, lower G b act r s ≤ lower₀ G b r s := fun r s => by
    unfold lower; split_ifs
    · exact le_rfl
    · exact n0 r s
  have s1 : ∑ s, lower G b act r s ≤ _ := (sum_le_sum fun s _ => m0 r s).trans_eq (sum_lower₀ r)
  have s2 : ∑ q, lower G b act q r ≤ _ := (sum_le_sum fun q _ => m0 q r).trans_eq (sum_upper₀ r)
  have h1 : 0 ≤ G.cv r.1 r.2 * b.f r.1 r.2 := mul_nonneg (G.cv_pos _ _).le (hb.f _ _)
  have h2 := cv_mul_diag (G := G) (a := b) r.1 r.2
  rw [sum_add_distrib] at h2
  simp only [outer, SD, hr, ite_true, h2]
  linarith

/-- **Closed form of the pivot**, for three distinct lower neighbors that are unknowns:
`d - aW²/dW - aS²/dS - aB²/dB` with `a = K G b c d i`. A neighbor that is no unknown drops out. -/
theorem pivotSum_closed {c : Fin 3} {i : ι} (hi : act (c, i))
    (inj : Function.Injective fun d => G.b d i) :
    pivotSum (lower G b act) (SD G b act) (c, i) =
      SD G b act (c, i) -
        ∑ d, if act (c, G.b d i) then K G b c d i ^ 2 / SD G b act (c, G.b d i) else 0 := by
  have h1 : ∀ j, lower₀ G b (c, i) (c, j) = ∑ d, if j = G.b d i then K G b c d i else 0 :=
    fun j => by simp [lower₀]
  have h2 : ∀ d, lower₀ G b (c, i) (c, G.b d i) = K G b c d i := fun d => by
    rw [h1, sum_eq_single d (fun d' _ hd => ite_eq_right fun h => hd (inj h).symm) (by simp)]
    simp
  unfold pivotSum
  congr 1
  rw [Fintype.sum_prod_type,
    sum_eq_single c (fun c' _ hc => sum_eq_zero fun j _ => by simp [lower, lower₀, hc]) (by simp)]
  have h3 := sum_image (s := univ) (g := fun d => G.b d i)
    (f := fun j => lower G b act (c, i) (c, j) ^ 2 / SD G b act (c, j)) (fun d _ d' _ h => inj h)
  rw [← sum_subset (subset_univ (univ.image fun d => G.b d i)) fun j _ hj => ?_, h3]
  · refine sum_congr rfl fun d _ => ?_
    by_cases h : act (c, G.b d i) <;> simp [lower, hi, h, h2]
  · have : lower₀ G b (c, i) (c, j) = 0 := by
      rw [h1]
      exact sum_eq_zero fun d _ => ite_eq_right fun h =>
        hj (mem_image.mpr ⟨d, mem_univ d, h.symm⟩)
    simp [lower, this]

/-- **Zero pivots in 3D.** The pivot of `r` is zero iff no unknown is coupled to `r` from the east,
north or top, `r` has no entry from a wall, a prescribed or eliminated neighbor or the free surface,
and every lower neighbor `r` couples to has that coupling as its whole diagonal. -/
theorem pivot_eq_zero_iff (hb : b.Nonneg) (hD : ∀ s, 0 < SD G b act s) (r : Node ι) :
    pivotSum (lower G b act) (SD G b act) r = 0 ↔
      (∀ q, lower G b act q r = 0) ∧ outer (lower G b act) (SD G b act) r = 0 ∧
        ∀ s, lower G b act r s ≠ 0 → SD G b act s = lower G b act r s :=
  pivotSum_eq_zero_iff (lower_nonneg hb) hD (outer_nonneg hb) r

/-- A zero pivot means a singular operator: the positive semidefinite form of `S A` vanishes on a
nonzero velocity supported on the unknowns. -/
theorem operator_singular (hU : Unknowns G act) (ha : a.Nonneg) (hab : a.Le b) (hr : Admissible r)
    (hD : ∀ s, 0 < SD G b act s) {n : Node ι} (hn : act n)
    (h : pivotSum (lower G b act) (SD G b act) n = 0) :
    ∃ X : Node ι → ℝ, X ≠ 0 ∧ (∀ s, ¬act s → X s = 0) ∧ form G r a X X = 0 := by
  have hb := ha.of_le hab
  obtain ⟨h1, h2⟩ := quad_of_pivot_zero (lower_nonneg hb) hD (exc_nonneg hb) (exc_le_quad hU hb) h
  have supp : ∀ s, ¬act s → FSAI.lift (lower G b act) (SD G b act) (Pi.single n 1) s = 0 := by
    intro s hs
    have : s ≠ n := fun e => hs (e ▸ hn)
    simp [FSAI.lift, lower, hs, this]
  refine ⟨_, h2, supp, le_antisymm ?_ (form_nonneg hU supp ha hr)⟩
  have h3 := form_le_lap hU supp ha hab hr (Λ := 6) (by norm_num) fun i => by
    have := hb.e i; unfold Coeffs.normal; linarith
  have h4 := quad_eq (b := b) hU supp 1
  simp only [one_mul] at h4
  have h5 : quad (lower G b act) (SD G b act) (exc G b act) _ = _ := h4
  rw [h5] at h1
  linarith

end JustRelax.FSAIBound3D
