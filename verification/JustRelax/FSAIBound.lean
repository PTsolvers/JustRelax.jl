module

public import JustRelax.FSAI
public import JustRelax.Operator

@[expose] public section

/-!
`λmax(M A) ≤ 4` for the FSAI preconditioner `M = Gᵀ G S` of `src/preconditioner/fsai.jl` and the 2D
momentum operator of `JustRelax.Operator`.

A `Node` is an interior velocity node: `inl (k, j)` is `Vx` at x-node `k + 1` and cell `j`, and
`inr (i, l)` is `Vy` at cell `i` and y-node `l + 1`. `act` marks the nodes that are unknowns, neither
prescribed nor eliminated. The factor is built, as in `fsai_factor!`, from the diagonal `SD` and the
couplings `aW`, `aS` of the coefficients `b`, which bound the coefficients `a` of the operator.

The proof has two steps. A symmetric positive semidefinite form is at most twice the sum of its `Vx`
and `Vy` parts, and each part of the operator is bounded by a form `D + E - L - Lᵀ` for which
`FSAI.quad_lift_le` gives another factor of two.
-/
namespace JustRelax.FSAIBound

open JustRelax.Grid JustRelax.Operator JustRelax.FSAI Finset

/-- Interior velocity nodes. -/
abbrev Node (N M : ℕ) := (Fin N × Fin (M + 1)) ⊕ (Fin (N + 1) × Fin M)

variable {N M : ℕ}

/-- `Vx` of a vector on the nodes, zero on the walls. -/
def uOf (X : Node N M → ℝ) : ℕ → ℕ → ℝ
  | 0, _ => 0
  | k + 1, j => if h : k < N ∧ j < M + 1 then X (.inl (⟨k, h.1⟩, ⟨j, h.2⟩)) else 0

/-- `Vy` of a vector on the nodes, zero on the walls. -/
def vOf (X : Node N M → ℝ) (i : ℕ) : ℕ → ℝ
  | 0 => 0
  | l + 1 => if h : i < N + 1 ∧ l < M then X (.inr (⟨i, h.1⟩, ⟨l, h.2⟩)) else 0

theorem closed_of (X : Node N M → ℝ) : Closed N M (uOf X) (vOf X) :=
  ⟨fun _ => rfl, fun j => by simp [uOf], fun _ => rfl, fun i => by simp [vOf]⟩

@[simp] theorem uOf_node (X : Node N M → ℝ) (k : Fin N) (j : Fin (M + 1)) :
    uOf X (k + 1) j = X (.inl (k, j)) := by
  simp only [uOf, k.2, j.2, and_self, dite_true, Fin.eta]

@[simp] theorem vOf_node (X : Node N M → ℝ) (i : Fin (N + 1)) (l : Fin M) :
    vOf X i (l + 1) = X (.inr (i, l)) := by
  simp only [vOf, i.2, l.2, and_self, dite_true, Fin.eta]

variable (x y : ℕ → ℝ) (b : Coeffs) (act : Node N M → Prop) [DecidablePred act]

/-- `S D`: `fsai_diagonal!`. Rows without an unknown have an infinite diagonal there, which removes
their couplings; here `lower` removes them. -/
noncomputable def SD : Node N M → ℝ
  | .inl (k, j) => if act (.inl (k, j)) then cdist x k * width y j * diagX x y M b k j else 1
  | .inr (i, l) => if act (.inr (i, l)) then width x i * cdist y l * diagY x y N b i l else 1

/-- `aW` and `aS` of `fsai_factor!` as a matrix, before masking. -/
noncomputable def lower₀ : Node N M → Node N M → ℝ
  | .inl (k, j), .inl (k', j') =>
    (if j' = j then (if (k' : ℕ) + 1 = k then
      width y j * ((b.g k j + 4 / 3 * b.e k j) / width x k) else 0) else 0) +
    (if k' = k then (if (j' : ℕ) + 1 = j then
      cdist x k * (b.h (k + 1) j / cdist y j') else 0) else 0)
  | .inr (i, l), .inr (i', l') =>
    (if l' = l then (if (i' : ℕ) + 1 = i then
      cdist y l * (b.h i (l + 1) / cdist x i') else 0) else 0) +
    (if i' = i then (if (l' : ℕ) + 1 = l then
      width x i * ((b.g i l + 4 / 3 * b.e i l) / width y l) else 0) else 0)
  | _, _ => 0

/-- `aW` and `aS` of `fsai_factor!` as a matrix, without the couplings to rows that hold no unknown. -/
noncomputable def lower (r s : Node N M) : ℝ := if act r ∧ act s then lower₀ x y b r s else 0

/-- The wall entries of `S D`. No-slip walls count them twice in the operator. -/
noncomputable def excess : Node N M → ℝ
  | .inl (k, j) => cdist x k * ((if (j : ℕ) = 0 then b.h (k + 1) 0 / width y 0 else 0) +
      (if (j : ℕ) = M then b.h (k + 1) (M + 1) / width y M else 0))
  | .inr (i, l) => cdist y l * ((if (i : ℕ) = 0 then b.h 0 (l + 1) / width x 0 else 0) +
      (if (i : ℕ) = N then b.h (N + 1) (l + 1) / width x N else 0))

/-! ### Sums over nodes -/

theorem sum_lower_fin (n : ℕ) (f : ℕ → ℕ → ℝ) :
    ∑ s : Fin n, ∑ r : Fin n, (if (s : ℕ) + 1 = r then f r s else 0) =
      ∑ l ∈ range (n - 1), f (l + 1) l := by
  cases n with
  | zero => simp
  | succ n =>
    rw [Fin.sum_univ_castSucc]
    have h0 : ∑ r : Fin (n + 1), (if ((Fin.last n : Fin (n + 1)) : ℕ) + 1 = r then
        f r (Fin.last n : Fin (n + 1)) else 0) = 0 :=
      sum_eq_zero fun r _ => ite_eq_right (by have := r.2; simp; omega)
    rw [h0, add_zero, Nat.add_sub_cancel, ← Fin.sum_univ_eq_sum_range (fun l => f (l + 1) l)]
    refine sum_congr rfl fun s _ => ?_
    rw [sum_eq_single s.succ]
    · simp
    · intro r _ hr
      refine ite_eq_right fun h => hr (Fin.ext ?_)
      simp at h ⊢; omega
    · simp

/-- Couplings between nodes on both sides of a cell, with zero wall values. -/
theorem sum_cells (c G : ℕ → ℝ) (h0 : G 0 = 0) (h1 : G (N + 1) = 0) :
    ∑ l ∈ range (N - 1), c (l + 1) * (G (l + 1 + 1) * G (l + 1)) =
      ∑ i ∈ range (N + 1), c i * (G (i + 1) * G i) := by
  cases N with
  | zero => simp [h0]
  | succ n =>
    rw [sum_range_succ, h1, sum_range_succ' _ n, h0]
    simp

theorem sum_pairs (p q : ℕ) (F : ℕ → ℕ → ℕ → ℝ) :
    ∑ s : Fin p, ∑ t : Fin q, ∑ r : Fin p, ∑ t' : Fin q,
        (if t = t' then (if (s : ℕ) + 1 = r then F r s t' else 0) else 0) =
      ∑ t ∈ range q, ∑ l ∈ range (p - 1), F (l + 1) l t := by
  simp only [sum_ite_eq, mem_univ, ite_true]
  rw [sum_comm, ← Fin.sum_univ_eq_sum_range fun t => ∑ l ∈ range (p - 1), F (l + 1) l t]
  exact sum_congr rfl fun t _ => sum_lower_fin p fun r s => F r s t

theorem sum_pairs' (p q : ℕ) (F : ℕ → ℕ → ℕ → ℝ) :
    ∑ t : Fin q, ∑ s : Fin p, ∑ t' : Fin q, ∑ r : Fin p,
        (if t = t' then (if (s : ℕ) + 1 = r then F r s t' else 0) else 0) =
      ∑ t ∈ range q, ∑ l ∈ range (p - 1), F (l + 1) l t := by
  rw [← sum_pairs, sum_comm]
  exact sum_congr rfl fun s _ => sum_congr rfl fun t _ => sum_comm

variable {x y b act}

/-- The coupling term of `quad` over cells and vertices. -/
theorem cross_eq {X : Node N M → ℝ} (hX : ∀ r, ¬act r → X r = 0) :
    ∑ s, X s * ∑ r, lower x y b act r s * X r =
      ∑ i ∈ range (N + 1), ∑ j ∈ range (M + 1),
          (width y j * ((b.g i j + 4 / 3 * b.e i j) / width x i * (uOf X (i + 1) j * uOf X i j)) +
            width x i * ((b.g i j + 4 / 3 * b.e i j) / width y j * (vOf X i (j + 1) * vOf X i j))) +
        ∑ k ∈ range N, ∑ l ∈ range M,
          (cdist x k * (b.h (k + 1) (l + 1) / cdist y l *
              (uOf X (k + 1) (l + 1) * uOf X (k + 1) l)) +
            cdist y l * (b.h (k + 1) (l + 1) / cdist x k *
              (vOf X (k + 1) (l + 1) * vOf X k (l + 1)))) := by
  have e0 : ∀ s r, X s * (lower x y b act r s * X r) = X s * (lower₀ x y b r s * X r) := by
    intro s r
    by_cases hr : act r
    · by_cases hs : act s
      · simp [lower, hr, hs]
      · simp [hX s hs]
    · simp [hX r hr]
  simp only [mul_sum, e0]
  simp only [Fintype.sum_sum_type, Fintype.sum_prod_type]
  have zero1 : ∀ p q, lower₀ x y b (.inr p : Node N M) (.inl q) = 0 := fun _ _ => rfl
  have zero2 : ∀ p q, lower₀ x y b (.inl p : Node N M) (.inr q) = 0 := fun _ _ => rfl
  simp only [zero1, zero2, zero_mul, mul_zero, sum_const_zero, add_zero, zero_add]
  have hU : ∑ k' : Fin N, ∑ j' : Fin (M + 1), ∑ k : Fin N, ∑ j : Fin (M + 1),
        X (.inl (k', j')) * (lower₀ x y b (.inl (k, j)) (.inl (k', j')) * X (.inl (k, j))) =
      ∑ i ∈ range (N + 1), ∑ j ∈ range (M + 1),
          width y j * ((b.g i j + 4 / 3 * b.e i j) / width x i * (uOf X (i + 1) j * uOf X i j)) +
        ∑ k ∈ range N, ∑ l ∈ range M, cdist x k * (b.h (k + 1) (l + 1) / cdist y l *
          (uOf X (k + 1) (l + 1) * uOf X (k + 1) l)) := by
    have t : ∀ (k' : Fin N) (j' : Fin (M + 1)) (k : Fin N) (j : Fin (M + 1)),
        X (.inl (k', j')) * (lower₀ x y b (.inl (k, j)) (.inl (k', j')) * X (.inl (k, j))) =
          (if j' = j then (if (k' : ℕ) + 1 = k then width y j * ((b.g k j + 4 / 3 * b.e k j) /
              width x k * (uOf X (k + 1) j * uOf X (k' + 1) j)) else 0) else 0) +
          (if k' = k then (if (j' : ℕ) + 1 = j then cdist x k * (b.h (k + 1) j / cdist y j' *
              (uOf X (k + 1) j * uOf X (k + 1) j')) else 0) else 0) := by
      intro k' j' k j
      simp only [lower₀]
      by_cases h1 : j' = j
      · by_cases h2 : k' = k
        · subst h1 h2; simp
        · subst h1
          simp only [h2, ite_true, ite_false, add_zero, uOf_node]
          split_ifs <;> ring
      · by_cases h2 : k' = k
        · subst h2
          simp only [h1, ite_true, ite_false, zero_add, uOf_node]
          split_ifs <;> ring
        · simp [h1, h2]
    simp only [t, sum_add_distrib]
    congr 1
    · rw [sum_pairs N (M + 1) fun r s t => width y t * ((b.g r t + 4 / 3 * b.e r t) / width x r *
        (uOf X (r + 1) t * uOf X (s + 1) t)), sum_comm (s := range (N + 1))]
      refine sum_congr rfl fun j _ => ?_
      have := sum_cells (N := N) (fun i => width y j * ((b.g i j + 4 / 3 * b.e i j) / width x i))
        (fun i => uOf X i j) rfl ((closed_of X).e j)
      simp only [mul_assoc] at this ⊢
      exact this
    · exact sum_pairs' (M + 1) N fun r s t => cdist x t * (b.h (t + 1) r / cdist y s *
        (uOf X (t + 1) r * uOf X (t + 1) s))
  have hV : ∑ i' : Fin (N + 1), ∑ l' : Fin M, ∑ i : Fin (N + 1), ∑ l : Fin M,
        X (.inr (i', l')) * (lower₀ x y b (.inr (i, l)) (.inr (i', l')) * X (.inr (i, l))) =
      ∑ i ∈ range (N + 1), ∑ j ∈ range (M + 1),
          width x i * ((b.g i j + 4 / 3 * b.e i j) / width y j * (vOf X i (j + 1) * vOf X i j)) +
        ∑ k ∈ range N, ∑ l ∈ range M, cdist y l * (b.h (k + 1) (l + 1) / cdist x k *
          (vOf X (k + 1) (l + 1) * vOf X k (l + 1))) := by
    have t : ∀ (i' : Fin (N + 1)) (l' : Fin M) (i : Fin (N + 1)) (l : Fin M),
        X (.inr (i', l')) * (lower₀ x y b (.inr (i, l)) (.inr (i', l')) * X (.inr (i, l))) =
          (if i' = i then (if (l' : ℕ) + 1 = l then width x i * ((b.g i l + 4 / 3 * b.e i l) /
              width y l * (vOf X i (l + 1) * vOf X i (l' + 1))) else 0) else 0) +
          (if l' = l then (if (i' : ℕ) + 1 = i then cdist y l * (b.h i (l + 1) / cdist x i' *
              (vOf X i (l + 1) * vOf X i' (l + 1))) else 0) else 0) := by
      intro i' l' i l
      simp only [lower₀]
      by_cases h1 : l' = l
      · by_cases h2 : i' = i
        · subst h1 h2; simp
        · subst h1
          simp only [h2, ite_true, ite_false, add_zero, zero_add, vOf_node]
          split_ifs <;> ring
      · by_cases h2 : i' = i
        · subst h2
          simp only [h1, ite_true, ite_false, zero_add, add_zero, vOf_node]
          split_ifs <;> ring
        · simp [h1, h2]
    simp only [t, sum_add_distrib]
    congr 1
    · rw [sum_pairs' M (N + 1) fun r s t => width x t * ((b.g t r + 4 / 3 * b.e t r) / width y r *
        (vOf X t (r + 1) * vOf X t (s + 1)))]
      refine sum_congr rfl fun i _ => ?_
      have := sum_cells (N := M) (fun j => width x i * ((b.g i j + 4 / 3 * b.e i j) / width y j))
        (fun j => vOf X i j) rfl ((closed_of X).n i)
      simp only [mul_assoc] at this ⊢
      exact this
    · rw [sum_pairs (N + 1) M fun r s t => cdist y t * (b.h r (t + 1) / cdist x s *
        (vOf X r (t + 1) * vOf X s (t + 1))), sum_comm]
      rfl
  rw [hU, hV]
  simp only [sum_add_distrib]
  ring

/-- The wall terms of `D` over nodes. -/
theorem excess_eq (X : Node N M → ℝ) :
    ∑ r, excess x y b r * X r ^ 2 =
      ∑ k ∈ range N, cdist x k * (b.h (k + 1) 0 / width y 0 * uOf X (k + 1) 0 ^ 2 +
          b.h (k + 1) (M + 1) / width y M * uOf X (k + 1) M ^ 2) +
        ∑ l ∈ range M, cdist y l * (b.h 0 (l + 1) / width x 0 * vOf X 0 (l + 1) ^ 2 +
          b.h (N + 1) (l + 1) / width x N * vOf X N (l + 1) ^ 2) := by
  have ends : ∀ (K : ℕ) (c p q : ℝ) (f : ℕ → ℝ), ∑ j : Fin (K + 1),
      c * ((if (j : ℕ) = 0 then p else 0) + (if (j : ℕ) = K then q else 0)) * f j =
        c * (p * f 0 + q * f K) := by
    intro K c p q f
    rw [Fin.sum_univ_eq_sum_range fun j =>
      c * ((if j = 0 then p else 0) + (if j = K then q else 0)) * f j]
    simp only [mul_add, add_mul, sum_add_distrib, mul_ite, ite_mul, mul_zero, zero_mul, sum_ite_eq',
      mem_range, Nat.succ_pos, Nat.lt_succ_self, ite_true]
    ring
  rw [Fintype.sum_sum_type, Fintype.sum_prod_type, Fintype.sum_prod_type]
  congr 1
  · rw [← Fin.sum_univ_eq_sum_range fun k => cdist x k * (b.h (k + 1) 0 / width y 0 *
      uOf X (k + 1) 0 ^ 2 + b.h (k + 1) (M + 1) / width y M * uOf X (k + 1) M ^ 2)]
    refine sum_congr rfl fun k _ => ?_
    rw [← ends M _ _ _ fun j => uOf X (k + 1) j ^ 2]
    exact sum_congr rfl fun j _ => by rw [uOf_node]; rfl
  · rw [sum_comm, ← Fin.sum_univ_eq_sum_range fun l => cdist y l * (b.h 0 (l + 1) / width x 0 *
      vOf X 0 (l + 1) ^ 2 + b.h (N + 1) (l + 1) / width x N * vOf X N (l + 1) ^ 2)]
    refine sum_congr rfl fun l _ => ?_
    rw [← ends N _ _ _ fun i => vOf X i (l + 1) ^ 2]
    exact sum_congr rfl fun i _ => by rw [vOf_node]; rfl

/-- `pair` over nodes. -/
theorem pair_eq (X : Node N M → ℝ) (p q : ℕ → ℕ → ℝ) :
    pair x y N M (uOf X) (vOf X) p q = ∑ r : Node N M, X r * (match r with
      | .inl (k, j) => cdist x k * width y j * p k j
      | .inr (i, l) => width x i * cdist y l * q i l) := by
  rw [pair, Fintype.sum_sum_type, Fintype.sum_prod_type, Fintype.sum_prod_type]
  congr 1
  · rw [sum_comm, ← Fin.sum_univ_eq_sum_range fun k => ∑ j ∈ range (M + 1),
      cdist x k * width y j * (uOf X (k + 1) j * p k j)]
    refine sum_congr rfl fun k _ => ?_
    rw [← Fin.sum_univ_eq_sum_range fun j => cdist x k * width y j * (uOf X (k + 1) j * p k j)]
    exact sum_congr rfl fun j _ => by rw [uOf_node]; ring
  · rw [← Fin.sum_univ_eq_sum_range fun i => ∑ l ∈ range M,
      width x i * cdist y l * (vOf X i (l + 1) * q i l)]
    refine sum_congr rfl fun i _ => ?_
    rw [← Fin.sum_univ_eq_sum_range fun l => width x i * cdist y l * (vOf X i (l + 1) * q i l)]
    exact sum_congr rfl fun l _ => by rw [vOf_node]; ring

/-- `excess` of the unknowns. -/
noncomputable def exc (x y : ℕ → ℝ) (b : Coeffs) (act : Node N M → Prop) [DecidablePred act]
    (r : Node N M) : ℝ := if act r then excess x y b r else 0

/-- The form `D + t E - L - Lᵀ` of the factor as a sum of squares of differences. -/
theorem quad_eq (hx : StrictNodes x (N + 1)) (hy : StrictNodes y (M + 1)) {X : Node N M → ℝ}
    (hX : ∀ r, ¬act r → X r = 0) (t : ℝ) :
    quad (lower x y b act) (SD x y b act) (fun r => t * exc x y b act r) X =
      ∑ i ∈ range (N + 1), ∑ j ∈ range (M + 1),
          (width y j * ((b.g i j + 4 / 3 * b.e i j) / width x i * (uOf X (i + 1) j - uOf X i j) ^ 2) +
            width x i * ((b.g i j + 4 / 3 * b.e i j) / width y j *
              (vOf X i (j + 1) - vOf X i j) ^ 2)) +
        ∑ k ∈ range N, ∑ l ∈ range M,
          (cdist x k * (b.h (k + 1) (l + 1) / cdist y l *
              (uOf X (k + 1) (l + 1) - uOf X (k + 1) l) ^ 2) +
            cdist y l * (b.h (k + 1) (l + 1) / cdist x k *
              (vOf X (k + 1) (l + 1) - vOf X k (l + 1)) ^ 2)) +
        (1 + t) * (∑ k ∈ range N, cdist x k * (b.h (k + 1) 0 / width y 0 * uOf X (k + 1) 0 ^ 2 +
            b.h (k + 1) (M + 1) / width y M * uOf X (k + 1) M ^ 2) +
          ∑ l ∈ range M, cdist y l * (b.h 0 (l + 1) / width x 0 * vOf X 0 (l + 1) ^ 2 +
            b.h (N + 1) (l + 1) / width x N * vOf X N (l + 1) ^ 2)) +
        ∑ i ∈ range (N + 1), ∑ l ∈ range M,
          width x i * cdist y l * (b.c i (l + 1) * vOf X i (l + 1) ^ 2) := by
  have h1 : ∑ r, SD x y b act r * X r ^ 2 = pair x y N M (uOf X) (vOf X)
      (fun k j => diagX x y M b k j * uOf X (k + 1) j)
      (fun i l => diagY x y N b i l * vOf X i (l + 1)) := by
    rw [pair_eq]
    refine sum_congr rfl fun r _ => ?_
    by_cases hr : act r
    · rcases r with ⟨k, j⟩ | ⟨i, l⟩
      · simp only [SD, hr, ite_true, uOf_node]; ring
      · simp only [SD, hr, ite_true, vOf_node]; ring
    · rw [hX r hr]; ring
  have h2 : ∑ r, exc x y b act r * X r ^ 2 = ∑ r, excess x y b r * X r ^ 2 := by
    refine sum_congr rfl fun r _ => ?_
    by_cases hr : act r
    · simp [exc, hr]
    · simp [hX r hr]
  have h3 : ∑ r, (SD x y b act r + t * exc x y b act r) * X r ^ 2 =
      ∑ r, SD x y b act r * X r ^ 2 + t * ∑ r, exc x y b act r * X r ^ 2 := by
    rw [mul_sum, ← sum_add_distrib]
    exact sum_congr rfl fun r _ => by ring
  rw [quad, h3, h1, h2, cross_eq hX, excess_eq, diag_split hx hy (closed_of X)]
  have comb : ∀ (K L : ℕ) (F G H : ℕ → ℕ → ℝ), (∀ i j, F i j - 2 * G i j = H i j) →
      ∑ i ∈ range K, ∑ j ∈ range L, H i j =
        ∑ i ∈ range K, ∑ j ∈ range L, F i j - 2 * ∑ i ∈ range K, ∑ j ∈ range L, G i j := by
    intro K L F G H h
    simp only [mul_sum, ← sum_sub_distrib, h]
  rw [comb (N + 1) (M + 1) _ (fun i j =>
      width y j * ((b.g i j + 4 / 3 * b.e i j) / width x i * (uOf X (i + 1) j * uOf X i j)) +
        width x i * ((b.g i j + 4 / 3 * b.e i j) / width y j * (vOf X i (j + 1) * vOf X i j)))
      (fun i j => width y j * ((b.g i j + 4 / 3 * b.e i j) / width x i *
          (uOf X (i + 1) j - uOf X i j) ^ 2) +
        width x i * ((b.g i j + 4 / 3 * b.e i j) / width y j * (vOf X i (j + 1) - vOf X i j) ^ 2))
      (fun i j => sub_eq_iff_eq_add.mpr (by ring :
        width y j * ((b.g i j + 4 / 3 * b.e i j) / width x i * (uOf X (i + 1) j ^ 2 + uOf X i j ^ 2)) +
        width x i * ((b.g i j + 4 / 3 * b.e i j) / width y j * (vOf X i (j + 1) ^ 2 + vOf X i j ^ 2)) = _)),
    comb N M _ (fun k l => cdist x k * (b.h (k + 1) (l + 1) / cdist y l *
          (uOf X (k + 1) (l + 1) * uOf X (k + 1) l)) +
        cdist y l * (b.h (k + 1) (l + 1) / cdist x k * (vOf X (k + 1) (l + 1) * vOf X k (l + 1))))
      (fun k l => cdist x k * (b.h (k + 1) (l + 1) / cdist y l *
          (uOf X (k + 1) (l + 1) - uOf X (k + 1) l) ^ 2) +
        cdist y l * (b.h (k + 1) (l + 1) / cdist x k *
          (vOf X (k + 1) (l + 1) - vOf X k (l + 1)) ^ 2))
      (fun k l => sub_eq_iff_eq_add.mpr (by ring : cdist x k * (b.h (k + 1) (l + 1) / cdist y l *
          (uOf X (k + 1) (l + 1) ^ 2 + uOf X (k + 1) l ^ 2)) +
        cdist y l * (b.h (k + 1) (l + 1) / cdist x k *
          (vOf X (k + 1) (l + 1) ^ 2 + vOf X k (l + 1) ^ 2)) = _))]
  ring

/-! ### The bound -/

variable {r : Walls} {a : Coeffs}

theorem lower_nonneg (hx : StrictNodes x (N + 1)) (hy : StrictNodes y (M + 1)) (hb : b.Nonneg)
    (r s : Node N M) : 0 ≤ lower x y b act r s := by
  have px : ∀ i < N + 1, 0 ≤ width x i := fun i h => (width_pos hx h).le
  have py : ∀ j < M + 1, 0 ≤ width y j := fun j h => (width_pos hy h).le
  have cx : ∀ k < N, 0 ≤ cdist x k := fun k h => (cdist_pos hx (by omega)).le
  have cy : ∀ l < M, 0 ≤ cdist y l := fun l h => (cdist_pos hy (by omega)).le
  have hn : ∀ i j, 0 ≤ b.g i j + 4 / 3 * b.e i j := fun i j => by
    have := hb.g i j; have := hb.e i j; positivity
  unfold lower
  split_ifs
  · rcases r with ⟨k, j⟩ | ⟨i, l⟩ <;> rcases s with ⟨k', j'⟩ | ⟨i', l'⟩
    · simp only [lower₀]
      refine add_nonneg ?_ ?_ <;> split_ifs <;> try exact le_rfl
      · exact mul_nonneg (py _ j.2) (div_nonneg (hn _ _) (px _ (by omega)))
      · exact mul_nonneg (cx _ k.2) (div_nonneg (hb.h _ _) (cy _ (by omega)))
    · exact le_rfl
    · exact le_rfl
    · simp only [lower₀]
      refine add_nonneg ?_ ?_ <;> split_ifs <;> try exact le_rfl
      · exact mul_nonneg (cy _ l.2) (div_nonneg (hb.h _ _) (cx _ (by omega)))
      · exact mul_nonneg (px _ i.2) (div_nonneg (hn _ _) (py _ (by omega)))
  · exact le_rfl

theorem exc_nonneg (hx : StrictNodes x (N + 1)) (hy : StrictNodes y (M + 1)) (hb : b.Nonneg)
    (r : Node N M) : 0 ≤ exc x y b act r := by
  have px : ∀ i < N + 1, 0 ≤ width x i := fun i h => (width_pos hx h).le
  have py : ∀ j < M + 1, 0 ≤ width y j := fun j h => (width_pos hy h).le
  unfold exc
  split_ifs
  · rcases r with ⟨k, j⟩ | ⟨i, l⟩
    · refine mul_nonneg (cdist_pos hx (by omega)).le (add_nonneg ?_ ?_) <;> split_ifs <;>
        try exact le_rfl
      · exact div_nonneg (hb.h _ _) (py _ (by omega))
      · exact div_nonneg (hb.h _ _) (py _ (by omega))
    · refine mul_nonneg (cdist_pos hy (by omega)).le (add_nonneg ?_ ?_) <;> split_ifs <;>
        try exact le_rfl
      · exact div_nonneg (hb.h _ _) (px _ (by omega))
      · exact div_nonneg (hb.h _ _) (px _ (by omega))
  · exact le_rfl

/-- The matrix of the factor dominates the wall entries. -/
theorem exc_le_quad (hx : StrictNodes x (N + 1)) (hy : StrictNodes y (M + 1)) (hb : b.Nonneg)
    (X : Node N M → ℝ) :
    ∑ r, exc x y b act r * X r ^ 2 ≤ quad (lower x y b act) (SD x y b act) (fun _ => 0) X := by
  have px : ∀ {i}, i ∈ range (N + 1) → 0 < width x i := fun h => width_pos hx (mem_range.mp h)
  have py : ∀ {j}, j ∈ range (M + 1) → 0 < width y j := fun h => width_pos hy (mem_range.mp h)
  have cx : ∀ {k}, k ∈ range N → 0 < cdist x k := fun h =>
    cdist_pos hx (by have := mem_range.mp h; omega)
  have cy : ∀ {k}, k ∈ range M → 0 < cdist y k := fun h =>
    cdist_pos hy (by have := mem_range.mp h; omega)
  -- supported on the unknowns
  have supp : ∀ X : Node N M → ℝ, (∀ r, ¬act r → X r = 0) →
      ∑ r, exc x y b act r * X r ^ 2 ≤ quad (lower x y b act) (SD x y b act) (fun _ => 0) X := by
    intro X hX
    have h0 := quad_eq (b := b) hx hy hX 0
    simp only [zero_mul] at h0
    have h2 : ∑ r, exc x y b act r * X r ^ 2 = ∑ r, excess x y b r * X r ^ 2 := by
      refine sum_congr rfl fun r _ => ?_
      by_cases hr : act r
      · simp [exc, hr]
      · simp [hX r hr]
    rw [h0, h2, excess_eq]
    have c1 : 0 ≤ ∑ i ∈ range (N + 1), ∑ j ∈ range (M + 1),
          (width y j * ((b.g i j + 4 / 3 * b.e i j) / width x i * (uOf X (i + 1) j - uOf X i j) ^ 2) +
            width x i * ((b.g i j + 4 / 3 * b.e i j) / width y j *
              (vOf X i (j + 1) - vOf X i j) ^ 2)) :=
      sum_nonneg fun i hi => sum_nonneg fun j hj => by
        have := px hi; have := py hj; have := hb.g i j; have := hb.e i j
        positivity
    have c2 : 0 ≤ ∑ k ∈ range N, ∑ l ∈ range M,
          (cdist x k * (b.h (k + 1) (l + 1) / cdist y l *
              (uOf X (k + 1) (l + 1) - uOf X (k + 1) l) ^ 2) +
            cdist y l * (b.h (k + 1) (l + 1) / cdist x k *
              (vOf X (k + 1) (l + 1) - vOf X k (l + 1)) ^ 2)) :=
      sum_nonneg fun k hk => sum_nonneg fun l hl => by
        have := cx hk; have := cy hl; have := hb.h (k + 1) (l + 1)
        positivity
    have c3 : 0 ≤ ∑ i ∈ range (N + 1), ∑ l ∈ range M,
          width x i * cdist y l * (b.c i (l + 1) * vOf X i (l + 1) ^ 2) :=
      sum_nonneg fun i hi => sum_nonneg fun l hl => by
        have := px hi; have := cy hl; have := hb.c i (l + 1)
        positivity
    linarith
  let X' : Node N M → ℝ := fun r => if act r then X r else 0
  have h := supp X' fun r hr => by simp [X', hr]
  have e1 : ∑ r, exc x y b act r * X' r ^ 2 = ∑ r, exc x y b act r * X r ^ 2 :=
    sum_congr rfl fun r _ => by by_cases hr : act r <;> simp [exc, X', hr]
  have e2 : ∑ s, X' s * ∑ r, lower x y b act r s * X' r = ∑ s, X s * ∑ r, lower x y b act r s * X r := by
    simp only [mul_sum]
    refine sum_congr rfl fun s _ => sum_congr rfl fun r _ => ?_
    by_cases hr : act r <;> by_cases hs : act s <;> simp [lower, X', hr, hs]
  have e3 : ∑ r, (SD x y b act r + 0) * X' r ^ 2 ≤ ∑ r, (SD x y b act r + 0) * X r ^ 2 := by
    refine sum_le_sum fun r _ => ?_
    by_cases hr : act r
    · simp [X', hr]
    · have : SD x y b act r = 1 := by rcases r with ⟨k, j⟩ | ⟨i, l⟩ <;> simp [SD, hr]
      simp only [X', hr, ite_false, this]
      nlinarith [sq_nonneg (X r)]
  rw [e1] at h
  unfold quad at h ⊢
  rw [e2] at h
  linarith

/-- Twice the matrix of the factor, with the wall entries counted twice, bounds the operator. -/
theorem form_le_quad (hx : StrictNodes x (N + 1)) (hy : StrictNodes y (M + 1)) (ha : a.Nonneg)
    (hab : a.Le b) (hr : r.Admissible) {X : Node N M → ℝ} (hX : ∀ r, ¬act r → X r = 0) :
    form x y N M r a (uOf X) (vOf X) (uOf X) (vOf X) ≤
      2 * quad (lower x y b act) (SD x y b act) (exc x y b act) X := by
  have px : ∀ {i}, i ∈ range (N + 1) → 0 < width x i := fun h => width_pos hx (mem_range.mp h)
  have py : ∀ {j}, j ∈ range (M + 1) → 0 < width y j := fun h => width_pos hy (mem_range.mp h)
  have cx : ∀ {k}, k ∈ range N → 0 < cdist x k := fun h =>
    cdist_pos hx (by have := mem_range.mp h; omega)
  have cy : ∀ {k}, k ∈ range M → 0 < cdist y k := fun h =>
    cdist_pos hy (by have := mem_range.mp h; omega)
  have h0 := quad_eq (b := b) hx hy hX 1
  simp only [one_mul] at h0
  have h0' : quad (lower x y b act) (SD x y b act) (exc x y b act) X = _ := h0
  rw [h0', form, one_add_one_eq_two]
  simp only [mul_add (2 : ℝ), mul_sum]
  simp only [← add_assoc]
  refine add_le_add (add_le_add (add_le_add (add_le_add ?_ ?_) ?_) ?_) ?_
  · refine sum_le_sum fun i hi => sum_le_sum fun j hj => ?_
    have h1 := px hi; have h2 := py hj
    have he := ha.e i j; have hg := ha.g i j; have hee := hab.e i j; have hgg := hab.g i j
    set U := ux x (uOf X) i j with hU
    set V := vy y (vOf X) i j with hV
    have eU : uOf X (i + 1) j - uOf X i j = width x i * U :=
      (width_mul_dxi hx (fun k => uOf X k j) (mem_range.mp hi)).symm
    have eV : vOf X i (j + 1) - vOf X i j = width y j * V :=
      (width_mul_dxi hy (fun l => vOf X i l) (mem_range.mp hj)).symm
    have hc : cellForm (a.e i j) (a.g i j) U V U V ≤
        2 * (b.g i j + 4 / 3 * b.e i j) * (U ^ 2 + V ^ 2) := by
      have h3 : cellForm (a.e i j) (a.g i j) U V U V ≤
          2 * (a.g i j + 4 / 3 * a.e i j) * (U ^ 2 + V ^ 2) := by
        rw [cellForm_self]
        nlinarith [mul_nonneg he (sq_nonneg (U + V)), mul_nonneg he (sq_nonneg (U - V)),
          mul_nonneg hg (sq_nonneg (U - V))]
      refine h3.trans ?_
      gcongr
    rw [eU, eV]
    calc _ ≤ width x i * width y j * (2 * (b.g i j + 4 / 3 * b.e i j) * (U ^ 2 + V ^ 2)) :=
          mul_le_mul_of_nonneg_left hc (mul_pos h1 h2).le
      _ = _ := by field_simp
  · refine sum_le_sum fun k hk => sum_le_sum fun l hl => ?_
    have h1 : k ≠ N := (mem_range.mp hk).ne
    have h2 : l ≠ M := (mem_range.mp hl).ne
    have h3 := cx hk; have h4 := cy hl
    simp only [shear, dt, h1, h2, ite_false]
    set p := uOf X (k + 1) (l + 1) - uOf X (k + 1) l
    set q := vOf X (k + 1) (l + 1) - vOf X k (l + 1)
    have h5 : (p / cdist y l + q / cdist x k) * (p / cdist y l + q / cdist x k) ≤
        2 * (p ^ 2 / cdist y l ^ 2 + q ^ 2 / cdist x k ^ 2) := by
      rw [← div_pow, ← div_pow]
      nlinarith [sq_nonneg (p / cdist y l - q / cdist x k)]
    have h6 := ha.h (k + 1) (l + 1); have h7 := hab.h (k + 1) (l + 1)
    calc _ ≤ cdist x k * cdist y l * (b.h (k + 1) (l + 1) *
          (2 * (p ^ 2 / cdist y l ^ 2 + q ^ 2 / cdist x k ^ 2))) := by
          have := mul_self_nonneg (p / cdist y l + q / cdist x k)
          have := h6.trans h7
          gcongr
      _ = _ := by field_simp
  · refine sum_le_sum fun k hk => ?_
    have h1 := wall_le (u := uOf X (k + 1) 0) (ha.h (k + 1) 0) (hab.h _ _) (py (by simp : 0 ∈ _)) hr.s
    have h2 := wall_le (u := uOf X (k + 1) M) (ha.h (k + 1) (M + 1)) (hab.h _ _)
      (py (by simp : M ∈ _)) hr.n
    nlinarith [mul_le_mul_of_nonneg_left (add_le_add h1 h2) (cx hk).le]
  · refine sum_le_sum fun l hl => ?_
    have h1 := wall_le (u := vOf X 0 (l + 1)) (ha.h 0 (l + 1)) (hab.h _ _) (px (by simp : 0 ∈ _)) hr.w
    have h2 := wall_le (u := vOf X N (l + 1)) (ha.h (N + 1) (l + 1)) (hab.h _ _)
      (px (by simp : N ∈ _)) hr.e
    nlinarith [mul_le_mul_of_nonneg_left (add_le_add h1 h2) (cy hl).le]
  · refine sum_le_sum fun i hi => sum_le_sum fun l hl => ?_
    have h1 : a.c i (l + 1) * (vOf X i (l + 1) * vOf X i (l + 1)) ≤
        2 * (b.c i (l + 1) * vOf X i (l + 1) ^ 2) := by
      nlinarith [mul_le_mul_of_nonneg_right (hab.c i (l + 1)) (sq_nonneg (vOf X i (l + 1))),
        mul_nonneg (ha.c i (l + 1)) (sq_nonneg (vOf X i (l + 1)))]
    nlinarith [mul_le_mul_of_nonneg_left h1 (mul_pos (px hi) (cy hl)).le]

/-- `g` of `fsai_row`, zero in rows without an unknown. -/
noncomputable def gDiag (x y : ℕ → ℝ) (b : Coeffs) (act : Node N M → Prop) [DecidablePred act]
    (r : Node N M) : ℝ :=
  if act r then (√(pivotSum (lower x y b act) (SD x y b act) r))⁻¹ else 0

/-- `G y`: `fsai_forward!`, with `gW = aW / dW * g` and `gS = aS / dS * g`. -/
noncomputable def forward (x y : ℕ → ℝ) (b : Coeffs) (act : Node N M → Prop) [DecidablePred act]
    (w : Node N M → ℝ) (r : Node N M) : ℝ :=
  gDiag x y b act r * w r +
    ∑ s, lower x y b act r s / SD x y b act s * gDiag x y b act r * w s

/-- `Gᵀ z`: `fsai_transpose`. -/
noncomputable def backward (x y : ℕ → ℝ) (b : Coeffs) (act : Node N M → Prop) [DecidablePred act]
    (z : Node N M → ℝ) (s : Node N M) : ℝ :=
  gDiag x y b act s * z s +
    ∑ r, lower x y b act r s / SD x y b act s * gDiag x y b act r * z r

theorem backward_eq (z : Node N M → ℝ) : backward x y b act z =
    lift (lower x y b act) (SD x y b act) fun r => gDiag x y b act r * z r := by
  funext s
  unfold backward FSAI.lift
  rw [sum_div]
  congr 1
  exact sum_congr rfl fun r _ => by ring

/-- `G` and `Gᵀ` are transposes of each other. -/
theorem forward_backward (w z : Node N M → ℝ) :
    ∑ s, backward x y b act z s * w s = ∑ r, z r * forward x y b act w r := by
  simp only [backward, forward, add_mul, mul_add, sum_mul, mul_sum, sum_add_distrib]
  rw [sum_comm (f := fun s r => lower x y b act r s / SD x y b act s * gDiag x y b act r * z r * w s)]
  congr 1
  · exact sum_congr rfl fun r _ => by ring
  · exact sum_congr rfl fun r _ => sum_congr rfl fun s _ => by ring

theorem backward_supp (z : Node N M → ℝ) (s : Node N M) (hs : ¬act s) :
    backward x y b act z s = 0 := by
  simp [backward, gDiag, lower, hs]

/-- **`G S A Gᵀ ≤ 4`.** -/
theorem form_backward_le (hx : StrictNodes x (N + 1)) (hy : StrictNodes y (M + 1)) (ha : a.Nonneg)
    (hb : b.Nonneg) (hab : a.Le b) (hr : r.Admissible) (hD : ∀ s, 0 < SD x y b act s)
    (hp : ∀ s, act s → 0 < pivotSum (lower x y b act) (SD x y b act) s) (z : Node N M → ℝ) :
    form x y N M r a (uOf (backward x y b act z)) (vOf (backward x y b act z))
        (uOf (backward x y b act z)) (vOf (backward x y b act z)) ≤ 4 * ∑ s, z s ^ 2 := by
  have h1 := form_le_quad (b := b) (act := act) hx hy ha hab hr
    (backward_supp (x := x) (y := y) (b := b) z)
  have h2 := quad_lift_le (lower_nonneg (b := b) (act := act) hx hy hb) hD
    (exc_nonneg hx hy hb) (exc_le_quad hx hy hb) fun r => gDiag x y b act r * z r
  rw [← backward_eq] at h2
  have h3 : ∑ s, pivotSum (lower x y b act) (SD x y b act) s * (gDiag x y b act s * z s) ^ 2 ≤
      ∑ s, z s ^ 2 := by
    refine sum_le_sum fun s _ => ?_
    by_cases hs : act s
    · have := hp s hs
      simp only [gDiag, hs, ite_true]
      rw [mul_pow, inv_pow, Real.sq_sqrt this.le, ← mul_assoc, mul_inv_cancel₀ this.ne', one_mul]
    · simp only [gDiag, hs, ite_false, zero_mul]
      nlinarith [sq_nonneg (z s)]
  linarith

/-- `S A X` on the unknowns: the residual times the control volume, zero in the other rows. -/
noncomputable def applySA (x y : ℕ → ℝ) (r : Walls) (a : Coeffs) (act : Node N M → Prop)
    [DecidablePred act] (X : Node N M → ℝ) (s : Node N M) : ℝ :=
  if act s then (match s with
    | .inl (k, j) => cdist x k * width y j * rowX x y N M r a (uOf X) (vOf X) k j
    | .inr (i, l) => width x i * cdist y l * rowY x y N M r a (uOf X) (vOf X) i l) else 0

/-- **`λmax(M A) ≤ 4` for FSAI.** Every eigenvalue of `M A`, with `M = Gᵀ G S` as the solver builds it
and `A` the momentum operator, is at most 4. The hypotheses on the coefficients are those of
`Operator.eigenvalue_le_four`; the diagonals and pivots of the unknowns must be positive. -/
theorem eigenvalue_le_four (hx : StrictNodes x (N + 1)) (hy : StrictNodes y (M + 1))
    (ha : a.Nonneg) (hb : b.Nonneg) (hab : a.Le b) (hr : r.Admissible)
    (hD : ∀ s, 0 < SD x y b act s)
    (hp : ∀ s, act s → 0 < pivotSum (lower x y b act) (SD x y b act) s) {X : Node N M → ℝ} {μ : ℝ}
    (hX : ∀ s, ¬act s → X s = 0) (hne : X ≠ 0)
    (h : ∀ s, backward x y b act (forward x y b act (applySA x y r a act X)) s = μ * X s) :
    μ ≤ 4 := by
  set w := applySA x y r a act X with hw
  set z := forward x y b act w with hz
  have e1 : form x y N M r a (uOf X) (vOf X) (uOf X) (vOf X) = ∑ s, X s * w s := by
    rw [← energy hx hy (closed_of X) (closed_of X), pair_eq]
    refine sum_congr rfl fun s _ => ?_
    by_cases hs : act s
    · simp only [hw, applySA, hs, ite_true]
    · rw [hX s hs]; ring
  have e2 : ∑ s, z s ^ 2 = μ * ∑ s, X s * w s := by
    have := forward_backward (x := x) (y := y) (b := b) (act := act) w z
    rw [← hz] at this
    simp only [h] at this
    rw [mul_sum]
    calc ∑ s, z s ^ 2 = ∑ s, z s * z s := sum_congr rfl fun s _ => by ring
      _ = _ := this.symm
      _ = _ := sum_congr rfl fun s _ => by ring
  have e3 : form x y N M r a (uOf (backward x y b act z)) (vOf (backward x y b act z))
      (uOf (backward x y b act z)) (vOf (backward x y b act z)) = μ ^ 2 * ∑ s, X s * w s := by
    have hB : backward x y b act z = fun s => μ * X s := funext h
    have hu : uOf (fun s => μ * X s) = fun k j => μ * uOf X k j := by
      funext k j
      cases k with
      | zero => simp [uOf]
      | succ k => simp only [uOf]; split_ifs <;> simp
    have hv : vOf (fun s => μ * X s) = fun i l => μ * vOf X i l := by
      funext i l
      cases l with
      | zero => simp [vOf]
      | succ l => simp only [vOf]; split_ifs <;> simp
    rw [hB, hu, hv, ← e1]
    exact form_smul x y N M r a (uOf X) (vOf X) μ
  have h4 := form_backward_le (act := act) hx hy ha hb hab hr hD hp z
  rw [e3] at h4
  have h5 : μ ^ 2 * ∑ s, X s * w s = μ * ∑ s, z s ^ 2 := by rw [e2]; ring
  rw [h5] at h4
  rcases (sum_nonneg fun s _ => sq_nonneg (z s) : 0 ≤ ∑ s, z s ^ 2).eq_or_lt with h0 | h0
  · have hz0 : ∀ s, z s = 0 := fun s => by
      have := (sum_eq_zero_iff_of_nonneg fun s _ => sq_nonneg (z s)).mp h0.symm s (mem_univ s)
      simpa using this
    obtain ⟨s, hs⟩ := Function.ne_iff.mp hne
    have := h s
    have hb0 : backward x y b act z s = 0 := by simp [backward, hz0]
    rw [hb0] at this
    rcases mul_eq_zero.mp this.symm with h6 | h6
    · rw [h6]; norm_num
    · exact absurd h6 hs
  · exact le_of_mul_le_mul_right h4 h0

end JustRelax.FSAIBound
