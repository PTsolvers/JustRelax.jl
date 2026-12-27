module

public import JustRelax.BPXTransfers

@[expose] public section

/-!
# Decomposition independence of the FSAI and BPX preconditioners

A rank evaluates a stencil on a local array. Entries it did not compute or receive hold arbitrary values.
The statements give the entries that must be correct for the result to equal the global evaluation, and
show for the halo entries that they cannot be dropped. A message is modeled by its effect: the received
entry equals the value the sending rank holds. Nothing here models a communication library.

Indices of a transfer between two grids are 1-based, as in `BPXTransfers`: coarse cell `I` holds the fine
cells `2I - 1` and `2I`, coarse face `I` is fine face `2I`.
-/

namespace JustRelax.Decomposition

open Set JustRelax.BPXTransfers

/-! ### Locality -/

section Locality

variable {ι κ μ α β γ R : Type*}

/-- The value of `F u` at `i` depends only on the values of `u` on `N i`. -/
def DependsOn (F : (ι → α) → κ → β) (N : κ → Set ι) : Prop :=
  ∀ u u' i, (∀ j ∈ N i, u' j = u j) → F u' i = F u i

theorem DependsOn.mono {F : (ι → α) → κ → β} {N N' : κ → Set ι} (h : DependsOn F N)
    (hN : ∀ i, N i ⊆ N' i) : DependsOn F N' := fun u u' i hu => h u u' i fun j hj => hu j (hN i hj)

/-- A local array that is correct on the stencils of a set of indices gives the global result there. -/
theorem DependsOn.local_eval {F : (ι → α) → κ → β} {N : κ → Set ι} (hF : DependsOn F N) {u u' : ι → α}
    {own : Set κ} {valid : Set ι} (hN : ∀ i ∈ own, N i ⊆ valid) (hu : ∀ j ∈ valid, u' j = u j) :
    ∀ i ∈ own, F u' i = F u i := fun i hi => hF u u' i fun j hj => hu j (hN i hi hj)

/-- **Decomposition independence.** Every index is evaluated by one of its ranks from the local array of
that rank. If each local array is correct on the stencils of the indices its rank evaluates, the
assembled result is the global one, whatever the other entries hold. -/
theorem DependsOn.assembled {F : (ι → α) → κ → β} {N : κ → Set ι} (hF : DependsOn F N) (u : ι → α)
    (owner : κ → R) (loc : R → ι → α) (h : ∀ i, ∀ j ∈ N i, loc (owner i) j = u j) :
    (fun i => F (loc (owner i)) i) = F u := funext fun i => hF u _ i (h i)

/-- Two stencils in sequence depend on the union of the inner stencils over the outer one. -/
theorem DependsOn.comp {F : (ι → α) → κ → β} {G : (κ → β) → μ → γ} {N : κ → Set ι} {N' : μ → Set κ}
    (hG : DependsOn G N') (hF : DependsOn F N) :
    DependsOn (fun u => G (F u)) fun i => ⋃ k ∈ N' i, N k := fun u u' i h =>
  hG _ _ i fun k hk => hF u u' k fun j hj => h j (mem_biUnion hk hj)

/-- **Radius 1, one dimension.** One halo index on each side of `lo..hi` is enough. The values may be
tuples of a field and its coefficients. -/
theorem radius_one {F : (ℤ → α) → ℤ → β} (hF : DependsOn F fun i => Icc (i - 1) (i + 1)) {u u' : ℤ → α}
    {lo hi : ℤ} (hu : ∀ j ∈ Icc (lo - 1) (hi + 1), u' j = u j) : ∀ i ∈ Icc lo hi, F u' i = F u i :=
  hF.local_eval (fun _ hi => Icc_subset_Icc (by have := hi.1; omega) (by have := hi.2; omega)) hu

/-- **Radius 1, two dimensions,** including the diagonal neighbors: one halo layer with its corners. -/
theorem radius_one_2D {F : (ℤ × ℤ → α) → ℤ × ℤ → β}
    (hF : DependsOn F fun p => Icc (p.1 - 1) (p.1 + 1) ×ˢ Icc (p.2 - 1) (p.2 + 1)) {u u' : ℤ × ℤ → α}
    {a b c d : ℤ} (hu : ∀ q ∈ Icc (a - 1) (b + 1) ×ˢ Icc (c - 1) (d + 1), u' q = u q) :
    ∀ p ∈ Icc a b ×ˢ Icc c d, F u' p = F u p := by
  refine hF.local_eval (fun p hp q hq => ?_) hu
  simp only [mem_prod, mem_Icc] at hp hq ⊢
  omega

end Locality

/-! ### FSAI: `W = G R`, then `z = Gᵀ W` -/

section FSAI

/-- Forward pass in one dimension. -/
def fwd (g gW R : ℤ → ℝ) (i : ℤ) : ℝ := g i * R i + gW i * R (i - 1)
/-- Transpose pass in one dimension. -/
def bwd (g gW W : ℤ → ℝ) (i : ℤ) : ℝ := g i * W i + gW (i + 1) * W (i + 1)

/-- **One exchange, one dimension.** Let `R'` hold `R` on `lo - 1 .. hi + 1` and the local factor be correct
on `lo .. hi + 1`. If the forward pass runs on `lo .. hi + 1`, one index into the high halo, the transpose
pass is correct on `lo .. hi`. `W` is not exchanged. -/
theorem fsai_one_exchange {g gW R g' gW' R' W' : ℤ → ℝ} {lo hi : ℤ}
    (hR : ∀ i ∈ Icc (lo - 1) (hi + 1), R' i = R i) (hg : ∀ i ∈ Icc lo (hi + 1), g' i = g i)
    (hgW : ∀ i ∈ Icc lo (hi + 1), gW' i = gW i) (hW : ∀ i ∈ Icc lo (hi + 1), W' i = fwd g' gW' R' i) :
    ∀ i ∈ Icc lo hi, bwd g' gW' W' i = bwd g gW (fwd g gW R) i := by
  intro i hi'
  simp only [mem_Icc] at *
  have key : ∀ k, lo ≤ k ∧ k ≤ hi + 1 → W' k = fwd g gW R k := fun k hk => by
    rw [hW k hk, fwd, fwd, hg k hk, hgW k hk, hR k (by omega), hR (k - 1) (by omega)]
  rw [bwd, bwd, key i (by omega), key (i + 1) (by omega), hg i (by omega), hgW (i + 1) (by omega)]

/-- The alternative with two messages: the forward pass runs on `lo .. hi`, with only the low halo of `R`,
and `W (hi + 1)` is received. -/
theorem fsai_two_exchanges {g gW R R' W' : ℤ → ℝ} {lo hi : ℤ} (hR : ∀ i ∈ Icc (lo - 1) hi, R' i = R i)
    (hW : ∀ i ∈ Icc lo hi, W' i = fwd g gW R' i) (hW' : W' (hi + 1) = fwd g gW R (hi + 1)) :
    ∀ i ∈ Icc lo hi, bwd g gW W' i = bwd g gW (fwd g gW R) i := by
  intro i hi'
  simp only [mem_Icc] at *
  have key : ∀ k, lo ≤ k ∧ k ≤ hi + 1 → W' k = fwd g gW R k := fun k hk => by
    obtain rfl | h : k = hi + 1 ∨ k ≤ hi := by omega
    · exact hW'
    · rw [hW k (by omega), fwd, fwd, hR k (by omega), hR (k - 1) (by omega)]
  rw [bwd, bwd, key i (by omega), key (i + 1) (by omega)]

/-- A forward pass that stops at `hi` without an exchange of `W` is wrong: any other value in `W (hi + 1)`
changes the result at `hi`. -/
theorem fsai_stale_W {g gW W W' : ℤ → ℝ} {hi : ℤ} (h : W' hi = W hi) (hs : W' (hi + 1) ≠ W (hi + 1))
    (hc : gW (hi + 1) ≠ 0) : bwd g gW W' hi ≠ bwd g gW W hi := by
  intro e
  rw [bwd, bwd, h] at e
  exact hs (mul_left_cancel₀ hc (add_left_cancel e))

/-- **The low halo of `R` is necessary:** a wrong value at `lo - 1` alone changes the result at `lo`. -/
theorem fsai_low_halo_necessary {g gW R R' : ℤ → ℝ} {lo : ℤ} (h : ∀ i, i ≠ lo - 1 → R' i = R i)
    (hs : R' (lo - 1) ≠ R (lo - 1)) (hg : g lo ≠ 0) (hc : gW lo ≠ 0) :
    bwd g gW (fwd g gW R') lo ≠ bwd g gW (fwd g gW R) lo := by
  intro e
  simp only [bwd, fwd, add_sub_cancel_right, h lo (by omega), h (lo + 1) (by omega)] at e
  exact hs (mul_left_cancel₀ (mul_ne_zero hg hc) (by linarith))

/-- **The high halo of `R` is necessary:** a wrong value at `hi + 1` alone changes the result at `hi`. -/
theorem fsai_high_halo_necessary {g gW R R' : ℤ → ℝ} {hi : ℤ} (h : ∀ i, i ≠ hi + 1 → R' i = R i)
    (hs : R' (hi + 1) ≠ R (hi + 1)) (hg : g (hi + 1) ≠ 0) (hc : gW (hi + 1) ≠ 0) :
    bwd g gW (fwd g gW R') hi ≠ bwd g gW (fwd g gW R) hi := by
  intro e
  simp only [bwd, fwd, add_sub_cancel_right, h hi (by omega), h (hi - 1) (by omega)] at e
  exact hs (mul_left_cancel₀ (mul_ne_zero hc hg) (by linarith))

/-- `fsai_forward!`: a node and its west and south neighbors. -/
def fwd2 (g gW gS R : ℤ → ℤ → ℝ) (i j : ℤ) : ℝ :=
  g i j * R i j + gW i j * R (i - 1) j + gS i j * R i (j - 1)
/-- `fsai_transpose`: a node and its east and north neighbors. -/
def bwd2 (g gW gS W : ℤ → ℤ → ℝ) (i j : ℤ) : ℝ :=
  g i j * W i j + gW (i + 1) j * W (i + 1) j + gS i (j + 1) * W i (j + 1)

/-- **One exchange, two dimensions.** The rank updates the nodes `a..b × c..d`. It is enough that `R'` is
correct on that block and one halo layer, without the south-west and north-east corners, and that the
local factor is correct and the forward pass runs on the block extended by one to the east and north,
without the north-east corner. `W` is not exchanged. -/
theorem fsai2_one_exchange {g gW gS R g' gW' gS' R' W' : ℤ → ℤ → ℝ} {a b c d : ℤ}
    (hR : ∀ i j, a - 1 ≤ i → i ≤ b + 1 → c - 1 ≤ j → j ≤ d + 1 → ¬(i = a - 1 ∧ j = c - 1) →
      ¬(i = b + 1 ∧ j = d + 1) → R' i j = R i j)
    (hg : ∀ i j, a ≤ i → i ≤ b + 1 → c ≤ j → j ≤ d + 1 → ¬(i = b + 1 ∧ j = d + 1) →
      g' i j = g i j ∧ gW' i j = gW i j ∧ gS' i j = gS i j)
    (hW : ∀ i j, a ≤ i → i ≤ b + 1 → c ≤ j → j ≤ d + 1 → ¬(i = b + 1 ∧ j = d + 1) →
      W' i j = fwd2 g' gW' gS' R' i j) :
    ∀ i j, a ≤ i → i ≤ b → c ≤ j → j ≤ d →
      bwd2 g' gW' gS' W' i j = bwd2 g gW gS (fwd2 g gW gS R) i j := by
  intro i j h1 h2 h3 h4
  have key : ∀ k l, a ≤ k → k ≤ b + 1 → c ≤ l → l ≤ d + 1 → ¬(k = b + 1 ∧ l = d + 1) →
      W' k l = fwd2 g gW gS R k l := fun k l e1 e2 e3 e4 e5 => by
    obtain ⟨u1, u2, u3⟩ := hg k l e1 e2 e3 e4 e5
    rw [hW k l e1 e2 e3 e4 e5, fwd2, fwd2, u1, u2, u3, hR k l (by omega) (by omega) (by omega) (by omega)
      (by omega) (by omega), hR (k - 1) l (by omega) (by omega) (by omega) (by omega) (by omega)
      (by omega), hR k (l - 1) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)]
  rw [bwd2, bwd2, key i j (by omega) (by omega) (by omega) (by omega) (by omega),
    key (i + 1) j (by omega) (by omega) (by omega) (by omega) (by omega),
    key i (j + 1) (by omega) (by omega) (by omega) (by omega) (by omega),
    (hg i j (by omega) (by omega) (by omega) (by omega) (by omega)).1,
    (hg (i + 1) j (by omega) (by omega) (by omega) (by omega) (by omega)).2.1,
    (hg i (j + 1) (by omega) (by omega) (by omega) (by omega) (by omega)).2.2]

/-- **The south-east corner of the halo of `R` is necessary:** a wrong value at `(b + 1, c - 1)` alone changes
the result at `(b, c)`, through `W (b + 1, c)`. -/
theorem fsai2_corner_SE_necessary {g gW gS R R' : ℤ → ℤ → ℝ} {b c : ℤ}
    (h : ∀ i j, ¬(i = b + 1 ∧ j = c - 1) → R' i j = R i j) (hs : R' (b + 1) (c - 1) ≠ R (b + 1) (c - 1))
    (h1 : gW (b + 1) c ≠ 0) (h2 : gS (b + 1) c ≠ 0) :
    bwd2 g gW gS (fwd2 g gW gS R') b c ≠ bwd2 g gW gS (fwd2 g gW gS R) b c := by
  intro e
  simp only [bwd2, fwd2, add_sub_cancel_right, h b c (by omega), h (b - 1) c (by omega),
    h b (c - 1) (by omega), h (b + 1) c (by omega), h b (c + 1) (by omega),
    h (b - 1) (c + 1) (by omega)] at e
  exact hs (mul_left_cancel₀ (mul_ne_zero h1 h2) (by linarith))

/-- **The north-west corner is necessary:** a wrong value at `(a - 1, d + 1)` alone changes the result at
`(a, d)`, through `W (a, d + 1)`. -/
theorem fsai2_corner_NW_necessary {g gW gS R R' : ℤ → ℤ → ℝ} {a d : ℤ}
    (h : ∀ i j, ¬(i = a - 1 ∧ j = d + 1) → R' i j = R i j) (hs : R' (a - 1) (d + 1) ≠ R (a - 1) (d + 1))
    (h1 : gS a (d + 1) ≠ 0) (h2 : gW a (d + 1) ≠ 0) :
    bwd2 g gW gS (fwd2 g gW gS R') a d ≠ bwd2 g gW gS (fwd2 g gW gS R) a d := by
  intro e
  simp only [bwd2, fwd2, add_sub_cancel_right, h a d (by omega), h (a - 1) d (by omega),
    h a (d - 1) (by omega), h (a + 1) d (by omega), h a (d + 1) (by omega),
    h (a + 1) (d - 1) (by omega)] at e
  exact hs (mul_left_cancel₀ (mul_ne_zero h1 h2) (by linarith))

end FSAI

/-! ### Reach of the transfer tables -/

section Reach

variable {K : Type*} [Field K]

/-- A weighted sum over a table depends only on the indices with a nonzero weight. -/
theorem table_dependsOn {κ : Type*} (T : κ → List (ℤ × K)) :
    DependsOn (fun (A : ℤ → K) I => applyTable (T I) A) fun I => {i | entry (T I) i ≠ 0} := by
  intro u u' I h
  have hs : ∀ p ∈ T I, p.1 ∈ ((T I).map Prod.fst).toFinset := fun p hp => by
    simpa using ⟨p.2, hp⟩
  dsimp only
  rw [applyTable_eq_sum _ _ hs, applyTable_eq_sum _ _ hs]
  refine Finset.sum_congr rfl fun i _ => ?_
  by_cases hi : entry (T I) i = 0
  · rw [hi, zero_mul, zero_mul]
  · rw [h i hi]

/-- An index whose weight is nonzero cannot be dropped: a change there alone changes the sum. -/
theorem table_necessary (t : List (ℤ × K)) {u u' : ℤ → K} {i : ℤ} (h : ∀ j, j ≠ i → u' j = u j)
    (hs : u' i ≠ u i) (hi : entry t i ≠ 0) : applyTable t u' ≠ applyTable t u := by
  have hm : ∀ p ∈ t, p.1 ∈ insert i (t.map Prod.fst).toFinset := fun p hp => by
    refine Finset.mem_insert_of_mem ?_
    simpa using ⟨p.2, hp⟩
  rw [applyTable_eq_sum _ _ hm, applyTable_eq_sum _ _ hm,
    ← Finset.add_sum_erase _ _ (Finset.mem_insert_self i _),
    ← Finset.add_sum_erase (a := i) _ (fun k => entry t k * u k) (Finset.mem_insert_self i _),
    Finset.sum_congr rfl fun j hj => by rw [h j (Finset.ne_of_mem_erase hj)]]
  exact fun e => hs (mul_left_cancel₀ hi (add_right_cancel e))

theorem childFaces_reach (I : ℤ) : {i | entry (childFaces I : List (ℤ × K)) i ≠ 0} ⊆
    Icc (2 * I - 1) (2 * I + 1) := by
  intro i hi
  by_contra h
  rw [mem_Icc] at h
  refine hi ?_
  simp only [entry, childFaces, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]
  split_ifs <;> first | omega | simp

theorem childCells_reach (I n : ℤ) (g₀ g₁ : K) : {i | entry (childCells I n g₀ g₁) i ≠ 0} ⊆
    Icc (2 * I - 2) (2 * I + 1) := by
  intro i hi
  by_contra h
  rw [mem_Icc] at h
  refine hi ?_
  simp only [entry, childCells, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]
  split_ifs <;> first | omega | simp

theorem childCellsFlux_reach (I : ℤ) : {i | entry (childCellsFlux I : List (ℤ × K)) i ≠ 0} ⊆
    Icc (2 * I - 1) (2 * I) := by
  intro i hi
  by_contra h
  rw [mem_Icc] at h
  refine hi ?_
  simp only [entry, childCellsFlux, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]
  split_ifs <;> first | omega | simp

theorem parentFaces_reach (i n : ℤ) : {I | entry (parentFaces i n : List (ℤ × K)) I ≠ 0} ⊆
    Icc (i / 2) (i / 2 + 1) := by
  intro I hI
  by_contra h
  rw [mem_Icc] at h
  refine hI ?_
  unfold parentFaces
  split_ifs <;> simp only [entry, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil] <;>
    split_ifs <;> first | omega | simp

theorem parentCells_reach (i n : ℤ) (g₀ g₁ : K) : {I | entry (parentCells i n g₀ g₁) I ≠ 0} ⊆
    Icc (i / 2) (i / 2 + 1) := by
  intro I hI
  by_contra h
  rw [mem_Icc] at h
  refine hI ?_
  simp only [parentCells]
  split_ifs <;> simp only [entry, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil] <;>
    split_ifs <;> first | omega | simp

theorem parentCellsFlux_reach (i : ℤ) : {I | entry (parentCellsFlux i : List (ℤ × K)) I ≠ 0} ⊆
    {(i + 1) / 2} := by
  intro I hI
  by_contra h
  rw [mem_singleton_iff] at h
  refine hI ?_
  simp only [parentCellsFlux, entry, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]
  split_ifs <;> first | omega | simp

/-- Merged faces: the last coarse face also reads fine face `2I + 2`. -/
theorem mergedChildFaces_reach (t : ℤ → K) (I n : ℤ) : {i | entry (mergedChildFaces t I n) i ≠ 0} ⊆
    {i | 2 * I - 1 ≤ i ∧ i ≤ 2 * I + 1 ∨ I = n ∧ i = 2 * I + 2} := by
  intro i hi
  by_contra h
  rw [mem_ofPred_eq] at h
  refine hi ?_
  simp only [entry, mergedChildFaces, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]
  split_ifs <;> first | omega | simp

/-- Merged cells: the second-last coarse cell reads fine cell `2I + 2` if the center of the middle merged
cell lies below that of the coarse cell. -/
theorem mergedChildCells_reach (b : Bool) (t : ℤ → K) (I n : ℤ) (g₀ g₁ : K) :
    {i | entry (mergedChildCells b t I n g₀ g₁) i ≠ 0} ⊆
      {i | 2 * I - 2 ≤ i ∧ i ≤ 2 * I + 1 ∨ (I = n - 1 ∧ b = true) ∧ i = 2 * I + 2} := by
  intro i hi
  by_contra h
  rw [mem_ofPred_eq] at h
  refine hi ?_
  simp only [entry, mergedChildCells, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]
  by_cases hb : I = n - 1 ∧ b = true
  · simp only [hb, and_self, true_and, ite_true] at h ⊢
    split_ifs <;> first | omega | simp
  · simp only [hb, ite_false, ite_self, add_zero]
    split_ifs <;> first | omega | simp

/-- The 2D double loop over two tables depends only on the product of their reaches. -/
theorem stencil_dependsOn {X Y : ℤ → List (ℤ × K)} {NX NY : ℤ → Set ℤ}
    (hX : ∀ I, {i | entry (X I) i ≠ 0} ⊆ NX I) (hY : ∀ J, {j | entry (Y J) j ≠ 0} ⊆ NY J) :
    DependsOn (fun (A : ℤ × ℤ → K) (p : ℤ × ℤ) => stencilSum (fun i j => A (i, j)) (X p.1) (Y p.2))
      fun p => NX p.1 ×ˢ NY p.2 := by
  intro u u' p h
  have hx : ∀ q ∈ X p.1, q.1 ∈ ((X p.1).map Prod.fst).toFinset := fun q hq => by simpa using ⟨q.2, hq⟩
  have hy : ∀ q ∈ Y p.2, q.1 ∈ ((Y p.2).map Prod.fst).toFinset := fun q hq => by simpa using ⟨q.2, hq⟩
  dsimp only
  rw [stencilSum_eq_sum _ _ _ _ _ hx hy, stencilSum_eq_sum _ _ _ _ _ hx hy]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  by_cases hi : entry (X p.1) i = 0
  · rw [hi, zero_mul, zero_mul, zero_mul]
  by_cases hj : entry (Y p.2) j = 0
  · rw [hj, mul_zero, zero_mul, zero_mul]
  rw [h (i, j) ⟨hX _ hi, hY _ hj⟩]

/-- The restriction of `Vx` has the reach that `bpx_overlap_independent` asks for. -/
theorem restrict_Vx_dependsOn (n : ℤ) (g₀ g₁ : K) :
    DependsOn (fun (A : ℤ × ℤ → K) (p : ℤ × ℤ) => stencilSum (fun i j => A (i, j)) (childFaces p.1)
      (childCells p.2 n g₀ g₁)) fun p => Icc (2 * p.1 - 1) (2 * p.1 + 1) ×ˢ Icc (2 * p.2 - 2) (2 * p.2 + 1) :=
  stencil_dependsOn (Y := fun J => childCells J n g₀ g₁) (NX := fun I => Icc (2 * I - 1) (2 * I + 1))
    (NY := fun J => Icc (2 * J - 2) (2 * J + 1)) childFaces_reach fun J => childCells_reach J n g₀ g₁

/-- The prolongation of `Vx` has the reach that `bpx_overlap_independent` asks for. -/
theorem prolong_Vx_dependsOn (m n : ℤ) (g₀ g₁ : K) :
    DependsOn (fun (A : ℤ × ℤ → K) (p : ℤ × ℤ) => stencilSum (fun i j => A (i, j)) (parentFaces p.1 m)
      (parentCells p.2 n g₀ g₁)) fun p => Icc (p.1 / 2) (p.1 / 2 + 1) ×ˢ Icc (p.2 / 2) (p.2 / 2 + 1) :=
  stencil_dependsOn (X := fun i => parentFaces i m) (Y := fun j => parentCells j n g₀ g₁)
    (NX := fun i => Icc (i / 2) (i / 2 + 1)) (NY := fun j => Icc (j / 2) (j / 2 + 1))
    (fun i => parentFaces_reach i m) fun j => parentCells_reach j n g₀ g₁

end Reach

/-! ### All levels of BPX -/

section Levels

variable {ι R : Type*}

/-- Residuals of the levels: `r₀`, then restricted level by level. -/
def residual (restrict : ℕ → (ι → ℝ) → ι → ℝ) (r₀ : ι → ℝ) : ℕ → ι → ℝ
  | 0 => r₀
  | l + 1 => restrict l (residual restrict r₀ l)

/-- Correction of level `l` with `k` coarser levels: `d r` plus the prolonged correction of level `l + 1`. -/
def correction (prolong : ℕ → (ι → ℝ) → ι → ℝ) (d r : ℕ → ι → ℝ) : ℕ → ℕ → ι → ℝ
  | 0, l => fun i => d l i * r l i
  | k + 1, l => fun i => d l i * r l i + prolong l (correction prolong d r k (l + 1)) i

/-- **BPX, exchange pattern.** On level `l`, rank `ρ` computes the restricted residual on `own l ρ` and holds
valid values on `pad l ρ`. Assume

* the fine residual is valid on `pad 0 ρ`;
* every padded coarse entry is the value computed by some rank that owns it (itself, or a neighbor
  through the exchange of that level);
* restriction to `own (l + 1)` reads only `pad l`, and prolongation to `pad l` reads only `pad (l + 1)`.

Then the correction each rank computes by its own ascent, with no exchange on the way up, equals the
global one on `pad l ρ`, on every level. -/
theorem bpx_decomposition_independent {restrict prolong : ℕ → (ι → ℝ) → ι → ℝ} {Cl Pr : ℕ → ι → Set ι}
    (hR : ∀ l, DependsOn (restrict l) (Cl l)) (hP : ∀ l, DependsOn (prolong l) (Pr l))
    {own pad : ℕ → R → Set ι} {L : ℕ}
    (hCl : ∀ l < L, ∀ ρ, ∀ I ∈ own (l + 1) ρ, Cl l I ⊆ pad l ρ)
    (hPr : ∀ l < L, ∀ ρ, ∀ i ∈ pad l ρ, Pr l i ⊆ pad (l + 1) ρ)
    {r₀ : ι → ℝ} {d : ℕ → ι → ℝ} {r' d' : R → ℕ → ι → ℝ}
    (hd : ∀ ρ, ∀ l ≤ L, ∀ i ∈ pad l ρ, d' ρ l i = d l i)
    (h0 : ∀ ρ, ∀ i ∈ pad 0 ρ, r' ρ 0 i = r₀ i)
    (hex : ∀ ρ, ∀ l < L, ∀ I ∈ pad (l + 1) ρ, ∃ σ, I ∈ own (l + 1) σ ∧
      r' ρ (l + 1) I = restrict l (r' σ l) I) (ρ : R) :
    ∀ k l, l + k = L → ∀ i ∈ pad l ρ, correction prolong (d' ρ) (r' ρ) k l i =
      correction prolong d (residual restrict r₀) k l i := by
  have hres : ∀ l ≤ L, ∀ ρ, ∀ i ∈ pad l ρ, r' ρ l i = residual restrict r₀ l i := by
    intro l
    induction l with
    | zero => exact fun _ ρ => h0 ρ
    | succ l ih =>
      intro hl ρ I hI
      obtain ⟨σ, hσ, e⟩ := hex ρ l (by omega) I hI
      rw [e]
      exact (hR l).local_eval (hCl l (by omega) σ) (ih (by omega) σ) I hσ
  intro k
  induction k with
  | zero =>
    intro l hl i hi
    simp only [correction]
    rw [hd ρ l (by omega) i hi, hres l (by omega) ρ i hi]
  | succ k ih =>
    intro l hl i hi
    simp only [correction]
    rw [hd ρ l (by omega) i hi, hres l (by omega) ρ i hi]
    congr 1
    exact (hP l).local_eval (hPr l (by omega) ρ) (ih (l + 1) (by omega)) i hi

end Levels

/-! ### Disjoint blocks: halo width 1 on every level

A rank owns the coarse indices `A + 1 .. B` and the fine ones `2A + 1 .. 2B`. -/

section Partition

/-- Restriction to the owned coarse indices reads one fine index beyond the owned block on each side. -/
theorem partition_children {A B I i : ℤ} (hI : I ∈ Icc (A + 1) B) (hi : i ∈ Icc (2 * I - 2) (2 * I + 1)) :
    i ∈ Icc (2 * A) (2 * B + 1) := by
  simp only [mem_Icc] at *; omega

/-- Prolongation to the owned fine block **and its halo** reads one coarse index beyond the owned block on
each side. The width does not grow with the number of levels. -/
theorem partition_parents {A B i I : ℤ} (hi : i ∈ Icc (2 * A) (2 * B + 1)) (hI : I ∈ Icc (i / 2) (i / 2 + 1)) :
    I ∈ Icc A (B + 1) := by
  simp only [mem_Icc] at *; omega

/-- For cells the halo of width 1 is necessary on both sides of both grids: the first owned coarse cell
reads fine cell `2A`, the last one reads `2B + 1`, the first owned fine cell reads coarse cell `A`, the
last one reads `B + 1`, each with weight 1/4. -/
theorem partition_halo_necessary {A B n : ℤ} (g₀ g₁ : ℚ) (hA : 1 ≤ A) (hAB : A < B) (hB : B < n) :
    entry (childCells (A + 1) n g₀ g₁) (2 * A) = 1 / 4 ∧ entry (childCells B n g₀ g₁) (2 * B + 1) = 1 / 4 ∧
      entry (parentCells (2 * A + 1) n g₀ g₁) A = 1 / 4 ∧ entry (parentCells (2 * B) n g₀ g₁) (B + 1) = 1 / 4 := by
  have e1 := childCells_eq_parentCells (n := n) (I := A) (i := 2 * A + 1) g₀ g₁ hA (by omega) (by omega) (by omega)
  have e2 := childCells_eq_parentCells (n := n) (I := B + 1) (i := 2 * B) g₀ g₁ (by omega) (by omega) (by omega)
    (by omega)
  rw [← e1, ← e2]
  refine ⟨?_, ?_, ?_, ?_⟩ <;>
    simp only [entry, childCells, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil] <;>
    split_ifs <;> first | omega | norm_num

/-- **BPX on disjoint 2D blocks.** Rank `ρ` owns `A ρ + 1 .. B ρ` coarsest indices along each axis and `2ᵏ`
times as many `k` levels finer. With one halo layer, corners included, exchanged once per level on the way
down, every rank's correction is the global one on its block and halo. Covers both velocity components:
their face and cell tables both have this reach. -/
theorem bpx_partition_independent {restrict prolong : ℕ → (ℤ × ℤ → ℝ) → ℤ × ℤ → ℝ}
    (hR : ∀ l, DependsOn (restrict l) fun p =>
      Icc (2 * p.1 - 2) (2 * p.1 + 1) ×ˢ Icc (2 * p.2 - 2) (2 * p.2 + 1))
    (hP : ∀ l, DependsOn (prolong l) fun p => Icc (p.1 / 2) (p.1 / 2 + 1) ×ˢ Icc (p.2 / 2) (p.2 / 2 + 1))
    {R : Type*} {A₁ B₁ A₂ B₂ : ℕ → R → ℤ} {L : ℕ}
    (hc : ∀ l < L, ∀ ρ, A₁ l ρ = 2 * A₁ (l + 1) ρ ∧ B₁ l ρ = 2 * B₁ (l + 1) ρ ∧
      A₂ l ρ = 2 * A₂ (l + 1) ρ ∧ B₂ l ρ = 2 * B₂ (l + 1) ρ)
    {r₀ : ℤ × ℤ → ℝ} {d : ℕ → ℤ × ℤ → ℝ} {r' d' : R → ℕ → ℤ × ℤ → ℝ}
    (hd : ∀ ρ, ∀ l ≤ L, ∀ i ∈ Icc (A₁ l ρ) (B₁ l ρ + 1) ×ˢ Icc (A₂ l ρ) (B₂ l ρ + 1), d' ρ l i = d l i)
    (h0 : ∀ ρ, ∀ i ∈ Icc (A₁ 0 ρ) (B₁ 0 ρ + 1) ×ˢ Icc (A₂ 0 ρ) (B₂ 0 ρ + 1), r' ρ 0 i = r₀ i)
    (hex : ∀ ρ, ∀ l < L, ∀ I ∈ Icc (A₁ (l + 1) ρ) (B₁ (l + 1) ρ + 1) ×ˢ Icc (A₂ (l + 1) ρ) (B₂ (l + 1) ρ + 1),
      ∃ σ, I ∈ Icc (A₁ (l + 1) σ + 1) (B₁ (l + 1) σ) ×ˢ Icc (A₂ (l + 1) σ + 1) (B₂ (l + 1) σ) ∧
        r' ρ (l + 1) I = restrict l (r' σ l) I) (ρ : R) :
    ∀ i ∈ Icc (A₁ 0 ρ) (B₁ 0 ρ + 1) ×ˢ Icc (A₂ 0 ρ) (B₂ 0 ρ + 1),
      correction prolong (d' ρ) (r' ρ) L 0 i = correction prolong d (residual restrict r₀) L 0 i := by
  refine bpx_decomposition_independent (own := fun l ρ => Icc (A₁ l ρ + 1) (B₁ l ρ) ×ˢ Icc (A₂ l ρ + 1) (B₂ l ρ))
    (pad := fun l ρ => Icc (A₁ l ρ) (B₁ l ρ + 1) ×ˢ Icc (A₂ l ρ) (B₂ l ρ + 1)) hR hP ?_ ?_ hd h0 hex ρ L 0
    (by omega)
  all_goals
    intro l hl ρ p hp q hq
    obtain ⟨h1, h2, h3, h4⟩ := hc l hl ρ
    simp only [mem_prod, mem_Icc] at *
    omega

end Partition

/-! ### Overlapping layout: overlap 2 on every level

Rank `ρ` along one axis holds the `m + 2` cells `ρ m + 1 .. ρ m + m + 2` of a level, and the next coarser level
has `m / 2`. Below, `a = ρ m` for the coarse level, which holds `m + 2` cells; the fine level holds the
`2m + 2` cells `2a + 1 .. 2a + 2m + 2`.

* Cell arrays (tangential axis) are padded by one entry on each side: `a .. a + m + 3`.
* Face arrays (normal axis) are padded on the low side only: `a .. a + m + 1`. -/

section Overlap

/-- Tangential axis: the rank can compute the coarse cells `a + 1 .. a + m + 1` from its padded fine array. -/
theorem overlap_cells_children {a m I i : ℤ} (hI : I ∈ Icc (a + 1) (a + m + 1))
    (hi : i ∈ Icc (2 * I - 2) (2 * I + 1)) : i ∈ Icc (2 * a) (2 * a + 2 * m + 3) := by
  simp only [mem_Icc] at *; omega

/-- Tangential axis: prolongation to the whole padded fine array reads `a .. a + m + 2`. The outermost high
entry of the coarse array, `a + m + 3`, is read by the next restriction only. -/
theorem overlap_cells_parents {a m i I : ℤ} (hi : i ∈ Icc (2 * a) (2 * a + 2 * m + 3))
    (hI : I ∈ Icc (i / 2) (i / 2 + 1)) : I ∈ Icc a (a + m + 2) := by
  simp only [mem_Icc] at *; omega

/-- Normal axis: the rank computes the coarse faces `a + 1 .. a + m` from the interior faces of its own fine
array, `2a + 1 .. 2a + 2m + 1`. No fine halo is read. -/
theorem overlap_faces_children {a m I i : ℤ} (hI : I ∈ Icc (a + 1) (a + m))
    (hi : i ∈ Icc (2 * I - 1) (2 * I + 1)) : i ∈ Icc (2 * a + 1) (2 * a + 2 * m + 1) := by
  simp only [mem_Icc] at *; omega

/-- Normal axis: prolongation to the padded fine array reads `a .. a + m + 1`. -/
theorem overlap_faces_parents {a m i I : ℤ} (hi : i ∈ Icc (2 * a) (2 * a + 2 * m + 1))
    (hI : I ∈ Icc (i / 2) (i / 2 + 1)) : I ∈ Icc a (a + m + 1) := by
  simp only [mem_Icc] at *; omega

/-- **Halo width 1 is not enough on the tangential axis.** The last cell of the local coarse array,
`a + m + 2`, enters the correction of the last local fine cell, but its restriction reads two fine cells
beyond the padded fine array. It has to come from the neighbor, together with the halo cell after it. -/
theorem overlap_cells_width_two {a m n : ℤ} (g₀ g₁ : ℚ) (ha : 0 ≤ a) (hm : 1 ≤ m) (hn : a + m + 2 < n) :
    entry (childCells (a + m + 2) n g₀ g₁) (2 * a + 2 * m + 4) ≠ 0 ∧
      entry (childCells (a + m + 2) n g₀ g₁) (2 * a + 2 * m + 5) ≠ 0 ∧
      entry (parentCells (2 * a + 2 * m + 2) n g₀ g₁) (a + m + 2) ≠ 0 := by
  rw [← childCells_eq_parentCells g₀ g₁ (by omega) (by omega) (by omega) (by omega)]
  refine ⟨?_, ?_, ?_⟩ <;>
    simp only [entry, childCells, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil] <;>
    split_ifs <;> first | omega | norm_num

/-- **The exchange of the fine residual is necessary for `linear`.** Coarse cell `a + m + 1` lies across the
interface: it reads one fine cell that the lower rank does not hold (its cells end at `2a + 2m + 2`) and one
that the upper rank does not hold (its cells begin at `2(a + m) + 1`). Neither can compute it alone. -/
theorem overlap_interface_cell {a m n : ℤ} (g₀ g₁ : ℚ) (ha : 0 ≤ a) (hm : 1 ≤ m) (hn : a + m + 1 < n) :
    entry (childCells (a + m + 1) n g₀ g₁) (2 * a + 2 * m + 3) ≠ 0 ∧
      entry (childCells (a + m + 1) n g₀ g₁) (2 * (a + m)) ≠ 0 := by
  refine ⟨?_, ?_⟩ <;>
    simp only [entry, childCells, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil] <;>
    split_ifs <;> first | omega | norm_num

/-- **`flux` needs no exchange of the fine residual.** The coarse cells `a + 1 .. a + m + 1` read only cells of
the local fine array, without its halo, and the local fine cells read only those coarse cells. -/
theorem overlap_flux_cells {a m : ℤ} :
    (∀ I ∈ Icc (a + 1) (a + m + 1), Icc (2 * I - 1) (2 * I) ⊆ Icc (2 * a + 1) (2 * a + 2 * m + 2)) ∧
      ∀ i ∈ Icc (2 * a + 1) (2 * a + 2 * m + 2), (i + 1) / 2 ∈ Icc (a + 1) (a + m + 1) := by
  constructor
  · intro I hI i hi
    simp only [mem_Icc] at *; omega
  · intro i hi
    simp only [mem_Icc] at *; omega

/-- Every padded cell is computed by the rank or by a neighbor, if `m ≥ 2` (at least 4 local cells). -/
theorem overlap_cells_source {ρ m I : ℤ} (hm : 2 ≤ m) (hI : I ∈ Icc (ρ * m) (ρ * m + m + 3)) :
    ∃ σ ∈ Icc (ρ - 1) (ρ + 1), I ∈ Icc (σ * m + 1) (σ * m + m + 1) := by
  simp only [mem_Icc] at *
  obtain h | h | h : I = ρ * m ∨ ρ * m + 1 ≤ I ∧ I ≤ ρ * m + m + 1 ∨ ρ * m + m + 2 ≤ I := by omega
  · exact ⟨ρ - 1, by omega, by rw [sub_mul]; omega⟩
  · exact ⟨ρ, by omega, h⟩
  · exact ⟨ρ + 1, by omega, by rw [add_mul]; omega⟩

/-- Every padded face is computed by the rank or by a neighbor. -/
theorem overlap_faces_source {ρ m I : ℤ} (hm : 1 ≤ m) (hI : I ∈ Icc (ρ * m) (ρ * m + m + 1)) :
    ∃ σ ∈ Icc (ρ - 1) (ρ + 1), I ∈ Icc (σ * m + 1) (σ * m + m) := by
  simp only [mem_Icc] at *
  obtain h | h | h : I = ρ * m ∨ ρ * m + 1 ≤ I ∧ I ≤ ρ * m + m ∨ ρ * m + m + 1 ≤ I := by omega
  · exact ⟨ρ - 1, by omega, by rw [sub_mul]; omega⟩
  · exact ⟨ρ, by omega, h⟩
  · exact ⟨ρ + 1, by omega, by rw [add_mul]; omega⟩

/-- **BPX in the overlapping layout, `Vx`.** Faces along the first axis, cells along the second, `m₁ l + 2` by
`m₂ l + 2` local cells on level `l`, halved exactly from level to level. With the padded residual of every
level valid on the way down, every rank's ascent gives the global correction on its padded array.
`Vy` is the same with the axes swapped. -/
theorem bpx_overlap_independent {restrict prolong : ℕ → (ℤ × ℤ → ℝ) → ℤ × ℤ → ℝ}
    (hR : ∀ l, DependsOn (restrict l) fun p =>
      Icc (2 * p.1 - 1) (2 * p.1 + 1) ×ˢ Icc (2 * p.2 - 2) (2 * p.2 + 1))
    (hP : ∀ l, DependsOn (prolong l) fun p => Icc (p.1 / 2) (p.1 / 2 + 1) ×ˢ Icc (p.2 / 2) (p.2 / 2 + 1))
    {m₁ m₂ : ℕ → ℤ} {L : ℕ} (hm : ∀ l < L, m₁ l = 2 * m₁ (l + 1) ∧ m₂ l = 2 * m₂ (l + 1))
    {r₀ : ℤ × ℤ → ℝ} {d : ℕ → ℤ × ℤ → ℝ} {r' d' : ℤ × ℤ → ℕ → ℤ × ℤ → ℝ}
    (hd : ∀ ρ : ℤ × ℤ, ∀ l ≤ L, ∀ i ∈ Icc (ρ.1 * m₁ l) (ρ.1 * m₁ l + m₁ l + 1) ×ˢ
      Icc (ρ.2 * m₂ l) (ρ.2 * m₂ l + m₂ l + 3), d' ρ l i = d l i)
    (h0 : ∀ ρ : ℤ × ℤ, ∀ i ∈ Icc (ρ.1 * m₁ 0) (ρ.1 * m₁ 0 + m₁ 0 + 1) ×ˢ
      Icc (ρ.2 * m₂ 0) (ρ.2 * m₂ 0 + m₂ 0 + 3), r' ρ 0 i = r₀ i)
    (hex : ∀ ρ : ℤ × ℤ, ∀ l < L, ∀ I ∈ Icc (ρ.1 * m₁ (l + 1)) (ρ.1 * m₁ (l + 1) + m₁ (l + 1) + 1) ×ˢ
      Icc (ρ.2 * m₂ (l + 1)) (ρ.2 * m₂ (l + 1) + m₂ (l + 1) + 3),
      ∃ σ : ℤ × ℤ, I ∈ Icc (σ.1 * m₁ (l + 1) + 1) (σ.1 * m₁ (l + 1) + m₁ (l + 1)) ×ˢ
        Icc (σ.2 * m₂ (l + 1) + 1) (σ.2 * m₂ (l + 1) + m₂ (l + 1) + 1) ∧
        r' ρ (l + 1) I = restrict l (r' σ l) I) (ρ : ℤ × ℤ) :
    ∀ i ∈ Icc (ρ.1 * m₁ 0) (ρ.1 * m₁ 0 + m₁ 0 + 1) ×ˢ Icc (ρ.2 * m₂ 0) (ρ.2 * m₂ 0 + m₂ 0 + 3),
      correction prolong (d' ρ) (r' ρ) L 0 i = correction prolong d (residual restrict r₀) L 0 i := by
  refine bpx_decomposition_independent
    (own := fun l ρ => Icc (ρ.1 * m₁ l + 1) (ρ.1 * m₁ l + m₁ l) ×ˢ
      Icc (ρ.2 * m₂ l + 1) (ρ.2 * m₂ l + m₂ l + 1))
    (pad := fun l ρ => Icc (ρ.1 * m₁ l) (ρ.1 * m₁ l + m₁ l + 1) ×ˢ
      Icc (ρ.2 * m₂ l) (ρ.2 * m₂ l + m₂ l + 3)) hR hP ?_ ?_ hd h0 hex ρ L 0 (by omega)
  all_goals
    intro l hl ρ p hp q hq
    obtain ⟨h1, h2⟩ := hm l hl
    have h3 : ρ.1 * m₁ l = 2 * (ρ.1 * m₁ (l + 1)) := by rw [h1]; ring
    have h4 : ρ.2 * m₂ l = 2 * (ρ.2 * m₂ (l + 1)) := by rw [h2]; ring
    simp only [mem_prod, mem_Icc] at *
    omega

/-! #### Merged last cell

`D` ranks along the axis, `D m` coarse cells and `2 D m + 1` fine ones, so coarse face `D m - 1` is the last
interior one and reads fine face `2 D m`. -/

/-- **Merged faces, `m ≥ 2`** (at least 4 coarse cells per rank): every face a rank computes reads only its
padded fine array, the extra read of the last coarse face included. -/
theorem merged_faces_children {D ρ m I i : ℤ} (hm : 2 ≤ m) (hρ : ρ < D) (hI : I ∈ Icc (ρ * m + 1) (ρ * m + m))
    (hi : 2 * I - 1 ≤ i ∧ i ≤ 2 * I + 1 ∨ I = D * m - 1 ∧ i = 2 * I + 2) :
    i ∈ Icc (2 * (ρ * m)) (2 * (ρ * m) + 2 * m + 1) := by
  simp only [mem_Icc] at *
  obtain h | ⟨h, rfl⟩ := hi
  · omega
  · obtain e | e : ρ = D - 1 ∨ ρ + 2 ≤ D := by omega
    · subst e
      rw [sub_mul] at *
      omega
    · have : (ρ + 2) * m ≤ D * m := by gcongr
      rw [add_mul] at this
      omega

/-- **Merged faces, `m = 1`** (3 coarse cells per rank): the second-last rank computes the last coarse face
`D - 1`, whose fourth fine face `2D` lies beyond its padded fine array, `.. 2(D - 2) + 3`. -/
theorem merged_faces_too_small (D : ℤ) :
    D - 1 ∈ Icc ((D - 2) * 1 + 1) ((D - 2) * 1 + 1) ∧ 2 * (D - 1) + 2 ∉ Icc (2 * (D - 2)) (2 * (D - 2) + 3) := by
  simp only [mem_Icc]
  omega

/-- That fourth weight is 1/3 on a uniform grid, not zero. -/
theorem merged_faces_extra_weight (x₀ : ℚ) {h : ℚ} (hh : h ≠ 0) (n : ℤ) :
    entry (mergedChildFaces (tFaceMerged (uniform x₀ h) n) n n) (2 * n + 2) = 1 / 3 := by
  rw [← (tFaceMerged_uniform x₀ hh n).2]
  simp only [entry, mergedChildFaces, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]
  split_ifs <;> first | omega | simp

/-- **Merged cells, `m ≥ 3`** (at least 5 coarse cells per rank): every cell a rank computes reads only its
padded fine array on any grid, the extra read of the second-last coarse cell included. -/
theorem merged_cells_children {D ρ m I i : ℤ} (hm : 3 ≤ m) (hρ : ρ < D)
    (hI : I ∈ Icc (ρ * m + 1) (ρ * m + m + 1))
    (hi : 2 * I - 2 ≤ i ∧ i ≤ 2 * I + 1 ∨ I = D * m - 1 ∧ i = 2 * I + 2) :
    i ∈ Icc (2 * (ρ * m)) (2 * (ρ * m) + 2 * m + 3) := by
  simp only [mem_Icc] at *
  obtain h | ⟨h, rfl⟩ := hi
  · omega
  · obtain e | e : ρ = D - 1 ∨ ρ + 2 ≤ D := by omega
    · subst e
      rw [sub_mul] at *
      omega
    · have : (ρ + 2) * m ≤ D * m := by gcongr
      rw [add_mul] at this
      omega

/-- **Merged cells, `m = 2`** (4 coarse cells per rank): the second-last rank computes the second-last coarse
cell `2D - 1`, whose extra fine cell `4D` lies beyond its padded fine array. The weight of that cell is zero
on a uniform grid and can be nonzero on a refined one (`merged_refined_support`). -/
theorem merged_cells_too_small (D : ℤ) :
    2 * D - 1 ∈ Icc ((D - 2) * 2 + 1) ((D - 2) * 2 + 2 + 1) ∧
      2 * (2 * D - 1) + 2 ∉ Icc (2 * ((D - 2) * 2)) (2 * ((D - 2) * 2) + 2 * 2 + 3) := by
  simp only [mem_Icc]
  omega

/-- Merged faces and cells, way up: the coarse index below an ordinary bracket, which only the last fine
indices `2 D m` use, is still in the padded coarse array. -/
theorem merged_parents {D ρ m : ℤ} (hm : 1 ≤ m) (hρ : ρ < D) (h : 2 * (ρ * m) ≤ 2 * (D * m)) :
    D * m - 1 ∈ Ici (ρ * m) := by
  have : (ρ + 1) * m ≤ D * m := by gcongr; omega
  rw [add_mul] at this
  simp only [mem_Ici]
  omega

end Overlap

end JustRelax.Decomposition
