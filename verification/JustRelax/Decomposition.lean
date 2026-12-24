module

public import Mathlib.Analysis.Complex.Basic
public import Mathlib.Tactic.Linarith

@[expose] public section

/-!
# Decomposition independence of the FSAI preconditioner

A rank evaluates a stencil on a local array. Entries it did not compute or receive hold arbitrary values.
The statements give the entries that must be correct for the result to equal the global evaluation, and
show for the halo entries that they cannot be dropped. A message is modeled by its effect: the received
entry equals the value the sending rank holds. Nothing here models a communication library.
-/

namespace JustRelax.Decomposition

open Set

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

end JustRelax.Decomposition
