module

public import JustRelax.Decomposition
public import Mathlib.Algebra.Order.Field.Basic
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.NormNum
public import Mathlib.Tactic.SplitIfs

@[expose] public section

/-!
# Rank independence of the free-surface stabilization and of the velocity extension into the air

`fssa_residual` (`src/stokes/VelocityKernels.jl`) and `_extend_velocity_into_air!`
(`src/variational_stokes/mask.jl`) run on every rank with the bounds of the local array. In global
indices a rank therefore evaluates the same function with its own index box in place of the global
one: `faceGrad`, `fssaRow` and `extend` take the box as an argument, and `box = global box` is the
run on one rank.

* `rank_independent_iff`, `determined_iff_reads`: when a boundary-aware stencil on a rank equals the
  global one.
* `exch`, `exch_correct_iff`: the halo exchange, and the widths for which it repairs an array whose
  outermost layers are wrong. `exch2_correct` is the exchange along two axes in sequence.
* `fssaRow_local`, `extend_local`: the entries that a rank computes correctly.
* `fssa_ranks`, `extend_ranks`: computation followed by an exchange gives the one-rank result in every
  entry of every rank.
* `fssa_default_wrong`, `extend_default_wrong`, `fssa_vertical_wrong`: counterexamples on two ranks.

Rank `ρ` along an axis holds the global indices `ρ (s - ol) + 1 .. ρ (s - ol) + s` of an array with `s`
local entries of which neighbors share `ol`. Velocities are indexed without their ghost layer.
A periodic direction split over ranks is not covered (`check_periodic_bcs` rejects it).
-/

namespace JustRelax.RankIndependence

open Set JustRelax.Decomposition

/-! ### Criterion -/

section Criterion

variable {ι κ α β B : Type*}

/-- `F · i` takes the same value on two arrays that agree on `S`. -/
def Determined (F : (ι → α) → κ → β) (i : κ) (S : Set ι) : Prop :=
  ∀ u u', (∀ j ∈ S, u' j = u j) → F u' i = F u i

/-- The entries that `F · i` reads: a change of that entry alone can change the value. -/
def Reads (F : (ι → α) → κ → β) (i : κ) : Set ι :=
  {j | ∃ u u', (∀ k, k ≠ j → u' k = u k) ∧ F u' i ≠ F u i}

/-- **Sufficient condition.** `K b` is the stencil with boundary information `b`; a rank uses `bL i`, one
rank uses `bG i`. If they agree on the evaluated points and the stencil stays inside the entries that
are correct on the rank, the results agree. -/
theorem rank_independent {K : B → (ι → α) → κ → β} {N : B → κ → Set ι} (hK : ∀ b, DependsOn (K b) (N b))
    {bL bG : κ → B} {own : Set κ} {valid : Set ι} (hb : ∀ i ∈ own, bL i = bG i)
    (hN : ∀ i ∈ own, N (bG i) i ⊆ valid) {u u' : ι → α} (hu : ∀ j ∈ valid, u' j = u j) :
    ∀ i ∈ own, K (bL i) u' i = K (bG i) u i := fun i hi => by
  rw [hb i hi]
  exact hK _ u u' i fun j hj => hu j (hN i hi hj)

/-- **Criterion.** The rank result `L u' i` equals the global one `G u i` for all fields and all contents of
the other entries, if and only if `L` and `G` are the same stencil at `i` (the boundary predicate is the
global one) and `G` at `i` is determined by the correct entries. -/
theorem rank_independent_iff {L G : (ι → α) → κ → β} {i : κ} {valid : Set ι} :
    (∀ u u', (∀ j ∈ valid, u' j = u j) → L u' i = G u i) ↔
      (∀ u, L u i = G u i) ∧ Determined G i valid := by
  constructor
  · intro h
    have h1 : ∀ u, L u i = G u i := fun u => h u u fun _ _ => rfl
    exact ⟨h1, fun u u' hu => (h1 u').symm.trans (h u u' hu)⟩
  · rintro ⟨h1, h2⟩ u u' hu
    rw [h1, h2 u u' hu]

/-- For a finite stencil the second condition says that every entry read is a correct one. -/
theorem determined_iff_reads {F : (ι → α) → κ → β} {i : κ} {valid : Set ι} (N : Finset ι)
    (hN : Determined F i N) : Determined F i valid ↔ Reads F i ⊆ valid := by
  classical
  constructor
  · rintro h j ⟨u, u', hu, hne⟩
    by_contra hj
    exact hne (h u u' fun k hk => hu k fun e => hj (e ▸ hk))
  · intro h u u' hu
    have key : ∀ M : Finset ι, F (fun j => if j ∈ M then u' j else u j) i = F u i := by
      intro M
      induction M using Finset.induction_on with
      | empty => simp
      | insert a M ha ih =>
        rw [← ih]
        by_contra hne
        by_cases hv : a ∈ valid
        · refine hne (congrArg (F · i) (funext fun j => ?_))
          by_cases e : j = a
          · subst e
            simp [ha, hu j hv]
          · simp [e]
        · refine hv (h ⟨_, _, fun k hk => ?_, hne⟩)
          simp [hk]
    rw [← key N]
    refine hN _ _ fun j hj => ?_
    simp [Finset.mem_coe.mp hj]

end Criterion

/-! ### Halo exchange -/

section Exchange

variable {β : Type*}

/-- `update_halo!` along one axis with `D` ranks and `s` local entries, `ol` of them shared. A rank receives
its lowest `hl` and highest `hh` layers; ImplicitGlobalGrid has `hl = hh`. -/
def exch (D s ol hl hh : ℤ) (loc : ℤ → ℤ → β) (ρ i : ℤ) : β :=
  if 0 < ρ ∧ i ≤ hl then loc (ρ - 1) (i + (s - ol))
  else if ρ < D - 1 ∧ s - hh < i then loc (ρ + 1) (i - (s - ol))
  else loc ρ i

/-- Entry `i` of rank `ρ` is computed correctly when the lowest `g` and highest `g'` layers are wrong next to
a neighbor, and none is wrong at a physical boundary. -/
def Good (D s g g' ρ i : ℤ) : Prop := (ρ = 0 ∨ g < i) ∧ (ρ = D - 1 ∨ i ≤ s - g')

/-- If the received layers cover the wrong ones and are sent from correct ones, every entry of every rank is
correct after the exchange. -/
theorem exch_correct {D s ol hl hh g g' : ℤ} (h1 : g ≤ hl) (h2 : g' ≤ hh) (h3 : hl ≤ ol - g')
    (h4 : hh ≤ ol - g) (h5 : g ≤ s - ol) (h6 : g' ≤ s - ol) {U : ℤ → β} {loc : ℤ → ℤ → β}
    (h : ∀ ρ i, 0 ≤ ρ → ρ < D → 1 ≤ i → i ≤ s → Good D s g g' ρ i → loc ρ i = U (ρ * (s - ol) + i))
    {ρ i : ℤ} (hρ : 0 ≤ ρ) (hD : ρ < D) (hi : 1 ≤ i) (his : i ≤ s) (hol : 0 ≤ s - ol) (hg : 0 ≤ g)
    (hg' : 0 ≤ g') : exch D s ol hl hh loc ρ i = U (ρ * (s - ol) + i) := by
  unfold exch
  split_ifs with a b
  · rw [h (ρ - 1) _ (by omega) (by omega) (by omega) (by omega) ⟨by omega, by omega⟩]
    congr 1; ring
  · rw [h (ρ + 1) _ (by omega) (by omega) (by omega) (by omega) ⟨by omega, by omega⟩]
    congr 1; ring
  · exact h ρ i hρ hD hi his ⟨by omega, by omega⟩

/-- **Exact widths.** With at least two ranks the exchange repairs every array with `g` wrong low and `g'` wrong
high layers if and only if the widths cover the wrong layers, `g ≤ hl` and `g' ≤ hh`, and no wrong layer is
sent, `hl ≤ ol - g'` and `hh ≤ ol - g`. -/
theorem exch_correct_iff {D s ol hl hh g g' : ℤ} (hD : 2 ≤ D) (hg : 0 ≤ g) (hg' : 0 ≤ g') (hgo : g ≤ ol)
    (hgo' : g' ≤ ol) (h5 : g ≤ s - ol) (h6 : g' ≤ s - ol) (hl0 : 0 ≤ hl) (hh0 : 0 ≤ hh) (hls : hl ≤ s)
    (hhs : hh ≤ s) :
    (∀ (U : ℤ → ℚ) (loc : ℤ → ℤ → ℚ),
      (∀ ρ i, 0 ≤ ρ → ρ < D → 1 ≤ i → i ≤ s → Good D s g g' ρ i → loc ρ i = U (ρ * (s - ol) + i)) →
      ∀ ρ i, 0 ≤ ρ → ρ < D → 1 ≤ i → i ≤ s → exch D s ol hl hh loc ρ i = U (ρ * (s - ol) + i)) ↔
    (g ≤ hl ∧ g' ≤ hh) ∧ hl ≤ ol - g' ∧ hh ≤ ol - g := by
  classical
  constructor
  · intro H
    have H' := H (fun _ => 0) (fun ρ i => if Good D s g g' ρ i then 0 else 1)
      (fun ρ i _ _ _ _ hG => by simp [hG])
    have bad : ∀ ρ i, ¬Good D s g g' ρ i → (if Good D s g g' ρ i then (0 : ℚ) else 1) ≠ 0 :=
      fun ρ i hG => by simp [hG]
    refine ⟨⟨?_, ?_⟩, ?_, ?_⟩ <;> by_contra hc
    · have := H' (D - 1) (hl + 1) (by omega) (by omega) (by omega) (by omega)
      rw [exch, ite_eq_right (by omega), ite_eq_right (by omega)] at this
      exact bad _ _ (by unfold Good; omega) this
    · have := H' 0 (s - hh) (by omega) (by omega) (by omega) (by omega)
      rw [exch, ite_eq_right (by omega), ite_eq_right (by omega)] at this
      exact bad _ _ (by unfold Good; omega) this
    · have := H' (D - 1) hl (by omega) (by omega) (by omega) (by omega)
      rw [exch, ite_eq_left (by omega)] at this
      exact bad _ _ (by unfold Good; omega) this
    · have := H' 0 (s - hh + 1) (by omega) (by omega) (by omega) (by omega)
      rw [exch, ite_eq_right (by omega), ite_eq_left (by omega)] at this
      exact bad _ _ (by unfold Good; omega) this
  · rintro ⟨⟨h1, h2⟩, h3, h4⟩ U loc h ρ i a b c d
    exact exch_correct h1 h2 h3 h4 h5 h6 h a b c d (by omega) hg hg'

/-- Width of `update_overlap_halo!` for an array that shares `ol` layers. -/
def overlapWidth (ol : ℤ) : ℤ := max 1 (ol / 2)

/-- A velocity component across its own direction has a ghost layer: `o` shared cells are `o + 2` shared
layers. The ghost and the outermost cell are wrong (`g = 2`). The whole-overlap width satisfies
`exch_correct_iff` for every `o ≥ 2`; a width of one layer never does. -/
theorem transverse_width (o : ℤ) :
    (2 ≤ o → (2 ≤ overlapWidth (o + 2) ∧ overlapWidth (o + 2) ≤ (o + 2) - 2)) ∧ ¬(2 : ℤ) ≤ 1 := by
  unfold overlapWidth
  omega

/-- The normal component along its own direction has `o + 1` shared faces. With a `RockRatio` the outermost
face below (`g = 1`) and the two outermost faces above (`g' = 2`) are wrong. One symmetric width `h`
exists only for `o ≥ 3`, and the whole-overlap width is one. -/
theorem normal_width (o : ℤ) :
    ((∃ h, (1 ≤ h ∧ 2 ≤ h) ∧ h ≤ (o + 1) - 2 ∧ h ≤ (o + 1) - 1) ↔ 3 ≤ o) ∧
      (3 ≤ o → 2 ≤ overlapWidth (o + 1) ∧ overlapWidth (o + 1) ≤ (o + 1) - 2) ∧ overlapWidth (2 + 1) = 1 := by
  refine ⟨⟨fun ⟨h, a⟩ => by omega, fun h => ⟨2, by omega⟩⟩, ?_, ?_⟩ <;> unfold overlapWidth <;> omega

/-- Exchange along the first axis, then along the second one with the result. -/
def exch2 (D₁ s₁ o₁ hl₁ hh₁ D₂ s₂ o₂ hl₂ hh₂ : ℤ) (loc : ℤ → ℤ → ℤ → ℤ → β) (ρ₁ ρ₂ i j : ℤ) : β :=
  exch D₂ s₂ o₂ hl₂ hh₂ (fun σ₂ j' => exch D₁ s₁ o₁ hl₁ hh₁ (fun σ₁ i' => loc σ₁ σ₂ i' j') ρ₁ i) ρ₂ j

/-- The corner block comes from the diagonal neighbor, although a message only goes to a face neighbor. -/
theorem exch2_corner {D₁ s₁ o₁ hl₁ hh₁ D₂ s₂ o₂ hl₂ hh₂ : ℤ} (loc : ℤ → ℤ → ℤ → ℤ → β) {ρ₁ ρ₂ i j : ℤ}
    (h₁ : 0 < ρ₁ ∧ i ≤ hl₁) (h₂ : 0 < ρ₂ ∧ j ≤ hl₂) :
    exch2 D₁ s₁ o₁ hl₁ hh₁ D₂ s₂ o₂ hl₂ hh₂ loc ρ₁ ρ₂ i j =
      loc (ρ₁ - 1) (ρ₂ - 1) (i + (s₁ - o₁)) (j + (s₂ - o₂)) := by
  unfold exch2 exch
  rw [ite_eq_left h₂]
  dsimp only
  rw [ite_eq_left h₁]

/-- Two axes: the entries correct along both axes are enough. This covers the corners of a 2 × 2 layout. -/
theorem exch2_correct {D₁ s₁ o₁ hl₁ hh₁ g₁ g₁' D₂ s₂ o₂ hl₂ hh₂ g₂ g₂' : ℤ}
    (h₁ : (g₁ ≤ hl₁ ∧ g₁' ≤ hh₁) ∧ hl₁ ≤ o₁ - g₁' ∧ hh₁ ≤ o₁ - g₁) (hs₁ : g₁ ≤ s₁ - o₁ ∧ g₁' ≤ s₁ - o₁)
    (h₂ : (g₂ ≤ hl₂ ∧ g₂' ≤ hh₂) ∧ hl₂ ≤ o₂ - g₂' ∧ hh₂ ≤ o₂ - g₂) (hs₂ : g₂ ≤ s₂ - o₂ ∧ g₂' ≤ s₂ - o₂)
    (hg : (0 ≤ g₁ ∧ 0 ≤ g₁') ∧ 0 ≤ g₂ ∧ 0 ≤ g₂') {U : ℤ → ℤ → β} {loc : ℤ → ℤ → ℤ → ℤ → β}
    (h : ∀ ρ₁ ρ₂ i j, 0 ≤ ρ₁ → ρ₁ < D₁ → 0 ≤ ρ₂ → ρ₂ < D₂ → 1 ≤ i → i ≤ s₁ → 1 ≤ j → j ≤ s₂ →
      Good D₁ s₁ g₁ g₁' ρ₁ i → Good D₂ s₂ g₂ g₂' ρ₂ j →
      loc ρ₁ ρ₂ i j = U (ρ₁ * (s₁ - o₁) + i) (ρ₂ * (s₂ - o₂) + j))
    {ρ₁ ρ₂ i j : ℤ} (a₁ : 0 ≤ ρ₁) (b₁ : ρ₁ < D₁) (a₂ : 0 ≤ ρ₂) (b₂ : ρ₂ < D₂) (c₁ : 1 ≤ i) (d₁ : i ≤ s₁)
    (c₂ : 1 ≤ j) (d₂ : j ≤ s₂) :
    exch2 D₁ s₁ o₁ hl₁ hh₁ D₂ s₂ o₂ hl₂ hh₂ loc ρ₁ ρ₂ i j =
      U (ρ₁ * (s₁ - o₁) + i) (ρ₂ * (s₂ - o₂) + j) := by
  obtain ⟨⟨hg1, hg2⟩, hg3, hg4⟩ := hg
  refine exch_correct (U := fun q => U (ρ₁ * (s₁ - o₁) + i) q) h₂.1.1 h₂.1.2 h₂.2.1 h₂.2.2 hs₂.1 hs₂.2
    (fun σ₂ j' e1 e2 e3 e4 hG => ?_) a₂ b₂ c₂ d₂ (by omega) hg3 hg4
  exact exch_correct (U := fun q => U q (σ₂ * (s₂ - o₂) + j')) h₁.1.1 h₁.1.2 h₁.2.1 h₁.2.2 hs₁.1 hs₁.2
    (fun σ₁ i' f1 f2 f3 f4 hG' => h σ₁ σ₂ i' j' f1 f2 e1 e2 f3 f4 e3 e4 hG' hG) a₁ b₁ c₁ d₁ (by omega) hg1 hg2

end Exchange

variable {K : Type*} [Field K] [LinearOrder K]

/-! ### Free-surface stabilization -/

section FSSA

/-- `_fssa_face_gradient` on the cells `lo..hi`: face `f` lies between the cells `f - 1` and `f`; `w` is the
inverse center spacing. The wall faces `lo` and `hi + 1` carry no gradient unless `per`. -/
def faceGrad (lo hi : ℤ) (per : Bool) (g w : ℤ → K) (f : ℤ) : K :=
  if per = true ∨ lo < f ∧ f ≤ hi then
    (g (if hi < f then lo else f) - g (if f = lo then hi else f - 1)) * w (if f = lo then hi else f - 1)
  else 0

omit [LinearOrder K] in
/-- Evaluating with local bounds on the local array is evaluating with the global box of the rank. -/
theorem faceGrad_shift (a lo hi : ℤ) (per : Bool) (g w : ℤ → K) (f : ℤ) :
    faceGrad lo hi per (fun i => g (a + i)) (fun i => w (a + i)) f =
      faceGrad (a + lo) (a + hi) per g w (a + f) := by
  unfold faceGrad
  have e1 : (a + lo < a + f ∧ a + f ≤ a + hi) ↔ (lo < f ∧ f ≤ hi) := by omega
  have e2 : a + hi < a + f ↔ hi < f := by omega
  have e3 : a + f = a + lo ↔ f = lo := by omega
  simp only [e1, e2, e3, apply_ite (fun i => a + i), add_sub_assoc]

omit [LinearOrder K] in
/-- A rank gets the gradient of an interior face right from its own cells. -/
theorem faceGrad_local {lo hi Lo Hi f : ℤ} {per : Bool} {g g' w w' : ℤ → K} (hL : Lo ≤ lo) (hH : hi ≤ Hi)
    (hg : ∀ k ∈ Icc lo hi, g' k = g k) (hw : ∀ k ∈ Icc lo hi, w' k = w k)
    (hf : (lo < f ∧ f ≤ hi) ∨ per = false ∧ (f = lo ∧ lo = Lo ∨ f = hi + 1 ∧ hi = Hi)) :
    faceGrad lo hi per g' w' f = faceGrad Lo Hi per g w f := by
  unfold faceGrad
  obtain ⟨h1, h2⟩ | ⟨rfl, h⟩ := hf
  · rw [ite_eq_left (Or.inr ⟨h1, h2⟩), ite_eq_left (Or.inr ⟨by omega, by omega⟩),
      ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      hg f ⟨by omega, h2⟩, hg (f - 1) ⟨by omega, by omega⟩, hw (f - 1) ⟨by omega, by omega⟩]
  · rw [ite_eq_right (by simp; omega), ite_eq_right (by simp; omega)]

/-- **The wall predicate must be the global one.** Without periodicity the rank formula is the global one at a
face `f`, for all fields, if and only if the rank calls `f` a wall exactly when the global grid does. -/
theorem faceGrad_wall_iff {lo hi Lo Hi f : ℤ} (hL : Lo ≤ lo) (hH : hi ≤ Hi) :
    (∀ g w : ℤ → ℚ, faceGrad lo hi false g w f = faceGrad Lo Hi false g w f) ↔
      ((lo < f ∧ f ≤ hi) ↔ (Lo < f ∧ f ≤ Hi)) := by
  constructor
  · intro h
    have := h (fun k => k) (fun _ => 1)
    by_contra hc
    have h1 : ¬(lo < f ∧ f ≤ hi) := fun a => hc ⟨fun _ => by omega, fun _ => a⟩
    have h2 : Lo < f ∧ f ≤ Hi := by
      by_contra a
      exact hc ⟨fun b => absurd b h1, fun b => absurd b a⟩
    unfold faceGrad at this
    rw [ite_eq_right (by simpa using h1), ite_eq_left (Or.inr h2), ite_eq_right (by omega),
      ite_eq_right (by omega)] at this
    push_cast at this
    norm_num at this
  · intro h g w
    by_cases a : lo < f ∧ f ≤ hi
    · exact faceGrad_local hL hH (fun _ _ => rfl) (fun _ _ => rfl) (Or.inl a)
    · unfold faceGrad
      rw [ite_eq_right (by simpa using a), ite_eq_right (by simpa using fun x => not_le.mp fun y => a (h.mpr ⟨x, y⟩))]

/-- A periodic flag applied to the local box wraps to the last cell of the rank, not to the last global one. -/
theorem faceGrad_periodic_wrong : ∃ g : ℤ → ℚ,
    faceGrad 1 3 true g (fun _ => 1) 1 ≠ faceGrad 1 4 true g (fun _ => 1) 1 :=
  ⟨fun k => if k = 4 then 1 else 0, by norm_num [faceGrad]⟩

/-- `_fssa_above`: the cell above, or the next one if the face on top of it (`φ i (k + 1)`) is inactive.
`φ = 1` stands for the solvers without a `RockRatio`. -/
def above (hi₂ : ℤ) (φ : ℤ → ℤ → K) (i k : ℤ) : ℤ := if k < hi₂ ∧ φ i (k + 1) = 0 then k + 1 else k

/-- `fssa_residual` without the factor `dt`, on the cells `lo₁..hi₁ × ..hi₂`, for the row between the cells
`(i, j)` and `(i, j + 1)`, `j < hi₂`. `g` is `ρg`, weighted by the rock fraction with a `RockRatio`. -/
def fssaRow (lo₁ hi₁ hi₂ : ℤ) (g φ Vx Vy : ℤ → ℤ → K) (w₁ w₂ : ℤ → K) (i j : ℤ) : K :=
  Vy i (j + 1) * min ((g i (above hi₂ φ i (j + 1)) - g i j) * w₂ j) 0 +
    (Vx i j * faceGrad lo₁ hi₁ false (g · j) w₁ i +
      Vx i (j + 1) * faceGrad lo₁ hi₁ false (g · (j + 1)) w₁ i +
      Vx (i + 1) j * faceGrad lo₁ hi₁ false (g · j) w₁ (i + 1) +
      Vx (i + 1) (j + 1) * faceGrad lo₁ hi₁ false (g · (j + 1)) w₁ (i + 1)) / 4

/-- **What a rank computes correctly.** With correct `ρg`, rock fractions and velocities on its own box, the row
is the global one except in the outermost cells next to a neighbor along `x`, and in the last row below a
neighbor along the vertical when the face on top of the local box is inactive. The row reads the
diagonal cells `(i ± 1, j + 1)`. -/
theorem fssaRow_local {lo₁ hi₁ lo₂ hi₂ Lo₁ Hi₁ Hi₂ i j : ℤ} {g g' φ φ' Vx Vx' Vy Vy' : ℤ → ℤ → K}
    {w₁ w₁' w₂ w₂' : ℤ → K} (hL : Lo₁ ≤ lo₁) (hH : hi₁ ≤ Hi₁) (hH₂ : hi₂ ≤ Hi₂)
    (hg : ∀ k ∈ Icc lo₁ hi₁, ∀ l ∈ Icc lo₂ hi₂, g' k l = g k l)
    (hφ : ∀ k ∈ Icc lo₁ hi₁, ∀ l ∈ Icc lo₂ (hi₂ + 1), φ' k l = φ k l)
    (hx : ∀ k ∈ Icc lo₁ (hi₁ + 1), ∀ l ∈ Icc lo₂ hi₂, Vx' k l = Vx k l)
    (hy : ∀ k ∈ Icc lo₁ hi₁, ∀ l ∈ Icc lo₂ (hi₂ + 1), Vy' k l = Vy k l)
    (hw₁ : ∀ k ∈ Icc lo₁ hi₁, w₁' k = w₁ k) (hw₂ : ∀ l ∈ Icc lo₂ hi₂, w₂' l = w₂ l)
    (hi : i ∈ Icc lo₁ hi₁) (hj : lo₂ ≤ j ∧ j < hi₂) (h1 : lo₁ < i ∨ lo₁ = Lo₁) (h2 : i < hi₁ ∨ hi₁ = Hi₁)
    (h3 : j + 1 < hi₂ ∨ hi₂ = Hi₂ ∨ φ i (hi₂ + 1) ≠ 0) :
    fssaRow lo₁ hi₁ hi₂ g' φ' Vx' Vy' w₁' w₂' i j = fssaRow Lo₁ Hi₁ Hi₂ g φ Vx Vy w₁ w₂ i j := by
  obtain ⟨hi1, hi2⟩ := hi
  obtain ⟨hj1, hj2⟩ := hj
  have e : ∀ l ∈ Icc lo₂ hi₂, ∀ f, f = i ∨ f = i + 1 →
      faceGrad lo₁ hi₁ false (g' · l) w₁' f = faceGrad Lo₁ Hi₁ false (g · l) w₁ f := fun l hl f hf =>
    faceGrad_local hL hH (fun k hk => hg k hk l hl) hw₁ (by simp; omega)
  have ea : above hi₂ φ' i (j + 1) = above Hi₂ φ i (j + 1) ∧ above hi₂ φ' i (j + 1) ≤ hi₂ ∧
      lo₂ ≤ above hi₂ φ' i (j + 1) := by
    unfold above
    rw [hφ i ⟨hi1, hi2⟩ (j + 1 + 1) ⟨by omega, by omega⟩]
    by_cases hz : φ i (j + 1 + 1) = 0
    · have hne : j + 1 < hi₂ ∨ hi₂ = Hi₂ := by
        rcases h3 with h | h | h
        · exact Or.inl h
        · exact Or.inr h
        · by_contra hc
          exact h (by rw [show hi₂ + 1 = j + 1 + 1 by omega]; exact hz)
      simp only [hz, and_true]
      split_ifs <;> omega
    · simp only [hz, and_false, ite_false, true_and]
      constructor <;> omega
  unfold fssaRow
  rw [e j ⟨hj1, by omega⟩ i (Or.inl rfl), e j ⟨hj1, by omega⟩ (i + 1) (Or.inr rfl),
    e (j + 1) ⟨by omega, by omega⟩ i (Or.inl rfl), e (j + 1) ⟨by omega, by omega⟩ (i + 1) (Or.inr rfl),
    hx i ⟨hi1, by omega⟩ j ⟨hj1, by omega⟩, hx i ⟨hi1, by omega⟩ (j + 1) ⟨by omega, by omega⟩,
    hx (i + 1) ⟨by omega, by omega⟩ j ⟨hj1, by omega⟩,
    hx (i + 1) ⟨by omega, by omega⟩ (j + 1) ⟨by omega, by omega⟩,
    hy i ⟨hi1, hi2⟩ (j + 1) ⟨by omega, by omega⟩, hg i ⟨hi1, hi2⟩ j ⟨hj1, by omega⟩,
    hw₂ j ⟨hj1, by omega⟩, hg i ⟨hi1, hi2⟩ _ ⟨ea.2.2, ea.2.1⟩, ea.1]

/-- **The stabilized update on any `D₁ × D₂` layout.** Each rank holds `n₁ × n₂` cells, shares `o₁`, `o₂` of them
and computes the rows `1..n₁ × 1..n₂ - 1` from input that is correct on its box; `step` is the rest of the
update of that row. The exchange along `x` covers `hw ≥ 1` cell layers (one more with the ghost layer) and
sends none of the outermost ones. Along the vertical the topmost row must be received (`hh = 1`) unless all
faces are active (`g' = 0`). Then every rank holds the result of one rank in every row. -/
theorem fssa_ranks {D₁ D₂ n₁ n₂ o₁ o₂ hw hl hh g' : ℤ} (step : ℤ → ℤ → K → K)
    {g φ Vx Vy : ℤ → ℤ → K} {w₁ w₂ : ℤ → K} {gL φL VxL VyL : ℤ → ℤ → ℤ → ℤ → K} {w₁L w₂L : ℤ → ℤ → K}
    (ho₁ : o₁ < n₁) (ho₂ : o₂ < n₂) (hx : 1 ≤ hw ∧ hw ≤ o₁ - 1)
    (hy : (0 ≤ hl ∧ g' ≤ hh) ∧ hl ≤ o₂ - 1 - g' ∧ hh ≤ o₂ - 1)
    (hg' : g' = 1 ∨ g' = 0 ∧ ∀ i j, φ i j ≠ 0)
    (hin : ∀ ρ₁ ρ₂, ∀ k ∈ Icc (ρ₁ * (n₁ - o₁) + 1) (ρ₁ * (n₁ - o₁) + n₁ + 1),
      ∀ l ∈ Icc (ρ₂ * (n₂ - o₂) + 1) (ρ₂ * (n₂ - o₂) + n₂ + 1),
        gL ρ₁ ρ₂ k l = g k l ∧ φL ρ₁ ρ₂ k l = φ k l ∧ VxL ρ₁ ρ₂ k l = Vx k l ∧ VyL ρ₁ ρ₂ k l = Vy k l)
    (hw₁ : ∀ ρ, ∀ k ∈ Icc (ρ * (n₁ - o₁) + 1) (ρ * (n₁ - o₁) + n₁), w₁L ρ k = w₁ k)
    (hw₂ : ∀ ρ, ∀ k ∈ Icc (ρ * (n₂ - o₂) + 1) (ρ * (n₂ - o₂) + n₂), w₂L ρ k = w₂ k)
    {ρ₁ ρ₂ i j : ℤ} (a₁ : 0 ≤ ρ₁) (b₁ : ρ₁ < D₁) (a₂ : 0 ≤ ρ₂) (b₂ : ρ₂ < D₂) (c₁ : 1 ≤ i) (d₁ : i ≤ n₁)
    (c₂ : 1 ≤ j) (d₂ : j ≤ n₂ - 1) :
    exch2 D₁ n₁ o₁ hw hw D₂ (n₂ - 1) (o₂ - 1) hl hh (fun ρ₁ ρ₂ i j =>
      step (ρ₁ * (n₁ - o₁) + i) (ρ₂ * (n₂ - o₂) + j)
        (fssaRow (ρ₁ * (n₁ - o₁) + 1) (ρ₁ * (n₁ - o₁) + n₁) (ρ₂ * (n₂ - o₂) + n₂) (gL ρ₁ ρ₂) (φL ρ₁ ρ₂)
          (VxL ρ₁ ρ₂) (VyL ρ₁ ρ₂) (w₁L ρ₁) (w₂L ρ₂) (ρ₁ * (n₁ - o₁) + i) (ρ₂ * (n₂ - o₂) + j))) ρ₁ ρ₂ i j =
    step (ρ₁ * (n₁ - o₁) + i) (ρ₂ * (n₂ - o₂) + j)
      (fssaRow 1 ((D₁ - 1) * (n₁ - o₁) + n₁) ((D₂ - 1) * (n₂ - o₂) + n₂) g φ Vx Vy w₁ w₂
        (ρ₁ * (n₁ - o₁) + i) (ρ₂ * (n₂ - o₂) + j)) := by
  have hs : n₂ - 1 - (o₂ - 1) = n₂ - o₂ := by ring
  have hg0 : 0 ≤ g' ∧ g' ≤ 1 := by omega
  have := exch2_correct (D₁ := D₁) (s₁ := n₁) (o₁ := o₁) (hl₁ := hw) (hh₁ := hw) (g₁ := 1) (g₁' := 1)
    (D₂ := D₂) (s₂ := n₂ - 1) (o₂ := o₂ - 1) (hl₂ := hl) (hh₂ := hh) (g₂ := 0) (g₂' := g')
    (U := fun p q => step p q (fssaRow 1 ((D₁ - 1) * (n₁ - o₁) + n₁) ((D₂ - 1) * (n₂ - o₂) + n₂)
      g φ Vx Vy w₁ w₂ p q))
    (loc := fun ρ₁ ρ₂ i j => step (ρ₁ * (n₁ - o₁) + i) (ρ₂ * (n₂ - o₂) + j)
        (fssaRow (ρ₁ * (n₁ - o₁) + 1) (ρ₁ * (n₁ - o₁) + n₁) (ρ₂ * (n₂ - o₂) + n₂) (gL ρ₁ ρ₂) (φL ρ₁ ρ₂)
          (VxL ρ₁ ρ₂) (VyL ρ₁ ρ₂) (w₁L ρ₁) (w₂L ρ₂) (ρ₁ * (n₁ - o₁) + i) (ρ₂ * (n₂ - o₂) + j)))
    ⟨⟨hx.1, hx.1⟩, hx.2, hx.2⟩ ⟨by omega, by omega⟩ ⟨hy.1, hy.2.1, by omega⟩ ⟨by omega, by omega⟩
    ⟨⟨by omega, by omega⟩, le_refl _, hg0.1⟩ ?_ a₁ b₁ a₂ b₂ c₁ d₁ c₂ d₂
  · rw [hs] at this
    exact this
  intro σ₁ σ₂ i j e1 e2 e3 e4 e5 e6 e7 e8 G₁ G₂
  rw [hs]
  congr 1
  unfold Good at G₁ G₂
  have m₁ : 0 ≤ σ₁ * (n₁ - o₁) := mul_nonneg e1 (by omega)
  have m₁' : σ₁ * (n₁ - o₁) ≤ (D₁ - 1) * (n₁ - o₁) := mul_le_mul_of_nonneg_right (by omega) (by omega)
  have m₂' : σ₂ * (n₂ - o₂) ≤ (D₂ - 1) * (n₂ - o₂) := mul_le_mul_of_nonneg_right (by omega) (by omega)
  refine fssaRow_local (lo₂ := σ₂ * (n₂ - o₂) + 1) (by omega) (by omega) (by omega)
    (fun k hk l hl => (hin σ₁ σ₂ k ⟨hk.1, by have := hk.2; omega⟩ l ⟨hl.1, by have := hl.2; omega⟩).1)
    (fun k hk l hl => (hin σ₁ σ₂ k ⟨hk.1, by have := hk.2; omega⟩ l hl).2.1)
    (fun k hk l hl => (hin σ₁ σ₂ k hk l ⟨hl.1, by have := hl.2; omega⟩).2.2.1)
    (fun k hk l hl => (hin σ₁ σ₂ k ⟨hk.1, by have := hk.2; omega⟩ l hl).2.2.2)
    (hw₁ σ₁) (hw₂ σ₂) ⟨by omega, by omega⟩ ⟨by omega, by omega⟩ ?_ ?_ ?_
  · rcases G₁.1 with h | h
    · right; rw [h]; ring
    · left; omega
  · rcases G₁.2 with h | h
    · right; rw [h]
    · left; omega
  · rcases hg' with h | h
    · rcases G₂.2 with h' | h'
      · right; left; rw [h']
      · left; omega
    · exact Or.inr (Or.inr (h.2 _ _))

/-- **Counterexample along `x`.** Two ranks with 3 cells each, 2 shared. The one-cell step of `ρg` between the
global cells 1 and 2 is invisible to rank 1, whose first cell is 2. The default width exchanges no cell
layer (only the ghost), so the wrong row stays; one cell layer repairs it. -/
theorem fssa_default_wrong :
    let g : ℤ → ℤ → ℚ := fun i _ => if i = 1 then 1 else 0
    let row := fun lo hi : ℤ => fssaRow lo hi 2 g 1 1 1 1 1
    let loc := fun ρ i : ℤ => row (ρ + 1) (ρ + 3) (ρ + i) 1
    exch 2 3 2 0 0 loc 1 1 = 0 ∧ exch 2 3 2 1 1 loc 1 1 = -1 / 2 ∧ row 1 4 2 1 = -1 / 2 := by
  norm_num [exch, fssaRow, faceGrad, above]

/-- **Counterexample along the vertical, `RockRatio` only.** Two ranks with 3 cells each, 2 shared. Cell 3 is
the surface cell, half filled, and the face on top of it is inactive. Rank 0 computes the row between
the cells 2 and 3 without cell 4 and carries half of the density jump; rank 1 computes the same row
correctly. A row array shares one layer here, which a symmetric exchange does not touch; receiving
the topmost row from above repairs it. -/
theorem fssa_vertical_wrong :
    let g : ℤ → ℤ → ℚ := fun _ j => if j ≤ 2 then 1 else if j = 3 then 1 / 2 else 0
    let φ : ℤ → ℤ → ℚ := fun _ j => if j ≤ 3 then 1 else 0
    let row := fun hi₂ : ℤ => fssaRow 1 1 hi₂ g φ 0 1 1 1 1
    let loc := fun ρ j : ℤ => row (ρ + 3) (ρ + j)
    loc 0 2 = -1 / 2 ∧ loc 1 1 = -1 ∧ row 4 2 = -1 ∧
      exch 2 2 1 0 0 loc 0 2 = -1 / 2 ∧ exch 2 2 1 0 1 loc 0 2 = -1 := by
  norm_num [exch, fssaRow, faceGrad, above]

end FSSA

/-! ### Velocity extension into the air -/

section Extension

/-- `1` if `(i, j)` is an active entry of the box, else `0`. -/
def act (lo₁ hi₁ lo₂ hi₂ : ℤ) (φ : ℤ → ℤ → K) (i j : ℤ) : K :=
  if ((lo₁ ≤ i ∧ i ≤ hi₁) ∧ lo₂ ≤ j ∧ j ≤ hi₂) ∧ 0 < φ i j then 1 else 0

/-- Number of active neighbors. -/
def cnt (lo₁ hi₁ lo₂ hi₂ : ℤ) (φ : ℤ → ℤ → K) (i j : ℤ) : K :=
  act lo₁ hi₁ lo₂ hi₂ φ (i - 1) j + act lo₁ hi₁ lo₂ hi₂ φ (i + 1) j +
    act lo₁ hi₁ lo₂ hi₂ φ i (j - 1) + act lo₁ hi₁ lo₂ hi₂ φ i (j + 1)

/-- Sum of `V` over the active neighbors. -/
def total (lo₁ hi₁ lo₂ hi₂ : ℤ) (V φ : ℤ → ℤ → K) (i j : ℤ) : K :=
  act lo₁ hi₁ lo₂ hi₂ φ (i - 1) j * V (i - 1) j + act lo₁ hi₁ lo₂ hi₂ φ (i + 1) j * V (i + 1) j +
    act lo₁ hi₁ lo₂ hi₂ φ i (j - 1) * V i (j - 1) + act lo₁ hi₁ lo₂ hi₂ φ i (j + 1) * V i (j + 1)

/-- `_extend_velocity_into_air!` for the component along the first axis, on the faces `lo₁..hi₁` and the
cells `lo₂..hi₂`. The outermost faces along its own axis are not written. -/
def extend (lo₁ hi₁ lo₂ hi₂ : ℤ) (V φ : ℤ → ℤ → K) (i j : ℤ) : K :=
  if (lo₁ < i ∧ i < hi₁) ∧ ¬0 < φ i j ∧ cnt lo₁ hi₁ lo₂ hi₂ φ i j ≠ 0 then
    total lo₁ hi₁ lo₂ hi₂ V φ i j / cnt lo₁ hi₁ lo₂ hi₂ φ i j
  else V i j

/-- Active entries keep their value. -/
theorem extend_active {lo₁ hi₁ lo₂ hi₂ : ℤ} {V φ : ℤ → ℤ → K} {i j : ℤ} (h : 0 < φ i j) :
    extend lo₁ hi₁ lo₂ hi₂ V φ i j = V i j := by
  unfold extend
  rw [ite_eq_right fun a => a.2.1 h]

/-- **One pass.** The extension reads only active entries and writes only inactive ones, so a second pass
changes nothing: there is no iteration and no exchange inside it. -/
theorem extend_idem (lo₁ hi₁ lo₂ hi₂ : ℤ) (V φ : ℤ → ℤ → K) :
    extend lo₁ hi₁ lo₂ hi₂ (extend lo₁ hi₁ lo₂ hi₂ V φ) φ = extend lo₁ hi₁ lo₂ hi₂ V φ := by
  have e : ∀ k l, act lo₁ hi₁ lo₂ hi₂ φ k l * extend lo₁ hi₁ lo₂ hi₂ V φ k l =
      act lo₁ hi₁ lo₂ hi₂ φ k l * V k l := fun k l => by
    by_cases h : 0 < φ k l
    · rw [extend_active h]
    · rw [act, ite_eq_right fun a => h a.2, zero_mul, zero_mul]
  funext i j
  have ht : total lo₁ hi₁ lo₂ hi₂ (extend lo₁ hi₁ lo₂ hi₂ V φ) φ i j = total lo₁ hi₁ lo₂ hi₂ V φ i j := by
    unfold total
    rw [e, e, e, e]
  conv_lhs => rw [extend, ht]
  conv_rhs => rw [extend]
  by_cases h : (lo₁ < i ∧ i < hi₁) ∧ ¬0 < φ i j ∧ cnt lo₁ hi₁ lo₂ hi₂ φ i j ≠ 0
  · rw [ite_eq_left h, ite_eq_left h]
  · rw [ite_eq_right h, ite_eq_right h, extend, ite_eq_right h]

/-- **What a rank computes correctly.** With correct `V` and rock fractions on its own box, the result is the
global one except in the outermost layers next to a neighbor. Only the four direct neighbors are read,
no diagonal one. -/
theorem extend_local {lo₁ hi₁ lo₂ hi₂ Lo₁ Hi₁ Lo₂ Hi₂ i j : ℤ} {V V' φ φ' : ℤ → ℤ → K}
    (hB : (Lo₁ ≤ lo₁ ∧ hi₁ ≤ Hi₁) ∧ Lo₂ ≤ lo₂ ∧ hi₂ ≤ Hi₂)
    (hV : ∀ k ∈ Icc lo₁ hi₁, ∀ l ∈ Icc lo₂ hi₂, V' k l = V k l ∧ φ' k l = φ k l)
    (hi : i ∈ Icc lo₁ hi₁) (hj : j ∈ Icc lo₂ hi₂) (h1 : lo₁ < i ∨ lo₁ = Lo₁) (h2 : i < hi₁ ∨ hi₁ = Hi₁)
    (h3 : lo₂ < j ∨ lo₂ = Lo₂) (h4 : j < hi₂ ∨ hi₂ = Hi₂) :
    extend lo₁ hi₁ lo₂ hi₂ V' φ' i j = extend Lo₁ Hi₁ Lo₂ Hi₂ V φ i j := by
  obtain ⟨i1, i2⟩ := hi
  obtain ⟨j1, j2⟩ := hj
  have key : ∀ k l, (((lo₁ ≤ k ∧ k ≤ hi₁) ∧ lo₂ ≤ l ∧ l ≤ hi₂) ↔ ((Lo₁ ≤ k ∧ k ≤ Hi₁) ∧ Lo₂ ≤ l ∧ l ≤ Hi₂)) →
      act lo₁ hi₁ lo₂ hi₂ φ' k l = act Lo₁ Hi₁ Lo₂ Hi₂ φ k l ∧
      act lo₁ hi₁ lo₂ hi₂ φ' k l * V' k l = act Lo₁ Hi₁ Lo₂ Hi₂ φ k l * V k l := fun k l h => by
    unfold act
    by_cases hb : (lo₁ ≤ k ∧ k ≤ hi₁) ∧ lo₂ ≤ l ∧ l ≤ hi₂
    · obtain ⟨u1, u2⟩ := hV k hb.1 l hb.2
      simp only [hb, h.mp hb, u1, u2, and_self, true_and]
    · rw [ite_eq_right fun a => hb a.1, ite_eq_right fun a => hb (h.mpr a.1), zero_mul, zero_mul]
      exact ⟨rfl, rfl⟩
  have k1 := key (i - 1) j (by omega)
  have k2 := key (i + 1) j (by omega)
  have k3 := key i (j - 1) (by omega)
  have k4 := key i (j + 1) (by omega)
  obtain ⟨u1, u2⟩ := hV i ⟨i1, i2⟩ j ⟨j1, j2⟩
  have hin : (lo₁ < i ∧ i < hi₁) ↔ (Lo₁ < i ∧ i < Hi₁) := by omega
  unfold extend cnt total
  rw [k1.1, k2.1, k3.1, k4.1, ← k1.1, ← k2.1, ← k3.1, ← k4.1, k1.2, k2.2, k3.2, k4.2, k1.1, k2.1, k3.1, k4.1,
    u1, u2]
  simp only [hin]

/-- **The extension on any `D₁ × D₂` layout.** Each rank holds `n₁ × n₂` cells and shares `o₁`, `o₂` of them, so
`o₁ + 1` faces along the axis of the component. One exchange after the single pass, of at least one face
layer along that axis and at least one cell layer (two with the ghost layer) across it, gives the
result of one rank in every entry of every rank. -/
theorem extend_ranks {D₁ D₂ n₁ n₂ o₁ o₂ hw₁ hw₂ : ℤ} {V φ : ℤ → ℤ → K} {VL φL : ℤ → ℤ → ℤ → ℤ → K}
    (ho₁ : o₁ < n₁) (ho₂ : o₂ < n₂) (h₁ : 1 ≤ hw₁ ∧ hw₁ ≤ o₁) (h₂ : 1 ≤ hw₂ ∧ hw₂ ≤ o₂ - 1)
    (hin : ∀ ρ₁ ρ₂, ∀ k ∈ Icc (ρ₁ * (n₁ - o₁) + 1) (ρ₁ * (n₁ - o₁) + n₁ + 1),
      ∀ l ∈ Icc (ρ₂ * (n₂ - o₂) + 1) (ρ₂ * (n₂ - o₂) + n₂),
        VL ρ₁ ρ₂ k l = V k l ∧ φL ρ₁ ρ₂ k l = φ k l)
    {ρ₁ ρ₂ i j : ℤ} (a₁ : 0 ≤ ρ₁) (b₁ : ρ₁ < D₁) (a₂ : 0 ≤ ρ₂) (b₂ : ρ₂ < D₂) (c₁ : 1 ≤ i) (d₁ : i ≤ n₁ + 1)
    (c₂ : 1 ≤ j) (d₂ : j ≤ n₂) :
    exch2 D₁ (n₁ + 1) (o₁ + 1) hw₁ hw₁ D₂ n₂ o₂ hw₂ hw₂ (fun ρ₁ ρ₂ i j =>
      extend (ρ₁ * (n₁ - o₁) + 1) (ρ₁ * (n₁ - o₁) + n₁ + 1) (ρ₂ * (n₂ - o₂) + 1) (ρ₂ * (n₂ - o₂) + n₂)
        (VL ρ₁ ρ₂) (φL ρ₁ ρ₂) (ρ₁ * (n₁ - o₁) + i) (ρ₂ * (n₂ - o₂) + j)) ρ₁ ρ₂ i j =
    extend 1 ((D₁ - 1) * (n₁ - o₁) + n₁ + 1) 1 ((D₂ - 1) * (n₂ - o₂) + n₂) V φ
      (ρ₁ * (n₁ - o₁) + i) (ρ₂ * (n₂ - o₂) + j) := by
  have hs : n₁ + 1 - (o₁ + 1) = n₁ - o₁ := by ring
  have := exch2_correct (D₁ := D₁) (s₁ := n₁ + 1) (o₁ := o₁ + 1) (hl₁ := hw₁) (hh₁ := hw₁) (g₁ := 1)
    (g₁' := 1) (D₂ := D₂) (s₂ := n₂) (o₂ := o₂) (hl₂ := hw₂) (hh₂ := hw₂) (g₂ := 1) (g₂' := 1)
    (U := extend 1 ((D₁ - 1) * (n₁ - o₁) + n₁ + 1) 1 ((D₂ - 1) * (n₂ - o₂) + n₂) V φ)
    (loc := fun ρ₁ ρ₂ i j =>
      extend (ρ₁ * (n₁ - o₁) + 1) (ρ₁ * (n₁ - o₁) + n₁ + 1) (ρ₂ * (n₂ - o₂) + 1) (ρ₂ * (n₂ - o₂) + n₂)
        (VL ρ₁ ρ₂) (φL ρ₁ ρ₂) (ρ₁ * (n₁ - o₁) + i) (ρ₂ * (n₂ - o₂) + j))
    (by omega) (by omega) (by omega) (by omega) (by omega) ?_ a₁ b₁ a₂ b₂ c₁ d₁ c₂ d₂
  · rw [hs] at this
    exact this
  intro σ₁ σ₂ i j e1 e2 e3 e4 e5 e6 e7 e8 G₁ G₂
  rw [hs]
  unfold Good at G₁ G₂
  have m₁ : 0 ≤ σ₁ * (n₁ - o₁) := mul_nonneg e1 (by omega)
  have m₂ : 0 ≤ σ₂ * (n₂ - o₂) := mul_nonneg e3 (by omega)
  have m₁' : σ₁ * (n₁ - o₁) ≤ (D₁ - 1) * (n₁ - o₁) := mul_le_mul_of_nonneg_right (by omega) (by omega)
  have m₂' : σ₂ * (n₂ - o₂) ≤ (D₂ - 1) * (n₂ - o₂) := mul_le_mul_of_nonneg_right (by omega) (by omega)
  refine extend_local ⟨⟨by omega, by omega⟩, by omega, by omega⟩ (hin σ₁ σ₂) ⟨by omega, by omega⟩
    ⟨by omega, by omega⟩ ?_ ?_ ?_ ?_
  · rcases G₁.1 with h | h
    · right; rw [h]; ring
    · left; omega
  · rcases G₁.2 with h | h
    · right; rw [h]
    · left; omega
  · rcases G₂.1 with h | h
    · right; rw [h]; ring
    · left; omega
  · rcases G₂.2 with h | h
    · right; rw [h]
    · left; omega

/-- **Counterexample.** Two ranks stacked vertically with 3 cells each, 2 shared, `V = 1` in the only active
layer, cell 1. The air cell 2 is the first cell of rank 1, which does not see cell 1 and leaves the
value 0. The default width exchanges no cell layer; one cell layer repairs it. -/
theorem extend_default_wrong :
    let φ : ℤ → ℤ → ℚ := fun _ j => if j = 1 then 1 else 0
    let loc := fun ρ j : ℤ => extend 1 3 (ρ + 1) (ρ + 3) φ φ 2 (ρ + j)
    exch 2 3 2 0 0 loc 1 1 = 0 ∧ exch 2 3 2 1 1 loc 1 1 = 1 ∧ extend 1 3 1 4 φ φ 2 2 = 1 := by
  norm_num [exch, extend, cnt, total, act]

end Extension

end JustRelax.RankIndependence
