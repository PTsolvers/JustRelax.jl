module

public import Mathlib.Data.Fin.VecNotation
public import Mathlib.Data.Int.ModEq
public import Mathlib.Data.Set.Prod
public import Mathlib.Logic.Function.Basic

@[expose] public section

/-!
Race freedom of the parallel reverse launches of the DYREL adjoint (`src/DYREL/adjoint/`), in
integer arithmetic.

`enzyme_reverse_pointwise!` reverses a point function at many points in one launch, so it is
the reverse of the forward kernel only if the points do not touch each other's entries.

* Coloring (`reverse_colored!`, `color_groups` in `Enzyme_pointwise.jl`): a point `k` of a 2D
  point function touches the cells `k - 1 + o` and `k + o` along each axis (fixed offset `o`),
  wrapped onto `1..m` (`mod1`) in a periodic direction and clamped otherwise
  (`_clamped_index`, `src/stokes/StressKernels.jl`). `color_groups(n, periodic)` alternates
  two colors over a prefix of `alternating n periodic` points and gives each remaining point a
  color of its own. `color_partition` shows every point gets exactly one color;
  `race_free_clamped` and `race_free_periodic` show two points of one color never touch the
  same cell, for every `n ≤ m + 1` (centers and vertices). `old_coloring_races` is the
  pre-fix coloring (no periodic adjustment) failing on 3 periodic cells.
* Boundary kernels (`enzyme_flow_bcs!`, `Enzyme_boundary_kernel.jl`): each boundary point
  assigns `V[d] ← a · V[s]` to a few entries. `assign_comm` shows two assignments commute
  when neither writes what the other reads or writes, so one parallel launch equals any
  serial order, forward and reverse. `keyed_comm` gives the condition the 2D kernels meet:
  within each array all entries of point `i` share one coordinate equal to `i`. Free slip,
  no slip and periodic boundaries in x only satisfy it; with periodic boundaries in both x and
  y, the `Vx` corner assignments of two points do not commute (`doubly_periodic_races`).
-/
namespace JustRelax.AdjointKernels

section Coloring

/-- `_clamped_index(i, m, periodic)`. -/
def cellIndex (m : ℤ) (periodic : Bool) (i : ℤ) : ℤ :=
  if periodic then (i - 1) % m + 1 else max 1 (min i m)

/-- Length of the alternating prefix of `color_groups(n, periodic)`. -/
def alternating (n : ℕ) (periodic : Bool) : ℕ :=
  if periodic then (n - 1) - (n - 1) % 2 else n - n % 2

/-- Points `(first, stride, count)` of a group: `first + stride * (c - 1)` for `c ∈ 1..count`. -/
def InGroup (first stride count k : ℕ) : Prop :=
  ∃ c, 1 ≤ c ∧ c ≤ count ∧ k = first + stride * (c - 1)

theorem alternating_even (n : ℕ) (p : Bool) : alternating n p % 2 = 0 := by
  unfold alternating; split <;> omega

theorem alternating_le (n : ℕ) (p : Bool) : alternating n p ≤ n := by
  unfold alternating; split <;> omega

/-- The groups of `color_groups`: odd points of the prefix `(1, 2, cld(A, 2))`, even points
`(2, 2, fld(A, 2))`, then one group `(k, 0, 1)` per remaining point. Every point `1 ≤ k ≤ n`
is in exactly one of them. -/
theorem color_partition (n : ℕ) (p : Bool) {k : ℕ} (hk : 1 ≤ k) (hkn : k ≤ n) :
    let A := alternating n p
    (InGroup 1 2 ((A + 1) / 2) k ↔ k ≤ A ∧ k % 2 = 1) ∧
    (InGroup 2 2 (A / 2) k ↔ k ≤ A ∧ k % 2 = 0) ∧
    (A < k ↔ ¬ k ≤ A) := by
  intro A
  have hA := alternating_even n p
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩, by omega⟩
  · rintro ⟨c, hc1, hc2, rfl⟩; omega
  · rintro ⟨h1, h2⟩; exact ⟨(k + 1) / 2, by omega, by omega, by omega⟩
  · rintro ⟨c, hc1, hc2, rfl⟩; omega
  · rintro ⟨h1, h2⟩; exact ⟨k / 2, by omega, by omega, by omega⟩

/-- Two distinct points of one alternating color are at least 2 and at most `A - 2` apart. -/
theorem same_color_gap {A k k' : ℕ} (hA : A % 2 = 0) (hk : 1 ≤ k) (hkk' : k < k') (hk' : k' ≤ A)
    (hpar : k % 2 = k' % 2) : 2 ≤ k' - k ∧ k' - k + 2 ≤ A := by
  omega

/-- Non-periodic, offset 0: the clamped stencils `{k - 1, k}` of points `k + 2 ≤ k' ≤ m + 1`
touch different cells. -/
theorem race_free_clamped {m k k' : ℤ} (hk : 1 ≤ k) (hgap : k + 2 ≤ k') (hk' : k' ≤ m + 1)
    {a b : ℤ} (ha : a = k - 1 ∨ a = k) (hb : b = k' - 1 ∨ b = k') :
    cellIndex m false a ≠ cellIndex m false b := by
  simp only [cellIndex, Bool.false_eq_true, ↓reduceIte]
  omega

/-- Periodic, any offset `o`: stencils of points `2 ≤ k' - k ≤ m - 2` apart touch different
cells after wrapping onto `1..m`. -/
theorem race_free_periodic {m k k' o : ℤ} (hgap : 2 ≤ k' - k) (hgap' : k' - k ≤ m - 2)
    {a b : ℤ} (ha : a = k + o - 1 ∨ a = k + o) (hb : b = k' + o - 1 ∨ b = k' + o) :
    cellIndex m true a ≠ cellIndex m true b := by
  simp only [cellIndex, ↓reduceIte, ne_eq, add_left_inj]
  intro h
  have hd : m ∣ b - a := by
    have := Int.ModEq.dvd (show (a - 1) ≡ (b - 1) [ZMOD m] from h)
    simpa using this
  have hpos : 0 < b - a := by omega
  have := Int.le_of_dvd hpos hd
  omega

/-- The periodic prefix fits: for `n ≤ m + 1` points on `m` cells, two points of one color of
`color_groups(n, true)` are at most `m - 2` apart, as `race_free_periodic` needs. -/
theorem periodic_prefix_fits {n m k k' : ℕ} (hn : n ≤ m + 1) (hk : 1 ≤ k) (hkk' : k < k')
    (hk' : k' ≤ alternating n true) (hpar : k % 2 = k' % 2) : k' - k + 2 ≤ m := by
  have := same_color_gap (alternating_even n true) hk hkk' hk' hpar
  have hA : alternating n true ≤ n - 1 := by unfold alternating; simp only [↓reduceIte]; omega
  omega

/-- Without the periodic adjustment (prefix `n - isodd(n)`), 4 vertices on 3 periodic cells
color vertices 1 and 3 alike, and both touch cell 3. -/
theorem old_coloring_races :
    alternating 4 false = 4 ∧ cellIndex 3 true (1 - 1) = cellIndex 3 true 3 := by
  decide

/-- 2D: the stencil of a point is the product of its stencils along each axis, so points of one
2D color whose columns (or rows) differ touch different cells. -/
theorem product_disjoint {α β : Type*} {X X' : Set α} (Y Y' : Set β) (h : Disjoint X X') :
    Disjoint (X ×ˢ Y) (X' ×ˢ Y') :=
  Set.disjoint_prod.mpr (Or.inl h)

end Coloring

section Assignments

variable {ι K : Type*} [DecidableEq ι] [Mul K]

/-- One boundary assignment `V[d] ← a · V[s]`: copy (`a = 1`), mirror (`a = -1`), or zero
(`a = 0`). -/
def assign (d s : ι) (a : K) (V : ι → K) : ι → K := Function.update V d (a * V s)

/-- Two assignments commute when neither writes an entry the other reads or writes. -/
theorem assign_comm {d₁ s₁ d₂ s₂ : ι} (a₁ a₂ : K) (hdd : d₁ ≠ d₂) (h12 : d₁ ≠ s₂)
    (h21 : d₂ ≠ s₁) (V : ι → K) :
    assign d₁ s₁ a₁ (assign d₂ s₂ a₂ V) = assign d₂ s₂ a₂ (assign d₁ s₁ a₁ V) := by
  have h12' : s₂ ≠ d₁ := Ne.symm h12
  have h21' : s₁ ≠ d₂ := Ne.symm h21
  funext x
  simp only [assign, Function.update_apply]
  by_cases hx1 : x = d₁ <;> by_cases hx2 : x = d₂ <;> simp_all

/-- Entries of a 2D array `(array, i, j)`. Point `p` of a 2D boundary kernel touches, in each
array `r`, only entries whose coordinate `key r` equals `p` (`key r = 0` for the first index,
`1` for the second). Then assignments of distinct points commute. -/
theorem keyed_comm (key : ℕ → Fin 2) {p q : ℤ} (hpq : p ≠ q)
    {d₁ s₁ d₂ s₂ : ℕ × ℤ × ℤ}
    (hd₁ : ![d₁.2.1, d₁.2.2] (key d₁.1) = p) (hs₁ : ![s₁.2.1, s₁.2.2] (key s₁.1) = p)
    (hd₂ : ![d₂.2.1, d₂.2.2] (key d₂.1) = q) (hs₂ : ![s₂.2.1, s₂.2.2] (key s₂.1) = q)
    (a₁ a₂ : K) (V : ℕ × ℤ × ℤ → K) :
    assign d₁ s₁ a₁ (assign d₂ s₂ a₂ V) = assign d₂ s₂ a₂ (assign d₁ s₁ a₁ V) := by
  apply assign_comm
  · rintro rfl; exact hpq (hd₁.symm.trans hd₂)
  · rintro rfl; exact hpq (hd₁.symm.trans hs₂)
  · rintro rfl; exact hpq (hd₂.symm.trans hs₁).symm

/-- Periodic boundaries in x and y on `nx = ny = 2` cells (`Vx` is array 0, size 3 × 4):
point 1 sets the bottom corner `Vx[1, 1] ← Vx[1, 3]` while point 3 sets the left face
`Vx[1, 3] ← Vx[3, 3]` in the same launch. The two orders give different corners. -/
theorem doubly_periodic_races :
    let bot1 := assign (K := ℤ) ((0 : ℕ), (1 : ℤ), (1 : ℤ)) (0, 1, 3) 1
    let left3 := assign (K := ℤ) ((0 : ℕ), (1 : ℤ), (3 : ℤ)) (0, 3, 3) 1
    let V : ℕ × ℤ × ℤ → ℤ := fun x => if x = (0, 3, 3) then 1 else 0
    bot1 (left3 V) (0, 1, 1) ≠ left3 (bot1 V) (0, 1, 1) := by
  decide

end Assignments

end JustRelax.AdjointKernels
