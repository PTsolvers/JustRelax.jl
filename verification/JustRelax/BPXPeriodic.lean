module

public import JustRelax.BPXDiagonal
public import JustRelax.FSAIPeriodic

@[expose] public section

/-!
# The BPX preconditioner on a periodic axis

Tables of `periodic_axis_rows` in `src/preconditioner/bpx.jl`, with the indices of `BPXTransfers`: `n` coarse
and `2n` fine cells or faces. Coarse face `I` is fine face `2I`; face `n` and fine face `2n` are the seam.
Coarse cell `I` holds the fine cells `2I - 1` and `2I`, and the coarse centers continue across the seam
translated by the domain length (`pcenter`). Faces and cells share one table, `cyclic`: the weights `1 - t`
and `t` of the coarse indices `i / 2` and `i / 2 + 1`, wrapped into `1, …, n`.

* `cyclicChild_eq`, `Rcyc_eq_transpose`: the restriction is the transpose of the prolongation, for any
  fractions, and `kronecker_eq_transpose` carries this to the 2D transfers, periodic or not along each index.
* `ptCell_mem`, `cyclic_substochastic`, `rowSum_cyclic`: on any grid with increasing vertices the weights lie
  in `[0, 1]` and every row adds to 1.
* `ptCell_uniform_odd`, `ptCell_uniform_even`: 3/4 and 1/4 on a uniform grid, the seam rows included;
  `BPXTransfers.tFace_uniform` gives 1/2 for the faces.
* `bpx_eigenvalue_le`: `λmax(M A) ≤ 4 + Σ_ℓ m ℓ ρ ℓ` on the doubly periodic grid of `FSAIPeriodic`.
-/

namespace JustRelax.BPXPeriodic

open Matrix Finset JustRelax.Jacobi JustRelax.BPXTransfers JustRelax.BPXDiagonal JustRelax.BPXBound
open scoped Kronecker

section Tables

variable {K : Type*} [Field K]

/-- Index `k` wrapped into `1, …, n`, for `1 - n ≤ k ≤ 2n`. -/
def wrap (n k : ℤ) : ℤ := if k < 1 then k + n else if n < k then k - n else k

/-- Coarse indices around fine index `i`, at the fraction `t i` of the way from `i / 2` to `i / 2 + 1`. -/
def cyclic (t : ℤ → K) (i n : ℤ) : List (ℤ × K) :=
  [(wrap n (i / 2), 1 - t i), (wrap n (i / 2 + 1), t i)]

/-- Fine indices that interpolate from coarse index `I`. -/
def cyclicChild (t : ℤ → K) (I n : ℤ) : List (ℤ × K) :=
  [(wrap (2 * n) (2 * I - 2), t (wrap (2 * n) (2 * I - 2))), (2 * I - 1, t (2 * I - 1)),
   (2 * I, 1 - t (2 * I)), (wrap (2 * n) (2 * I + 1), 1 - t (wrap (2 * n) (2 * I + 1)))]

/-- **Restriction is the transpose of prolongation**, for any fractions and any `n ≥ 2`. -/
theorem cyclicChild_eq (t : ℤ → K) {n I i : ℤ} (h2n : 2 ≤ n) (hI : 1 ≤ I) (hn : I ≤ n) (hi : 1 ≤ i)
    (hi' : i ≤ 2 * n) : entry (cyclicChild t I n) i = entry (cyclic t i n) I := by
  obtain ⟨m, rfl | rfl⟩ := Int.even_or_odd' i
  · have h2 : 2 * m / 2 = m := by omega
    obtain rfl | rfl | ⟨rfl, rfl⟩ | ⟨h, h', h''⟩ :
        I = m ∨ I = m + 1 ∨ (I = 1 ∧ m = n) ∨ I ≠ m ∧ I ≠ m + 1 ∧ ¬(I = 1 ∧ m = n) := by omega
    all_goals simp only [cyclicChild, cyclic, wrap, h2, show ∀ m : ℤ, 2 * (m + 1) - 2 = 2 * m by intro; ring]
    all_goals tables
  · have h2 : (2 * m + 1) / 2 = m := by omega
    obtain rfl | rfl | ⟨rfl, rfl⟩ | ⟨h, h', h''⟩ :
        I = m ∨ I = m + 1 ∨ (I = n ∧ m = 0) ∨ I ≠ m ∧ I ≠ m + 1 ∧ ¬(I = n ∧ m = 0) := by omega
    all_goals simp only [cyclicChild, cyclic, wrap, h2, show ∀ m : ℤ, 2 * (m + 1) - 1 = 2 * m + 1 by intro; ring]
    all_goals tables

theorem cyclic_mem (t : ℤ → K) {n i : ℤ} (hi : 1 ≤ i) (hi' : i ≤ 2 * n) :
    ∀ p ∈ cyclic t i n, p.1 ∈ Finset.Icc 1 n := by
  intro p hp
  rw [Finset.mem_Icc]
  simp only [cyclic, wrap, List.mem_cons, List.not_mem_nil, or_false] at hp
  rcases hp with rfl | rfl <;> dsimp only <;> split_ifs <;> omega

/-- **Partition of unity.** Every row adds to 1, so constants are interpolated exactly. -/
theorem rowSum_cyclic (t : ℤ → K) (i n : ℤ) : rowSum (cyclic t i n) = 1 := by
  simp [rowSum, cyclic]

/-- Prolongation along a periodic axis. -/
def Pcyc (t : ℤ → K) (n : ℕ) : Matrix (Fin (2 * n)) (Fin n) K := ofTable fun i => cyclic t i n
/-- Restriction along a periodic axis. -/
def Rcyc (t : ℤ → K) (n : ℕ) : Matrix (Fin n) (Fin (2 * n)) K := ofTable fun I => cyclicChild t I n

theorem Rcyc_eq_transpose (t : ℤ → K) {n : ℕ} (h2n : 2 ≤ n) : Rcyc t n = (Pcyc t n)ᵀ := by
  ext I i
  exact cyclicChild_eq t (n := n) (by omega) (by omega) (by omega) (by omega) (by omega)

/-- **2D transfers.** The Kronecker product of two restrictions that are transposes of their prolongations
is the transpose of the 2D prolongation: `RVx`, `RVy` with any mix of periodic and bounded indices. -/
theorem kronecker_eq_transpose {a b c d : Type*} {P : Matrix a b K} {Q : Matrix c d K}
    {R : Matrix b a K} {S : Matrix d c K} (hR : R = Pᵀ) (hS : S = Qᵀ) : R ⊗ₖ S = (P ⊗ₖ Q)ᵀ := by
  subst hR hS
  rfl

end Tables

/-! ### Weights from coordinates

`v i` is fine vertex `i`, as in `BPXTransfers`; `v 0` and `v (2n)` are the two copies of the seam. The face
fractions are `BPXTransfers.tFace`. -/

section Coordinates

variable {K : Type*} [Field K]

/-- Center of coarse cell `I` of `n`; the cells `0` and `n + 1` are the last and the first one translated by
the domain length. -/
def pcenter (w : ℤ → K) (n I : ℤ) : K :=
  if I < 1 then mid w n - (w n - w 0) else if n < I then mid w 1 + (w n - w 0) else mid w I

/-- Interpolation fraction of fine cell `i`, with `n` coarse cells. -/
def ptCell (v : ℤ → K) (n i : ℤ) : K :=
  frac (pcenter (coarse v) n (i / 2)) (pcenter (coarse v) n (i / 2 + 1)) (mid v i)

theorem pcenter_uniform [CharZero K] (x₀ h : K) {n I : ℤ} (h₀ : 0 ≤ I) (hn : I ≤ n + 1) (_ : 1 ≤ n) :
    pcenter (coarse (uniform x₀ h)) n I = x₀ + h * (2 * I - 1) := by
  unfold pcenter
  split_ifs
  · obtain rfl : I = 0 := by omega
    simp only [mid, coarse, uniform]; push_cast; ring
  · obtain rfl : I = n + 1 := by omega
    simp only [mid, coarse, uniform]; push_cast; ring
  · simp only [mid, coarse, uniform]; push_cast; ring

/-- **Uniform grid**, first fine cell of a coarse cell, the one next to the seam included. -/
theorem ptCell_uniform_odd [CharZero K] (x₀ : K) {h : K} (hh : h ≠ 0) {n m : ℤ} (h₀ : 0 ≤ m) (hm : m < n) :
    ptCell (uniform x₀ h) n (2 * m + 1) = 3 / 4 := by
  have h2 : (2 * m + 1) / 2 = m := by omega
  rw [ptCell, h2, pcenter_uniform x₀ h h₀ (by omega) (by omega),
    pcenter_uniform x₀ h (by omega) (by omega) (by omega)]
  simp only [frac, mid, uniform]
  push_cast
  rw [div_eq_div_iff (by ring_nf; simpa using hh) (by norm_num : (4 : K) ≠ 0)]
  ring

/-- **Uniform grid**, second fine cell of a coarse cell, the one next to the seam included. -/
theorem ptCell_uniform_even [CharZero K] (x₀ : K) {h : K} (hh : h ≠ 0) {n m : ℤ} (h₀ : 1 ≤ m) (hm : m ≤ n) :
    ptCell (uniform x₀ h) n (2 * m) = 1 / 4 := by
  have h2 : 2 * m / 2 = m := by omega
  rw [ptCell, h2, pcenter_uniform x₀ h (by omega) (by omega) (by omega),
    pcenter_uniform x₀ h (by omega) (by omega) (by omega)]
  simp only [frac, mid, uniform]
  push_cast
  rw [div_eq_div_iff (by ring_nf; simpa using hh) (by norm_num : (4 : K) ≠ 0)]
  ring

/-- **Fractions, any grid.** Every fine center lies between the two coarse centers it interpolates from, the
translated ones across the seam included. -/
theorem ptCell_mem {v : ℤ → ℝ} (hv : StrictMono v) {n i : ℤ} (hi : 1 ≤ i) (hi' : i ≤ 2 * n) :
    0 ≤ ptCell v n i ∧ ptCell v n i ≤ 1 := by
  have cI : ∀ j, 1 ≤ j → j ≤ n → pcenter (coarse v) n j = (v (2 * j - 2) + v (2 * j)) / 2 := by
    intro j h h'
    simp only [pcenter, mid, coarse, show ¬ j < 1 by omega, show ¬ n < j by omega, ite_false,
      show 2 * (j - 1) = 2 * j - 2 by ring]
  have c0 : pcenter (coarse v) n 0 = v 0 - (v (2 * n) - v (2 * n - 2)) / 2 := by
    simp only [pcenter, mid, coarse, show (0 : ℤ) < 1 by norm_num, ite_true,
      show 2 * (n - 1) = 2 * n - 2 by ring, mul_zero]
    ring
  have c1 : pcenter (coarse v) n (n + 1) = v (2 * n) + (v 2 - v 0) / 2 := by
    simp only [pcenter, mid, coarse, show ¬ n + 1 < 1 by omega, lt_add_one, ite_true, ite_false]
    norm_num
    ring
  have b1 : v (2 * n - 2) < v (2 * n) := hv (by omega)
  unfold ptCell mid
  obtain ⟨m, rfl | rfl⟩ := Int.even_or_odd' i
  · have a1 : v (2 * m - 2) < v (2 * m - 1) := hv (by omega)
    have a2 : v (2 * m - 1) < v (2 * m) := hv (by omega)
    rw [show 2 * m / 2 = m by omega, cI m (by omega) (by omega)]
    obtain rfl | hm : m = n ∨ m < n := by omega
    · have : v 0 < v 2 := hv (by norm_num)
      rw [c1]
      exact frac_mem (by linarith) (by linarith) (by linarith)
    · have a3 : v (2 * m) < v (2 * m + 2) := hv (by omega)
      rw [cI (m + 1) (by omega) (by omega), show 2 * (m + 1) - 2 = 2 * m by ring,
        show 2 * (m + 1) = 2 * m + 2 by ring]
      exact frac_mem (by linarith) (by linarith) (by linarith)
  · have a2 : v (2 * m) < v (2 * m + 1) := hv (by omega)
    have a3 : v (2 * m + 1) < v (2 * m + 2) := hv (by omega)
    rw [show (2 * m + 1) / 2 = m by omega, show 2 * m + 1 - 1 = 2 * m by ring,
      cI (m + 1) (by omega) (by omega), show 2 * (m + 1) - 2 = 2 * m by ring,
      show 2 * (m + 1) = 2 * m + 2 by ring]
    obtain rfl | hm : m = 0 ∨ 0 < m := by omega
    · rw [c0]
      simp only [mul_zero, zero_add] at a2 a3 ⊢
      exact frac_mem (by linarith) (by linarith) (by linarith)
    · have a1 : v (2 * m - 2) < v (2 * m) := hv (by omega)
      rw [cI m (by omega) (by omega)]
      exact frac_mem (by linarith) (by linarith) (by linarith)

theorem cyclic_weights {n i : ℤ} {t : ℤ → ℝ} (hi : 1 ≤ i) (hi' : i ≤ 2 * n)
    (ht : 0 ≤ t i ∧ t i ≤ 1) :
    (∀ p ∈ cyclic t i n, p.1 ∈ Finset.Icc 1 n ∧ 0 ≤ p.2) ∧ rowSum (cyclic t i n) ≤ 1 := by
  refine ⟨fun p hp => ⟨cyclic_mem t hi hi' p hp, ?_⟩, (rowSum_cyclic t i n).le⟩
  simp only [cyclic, List.mem_cons, List.not_mem_nil, or_false] at hp
  rcases hp with rfl | rfl
  · exact sub_nonneg.mpr ht.2
  · exact ht.1

variable {v : ℤ → ℝ} (hv : StrictMono v)
include hv

/-- **Cells, any grid.** The periodic cell prolongation is substochastic. -/
theorem cyclicCells_substochastic (n : ℕ) :
    Substochastic (Pcyc (ptCell v n) n : Matrix (Fin (2 * n)) (Fin n) ℝ) :=
  ofTable_substochastic fun i hi hi' => by
    push_cast at hi'
    exact cyclic_weights hi hi' (ptCell_mem hv hi hi')

/-- **Faces, any grid.** The periodic face prolongation is substochastic. -/
theorem cyclicFaces_substochastic (n : ℕ) :
    Substochastic (Pcyc (tFace v) n : Matrix (Fin (2 * n)) (Fin n) ℝ) :=
  ofTable_substochastic fun i hi hi' => by
    push_cast at hi'
    exact cyclic_weights hi hi' (tFace_mem hv i)

end Coordinates

/-! ### Bound of the largest eigenvalue -/

open JustRelax.Operator3D JustRelax.FSAIBound3D JustRelax.FSAIPeriodic in
/-- **BPX with the FSAI fine level on the doubly periodic grid.** As `BPXBound.bpx_eigenvalue_le`, with the
grid `torus` and the wrapped factor of `FSAIPeriodic`: `K = S A` is the matrix of the 2D momentum form, `G` the
matrix of the forward pass, `c`, `v` any squares of `K` and `P` any prolongations. With at most `m ℓ` unknowns
of level `ℓ` in a square and `ρ ℓ` the largest ratio of the Galerkin diagonal to the diagonal in use,
`λmax(M A) ≤ 4 + Σ_ℓ m ℓ ρ ℓ`. -/
theorem bpx_eigenvalue_le {nx ny : ℕ} {wx dx : Fin nx → ℝ} {wy dy : Fin ny → ℝ}
    {hwx : ∀ i, 0 < wx i} {hdx : ∀ i, 0 < dx i} {hwy : ∀ j, 0 < wy j} {hdy : ∀ j, 0 < dy j}
    {E L : Type*} [Fintype E] [Fintype L] {κ : L → Type*} [∀ l, Fintype (κ l)] [∀ l, DecidableEq (κ l)]
    {a b : Coeffs (Fin nx × Fin ny)} {act : Node (Fin nx × Fin ny) → Prop} [DecidablePred act]
    (ha : a.Nonneg) (hab : a.Le b) (hz : ∀ i, ¬act (2, i))
    (hD : ∀ s, 0 < SD (torus wx dx wy dy hwx hdx hwy hdy) b act s)
    (hp : ∀ s, act s → 0 < FSAI.pivotSum (lower (torus wx dx wy dy hwx hdx hwy hdy) b act)
      (SD (torus wx dx wy dy hwx hdx hwy hdy) b act) s)
    {G S A : Matrix (Node (Fin nx × Fin ny)) (Node (Fin nx × Fin ny)) ℝ}
    (hG : ∀ z, Gᵀ *ᵥ z = backward (torus wx dx wy dy hwx hdx hwy hdy) b act z)
    {c : E → ℝ} {v : E → Node (Fin nx × Fin ny) → ℝ} (hc : ∀ e, 0 ≤ c e)
    (hK : S * A = sumOfSquares c v)
    (hform : ∀ X, X ⬝ᵥ ((S * A) *ᵥ X) = form (torus wx dx wy dy hwx hdx hwy hdy) (fun _ _ _ => 1) a X X)
    (P : ∀ l, Matrix (Node (Fin nx × Fin ny)) (κ l) ℝ) {β : ∀ l, κ l → ℝ} (hβ : ∀ l i, 0 ≤ β l i)
    {m : L → ℕ} {ρ : L → ℝ} (hρ0 : ∀ l, 0 ≤ ρ l)
    (hm : ∀ l e, (univ.filter fun i => (v e ᵥ* P l) i ≠ 0).card ≤ m l)
    (hρ : ∀ l i, β l i * galerkinDiag c v (P l) i ≤ ρ l) {μ : ℝ} {X : Node (Fin nx × Fin ny) → ℝ}
    (hX : X ≠ 0) (he : (((Gᵀ * G + BPX.multilevel P β) * S) * A) *ᵥ X = μ • X) :
    μ ≤ 4 + ∑ l, m l * ρ l := by
  refine eigenvalue_le_additive (hK ▸ sumOfSquares_posSemidef hc v) P hβ (by norm_num) (fun z => ?_)
    (fun l => mul_nonneg (m l).cast_nonneg (hρ0 l)) (fun l u => ?_) hX he
  · rw [hform, hG]
    refine (form_backward_le_of (unknowns act) ha hab (fun _ _ _ => by norm_num) le_rfl
      (fun _ hY => cellBound_planar ha hab le_rfl fun i => hY _ (hz i)) hD hp z).trans_eq ?_
    simp only [dotProduct, pow_two]
  · rw [hK]
    exact support_level c v (P l) (m l) hc (hβ l) (hm l) (hρ l) u

end JustRelax.BPXPeriodic
