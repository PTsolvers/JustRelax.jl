module

public import JustRelax.BPXPeriodic
public import JustRelax.Decomposition

@[expose] public section

/-!
# The BPX preconditioner in 3D

`src/preconditioner/bpx3D.jl` applies three of the 1D tables of `BPXTransfers` and `BPXPeriodic` in every
stencil, one per axis. The matrix of such a stencil is `P ⊗ₖ (Q ⊗ₖ R)`, with rows and columns `(i, j, k)`.

* `stencilSum3_eq_mulVec`: the triple loop over three tables applies this product.
* `kronecker3_eq_transpose`, `kronecker3_substochastic`: the restriction is the transpose of the prolongation,
  and its rows are nonnegative with a sum of at most 1, if this holds along each axis. Each axis can be periodic
  or bounded, with or without a merged last cell.
* `bpx_eigenvalue_le`: `λmax(M A) ≤ 6 + Σ_ℓ m ℓ ρ ℓ` on the grids of `Operator3D`.
* `bpx_overlap_independent`: `Decomposition.bpx_overlap_independent` for any number of axes and every velocity
  component.
-/

namespace JustRelax.BPX3D

open Matrix Finset JustRelax.BPXTransfers JustRelax.BPXDiagonal
open scoped Kronecker

/-! ### Transfers -/

section Tables

variable {K : Type*} [Field K]

/-- Stencil loop over three tables, `table_sum(A, x, y, z)`. -/
def stencilSum3 (A : ℤ → ℤ → ℤ → K) (x y z : List (ℤ × K)) : K :=
  applyTable z fun k => stencilSum (fun i j => A i j k) x y

/-- The 3D stencil loop has the product of the three 1D weights as its matrix entry. -/
theorem stencilSum3_eq_sum (A : ℤ → ℤ → ℤ → K) (x y z : List (ℤ × K)) (s t u : Finset ℤ)
    (hx : ∀ p ∈ x, p.1 ∈ s) (hy : ∀ p ∈ y, p.1 ∈ t) (hz : ∀ p ∈ z, p.1 ∈ u) :
    stencilSum3 A x y z =
      ∑ i ∈ s, ∑ j ∈ t, ∑ k ∈ u, entry x i * (entry y j * entry z k) * A i j k := by
  simp only [stencilSum3, applyTable_eq_sum z u hz, stencilSum_eq_sum _ x y s t hx hy, mul_sum]
  rw [sum_comm]
  refine sum_congr rfl fun i _ => ?_
  rw [sum_comm]
  exact sum_congr rfl fun j _ => sum_congr rfl fun k _ => by ring

/-- The triple loop over three tables is the matrix-vector product with the Kronecker product of the three
table matrices. -/
theorem stencilSum3_eq_mulVec {m n l M N L : ℕ} (x y z : ℤ → List (ℤ × K)) (A : ℤ → ℤ → ℤ → K)
    (I : Fin m) (J : Fin n) (H : Fin l) (hx : ∀ p ∈ x ((I : ℤ) + 1), p.1 ∈ Finset.Icc (1 : ℤ) M)
    (hy : ∀ p ∈ y ((J : ℤ) + 1), p.1 ∈ Finset.Icc (1 : ℤ) N)
    (hz : ∀ p ∈ z ((H : ℤ) + 1), p.1 ∈ Finset.Icc (1 : ℤ) L) :
    stencilSum3 A (x ((I : ℤ) + 1)) (y ((J : ℤ) + 1)) (z ((H : ℤ) + 1)) =
      (((ofTable x : Matrix (Fin m) (Fin M) K) ⊗ₖ
        ((ofTable y : Matrix (Fin n) (Fin N) K) ⊗ₖ (ofTable z : Matrix (Fin l) (Fin L) K))) *ᵥ
        fun k => A ((k.1 : ℤ) + 1) ((k.2.1 : ℤ) + 1) ((k.2.2 : ℤ) + 1)) (I, J, H) := by
  rw [stencilSum3_eq_sum A _ _ _ _ _ _ hx hy hz]
  simp only [sum_Icc_eq_sum_fin]
  simp [mulVec, dotProduct, Fintype.sum_prod_type, ofTable]

/-- **3D transfers.** The product of three restrictions that are transposes of their prolongations is the
transpose of the 3D prolongation, for any mix of periodic and bounded axes. -/
theorem kronecker3_eq_transpose {a b c d e f : Type*} {P : Matrix a b K} {Q : Matrix c d K}
    {R : Matrix e f K} {P' : Matrix b a K} {Q' : Matrix d c K} {R' : Matrix f e K}
    (hP : P' = Pᵀ) (hQ : Q' = Qᵀ) (hR : R' = Rᵀ) : P' ⊗ₖ (Q' ⊗ₖ R') = (P ⊗ₖ (Q ⊗ₖ R))ᵀ :=
  BPXPeriodic.kronecker_eq_transpose hP (BPXPeriodic.kronecker_eq_transpose hQ hR)

end Tables

/-- **Weights in 3D.** `energy_restrict_le` and `energy_extra_le` hold for the 3D prolongations. -/
theorem kronecker3_substochastic {a b c d e f : Type*} [Fintype b] [Fintype d] [Fintype f]
    {P : Matrix a b ℝ} {Q : Matrix c d ℝ} {R : Matrix e f ℝ} (hP : Substochastic P)
    (hQ : Substochastic Q) (hR : Substochastic R) : Substochastic (P ⊗ₖ (Q ⊗ₖ R)) :=
  kronecker_substochastic hP (kronecker_substochastic hQ hR)

/-! ### Bound of the largest eigenvalue -/

open JustRelax.Jacobi JustRelax.BPXBound JustRelax.Operator3D JustRelax.FSAIBound3D in
/-- **BPX with the FSAI fine level in 3D.** As `BPXPeriodic.bpx_eigenvalue_le`, on any grid `G` of `Operator3D`:
each axis is periodic or has walls. `K = S A` is the matrix of the 3D momentum form, `T` the matrix of the
forward pass, `c`, `v` any squares of `K` and `P` any prolongations. With at most `m ℓ` unknowns of level `ℓ` in a
square and `ρ ℓ` the largest ratio of the Galerkin diagonal to the diagonal in use,
`λmax(M A) ≤ 6 + Σ_ℓ m ℓ ρ ℓ`. -/
theorem bpx_eigenvalue_le {ι : Type*} [Fintype ι] [DecidableEq ι] {G : Grid ι}
    {E L : Type*} [Fintype E] [Fintype L] {κ : L → Type*} [∀ l, Fintype (κ l)] [∀ l, DecidableEq (κ l)]
    {r : Fin 3 → Fin 3 → ι → ℝ} {a b : Coeffs ι} {act : Node ι → Prop} [DecidablePred act]
    (hU : Unknowns G act) (ha : a.Nonneg) (hab : a.Le b) (hr : Admissible r)
    (hD : ∀ s, 0 < SD G b act s)
    (hp : ∀ s, act s → 0 < FSAI.pivotSum (lower G b act) (SD G b act) s)
    {T S A : Matrix (Node ι) (Node ι) ℝ} (hT : ∀ z, Tᵀ *ᵥ z = backward G b act z)
    {c : E → ℝ} {v : E → Node ι → ℝ} (hc : ∀ e, 0 ≤ c e) (hK : S * A = sumOfSquares c v)
    (hform : ∀ X, X ⬝ᵥ ((S * A) *ᵥ X) = form G r a X X)
    (P : ∀ l, Matrix (Node ι) (κ l) ℝ) {β : ∀ l, κ l → ℝ} (hβ : ∀ l i, 0 ≤ β l i)
    {m : L → ℕ} {ρ : L → ℝ} (hρ0 : ∀ l, 0 ≤ ρ l)
    (hm : ∀ l e, (univ.filter fun i => (v e ᵥ* P l) i ≠ 0).card ≤ m l)
    (hρ : ∀ l i, β l i * galerkinDiag c v (P l) i ≤ ρ l) {μ : ℝ} {X : Node ι → ℝ}
    (hX : X ≠ 0) (he : (((Tᵀ * T + BPX.multilevel P β) * S) * A) *ᵥ X = μ • X) :
    μ ≤ 6 + ∑ l, m l * ρ l := by
  refine eigenvalue_le_additive (hK ▸ sumOfSquares_posSemidef hc v) P hβ (by norm_num) (fun z => ?_)
    (fun l => mul_nonneg (m l).cast_nonneg (hρ0 l)) (fun l u => ?_) hX he
  · rw [hform, hT]
    refine (form_backward_le (Λ := 6) hU ha hab hr (by norm_num) (fun i => ?_) hD hp z).trans_eq ?_
    · have := (ha.of_le hab).e i
      unfold Coeffs.normal
      linarith
    · simp only [dotProduct, pow_two]
  · rw [hK]
    exact support_level c v (P l) (m l) hc (hβ l) (hm l) (hρ l) u

/-! ### Several ranks -/

section Ranks

open JustRelax.Decomposition

variable {K : Type*} [Field K]

/-- The 3D stencil loop depends only on the product of the reaches of its tables. -/
theorem stencil3_dependsOn {T : Fin 3 → ℤ → List (ℤ × K)} {N : Fin 3 → ℤ → Set ℤ}
    (hT : ∀ a I, {i | entry (T a I) i ≠ 0} ⊆ N a I) :
    DependsOn (fun (A : (Fin 3 → ℤ) → K) (p : Fin 3 → ℤ) =>
      stencilSum3 (fun i j k => A ![i, j, k]) (T 0 (p 0)) (T 1 (p 1)) (T 2 (p 2)))
      fun p => {q | ∀ a, q a ∈ N a (p a)} := by
  intro u u' p h
  have hs : ∀ a, ∀ q ∈ T a (p a), q.1 ∈ ((T a (p a)).map Prod.fst).toFinset := fun a q hq => by
    simpa using ⟨q.2, hq⟩
  dsimp only
  rw [stencilSum3_eq_sum _ _ _ _ _ _ _ (hs 0) (hs 1) (hs 2),
    stencilSum3_eq_sum _ _ _ _ _ _ _ (hs 0) (hs 1) (hs 2)]
  refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => sum_congr rfl fun k _ => ?_
  by_cases hi : entry (T 0 (p 0)) i = 0
  · simp [hi]
  by_cases hj : entry (T 1 (p 1)) j = 0
  · simp [hj]
  by_cases hk : entry (T 2 (p 2)) k = 0
  · simp [hk]
  rw [h ![i, j, k] fun a => by
    fin_cases a
    · exact hT 0 _ hi
    · exact hT 1 _ hj
    · exact hT 2 _ hk]

/-- Restriction tables of velocity component `c`: faces along axis `c`, cells along the others. -/
def childTables (c : Fin 3) (n : Fin 3 → ℤ) (g₀ g₁ : Fin 3 → K) (a : Fin 3) (I : ℤ) : List (ℤ × K) :=
  if a = c then childFaces I else childCells I (n a) (g₀ a) (g₁ a)

/-- Prolongation tables of velocity component `c`. -/
def parentTables (c : Fin 3) (n : Fin 3 → ℤ) (g₀ g₁ : Fin 3 → K) (a : Fin 3) (i : ℤ) : List (ℤ × K) :=
  if a = c then parentFaces i (n a) else parentCells i (n a) (g₀ a) (g₁ a)

theorem childTables_reach (c : Fin 3) (n : Fin 3 → ℤ) (g₀ g₁ : Fin 3 → K) (a : Fin 3) (I : ℤ) :
    {i | entry (childTables c n g₀ g₁ a I) i ≠ 0} ⊆
      Set.Icc (2 * I - if a = c then 1 else 2) (2 * I + 1) := by
  unfold childTables
  split_ifs
  · exact childFaces_reach I
  · exact childCells_reach I _ _ _

theorem parentTables_reach (c : Fin 3) (n : Fin 3 → ℤ) (g₀ g₁ : Fin 3 → K) (a : Fin 3) (i : ℤ) :
    {I | entry (parentTables c n g₀ g₁ a i) I ≠ 0} ⊆ Set.Icc (i / 2) (i / 2 + 1) := by
  unfold parentTables
  split_ifs
  · exact parentFaces_reach i _
  · exact parentCells_reach i _ _ _

/-- The restriction of component `c` has the reach that `bpx_overlap_independent` asks for. -/
theorem restrict_dependsOn (c : Fin 3) (n : Fin 3 → ℤ) (g₀ g₁ : Fin 3 → K) :
    DependsOn (fun (A : (Fin 3 → ℤ) → K) (p : Fin 3 → ℤ) =>
      stencilSum3 (fun i j k => A ![i, j, k]) (childTables c n g₀ g₁ 0 (p 0))
        (childTables c n g₀ g₁ 1 (p 1)) (childTables c n g₀ g₁ 2 (p 2)))
      fun p => {q | ∀ a, q a ∈ Set.Icc (2 * p a - if a = c then 1 else 2) (2 * p a + 1)} :=
  stencil3_dependsOn (T := childTables c n g₀ g₁)
    (N := fun a I => Set.Icc (2 * I - if a = c then 1 else 2) (2 * I + 1)) (childTables_reach c n g₀ g₁)

/-- The prolongation of component `c` has the reach that `bpx_overlap_independent` asks for. -/
theorem prolong_dependsOn (c : Fin 3) (n : Fin 3 → ℤ) (g₀ g₁ : Fin 3 → K) :
    DependsOn (fun (A : (Fin 3 → ℤ) → K) (p : Fin 3 → ℤ) =>
      stencilSum3 (fun i j k => A ![i, j, k]) (parentTables c n g₀ g₁ 0 (p 0))
        (parentTables c n g₀ g₁ 1 (p 1)) (parentTables c n g₀ g₁ 2 (p 2)))
      fun p => {q | ∀ a, q a ∈ Set.Icc (p a / 2) (p a / 2 + 1)} :=
  stencil3_dependsOn (T := parentTables c n g₀ g₁) (N := fun _ i => Set.Icc (i / 2) (i / 2 + 1))
    (parentTables_reach c n g₀ g₁)

/-- **BPX in the overlapping layout, any number of axes.** The velocity component lies on faces along axis `c`
and on cells along the others, with `m l a + 2` local cells along axis `a` on level `l`, halved exactly from
level to level. Rank `ρ` has one coordinate per axis. With the padded residual of every level valid on the way
down, every rank's ascent gives the global correction on its padded array. -/
theorem bpx_overlap_independent {D : Type*} [DecidableEq D] (c : D)
    {restrict prolong : ℕ → ((D → ℤ) → ℝ) → (D → ℤ) → ℝ}
    (hR : ∀ l, DependsOn (restrict l) fun p =>
      {q | ∀ a, q a ∈ Set.Icc (2 * p a - if a = c then 1 else 2) (2 * p a + 1)})
    (hP : ∀ l, DependsOn (prolong l) fun p => {q | ∀ a, q a ∈ Set.Icc (p a / 2) (p a / 2 + 1)})
    {m : ℕ → D → ℤ} {L : ℕ} (hm : ∀ l < L, ∀ a, m l a = 2 * m (l + 1) a)
    {pad own : ℕ → (D → ℤ) → Set (D → ℤ)}
    (hpad : ∀ l ρ, pad l ρ =
      {q | ∀ a, q a ∈ Set.Icc (ρ a * m l a) (ρ a * m l a + m l a + if a = c then 1 else 3)})
    (hown : ∀ l ρ, own l ρ =
      {q | ∀ a, q a ∈ Set.Icc (ρ a * m l a + 1) (ρ a * m l a + m l a + if a = c then 0 else 1)})
    {r₀ : (D → ℤ) → ℝ} {d : ℕ → (D → ℤ) → ℝ} {r' d' : (D → ℤ) → ℕ → (D → ℤ) → ℝ}
    (hd : ∀ ρ, ∀ l ≤ L, ∀ i ∈ pad l ρ, d' ρ l i = d l i)
    (h0 : ∀ ρ, ∀ i ∈ pad 0 ρ, r' ρ 0 i = r₀ i)
    (hex : ∀ ρ, ∀ l < L, ∀ I ∈ pad (l + 1) ρ, ∃ σ, I ∈ own (l + 1) σ ∧
      r' ρ (l + 1) I = restrict l (r' σ l) I) (ρ : D → ℤ) :
    ∀ i ∈ pad 0 ρ,
      correction prolong (d' ρ) (r' ρ) L 0 i = correction prolong d (residual restrict r₀) L 0 i := by
  refine bpx_decomposition_independent hR hP ?_ ?_ hd h0 hex ρ L 0 (by omega)
  all_goals
    intro l hl ρ p hp q hq
    simp only [hpad, hown, Set.mem_ofPred_eq, Set.mem_Icc] at *
    intro a
    have h1 := hm l hl a
    have h2 : ρ a * m l a = 2 * (ρ a * m (l + 1) a) := by rw [h1]; ring
    have h3 := hp a
    have h4 := hq a
    split_ifs at * <;> omega

end Ranks

end JustRelax.BPX3D
