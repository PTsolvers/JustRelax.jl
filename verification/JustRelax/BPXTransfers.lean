module

public import Mathlib.Algebra.Order.Field.Basic
public import Mathlib.Algebra.Order.Star.Real
public import Mathlib.Analysis.Matrix.PosDef
public import Mathlib.Data.Matrix.Mul
public import Mathlib.LinearAlgebra.Matrix.Kronecker
public import Mathlib.Order.Interval.Finset.Fin
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Module
public import Mathlib.Tactic.NormNum
public import Mathlib.Tactic.Ring
public import Mathlib.Tactic.SplitIfs

@[expose] public section

/-!
# Transfer weights of the BPX preconditioner

One-dimensional prolongation and restriction weights between a grid and its coarsening by two, as short
tables of pairs (index, weight), the form a matrix-free stencil loop reads. Indices are 1-based. "Stencil
loop" below means the double loop over two such tables, `table_sum` in `src/preconditioner/bpx.jl`. The
solver interpolates linearly; it does not use the constant interpolation (`flux`).

* Faces: `n` interior coarse faces, `2n + 1` interior fine faces; coarse face `I` is fine face `2I`.
* Cells: `n` coarse cells, `2n` fine cells; coarse cell `I` holds the fine cells `2I - 1` and `2I`.
* `g₀`, `g₁`: ghost value over neighbor value at the two walls, `1` for free slip and `-1` for no slip.
* Merged variants: an odd number of fine cells, the last coarse cell holds three of them.

The weight that a table gives to index `k` is `entry table k`, the sum over all pairs with that index.
-/

namespace JustRelax.BPXTransfers

open Matrix
open scoped Kronecker

section Tables

variable {K : Type*} [Field K]

/-- Total weight a table gives to index `k`. -/
def entry (t : List (ℤ × K)) (k : ℤ) : K := (t.map fun p => if p.1 = k then p.2 else 0).sum

/-- Weighted sum of the values of `A` at the indices of a table. -/
def applyTable (t : List (ℤ × K)) (A : ℤ → K) : K := (t.map fun p => p.2 * A p.1).sum

/-- Sum of all weights of a table: the value a prolongation gives to the constant 1. -/
def rowSum (t : List (ℤ × K)) : K := (t.map Prod.snd).sum

/-- Stencil loop over two tables, without the control volume. -/
def stencilSum (A : ℤ → ℤ → K) (x y : List (ℤ × K)) : K :=
  (y.map fun q => q.2 * (x.map fun p => p.2 * A p.1 q.1).sum).sum

/-- Evaluating a table is the matrix-vector product with its entries. -/
theorem applyTable_eq_sum (t : List (ℤ × K)) (s : Finset ℤ) (h : ∀ p ∈ t, p.1 ∈ s) (A : ℤ → K) :
    applyTable t A = ∑ k ∈ s, entry t k * A k := by
  induction t with
  | nil => simp [applyTable, entry]
  | cons p t ih =>
    have hp : p.1 ∈ s := h p (by simp)
    have ih := ih fun q hq => h q (by simp [hq])
    simp only [applyTable, entry, List.map_cons, List.sum_cons, add_mul, Finset.sum_add_distrib]
      at ih ⊢
    rw [ih]
    simp [ite_mul, hp]

theorem rowSum_eq_sum (t : List (ℤ × K)) (s : Finset ℤ) (h : ∀ p ∈ t, p.1 ∈ s) :
    rowSum t = ∑ k ∈ s, entry t k := by
  simpa [applyTable, rowSum] using applyTable_eq_sum t s h fun _ => 1

/-- The 2D stencil loop has the product of the two 1D weights as its matrix entry. -/
theorem stencilSum_eq_sum (A : ℤ → ℤ → K) (x y : List (ℤ × K)) (s t : Finset ℤ)
    (hx : ∀ p ∈ x, p.1 ∈ s) (hy : ∀ p ∈ y, p.1 ∈ t) :
    stencilSum A x y = ∑ i ∈ s, ∑ j ∈ t, entry x i * entry y j * A i j := by
  have : stencilSum A x y = applyTable y fun j => applyTable x fun i => A i j := rfl
  rw [this, applyTable_eq_sum y t hy, Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [applyTable_eq_sum x s hx, Finset.mul_sum]
  exact Finset.sum_congr rfl fun i _ => by ring

/-! ### The tables -/

/-- Decides which weights of two tables apply when all indices are known up to linear arithmetic. -/
scoped macro "tables" : tactic => `(tactic|
  (simp (disch := omega) only [entry, ite_eq_left, ite_eq_right, List.map_cons, List.map_nil,
      List.sum_cons, List.sum_nil, add_zero, zero_add]
   try split_ifs
   all_goals first
     | (exfalso; omega)
     | rfl
     | (simp (disch := omega) [ite_eq_left, ite_eq_right]; done)
     | (simp (disch := omega) [ite_eq_left, ite_eq_right]; ring_nf; done)))

/-- Coarse faces around fine face `i`. -/
def parentFaces (i n : ℤ) : List (ℤ × K) :=
  if i % 2 = 0 then [(i / 2, 1), (i / 2, 0)]
  else [(max (i / 2) 1, if 1 ≤ i / 2 then 1 / 2 else 0),
        (min (i / 2 + 1) n, if i / 2 < n then 1 / 2 else 0)]

/-- Fine faces that interpolate from coarse face `I`. -/
def childFaces (I : ℤ) : List (ℤ × K) := [(2 * I - 1, 1 / 2), (2 * I, 1), (2 * I + 1, 1 / 2)]

/-- Coarse cells around a fine cell, linear interpolation. The neighbor is on the side of the fine cell. -/
def parentCells (i n : ℤ) (g₀ g₁ : K) : List (ℤ × K) :=
  let I := (i + 1) / 2
  let J := if i % 2 = 1 then I - 1 else I + 1
  if J < 1 then [(I, 3 / 4 + 1 / 4 * g₀), (I, 0)]
  else if n < J then [(I, 3 / 4 + 1 / 4 * g₁), (I, 0)]
  else [(I, 3 / 4), (J, 1 / 4)]

/-- Fine cells that interpolate from coarse cell `I`, linear interpolation. -/
def childCells (I n : ℤ) (g₀ g₁ : K) : List (ℤ × K) :=
  [(max (2 * I - 2) 1, if 1 < I then 1 / 4 else 0),
   (2 * I - 1, 3 / 4 + if I = 1 then 1 / 4 * g₀ else 0),
   (2 * I, 3 / 4 + if I = n then 1 / 4 * g₁ else 0),
   (min (2 * I + 1) (2 * n), if I < n then 1 / 4 else 0)]

/-- Coarse cell that holds a fine cell, constant interpolation (`flux`). -/
def parentCellsFlux (i : ℤ) : List (ℤ × K) := [((i + 1) / 2, 1), ((i + 1) / 2, 0)]

/-- Fine cells in coarse cell `I`, constant interpolation (`flux`). -/
def childCellsFlux (I : ℤ) : List (ℤ × K) := [(2 * I - 1, 1), (2 * I, 1)]

/-- **Faces.** The restriction weight of fine face `i` in coarse face `I` is the prolongation weight of
coarse face `I` in fine face `i`, for every grid size and including the faces next to the walls. -/
theorem childFaces_eq_parentFaces {n I i : ℤ} (hI : 1 ≤ I) (hn : I ≤ n) (hi : 1 ≤ i)
    (hi' : i ≤ 2 * n + 1) : entry (childFaces I : List (ℤ × K)) i = entry (parentFaces i n) I := by
  obtain ⟨m, rfl | rfl⟩ := Int.even_or_odd' i
  · have h1 : (2 * m) % 2 = 0 := by omega
    have h2 : 2 * m / 2 = m := by omega
    simp only [entry, childFaces, parentFaces, h1, h2, ite_true, List.map_cons, List.map_nil,
      List.sum_cons, List.sum_nil]
    split_ifs <;> first | omega | simp
  · have h1 : ¬ (2 * m + 1) % 2 = 0 := by omega
    have h2 : (2 * m + 1) / 2 = m := by omega
    simp only [entry, childFaces, parentFaces, h1, h2, ite_false, List.map_cons, List.map_nil,
      List.sum_cons, List.sum_nil]
    split_ifs <;> first | omega | simp

/-- **Cells, linear.** Restriction is the transpose of prolongation for every grid size (one coarse cell
included) and every pair of ghost ratios. -/
theorem childCells_eq_parentCells {n I i : ℤ} (g₀ g₁ : K) (hI : 1 ≤ I) (hn : I ≤ n) (hi : 1 ≤ i)
    (hi' : i ≤ 2 * n) : entry (childCells I n g₀ g₁) i = entry (parentCells i n g₀ g₁) I := by
  obtain ⟨m, rfl | rfl⟩ := Int.even_or_odd' i
  · have h2 : 2 * m / 2 = m := by omega
    have h3 : (2 * m + 1) / 2 = m := by omega
    obtain rfl | rfl | ⟨h, h'⟩ : I = m ∨ I = m + 1 ∨ I ≠ m ∧ I ≠ m + 1 := by omega
    all_goals simp only [childCells, parentCells, show ∀ m : ℤ, 2 * (m + 1) - 2 = 2 * m by intro; ring, h3]; tables
  · have h2 : (2 * m + 1) / 2 = m := by omega
    have h3 : (2 * m + 1 + 1) / 2 = m + 1 := by omega
    obtain rfl | rfl | ⟨h, h'⟩ : I = m ∨ I = m + 1 ∨ I ≠ m ∧ I ≠ m + 1 := by omega
    all_goals simp only [childCells, parentCells, show ∀ m : ℤ, 2 * (m + 1) - 1 = 2 * m + 1 by intro; ring, h3]; tables

/-- **Cells, flux.** Restriction is the transpose of prolongation. -/
theorem childCellsFlux_eq_parentCellsFlux (I i : ℤ) :
    entry (childCellsFlux I : List (ℤ × K)) i = entry (parentCellsFlux i) I := by
  simp only [entry, childCellsFlux, parentCellsFlux, List.map_cons, List.map_nil, List.sum_cons,
    List.sum_nil]
  split_ifs <;> first | omega | simp

/-! ### The tables stay inside the arrays -/

theorem parentFaces_mem {n i : ℤ} (hi : 1 ≤ i) (hi' : i ≤ 2 * n + 1) (hn : 1 ≤ n) :
    ∀ p ∈ (parentFaces i n : List (ℤ × K)), p.1 ∈ Finset.Icc 1 n := by
  intro p hp
  rw [Finset.mem_Icc]
  unfold parentFaces at hp
  split_ifs at hp <;> simp only [List.mem_cons, List.not_mem_nil, or_false] at hp <;>
    rcases hp with rfl | rfl <;> dsimp only <;> omega

theorem childFaces_mem {n I : ℤ} (hI : 1 ≤ I) (hn : I ≤ n) :
    ∀ p ∈ (childFaces I : List (ℤ × K)), p.1 ∈ Finset.Icc 1 (2 * n + 1) := by
  intro p hp
  rw [Finset.mem_Icc]
  simp only [childFaces, List.mem_cons, List.not_mem_nil, or_false] at hp
  rcases hp with rfl | rfl | rfl <;> dsimp only <;> omega

theorem parentCells_mem {n i : ℤ} (g₀ g₁ : K) (hi : 1 ≤ i) (hi' : i ≤ 2 * n) :
    ∀ p ∈ parentCells i n g₀ g₁, p.1 ∈ Finset.Icc 1 n := by
  intro p hp
  rw [Finset.mem_Icc]
  simp only [parentCells] at hp
  split_ifs at hp <;> simp only [List.mem_cons, List.not_mem_nil, or_false] at hp <;>
    rcases hp with rfl | rfl <;> dsimp only <;> omega

theorem childCells_mem {n I : ℤ} (g₀ g₁ : K) (hI : 1 ≤ I) (hn : I ≤ n) :
    ∀ p ∈ childCells I n g₀ g₁, p.1 ∈ Finset.Icc 1 (2 * n) := by
  intro p hp
  rw [Finset.mem_Icc]
  simp only [childCells, List.mem_cons, List.not_mem_nil, or_false] at hp
  rcases hp with rfl | rfl | rfl | rfl <;> dsimp only <;> omega

theorem parentCellsFlux_mem {n i : ℤ} (hi : 1 ≤ i) (hi' : i ≤ 2 * n) :
    ∀ p ∈ (parentCellsFlux i : List (ℤ × K)), p.1 ∈ Finset.Icc 1 n := by
  intro p hp
  rw [Finset.mem_Icc]
  simp only [parentCellsFlux, List.mem_cons, List.not_mem_nil, or_false] at hp
  rcases hp with rfl | rfl <;> dsimp only <;> omega

theorem childCellsFlux_mem {n I : ℤ} (hI : 1 ≤ I) (hn : I ≤ n) :
    ∀ p ∈ (childCellsFlux I : List (ℤ × K)), p.1 ∈ Finset.Icc 1 (2 * n) := by
  intro p hp
  rw [Finset.mem_Icc]
  simp only [childCellsFlux, List.mem_cons, List.not_mem_nil, or_false] at hp
  rcases hp with rfl | rfl <;> dsimp only <;> omega

end Tables

/-! ### Matrices, in one and two dimensions -/

section Matrices

variable {K : Type*} [Field K]

/-- Matrix whose row `i` holds the entries of the table of index `i + 1`. -/
def ofTable {m n : ℕ} (t : ℤ → List (ℤ × K)) : Matrix (Fin m) (Fin n) K :=
  of fun i j => entry (t ((i : ℤ) + 1)) ((j : ℤ) + 1)

/-- Tangential interpolation. -/
inductive Transfer | linear | flux

/-- Prolongation and restriction along the normal direction. -/
def Pface (n : ℕ) : Matrix (Fin (2 * n + 1)) (Fin n) K := ofTable fun i => parentFaces i n
/-- Restriction along the normal direction. -/
def Rface (n : ℕ) : Matrix (Fin n) (Fin (2 * n + 1)) K := ofTable childFaces

/-- Coarse cells of a fine cell for either transfer. -/
def parentTable (n : ℤ) (g₀ g₁ : K) : Transfer → ℤ → List (ℤ × K)
  | .linear, i => parentCells i n g₀ g₁
  | .flux, i => parentCellsFlux i
/-- Fine cells of a coarse cell for either transfer. -/
def childTable (n : ℤ) (g₀ g₁ : K) : Transfer → ℤ → List (ℤ × K)
  | .linear, I => childCells I n g₀ g₁
  | .flux, I => childCellsFlux I

/-- Prolongation along the tangential direction. -/
def Pcell (τ : Transfer) (n : ℕ) (g₀ g₁ : K) : Matrix (Fin (2 * n)) (Fin n) K :=
  ofTable (parentTable n g₀ g₁ τ)
/-- Restriction along the tangential direction. -/
def Rcell (τ : Transfer) (n : ℕ) (g₀ g₁ : K) : Matrix (Fin n) (Fin (2 * n)) K :=
  ofTable (childTable n g₀ g₁ τ)

/-- The normal restriction matrix is the transpose of the normal prolongation matrix. -/
theorem Rface_eq_transpose (n : ℕ) : (Rface n : Matrix _ _ K) = (Pface n)ᵀ := by
  ext I i
  exact childFaces_eq_parentFaces (n := n) (by omega) (by omega) (by omega) (by omega)

/-- The tangential restriction matrix is the transpose of the tangential prolongation matrix, for both
transfers, every size and every pair of ghost ratios. -/
theorem Rcell_eq_transpose (τ : Transfer) (n : ℕ) (g₀ g₁ : K) :
    Rcell τ n g₀ g₁ = (Pcell τ n g₀ g₁)ᵀ := by
  ext I i
  cases τ
  · exact childCells_eq_parentCells (n := n) g₀ g₁ (by omega) (by omega) (by omega) (by omega)
  · exact childCellsFlux_eq_parentCellsFlux _ _

/-- Prolongation of `Vx`: faces along the first index, cells along the second. -/
def PVx (τ : Transfer) (m n : ℕ) (g₀ g₁ : K) :
    Matrix (Fin (2 * m + 1) × Fin (2 * n)) (Fin m × Fin n) K := Pface m ⊗ₖ Pcell τ n g₀ g₁
/-- Restriction of `Vx`. -/
def RVx (τ : Transfer) (m n : ℕ) (g₀ g₁ : K) :
    Matrix (Fin m × Fin n) (Fin (2 * m + 1) × Fin (2 * n)) K := Rface m ⊗ₖ Rcell τ n g₀ g₁
/-- Prolongation of `Vy`: cells along the first index, faces along the second. -/
def PVy (τ : Transfer) (m n : ℕ) (g₀ g₁ : K) :
    Matrix (Fin (2 * m) × Fin (2 * n + 1)) (Fin m × Fin n) K := Pcell τ m g₀ g₁ ⊗ₖ Pface n
/-- Restriction of `Vy`. -/
def RVy (τ : Transfer) (m n : ℕ) (g₀ g₁ : K) :
    Matrix (Fin m × Fin n) (Fin (2 * m) × Fin (2 * n + 1)) K := Rcell τ m g₀ g₁ ⊗ₖ Rface n

/-- **2D transfer of `Vx`.** The restriction is the transpose of the prolongation. -/
theorem RVx_eq_transpose (τ : Transfer) (m n : ℕ) (g₀ g₁ : K) :
    RVx τ m n g₀ g₁ = (PVx τ m n g₀ g₁)ᵀ := by
  rw [RVx, PVx, Rface_eq_transpose, Rcell_eq_transpose]
  rfl

/-- **2D transfer of `Vy`.** The restriction is the transpose of the prolongation. -/
theorem RVy_eq_transpose (τ : Transfer) (m n : ℕ) (g₀ g₁ : K) :
    RVy τ m n g₀ g₁ = (PVy τ m n g₀ g₁)ᵀ := by
  rw [RVy, PVy, Rface_eq_transpose, Rcell_eq_transpose]
  rfl

theorem sum_Icc_eq_sum_fin (n : ℕ) (f : ℤ → K) :
    ∑ k ∈ Finset.Icc (1 : ℤ) n, f k = ∑ i : Fin n, f ((i : ℤ) + 1) := by
  symm
  refine Finset.sum_bij (fun i _ => (i : ℤ) + 1) ?_ ?_ ?_ ?_
  · intro i _; rw [Finset.mem_Icc]; omega
  · intro i _ j _ h; ext; omega
  · intro k hk
    rw [Finset.mem_Icc] at hk
    exact ⟨⟨(k - 1).toNat, by omega⟩, Finset.mem_univ _, by simp; omega⟩
  · intros; rfl

/-- The double loop over two tables is the matrix-vector product with the Kronecker
product of the two table matrices. -/
theorem stencilSum_eq_mulVec {m n M N : ℕ} (x y : ℤ → List (ℤ × K)) (A : ℤ → ℤ → K)
    (I : Fin m) (J : Fin n) (hx : ∀ p ∈ x ((I : ℤ) + 1), p.1 ∈ Finset.Icc (1 : ℤ) M)
    (hy : ∀ p ∈ y ((J : ℤ) + 1), p.1 ∈ Finset.Icc (1 : ℤ) N) :
    stencilSum A (x ((I : ℤ) + 1)) (y ((J : ℤ) + 1)) =
      (((ofTable x : Matrix (Fin m) (Fin M) K) ⊗ₖ (ofTable y : Matrix (Fin n) (Fin N) K)) *ᵥ
        fun k => A ((k.1 : ℤ) + 1) ((k.2 : ℤ) + 1)) (I, J) := by
  rw [stencilSum_eq_sum A _ _ _ _ hx hy, sum_Icc_eq_sum_fin]
  simp only [sum_Icc_eq_sum_fin]
  simp [mulVec, dotProduct, Fintype.sum_prod_type, ofTable]

/-- The stencil loop of the restriction applies `RVx`. -/
theorem restrict_Vx_eq (τ : Transfer) {m n : ℕ} (g₀ g₁ : K) (A : ℤ → ℤ → K) (I : Fin m) (J : Fin n) :
    stencilSum A (childFaces ((I : ℤ) + 1)) (childTable n g₀ g₁ τ ((J : ℤ) + 1)) =
      (RVx τ m n g₀ g₁ *ᵥ fun k => A ((k.1 : ℤ) + 1) ((k.2 : ℤ) + 1)) (I, J) := by
  refine stencilSum_eq_mulVec _ _ A I J ?_ ?_
  · simpa using childFaces_mem (K := K) (n := m) (I := (I : ℤ) + 1) (by omega) (by omega)
  · cases τ
    · exact_mod_cast childCells_mem (n := n) (I := (J : ℤ) + 1) g₀ g₁ (by omega) (by omega)
    · exact_mod_cast childCellsFlux_mem (K := K) (n := n) (I := (J : ℤ) + 1) (by omega) (by omega)

/-- The stencil loop of the prolongation applies `PVx`. -/
theorem prolong_Vx_eq (τ : Transfer) {m n : ℕ} (hm : 1 ≤ m) (g₀ g₁ : K) (z : ℤ → ℤ → K)
    (i : Fin (2 * m + 1)) (j : Fin (2 * n)) :
    stencilSum z (parentFaces ((i : ℤ) + 1) m) (parentTable n g₀ g₁ τ ((j : ℤ) + 1)) =
      (PVx τ m n g₀ g₁ *ᵥ fun k => z ((k.1 : ℤ) + 1) ((k.2 : ℤ) + 1)) (i, j) := by
  refine stencilSum_eq_mulVec (fun i => parentFaces i m) _ z i j ?_ ?_
  · exact parentFaces_mem (by omega) (by omega) (by omega)
  · cases τ
    · exact parentCells_mem g₀ g₁ (by omega) (by omega)
    · exact parentCellsFlux_mem (by omega) (by omega)

end Matrices

/-! ### Positivity -/

section Positivity

variable {f c : Type*} [Fintype f] [Fintype c] [DecidableEq f] [DecidableEq c]

omit [Fintype f] [DecidableEq f] [DecidableEq c] in
/-- One step of the descent and ascent loops: the operator `diag d + P M R` of a level is symmetric
positive semidefinite if `d ≥ 0`, `R = Pᵀ` and the operator `M` of the coarser levels is. -/
theorem level_step_posSemidef [DecidableEq f] {P : Matrix f c ℝ} {R : Matrix c f ℝ} (hR : R = Pᵀ)
    {M : Matrix c c ℝ} (hM : M.PosSemidef) {d : f → ℝ} (hd : ∀ i, 0 ≤ d i) :
    (diagonal d + P * M * R).PosSemidef := by
  subst hR
  refine (PosSemidef.diagonal hd).add ?_
  simpa [conjTranspose_eq_transpose_of_trivial] using hM.mul_mul_conjTranspose_same P

omit [Fintype f] [DecidableEq f] in
theorem coarse_term_posSemidef {P : Matrix f c ℝ} {R : Matrix c f ℝ} (hR : R = Pᵀ) {b : c → ℝ}
    (hb : ∀ i, 0 < b i) : (P * diagonal b * R).PosSemidef := by
  subst hR
  simpa [conjTranspose_eq_transpose_of_trivial] using
    (PosSemidef.diagonal fun i => (hb i).le).mul_mul_conjTranspose_same P

/-- With these weights, prolongation times a positive diagonal times restriction is
symmetric positive semidefinite for `Vx`, for any ghost ratios. -/
theorem Vx_term_posSemidef (τ : Transfer) (m n : ℕ) (g₀ g₁ : ℝ) {b : Fin m × Fin n → ℝ}
    (hb : ∀ i, 0 < b i) : (PVx τ m n g₀ g₁ * diagonal b * RVx τ m n g₀ g₁).PosSemidef :=
  coarse_term_posSemidef (RVx_eq_transpose τ m n g₀ g₁) hb

/-- The same for `Vy`. -/
theorem Vy_term_posSemidef (τ : Transfer) (m n : ℕ) (g₀ g₁ : ℝ) {b : Fin m × Fin n → ℝ}
    (hb : ∀ i, 0 < b i) : (PVy τ m n g₀ g₁ * diagonal b * RVy τ m n g₀ g₁).PosSemidef :=
  coarse_term_posSemidef (RVy_eq_transpose τ m n g₀ g₁) hb

end Positivity

/-! ### Weights from interpolation fractions

Fine index `i` lies between the coarse indices `k` and `k + 1`, at the fraction `t i` of the way. The
walls are the coarse faces `0` and `n + 1`, where the correction vanishes, or the ghost cells `0` and
`n + 1`, whose values are `g₀` and `g₁` times those of the first and last cell. -/

section Fractions

variable {K : Type*} [Field K]

/-- Coarse faces around fine face `i`. -/
def fracParentFaces (t : ℤ → K) (i n : ℤ) : List (ℤ × K) :=
  [(max (i / 2) 1, if 1 ≤ i / 2 then 1 - t i else 0), (min (i / 2 + 1) n, if i / 2 < n then t i else 0)]

/-- Fine faces that interpolate from coarse face `I`. -/
def fracChildFaces (t : ℤ → K) (I : ℤ) : List (ℤ × K) :=
  [(2 * I - 1, t (2 * I - 1)), (2 * I, 1), (2 * I + 1, 1 - t (2 * I + 1))]

/-- Linear interpolation between cells `k` and `k + 1` of `n`, ghost cells eliminated. -/
def ghosted (k n : ℤ) (s g₀ g₁ : K) : List (ℤ × K) :=
  if k < 1 then [(1, s + g₀ * (1 - s))]
  else if n ≤ k then [(n, 1 - s + g₁ * s)]
  else [(k, 1 - s), (k + 1, s)]

/-- Coarse cells around fine cell `i`. -/
def fracParentCells (t : ℤ → K) (i n : ℤ) (g₀ g₁ : K) : List (ℤ × K) := ghosted (i / 2) n (t i) g₀ g₁

/-- Fine cells that interpolate from coarse cell `I`. -/
def fracChildCells (t : ℤ → K) (I n : ℤ) (g₀ g₁ : K) : List (ℤ × K) :=
  [(max (2 * I - 2) 1, if 1 < I then t (2 * I - 2) else 0),
   (2 * I - 1, t (2 * I - 1) + if I = 1 then g₀ * (1 - t (2 * I - 1)) else 0),
   (2 * I, 1 - t (2 * I) + if I = n then g₁ * t (2 * I) else 0),
   (min (2 * I + 1) (2 * n), if I < n then 1 - t (2 * I + 1) else 0)]

/-- **Faces, any fractions.** The restriction table is the transpose of the prolongation table. Even fine
faces coincide with a coarse face, so their fraction is 0. -/
theorem fracChildFaces_eq {t : ℤ → K} (ht : ∀ m, t (2 * m) = 0) {n I i : ℤ} (hI : 1 ≤ I) (hn : I ≤ n)
    (hi : 1 ≤ i) (hi' : i ≤ 2 * n + 1) :
    entry (fracChildFaces t I) i = entry (fracParentFaces t i n) I := by
  obtain ⟨m, rfl | rfl⟩ := Int.even_or_odd' i
  · have h2 : 2 * m / 2 = m := by omega
    obtain rfl | rfl | ⟨h, h'⟩ : I = m ∨ I = m + 1 ∨ I ≠ m ∧ I ≠ m + 1 := by omega
    all_goals simp only [fracChildFaces, fracParentFaces, h2, ht]; tables
  · have h2 : (2 * m + 1) / 2 = m := by omega
    obtain rfl | rfl | ⟨h, h'⟩ : I = m ∨ I = m + 1 ∨ I ≠ m ∧ I ≠ m + 1 := by omega
    all_goals simp only [fracChildFaces, fracParentFaces, h2, show ∀ m : ℤ, 2 * (m + 1) - 1 = 2 * m + 1 by intro; ring]; tables

/-- **Cells, any fractions and ghost ratios.** The restriction table is the transpose of the
prolongation table. -/
theorem fracChildCells_eq (t : ℤ → K) {n I i : ℤ} (g₀ g₁ : K) (hI : 1 ≤ I) (hn : I ≤ n)
    (hi : 1 ≤ i) (hi' : i ≤ 2 * n) :
    entry (fracChildCells t I n g₀ g₁) i = entry (fracParentCells t i n g₀ g₁) I := by
  obtain ⟨m, rfl | rfl⟩ := Int.even_or_odd' i
  · have h2 : 2 * m / 2 = m := by omega
    obtain rfl | rfl | ⟨h, h'⟩ : I = m ∨ I = m + 1 ∨ I ≠ m ∧ I ≠ m + 1 := by omega
    all_goals simp only [fracChildCells, fracParentCells, ghosted, h2, show ∀ m : ℤ, 2 * (m + 1) - 2 = 2 * m by intro; ring]; tables
  · have h2 : (2 * m + 1) / 2 = m := by omega
    obtain rfl | rfl | ⟨h, h'⟩ : I = m ∨ I = m + 1 ∨ I ≠ m ∧ I ≠ m + 1 := by omega
    all_goals simp only [fracChildCells, fracParentCells, ghosted, h2, show ∀ m : ℤ, 2 * (m + 1) - 1 = 2 * m + 1 by intro; ring]; tables

/-! #### Merged last cell

`2n + 1` fine cells and `n` coarse ones. The last coarse cell holds the fine cells `2n - 1`, `2n` and
`2n + 1`. For faces, `n` counts the interior coarse faces, so there are `2n + 3` fine cells and `2n + 2`
interior fine faces, the last two between coarse face `n` and the wall. -/

/-- Coarse faces around fine face `i`, last cell merged. -/
def mergedParentFaces (t : ℤ → K) (i n : ℤ) : List (ℤ × K) :=
  let k := min (i / 2) n
  [(max k 1, if 1 ≤ k then 1 - t i else 0), (min (k + 1) n, if k < n then t i else 0)]

/-- Fine faces that interpolate from coarse face `I`, last cell merged. The last coarse face has a fourth
child, `2n + 2`. -/
def mergedChildFaces (t : ℤ → K) (I n : ℤ) : List (ℤ × K) :=
  [(2 * I - 1, t (2 * I - 1)), (2 * I, 1), (2 * I + 1, 1 - t (2 * I + 1)),
   (2 * I + 2, if I = n then 1 - t (2 * I + 2) else 0)]

/-- Coarse cell below fine cell `i`, last cell merged. `b` tells whether the center of fine cell `2n`, the
middle of the three merged ones, lies below the center of the last coarse cell. -/
def mergedBracket (b : Bool) (i n : ℤ) : ℤ := if i = 2 * n ∧ b then n - 1 else i / 2

/-- Coarse cells around fine cell `i`, last cell merged. -/
def mergedParentCells (b : Bool) (t : ℤ → K) (i n : ℤ) (g₀ g₁ : K) : List (ℤ × K) :=
  ghosted (mergedBracket b i n) n (t i) g₀ g₁

/-- Fine cells that interpolate from coarse cell `I`, last cell merged. -/
def mergedChildCells (b : Bool) (t : ℤ → K) (I n : ℤ) (g₀ g₁ : K) : List (ℤ × K) :=
  [(max (2 * I - 2) 1, if 1 < I then t (2 * I - 2) else 0),
   (2 * I - 1, t (2 * I - 1) + if I = 1 then g₀ * (1 - t (2 * I - 1)) else 0),
   (2 * I, if I = n ∧ b then t (2 * I) else 1 - t (2 * I) + if I = n then g₁ * t (2 * I) else 0),
   (2 * I + 1, 1 - t (2 * I + 1) + if I = n then g₁ * t (2 * I + 1) else 0),
   (min (2 * I + 2) (2 * n + 1), if I = n - 1 ∧ b then 1 - t (2 * I + 2) else 0)]

/-- **Merged faces.** Restriction is the transpose of prolongation. -/
theorem mergedChildFaces_eq {t : ℤ → K} {n I i : ℤ} (ht : ∀ m ≤ n, t (2 * m) = 0) (hI : 1 ≤ I)
    (hn : I ≤ n) (hi : 1 ≤ i) (hi' : i ≤ 2 * n + 2) :
    entry (mergedChildFaces t I n) i = entry (mergedParentFaces t i n) I := by
  obtain ⟨m, rfl | rfl⟩ := Int.even_or_odd' i
  · have h2 : 2 * m / 2 = m := by omega
    by_cases hm : m ≤ n
    · have h0 := ht m hm
      obtain rfl | h : I = m ∨ I ≠ m := by omega
      all_goals simp only [mergedChildFaces, mergedParentFaces, h2, h0, min_eq_left hm]; tables
    · obtain rfl : m = n + 1 := by omega
      obtain rfl | h : I = n ∨ I ≠ n := by omega
      all_goals simp only [mergedChildFaces, mergedParentFaces, mul_add, mul_one]; tables
  · have h2 : (2 * m + 1) / 2 = m := by omega
    have hm : m ≤ n := by omega
    obtain rfl | rfl | ⟨h, h'⟩ : I = m ∨ I = m + 1 ∨ I ≠ m ∧ I ≠ m + 1 := by omega
    all_goals simp only [mergedChildFaces, mergedParentFaces, h2, min_eq_left hm,
      show ∀ m : ℤ, 2 * (m + 1) - 1 = 2 * m + 1 by intro; ring]; tables

/-- **Merged cells.** Restriction is the transpose of prolongation, for any fractions and ghost ratios
and wherever the center of the middle merged cell lies. -/
theorem mergedChildCells_eq (b : Bool) (t : ℤ → K) {n I i : ℤ} (g₀ g₁ : K) (h2n : 2 ≤ n) (hI : 1 ≤ I)
    (hn : I ≤ n) (hi : 1 ≤ i) (hi' : i ≤ 2 * n + 1) :
    entry (mergedChildCells b t I n g₀ g₁) i = entry (mergedParentCells b t i n g₀ g₁) I := by
  by_cases hmid : i = 2 * n
  · subst hmid
    have h2 : 2 * n / 2 = n := by omega
    obtain rfl | rfl | ⟨h, h'⟩ : I = n ∨ I = n - 1 ∨ I ≠ n ∧ I ≠ n - 1 := by omega
    all_goals cases b <;> simp only [mergedChildCells, mergedParentCells, mergedBracket, ghosted, h2,
      and_true, and_false, ite_true, ite_false, Bool.false_eq_true,
      show ∀ n : ℤ, 2 * (n - 1) + 2 = 2 * n by intro; ring] <;> tables
  · obtain ⟨m, rfl | rfl⟩ := Int.even_or_odd' i
    · have h2 : 2 * m / 2 = m := by omega
      obtain rfl | rfl | ⟨h, h'⟩ : I = m ∨ I = m + 1 ∨ I ≠ m ∧ I ≠ m + 1 := by omega
      all_goals cases b <;> simp only [mergedChildCells, mergedParentCells, mergedBracket, ghosted, h2, hmid,
        and_true, and_false, ite_false, Bool.false_eq_true,
        show ∀ m : ℤ, 2 * (m + 1) - 2 = 2 * m by intro; ring] <;> tables
    · have h2 : (2 * m + 1) / 2 = m := by omega
      obtain rfl | rfl | ⟨h, h'⟩ : I = m ∨ I = m + 1 ∨ I ≠ m ∧ I ≠ m + 1 := by omega
      all_goals cases b <;> simp only [mergedChildCells, mergedParentCells, mergedBracket, ghosted, h2, hmid,
        and_true, and_false, ite_false, Bool.false_eq_true,
        show ∀ m : ℤ, 2 * (m + 1) - 1 = 2 * m + 1 by intro; ring] <;> tables

/-! #### Row sums -/

/-- Away from the walls the cell weights of a fine cell add to 1. -/
theorem rowSum_ghosted_interior {k n : ℤ} (s g₀ g₁ : K) (h : 1 ≤ k) (h' : k < n) :
    rowSum (ghosted k n s g₀ g₁) = 1 := by
  simp [rowSum, ghosted, show ¬ k < 1 by omega, show ¬ n ≤ k by omega]

/-- Below the first coarse center the sum is `s + g₀ (1 - s)`. -/
theorem rowSum_ghosted_low {k n : ℤ} (s g₀ g₁ : K) (h : k < 1) :
    rowSum (ghosted k n s g₀ g₁) = s + g₀ * (1 - s) := by
  simp [rowSum, ghosted, h]

/-- Above the last coarse center the sum is `1 - s + g₁ s`. -/
theorem rowSum_ghosted_high {k n : ℤ} (s g₀ g₁ : K) (h : 1 ≤ k) (h' : n ≤ k) :
    rowSum (ghosted k n s g₀ g₁) = 1 - s + g₁ * s := by
  simp [rowSum, ghosted, show ¬ k < 1 by omega, h']

/-- Free slip on both walls: every row adds to 1, so constants are interpolated exactly everywhere. -/
theorem rowSum_ghosted_free_slip (k n : ℤ) (s : K) : rowSum (ghosted k n s 1 1) = 1 := by
  unfold ghosted rowSum
  split_ifs <;> simp

/-- Faces: 1 in the interior, the fraction `t` or `1 - t` next to a wall, where the correction is 0. -/
theorem rowSum_fracParentFaces (t : ℤ → K) (i n : ℤ) :
    rowSum (fracParentFaces t i n) =
      (if 1 ≤ i / 2 then 1 - t i else 0) + (if i / 2 < n then t i else 0) := by
  simp [rowSum, fracParentFaces]

/-- Merged faces: the same, with the last two fine faces next to the wall. -/
theorem rowSum_mergedParentFaces (t : ℤ → K) (i n : ℤ) :
    rowSum (mergedParentFaces t i n) =
      (if 1 ≤ min (i / 2) n then 1 - t i else 0) + (if min (i / 2) n < n then t i else 0) := by
  simp [rowSum, mergedParentFaces]

end Fractions

/-! ### Weights from coordinates

`v i` is the coordinate of fine vertex `i`. Interior fine face `i` is at `v i`, and fine cell `i` lies
between `v (i - 1)` and `v i`. `w` holds the coarse vertices in the same way. -/

section Coordinates

set_option linter.unusedSectionVars false

variable {K : Type*} [Field K] [LinearOrder K] [IsStrictOrderedRing K]

/-- Position of `x` between `a` and `b`, as a fraction of their distance. -/
def frac (a b x : K) : K := (x - a) / (b - a)

/-- Center of cell `i`. -/
def mid (v : ℤ → K) (i : ℤ) : K := (v (i - 1) + v i) / 2

/-- Center of coarse cell `I` of `n`; the ghost cells `0` and `n + 1` mirror the first and last cell. -/
def center (w : ℤ → K) (n I : ℤ) : K :=
  if I < 1 then 2 * w 0 - mid w 1 else if n < I then 2 * w n - mid w n else mid w I

/-- Every other fine vertex. -/
def coarse (v : ℤ → K) (I : ℤ) : K := v (2 * I)

/-- Every other fine vertex, the last of the `2n + 1` fine cells merged into coarse cell `n`. -/
def mergedCoarse (v : ℤ → K) (n I : ℤ) : K := if I = n then v (2 * n + 1) else v (2 * I)

/-- Interpolation fraction of fine face `i`. -/
def tFace (v : ℤ → K) (i : ℤ) : K := frac (coarse v (i / 2)) (coarse v (i / 2 + 1)) (v i)

/-- Interpolation fraction of fine cell `i`, with `n` coarse cells. -/
def tCell (v : ℤ → K) (n i : ℤ) : K :=
  frac (center (coarse v) n (i / 2)) (center (coarse v) n (i / 2 + 1)) (mid v i)

/-- Interpolation fraction of fine face `i`, last cell merged, with `n` interior coarse faces. -/
def tFaceMerged (v : ℤ → K) (n i : ℤ) : K :=
  frac (mergedCoarse v (n + 1) (min (i / 2) n)) (mergedCoarse v (n + 1) (min (i / 2) n + 1)) (v i)

/-- Whether the center of the middle merged cell lies below the center of the merged coarse cell. -/
def midBelow (v : ℤ → K) (n : ℤ) : Bool := decide (mid v (2 * n) < mid (mergedCoarse v n) n)

/-- Interpolation fraction of fine cell `i`, last cell merged, with `n` coarse cells. -/
def tCellMerged (v : ℤ → K) (n i : ℤ) : K :=
  frac (center (mergedCoarse v n) n (mergedBracket (midBelow v n) i n))
    (center (mergedCoarse v n) n (mergedBracket (midBelow v n) i n + 1)) (mid v i)

/-- Linear functions are interpolated exactly: the weights `1 - t` and `t` reproduce the coordinate. -/
theorem frac_reproduces {a b : K} (h : a ≠ b) (x : K) : (1 - frac a b x) * a + frac a b x * b = x := by
  have : b - a ≠ 0 := sub_ne_zero.mpr h.symm
  unfold frac
  field_simp
  ring

/-- A position between two coarse positions has weights between 0 and 1. -/
theorem frac_mem {a b x : K} (h : a < b) (h₁ : a ≤ x) (h₂ : x ≤ b) : 0 ≤ frac a b x ∧ frac a b x ≤ 1 := by
  have : 0 < b - a := sub_pos.mpr h
  exact ⟨div_nonneg (sub_nonneg.mpr h₁) this.le, (div_le_one this).mpr (by linarith)⟩

theorem tFace_even (v : ℤ → K) (m : ℤ) : tFace v (2 * m) = 0 := by
  simp [tFace, frac, coarse]

theorem tFaceMerged_even (v : ℤ → K) (n : ℤ) : ∀ m ≤ n, tFaceMerged v n (2 * m) = 0 := by
  intro m hm
  have : 2 * m / 2 = m := by omega
  simp [tFaceMerged, frac, mergedCoarse, this, min_eq_left hm, show m ≠ n + 1 by omega]

/-- **Faces, nonuniform grid.** With weights from coordinates the restriction is the transpose of the
prolongation. -/
theorem coordFaces_transpose (v : ℤ → K) {n I i : ℤ} (hI : 1 ≤ I) (hn : I ≤ n) (hi : 1 ≤ i)
    (hi' : i ≤ 2 * n + 1) :
    entry (fracChildFaces (tFace v) I) i = entry (fracParentFaces (tFace v) i n) I :=
  fracChildFaces_eq (tFace_even v) hI hn hi hi'

/-- **Cells, nonuniform grid.** With weights from coordinates the restriction is the transpose of the
prolongation. -/
theorem coordCells_transpose (v : ℤ → K) {n I i : ℤ} (g₀ g₁ : K) (hI : 1 ≤ I) (hn : I ≤ n) (hi : 1 ≤ i)
    (hi' : i ≤ 2 * n) :
    entry (fracChildCells (tCell v n) I n g₀ g₁) i = entry (fracParentCells (tCell v n) i n g₀ g₁) I :=
  fracChildCells_eq _ g₀ g₁ hI hn hi hi'

/-- **Faces, merged last cell, any grid.** Restriction is the transpose of prolongation. -/
theorem coordFacesMerged_transpose (v : ℤ → K) {n I i : ℤ} (hI : 1 ≤ I) (hn : I ≤ n) (hi : 1 ≤ i)
    (hi' : i ≤ 2 * n + 2) :
    entry (mergedChildFaces (tFaceMerged v n) I n) i = entry (mergedParentFaces (tFaceMerged v n) i n) I :=
  mergedChildFaces_eq (tFaceMerged_even v n) hI hn hi hi'

/-- **Cells, merged last cell, any grid.** Restriction is the transpose of prolongation. -/
theorem coordCellsMerged_transpose (v : ℤ → K) {n I i : ℤ} (g₀ g₁ : K) (h2n : 2 ≤ n) (hI : 1 ≤ I)
    (hn : I ≤ n) (hi : 1 ≤ i) (hi' : i ≤ 2 * n + 1) :
    entry (mergedChildCells (midBelow v n) (tCellMerged v n) I n g₀ g₁) i =
      entry (mergedParentCells (midBelow v n) (tCellMerged v n) i n g₀ g₁) I :=
  mergedChildCells_eq _ _ g₀ g₁ h2n hI hn hi hi'

/-! #### Uniform grid -/

/-- Vertices of a uniform grid with spacing `h`. -/
def uniform (x₀ h : K) (i : ℤ) : K := x₀ + h * i

theorem tFace_uniform (x₀ : K) {h : K} (hh : h ≠ 0) (m : ℤ) : tFace (uniform x₀ h) (2 * m + 1) = 1 / 2 := by
  have h2 : (2 * m + 1) / 2 = m := by omega
  simp only [tFace, frac, coarse, uniform, h2]
  push_cast
  rw [div_eq_div_iff (by ring_nf; simpa using hh) two_ne_zero]
  ring

theorem center_uniform (x₀ h : K) {n I : ℤ} (h₀ : 0 ≤ I) (hn : I ≤ n + 1) (_ : 1 ≤ n) :
    center (coarse (uniform x₀ h)) n I = x₀ + h * (2 * I - 1) := by
  unfold center
  split_ifs
  · obtain rfl : I = 0 := by omega
    simp only [mid, coarse, uniform]; push_cast; ring
  · obtain rfl : I = n + 1 := by omega
    simp only [mid, coarse, uniform]; push_cast; ring
  · simp only [mid, coarse, uniform]; push_cast; ring

theorem tCell_uniform_odd (x₀ : K) {h : K} (hh : h ≠ 0) {n m : ℤ} (h₀ : 0 ≤ m) (hm : m < n) :
    tCell (uniform x₀ h) n (2 * m + 1) = 3 / 4 := by
  have h2 : (2 * m + 1) / 2 = m := by omega
  rw [tCell, h2, center_uniform x₀ h h₀ (by omega) (by omega),
    center_uniform x₀ h (by omega) (by omega) (by omega)]
  simp only [frac, mid, uniform]
  push_cast
  rw [div_eq_div_iff (by ring_nf; simpa using hh) four_ne_zero]
  ring

theorem tCell_uniform_even (x₀ : K) {h : K} (hh : h ≠ 0) {n m : ℤ} (h₀ : 1 ≤ m) (hm : m ≤ n) :
    tCell (uniform x₀ h) n (2 * m) = 1 / 4 := by
  have h2 : 2 * m / 2 = m := by omega
  rw [tCell, h2, center_uniform x₀ h (by omega) (by omega) (by omega),
    center_uniform x₀ h (by omega) (by omega) (by omega)]
  simp only [frac, mid, uniform]
  push_cast
  rw [div_eq_div_iff (by ring_nf; simpa using hh) four_ne_zero]
  ring

/-- **Uniform grid, faces.** The weights from coordinates are the weights of the uniform tables. -/
theorem coordFaces_uniform (x₀ : K) {h : K} (hh : h ≠ 0) {n i I : ℤ} (hi : 1 ≤ i) (hi' : i ≤ 2 * n + 1)
    (hI : 1 ≤ I) (hn : I ≤ n) :
    entry (fracParentFaces (tFace (uniform x₀ h)) i n) I = entry (parentFaces i n) I := by
  rw [← coordFaces_transpose _ hI hn hi hi', ← childFaces_eq_parentFaces hI hn hi hi']
  have h1 : tFace (uniform x₀ h) (2 * I - 1) = 1 / 2 := by
    rw [show 2 * I - 1 = 2 * (I - 1) + 1 by ring, tFace_uniform x₀ hh]
  have h2 : (1 : K) - 1 / 2 = 1 / 2 := by norm_num
  rw [fracChildFaces, childFaces, h1, tFace_uniform x₀ hh, h2]

/-- **Uniform grid, cells.** The weights from coordinates are the weights of the uniform tables, wall entries
with their ghost ratios included. -/
theorem coordCells_uniform (x₀ : K) {h : K} (hh : h ≠ 0) (g₀ g₁ : K) {n i I : ℤ} (hi : 1 ≤ i)
    (hi' : i ≤ 2 * n) (hI : 1 ≤ I) (hn : I ≤ n) :
    entry (fracParentCells (tCell (uniform x₀ h) n) i n g₀ g₁) I = entry (parentCells i n g₀ g₁) I := by
  rw [← coordCells_transpose _ g₀ g₁ hI hn hi hi', ← childCells_eq_parentCells g₀ g₁ hI hn hi hi']
  have h1 : tCell (uniform x₀ h) n (2 * I - 1) = 3 / 4 := by
    rw [show 2 * I - 1 = 2 * (I - 1) + 1 by ring, tCell_uniform_odd x₀ hh (by omega) (by omega)]
  have h2 : tCell (uniform x₀ h) n (2 * I) = 1 / 4 := tCell_uniform_even x₀ hh hI hn
  have h3 : (if 1 < I then tCell (uniform x₀ h) n (2 * I - 2) else 0) = if 1 < I then 1 / 4 else 0 := by
    split_ifs
    · rw [show 2 * I - 2 = 2 * (I - 1) by ring, tCell_uniform_even x₀ hh (by omega) (by omega)]
    · rfl
  have h4 : (if I < n then 1 - tCell (uniform x₀ h) n (2 * I + 1) else 0) = if I < n then 1 / 4 else 0 := by
    split_ifs
    · rw [tCell_uniform_odd x₀ hh (by omega) (by omega)]; norm_num
    · rfl
  have e1 : g₀ * (1 - 3 / 4) = 1 / 4 * g₀ := by ring
  have e2 : (1 : K) - 1 / 4 = 3 / 4 := by norm_num
  have e3 : g₁ * (1 / 4) = 1 / 4 * g₁ := by ring
  rw [fracChildCells, childCells, h1, h2, h3, h4, e1, e2, e3]

/-- Merged faces on a uniform grid: the last two fine faces take 2/3 and 1/3 of the last coarse face. -/
theorem tFaceMerged_uniform (x₀ : K) {h : K} (hh : h ≠ 0) (n : ℤ) :
    1 - tFaceMerged (uniform x₀ h) n (2 * n + 1) = 2 / 3 ∧
      1 - tFaceMerged (uniform x₀ h) n (2 * n + 2) = 1 / 3 := by
  have h1 : min ((2 * n + 1) / 2) n = n := by omega
  have h2 : min ((2 * n + 2) / 2) n = n := by omega
  have h3 : (3 : K) ≠ 0 := three_ne_zero
  simp only [tFaceMerged, frac, mergedCoarse, uniform, h1, h2, ite_true, show n ≠ n + 1 by omega, ite_false]
  push_cast
  have e : x₀ + h * (2 * (n + 1) + 1) - (x₀ + h * (2 * n)) = 3 * h := by ring
  rw [e]
  constructor <;> field_simp <;> ring

/-- Merged cells on a uniform grid, `n ≥ 2` coarse cells. The last coarse cell gets 1/5, 3/5, 1 from the
fine cells `2n - 2`, `2n - 1`, `2n`, and `2/3 + g₁/3` from the fine cell at the wall. -/
theorem mergedCells_uniform (x₀ : K) {h : K} (hh : h ≠ 0) (g₀ g₁ : K) {n : ℤ} (hn : 2 ≤ n) :
    let P i := entry (mergedParentCells (midBelow (uniform x₀ h) n) (tCellMerged (uniform x₀ h) n) i n g₀ g₁) n
    P (2 * n - 2) = 1 / 5 ∧ P (2 * n - 1) = 3 / 5 ∧ P (2 * n) = 1 ∧ P (2 * n + 1) = 2 / 3 + 1 / 3 * g₁ := by
  have hb : midBelow (uniform x₀ h) n = false := by
    simp only [midBelow, mid, mergedCoarse, uniform, ite_true, show n - 1 ≠ n by omega, ite_false,
      decide_eq_false_iff_not, not_lt]
    push_cast
    exact le_of_eq (by ring)
  have h5 : (5 : K) ≠ 0 := by norm_num
  have h3 : (3 : K) ≠ 0 := three_ne_zero
  have d1 : (2 * n - 2) / 2 = n - 1 := by omega
  have d2 : (2 * n - 1) / 2 = n - 1 := by omega
  have d3 : 2 * n / 2 = n := by omega
  have d4 : (2 * n + 1) / 2 = n := by omega
  have c0 : center (mergedCoarse (uniform x₀ h) n) n (n - 1) = x₀ + h * (2 * n - 3) := by
    simp only [center, mid, mergedCoarse, uniform, show ¬ n - 1 < 1 by omega, show ¬ n < n - 1 by omega,
      show n - 1 - 1 ≠ n by omega, show n - 1 ≠ n by omega, ite_false]
    push_cast; ring
  have c1 : center (mergedCoarse (uniform x₀ h) n) n n = x₀ + h * (2 * n - 1 / 2) := by
    simp only [center, mid, mergedCoarse, uniform, show ¬ n < 1 by omega, lt_irrefl,
      show n - 1 ≠ n by omega, ite_false, ite_true]
    push_cast; ring
  have c2 : center (mergedCoarse (uniform x₀ h) n) n (n + 1) = x₀ + h * (2 * n + 5 / 2) := by
    simp only [center, mid, mergedCoarse, uniform, show ¬ n + 1 < 1 by omega, lt_add_one,
      show n - 1 ≠ n by omega, ite_false, ite_true]
    push_cast; ring
  have e1 : x₀ + h * (2 * n - 1 / 2) - (x₀ + h * (2 * n - 3)) = 5 / 2 * h := by ring
  have e2 : x₀ + h * (2 * n + 5 / 2) - (x₀ + h * (2 * n - 1 / 2)) = 3 * h := by ring
  have hw : (5 / 2 * h : K) ≠ 0 := mul_ne_zero (by norm_num) hh
  have t1 : tCellMerged (uniform x₀ h) n (2 * n - 2) = 1 / 5 := by
    rw [tCellMerged, hb, mergedBracket]
    simp only [Bool.false_eq_true, and_false, ite_false, d1, sub_add_cancel, c0, c1, frac, e1]
    rw [div_eq_iff hw]
    simp only [mid, uniform]; push_cast; ring
  have t2 : tCellMerged (uniform x₀ h) n (2 * n - 1) = 3 / 5 := by
    rw [tCellMerged, hb, mergedBracket]
    simp only [Bool.false_eq_true, and_false, ite_false, d2, sub_add_cancel, c0, c1, frac, e1]
    rw [div_eq_iff hw]
    simp only [mid, uniform]; push_cast; ring
  have t3 : tCellMerged (uniform x₀ h) n (2 * n) = 0 := by
    rw [tCellMerged, hb, mergedBracket]
    simp only [Bool.false_eq_true, and_false, ite_false, d3, c1, c2, frac, e2]
    rw [div_eq_iff (mul_ne_zero h3 hh)]
    simp only [mid, uniform]; push_cast; ring
  have t4 : tCellMerged (uniform x₀ h) n (2 * n + 1) = 1 / 3 := by
    rw [tCellMerged, hb, mergedBracket]
    simp only [Bool.false_eq_true, and_false, ite_false, d4, c1, c2, frac, e2]
    rw [div_eq_iff (mul_ne_zero h3 hh)]
    simp only [mid, uniform]; push_cast; ring
  intro P
  simp only [P, hb, mergedParentCells, mergedBracket, Bool.false_eq_true, and_false, ite_false, d1, d2,
    d3, d4, t1, t2, t3, t4, ghosted, show ¬ n - 1 < 1 by omega, show ¬ n ≤ n - 1 by omega,
    show ¬ n < 1 by omega, le_refl, ite_true, sub_add_cancel, entry, List.map_cons, List.map_nil,
    List.sum_cons, List.sum_nil, show n - 1 ≠ n by omega]
  refine ⟨by ring, by ring, by ring, by ring⟩

/-! #### Constants and walls -/

/-- **Constants, cells.** On any grid the weights of a fine cell that is not next to a wall add to 1. -/
theorem coordCells_rowSum_interior (v : ℤ → K) {n i : ℤ} (g₀ g₁ : K) (hi : 2 ≤ i) (hi' : i < 2 * n) :
    rowSum (fracParentCells (tCell v n) i n g₀ g₁) = 1 :=
  rowSum_ghosted_interior _ _ _ (by omega) (by omega)

/-- **Constants, faces.** On any grid the weights of a fine face that is not next to a wall add to 1. -/
theorem coordFaces_rowSum_interior (v : ℤ → K) {n i : ℤ} (hi : 2 ≤ i) (hi' : i < 2 * n) :
    rowSum (fracParentFaces (tFace v) i n) = 1 := by
  rw [rowSum_fracParentFaces, ite_eq_left (by omega), ite_eq_left (by omega)]
  ring

/-- A free-slip row (`g₀ = g₁ = 1`) adds to 1 also at the walls. -/
theorem coordCells_rowSum_free_slip (v : ℤ → K) (n i : ℤ) :
    rowSum (fracParentCells (tCell v n) i n 1 1) = 1 := rowSum_ghosted_free_slip _ _ _

/-- The no-slip row (`g₀ = -1`) at the low wall adds to the ratio of the wall distances of the first fine
center and the first coarse center: linear interpolation to a zero wall value. It is 1/2 on a uniform
grid. -/
theorem coordCells_rowSum_no_slip_low {v : ℤ → K} (hv : StrictMono v) {n : ℤ} (g₁ : K) (hn : 1 ≤ n) :
    rowSum (fracParentCells (tCell v n) 1 n (-1) g₁) = (mid v 1 - v 0) / (mid (coarse v) 1 - v 0) := by
  have h : v 0 < v 2 := hv (by norm_num)
  have h' : v 2 - v 0 ≠ 0 := (sub_pos.mpr h).ne'
  have e : mid (coarse v) 1 - v 0 = (v 2 - v 0) / 2 := by simp [mid, coarse]; ring
  have e' : mid (coarse v) 1 - (2 * coarse v 0 - mid (coarse v) 1) = v 2 - v 0 := by
    simp [mid, coarse]; ring
  rw [fracParentCells, rowSum_ghosted_low _ _ _ (by norm_num), e, tCell]
  simp only [center, frac, show (1 : ℤ) / 2 = 0 by norm_num, zero_add, show (0 : ℤ) < 1 by norm_num,
    lt_irrefl, ite_true, ite_false, show ¬ n < 1 by omega, e']
  field_simp
  simp [mid, coarse]
  ring

/-- The no-slip row at the high wall, likewise. -/
theorem coordCells_rowSum_no_slip_high {v : ℤ → K} (hv : StrictMono v) {n : ℤ} (g₀ : K) (hn : 1 ≤ n) :
    rowSum (fracParentCells (tCell v n) (2 * n) n g₀ (-1)) =
      (v (2 * n) - mid v (2 * n)) / (v (2 * n) - mid (coarse v) n) := by
  have h : v (2 * n - 2) < v (2 * n) := hv (by omega)
  have h' : v (2 * n) - v (2 * n - 2) ≠ 0 := (sub_pos.mpr h).ne'
  have d : 2 * n / 2 = n := by omega
  have e0 : mid (coarse v) n = (v (2 * n - 2) + v (2 * n)) / 2 := by
    simp only [mid, coarse, show 2 * (n - 1) = 2 * n - 2 by ring]
  have e : v (2 * n) - mid (coarse v) n = (v (2 * n) - v (2 * n - 2)) / 2 := by rw [e0]; ring
  have e' : 2 * coarse v n - mid (coarse v) n - mid (coarse v) n = v (2 * n) - v (2 * n - 2) := by
    rw [e0, coarse]; ring
  rw [fracParentCells, rowSum_ghosted_high _ _ _ (by omega) (by omega), e, tCell]
  simp only [center, frac, d, show ¬ n + 1 < 1 by omega, show n < n + 1 by omega, lt_irrefl, ite_true,
    ite_false, show ¬ n < 1 by omega, e']
  field_simp
  rw [e0]
  ring

/-- **Face next to a wall.** The row adds to the distance to the wall over the width of the coarse cell:
linear interpolation to a zero wall value, for either slip condition. Low wall; `n ≥ 1` coarse faces. -/
theorem coordFaces_rowSum_low (v : ℤ → K) {n : ℤ} (hn : 1 ≤ n) :
    rowSum (fracParentFaces (tFace v) 1 n) = (v 1 - v 0) / (v 2 - v 0) := by
  rw [rowSum_fracParentFaces, ite_eq_right (by norm_num), ite_eq_left (by omega)]
  simp [tFace, frac, coarse]

/-- **Merged cells.** Rows add to 1 away from the walls, on any grid. The middle merged cell is included
if its center lies below that of the coarse cell. -/
theorem coordCellsMerged_rowSum_interior (v : ℤ → K) {n i : ℤ} (g₀ g₁ : K) (hi : 2 ≤ i) (h2n : 2 ≤ n)
    (hi' : i < 2 * n ∨ i = 2 * n ∧ midBelow v n = true) :
    rowSum (mergedParentCells (midBelow v n) (tCellMerged v n) i n g₀ g₁) = 1 := by
  refine rowSum_ghosted_interior _ _ _ ?_ ?_ <;> unfold mergedBracket <;> split_ifs with h
  · omega
  · omega
  · omega
  · rcases hi' with h' | h'
    · omega
    · exact absurd h' h

/-- Merged cells with free slip: every row adds to 1. -/
theorem coordCellsMerged_rowSum_free_slip (v : ℤ → K) (n i : ℤ) :
    rowSum (mergedParentCells (midBelow v n) (tCellMerged v n) i n 1 1) = 1 :=
  rowSum_ghosted_free_slip _ _ _

/-- Merged cells next to the high wall: the sum for any ghost ratio. With `g₁ = -1` it is `1 - 2t`. -/
theorem coordCellsMerged_rowSum_high (v : ℤ → K) {n : ℤ} (g₀ g₁ : K) (hn : 1 ≤ n) :
    rowSum (mergedParentCells (midBelow v n) (tCellMerged v n) (2 * n + 1) n g₀ g₁) =
      1 - tCellMerged v n (2 * n + 1) + g₁ * tCellMerged v n (2 * n + 1) := by
  refine rowSum_ghosted_high _ _ _ ?_ ?_ <;> unfold mergedBracket <;> split_ifs <;> omega

/-- **Merged faces.** Rows add to 1 away from the walls, on any grid; the last two fine faces have
`1 - t`, the distance to the wall over the width of the merged cell. -/
theorem coordFacesMerged_rowSum (v : ℤ → K) {n i : ℤ} (hn : 1 ≤ n) (hi : 2 ≤ i) :
    rowSum (mergedParentFaces (tFaceMerged v n) i n) =
      if i < 2 * n then 1 else 1 - tFaceMerged v n i := by
  rw [rowSum_mergedParentFaces, ite_eq_left (by omega)]
  split_ifs <;> first | omega | ring

/-- **Fractions, cells.** On any grid with increasing vertices, a fine center lies between the two
coarse centers it interpolates from. Index brackets are therefore coordinate brackets, and the fractions lie
in `[0, 1]`. -/
theorem tCell_mem {v : ℤ → K} (hv : StrictMono v) {n i : ℤ} (hi : 1 ≤ i) (hi' : i ≤ 2 * n) :
    0 ≤ tCell v n i ∧ tCell v n i ≤ 1 := by
  have cI : ∀ j, 1 ≤ j → j ≤ n → center (coarse v) n j = (v (2 * j - 2) + v (2 * j)) / 2 := by
    intro j h h'
    simp only [center, mid, coarse, show ¬ j < 1 by omega, show ¬ n < j by omega, ite_false,
      show 2 * (j - 1) = 2 * j - 2 by ring]
  obtain ⟨m, rfl | rfl⟩ := Int.even_or_odd' i
  · have a1 : v (2 * m - 2) < v (2 * m - 1) := hv (by omega)
    have a2 : v (2 * m - 1) < v (2 * m) := hv (by omega)
    have a3 : v (2 * m) < v (2 * m + 2) := hv (by omega)
    rw [tCell, show 2 * m / 2 = m by omega, cI m (by omega) (by omega)]
    obtain rfl | hm : m = n ∨ m < n := by omega
    · have : center (coarse v) m (m + 1) = 2 * v (2 * m) - (v (2 * m - 2) + v (2 * m)) / 2 := by
        simp only [center, mid, coarse, show ¬ m + 1 < 1 by omega, lt_add_one, ite_true, ite_false,
          show 2 * (m - 1) = 2 * m - 2 by ring]
      rw [this]
      unfold mid
      exact frac_mem (by linarith) (by linarith) (by linarith)
    · rw [cI (m + 1) (by omega) (by omega), show 2 * (m + 1) - 2 = 2 * m by ring,
        show 2 * (m + 1) = 2 * m + 2 by ring]
      unfold mid
      exact frac_mem (by linarith) (by linarith) (by linarith)
  · have a1 : v (2 * m - 2) < v (2 * m) := hv (by omega)
    have a2 : v (2 * m) < v (2 * m + 1) := hv (by omega)
    have a3 : v (2 * m + 1) < v (2 * m + 2) := hv (by omega)
    have hc : center (coarse v) n m < v (2 * m) := by
      obtain rfl | h0 : m = 0 ∨ 1 ≤ m := by omega
      · have : v 0 < v 2 := hv (by norm_num)
        simp [center, mid, coarse]
        linarith
      · rw [cI m h0 (by omega)]; linarith
    rw [tCell, show (2 * m + 1) / 2 = m by omega, cI (m + 1) (by omega) (by omega),
      show 2 * (m + 1) - 2 = 2 * m by ring, show 2 * (m + 1) = 2 * m + 2 by ring]
    unfold mid
    rw [add_sub_cancel_right]
    exact frac_mem (by linarith) (by linarith) (by linarith)

/-- **Fractions, faces.** -/
theorem tFace_mem {v : ℤ → K} (hv : StrictMono v) (i : ℤ) : 0 ≤ tFace v i ∧ tFace v i ≤ 1 :=
  frac_mem (hv (by omega)) (hv.monotone (by omega)) (hv.monotone (by omega))

/-- **Fractions, merged faces.** `n` interior coarse faces, `2n + 2` fine ones. -/
theorem tFaceMerged_mem {v : ℤ → K} (hv : StrictMono v) {n i : ℤ} (hi' : i ≤ 2 * n + 2) :
    0 ≤ tFaceMerged v n i ∧ tFaceMerged v n i ≤ 1 := by
  unfold tFaceMerged mergedCoarse
  refine frac_mem ?_ ?_ ?_ <;> split_ifs <;>
    first | omega | exact hv (by omega) | exact hv.monotone (by omega)

/-- **Fractions, merged cells.** With the bracket chosen by comparing centers, every fine center lies
between the two coarse centers it interpolates from, on any grid with increasing vertices. -/
theorem tCellMerged_mem {v : ℤ → K} (hv : StrictMono v) {n i : ℤ} (h2n : 2 ≤ n) (hi : 1 ≤ i)
    (hi' : i ≤ 2 * n + 1) : 0 ≤ tCellMerged v n i ∧ tCellMerged v n i ≤ 1 := by
  have a : ∀ j, v j < v (j + 1) := fun j => hv (by omega)
  have w1 : ∀ j < n, mergedCoarse v n j = v (2 * j) := fun j hj => by simp [mergedCoarse, hj.ne]
  have w2 : mergedCoarse v n n = v (2 * n + 1) := by simp [mergedCoarse]
  have c1 : ∀ j, 1 ≤ j → j < n → center (mergedCoarse v n) n j = (v (2 * j - 2) + v (2 * j)) / 2 := by
    intro j h h'
    simp only [center, mid, w1 _ h', w1 (j - 1) (by omega), show ¬ j < 1 by omega,
      show ¬ n < j by omega, ite_false, show 2 * (j - 1) = 2 * j - 2 by ring]
  have m2 : mid (mergedCoarse v n) n = (v (2 * n - 2) + v (2 * n + 1)) / 2 := by
    simp only [mid, w2, w1 (n - 1) (by omega), show 2 * (n - 1) = 2 * n - 2 by ring]
  have c2 : center (mergedCoarse v n) n n = (v (2 * n - 2) + v (2 * n + 1)) / 2 := by
    simp only [center, show ¬ n < 1 by omega, lt_irrefl, ite_false, m2]
  have c3 : center (mergedCoarse v n) n (n + 1) = 2 * v (2 * n + 1) - (v (2 * n - 2) + v (2 * n + 1)) / 2 := by
    simp only [center, show ¬ n + 1 < 1 by omega, lt_add_one, ite_true, ite_false, w2, m2]
  have c0 : center (mergedCoarse v n) n 0 = 2 * v 0 - (v 0 + v 2) / 2 := by
    simp [center, mid, w1 0 (by omega), w1 1 (by omega)]
  have l1 := a (2 * n - 2)
  have l2 := a (2 * n - 1)
  have l3 := a (2 * n)
  rw [show 2 * n - 2 + 1 = 2 * n - 1 by ring] at l1
  rw [show 2 * n - 1 + 1 = 2 * n by ring] at l2
  unfold tCellMerged mergedBracket
  split_ifs with h
  · obtain ⟨rfl, hb⟩ := h
    have hb : mid v (2 * n) < mid (mergedCoarse v n) n := by simpa [midBelow] using hb
    have l0 : v (2 * (n - 1) - 2) < v (2 * n - 2) := hv (by omega)
    have e : v (2 * (n - 1)) = v (2 * n - 2) := by congr 1; ring
    rw [m2] at hb
    rw [sub_add_cancel, c1 (n - 1) (by omega) (by omega), c2]
    unfold mid at hb ⊢
    exact frac_mem (by linarith) (by linarith) hb.le
  · obtain ⟨m, rfl | rfl⟩ := Int.even_or_odd' i
    · rw [show 2 * m / 2 = m by omega]
      obtain rfl | hm : m = n ∨ m < n := by omega
      · have hb : ¬ mid v (2 * m) < mid (mergedCoarse v m) m := by simpa [midBelow] using h
        rw [m2] at hb
        rw [c2, c3]
        unfold mid at hb ⊢
        exact frac_mem (by linarith) (not_lt.mp hb) (by linarith)
      · have k1 : v (2 * m - 2) < v (2 * m - 1) := hv (by omega)
        have k2 : v (2 * m - 1) < v (2 * m) := hv (by omega)
        rw [c1 m (by omega) hm]
        obtain h1 | h1 : m + 1 = n ∨ m + 1 < n := by omega
        · have k3 : v (2 * m) < v (2 * n + 1) := hv (by omega)
          rw [h1, c2, show 2 * n - 2 = 2 * m by omega]
          unfold mid
          exact frac_mem (by linarith) (by linarith) (by linarith)
        · have k3 : v (2 * m) < v (2 * (m + 1)) := hv (by omega)
          rw [c1 (m + 1) (by omega) h1, show 2 * (m + 1) - 2 = 2 * m by ring]
          unfold mid
          exact frac_mem (by linarith) (by linarith) (by linarith)
    · rw [show (2 * m + 1) / 2 = m by omega]
      have k1 : v (2 * m) < v (2 * m + 1) := hv (by omega)
      obtain rfl | hm : m = n ∨ m < n := by omega
      · rw [c2, c3]
        unfold mid
        rw [add_sub_cancel_right]
        exact frac_mem (by linarith) (by linarith) (by linarith)
      · have k2 : v (2 * m + 1) < v (2 * m + 2) := hv (by omega)
        have k4 : v (2 * m - 2) < v (2 * m) := hv (by omega)
        have hc : center (mergedCoarse v n) n m < v (2 * m) := by
          obtain rfl | h0 : m = 0 ∨ 1 ≤ m := by omega
          · have : v 0 < v 2 := hv (by norm_num)
            rw [c0, mul_zero]; linarith
          · rw [c1 m h0 hm]; linarith
        obtain h1 | h1 : m + 1 = n ∨ m + 1 < n := by omega
        · have k3 : v (2 * m + 2) < v (2 * n + 1) := hv (by omega)
          rw [h1, c2, show 2 * n - 2 = 2 * m by omega]
          unfold mid
          rw [add_sub_cancel_right]
          exact frac_mem (by linarith) (by linarith) (by linarith)
        · rw [c1 (m + 1) (by omega) h1, show 2 * (m + 1) - 2 = 2 * m by ring,
            show 2 * (m + 1) = 2 * m + 2 by ring]
          unfold mid
          rw [add_sub_cancel_right]
          exact frac_mem (by linarith) (by linarith) (by linarith)

end Coordinates

/-! ### On a refined grid the merged cell widens the restriction by one cell

On a grid with increasing vertices the middle merged cell may interpolate from the second-last coarse
cell, whose restriction then reads the fine cell `2I + 2`. On a uniform grid that weight is zero. -/

/-- A grid on which the second-last coarse cell (`I = 1` of `n = 2`, five fine cells) has a nonzero weight
for fine cell `4 = 2I + 2`. -/
theorem merged_refined_support :
    ∃ v : ℤ → ℚ, StrictMono v ∧
      entry (mergedChildCells (midBelow v 2) (tCellMerged v 2) 1 2 1 1) 4 ≠ 0 := by
  refine ⟨fun i => if i ≤ 4 then i else 10 * i - 36, ?_, ?_⟩
  · intro a b h
    have hq : (a : ℚ) + 1 ≤ b := by exact_mod_cast h
    dsimp only
    split_ifs with h1 h2 h2
    · exact_mod_cast h
    · have : (5 : ℚ) ≤ b := by exact_mod_cast (by omega : (5 : ℤ) ≤ b)
      have : (a : ℚ) ≤ 4 := by exact_mod_cast h1
      linarith
    · omega
    · linarith
  · norm_num [entry, mergedChildCells, midBelow, tCellMerged, mergedBracket, center, mid, mergedCoarse,
      frac]

end JustRelax.BPXTransfers
