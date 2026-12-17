module

public import Mathlib.Algebra.BigOperators.Intervals
public import Mathlib.Algebra.Order.Field.Basic
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.LinearCombination
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Ring

@[expose] public section

/-!
One axis of a nonuniform staggered grid and its first-derivative operators, in exact
arithmetic.

Indices are 0-based: Lean index `i` is Julia index `i + 1`. A grid of `n` cells has nodes
`x 0 < … < x n`. Cell `i` spans `[x i, x (i + 1)]`. Nodes `1, …, n - 1` are interior.

Julia correspondence (`src/grid/Cartesian.jl`, `_geometry_from_vertices`):

| Lean | Julia |
| --- | --- |
| `x i` | `xvi[1][i + 1]` |
| `center x i` | `xci[1][i + 1]` |
| `width x i` | `di.vertex[1][i + 1]`, inverse `_di.vertex[1][i + 1]` |
| `cdist x j` | `di.center[1][j + 1]`, inverse `_di.center[1][j + 1]` |
-/
namespace JustRelax.Grid

variable {K : Type*} [Field K]

/-- Width of cell `i`: `diff(xvi[1])`, stored as `di.vertex` in `src/grid/Cartesian.jl`. -/
def width (x : ℕ → K) (i : ℕ) : K := x (i + 1) - x i

/-- Center of cell `i`: `xci` in `_geometry_from_vertices` (`src/grid/Cartesian.jl`). -/
def center (x : ℕ → K) (i : ℕ) : K := (x i + x (i + 1)) / 2

/-- Distance between the centers of cells `j` and `j + 1`, i.e. the spacing attached to interior
node `j + 1`: `diff(xci[1])`, stored as `di.center` in `src/grid/Cartesian.jl`. -/
def cdist (x : ℕ → K) (j : ℕ) : K := center x (j + 1) - center x j

/-- Derivative of node values `v` onto cell `i`: `_d_xi(A, _dx, i, j)` in `src/MiniKernels.jl`,
`(-A[i, j + 1] + A[i + 1, j + 1]) * _dx`, with `_dx = _di.vertex[1][i]` as passed by
`compute_∇V!` and `compute_strain_rate!` (`src/stokes/VelocityKernels.jl`). -/
def dxi (x v : ℕ → K) (i : ℕ) : K := (-v i + v (i + 1)) * (width x i)⁻¹

/-- Derivative of cell values `p` onto interior node `j + 1`: `_d_xa(A, _dx, i, j)` in
`src/MiniKernels.jl`, `(-A[i, j] + A[i + 1, j]) * _dx`, with `_dx = _di.center[1][i]` as passed
by the `Vx` update of `compute_V!` (`src/stokes/VelocityKernels.jl`). -/
def dxa (x p : ℕ → K) (j : ℕ) : K := (-p j + p (j + 1)) * (cdist x j)⁻¹

/-- Cell divergence of face velocities: `div(Ax, Ay, _dx, _dy, i, j)` in
`src/MiniKernels.jl`, with `_dx, _dy` from `_di.vertex` as in
`src/stokes/VelocityKernels.jl`. The transverse face index is fixed by the caller. -/
def div2 (x y : ℕ → K) (u v : ℕ → ℕ → K) (i j : ℕ) : K :=
  dxi x (fun k => u k j) i + dxi y (fun k => v i k) j

/-- Spacing of the face after cell `j` on an axis of `n` cells that may be periodic:
`di.center[1][j + 1]` of a `Geometry` built from vertices (`src/grid/Cartesian.jl`). Entries
`j + 1 < n` are `cdist`; the last spans the seam from cell `n - 1` to cell `0`. -/
def pdist (x : ℕ → K) (n j : ℕ) : K :=
  if j + 1 < n then cdist x j else (width x 0 + width x (n - 1)) / 2

/-- Forward difference of cell values that wraps from the last cell onto the first:
`_d_xa_wrap(A, _dx, j + 1, …)` in `src/MiniKernels.jl`, with `_dx = _di.center[1][j + 1]` as
passed by the periodic momentum residuals (`src/DYREL/velocity_kernels.jl`). -/
def dxaw (x p : ℕ → K) (n j : ℕ) : K := (-p j + p ((j + 1) % n)) * (pdist x n j)⁻¹

/-- Nodes `x 0 < … < x n` of a grid with `n` cells. -/
def StrictNodes [LinearOrder K] (x : ℕ → K) (n : ℕ) : Prop := ∀ i < n, x i < x (i + 1)

theorem cdist_eq (x : ℕ → K) (j : ℕ) : cdist x j = (x (j + 2) - x j) / 2 := by
  unfold cdist center
  ring

section Ordered

variable [LinearOrder K] [IsStrictOrderedRing K] {x : ℕ → K} {n : ℕ}

theorem width_pos (hx : StrictNodes x n) {i : ℕ} (hi : i < n) : 0 < width x i :=
  sub_pos.mpr (hx i hi)

/-- Center-to-center distances are positive at every interior node. -/
theorem cdist_pos (hx : StrictNodes x n) {j : ℕ} (hj : j + 1 < n) : 0 < cdist x j := by
  rw [cdist_eq]
  have h0 := hx j (by omega)
  have h1 := hx (j + 1) hj
  linarith

theorem width_mul_dxi (hx : StrictNodes x n) (v : ℕ → K) {i : ℕ} (hi : i < n) :
    width x i * dxi x v i = v (i + 1) - v i := by
  have := (width_pos hx hi).ne'
  unfold dxi
  field_simp
  ring

theorem cdist_mul_dxa (hx : StrictNodes x n) (p : ℕ → K) {j : ℕ} (hj : j + 1 < n) :
    cdist x j * dxa x p j = p (j + 1) - p j := by
  have := (cdist_pos hx hj).ne'
  unfold dxa
  field_simp
  ring

/-- `dxi` differentiates affine node values exactly in every cell of any nonuniform grid. -/
theorem dxi_affine (hx : StrictNodes x n) (a b : K) {i : ℕ} (hi : i < n) :
    dxi x (fun k => a + b * x k) i = b := by
  have := (width_pos hx hi).ne'
  unfold dxi
  unfold width at this ⊢
  field_simp
  ring

/-- `dxa` differentiates values affine in the cell centers exactly at every interior node of
any nonuniform grid. -/
theorem dxa_affine (hx : StrictNodes x n) (a b : K) {j : ℕ} (hj : j + 1 < n) :
    dxa x (fun k => a + b * center x k) j = b := by
  have := (cdist_pos hx hj).ne'
  unfold dxa
  unfold cdist at this ⊢
  field_simp
  ring

/-- The 2D divergence is exact for an affine velocity field on a tensor-product
nonuniform grid, including the first and last cells. -/
theorem div2_affine {y : ℕ → K} {m : ℕ} (hx : StrictNodes x n)
    (hy : StrictNodes y m) (a b c d e f : K) {i j : ℕ}
    (hi : i < n) (hj : j < m) :
    div2 x y (fun k l => a + b * x k + c * y l)
      (fun k l => d + e * x k + f * y l) i j = b + f := by
  unfold div2
  convert congrArg₂ (· + ·)
    (dxi_affine hx (a + c * y j) b hi)
    (dxi_affine hy (d + e * x i) f hj) using 1; simp [add_comm, add_left_comm, add_assoc]

/-- Telescoping: the width-weighted sum of `dxi v` over all cells is `v n - v 0`. -/
theorem dxi_telescope (hx : StrictNodes x n) (v : ℕ → K) :
    ∑ i ∈ Finset.range n, width x i * dxi x v i = v n - v 0 := by
  rw [Finset.sum_congr rfl fun i hi => width_mul_dxi hx v (Finset.mem_range.mp hi)]
  exact Finset.sum_range_sub v n

/-- Discrete summation by parts on `n + 1` cells. With cell values weighted by `width` and
interior-node values weighted by `cdist`, `dxi = -dxaᵀ` up to the boundary term
`v (n + 1) * p n - v 0 * p 0`, which vanishes when `v` is zero on both boundary nodes. -/
theorem summation_by_parts (hx : StrictNodes x (n + 1)) (v p : ℕ → K) :
    ∑ i ∈ Finset.range (n + 1), width x i * dxi x v i * p i =
      v (n + 1) * p n - v 0 * p 0 -
        ∑ j ∈ Finset.range n, cdist x j * v (j + 1) * dxa x p j := by
  have hD : ∀ i ∈ Finset.range (n + 1), width x i * dxi x v i * p i = (v (i + 1) - v i) * p i :=
    fun i hi => by rw [width_mul_dxi hx v (Finset.mem_range.mp hi)]
  have hG : ∀ j ∈ Finset.range n,
      cdist x j * v (j + 1) * dxa x p j = v (j + 1) * (p (j + 1) - p j) := fun j hj => by
    rw [mul_right_comm, cdist_mul_dxa hx p (by simpa using Finset.mem_range.mp hj)]
    ring
  rw [Finset.sum_congr rfl hD, Finset.sum_congr rfl hG]
  clear hx hD hG
  induction n with
  | zero => simp; ring
  | succ m ih =>
    rw [Finset.sum_range_succ, ih, Finset.sum_range_succ]
    ring

/-- The seam entry of `pdist` is the distance from the last cell center to the first cell center
translated by the domain length, i.e. to the periodic ghost center (`ghost_centers` in
`src/grid/Grid.jl`). -/
theorem pdist_seam (x : ℕ → K) {n : ℕ} (hn : 0 < n) :
    pdist x n (n - 1) = (center x 0 + (x n - x 0)) - center x (n - 1) := by
  have hs : ¬ (n - 1 + 1 < n) := by omega
  have he : n - 1 + 1 = n := by omega
  rw [pdist, ite_eq_right hs]
  simp only [width, center, he]
  ring

theorem pdist_pos (hx : StrictNodes x n) {j : ℕ} (hj : j < n) : 0 < pdist x n j := by
  unfold pdist
  split_ifs with h
  · exact cdist_pos hx h
  · have := width_pos hx (i := 0) (by omega)
    have := width_pos hx (i := n - 1) (by omega)
    linarith

theorem pdist_mul_dxaw (hx : StrictNodes x n) (p : ℕ → K) {j : ℕ} (hj : j < n) :
    pdist x n j * dxaw x p n j = p ((j + 1) % n) - p j := by
  have := (pdist_pos hx hj).ne'
  unfold dxaw
  field_simp
  ring

/-- Periodic summation by parts on `m + 1` cells: when the node values close across the seam
(`v (m + 1) = v 0`), `dxi = -dxawᵀ` exactly, with cells weighted by `width` and faces by
`pdist`. No boundary term remains, so the periodic saddle-point operator is symmetric on any
nonuniform grid. Adjointness holds for any positive seam weight; `pdist_seam` is what makes the
seam weight the geometric distance across the seam. -/
theorem periodic_summation_by_parts (hx : StrictNodes x (n + 1)) (v p : ℕ → K)
    (hv : v (n + 1) = v 0) :
    ∑ i ∈ Finset.range (n + 1), width x i * dxi x v i * p i =
      -∑ j ∈ Finset.range (n + 1), pdist x (n + 1) j * v (j + 1) * dxaw x p (n + 1) j := by
  have hseam : pdist x (n + 1) n * v (n + 1) * dxaw x p (n + 1) n = v (n + 1) * (p 0 - p n) := by
    rw [mul_right_comm, pdist_mul_dxaw hx p (by omega), Nat.mod_self]
    ring
  have hin : ∀ j ∈ Finset.range n,
      pdist x (n + 1) j * v (j + 1) * dxaw x p (n + 1) j = cdist x j * v (j + 1) * dxa x p j := by
    intro j hj
    have hj' : j + 1 < n + 1 := by simpa using Finset.mem_range.mp hj
    simp only [dxaw, dxa, pdist, ite_eq_left hj', Nat.mod_eq_of_lt hj']
  rw [summation_by_parts hx v p, Finset.sum_range_succ, hseam, Finset.sum_congr rfl hin, hv]
  ring

end Ordered

end JustRelax.Grid
