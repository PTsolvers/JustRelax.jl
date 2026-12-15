module

public import JustRelax.Grid
public import Mathlib.Algebra.BigOperators.Ring.Finset
public import Mathlib.Basic.Real.Basic
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Ring

@[expose] public section

/-!
Summation by parts for the 3D staggered velocity operator, in exact arithmetic, on tensor-product
nonuniform grids.

`u i j l` is `Vx` on x-node `i`, y-cell `j`, z-cell `l`; `v i j l` is `Vy` on x-cell `i`, y-node
`j`, z-cell `l`; `w i j l` is `Vz` on x-cell `i`, y-cell `j`, z-node `l` (0-based, as in
`JustRelax.Grid`). Each axis has `n + 1` cells. Normal stresses live on cells, the shear stress
`τxy` on x-node, y-node, z-cell edges (`τxz`, `τyz` likewise). The momentum residuals are those of
`compute_DR_residual_update_V!` (`src/DYREL/velocity_kernels.jl`): `dxa` of the normal stress plus
`dxi` of the two shear stresses. A `Vx` row is weighted by `cdist x · width y · width z`, a cell by
its volume and an edge by `cdist · cdist · width`.

`plane_shear` is the 2D identity for one shear stress; the 3D theorems apply the 1D and 2D
identities with the third index fixed.
-/
namespace JustRelax.Stokes3D

open JustRelax.Grid Finset

theorem sum3_rotate (I J L : Finset ℕ) (F : ℕ → ℕ → ℕ → ℝ) :
    ∑ i ∈ I, ∑ j ∈ J, ∑ l ∈ L, F i j l = ∑ j ∈ J, ∑ l ∈ L, ∑ i ∈ I, F i j l := by
  rw [Finset.sum_comm]; exact Finset.sum_congr rfl fun j _ => Finset.sum_comm

theorem sum3_swap23 (I J L : Finset ℕ) (F : ℕ → ℕ → ℕ → ℝ) :
    ∑ i ∈ I, ∑ j ∈ J, ∑ l ∈ L, F i j l = ∑ i ∈ I, ∑ l ∈ L, ∑ j ∈ J, F i j l :=
  Finset.sum_congr rfl fun _ _ => Finset.sum_comm

/-- Summation by parts along one axis, velocity zero on both walls. -/
theorem axis_pair {x : ℕ → ℝ} {n : ℕ} (hx : StrictNodes x (n + 1)) (f s : ℕ → ℝ) (h0 : f 0 = 0)
    (hn : f (n + 1) = 0) :
    ∑ k ∈ range n, cdist x k * f (k + 1) * dxa x s k =
      -∑ i ∈ range (n + 1), width x i * dxi x f i * s i := by
  have h := summation_by_parts hx f s
  rw [h0, hn] at h
  linarith

/-- Summation by parts along one axis, velocity zero on the first wall only. -/
theorem axis_pair_top {x : ℕ → ℝ} {n : ℕ} (hx : StrictNodes x (n + 1)) (f s : ℕ → ℝ)
    (h0 : f 0 = 0) :
    ∑ k ∈ range n, cdist x k * f (k + 1) * dxa x s k =
      f (n + 1) * s n - ∑ i ∈ range (n + 1), width x i * dxi x f i * s i := by
  have h := summation_by_parts hx f s
  rw [h0] at h
  linarith

/-- One shear stress in a plane: `U` on X-nodes and Y-cells, `V` on X-cells and Y-nodes, `τ` on
X-nodes and Y-nodes. The interior edges give `-Σ τ (∂U/∂Y + ∂V/∂X)`; the wall edges give the
boundary terms, which vanish when the wall stress is zero. -/
theorem plane_shear {X Y : ℕ → ℝ} {nX nY : ℕ} (hX : StrictNodes X (nX + 1))
    (hY : StrictNodes Y (nY + 1)) (U V τ : ℕ → ℕ → ℝ) :
    ∑ k ∈ range nX, ∑ j ∈ range (nY + 1),
        cdist X k * width Y j * U (k + 1) j * dxi Y (fun b => τ (k + 1) b) j +
      ∑ i ∈ range (nX + 1), ∑ q ∈ range nY,
        width X i * cdist Y q * V i (q + 1) * dxi X (fun a => τ a (q + 1)) i =
    -∑ k ∈ range nX, ∑ q ∈ range nY, cdist X k * cdist Y q * τ (k + 1) (q + 1) *
        (dxa Y (fun b => U (k + 1) b) q + dxa X (fun a => V a (q + 1)) k) +
      ∑ k ∈ range nX, cdist X k * (τ (k + 1) (nY + 1) * U (k + 1) nY - τ (k + 1) 0 * U (k + 1) 0) +
      ∑ q ∈ range nY, cdist Y q * (τ (nX + 1) (q + 1) * V nX (q + 1) - τ 0 (q + 1) * V 0 (q + 1)) := by
  have h1 : ∀ k, ∑ j ∈ range (nY + 1),
      cdist X k * width Y j * U (k + 1) j * dxi Y (fun b => τ (k + 1) b) j =
      cdist X k * (τ (k + 1) (nY + 1) * U (k + 1) nY - τ (k + 1) 0 * U (k + 1) 0) -
        ∑ q ∈ range nY, cdist X k * cdist Y q * τ (k + 1) (q + 1) * dxa Y (fun b => U (k + 1) b) q := by
    intro k
    have h := summation_by_parts hY (fun b => τ (k + 1) b) (fun b => U (k + 1) b)
    have e : ∑ j ∈ range (nY + 1),
        cdist X k * width Y j * U (k + 1) j * dxi Y (fun b => τ (k + 1) b) j =
        cdist X k * ∑ j ∈ range (nY + 1),
          width Y j * dxi Y (fun b => τ (k + 1) b) j * U (k + 1) j := by
      rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun j _ => by ring
    rw [e, h, mul_sub, Finset.mul_sum]
    congr 1
    exact Finset.sum_congr rfl fun q _ => by ring
  have h2 : ∀ q, ∑ i ∈ range (nX + 1),
      width X i * cdist Y q * V i (q + 1) * dxi X (fun a => τ a (q + 1)) i =
      cdist Y q * (τ (nX + 1) (q + 1) * V nX (q + 1) - τ 0 (q + 1) * V 0 (q + 1)) -
        ∑ k ∈ range nX, cdist X k * cdist Y q * τ (k + 1) (q + 1) * dxa X (fun a => V a (q + 1)) k := by
    intro q
    have h := summation_by_parts hX (fun a => τ a (q + 1)) (fun a => V a (q + 1))
    have e : ∑ i ∈ range (nX + 1),
        width X i * cdist Y q * V i (q + 1) * dxi X (fun a => τ a (q + 1)) i =
        cdist Y q * ∑ i ∈ range (nX + 1),
          width X i * dxi X (fun a => τ a (q + 1)) i * V i (q + 1) := by
      rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
    rw [e, h, mul_sub, Finset.mul_sum]
    congr 1
    exact Finset.sum_congr rfl fun k _ => by ring
  rw [Finset.sum_congr rfl fun k _ => h1 k, Finset.sum_comm, Finset.sum_congr rfl fun q _ => h2 q,
    Finset.sum_sub_distrib, Finset.sum_sub_distrib]
  have e : ∑ q ∈ range nY, ∑ k ∈ range nX,
      cdist X k * cdist Y q * τ (k + 1) (q + 1) * dxa X (fun a => V a (q + 1)) k =
      ∑ k ∈ range nX, ∑ q ∈ range nY,
        cdist X k * cdist Y q * τ (k + 1) (q + 1) * dxa X (fun a => V a (q + 1)) k :=
    Finset.sum_comm
  rw [e]
  have e2 : ∑ k ∈ range nX, ∑ q ∈ range nY, cdist X k * cdist Y q * τ (k + 1) (q + 1) *
        (dxa Y (fun b => U (k + 1) b) q + dxa X (fun a => V a (q + 1)) k) =
      ∑ k ∈ range nX, ∑ q ∈ range nY,
          cdist X k * cdist Y q * τ (k + 1) (q + 1) * dxa Y (fun b => U (k + 1) b) q +
        ∑ k ∈ range nX, ∑ q ∈ range nY,
          cdist X k * cdist Y q * τ (k + 1) (q + 1) * dxa X (fun a => V a (q + 1)) k := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun q _ => by ring
  rw [e2]
  ring

/-! ### Normal stresses -/

variable {x y z : ℕ → ℝ} {nx ny nz : ℕ}

theorem normal_x (hx : StrictNodes x (nx + 1)) (u s : ℕ → ℕ → ℕ → ℝ)
    (hu : ∀ j l, u 0 j l = 0 ∧ u (nx + 1) j l = 0) :
    ∑ k ∈ range nx, ∑ j ∈ range (ny + 1), ∑ l ∈ range (nz + 1),
        cdist x k * width y j * width z l * u (k + 1) j l * dxa x (fun a => s a j l) k =
      -∑ i ∈ range (nx + 1), ∑ j ∈ range (ny + 1), ∑ l ∈ range (nz + 1),
        width x i * width y j * width z l * dxi x (fun a => u a j l) i * s i j l := by
  rw [sum3_rotate (range nx), sum3_rotate (range (nx + 1)), ← Finset.sum_neg_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [← Finset.sum_neg_distrib]
  refine Finset.sum_congr rfl fun l _ => ?_
  have h := axis_pair hx (fun a => u a j l) (fun a => s a j l) (hu j l).1 (hu j l).2
  have h' := congrArg (fun t => width y j * width z l * t) h
  simp only [Finset.mul_sum, mul_neg] at h'
  convert h' using 1
  · exact Finset.sum_congr rfl fun k _ => by ring
  · congr 1; exact Finset.sum_congr rfl fun i _ => by ring

theorem normal_y (hy : StrictNodes y (ny + 1)) (v s : ℕ → ℕ → ℕ → ℝ)
    (hv : ∀ i l, v i 0 l = 0 ∧ v i (ny + 1) l = 0) :
    ∑ i ∈ range (nx + 1), ∑ k ∈ range ny, ∑ l ∈ range (nz + 1),
        width x i * cdist y k * width z l * v i (k + 1) l * dxa y (fun a => s i a l) k =
      -∑ i ∈ range (nx + 1), ∑ j ∈ range (ny + 1), ∑ l ∈ range (nz + 1),
        width x i * width y j * width z l * dxi y (fun a => v i a l) j * s i j l := by
  rw [sum3_swap23 (range (nx + 1)) (range ny), sum3_swap23 (range (nx + 1)) (range (ny + 1)),
    ← Finset.sum_neg_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← Finset.sum_neg_distrib]
  refine Finset.sum_congr rfl fun l _ => ?_
  have h := axis_pair hy (fun a => v i a l) (fun a => s i a l) (hv i l).1 (hv i l).2
  have h' := congrArg (fun t => width x i * width z l * t) h
  simp only [Finset.mul_sum, mul_neg] at h'
  convert h' using 1
  · exact Finset.sum_congr rfl fun k _ => by ring
  · congr 1; exact Finset.sum_congr rfl fun j _ => by ring

/-- The `Vz` rows cover the interior z-nodes `1, …, nz`; the top node `nz + 1` may carry a
nonzero velocity, which leaves the boundary term of the top cells. -/
theorem normal_z (hz : StrictNodes z (nz + 1)) (w s : ℕ → ℕ → ℕ → ℝ)
    (hw : ∀ i j, w i j 0 = 0) :
    ∑ i ∈ range (nx + 1), ∑ j ∈ range (ny + 1), ∑ k ∈ range nz,
        width x i * width y j * cdist z k * w i j (k + 1) * dxa z (fun a => s i j a) k =
      ∑ i ∈ range (nx + 1), ∑ j ∈ range (ny + 1), width x i * width y j * w i j (nz + 1) * s i j nz -
      ∑ i ∈ range (nx + 1), ∑ j ∈ range (ny + 1), ∑ l ∈ range (nz + 1),
        width x i * width y j * width z l * dxi z (fun a => w i j a) l * s i j l := by
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  have h := axis_pair_top hz (fun a => w i j a) (fun a => s i j a) (hw i j)
  have h' := congrArg (fun t => width x i * width y j * t) h
  simp only [Finset.mul_sum, mul_sub] at h'
  convert h' using 1
  · exact Finset.sum_congr rfl fun k _ => by ring
  · congr 1
    · ring
    · exact Finset.sum_congr rfl fun l _ => by ring

/-! ### Shear stresses -/

/-- `τxy` on x-node, y-node, z-cell edges, in the `Vx` and `Vy` rows. -/
theorem shear_xy (hx : StrictNodes x (nx + 1)) (hy : StrictNodes y (ny + 1))
    (u v τ : ℕ → ℕ → ℕ → ℝ) :
    ∑ k ∈ range nx, ∑ j ∈ range (ny + 1), ∑ l ∈ range (nz + 1),
        cdist x k * width y j * width z l * u (k + 1) j l * dxi y (fun b => τ (k + 1) b l) j +
      ∑ i ∈ range (nx + 1), ∑ q ∈ range ny, ∑ l ∈ range (nz + 1),
        width x i * cdist y q * width z l * v i (q + 1) l * dxi x (fun a => τ a (q + 1) l) i =
    ∑ l ∈ range (nz + 1), width z l *
      (-∑ k ∈ range nx, ∑ q ∈ range ny, cdist x k * cdist y q * τ (k + 1) (q + 1) l *
          (dxa y (fun b => u (k + 1) b l) q + dxa x (fun a => v a (q + 1) l) k) +
        ∑ k ∈ range nx, cdist x k *
          (τ (k + 1) (ny + 1) l * u (k + 1) ny l - τ (k + 1) 0 l * u (k + 1) 0 l) +
        ∑ q ∈ range ny, cdist y q *
          (τ (nx + 1) (q + 1) l * v nx (q + 1) l - τ 0 (q + 1) l * v 0 (q + 1) l)) := by
  have hr : ∀ (I J : Finset ℕ) (F : ℕ → ℕ → ℕ → ℝ),
      ∑ i ∈ I, ∑ j ∈ J, ∑ l ∈ range (nz + 1), F i j l =
        ∑ l ∈ range (nz + 1), ∑ i ∈ I, ∑ j ∈ J, F i j l := by
    intro I J F
    rw [sum3_swap23, Finset.sum_comm]
  rw [hr, hr, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun l _ => ?_
  rw [← plane_shear hx hy (fun a b => u a b l) (fun a b => v a b l) (fun a b => τ a b l),
    mul_add, Finset.mul_sum, Finset.mul_sum]
  congr 1
  · exact Finset.sum_congr rfl fun k _ => by
      rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun j _ => by ring
  · exact Finset.sum_congr rfl fun i _ => by
      rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun q _ => by ring

/-- `τxz` on x-node, y-cell, z-node edges, in the `Vx` and `Vz` rows. -/
theorem shear_xz (hx : StrictNodes x (nx + 1)) (hz : StrictNodes z (nz + 1))
    (u w τ : ℕ → ℕ → ℕ → ℝ) :
    ∑ k ∈ range nx, ∑ j ∈ range (ny + 1), ∑ l ∈ range (nz + 1),
        cdist x k * width y j * width z l * u (k + 1) j l * dxi z (fun b => τ (k + 1) j b) l +
      ∑ i ∈ range (nx + 1), ∑ j ∈ range (ny + 1), ∑ q ∈ range nz,
        width x i * width y j * cdist z q * w i j (q + 1) * dxi x (fun a => τ a j (q + 1)) i =
    ∑ j ∈ range (ny + 1), width y j *
      (-∑ k ∈ range nx, ∑ q ∈ range nz, cdist x k * cdist z q * τ (k + 1) j (q + 1) *
          (dxa z (fun b => u (k + 1) j b) q + dxa x (fun a => w a j (q + 1)) k) +
        ∑ k ∈ range nx, cdist x k *
          (τ (k + 1) j (nz + 1) * u (k + 1) j nz - τ (k + 1) j 0 * u (k + 1) j 0) +
        ∑ q ∈ range nz, cdist z q *
          (τ (nx + 1) j (q + 1) * w nx j (q + 1) - τ 0 j (q + 1) * w 0 j (q + 1))) := by
  rw [Finset.sum_comm (s := range nx), Finset.sum_comm (s := range (nx + 1)),
    ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [← plane_shear hx hz (fun a b => u a j b) (fun a b => w a j b) (fun a b => τ a j b),
    mul_add, Finset.mul_sum, Finset.mul_sum]
  congr 1
  · exact Finset.sum_congr rfl fun k _ => by
      rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun l _ => by ring
  · exact Finset.sum_congr rfl fun i _ => by
      rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun q _ => by ring

/-- `τyz` on x-cell, y-node, z-node edges, in the `Vy` and `Vz` rows. -/
theorem shear_yz (hy : StrictNodes y (ny + 1)) (hz : StrictNodes z (nz + 1))
    (v w τ : ℕ → ℕ → ℕ → ℝ) :
    ∑ i ∈ range (nx + 1), ∑ k ∈ range ny, ∑ l ∈ range (nz + 1),
        width x i * cdist y k * width z l * v i (k + 1) l * dxi z (fun b => τ i (k + 1) b) l +
      ∑ i ∈ range (nx + 1), ∑ j ∈ range (ny + 1), ∑ q ∈ range nz,
        width x i * width y j * cdist z q * w i j (q + 1) * dxi y (fun a => τ i a (q + 1)) j =
    ∑ i ∈ range (nx + 1), width x i *
      (-∑ k ∈ range ny, ∑ q ∈ range nz, cdist y k * cdist z q * τ i (k + 1) (q + 1) *
          (dxa z (fun b => v i (k + 1) b) q + dxa y (fun a => w i a (q + 1)) k) +
        ∑ k ∈ range ny, cdist y k *
          (τ i (k + 1) (nz + 1) * v i (k + 1) nz - τ i (k + 1) 0 * v i (k + 1) 0) +
        ∑ q ∈ range nz, cdist z q *
          (τ i (ny + 1) (q + 1) * w i ny (q + 1) - τ i 0 (q + 1) * w i 0 (q + 1))) := by
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← plane_shear hy hz (fun a b => v i a b) (fun a b => w i a b) (fun a b => τ i a b),
    mul_add, Finset.mul_sum, Finset.mul_sum]
  congr 1
  · exact Finset.sum_congr rfl fun k _ => by
      rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun l _ => by ring
  · exact Finset.sum_congr rfl fun j _ => by
      rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun q _ => by ring

end JustRelax.Stokes3D
