module

public import JustRelax.Grid
public import Mathlib.Algebra.BigOperators.Ring.Finset

@[expose] public section

/-!
Adjointness of the discrete divergence and pressure gradient of the 2D Stokes kernels, in exact
arithmetic, on tensor-product nonuniform grids.

`u k j` is `Vx` on x-node `k` and y-cell `j`, `v i k` is `Vy` on x-cell `i` and y-node `k`, and
`P i j` is the cell pressure (0-based, as in `JustRelax.Grid`). `div2` is the cell divergence of
`compute_∇V!`; `dxa` along each axis is the pressure gradient of the velocity update. Cells are
weighted by their area, `Vx` faces by `cdist x · width y` and `Vy` faces by
`width x · cdist y` (`pdist` across a periodic seam). The identities state `div = -gradᵀ` in
those inner products, so the discrete Stokes saddle-point operator is symmetric.
-/
namespace JustRelax.Stokes

open JustRelax.Grid

variable {K : Type*} [Field K] [LinearOrder K] [IsStrictOrderedRing K] {x y : ℕ → K} {n m : ℕ}

/-- The `y` derivative part, for `Vy` vanishing on the bottom and top walls. -/
theorem y_part (hy : StrictNodes y (m + 1)) (v P : ℕ → ℕ → K)
    (hv0 : ∀ i, v i 0 = 0) (hvm : ∀ i, v i (m + 1) = 0) :
    ∑ i ∈ Finset.range (n + 1), ∑ j ∈ Finset.range (m + 1),
        width x i * width y j * dxi y (fun k => v i k) j * P i j =
      -∑ i ∈ Finset.range (n + 1), ∑ k ∈ Finset.range m,
        width x i * cdist y k * v i (k + 1) * dxa y (fun l => P i l) k := by
  rw [← Finset.sum_neg_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  have h := summation_by_parts hy (fun k => v i k) (fun l => P i l)
  simp only [hv0, hvm, zero_mul, sub_zero, zero_sub] at h
  calc ∑ j ∈ Finset.range (m + 1), width x i * width y j * dxi y (fun k => v i k) j * P i j
      = width x i * ∑ j ∈ Finset.range (m + 1), width y j * dxi y (fun k => v i k) j * P i j := by
        rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun _ _ => by ring
    _ = _ := by
        rw [h, mul_neg, Finset.mul_sum]
        congr 1
        exact Finset.sum_congr rfl fun _ _ => by ring

/-- The `x` derivative part, for `Vx` vanishing on the left and right walls. -/
theorem x_part (hx : StrictNodes x (n + 1)) (u P : ℕ → ℕ → K)
    (hu0 : ∀ j, u 0 j = 0) (hun : ∀ j, u (n + 1) j = 0) :
    ∑ i ∈ Finset.range (n + 1), ∑ j ∈ Finset.range (m + 1),
        width x i * width y j * dxi x (fun k => u k j) i * P i j =
      -∑ j ∈ Finset.range (m + 1), ∑ k ∈ Finset.range n,
        width y j * cdist x k * u (k + 1) j * dxa x (fun l => P l j) k := by
  rw [Finset.sum_comm, ← Finset.sum_neg_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  have h := summation_by_parts hx (fun k => u k j) (fun l => P l j)
  simp only [hu0, hun, zero_mul, sub_zero, zero_sub] at h
  calc ∑ i ∈ Finset.range (n + 1), width x i * width y j * dxi x (fun k => u k j) i * P i j
      = width y j * ∑ i ∈ Finset.range (n + 1), width x i * dxi x (fun k => u k j) i * P i j := by
        rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun _ _ => by ring
    _ = _ := by
        rw [h, mul_neg, Finset.mul_sum]
        congr 1
        exact Finset.sum_congr rfl fun _ _ => by ring

/-- The `x` derivative part on an axis periodic in `x`: `Vx` closes across the seam. -/
theorem x_part_periodic (hx : StrictNodes x (n + 1)) (u P : ℕ → ℕ → K)
    (hu : ∀ j, u (n + 1) j = u 0 j) :
    ∑ i ∈ Finset.range (n + 1), ∑ j ∈ Finset.range (m + 1),
        width x i * width y j * dxi x (fun k => u k j) i * P i j =
      -∑ j ∈ Finset.range (m + 1), ∑ k ∈ Finset.range (n + 1),
        width y j * pdist x (n + 1) k * u (k + 1) j * dxaw x (fun l => P l j) (n + 1) k := by
  rw [Finset.sum_comm, ← Finset.sum_neg_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  have h := periodic_summation_by_parts hx (fun k => u k j) (fun l => P l j) (hu j)
  calc ∑ i ∈ Finset.range (n + 1), width x i * width y j * dxi x (fun k => u k j) i * P i j
      = width y j * ∑ i ∈ Finset.range (n + 1), width x i * dxi x (fun k => u k j) i * P i j := by
        rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun _ _ => by ring
    _ = _ := by
        rw [h, mul_neg, Finset.mul_sum]
        congr 1
        exact Finset.sum_congr rfl fun _ _ => by ring

omit [LinearOrder K] [IsStrictOrderedRing K] in
/-- Cell sum of `div2` against `P` split into its two axis parts. -/
theorem div2_split (u v P : ℕ → ℕ → K) :
    ∑ i ∈ Finset.range (n + 1), ∑ j ∈ Finset.range (m + 1),
        width x i * width y j * div2 x y u v i j * P i j =
      ∑ i ∈ Finset.range (n + 1), ∑ j ∈ Finset.range (m + 1),
          width x i * width y j * dxi x (fun k => u k j) i * P i j +
        ∑ i ∈ Finset.range (n + 1), ∑ j ∈ Finset.range (m + 1),
          width x i * width y j * dxi y (fun k => v i k) j * P i j := by
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun j _ => by unfold div2; ring

/-- Walls on all four sides (free slip or no slip: the normal velocity vanishes):
`Σ_cells area · div V · P = -Σ_faces dual area · V · grad P`. -/
theorem grad_div_adjoint (hx : StrictNodes x (n + 1)) (hy : StrictNodes y (m + 1))
    (u v P : ℕ → ℕ → K) (hu0 : ∀ j, u 0 j = 0) (hun : ∀ j, u (n + 1) j = 0)
    (hv0 : ∀ i, v i 0 = 0) (hvm : ∀ i, v i (m + 1) = 0) :
    ∑ i ∈ Finset.range (n + 1), ∑ j ∈ Finset.range (m + 1),
        width x i * width y j * div2 x y u v i j * P i j =
      -(∑ j ∈ Finset.range (m + 1), ∑ k ∈ Finset.range n,
          width y j * cdist x k * u (k + 1) j * dxa x (fun l => P l j) k) -
        ∑ i ∈ Finset.range (n + 1), ∑ k ∈ Finset.range m,
          width x i * cdist y k * v i (k + 1) * dxa y (fun l => P i l) k := by
  rw [div2_split, x_part hx u P hu0 hun, y_part hy v P hv0 hvm]
  ring

/-- Periodic in `x`, walls at the bottom and top. -/
theorem grad_div_adjoint_periodic (hx : StrictNodes x (n + 1)) (hy : StrictNodes y (m + 1))
    (u v P : ℕ → ℕ → K) (hu : ∀ j, u (n + 1) j = u 0 j)
    (hv0 : ∀ i, v i 0 = 0) (hvm : ∀ i, v i (m + 1) = 0) :
    ∑ i ∈ Finset.range (n + 1), ∑ j ∈ Finset.range (m + 1),
        width x i * width y j * div2 x y u v i j * P i j =
      -(∑ j ∈ Finset.range (m + 1), ∑ k ∈ Finset.range (n + 1),
          width y j * pdist x (n + 1) k * u (k + 1) j * dxaw x (fun l => P l j) (n + 1) k) -
        ∑ i ∈ Finset.range (n + 1), ∑ k ∈ Finset.range m,
          width x i * cdist y k * v i (k + 1) * dxa y (fun l => P i l) k := by
  rw [div2_split, x_part_periodic hx u P hu, y_part hy v P hv0 hvm]
  ring

end JustRelax.Stokes
