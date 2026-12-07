module

public import Mathlib.Algebra.Order.BigOperators.Group.Finset
public import JustRelax.Grid

@[expose] public section

/-!
Conservation and dissipation of the conductive flux divergence
(`src/thermal_diffusion/DiffusionPT_kernels.jl`), in exact arithmetic, on one nonuniform axis.

Faces `0, …, n` bound cells `0, …, n - 1`. `check_res!` and `update_T` difference the face
fluxes `q` onto each cell with its width: `dxi x q i`. An interior face `j + 1` carries the
flux `q (j + 1) = -k j · dxa x T j` between the centers of cells `j` and `j + 1`; on a periodic
axis the seam face uses the seam spacing `pdist`, and both of its copies carry the same flux
(`_face_inv_spacing`, wrapped neighbor cells).
-/
namespace JustRelax.Conduction

open JustRelax.Grid

variable {K : Type*} [Field K] [LinearOrder K] [IsStrictOrderedRing K] {x : ℕ → K} {n : ℕ}

/-- Heat budget: the width-weighted sum of the flux divergence is the net boundary flux. -/
theorem budget (hx : StrictNodes x n) (q : ℕ → K) :
    ∑ i ∈ Finset.range n, width x i * dxi x q i = q n - q 0 :=
  dxi_telescope hx q

/-- No-flux walls conserve heat: `Σ width · div q = 0`. -/
theorem no_flux_conserves (hx : StrictNodes x n) (q : ℕ → K) (h0 : q 0 = 0) (hn : q n = 0) :
    ∑ i ∈ Finset.range n, width x i * dxi x q i = 0 := by
  rw [budget hx, h0, hn, sub_zero]

/-- Prescribed boundary fluxes change the heat content by exactly their difference. -/
theorem constant_flux_budget (hx : StrictNodes x n) (q : ℕ → K) {qL qR : K} (h0 : q 0 = qL)
    (hn : q n = qR) : ∑ i ∈ Finset.range n, width x i * dxi x q i = qR - qL := by
  rw [budget hx, h0, hn]

/-- A periodic seam whose two copies carry the same flux conserves heat. -/
theorem periodic_conserves (hx : StrictNodes x n) (q : ℕ → K) (hseam : q n = q 0) :
    ∑ i ∈ Finset.range n, width x i * dxi x q i = 0 := by
  rw [budget hx, hseam, sub_self]

/-- Dissipation with no-flux walls: for interior fluxes `-k · dxa T` with `k ≥ 0`,
`Σ width · T · div q = Σ cdist · k · (dxa T)² ≥ 0`, so `∂t T = -div q` never increases
`Σ width · T²`. -/
theorem no_flux_dissipates (hx : StrictNodes x (n + 1)) (T k : ℕ → K) (hk : ∀ j, 0 ≤ k j)
    (q : ℕ → K) (h0 : q 0 = 0) (hn : q (n + 1) = 0)
    (hq : ∀ j < n, q (j + 1) = -k j * dxa x T j) :
    0 ≤ ∑ i ∈ Finset.range (n + 1), width x i * dxi x q i * T i := by
  rw [summation_by_parts hx q T, h0, hn, zero_mul, zero_mul, sub_zero, zero_sub]
  rw [← Finset.sum_neg_distrib]
  refine Finset.sum_nonneg fun j hj => ?_
  have hj' : j < n := Finset.mem_range.mp hj
  rw [hq j hj']
  have hc := (cdist_pos hx (j := j) (by omega)).le
  have : 0 ≤ cdist x j * k j * (dxa x T j * dxa x T j) :=
    mul_nonneg (mul_nonneg hc (hk j)) (mul_self_nonneg _)
  linarith [this]

/-- Dissipation on a periodic axis: with interior fluxes `-k · dxa T`, the seam flux
`-k_seam · (T 0 - T n) / pdist`, `k_seam ≥ 0`, and the same flux on both seam copies, the
heat energy never increases. -/
theorem periodic_dissipates (hx : StrictNodes x (n + 1)) (T k : ℕ → K) (hk : ∀ j, 0 ≤ k j)
    (q : ℕ → K) (hseam : q (n + 1) = q 0)
    (hq : ∀ j < n + 1, q (j + 1) = -k j * dxaw x T (n + 1) j) :
    0 ≤ ∑ i ∈ Finset.range (n + 1), width x i * dxi x q i * T i := by
  rw [periodic_summation_by_parts hx q T hseam, ← Finset.sum_neg_distrib]
  refine Finset.sum_nonneg fun j hj => ?_
  have hj' : j < n + 1 := Finset.mem_range.mp hj
  rw [hq j hj']
  have hc := (pdist_pos hx hj').le
  have : 0 ≤ pdist x (n + 1) j * k j * (dxaw x T (n + 1) j * dxaw x T (n + 1) j) :=
    mul_nonneg (mul_nonneg hc (hk j)) (mul_self_nonneg _)
  linarith [this]

end JustRelax.Conduction
