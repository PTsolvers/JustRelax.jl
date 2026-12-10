module

public import JustRelax.Grid

@[expose] public section

/-!
The adiabatic heating term `α DP/Dt = α ((P - P0) / Δt + u·∇P)` of `adiabatic_heating!`
(`src/thermal_diffusion/DiffusionPT_kernels.jl`), in exact arithmetic, along one nonuniform axis.

Along each axis `advected_pressure` multiplies the mean of the cell's two face velocities by a
derivative of the cell-centered pressure: a three-point difference with the center spacings `hL`
and `hR` on either side, or a one-sided difference at a non-periodic boundary. The spacings are
`di.center`, which is `pdist` (`JustRelax.Grid`); its last entry spans the periodic seam. In 2D
and 3D each axis is this model with the transverse indices fixed, so a pressure that is
quadratic in every coordinate restricts to a quadratic along each axis.

Lean cell `i` is Julia cell `i + 1`; Julia's wrapped neighbors `iL = n` and `iR = 1` are Lean
`n - 1` and `0`.
-/
namespace JustRelax.Adiabatic

open JustRelax.Grid

variable {K : Type*} [Field K]

/-- The quadratic `a + b y + e y²`. -/
def quad (a b e y : K) : K := a + b * y + e * y ^ 2

/-- Its derivative `b + 2 e y`. -/
def dquad (b e y : K) : K := b + 2 * e * y

/-- Three-point derivative at a center whose neighbors lie `hL` to the left and `hR` to the
right: the return value of `advected_pressure` divided by `u`. -/
def d3 (hL hR PL Pc PR : K) : K :=
  (hL ^ 2 * (PR - Pc) + hR ^ 2 * (Pc - PL)) / (hL * hR * (hL + hR))

/-- `advected_pressure` divided by `u`, in cell `i` of an axis of `n` cells. -/
def grad (x : ℕ → K) (n : ℕ) (periodic : Bool) (P : ℕ → K) (i : ℕ) : K :=
  if periodic = false ∧ i = 0 then (P 1 - P 0) / pdist x n 0
  else if periodic = false ∧ i = n - 1 then (P (n - 1) - P (n - 2)) / pdist x n (n - 2)
  else
    let iL := if i = 0 then n - 1 else i - 1
    let iR := if i = n - 1 then 0 else i + 1
    d3 (pdist x n iL) (pdist x n i) (P iL) (P i) (P iR)

/-- Cell-center velocity: the mean of the faces `i` and `i + 1` of cell `i`. -/
def faceMean (u : ℕ → K) (i : ℕ) : K := (u i + u (i + 1)) / 2

/-- `adiabatic_heating` in cell `i`, with `idt = 1 / Δt`. -/
def heating (α idt : K) (x : ℕ → K) (n : ℕ) (periodic : Bool) (u P P0 : ℕ → K) (i : ℕ) : K :=
  ((P i - P0 i) * idt + faceMean u i * grad x n periodic P i) * α

section Ordered

variable [LinearOrder K] [IsStrictOrderedRing K] {x : ℕ → K} {n : ℕ}

/-- The face mean is exact for an affine velocity, on any cell. -/
theorem faceMean_affine (x : ℕ → K) (a b : K) (i : ℕ) :
    faceMean (fun k => a + b * x k) i = a + b * center x i := by
  unfold faceMean center
  ring

/-- The three-point difference differentiates a quadratic exactly at the middle point, for any
two positive spacings. -/
theorem d3_quadratic {cL c cR : K} (hL : cL < c) (hR : c < cR) (a b e : K) :
    d3 (c - cL) (cR - c) (quad a b e cL) (quad a b e c) (quad a b e cR) = dquad b e c := by
  have h1 : c - cL ≠ 0 := (sub_pos.mpr hL).ne'
  have h2 : cR - c ≠ 0 := (sub_pos.mpr hR).ne'
  have h3 : c - cL + (cR - c) ≠ 0 := by linarith [sub_pos.mpr hL, sub_pos.mpr hR]
  unfold d3 quad dquad
  field_simp
  ring

theorem center_lt (hx : StrictNodes x n) {j : ℕ} (hj : j + 1 < n) :
    center x j < center x (j + 1) :=
  sub_pos.mp (cdist_pos hx hj)

/-- Away from the boundary, on periodic and non-periodic axes alike, the gradient of a pressure
quadratic in the cell centers is exact on any nonuniform grid. -/
theorem grad_interior (hx : StrictNodes x n) (periodic : Bool) {P : ℕ → K} {a b e : K}
    (hP : ∀ k, P k = quad a b e (center x k)) {i : ℕ} (h0 : 0 < i) (hn : i + 1 < n) :
    grad x n periodic P i = dquad b e (center x i) := by
  obtain ⟨j, rfl⟩ : ∃ j, i = j + 1 := ⟨i - 1, by omega⟩
  have hne : j + 1 ≠ n - 1 := by omega
  have hL : pdist x n j = center x (j + 1) - center x j := ite_eq_left (by omega)
  have hR : pdist x n (j + 1) = center x (j + 1 + 1) - center x (j + 1) := ite_eq_left hn
  simp only [grad, hne, Nat.add_one_ne_zero, and_false, ite_false, Nat.add_sub_cancel, hL, hR,
    hP]
  exact d3_quadratic (center_lt hx (by omega)) (center_lt hx hn) a b e

/-- At the first cell of a periodic axis the left neighbor is the last cell, translated back by
the domain length `x n - x 0`. A pressure quadratic in these unwrapped centers is differentiated
exactly. -/
theorem grad_seam_first (hx : StrictNodes x n) (h3 : 3 ≤ n) {P : ℕ → K} {a b e : K}
    (hL : P (n - 1) = quad a b e (center x (n - 1) - (x n - x 0)))
    (h0 : P 0 = quad a b e (center x 0)) (h1 : P 1 = quad a b e (center x 1)) :
    grad x n true P 0 = dquad b e (center x 0) := by
  have hne : 0 ≠ n - 1 := by omega
  have hseam : pdist x n (n - 1) = center x 0 - (center x (n - 1) - (x n - x 0)) := by
    rw [pdist_seam x (by omega)]
    ring
  have hpos := pdist_pos hx (j := n - 1) (by omega)
  have hR : pdist x n 0 = center x 1 - center x 0 := ite_eq_left (by omega)
  simp only [grad, Bool.true_eq_false, false_and, ite_false, ite_true, hne, hseam, hR, hL, h0, h1]
  exact d3_quadratic (by linarith) (center_lt hx (j := 0) (by omega)) a b e

/-- At the last cell of a periodic axis the right neighbor is the first cell, translated forward
by the domain length. -/
theorem grad_seam_last (hx : StrictNodes x n) (h3 : 3 ≤ n) {P : ℕ → K} {a b e : K}
    (hL : P (n - 2) = quad a b e (center x (n - 2)))
    (hc : P (n - 1) = quad a b e (center x (n - 1)))
    (hR : P 0 = quad a b e (center x 0 + (x n - x 0))) :
    grad x n true P (n - 1) = dquad b e (center x (n - 1)) := by
  have hne : n - 1 ≠ 0 := by omega
  have hm : n - 1 - 1 = n - 2 := by omega
  have hl : pdist x n (n - 2) = center x (n - 1) - center x (n - 2) := by
    rw [pdist, ite_eq_left (by omega), cdist, show n - 2 + 1 = n - 1 by omega]
  have hseam : pdist x n (n - 1) = (center x 0 + (x n - x 0)) - center x (n - 1) :=
    pdist_seam x (by omega)
  have hpos := pdist_pos hx (j := n - 1) (by omega)
  have hlt := center_lt hx (j := n - 2) (by omega)
  rw [show n - 2 + 1 = n - 1 by omega] at hlt
  simp only [grad, Bool.true_eq_false, false_and, ite_false, ite_true, hne, hm, hl, hseam, hL, hc,
    hR]
  exact d3_quadratic hlt (by linarith) a b e

/-- At the boundary of a non-periodic axis the one-sided difference is exact for a pressure
affine in the cell centers. -/
theorem grad_wall (hx : StrictNodes x n) (h2 : 2 ≤ n) {P : ℕ → K} {a b : K}
    (hP : ∀ k, P k = a + b * center x k) :
    grad x n false P 0 = b ∧ grad x n false P (n - 1) = b := by
  have hne : n - 1 ≠ 0 := by omega
  have h0 : pdist x n 0 = center x 1 - center x 0 := ite_eq_left (by omega)
  have hl : pdist x n (n - 2) = center x (n - 1) - center x (n - 2) := by
    rw [pdist, ite_eq_left (by omega), cdist, show n - 2 + 1 = n - 1 by omega]
  have p0 := sub_pos.mpr (center_lt hx (j := 0) (by omega))
  have pl := sub_pos.mpr (center_lt hx (j := n - 2) (by omega))
  rw [show n - 2 + 1 = n - 1 by omega] at pl
  refine ⟨?_, ?_⟩
  · simp only [grad, and_self, ite_true, h0, hP]
    field_simp
    ring
  · simp only [grad, hne, and_false, ite_false, and_self, ite_true, hl, hP]
    field_simp
    ring

/-- Wherever the gradient is exact (`grad_interior`, `grad_seam_first`, `grad_seam_last`), the
heating term is exact for an affine velocity and a pressure that changes by `Δt · r` over the
step: it is `α (r + u ∂P/∂x)` at the cell center, which is `α DP/Dt` at the new time for a
pressure affine in time with rate `r`. -/
theorem heating_exact (α dt : K) (hdt : dt ≠ 0) (periodic : Bool) {P P0 : ℕ → K}
    {b e ua ub r : K} {i : ℕ}
    (hgrad : grad x n periodic P i = dquad b e (center x i)) (hP0 : P0 i = P i - dt * r) :
    heating α dt⁻¹ x n periodic (fun k => ua + ub * x k) P P0 i =
      α * (r + (ua + ub * center x i) * dquad b e (center x i)) := by
  rw [heating, faceMean_affine, hgrad, hP0]
  field_simp
  ring

end Ordered

end JustRelax.Adiabatic
