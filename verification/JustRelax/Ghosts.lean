module

public import Mathlib.Algebra.Order.Field.Basic
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.LinearCombination
public import Mathlib.Tactic.Ring

@[expose] public section

/-!
Velocity ghost nodes at a wall and the plane-strain deviatoric strain rate, in exact
arithmetic.

A wall at `xw` has the first interior velocity node `x1` on one side and the ghost node `xg` on
the other. `ghost_centers` (`src/grid/Grid.jl`) places a non-periodic ghost at the mirror image
`xg = 2 xw - x1`, whatever the spacing; the no-slip and free-slip kernels
(`src/boundaryconditions/no_slip.jl`, `free_slip.jl`) set the ghost value to `-v1` and `v1`.
-/
namespace JustRelax.Ghosts

variable {K : Type*} [Field K] [CharZero K]

/-- Value at `x` of the line through `(x0, v0)` and `(x1, v1)`. -/
def lerp (x0 v0 x1 v1 x : K) : K := v0 + (v1 - v0) * (x - x0) / (x1 - x0)

/-- No slip: with the ghost mirrored across the wall and set to `-v1`, the linear profile
between ghost and first node vanishes at the wall. -/
theorem no_slip_wall_value (xw x1 v1 : K) (h : x1 ≠ xw) :
    lerp (2 * xw - x1) (-v1) x1 v1 xw = 0 := by
  have h1 : x1 - xw ≠ 0 := sub_ne_zero.mpr h
  have h2 : x1 - (2 * xw - x1) = 2 * (x1 - xw) := by ring
  unfold lerp
  rw [h2]
  field_simp
  ring

/-- No slip: the ghost difference is the wall-normal derivative of the linear profile that
vanishes at the wall and passes through the first node, i.e. the wall shear rate is exact for
such a profile on any spacing. -/
theorem no_slip_wall_gradient (xw x1 v1 : K) (h : x1 ≠ xw) :
    (v1 - -v1) / (x1 - (2 * xw - x1)) = v1 / (x1 - xw) := by
  have h1 : x1 - xw ≠ 0 := sub_ne_zero.mpr h
  have h2 : x1 - (2 * xw - x1) = 2 * (x1 - xw) := by ring
  rw [h2]
  field_simp
  ring

omit [CharZero K] in
/-- Free slip: a ghost equal to `v1` gives zero wall-normal derivative, hence zero tangential
shear stress from that term. -/
theorem free_slip_wall_gradient (xw x1 v1 : K) : (v1 - v1) / (x1 - (2 * xw - x1)) = 0 := by
  simp

omit [CharZero K] in
/-- A ghost at any other position than the mirror image leaves a nonzero no-slip wall value:
the mirror placement is necessary. -/
theorem no_slip_needs_mirror (xw x1 xg v1 : K) (h1 : x1 ≠ xg) (hv : v1 ≠ 0)
    (hw : lerp xg (-v1) x1 v1 xw = 0) : xg = 2 * xw - x1 := by
  have hd : x1 - xg ≠ 0 := sub_ne_zero.mpr h1
  unfold lerp at hw
  field_simp at hw
  have : v1 * (2 * (xw - xg) - (x1 - xg)) = 0 := by linear_combination hw
  rcases mul_eq_zero.mp this with h | h
  · exact absurd h hv
  · linear_combination -h

/-- Plane strain: with `εxx = ∂xVx - ∇V/3`, `εyy = ∂yVy - ∇V/3` (`compute_strain_rate!`,
`src/stokes/VelocityKernels.jl`) and `∂zVz = 0`, the out-of-plane deviatoric component
`-∇V/3` equals `-(εxx + εyy)`, the value `second_invariant(xx, yy, xy)` (GeoParams)
reconstructs. -/
theorem plane_strain_zz (a b : K) :
    let d := a + b
    0 - d / 3 = -((a - d / 3) + (b - d / 3)) := by
  intro d
  ring

/-- `½ A:A` of a symmetric tensor whose only off-diagonal entry is `xy` is
`½ (xx² + yy² + zz²) + xy²`: the square of GeoParams' 2D `second_invariant`. -/
theorem second_invariant_sq (xx yy zz xy : K) :
    (xx ^ 2 + yy ^ 2 + zz ^ 2 + xy ^ 2 + xy ^ 2) / 2 = (xx ^ 2 + yy ^ 2 + zz ^ 2) / 2 + xy ^ 2 := by
  ring

end JustRelax.Ghosts
