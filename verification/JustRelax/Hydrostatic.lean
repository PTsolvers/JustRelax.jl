module

public import Mathlib.Algebra.Order.Field.Basic
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.LinearCombination
public import Mathlib.Tactic.Ring

@[expose] public section

/-!
Hydrostatic balance of the variational Stokes momentum rows at a flat free surface, in exact
arithmetic.

One column of cells of height `h`; cell `c` holds the surface at height `f h` above its base
(`0 < f ≤ 1`), cells below are full rock, cells above are air. `g` is the rock weight `ρ g`.
Cell `c - 1` (the deep cell) has its center `h/2 + f h` below the surface, so its exact pressure
is `pExact = g h (f + 1/2)`. Below `c - 1` every row is the uniform difference `Δp = g h` of a
full column, which carries this exact value down unchanged.

The `Vy` row at the face between cells `k` and `k + 1` of
`compute_V!` (`src/variational_stokes/VelocityKernels.jl`) at rest reads

  `ϕ_{k+1} p_{k+1} - ϕ_k p_k = -h · w_k`,

the masked pressure difference `variational_pressure_gradient` against the body-force weight
`w_k`. Production uses the face weight `_face_body_force` (`ϕ.Vy` times the fraction-weighted
density); the cell average `(ϕ_k ρg_k + ϕ_{k+1} ρg_{k+1}) / 2` is the alternative compared here.
The face fraction `ϕ.Vy` is the rock fraction of the face's control volume, from center `k` to
center `k + 1`. A face is active when its fraction is positive (`variational_active`), and a
pressure is solved only when its cell and all its faces are active (`isvalid_c`); otherwise it
is pinned to zero. The face above `c` has fraction `f - 1/2`, so `c` is pinned for `f ≤ 1/2`.
-/
namespace JustRelax.Hydrostatic

variable {K : Type*} [Field K] [CharZero K]

/-- Exact pressure at the center of the deep cell `c - 1`. -/
def pExact (g h f : K) : K := g * h * (f + 1 / 2)

/-- Production weights, `f > 1/2`: both rows at the cut cell are active. The deep pressure is
exact. -/
theorem cell_weights_active (g h f pc pd : K)
    (hup : 0 - f * pc = -h * ((f * g + 0) / 2))
    (hdown : f * pc - 1 * pd = -h * ((1 * g + f * g) / 2)) :
    pd = pExact g h f := by
  unfold pExact
  linear_combination -hdown - hup

/-- Production weights, `f ≤ 1/2`: the cut-cell pressure is pinned to zero and only the lower row
remains. The deep pressure is short by `g h f / 2`, half the rock in the cut cell. -/
theorem cell_weights_pinned (g h f pd : K)
    (hdown : f * 0 - 1 * pd = -h * ((1 * g + f * g) / 2)) :
    pExact g h f - pd = g * h * f / 2 := by
  unfold pExact
  linear_combination hdown

/-- Production weights with the mixture density `ρg_k = ϕ_k g` (`compute_ρg!` without
`air_phase`), `f > 1/2`: the rock fraction enters twice and the deep pressure is short by
`g h f (1 - f)`. -/
theorem mixture_density_active (g h f pc pd : K)
    (hup : 0 - f * pc = -h * ((f * (f * g) + 0) / 2))
    (hdown : f * pc - 1 * pd = -h * ((1 * g + f * (f * g)) / 2)) :
    pExact g h f - pd = g * h * f * (1 - f) := by
  unfold pExact
  linear_combination hdown + hup

/-- Face-fraction weights `w = ϕ.Vy · g`, `f > 1/2`: the face below `c` is full, the face above
holds `f - 1/2`. The deep pressure is exact. -/
theorem face_weights_active (g h f pc pd : K)
    (hup : 0 - f * pc = -h * ((f - 1 / 2) * g))
    (hdown : f * pc - 1 * pd = -h * (1 * g)) :
    pd = pExact g h f := by
  unfold pExact
  linear_combination -hdown - hup

/-- Face-fraction weights, `f ≤ 1/2`: `c` is pinned, and the face below `c` holds `1/2 + f`.
The deep pressure is exact. -/
theorem face_weights_pinned (g h f pd : K)
    (hdown : f * 0 - 1 * pd = -h * ((1 / 2 + f) * g)) :
    pd = pExact g h f := by
  unfold pExact
  linear_combination -hdown

end JustRelax.Hydrostatic
