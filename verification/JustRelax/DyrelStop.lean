module

public import Mathlib.Algebra.Order.Field.Basic
public import Mathlib.Basic.Real.Basic
public import Mathlib.Tactic.Ring
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.LinearCombination
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Positivity

@[expose] public section

/-!
Pressure error admitted by the DYREL Powell-Hestenes stopping test, in exact arithmetic.

One cell of the staggered Stokes system with spacing `h`: the viscous operator is `a = η κ / h²`
and the pressure gradient (and, transposed, the divergence) is `b = β / h`. If the momentum row
holds exactly for both the numerical and the incompressible state, their difference
`(δv, δp)` satisfies `a δv + b δp = 0`, and the continuity residual of the numerical state is
`r = -∇·V = -b δv` (`_compute_RP!` with `ηb = ∞`, `src/DYREL/pressure_kernels.jl`).
Then `δp = η κ r / β²`: the pressure error is the residual times the viscosity, with no power
of `h`.

`solve_DYREL!` stops when every dimensionless error is below `ϵ`, among them the continuity error
`errPt = RP·lx/V` (`err` in `_solve_DYREL!`, `src/DYREL/solver.jl`). Its continuity part bounds the
pressure error by `η κ ϵ V / (β² lx)`.
-/
namespace JustRelax.DyrelStop

/-- Pressure error of a state whose momentum row is exact and whose continuity residual is `r`. -/
theorem pressure_error {η κ β h δv δp r : ℝ} (hβ : β ≠ 0) (hh : h ≠ 0)
    (hmom : η * κ / h ^ 2 * δv + β / h * δp = 0) (hcont : r = -(β / h * δv)) :
    δp = η * κ * r / β ^ 2 := by
  subst hcont
  field_simp at hmom ⊢
  linear_combination hmom

/-- A state whose continuity error is below `ϵ` has a pressure error below `η κ ϵ V / (β² lx)`. -/
theorem errPt_bound {η κ β h δv δp r ϵ lx V : ℝ} (hβ : β ≠ 0) (hh : h ≠ 0) (hηκ : 0 < η * κ)
    (hlx : 0 < lx) (hV : 0 < V) (hmom : η * κ / h ^ 2 * δv + β / h * δp = 0)
    (hcont : r = -(β / h * δv)) (hacc : |r| * lx / V < ϵ) :
    |δp| < η * κ * ϵ * V / (β ^ 2 * lx) := by
  rw [pressure_error hβ hh hmom hcont, abs_div, abs_mul, abs_of_pos hηκ,
    abs_of_pos (by positivity : (0 : ℝ) < β ^ 2)]
  have hr : |r| < ϵ * V / lx := by rwa [div_lt_iff₀ hV, ← lt_div_iff₀ hlx] at hacc
  rw [div_lt_div_iff₀ (by positivity) (by positivity)]
  have hr' : |r| * lx < ϵ * V := by rwa [lt_div_iff₀ hlx] at hr
  have hb : (0 : ℝ) < β ^ 2 := by positivity
  have := mul_lt_mul_of_pos_left hr' (mul_pos hηκ hb)
  linarith

end JustRelax.DyrelStop
