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

`solve_DYREL!` stops when `max(errV, min(errPt, RP·dt)) < ϵ` with `errPt = RP·lx/V`
(`src/DYREL/solver.jl:273`). The `RP·dt` branch admits a residual `ϵ/(2dt)` on every grid and
for every velocity scale `V`, so it admits the grid-independent pressure error
`η κ ϵ / (2 β² dt)`. The `errPt` branch alone bounds the error by `η κ ϵ V / (β² lx)`.
-/
namespace JustRelax.DyrelStop

/-- Pressure error of a state whose momentum row is exact and whose continuity residual is `r`. -/
theorem pressure_error {η κ β h δv δp r : ℝ} (hβ : β ≠ 0) (hh : h ≠ 0)
    (hmom : η * κ / h ^ 2 * δv + β / h * δp = 0) (hcont : r = -(β / h * δv)) :
    δp = η * κ * r / β ^ 2 := by
  subst hcont
  field_simp at hmom ⊢
  linear_combination hmom

/-- The stopping test of `solve_DYREL!` (momentum error taken as zero). -/
def accepts (ϵ lx V dt r : ℝ) : Prop := min (|r| * lx / V) (|r| * dt) < ϵ

/-- The `RP·dt` branch accepts `r = ϵ/(2dt)` whatever the grid and velocity scale, and that state
carries the pressure error `η κ ϵ / (2 β² dt)`, which does not depend on `h`. -/
theorem dt_branch_admits {η κ β h ϵ lx V dt : ℝ} (hβ : β ≠ 0) (hh : h ≠ 0) (hϵ : 0 < ϵ)
    (hdt : 0 < dt) :
    accepts ϵ lx V dt (ϵ / (2 * dt)) ∧
      η * κ / h ^ 2 * (-(h / β) * (ϵ / (2 * dt))) + β / h * (η * κ * ϵ / (2 * β ^ 2 * dt)) = 0 ∧
      ϵ / (2 * dt) = -(β / h * (-(h / β) * (ϵ / (2 * dt)))) := by
  have hr : 0 < ϵ / (2 * dt) := by positivity
  refine ⟨?_, ?_, ?_⟩
  · refine lt_of_le_of_lt (min_le_right _ _) ?_
    rw [abs_of_pos hr, div_mul_eq_mul_div, div_lt_iff₀ (by positivity)]
    nlinarith
  · field_simp; ring
  · rw [neg_mul, mul_neg, neg_neg, ← mul_assoc, div_mul_div_comm, mul_comm β h,
      div_self (mul_ne_zero hh hβ), one_mul]

/-- Without the `RP·dt` branch, the accepted pressure error is below `η κ ϵ V / (β² lx)`. -/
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
