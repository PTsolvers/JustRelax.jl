module

public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.Calculus.FDeriv.Add
public import Mathlib.Analysis.Calculus.FDeriv.Prod
public import Mathlib.Data.Matrix.Mul
public import Mathlib.Tactic.LinearCombination

@[expose] public section

/-!
The three identities behind the DYREL adjoint (`src/DYREL/adjoint/`), in exact arithmetic.

* `gradient`: with the state `A u = f` and the adjoint `Aᵀ λ = g`, the change of `J = g·u`
  under a perturbation `(δA, δf)` is `λ·(δf - δA u')` with the perturbed state `u'`. To first
  order this is the material gradient `λᵀ (∂f/∂p - ∂A/∂p u)` that `sensitivities_adjoint.jl`
  pulls back once `λ` has converged. The identity is exact, so no Taylor remainder is hidden.
* `implicit_step`: `cap_return_mapping` (`src/rheology/CapReturnMapping.jl`) takes the root
  `x₀` of the residual from an inactive Newton solve and returns `x₀ - J⁻¹ (r(x₀, θ) - r₀)`
  with `x₀`, `J⁻¹ = (∂ₓr)⁻¹` and `r₀ = r(x₀, θ₀)` held constant. Differentiating that one
  step in `θ` gives the derivative of the root `x(θ)`, whatever the Newton iterations did.
* `relaxed_fixed_point`, `frozen_relaxed_step`: the relaxed plastic-multiplier update
  `λ ← (1 - ω) λ + ω G(θ)` has the fixed point `λ = G(θ)` for every `ω ≠ 0`, so its
  derivative is `G'`. Differentiating one update with the old `λ` held constant, as the stress
  pullback does, gives `ω G'` instead. The adjoint therefore differentiates with `ω = 1`
  (`λ_relaxation => nothing` in `Enzyme_kernels.jl` with `λ_relaxation = 1`).
-/
namespace JustRelax.Adjoint

open Matrix

section Gradient

variable {K n : Type*} [Field K] [Fintype n]

/-- Discrete adjoint identity: if `A u = f`, `(A + δA) u' = f + δf` and `Aᵀ ψ = g`, then
`g·(u' - u) = ψ·(δf - δA u')`. -/
theorem gradient (A δA : Matrix n n K) (u u' f δf g ψ : n → K) (hu : A *ᵥ u = f)
    (hu' : (A + δA) *ᵥ u' = f + δf) (hψ : Aᵀ *ᵥ ψ = g) :
    g ⬝ᵥ (u' - u) = ψ ⬝ᵥ (δf - δA *ᵥ u') := by
  have hA : A *ᵥ (u' - u) = δf - δA *ᵥ u' := by
    rw [add_mulVec] at hu'
    rw [mulVec_sub, hu]
    linear_combination hu'
  rw [← hψ, ← hA, mulVec_transpose, dotProduct_mulVec]

end Gradient

section Implicit

variable {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [NormedAddCommGroup F]
  [NormedSpace ℝ F]

/-- One differentiated Newton step from a frozen root is the implicit derivative. Let `x θ` be a
root of `r (x θ) θ = 0` near `θ₀` with derivative `x'`, and let `r` have the derivative
`(Jx, Jθ)` at `(x θ₀, θ₀)` with `Jx` invertible. Then the step
`θ ↦ x₀ - Jx⁻¹ (r x₀ θ - r₀)` with `x₀ = x θ₀` and `r₀ = r x₀ θ₀` held fixed has derivative
`x'` at `θ₀`. -/
theorem implicit_step (r : E → F → E) (x : F → E) {θ₀ : F} (Jx : E ≃L[ℝ] E) (Jθ : F →L[ℝ] E)
    {x' : F →L[ℝ] E}
    (hr : HasFDerivAt (fun q : E × F => r q.1 q.2) ((Jx : E →L[ℝ] E).coprod Jθ) (x θ₀, θ₀))
    (hx : HasFDerivAt x x' θ₀) (hroot : ∀ᶠ θ in nhds θ₀, r (x θ) θ = 0) :
    HasFDerivAt (fun θ => x θ₀ - Jx.symm (r (x θ₀) θ - r (x θ₀) θ₀)) x' θ₀ := by
  -- derivative of the root identity: Jx ∘ x' + Jθ = 0, so x' = -Jx⁻¹ ∘ Jθ
  have hcomp := HasFDerivAt.comp (f := fun θ => (x θ, θ)) θ₀ hr (hx.prodMk (hasFDerivAt_id θ₀))
  have hzero : HasFDerivAt (fun θ => r (x θ) θ) (0 : F →L[ℝ] E) θ₀ :=
    (hasFDerivAt_const (0 : E) θ₀).congr_of_eventuallyEq hroot
  have hid := hcomp.unique hzero
  have hx' : ∀ v, x' v = -Jx.symm (Jθ v) := fun v => by
    have hv := congrArg (fun L : F →L[ℝ] E => L v) hid
    simp at hv
    rw [← map_neg, ← (eq_neg_iff_add_eq_zero.mpr hv), ContinuousLinearEquiv.symm_apply_apply]
  -- derivative of the step: -Jx⁻¹ ∘ Jθ
  have hθ := HasFDerivAt.comp (f := fun θ => (x θ₀, θ)) θ₀ hr
    ((hasFDerivAt_const (x θ₀) θ₀).prodMk (hasFDerivAt_id θ₀))
  refine (((Jx.symm : E →L[ℝ] E).hasFDerivAt.comp θ₀ (hθ.sub_const (r (x θ₀) θ₀))).const_sub
    (x θ₀)).congr_fderiv ?_
  ext v
  simp [hx']

end Implicit

section Relaxation

/-- The fixed point `m θ = (1 - ω) m θ + ω G θ` of the relaxed update has derivative `G'` for
every `ω ≠ 0`. -/
theorem relaxed_fixed_point {G m : ℝ → ℝ} {θ₀ ω G' m' : ℝ} (hω : ω ≠ 0)
    (hfix : ∀ θ, m θ = (1 - ω) * m θ + ω * G θ) (hG : HasDerivAt G G' θ₀)
    (hm : HasDerivAt m m' θ₀) : m' = G' := by
  have hmG : m = G := funext fun θ => by
    have := hfix θ
    have : ω * (m θ - G θ) = 0 := by linear_combination this
    linarith [(mul_eq_zero.mp this).resolve_left hω]
  subst hmG
  exact hm.unique hG

/-- One relaxed update with the old multiplier `mold` held constant has derivative `ω G'`. -/
theorem frozen_relaxed_step {G : ℝ → ℝ} {θ₀ G' : ℝ} (ω mold : ℝ) (hG : HasDerivAt G G' θ₀) :
    HasDerivAt (fun θ => (1 - ω) * mold + ω * G θ) (ω * G') θ₀ :=
  (hG.const_mul ω).const_add _

end Relaxation

end JustRelax.Adjoint
