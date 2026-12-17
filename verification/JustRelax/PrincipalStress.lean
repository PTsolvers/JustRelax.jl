module

public import Mathlib.Analysis.SpecialFunctions.Complex.Arg
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
public import Mathlib.Tactic.LinearCombination
public import Mathlib.Tactic.Ring

@[expose] public section

/-!
Principal stresses of a 2D symmetric stress tensor, as computed by `principal_stresses_eigen!`
(`src/stokes/PrincipalStresses.jl`), in exact arithmetic.

For `A = [[τ11, τ12], [τ12, τ22]]` the kernel sets `a = (τ11 + τ22) / 2`,
`b = √((τ11 - τ22)² / 4 + τ12²)`, `σ1 = a + b`, `σ2 = a - b`,
`θ = atan(2τ12, τ11 - τ22) / 2`, `e1 = (cos θ, sin θ)` and `e2 = (-sin θ, cos θ)`.
Julia's two-argument `atan(y, x)` is modeled by `Complex.arg (x + y i)`; they differ only on the
negative real axis with a negative-zero `y`, where `θ` shifts by `π` and `e1`, `e2` change sign.
-/
namespace JustRelax.PrincipalStress

open Real

/-- Half the deviatoric normal-stress difference. -/
noncomputable def b (t11 t22 t12 : ℝ) : ℝ := √((t11 - t22) ^ 2 / 4 + t12 ^ 2)

noncomputable def σ1 (t11 t22 t12 : ℝ) : ℝ := (t11 + t22) / 2 + b t11 t22 t12
noncomputable def σ2 (t11 t22 t12 : ℝ) : ℝ := (t11 + t22) / 2 - b t11 t22 t12

/-- Twice the principal angle, `atan(2τ12, τ11 - τ22)`. -/
noncomputable def twoθ (t11 t22 t12 : ℝ) : ℝ := Complex.arg ⟨t11 - t22, 2 * t12⟩

theorem b_sq (t11 t22 t12 : ℝ) : b t11 t22 t12 ^ 2 = (t11 - t22) ^ 2 / 4 + t12 ^ 2 :=
  sq_sqrt (by positivity)

theorem b_nonneg (t11 t22 t12 : ℝ) : 0 ≤ b t11 t22 t12 := sqrt_nonneg _

theorem order (t11 t22 t12 : ℝ) : σ2 t11 t22 t12 ≤ σ1 t11 t22 t12 := by
  unfold σ1 σ2; linarith [b_nonneg t11 t22 t12]

theorem trace (t11 t22 t12 : ℝ) : σ1 t11 t22 t12 + σ2 t11 t22 t12 = t11 + t22 := by
  unfold σ1 σ2; ring

theorem det (t11 t22 t12 : ℝ) : σ1 t11 t22 t12 * σ2 t11 t22 t12 = t11 * t22 - t12 ^ 2 := by
  unfold σ1 σ2; linear_combination (-1 : ℝ) * b_sq t11 t22 t12

/-- `σ1` and `σ2` are roots of the characteristic polynomial `det (A - σ I)`. -/
theorem charpoly (t11 t22 t12 : ℝ) :
    (t11 - σ1 t11 t22 t12) * (t22 - σ1 t11 t22 t12) - t12 ^ 2 = 0 ∧
      (t11 - σ2 t11 t22 t12) * (t22 - σ2 t11 t22 t12) - t12 ^ 2 = 0 := by
  unfold σ1 σ2
  constructor <;> linear_combination b_sq t11 t22 t12

/-- The kernel's angle satisfies `b cos 2θ = (τ11 - τ22) / 2` and `b sin 2θ = τ12`, including
the isotropic case `b = 0`. -/
theorem twoθ_spec (t11 t22 t12 : ℝ) :
    b t11 t22 t12 * cos (twoθ t11 t22 t12) = (t11 - t22) / 2 ∧
      b t11 t22 t12 * sin (twoθ t11 t22 t12) = t12 := by
  set z : ℂ := ⟨t11 - t22, 2 * t12⟩
  have hn : ‖z‖ = 2 * b t11 t22 t12 := by
    rw [Complex.norm_def, Complex.normSq_apply, b, ← sqrt_sq (by norm_num : (0 : ℝ) ≤ 2),
      ← sqrt_mul (by norm_num)]
    congr 1
    simp only [z]
    ring
  by_cases hz : z = 0
  · have h1 : t11 - t22 = 0 := congrArg Complex.re hz
    have h2 : 2 * t12 = 0 := congrArg Complex.im hz
    have hb : b t11 t22 t12 = 0 := by
      have := hn; rw [hz, norm_zero] at this; linarith
    rw [hb]; constructor <;> linarith
  · have hb : b t11 t22 t12 ≠ 0 := by
      intro hb; rw [hb, mul_zero, norm_eq_zero] at hn; exact hz hn
    unfold twoθ
    rw [Complex.cos_arg hz, Complex.sin_arg, hn]
    simp only [z]
    constructor <;> field_simp

/-- Any angle with `b cos 2θ = (τ11 - τ22) / 2` and `b sin 2θ = τ12` gives the eigenvectors. -/
theorem eigvecs_of_spec {t11 t22 t12 θ : ℝ}
    (hc : b t11 t22 t12 * cos (2 * θ) = (t11 - t22) / 2)
    (hs : b t11 t22 t12 * sin (2 * θ) = t12) :
    (t11 * cos θ + t12 * sin θ = σ1 t11 t22 t12 * cos θ ∧
        t12 * cos θ + t22 * sin θ = σ1 t11 t22 t12 * sin θ) ∧
      (t11 * -sin θ + t12 * cos θ = σ2 t11 t22 t12 * -sin θ ∧
        t12 * -sin θ + t22 * cos θ = σ2 t11 t22 t12 * cos θ) := by
  rw [cos_two_mul, sin_two_mul] at *
  have hp := sin_sq_add_cos_sq θ
  set c := cos θ
  set s := sin θ
  set bb := b t11 t22 t12
  unfold σ1 σ2
  refine ⟨⟨?_, ?_⟩, ?_, ?_⟩
  · linear_combination (-c) * hc + (-s) * hs + (2 * bb * c) * hp
  · linear_combination s * hc + (-c) * hs
  · linear_combination s * hc + (-c) * hs
  · linear_combination c * hc + s * hs + (-2 * bb * c) * hp

/-- `A e1 = σ1 e1` and `A e2 = σ2 e2` for the kernel's `θ = twoθ / 2`. -/
theorem eigvecs (t11 t22 t12 : ℝ) :
    let θ := twoθ t11 t22 t12 / 2
    (t11 * cos θ + t12 * sin θ = σ1 t11 t22 t12 * cos θ ∧
        t12 * cos θ + t22 * sin θ = σ1 t11 t22 t12 * sin θ) ∧
      (t11 * -sin θ + t12 * cos θ = σ2 t11 t22 t12 * -sin θ ∧
        t12 * -sin θ + t22 * cos θ = σ2 t11 t22 t12 * cos θ) := by
  intro θ
  have h2 : 2 * θ = twoθ t11 t22 t12 := by simp only [θ]; ring
  obtain ⟨hc, hs⟩ := twoθ_spec t11 t22 t12
  rw [← h2] at hc hs
  exact eigvecs_of_spec hc hs

end JustRelax.PrincipalStress
