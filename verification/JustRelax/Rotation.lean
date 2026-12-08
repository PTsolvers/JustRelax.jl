module

public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.LinearAlgebra.Matrix.Trace
public import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
public import Mathlib.Data.Matrix.Mul
public import Mathlib.Tactic.FinCases
public import Mathlib.Tactic.LinearCombination
public import Mathlib.Tactic.Ring

@[expose] public section

/-!
Rotation of the elastic stress history, in exact arithmetic.

`rotate_stress_particles!` (`src/stress_rotation/stress_rotation_particles.jl`) calls GeoParams
0.10 `rotate_elastic_stress2D(ω, τ, dt)` with the particle vorticity
`ω = (∂x Vy - ∂y Vx) / 2` of `compute_vorticity!`, and `rotate_elastic_stress3D(2ω, τ, dt)` with
the three half components. In 2D GeoParams rotates by `θ = ω dt` with `tensor_rotation`; in 3D it
builds the Euler–Rodrigues matrix `rodrigues_euler(θ, n)` for the unit axis `n = ωᵢ / ‖ωᵢ‖` and
`θ = dt ‖ωᵢ‖ / 2`, and returns `R τ Rᵀ`. Voigt order is `(xx, yy, xy)` in 2D and
`(xx, yy, zz, yz, xz, xy)` in 3D.
-/
namespace JustRelax.Rotation

open Matrix Real

/-! ## 2D -/

/-- GeoParams `tensor_rotation(τ, s, c)`. -/
def rot2 (c s xx yy xy : ℝ) : ℝ × ℝ × ℝ :=
  (c ^ 2 * xx + s ^ 2 * yy - 2 * c * s * xy,
    s ^ 2 * xx + c ^ 2 * yy + 2 * c * s * xy,
    (c ^ 2 - s ^ 2) * xy + c * s * (xx - yy))

def sym2 (xx yy xy : ℝ) : Matrix (Fin 2) (Fin 2) ℝ := !![xx, xy; xy, yy]

def R2 (c s : ℝ) : Matrix (Fin 2) (Fin 2) ℝ := !![c, -s; s, c]

/-- `tensor_rotation` is the conjugation `R τ Rᵀ` by the counterclockwise rotation `R`. -/
theorem rot2_eq_conj (c s xx yy xy : ℝ) :
    let r := rot2 c s xx yy xy
    R2 c s * sym2 xx yy xy * (R2 c s)ᵀ = sym2 r.1 r.2.1 r.2.2 := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [R2, sym2, rot2, Matrix.mul_apply, Fin.sum_univ_two] <;> ring

/-- With `c² + s² = 1` the trace, determinant and `τxx² + τyy² + 2τxy²` are unchanged. -/
theorem rot2_invariants {c s : ℝ} (h : c ^ 2 + s ^ 2 = 1) (xx yy xy : ℝ) :
    let r := rot2 c s xx yy xy
    r.1 + r.2.1 = xx + yy ∧
      r.1 * r.2.1 - r.2.2 ^ 2 = xx * yy - xy ^ 2 ∧
      r.1 ^ 2 + r.2.1 ^ 2 + 2 * r.2.2 ^ 2 = xx ^ 2 + yy ^ 2 + 2 * xy ^ 2 := by
  simp only [rot2]
  refine ⟨?_, ?_, ?_⟩
  · linear_combination (xx + yy) * h
  · linear_combination (xx * yy - xy ^ 2) * (c ^ 2 + s ^ 2 + 1) * h
  · linear_combination (xx ^ 2 + yy ^ 2 + 2 * xy ^ 2) * (c ^ 2 + s ^ 2 + 1) * h

/-- At `dt = 0` the rotated stress changes at the Jaumann rate `W τ - τ W`, with the spin
`W = [[0, -ω], [ω, 0]]` of the velocity gradient when `ω = (∂x Vy - ∂y Vx) / 2`. -/
theorem rot2_jaumann (ω xx yy xy : ℝ) :
    let W : Matrix (Fin 2) (Fin 2) ℝ := !![0, -ω; ω, 0]
    let J := W * sym2 xx yy xy - sym2 xx yy xy * W
    HasDerivAt (fun t => (rot2 (cos (ω * t)) (sin (ω * t)) xx yy xy).1) (J 0 0) 0 ∧
      HasDerivAt (fun t => (rot2 (cos (ω * t)) (sin (ω * t)) xx yy xy).2.1) (J 1 1) 0 ∧
      HasDerivAt (fun t => (rot2 (cos (ω * t)) (sin (ω * t)) xx yy xy).2.2) (J 0 1) 0 := by
  have hθ : HasDerivAt (fun t : ℝ => ω * t) ω 0 := by
    simpa using (hasDerivAt_id (0 : ℝ)).const_mul ω
  have hc : HasDerivAt (fun t => cos (ω * t)) 0 0 := by
    simpa using hθ.cos
  have hs : HasDerivAt (fun t => sin (ω * t)) ω 0 := by
    simpa using hθ.sin
  simp only [rot2]
  refine ⟨?_, ?_, ?_⟩
  · convert (((hc.pow 2).mul_const xx).add ((hs.pow 2).mul_const yy)).sub
      (((hc.const_mul 2).mul hs).mul_const xy) using 1
    simp [sym2]
    ring
  · convert (((hs.pow 2).mul_const xx).add ((hc.pow 2).mul_const yy)).add
      (((hc.const_mul 2).mul hs).mul_const xy) using 1
    simp [sym2]
    ring
  · convert (((hc.pow 2).sub (hs.pow 2)).mul_const xy).add
      ((hc.mul hs).mul_const (xx - yy)) using 1
    simp [sym2]
    ring

/-! ## 3D -/

/-- GeoParams `rodrigues_euler(θ, n)` with `c = cos θ`, `s = sin θ`. -/
def rodrigues (c s n1 n2 n3 : ℝ) : Matrix (Fin 3) (Fin 3) ℝ :=
  !![c, -s * n3, s * n2; s * n3, c, -s * n1; -s * n2, s * n1, c] +
    (1 - c) • !![n1 * n1, n1 * n2, n1 * n3; n2 * n1, n2 * n2, n2 * n3; n3 * n1, n3 * n2, n3 * n3]

/-- For a unit axis the Euler–Rodrigues matrix is orthogonal. -/
theorem rodrigues_orthogonal {c s n1 n2 n3 : ℝ} (h : c ^ 2 + s ^ 2 = 1)
    (hn : n1 ^ 2 + n2 ^ 2 + n3 ^ 2 = 1) :
    (rodrigues c s n1 n2 n3)ᵀ * rodrigues c s n1 n2 n3 = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [rodrigues, Matrix.mul_apply, Fin.sum_univ_three] <;>
    grind

/-- Conjugation by an orthogonal matrix keeps the trace and `tr (τ²)`, hence the second
invariant of the deviatoric part, and the determinant. -/
theorem conj_invariants {n : Type*} [Fintype n] [DecidableEq n] {R : Matrix n n ℝ}
    (hR : Rᵀ * R = 1) (T : Matrix n n ℝ) :
    trace (R * T * Rᵀ) = trace T ∧
      trace (R * T * Rᵀ * (R * T * Rᵀ)) = trace (T * T) ∧
      det (R * T * Rᵀ) = det T := by
  have hR' : R * Rᵀ = 1 := mul_eq_one_comm.mp hR
  have hd : det R * det R = 1 := by
    have := congrArg det hR
    rwa [det_mul, det_transpose, det_one] at this
  refine ⟨?_, ?_, ?_⟩
  · rw [trace_mul_comm, ← Matrix.mul_assoc, hR, Matrix.one_mul]
  · have : R * T * Rᵀ * (R * T * Rᵀ) = R * (T * T) * Rᵀ := by
      simp only [Matrix.mul_assoc]; rw [← Matrix.mul_assoc Rᵀ R, hR, Matrix.one_mul]
    rw [this, trace_mul_comm, ← Matrix.mul_assoc, hR, Matrix.one_mul]
  · rw [det_mul, det_mul, det_transpose]
    linear_combination det T * hd

def sym3 (xx yy zz yz xz xy : ℝ) : Matrix (Fin 3) (Fin 3) ℝ :=
  !![xx, xy, xz; xy, yy, yz; xz, yz, zz]

/-- About the `z` axis the 3D rotation acts on `(xx, yy, xy)` as the 2D rotation with the same
`c`, `s`, and leaves `zz` unchanged. -/
theorem rot3_z_reduces (c s xx yy zz yz xz xy : ℝ) :
    let M := rodrigues c s 0 0 1 * sym3 xx yy zz yz xz xy * (rodrigues c s 0 0 1)ᵀ
    let r := rot2 c s xx yy xy
    M 0 0 = r.1 ∧ M 1 1 = r.2.1 ∧ M 0 1 = r.2.2 ∧ M 2 2 = zz := by
  simp [rodrigues, sym3, rot2, Matrix.mul_apply, Fin.sum_univ_three]
  refine ⟨?_, ?_, ?_⟩ <;> ring

/-- The 3D call passes `ωz = 2ω`; with `‖ωᵢ‖ = √(ωz²)`, `θ = dt ‖ωᵢ‖ / 2` and `n₃ = ωz / ‖ωᵢ‖`,
the Rodrigues coefficients `cos θ` and `sin θ · n₃` are those of the 2D rotation by `ω dt`. -/
theorem rot3_angle_matches_2D {ω dt : ℝ} (hω : ω ≠ 0) :
    let m := √((2 * ω) ^ 2)
    let θ := dt * m / 2
    cos θ = cos (ω * dt) ∧ sin θ * (2 * ω / m) = sin (ω * dt) := by
  intro m θ
  have hm : m = 2 * |ω| := by
    simp only [m]; rw [sqrt_sq_eq_abs, abs_mul, abs_two]
  have ha : |ω| ≠ 0 := abs_ne_zero.mpr hω
  rcases abs_choice ω with h | h
  · have : θ = ω * dt := by simp only [θ]; rw [hm, h]; ring
    rw [this, hm, h]
    refine ⟨rfl, ?_⟩
    field_simp
  · have : θ = -(ω * dt) := by simp only [θ]; rw [hm, h]; ring
    rw [this, hm, h, cos_neg, sin_neg]
    have : -ω ≠ 0 := neg_ne_zero.mpr hω
    refine ⟨rfl, ?_⟩
    field_simp

end JustRelax.Rotation
