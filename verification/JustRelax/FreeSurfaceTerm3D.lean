module

public import JustRelax.Box3D

@[expose] public section

/-!
The horizontal free-surface term in 3D, `fssa_residual` in the `Vz` row:
`θΔt (Vx ∂x(ρg) + Vy ∂y(ρg))`, each product averaged over the four faces next to the z-face. The `Vx`
and `Vy` rows have no matching terms, so `S A` is not symmetric.

* `advection_eigenvalue`: no bound on the eigenvalues of `D⁻¹A` holds for all density jumps, as in 2D.
-/
namespace JustRelax.Box3D

open JustRelax.Grid JustRelax.Operator

/-- Horizontal part of `fssa_residual` in the `Vz` row at cells `i`, `j` and node `q + 1`, with
`θdt = θΔt` and the bounded-wall gradients of `_fssa_face_gradient`. `ρ` is `ρg`, times the rock
fraction in the variational solver. The row of the operator is `rowZ - advection`. -/
noncomputable def advection (x y : ℕ → ℝ) (N M : ℕ) (θdt : ℝ) (ρ u v : ℕ → ℕ → ℕ → ℝ)
    (i j q : ℕ) : ℝ :=
  let gx := fun k l => gradX x N (fun i l => ρ i j l) k l
  let gy := fun m l => gradX y M (fun j l => ρ i j l) m l
  θdt * ((u i j q * gx i q + u i j (q + 1) * gx i (q + 1) +
      u (i + 1) j q * gx (i + 1) q + u (i + 1) j (q + 1) * gx (i + 1) (q + 1) +
    (v i j q * gy j q + v i j (q + 1) * gy j (q + 1) +
      v i (j + 1) q * gy (j + 1) q + v i (j + 1) (q + 1) * gy (j + 1) (q + 1))) / 4)

/-- `2 × 1 × 2` unit cells, one of them six times as viscous. -/
def stiffBox : Coeffs where
  e i _ l := if i = 0 ∧ l = 0 then 6 else 1
  g _ _ _ := 0
  hxy _ _ _ := 1
  hxz _ _ _ := 1
  hyz _ _ _ := 1
  f _ _ _ := 0

/-- **No bound holds with the horizontal free-surface term in 3D.** On `2 × 1 × 2` unit cells with
free-slip walls and one stiffer cell, let `ρg` be `0` in the west cells and `J` in the east cells. Its
vertical gradient is zero. Every real number `μ`, negative or arbitrarily large, is an eigenvalue of
`D⁻¹A` for some `J`. -/
theorem advection_eigenvalue (μ : ℝ) : ∃ (J : ℝ) (u v w : ℕ → ℕ → ℕ → ℝ),
    Closed 1 0 1 u v w ∧ u 1 0 0 + u 1 0 1 ≠ 0 ∧
    (∀ l < 2, rowX unit unit unit 1 0 1 (fun _ _ => 1) (fun _ _ => 1) stiffBox u v w 0 0 l =
      μ * (diagX unit unit unit 0 1 stiffBox 0 0 l * u 1 0 l)) ∧
    ∀ i < 2, rowZ unit unit unit 1 0 1 (fun _ _ => 1) (fun _ _ => 1) stiffBox u v w i 0 0 -
        advection unit unit 1 0 1 (fun i _ _ => if i = 0 then 0 else J) u v i 0 0 =
      μ * (diagZ unit unit unit 1 0 stiffBox i 0 0 * w i 0 1) := by
  set p := 1100 * μ ^ 2 - 1390 * μ + 420 with hp
  set q := -200 * μ ^ 2 + 190 * μ - 15 with hq
  set r := -4000 * μ ^ 3 + 8100 * μ ^ 2 - 5390 * μ + 1164 with hr
  set s := -8000 * μ ^ 3 + 17400 * μ ^ 2 - 11950 * μ + 2589 with hs
  have hpq : p + q ≠ 0 := by
    have : 0 < p + q := by rw [hp, hq]; nlinarith [sq_nonneg (3 * μ - 2)]
    exact this.ne'
  refine ⟨4 * (31 / 3 * r - q / 3 - 3 * p - s - μ * (40 / 3) * r) / (p + q),
    fun k _ l => if k = 1 then (if l = 0 then p else q) else 0, fun _ _ _ => 0,
    fun i _ n => if n = 1 then (if i = 0 then r else s) else 0,
    ⟨by simp, by simp, by simp, by simp, by simp, by simp⟩, by simpa using hpq, ?_, ?_⟩
  · intro l hl
    interval_cases l
    all_goals
      simp [rowX, σ, dvg, τxy, τxz, dt, dxa, dxi, diagX, velDist_unit, width_unit, cdist_unit, stiffBox]
      rw [hp, hq, hr, hs]; ring
  · have hJ := div_mul_cancel₀ (4 * (31 / 3 * r - q / 3 - 3 * p - s - μ * (40 / 3) * r)) hpq
    set J := 4 * (31 / 3 * r - q / 3 - 3 * p - s - μ * (40 / 3) * r) / (p + q)
    have hd : (31 / 3 * r - q / 3 - 3 * p - s - μ * (40 / 3) * r) -
        (11 / 3 * s + q / 3 - p / 3 - r - μ * (20 / 3) * s) = 0 := by
      rw [hp, hq, hr, hs]; ring
    intro i hi
    interval_cases i
    all_goals
      simp [rowZ, σ, dvg, τxz, τyz, dt, dxa, dxi, diagZ, velDist_unit, width_unit, cdist_unit,
        stiffBox, advection, gradX]
    · linear_combination (-1 / 4) * hJ
    · linear_combination (-1 / 4) * hJ - hd

end JustRelax.Box3D
