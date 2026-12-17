module

public import JustRelax.Grid
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.LinearCombination

@[expose] public section

/-!
Displacement form of the 2D variational Stokes iteration
(`solve_VariationalStokes_displacement!`, `src/variational_stokes/Stokes2D.jl`), in exact
arithmetic. The unknown is the displacement increment `U = dt V` of one time step. Each
statement relates one kernel of that loop to its velocity counterpart, so the two solvers share
their solution, boundary conditions included.
-/
namespace JustRelax.Displacement

open JustRelax.Grid

section Boundary

variable {K : Type*} [Field K]

/-! ### Boundary conditions

`flow_bcs!` sets a ghost value to `s` times the first interior value: `s = 1` for free slip,
`s = -1` for no slip. Wall-normal values are `0` (no slip) or prescribed. -/

/-- A displacement ghost satisfies the condition exactly when the velocity `U / dt` does. -/
theorem ghost_iff {dt : K} (hdt : dt ≠ 0) (s ug u : K) :
    ug / dt = s * (u / dt) ↔ ug = s * u := by
  rw [← mul_div_assoc, div_left_inj₀ hdt]

/-- A prescribed wall displacement `dt v` is the prescribed wall velocity `v`. -/
theorem prescribed_iff {dt : K} (hdt : dt ≠ 0) (u v : K) : u / dt = v ↔ u = dt * v := by
  rw [div_eq_iff hdt, mul_comm]

/-- `displacement2velocity!` before `flow_bcs!`: the velocity ghost comes from the interior
displacement `uOld` of the previous iteration. The velocity misses its boundary condition by
the last update over `dt`. -/
theorem lagged_ghost (dt s uOld u : K) :
    s * uOld / dt - s * (u / dt) = -(s * (u - uOld) / dt) := by
  ring

/-- The lagged ghost is exact only if the iteration no longer moves the interior value. -/
theorem lagged_ghost_iff {dt s : K} (hdt : dt ≠ 0) (hs : s ≠ 0) (uOld u : K) :
    s * uOld / dt = s * (u / dt) ↔ uOld = u := by
  rw [← mul_div_assoc, div_left_inj₀ hdt, mul_right_inj' hs]

/-- Free slip: the boundary-vertex shear rate evaluated with the lagged ghost is the last update
over `dt` times the ghost spacing, instead of zero. -/
theorem lagged_free_slip_shear (dt h uOld u : K) :
    (u / dt - uOld / dt) / h = (u - uOld) / (dt * h) := by
  rw [← sub_div, div_div]

/-- Velocity conditions do not constrain the displacement: the loop reads only `U`, so a wall
displacement left at `0` contradicts any nonzero prescribed wall velocity. -/
theorem velocity_bc_ignored {dt v : K} (hdt : dt ≠ 0) (hv : v ≠ 0) : (0 : K) ≠ dt * v :=
  (mul_ne_zero hdt hv).symm

end Boundary

section Kinematics

variable {K : Type*} [Field K]

/-! ### Strain increments -/

/-- `_d_xi` of the displacement is `dt` times `_d_xi` of the velocity; with `div2` and the shear
rate built from such differences, `∇U = dt ∇V` and `Δε = dt ε`. -/
theorem dxi_displacement (x v : ℕ → K) (dt : K) (i : ℕ) :
    dxi x (fun k => dt * v k) i = dt * dxi x v i := by
  unfold dxi
  ring

/-- Deviatoric normal increment `∂xUx - ∇U/3`. -/
theorem deviatoric_increment (dt a b : K) :
    dt * a - (dt * a + dt * b) / 3 = dt * (a - (a + b) / 3) := by
  ring

end Kinematics

section Pressure

/-! ### Continuity

`rhs` collects `-∇V + Q/dt + α ΔT/dt`. `stepV` is `_compute_P!`, `stepU` is
`_compute_P_displacement!`; `m` is `r η / θ_dτ`. -/

noncomputable def resV (Kb dt P P0 rhs : ℝ) : ℝ := rhs - (P - P0) / (Kb * dt)

noncomputable def resU (Kb P P0 rhs : ℝ) : ℝ := rhs - (P - P0) / Kb

/-- Pseudo-time gain of the displacement pressure update. -/
noncomputable def gainU (Kb m dt : ℝ) : ℝ := (dt / m + 1 / Kb)⁻¹

noncomputable def stepU (Kb ψ P P0 rhs : ℝ) : ℝ := ((P0 / Kb + rhs) * ψ + P) / (1 + ψ / Kb)

/-- The displacement continuity residual is `dt` times the velocity one. -/
theorem resU_eq {Kb dt : ℝ} (hK : Kb ≠ 0) (hdt : dt ≠ 0) (P P0 divV Q αΔT : ℝ) :
    resU Kb P P0 (-(dt * divV) + αΔT + Q) =
      dt * resV Kb dt P P0 (-divV + αΔT / dt + Q / dt) := by
  unfold resU resV
  field_simp

/-- The update moves the pressure by `ψ / (1 + ψ/K)` times the residual. -/
theorem stepU_sub {Kb ψ : ℝ} (hK : 0 < Kb) (hψ : 0 < ψ) (P P0 rhs : ℝ) :
    stepU Kb ψ P P0 rhs - P = ψ / (1 + ψ / Kb) * resU Kb P P0 rhs := by
  have hd : 1 + ψ / Kb ≠ 0 := by positivity
  have hd' : Kb + ψ ≠ 0 := by positivity
  unfold stepU resU
  field_simp
  ring

theorem gainU_pos {Kb m dt : ℝ} (hK : 0 < Kb) (hm : 0 < m) (hdt : 0 < dt) :
    0 < gainU Kb m dt := by
  unfold gainU
  positivity

/-- The fixed points of the displacement update are the solutions of the velocity continuity
equation; its different gain changes the convergence rate only. -/
theorem stepU_fixed_iff {Kb m dt : ℝ} (hK : 0 < Kb) (hm : 0 < m) (hdt : 0 < dt)
    (P P0 divV Q αΔT : ℝ) :
    stepU Kb (gainU Kb m dt) P P0 (-(dt * divV) + αΔT + Q) = P ↔
      resV Kb dt P P0 (-divV + αΔT / dt + Q / dt) = 0 := by
  have hψ := gainU_pos hK hm hdt
  have hc : gainU Kb m dt / (1 + gainU Kb m dt / Kb) ≠ 0 := by positivity
  rw [← sub_eq_zero, stepU_sub hK hψ, resU_eq hK.ne' hdt.ne']
  simp [hc, hdt.ne']

end Pressure

section Stress

/-! ### Stress -/

/-- Pseudo-time factor of the rate form, `inv(θ_dτ + η/(G dt) + 1)`. -/
noncomputable def dτrV (θ η G dt : ℝ) : ℝ := (θ + η / (G * dt) + 1)⁻¹

/-- Pseudo-time factor of the increment form, `inv(θ_dτ dt + η/G + dt)`. -/
noncomputable def dτrU (θ η G dt : ℝ) : ℝ := (θ * dt + η / G + dt)⁻¹

theorem dτr_eq {θ η G dt : ℝ} (hG : 0 < G) (hdt : 0 < dt) :
    dt * dτrU θ η G dt = dτrV θ η G dt := by
  have h : θ * dt + η / G + dt = dt * (θ + η / (G * dt) + 1) := by field_simp
  unfold dτrU dτrV
  rw [h, mul_inv, ← mul_assoc, mul_inv_cancel₀ hdt.ne', one_mul]

/-- `compute_stress_increment` with `Δε = dt ε` equals its rate form. -/
theorem stress_increment_eq {θ η G dt : ℝ} (hG : 0 < G) (hdt : 0 < dt) (τ τo ε : ℝ) :
    dτrU θ η G dt * (2 * η * (dt * ε) - (τ - τo) * η / G - τ * dt) =
      dτrV θ η G dt * (2 * η * ε - (τ - τo) * η / (G * dt) - τ) := by
  rw [← dτr_eq hG hdt]
  field_simp

/-- The plastic correction of the increment form needs its factor `dt`: `2 η dt λ dQ dτ_r` is the
rate-form correction. -/
theorem plastic_correction_eq {θ η G dt : ℝ} (hG : 0 < G) (hdt : 0 < dt) (lam dQ : ℝ) :
    2 * η * dt * (lam * dQ) * dτrU θ η G dt = 2 * η * (lam * dQ) * dτrV θ η G dt := by
  rw [← dτr_eq hG hdt]
  ring

/-- Without that factor the correction is off by `1 / dt`. -/
theorem plastic_correction_missing_dt {θ η G dt : ℝ} (hG : 0 < G) (hdt : 0 < dt) (lam dQ : ℝ) :
    2 * η * (lam * dQ) * dτrU θ η G dt = 2 * η * (lam * dQ) * dτrV θ η G dt / dt := by
  rw [← dτr_eq hG hdt]
  field_simp

end Stress

section Momentum

variable {K : Type*} [Field K]

/-! ### Momentum -/

/-- With the same residual `R` and face coefficient `d`, updating `V` and scaling by `dt` is the
displacement update `U += R ηdτ dt / d`: `compute_V!` followed by `velocity2displacement!` is the
displacement step. -/
theorem momentum_step (dt V R ηdτ d : K) :
    dt * (V + R * ηdτ / d) = dt * V + R * ηdτ * dt / d := by
  ring

/-- The relation `U = dt V` is kept by the whole iteration when every step keeps it. -/
theorem iterate_eq {ι : Type*} (dt : K) (fV fU : (ι → K) → ι → K)
    (h : ∀ V, fU (fun i => dt * V i) = fun i => dt * fV V i) (V : ι → K) (n : ℕ) :
    fU^[n] (fun i => dt * V i) = fun i => dt * fV^[n] V i := by
  induction n generalizing V with
  | zero => rfl
  | succ n ih => rw [Function.iterate_succ_apply, Function.iterate_succ_apply, h, ih]

end Momentum

section DynamicRelaxation

variable {K : Type*} [Field K]

/-! ### Dynamic relaxation

For the DYREL solvers the displacement form changes nothing but the unit of the unknown. With
`U = dt V` the operator is `A / dt` and so is its diagonal `D`; every quantity of the damped
update then carries one factor `dt`, and the ratios that select `dτ`, `α` and `β` carry none. The
solvers therefore iterate on `V` and convert `U` on entry and on return. -/

/-- The preconditioned residual `(f - A V) / D` of the displacement form is `dt` times the one of
the velocity form. -/
theorem preconditioned_residual {ι : Type*} (s : Finset ι) {dt : K} (hdt : dt ≠ 0)
    (A V : ι → K) (f D : K) :
    (f - ∑ j ∈ s, A j / dt * (dt * V j)) / (D / dt) = dt * ((f - ∑ j ∈ s, A j * V j) / D) := by
  have h : ∀ j ∈ s, A j / dt * (dt * V j) = A j * V j := fun j _ => by field_simp
  rw [Finset.sum_congr rfl h, div_div_eq_mul_div, mul_comm, mul_div_assoc]

/-- `damped_update_V`, `w ← α w + r` and `V ← V + β dτ w`, keeps `(w, V)` scaled by `dt`. -/
theorem damped_update (dt α βdτ w r V : K) :
    α * (dt * w) + dt * r = dt * (α * w + r) ∧
      dt * V + βdτ * (dt * (α * w + r)) = dt * (V + βdτ * (α * w + r)) := by
  constructor <;> ring

/-- The Rayleigh quotient that sets the damping (`masked_λminV`) is the same in both forms. -/
theorem rayleigh_scale {ι : Type*} (s : Finset ι) {dt : K} (hdt : dt ≠ 0) (dv r r0 : ι → K) :
    (∑ i ∈ s, dt * dv i * (dt * r i - dt * r0 i)) / ∑ i ∈ s, (dt * dv i) ^ 2 =
      (∑ i ∈ s, dv i * (r i - r0 i)) / ∑ i ∈ s, dv i ^ 2 := by
  have hn : ∀ i ∈ s, dt * dv i * (dt * r i - dt * r0 i) = dt ^ 2 * (dv i * (r i - r0 i)) :=
    fun i _ => by ring
  have hd : ∀ i ∈ s, (dt * dv i) ^ 2 = dt ^ 2 * dv i ^ 2 := fun i _ => by ring
  rw [Finset.sum_congr rfl hn, Finset.sum_congr rfl hd, ← Finset.mul_sum, ← Finset.mul_sum,
    mul_div_mul_left _ _ (pow_ne_zero 2 hdt)]

/-- The preconditioned row sum that bounds the largest eigenvalue, hence `dτ`, is the same in both
forms. -/
theorem gershgorin_scale {ι : Type*} (s : Finset ι) {dt : ℝ} (hdt : 0 < dt) (A : ι → ℝ) (D : ℝ) :
    (∑ j ∈ s, |A j / dt|) / (D / dt) = (∑ j ∈ s, |A j|) / D := by
  have h : ∀ j ∈ s, |A j / dt| = |A j| * dt⁻¹ := fun j _ => by
    rw [abs_div, abs_of_pos hdt, div_eq_mul_inv]
  rw [Finset.sum_congr rfl h, ← Finset.sum_mul, ← div_eq_mul_inv, div_div_div_cancel_right₀ hdt.ne']

/-- Powell–Hestenes update: with the gain `γ / dt` on the strain residual `dt RP`, both forms give
the same pressure. -/
theorem powell_hestenes {dt : K} (hdt : dt ≠ 0) (P γ RP : K) :
    P + γ / dt * (dt * RP) = P + γ * RP := by
  field_simp

end DynamicRelaxation

section Norms

/-! ### Residual norms -/

/-- `norm · √N`, with `N` residual rows, is `N` times the root mean square: the absolute test then
tightens with the resolution. -/
theorem scaled_norm {N S : ℝ} (hN : 0 < N) : √S * √N = N * (√S / √N) := by
  have h : √N ≠ 0 := (Real.sqrt_pos.mpr hN).ne'
  field_simp
  rw [Real.sq_sqrt hN.le]

/-- For a uniform residual `a ≥ 0` the root mean square is `a` and the scaled norm is `N a`. -/
theorem uniform_residual {N a : ℝ} (hN : 0 < N) (ha : 0 ≤ a) :
    √(N * a ^ 2) / √N = a ∧ √(N * a ^ 2) * √N = N * a := by
  have h : √(N * a ^ 2) / √N = a := by
    rw [Real.sqrt_mul hN.le, Real.sqrt_sq ha, mul_div_cancel_left₀ _ (Real.sqrt_pos.mpr hN).ne']
  exact ⟨h, by rw [scaled_norm hN, h]⟩

end Norms

end JustRelax.Displacement
