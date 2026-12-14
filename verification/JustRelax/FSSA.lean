module

public import Mathlib.Analysis.Complex.Exponential
public import Mathlib.Algebra.BigOperators.Ring.Finset
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.LinearCombination
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Positivity
public import Mathlib.Tactic.Ring

@[expose] public section

/-!
The free-surface stabilization term (Kaus et al., 2010) of the momentum kernels, in exact
arithmetic.

The normal momentum residual of `compute_V!`, `compute_PH_residual_V!` and
`compute_DR_residual_update_V!` is

    R = ∂τ - ∂P - av(ρg) + V G θ dt,    G = (ρg_N - ρg_S) / dy,

with `V` the normal velocity of the face between the cells `S` (below) and `N` (above).

* `cvLoad_shift`: for a density interface inside the control volume of the face, the term is the
  exact change of `-av(ρg)` when the interface moves by `V dt`.
* `res_eq`, `ptStep_implicit`, `ptStep_fixed_iff`: the term adds `θ fsDiag` to the diagonal of the
  operator (`free_surface_diagonal`), and the pseudo-time step with `free_surface_pseudotime`
  takes it at the new velocity without moving the fixed point.
* `rowsum_update`, `lam_le`: `apply_free_surface_diagonal!` returns the Gershgorin row bound of
  the stabilized row, which a stabilizing term (`0 ≤ c`) does not raise.
* `diag_nonpos_iff`: where density increases upward the diagonal is lost once `dt ≥ a / G`.
* `handdown`, `face_below_share`: in a cut cell with rock fraction `f` the face below the surface
  cell carries the share `1 - f` of the density jump, and taking over the share of a face above
  that is not a degree of freedom restores the whole jump.
* `diag_clip_pos`, `horizontal_rowsum`: clipping the gradient to `min G 0` keeps the diagonal, and
  the horizontal advection term `θ dt Vh ∂ρg/∂h` raises the absolute row sum by `θ dt Σ w |g|`.

The last section models one time step of a surface mode with relaxation rate `k`: the solve
returns `v = -k (h + θ dt v)` and the surface moves by `dt v`, so `h` is multiplied by
`amp θ (k dt)`. The scheme is stable for every `dt` exactly when `θ ≥ 1/2` (`abs_amp_lt_one`,
`amp_le_neg_one`), monotone for every `dt` only at `θ = 1` (`amp_neg_iff`), second-order accurate
only at `θ = 1/2` (`amp_expansion`), and at `θ = 1` relaxes more slowly than the exact solution
(`exp_lt_amp_one`).
-/
namespace JustRelax.FSSA

/-! ### The term is the buoyancy change of a moving interface -/

/-- Mean `ρg` of a control volume of height `dy` holding `ρS` below an interface at height `h`
and `ρN` above it. -/
noncomputable def cvLoad (ρS ρN dy h : ℝ) : ℝ := (ρS * h + ρN * (dy - h)) / dy

/-- Raising the interface by `V dt` changes `-av(ρg)` by `V G dt`. -/
theorem cvLoad_shift {dy : ℝ} (hdy : dy ≠ 0) (ρS ρN h V dt : ℝ) :
    -cvLoad ρS ρN dy (h + V * dt) = -cvLoad ρS ρN dy h + V * ((ρN - ρS) / dy) * dt := by
  unfold cvLoad
  field_simp
  ring

/-! ### Operator diagonal and pseudo-time step -/

/-- `free_surface_diagonal`. -/
def fsDiag (G dt : ℝ) : ℝ := -dt * G

/-- Stabilized residual of a row with plain residual `b - a V`. -/
def res (a b G θ dt V : ℝ) : ℝ := b - a * V + V * G * θ * dt

theorem res_eq (a b G θ dt V : ℝ) : res a b G θ dt V = b - (a + θ * fsDiag G dt) * V := by
  unfold res fsDiag
  ring

/-- Velocity update with `free_surface_pseudotime`. -/
noncomputable def ptStep (ηdτ ητ c R V : ℝ) : ℝ := V + R * (ηdτ / (ητ + ηdτ * c))

/-- The update is the pseudo-time step with the stabilization term at the new velocity. -/
theorem ptStep_implicit {ηdτ ητ a b G dt V : ℝ} (hd : ητ + ηdτ * fsDiag G dt ≠ 0) :
    (ptStep ηdτ ητ (fsDiag G dt) (res a b G 1 dt V) V - V) * ητ =
      ηdτ * (b - a * V - fsDiag G dt * ptStep ηdτ ητ (fsDiag G dt) (res a b G 1 dt V) V) := by
  rw [res_eq]
  generalize fsDiag G dt = c at hd ⊢
  have hi : (ητ + ηdτ * c) * (ητ + ηdτ * c)⁻¹ = 1 := mul_inv_cancel₀ hd
  unfold ptStep
  rw [div_eq_mul_inv]
  linear_combination (ηdτ * (b - (a + 1 * c) * V)) * hi

/-- The update is stationary exactly at zero residual. -/
theorem ptStep_fixed_iff {ηdτ ητ c R V : ℝ} (hη : ηdτ ≠ 0) (hd : ητ + ηdτ * c ≠ 0) :
    ptStep ηdτ ητ c R V = V ↔ R = 0 := by
  unfold ptStep
  constructor
  · intro h
    have h0 : R * (ηdτ / (ητ + ηdτ * c)) = 0 := by linarith
    rcases mul_eq_zero.mp h0 with h1 | h1
    · exact h1
    · exact absurd h1 (div_ne_zero hη hd)
  · rintro rfl
    simp

/-! ### Gershgorin row bound -/

/-- With `lam D` the absolute row sum of a row with diagonal `D`, the row with diagonal `D + c`
has absolute row sum `lam D + c`, as `apply_free_surface_diagonal!` stores it. -/
theorem rowsum_update {D c lam : ℝ} (h : 0 < D + c) : |D + c| + (lam * D - D) = lam * D + c := by
  rw [abs_of_pos h]
  ring

/-- A stabilizing term does not raise the Jacobi-scaled row bound. -/
theorem lam_le {D c lam : ℝ} (hD : 0 < D) (hc : 0 ≤ c) (hlam : 1 ≤ lam) :
    (lam * D + c) / (D + c) ≤ lam := by
  rw [div_le_iff₀ (by linarith)]
  nlinarith

/-- Density increasing upward (`G > 0`) removes the diagonal once `dt ≥ a / G`. -/
theorem diag_nonpos_iff {a G dt : ℝ} (hG : 0 < G) : a + fsDiag G dt ≤ 0 ↔ a / G ≤ dt := by
  unfold fsDiag
  rw [div_le_iff₀ hG]
  constructor <;> intro h <;> linarith

/-! ### Stabilizing sign and horizontal advection -/

/-- With the gradient clipped to `min G 0` the diagonal contribution is nonnegative. -/
theorem fsDiag_clip_nonneg {dt : ℝ} (hdt : 0 ≤ dt) (G : ℝ) : 0 ≤ fsDiag (min G 0) dt := by
  unfold fsDiag
  nlinarith [min_le_right G 0]

/-- So the stabilized diagonal stays positive for every density profile and time step. -/
theorem diag_clip_pos {a θ dt : ℝ} (ha : 0 < a) (hθ : 0 ≤ θ) (hdt : 0 ≤ dt) (G : ℝ) :
    0 < a + θ * fsDiag (min G 0) dt := by
  nlinarith [mul_nonneg hθ (fsDiag_clip_nonneg hdt G)]

/-- The horizontal term `θ dt Σ w u g` (face weights `w`, horizontal velocities `u`, horizontal
gradients `g`) adds `θ dt Σ w |g|` to the absolute row sum. -/
theorem horizontal_rowsum {ι : Type*} (s : Finset ι) (w g : ι → ℝ) {θdt : ℝ} (hθ : 0 ≤ θdt)
    (hw : ∀ k ∈ s, 0 ≤ w k) :
    ∑ k ∈ s, |θdt * (w k * g k)| = θdt * ∑ k ∈ s, w k * |g k| := by
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun k hk => ?_
  rw [abs_mul, abs_mul, abs_of_nonneg hθ, abs_of_nonneg (hw k hk)]

/-! ### Cut cells -/

/-- With rock-weighted `ρg` values `a ≥ b ≥ c` in three stacked cells, the clipped gradient over
both faces equals the sum of the clipped gradients of each face: a face that takes over the share
of the face above it (`fssa_normal_gradient`) carries what the two faces carry together. -/
theorem handdown (a b c : ℝ) (hab : b ≤ a) (hbc : c ≤ b) :
    min (c - a) 0 = min (b - a) 0 + min (c - b) 0 := by
  rw [min_eq_left (by linarith), min_eq_left (by linarith), min_eq_left (by linarith)]
  ring

/-- A surface cell with rock fraction `f` under air: the face below it alone carries `ρg (1 - f)`
of the jump `ρg`. -/
theorem face_below_share {ρg f : ℝ} (hρ : 0 ≤ ρg) (hf : f ≤ 1) :
    min (ρg * f - ρg) 0 = -(ρg * (1 - f)) := by
  rw [min_eq_left (by nlinarith)]
  ring

/-! ### One time step of a relaxing surface mode -/

/-- Velocity of the stabilized solve for a mode with relaxation rate `k` and amplitude `h`. -/
noncomputable def vel (k θ dt h : ℝ) : ℝ := -k * h / (1 + θ * k * dt)

theorem vel_spec {k θ dt h v : ℝ} (hd : 1 + θ * k * dt ≠ 0) :
    v = -k * (h + θ * dt * v) ↔ v = vel k θ dt h := by
  unfold vel
  rw [eq_div_iff hd]
  constructor <;> intro h1 <;> linarith

/-- Factor by which one time step multiplies the amplitude, with `z = k dt`. -/
noncomputable def amp (θ z : ℝ) : ℝ := (1 + (θ - 1) * z) / (1 + θ * z)

theorem step_eq {k θ dt h : ℝ} (hd : 1 + θ * k * dt ≠ 0) :
    h + dt * vel k θ dt h = amp θ (k * dt) * h := by
  have e : 1 + θ * (k * dt) = 1 + θ * k * dt := by ring
  have hi : (1 + θ * k * dt) * (1 + θ * k * dt)⁻¹ = 1 := mul_inv_cancel₀ hd
  unfold vel amp
  rw [e, div_eq_mul_inv, div_eq_mul_inv]
  linear_combination (-h) * hi

/-- Without stabilization the step is forward Euler. -/
theorem amp_zero (z : ℝ) : amp 0 z = 1 - z := by
  unfold amp
  simp
  ring

/-- With `θ = 1` the step is backward Euler. -/
theorem amp_one (z : ℝ) : amp 1 z = (1 + z)⁻¹ := by
  unfold amp
  simp

/-- `θ ≥ 1/2` is stable for every time step. -/
theorem abs_amp_lt_one {θ z : ℝ} (hθ : 1 / 2 ≤ θ) (hz : 0 < z) : |amp θ z| < 1 := by
  have hd : 0 < 1 + θ * z := by nlinarith
  unfold amp
  rw [abs_lt, lt_div_iff₀ hd, div_lt_iff₀ hd]
  constructor <;> nlinarith

/-- `θ < 1/2` is unstable for `k dt ≥ 2 / (1 - 2θ)`. -/
theorem amp_le_neg_one {θ z : ℝ} (hθ0 : 0 ≤ θ) (hθ : θ < 1 / 2) (hz : 2 / (1 - 2 * θ) ≤ z) :
    amp θ z ≤ -1 := by
  have h1 : 0 < 1 - 2 * θ := by linarith
  have hz' : 2 ≤ z * (1 - 2 * θ) := (div_le_iff₀ h1).mp hz
  have hz0 : 0 < z := lt_of_lt_of_le (by positivity) hz
  have hd : 0 < 1 + θ * z := by nlinarith
  unfold amp
  rw [div_le_iff₀ hd]
  nlinarith

/-- The amplitude changes sign over a step exactly when `(1 - θ) k dt > 1`. -/
theorem amp_neg_iff {θ z : ℝ} (hθ : 0 ≤ θ) (hz : 0 < z) : amp θ z < 0 ↔ 1 < (1 - θ) * z := by
  have hd : 0 < 1 + θ * z := by nlinarith
  unfold amp
  rw [div_lt_iff₀ hd, zero_mul]
  constructor <;> intro h <;> linarith

/-- `θ = 1` never changes the sign of the amplitude. -/
theorem amp_one_pos {z : ℝ} (hz : 0 ≤ z) : 0 < amp 1 z := by
  rw [amp_one]
  positivity

/-- The step matches `exp (-z) = 1 - z + z²/2 - …` to second order only for `θ = 1/2`. -/
theorem amp_expansion {θ z : ℝ} (hd : 1 + θ * z ≠ 0) :
    amp θ z - (1 - z + z ^ 2 / 2) = (θ - 1 / 2) * z ^ 2 - θ ^ 2 * z ^ 3 / (1 + θ * z) := by
  unfold amp
  field_simp
  ring

/-- With `θ = 1` the mode relaxes more slowly than the exact solution. -/
theorem exp_lt_amp_one {z : ℝ} (hz : 0 < z) : Real.exp (-z) < amp 1 z := by
  rw [amp_one, Real.exp_neg]
  have h : 1 + z < Real.exp z := by linarith [Real.add_one_lt_exp hz.ne']
  exact inv_strictAnti₀ (by linarith) h

end JustRelax.FSSA
