module

public import Mathlib.Algebra.Order.Archimedean.Basic
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.LinearCombination
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.NormNum
public import Mathlib.Tactic.Positivity
public import Mathlib.Tactic.Ring
public import JustRelax.Grid
public import JustRelax.Dyrel
public import JustRelax.Gershgorin
public import JustRelax.Stokes

@[expose] public section

/-!
The free-surface velocity boundary condition and the DYREL pressure update, in exact arithmetic.

The first sections model a closure that the solvers do not use: every DYREL inner iteration
sets `τzz = P` in the top cell and then the top face velocity

    Vz_top = Vz_below + (divh / 2 + 3 τzz / (4 η)) dz,

where `divh` is the horizontal divergence of the top cell (`∂Vx/∂x` in 2D, `∂Vx/∂x + ∂Vy/∂y` in
3D) and `η` is `η_vep` of the top cell. The Powell–Hestenes update of `src/DYREL/solver.jl` is
`P ← P + γ RP` with `RP = -∇·V - (P - P0) / ηb` (`_compute_RP!`); for incompressible phases
`ηb = ∞` and `RP = -∇·V`.

The theorems below show that the boundary condition makes the top-cell divergence depend on the
top-cell pressure (`topDiv_vzTop`), that one pressure update multiplies the top-cell pressure by
`gain γ η = 1 - 3γ / (4η)` (`phStep_eq`), and that the width-weighted top-row pressure is
multiplied by exactly that factor on every pass when the side walls carry no normal velocity
(`weighted_sum_iterate`, `wall_divergence_sum`, `wall_divergence_sum_3D`). For `γ > 8η/3` it
grows without bound (`weighted_sum_unbounded`), whatever the velocity solve between passes
returns. The model assumes one `γ` and one `η` along the top row, as with a global penalty and
uniform sticky-air viscosity.

The section on a consistent closure proves that taking `Vz_top` from continuity and the top-cell
pressure from the half-cell momentum balance, `P_top = τzz + ρg (dz/2 + dt Vz_top)`, keeps the top
cell divergence-free (`topDiv_vzTopC`) and leaves zero traction at the surface
(`halfCellRes_pTopC`); this is the closure of `src/boundaryconditions/free_surface.jl`. Its
converged pressure differs from that of the `τzz = P` closure by exactly
that load (`phStep_fixed_iff`, `vzTop_at_fixed_point`, `pTopC_sub_fixed_point`), and between
closed walls the weighted top-row pressure equals the weighted load on every pass
(`pTopC_weighted_sum`).

The section on the 3D Rayleigh–Taylor grid applies `Dyrel.unstable` and `Dyrel.cfl_condition` to
the `τzz = P` closure. Its two inputs, the Rayleigh quotient `6` of the top-row checkerboard mode and
the Jacobi-scaled Gershgorin row bound `2 + 2 dx/dy + 2 dx/dz`, are taken as given, not derived.

The last three sections concern DYREL with sticky air. In a closed box the Powell–Hestenes passes
keep the `A/γ`-weighted pressure sum at its initial value (`ph_level_fixed`,
`closed_box_divergence_2D`, `closed_box_divergence_3D`), so the initial guess sets the pressure
level (`ph_level_offset`). The closure pins that level column by column (`column_pinned`). With
zero shear stress on the surface vertices the closure operator is the BC-off operator with the top
cell's form replaced by a symmetric nonnegative one (`cellForm_top`, `topForm_nonneg`,
`rowX_zero_vzb`). DYREL with per-node `dτ` and damping contracts every mode of a symmetric
positive definite operator whose entries the Gershgorin estimate bounds (`dyrel_nodes_stable`),
and the production estimate bounds the closure rows for `γ ≥ 8η/3` (`normal_entry_le`,
`cross_entry_le`, `shear_entry_le`). `FreeSurface3D` proves the 3D operator symmetric and positive
definite.
-/
namespace JustRelax.FreeSurface

open JustRelax.Grid

/-! ### The boundary condition -/

/-- Top face velocity of the `τzz = P` closure. -/
noncomputable def vzTop (vzBelow divh P η dz : ℝ) : ℝ :=
  vzBelow + (divh / 2 + 3 * P / (4 * η)) * dz

/-- Divergence of the top cell: horizontal part plus `(Vz_top - Vz_below) / dz`. -/
noncomputable def topDiv (divh vzBelow vzT dz : ℝ) : ℝ := divh + (vzT - vzBelow) / dz

/-- After the boundary condition, the top-cell divergence is `3/2 divh + 3P / (4η)`. -/
theorem topDiv_vzTop {vzBelow divh P η dz : ℝ} (hdz : dz ≠ 0) :
    topDiv divh vzBelow (vzTop vzBelow divh P η dz) dz = 3 / 2 * divh + 3 * P / (4 * η) := by
  unfold topDiv vzTop
  rw [show vzBelow + (divh / 2 + 3 * P / (4 * η)) * dz - vzBelow
      = (divh / 2 + 3 * P / (4 * η)) * dz by ring, mul_div_assoc, div_self hdz, mul_one]
  ring

/-- The top cell is divergence-free only if `P = -2 η divh`. -/
theorem topDiv_eq_zero_iff {vzBelow divh P η dz : ℝ} (hdz : dz ≠ 0) (hη : η ≠ 0) :
    topDiv divh vzBelow (vzTop vzBelow divh P η dz) dz = 0 ↔ P = -2 * η * divh := by
  rw [topDiv_vzTop hdz]
  have h4η : 4 * η ≠ 0 := mul_ne_zero four_ne_zero hη
  constructor
  · intro h
    have h' : 3 * P = -(3 / 2 * divh) * (4 * η) := by
      rw [← div_eq_iff h4η]; linarith
    linear_combination h' / 3
  · intro h
    rw [h, show 3 * (-2 * η * divh) / (4 * η) = -(3 / 2 * divh) by field_simp; ring]
    ring

/-! ### The pressure update -/

/-- Powell–Hestenes update of the top-cell pressure, `P + γ RP` with `RP = -∇·V`. -/
noncomputable def phStep (γ η divh P : ℝ) : ℝ := P + γ * -(3 / 2 * divh + 3 * P / (4 * η))

/-- Factor by which one pressure update multiplies the top-cell pressure. -/
noncomputable def gain (γ η : ℝ) : ℝ := 1 - 3 * γ / (4 * η)

theorem phStep_eq (γ η divh P : ℝ) : phStep γ η divh P = gain γ η * P - 3 / 2 * γ * divh := by
  unfold phStep gain; ring

theorem gain_le_one {γ η : ℝ} (hγ : 0 ≤ γ) (hη : 0 < η) : gain γ η ≤ 1 := by
  unfold gain
  have : 0 ≤ 3 * γ / (4 * η) := by positivity
  linarith

/-- The update amplifies the top-cell pressure exactly when `γ > 8η/3`. -/
theorem one_lt_abs_gain_iff {γ η : ℝ} (hγ : 0 ≤ γ) (hη : 0 < η) :
    1 < |gain γ η| ↔ 8 * η / 3 < γ := by
  have hle := gain_le_one hγ hη
  have h4η : 0 < 4 * η := by positivity
  rw [lt_abs]
  constructor
  · rintro (h | h)
    · linarith
    · unfold gain at h
      have h2 : 2 < 3 * γ / (4 * η) := by linarith
      rw [lt_div_iff₀ h4η] at h2
      linarith
  · intro h
    right
    unfold gain
    have h2 : 2 < 3 * γ / (4 * η) := by rw [lt_div_iff₀ h4η]; linarith
    linarith

/-- With a local penalty `γ = γfact η` the factor is `1 - 3γfact/4`, independent of `η`. -/
theorem gain_local (γfact : ℝ) {η : ℝ} (hη : η ≠ 0) :
    gain (γfact * η) η = 1 - 3 / 4 * γfact := by
  unfold gain
  rw [show 3 * (γfact * η) / (4 * η) = 3 / 4 * γfact by field_simp]

/-- One pass multiplies the weighted top-row pressure by `gain` when the weighted horizontal
divergence vanishes. -/
theorem phStep_weighted_sum {ι : Type*} (s : Finset ι) (w P divh : ι → ℝ) (γ η : ℝ)
    (hdiv : ∑ i ∈ s, w i * divh i = 0) :
    ∑ i ∈ s, w i * phStep γ η (divh i) (P i) = gain γ η * ∑ i ∈ s, w i * P i := by
  have h : ∑ i ∈ s, w i * phStep γ η (divh i) (P i)
      = gain γ η * ∑ i ∈ s, w i * P i - 3 / 2 * γ * ∑ i ∈ s, w i * divh i := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => by rw [phStep_eq]; ring
  rw [h, hdiv]; ring

/-- After `k` passes the weighted top-row pressure is `gain ^ k` times its initial value, for
any horizontal velocities the inner solves return, provided each has zero weighted horizontal
divergence along the row. -/
theorem weighted_sum_iterate {ι : Type*} (s : Finset ι) (w : ι → ℝ) (P divh : ℕ → ι → ℝ)
    (γ η : ℝ) (hstep : ∀ k i, P (k + 1) i = phStep γ η (divh k i) (P k i))
    (hdiv : ∀ k, ∑ i ∈ s, w i * divh k i = 0) (k : ℕ) :
    ∑ i ∈ s, w i * P k i = gain γ η ^ k * ∑ i ∈ s, w i * P 0 i := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [show ∑ i ∈ s, w i * P (k + 1) i = ∑ i ∈ s, w i * phStep γ η (divh k i) (P k i) from
      Finset.sum_congr rfl fun i _ => by rw [hstep],
      phStep_weighted_sum s w (P k) (divh k) γ η (hdiv k), ih, pow_succ]
    ring

/-- For `|gain| > 1` and a nonzero initial value the weighted top-row pressure is unbounded. -/
theorem weighted_sum_unbounded {ι : Type*} (s : Finset ι) (w : ι → ℝ) (P divh : ℕ → ι → ℝ)
    (γ η : ℝ) (hstep : ∀ k i, P (k + 1) i = phStep γ η (divh k i) (P k i))
    (hdiv : ∀ k, ∑ i ∈ s, w i * divh k i = 0) (hg : 1 < |gain γ η|)
    (h0 : ∑ i ∈ s, w i * P 0 i ≠ 0) (M : ℝ) : ∃ k, M < |∑ i ∈ s, w i * P k i| := by
  have hpos : 0 < |∑ i ∈ s, w i * P 0 i| := abs_pos.mpr h0
  obtain ⟨k, hk⟩ := pow_unbounded_of_one_lt (M / |∑ i ∈ s, w i * P 0 i|) hg
  refine ⟨k, ?_⟩
  rw [weighted_sum_iterate s w P divh γ η hstep hdiv k, abs_mul, abs_pow]
  rwa [div_lt_iff₀ hpos] at hk

/-! ### Closed side walls -/

/-- 2D: a top row whose end faces carry no normal velocity has zero width-weighted horizontal
divergence. -/
theorem wall_divergence_sum {x vx : ℕ → ℝ} {n : ℕ} (hx : StrictNodes x n) (h0 : vx 0 = 0)
    (hn : vx n = 0) : ∑ i ∈ Finset.range n, width x i * dxi x vx i = 0 := by
  rw [dxi_telescope hx vx, h0, hn, sub_zero]

/-- 3D: with `vx j` the x-face velocities of row `j` and `vy i` the y-face velocities of column
`i`, zero normal velocity on all four side walls gives zero area-weighted horizontal divergence
over the top layer. -/
theorem wall_divergence_sum_3D {x y : ℕ → ℝ} {nx ny : ℕ} (hx : StrictNodes x nx)
    (hy : StrictNodes y ny) (vx vy : ℕ → ℕ → ℝ) (hvx : ∀ j, vx j 0 = 0 ∧ vx j nx = 0)
    (hvy : ∀ i, vy i 0 = 0 ∧ vy i ny = 0) :
    ∑ i ∈ Finset.range nx, ∑ j ∈ Finset.range ny,
      width x i * width y j * (dxi x (vx j) i + dxi y (vy i) j) = 0 := by
  simp_rw [mul_add, Finset.sum_add_distrib]
  have h1 : ∑ i ∈ Finset.range nx, ∑ j ∈ Finset.range ny,
      width x i * width y j * dxi x (vx j) i = 0 := by
    rw [Finset.sum_comm]
    refine Finset.sum_eq_zero fun j _ => ?_
    rw [show ∑ i ∈ Finset.range nx, width x i * width y j * dxi x (vx j) i
        = width y j * ∑ i ∈ Finset.range nx, width x i * dxi x (vx j) i by
      rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring,
      wall_divergence_sum hx (hvx j).1 (hvx j).2, mul_zero]
  have h2 : ∑ i ∈ Finset.range nx, ∑ j ∈ Finset.range ny,
      width x i * width y j * dxi y (vy i) j = 0 := by
    refine Finset.sum_eq_zero fun i _ => ?_
    rw [show ∑ j ∈ Finset.range ny, width x i * width y j * dxi y (vy i) j
        = width x i * ∑ j ∈ Finset.range ny, width y j * dxi y (vy i) j by
      rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun j _ => by ring,
      wall_divergence_sum hy (hvy i).1 (hvy i).2, mul_zero]
  rw [h1, h2, add_zero]

/-! ### A consistent closure

The closure below takes the top face velocity from continuity, `∂Vz/∂z = -divh`, and sets the
top-cell pressure from the momentum balance of the half cell between the cell centre and the
surface, where the outside traction is zero:

    P_top = τzz + ρg (dz/2 + dt Vz_top).

`ρg` is the top cell's buoyancy (`ρ g`, positive), `dz/2 ρg` the hydrostatic load of the half cell,
and `dt Vz_top ρg` the free-surface stabilization load of the density jump from `ρg` to zero over
that half cell; without stabilization `dt = 0`. -/

/-- Top face velocity from continuity. -/
noncomputable def vzTopC (vzBelow divh dz : ℝ) : ℝ := vzBelow - divh * dz

/-- Deviatoric `τzz = 2η (∂Vz/∂z - ∇·V / 3)` of a cell with horizontal divergence `divh`. -/
noncomputable def tauzz (η divh dVzdz : ℝ) : ℝ := 2 * η * (dVzdz - (divh + dVzdz) / 3)

/-- Load on the top cell centre: the half cell `dz/2` and the stabilization term `dt Vz_top`. -/
noncomputable def load (ρg dz dt vzT : ℝ) : ℝ := ρg * (dz / 2 + dt * vzT)

/-- Top-cell pressure of the closure. -/
noncomputable def pTopC (η divh ρg dz dt vzT : ℝ) : ℝ := tauzz η divh (-divh) + load ρg dz dt vzT

/-- Vertical momentum residual of the top half cell for total stress `σc = -P + τzz` at the cell
centre, zero traction at the surface, and the stabilization term `Vz dt ∂(ρg)/∂z` of the
interior faces taken over the jump from `ρg` to zero. -/
noncomputable def halfCellRes (σc ρg dz dt vzT : ℝ) : ℝ :=
  (0 - σc) / (dz / 2) - ρg + vzT * dt * ((0 - ρg) / (dz / 2))

/-- The closure leaves the top cell divergence-free for every velocity field, so the penalty
`γ RP` vanishes there whatever `γ` is. -/
theorem topDiv_vzTopC {vzBelow divh dz : ℝ} (hdz : dz ≠ 0) :
    topDiv divh vzBelow (vzTopC vzBelow divh dz) dz = 0 := by
  unfold topDiv vzTopC
  rw [show vzBelow - divh * dz - vzBelow = -divh * dz by ring, mul_div_assoc, div_self hdz]
  ring

theorem tauzz_continuity (η divh : ℝ) : tauzz η divh (-divh) = -2 * η * divh := by
  unfold tauzz; ring

theorem pTopC_eq (η divh ρg dz dt vzT : ℝ) :
    pTopC η divh ρg dz dt vzT = -2 * η * divh + load ρg dz dt vzT := by
  rw [pTopC, tauzz_continuity]

/-- The half-cell momentum balance holds exactly when the pressure is `τzz + load`. -/
theorem halfCellRes_eq_zero_iff {P τ ρg dz dt vzT : ℝ} (hdz : dz ≠ 0) :
    halfCellRes (-P + τ) ρg dz dt vzT = 0 ↔ P = τ + load ρg dz dt vzT := by
  unfold halfCellRes load
  have h2 : dz / 2 ≠ 0 := div_ne_zero hdz two_ne_zero
  rw [show (0 - (-P + τ)) / (dz / 2) - ρg + vzT * dt * ((0 - ρg) / (dz / 2))
      = (P - τ - ρg * (dz / 2 + dt * vzT)) / (dz / 2) by field_simp; ring, div_eq_zero_iff,
    or_iff_left h2, sub_eq_zero, sub_eq_iff_eq_add']

/-- The closure pressure satisfies the half-cell momentum balance, so the total normal stress
extrapolated to the surface is zero. -/
theorem halfCellRes_pTopC {η divh ρg dz dt vzT : ℝ} (hdz : dz ≠ 0) :
    halfCellRes (-pTopC η divh ρg dz dt vzT + tauzz η divh (-divh)) ρg dz dt vzT = 0 :=
  (halfCellRes_eq_zero_iff hdz).mpr (by rw [pTopC])

/-- The fixed points of the `τzz = P` pressure update are the closure pressure without the load. -/
theorem phStep_fixed_iff {γ η divh P : ℝ} (hγ : γ ≠ 0) (hη : η ≠ 0) :
    phStep γ η divh P = P ↔ P = tauzz η divh (-divh) := by
  rw [tauzz_continuity]
  have h4η : 4 * η ≠ 0 := mul_ne_zero four_ne_zero hη
  unfold phStep
  constructor
  · intro h
    have h1 : 3 / 2 * divh + 3 * P / (4 * η) = 0 := by
      have : γ * (3 / 2 * divh + 3 * P / (4 * η)) = 0 := by linarith
      exact (mul_eq_zero.mp this).resolve_left hγ
    have h' : 3 * P = -(3 / 2 * divh) * (4 * η) := by
      rw [← div_eq_iff h4η]; linarith
    linear_combination h' / 3
  · intro h
    rw [h, show 3 * (-2 * η * divh) / (4 * η) = -(3 / 2 * divh) by field_simp; ring]
    ring

/-- At such a fixed point the `τzz = P` closure writes the closure velocity. The
converged top-cell pressures of the two schemes therefore differ by exactly the load, and they
coincide for `ρg = 0`. -/
theorem vzTop_at_fixed_point {vzBelow divh η dz : ℝ} (hη : η ≠ 0) :
    vzTop vzBelow divh (tauzz η divh (-divh)) η dz = vzTopC vzBelow divh dz := by
  rw [tauzz_continuity]
  unfold vzTop vzTopC
  rw [show 3 * (-2 * η * divh) / (4 * η) = -(3 / 2 * divh) by field_simp; ring]
  ring

theorem pTopC_sub_fixed_point (η divh ρg dz dt vzT : ℝ) :
    pTopC η divh ρg dz dt vzT - tauzz η divh (-divh) = load ρg dz dt vzT := by
  rw [pTopC]; ring

/-- The deviatoric part of the closure pressure only removes energy: its power on the top cell
is `2η divh² ≥ 0`. -/
theorem tauzz_dissipative {η : ℝ} (hη : 0 ≤ η) (divh : ℝ) :
    0 ≤ -(tauzz η divh (-divh)) * divh := by
  rw [tauzz_continuity]
  nlinarith [sq_nonneg divh]

/-- With zero weighted horizontal divergence along the top row (closed side walls), the weighted
top-row pressure equals the weighted load on every pass, whatever the earlier pressures were. -/
theorem pTopC_weighted_sum {ι : Type*} (s : Finset ι) (w divh ρg vzT : ι → ℝ) (η dz dt : ℝ)
    (hdiv : ∑ i ∈ s, w i * divh i = 0) :
    ∑ i ∈ s, w i * pTopC η (divh i) (ρg i) dz dt (vzT i)
      = ∑ i ∈ s, w i * load (ρg i) dz dt (vzT i) := by
  have h : ∑ i ∈ s, w i * pTopC η (divh i) (ρg i) dz dt (vzT i)
      = -2 * η * ∑ i ∈ s, w i * divh i + ∑ i ∈ s, w i * load (ρg i) dz dt (vzT i) := by
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by rw [pTopC_eq]; ring
  rw [h, hdiv, mul_zero, zero_add]

/-! ### The 3D Rayleigh–Taylor miniapp at 16³

Sticky air `ρ = 1`, `η = 1e16`, `g = 9.81`; cells `dx = dy = 31.25 km`, `dz = 37.5 km`; global
penalty `γ_eff = 1.07e22`; DYREL `CFL = 0.99`. -/

/-- The top-cell pressure `ρ g dz/2` alone lifts the top face by between `5e-7` and `5.2e-7` m/s
over the face below, on every call. -/
theorem rt3d_velocity_jump :
    5 / 10 ^ 7 < vzTop 0 0 (981 / 100 * 37500 / 2) (10 ^ 16) 37500 ∧
      vzTop 0 0 (981 / 100 * 37500 / 2) (10 ^ 16) 37500 < 52 / 10 ^ 8 := by
  unfold vzTop; norm_num

/-- Each Powell–Hestenes pass multiplies the top-row pressure by `-802499`. -/
theorem rt3d_gain : gain (107 * 10 ^ 20) (10 ^ 16) = -802499 := by
  unfold gain; norm_num

/-- Jacobi-scaled Gershgorin row bound of a top-row horizontal velocity, as given. -/
noncomputable def rowBound (dx dy dz : ℝ) : ℝ := 2 + 2 * dx / dy + 2 * dx / dz

theorem rowBound_rt3d : rowBound 31250 31250 37500 = 17 / 3 := by
  unfold rowBound; norm_num

/-- With the given mode quotient `6 > 17/3`, the DYREL step `dτ = 2 CFL / √lmax` at
`CFL = 0.99` has a real eigenvalue below `-1` on that mode, for any damping `c ≥ 0`. -/
theorem rt3d_top_mode_unstable {c : ℝ} (hc : 0 ≤ c) :
    ∃ z : ℝ, z < -1 ∧ ∃ w v : ℂ, (w, v) ≠ (0, 0) ∧
      Dyrel.step c (2 * (99 / 100) / √(rowBound 31250 31250 37500)) 6 w v
        = (z * w, z * v) := by
  refine Dyrel.unstable hc (by rw [rowBound_rt3d]; positivity) ?_
  rw [rowBound_rt3d, div_pow, Real.sq_sqrt (by norm_num)]
  norm_num

/-- At `CFL = 0.9` the same mode satisfies the stability condition `μ dτ² < 4`. -/
theorem rt3d_top_mode_cfl09 :
    6 * (2 * (9 / 10) / √(rowBound 31250 31250 37500)) ^ 2 < 4 := by
  rw [rowBound_rt3d, div_pow, Real.sq_sqrt (by norm_num)]
  norm_num

/-- With `nz = 20` (`dz = 30 km < dx`) the bound rises to `73/12` and the mode is stable at
`CFL = 0.99`. -/
theorem rt3d_nz20_top_mode_stable :
    6 * (2 * (99 / 100) / √(rowBound 31250 31250 30000)) ^ 2 < 4 := by
  rw [show rowBound 31250 31250 30000 = 73 / 12 by unfold rowBound; norm_num, div_pow,
    Real.sq_sqrt (by norm_num)]
  norm_num

/-- 2D: the corresponding mode quotient `3` is below the bound `2 + 2 dx/dy = 4`, so the step is
stable on it for every `CFL < 1`. -/
theorem rt2d_top_mode_stable {CFL : ℝ} (h0 : 0 < CFL) (h1 : CFL < 1) :
    3 * (2 * CFL / √(2 + 2 * (1 : ℝ) / 1)) ^ 2 < 4 :=
  Dyrel.cfl_condition (by norm_num) (by norm_num) h0 h1

/-! ### The pressure level in a closed box

With `flow_bcs.free_surface = false` every boundary face carries zero normal velocity. For an
incompressible rheology (`ηb = ∞`) the Powell–Hestenes pass of `src/DYREL/solver.jl` is
`P ← P + r γ RP` with `RP = -∇·V`, `r = pressure_relaxation` and the cell penalty `γ = γ_eff`. -/

/-- One Powell–Hestenes pass on cell `i`. -/
noncomputable def phPass {ι : Type*} (r : ℝ) (γ P div : ι → ℝ) (i : ι) : ℝ :=
  P i + r * γ i * -div i

/-- A pass leaves the `A/γ`-weighted pressure sum unchanged when the `A`-weighted divergence sums
to zero. With a global penalty `γ` is uniform and this is the volume-weighted mean. -/
theorem phPass_level {ι : Type*} (s : Finset ι) (A γ P div : ι → ℝ) (r : ℝ)
    (hγ : ∀ i ∈ s, γ i ≠ 0) (hdiv : ∑ i ∈ s, A i * div i = 0) :
    ∑ i ∈ s, A i / γ i * phPass r γ P div i = ∑ i ∈ s, A i / γ i * P i := by
  have h : ∀ i ∈ s, A i / γ i * phPass r γ P div i = A i / γ i * P i - r * (A i * div i) := by
    intro i hi
    have := hγ i hi
    unfold phPass
    field_simp
    ring
  rw [Finset.sum_congr rfl h, Finset.sum_sub_distrib, ← Finset.mul_sum, hdiv, mul_zero, sub_zero]

/-- So the weighted pressure sum after any number of passes is that of the initial guess, whatever
the velocity solves between the passes return. -/
theorem ph_level_fixed {ι : Type*} (s : Finset ι) (A γ : ι → ℝ) (r : ℝ) (P div : ℕ → ι → ℝ)
    (hγ : ∀ i ∈ s, γ i ≠ 0) (hstep : ∀ k i, P (k + 1) i = phPass r γ (P k) (div k) i)
    (hdiv : ∀ k, ∑ i ∈ s, A i * div k i = 0) (k : ℕ) :
    ∑ i ∈ s, A i / γ i * P k i = ∑ i ∈ s, A i / γ i * P 0 i := by
  induction k with
  | zero => rfl
  | succ k ih =>
    rw [← ih, ← phPass_level s A γ (P k) (div k) r hγ (hdiv k)]
    exact Finset.sum_congr rfl fun i _ => by rw [hstep]

/-- If the passes converge to `Psol + c`, with `Psol` any solution of the closed-box problem, the
constant `c` is the weighted mean of `Pinit - Psol`. -/
theorem ph_level_offset {ι : Type*} (s : Finset ι) (w Pinit Psol P : ι → ℝ) (c : ℝ)
    (hlevel : ∑ i ∈ s, w i * P i = ∑ i ∈ s, w i * Pinit i) (hP : ∀ i ∈ s, P i = Psol i + c)
    (hw : ∑ i ∈ s, w i ≠ 0) :
    c = (∑ i ∈ s, w i * (Pinit i - Psol i)) / ∑ i ∈ s, w i := by
  rw [eq_div_iff hw]
  have h : ∑ i ∈ s, w i * P i = ∑ i ∈ s, w i * Psol i + c * ∑ i ∈ s, w i := by
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i hi => by rw [hP i hi]; ring
  have h' : ∑ i ∈ s, w i * (Pinit i - Psol i) = ∑ i ∈ s, w i * Pinit i - ∑ i ∈ s, w i * Psol i := by
    rw [← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun i _ => by ring
  linarith

/-- 2D closed box: the area-weighted cell divergence sums to zero (`Stokes.grad_div_adjoint`
against a constant pressure). -/
theorem closed_box_divergence_2D {x y : ℕ → ℝ} {n m : ℕ} (hx : StrictNodes x (n + 1))
    (hy : StrictNodes y (m + 1)) (u v : ℕ → ℕ → ℝ) (hu0 : ∀ j, u 0 j = 0)
    (hun : ∀ j, u (n + 1) j = 0) (hv0 : ∀ i, v i 0 = 0) (hvm : ∀ i, v i (m + 1) = 0) :
    ∑ i ∈ Finset.range (n + 1), ∑ j ∈ Finset.range (m + 1),
      width x i * width y j * div2 x y u v i j = 0 := by
  have h := JustRelax.Stokes.grad_div_adjoint hx hy u v (fun _ _ => 1) hu0 hun hv0 hvm
  simpa only [mul_one, dxa, neg_add_cancel, zero_mul, mul_zero, Finset.sum_const_zero, neg_zero,
    sub_zero] using h

/-- Cell divergence on a 3D tensor grid: `u i j l` is `Vx` on x-node `i`, `v i j l` is `Vy` on
y-node `j` and `w i j l` is `Vz` on z-node `l`. -/
noncomputable def div3 (x y z : ℕ → ℝ) (u v w : ℕ → ℕ → ℕ → ℝ) (i j l : ℕ) : ℝ :=
  dxi x (fun k => u k j l) i + dxi y (fun k => v i k l) j + dxi z (fun k => w i j k) l

/-- 3D closed box: the volume-weighted cell divergence sums to zero. -/
theorem closed_box_divergence_3D {x y z : ℕ → ℝ} {nx ny nz : ℕ} (hx : StrictNodes x nx)
    (hy : StrictNodes y ny) (hz : StrictNodes z nz) (u v w : ℕ → ℕ → ℕ → ℝ)
    (hu : ∀ j l, u 0 j l = 0 ∧ u nx j l = 0) (hv : ∀ i l, v i 0 l = 0 ∧ v i ny l = 0)
    (hw : ∀ i j, w i j 0 = 0 ∧ w i j nz = 0) :
    ∑ i ∈ Finset.range nx, ∑ j ∈ Finset.range ny, ∑ l ∈ Finset.range nz,
      width x i * width y j * width z l * div3 x y z u v w i j l = 0 := by
  simp_rw [div3, mul_add, Finset.sum_add_distrib]
  have h1 : ∑ i ∈ Finset.range nx, ∑ j ∈ Finset.range ny, ∑ l ∈ Finset.range nz,
      width x i * width y j * width z l * dxi x (fun k => u k j l) i = 0 := by
    rw [Finset.sum_comm]
    refine Finset.sum_eq_zero fun j _ => ?_
    rw [Finset.sum_comm]
    refine Finset.sum_eq_zero fun l _ => ?_
    rw [show ∑ i ∈ Finset.range nx, width x i * width y j * width z l * dxi x (fun k => u k j l) i
        = width y j * width z l * ∑ i ∈ Finset.range nx, width x i * dxi x (fun k => u k j l) i by
      rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring,
      wall_divergence_sum hx (hu j l).1 (hu j l).2, mul_zero]
  have h2 : ∑ i ∈ Finset.range nx, ∑ j ∈ Finset.range ny, ∑ l ∈ Finset.range nz,
      width x i * width y j * width z l * dxi y (fun k => v i k l) j = 0 := by
    refine Finset.sum_eq_zero fun i _ => ?_
    rw [Finset.sum_comm]
    refine Finset.sum_eq_zero fun l _ => ?_
    rw [show ∑ j ∈ Finset.range ny, width x i * width y j * width z l * dxi y (fun k => v i k l) j
        = width x i * width z l * ∑ j ∈ Finset.range ny, width y j * dxi y (fun k => v i k l) j by
      rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun j _ => by ring,
      wall_divergence_sum hy (hv i l).1 (hv i l).2, mul_zero]
  have h3 : ∑ i ∈ Finset.range nx, ∑ j ∈ Finset.range ny, ∑ l ∈ Finset.range nz,
      width x i * width y j * width z l * dxi z (fun k => w i j k) l = 0 := by
    refine Finset.sum_eq_zero fun i _ => Finset.sum_eq_zero fun j _ => ?_
    rw [show ∑ l ∈ Finset.range nz, width x i * width y j * width z l * dxi z (fun k => w i j k) l
        = width x i * width y j * ∑ l ∈ Finset.range nz, width z l * dxi z (fun k => w i j k) l by
      rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun l _ => by ring,
      wall_divergence_sum hz (hw i j).1 (hw i j).2, mul_zero]
  rw [h1, h2, h3]; ring

/-! ### The closure fixes the pressure level

In the closed box a constant added to `P` changes no momentum residual (`dxa` of a constant is
zero), and with `ηb = ∞` no continuity residual either, so only the initial guess sets the level.
The closure prescribes the top-cell pressure from the velocities, which removes that freedom. -/

theorem dxa_const (x : ℕ → ℝ) (c : ℝ) (k : ℕ) : dxa x (fun _ => c) k = 0 := by
  simp [dxa]

/-- No constant shift of the pressure satisfies the top-cell closure for the same velocities. -/
theorem closure_rejects_shift {P c η divh ρg dz dt vzT : ℝ} (h0 : P = pTopC η divh ρg dz dt vzT)
    (hc : P + c = pTopC η divh ρg dz dt vzT) : c = 0 := by
  linarith

/-- Two pressures that solve the vertical momentum equations of a column for the same velocities
differ by `p` with zero `dxa` on every interior face. If both satisfy the closure, `p` is zero in
the top cell `m` and therefore in the whole column. -/
theorem column_pinned {y : ℕ → ℝ} {m : ℕ} (hy : StrictNodes y (m + 1)) (p : ℕ → ℝ)
    (hg : ∀ k < m, dxa y p k = 0) (htop : p m = 0) : ∀ j ≤ m, p j = 0 := by
  have hflat : ∀ j ≤ m, p j = p 0 := by
    intro j
    induction j with
    | zero => intro _; rfl
    | succ j ih =>
      intro hj
      have h := cdist_mul_dxa hy p (j := j) (by omega)
      rw [hg j (by omega), mul_zero] at h
      rw [← ih (by omega)]
      linarith
  intro j hj
  rw [hflat j hj, ← hflat m le_rfl, htop]

/-! ### DYREL with the closure

The closure removes the top-cell unknowns `Vz_top` and `P_top`. Its top cell is divergence-free
(`topDiv_vzTopC`), so the penalty `γ RP` vanishes there, and `sigmah_closure` shows that the
horizontal momentum equations of the top row see the free-slip deviatoric stress plus `2η divh`.

Symmetry. The BC-off velocity operator of the staggered stencil is the negative gradient of a
dissipation: a sum over cells of `cellForm` applied to the cell strain rates, plus the shear terms
of the vertices. The closure replaces the top cells' `cellForm` by `topForm`, which is
`cellForm` with `Vz_top` eliminated by continuity (`cellForm_top`) and is symmetric and
nonnegative. The vertical momentum equation of the face below the top cell sees only the load
(`sigmaz_closure`), as the eliminated cell form no longer depends on that face. The surface
vertices must carry zero shear stress: with the free-slip ghost `∂Vx/∂z = 0` they carry
`ηs ∂Vz_top/∂x`, and the two off-diagonal entries coupling a top-row `Vx` with a `Vz` below differ
(`rowX_mirror_vzb`, `rowZ_vx`) unless `ηs = 0`; with zero surface shear they agree
(`rowX_zero_vzb`).

Convergence. For a symmetric positive definite operator `A`, a positive diagonal `D` and
per-node steps `dτ_k = 2 CFL / √λ_k` from row estimates `λ_k` that bound `Σ_j |A_kj| / D_k`, every
mode of the damped update contracts (`dyrel_nodes_stable`). With the penalty `γ ≥ 8η/3` in the top
cells each entry of a top-row closure row is bounded by the entry that `src/DYREL/Gershgorin.jl`
uses for it (`normal_entry_le`, `cross_entry_le`, `shear_entry_le`), so the production estimates
qualify. `γ ≥ 2η` is not enough (`two_eta_insufficient`). -/

/-- Deviatoric normal stress `2η (e - ∇·V / 3)` of a horizontal component (`τxx` or `τyy`) of the
top cell, with `∇·V = divh + dVzdz`. -/
noncomputable def tauh (η e divh dVzdz : ℝ) : ℝ := 2 * η * (e - (divh + dVzdz) / 3)

/-- Under the closure the top-cell normal stress of a horizontal momentum equation is the free-slip
deviatoric stress `2η e` plus `2η divh`, less the load. -/
theorem sigmah_closure (η e divh ρg dz dt vzT : ℝ) :
    tauh η e divh (-divh) - pTopC η divh ρg dz dt vzT
      = 2 * η * e + 2 * η * divh - load ρg dz dt vzT := by
  rw [pTopC_eq]; unfold tauh; ring

/-- Under the closure the top-cell normal stress of the vertical momentum equation is the load
alone, independent of the velocities when the stabilization is off (`dt = 0`). -/
theorem sigmaz_closure (η divh ρg dz dt vzT : ℝ) :
    tauzz η divh (-divh) - pTopC η divh ρg dz dt vzT = -load ρg dz dt vzT := by
  rw [pTopC]; ring

/-- Bilinear form of a BC-off cell with strain rates `e` and test strain rates `d`: the deviatoric
stress `2η (e - ∇·V/3)` plus the penalty `γ ∇·V`, applied to `d`. In 2D the third component is
zero (plane strain). -/
noncomputable def cellForm (η γ e1 e2 e3 d1 d2 d3 : ℝ) : ℝ :=
  2 * η * (e1 * d1 + e2 * d2 + e3 * d3 - (e1 + e2 + e3) * (d1 + d2 + d3) / 3) +
    γ * ((e1 + e2 + e3) * (d1 + d2 + d3))

theorem cellForm_symm (η γ e1 e2 e3 d1 d2 d3 : ℝ) :
    cellForm η γ e1 e2 e3 d1 d2 d3 = cellForm η γ d1 d2 d3 e1 e2 e3 := by
  unfold cellForm; ring

theorem cellForm_nonneg {η γ : ℝ} (hη : 0 ≤ η) (hγ : 0 ≤ γ) (e1 e2 e3 : ℝ) :
    0 ≤ cellForm η γ e1 e2 e3 e1 e2 e3 := by
  unfold cellForm
  have hdev : 0 ≤ e1 * e1 + e2 * e2 + e3 * e3 - (e1 + e2 + e3) * (e1 + e2 + e3) / 3 := by
    nlinarith [sq_nonneg (e1 - e2), sq_nonneg (e2 - e3), sq_nonneg (e1 - e3)]
  have := mul_nonneg (mul_nonneg zero_le_two hη) hdev
  have := mul_nonneg hγ (mul_self_nonneg (e1 + e2 + e3))
  linarith

/-- Bilinear form of a top cell under the closure, `σxx dxx + σyy dyy` with `σxx = 4η exx + 2η eyy`
and `σyy = 2η exx + 4η eyy`. In 2D `eyy = dyy = 0` and `σxx = 4η exx`. -/
noncomputable def topForm (η e1 e2 d1 d2 : ℝ) : ℝ :=
  2 * η * (e1 * d1 + e2 * d2 + (e1 + e2) * (d1 + d2))

/-- The closure stresses (`sigmah_closure` without the load) produce `topForm`. -/
theorem topForm_eq_stress (η e1 e2 d1 d2 dz : ℝ) :
    (tauh η e1 (e1 + e2) (-(e1 + e2)) - pTopC η (e1 + e2) 0 dz 0 0) * d1 +
      (tauh η e2 (e1 + e2) (-(e1 + e2)) - pTopC η (e1 + e2) 0 dz 0 0) * d2
      = topForm η e1 e2 d1 d2 := by
  rw [sigmah_closure, sigmah_closure]; unfold topForm load; ring

/-- `topForm` is the BC-off cell form evaluated at the strain rates the closure produces,
`ezz = -(exx + eyy)`; the penalty drops out because that cell is divergence-free. -/
theorem cellForm_top (η γ e1 e2 d1 d2 : ℝ) :
    cellForm η γ e1 e2 (-(e1 + e2)) d1 d2 (-(d1 + d2)) = topForm η e1 e2 d1 d2 := by
  unfold cellForm topForm; ring

/-- 2D: the third component is the vertical one. -/
theorem cellForm_top_2D (η γ e d : ℝ) : cellForm η γ e (-e) 0 d (-d) 0 = topForm η e 0 d 0 := by
  unfold cellForm topForm; ring

theorem topForm_symm (η e1 e2 d1 d2 : ℝ) : topForm η e1 e2 d1 d2 = topForm η d1 d2 e1 e2 := by
  unfold topForm; ring

theorem topForm_nonneg {η : ℝ} (hη : 0 ≤ η) (e1 e2 : ℝ) : 0 ≤ topForm η e1 e2 e1 e2 := by
  rw [← cellForm_top η 0]; exact cellForm_nonneg hη le_rfl _ _ _

/-! #### Surface shear and symmetry

Top row of a 2D grid with uniform spacing. `tauB` is the shear stress on the vertex row at the
bottom of the top cells, at the x-face of `vx`; `vxB` is the `Vx` one row below, `vzbE` and `vzbW`
the `Vz` below the top cells east and west of that face. Both momentum rows are weighted by
`dx dz`, so symmetry means equal coefficients. -/

noncomputable def tauB (ηb dx dz vx vxB vzbE vzbW : ℝ) : ℝ :=
  ηb * ((vx - vxB) / dz + (vzbE - vzbW) / dx)

/-- Surface shear with the free-slip ghost `∂Vx/∂z = 0`: `ηs ∂Vz_top/∂x` with `Vz_top` from the
closure. -/
noncomputable def tauSMirror (ηs dx dz vzbE divhE vzbW divhW : ℝ) : ℝ :=
  ηs * (vzTopC vzbE divhE dz - vzTopC vzbW divhW dz) / dx

/-- Mirror ghost: coefficient of `vzbE` in the shear part `(τs - τb)/dz` of the `Vx` row. -/
theorem rowX_mirror_vzb {ηs ηb dx dz : ℝ} (hdx : dx ≠ 0) (hdz : dz ≠ 0)
    (vx vxB vzbE vzbW divhE divhW t : ℝ) :
    (tauSMirror ηs dx dz (vzbE + t) divhE vzbW divhW - tauB ηb dx dz vx vxB (vzbE + t) vzbW) / dz -
      (tauSMirror ηs dx dz vzbE divhE vzbW divhW - tauB ηb dx dz vx vxB vzbE vzbW) / dz
      = (ηs - ηb) / (dx * dz) * t := by
  unfold tauSMirror tauB vzTopC; field_simp; ring

/-- Zero surface shear: the same coefficient is `-ηb / (dx dz)`. -/
theorem rowX_zero_vzb {ηb dx dz : ℝ} (hdx : dx ≠ 0) (hdz : dz ≠ 0) (vx vxB vzbE vzbW t : ℝ) :
    (0 - tauB ηb dx dz vx vxB (vzbE + t) vzbW) / dz - (0 - tauB ηb dx dz vx vxB vzbE vzbW) / dz
      = -ηb / (dx * dz) * t := by
  unfold tauB; field_simp; ring

/-- The `Vz` row below the top cell east of the face, `(τb(east face) - τb)/dx + …`: the
coefficient of `vx` is `-ηb / (dx dz)`, equal to `rowX_zero_vzb` and different from
`rowX_mirror_vzb` unless `ηs = 0`. -/
theorem rowZ_vx {ηb dx dz : ℝ} (hdx : dx ≠ 0) (hdz : dz ≠ 0) (τE vx vxB vzbE vzbW t : ℝ) :
    (τE - tauB ηb dx dz (vx + t) vxB vzbE vzbW) / dx - (τE - tauB ηb dx dz vx vxB vzbE vzbW) / dx
      = -ηb / (dx * dz) * t := by
  unfold tauB; field_simp; ring

theorem mirror_symmetric_iff {ηs ηb dx dz : ℝ} (hdx : dx ≠ 0) (hdz : dz ≠ 0) :
    (ηs - ηb) / (dx * dz) = -ηb / (dx * dz) ↔ ηs = 0 := by
  rw [div_left_inj₀ (mul_ne_zero hdx hdz)]
  constructor <;> intro h <;> linarith

/-! #### DYREL with per-node pseudo-time steps -/

section Nodes

variable {n : Type*} [Fintype n] [DecidableEq n]

open Finset

omit [DecidableEq n] in
/-- Gershgorin for the quadratic form of a symmetric matrix: `xᵀAx ≤ Σ_k (Σ_j |A_kj|) x_k²`. -/
theorem quad_le_rowsum (A : Matrix n n ℝ) (hsym : ∀ k j, A k j = A j k) (x : n → ℝ) :
    ∑ k, ∑ j, x k * A k j * x j ≤ ∑ k, (∑ j, |A k j|) * x k ^ 2 := by
  have h : ∀ k j, x k * A k j * x j ≤ |A k j| * x k ^ 2 / 2 + |A j k| * x j ^ 2 / 2 := fun k j => by
    have h2 : |x k * x j| ≤ (x k ^ 2 + x j ^ 2) / 2 :=
      abs_le.mpr ⟨by nlinarith [sq_nonneg (x k + x j)], by nlinarith [sq_nonneg (x k - x j)]⟩
    calc x k * A k j * x j ≤ |A k j * (x k * x j)| := by rw [show x k * A k j * x j = A k j * (x k * x j) by ring]; exact le_abs_self _
      _ ≤ |A k j| * ((x k ^ 2 + x j ^ 2) / 2) := by rw [abs_mul]; exact mul_le_mul_of_nonneg_left h2 (abs_nonneg _)
      _ = _ := by rw [hsym k j]; ring
  calc _ ≤ ∑ k, ∑ j, (|A k j| * x k ^ 2 / 2 + |A j k| * x j ^ 2 / 2) :=
        sum_le_sum fun k _ => sum_le_sum fun j _ => h k j
    _ = _ := by
        simp only [sum_add_distrib]
        rw [sum_comm (f := fun k j => |A j k| * x j ^ 2 / 2)]
        simp only [← sum_add_distrib, sum_mul]
        exact sum_congr rfl fun k _ => sum_congr rfl fun j _ => by ring

/-- DYREL contracts every mode of a symmetric positive definite operator `A` with per-node damping
`c k > 0` and the per-node step `dτ k = 2 CFL / √λ_k` of `_update_dτV_α_β!`, where
`λ_k = Σ_j B k j / D k` and `B` bounds `|A|` entrywise. A mode `(w, v)` with multiplier `z` solves
the per-node update `w ← α w - (A v) / D`, `v ← v + β dτ w`. -/
theorem dyrel_nodes_stable (A : Matrix n n ℝ) (hsym : ∀ k j, A k j = A j k)
    (hpos : ∀ x : n → ℝ, x ≠ 0 → 0 < ∑ k, ∑ j, x k * A k j * x j) (B : n → n → ℝ)
    (hAB : ∀ k j, |A k j| ≤ B k j) (D c dτ : n → ℝ) (hD : ∀ k, 0 < D k) (hc : ∀ k, 0 < c k)
    {CFL : ℝ} (h0 : 0 < CFL) (h1 : CFL < 1)
    (hdτ : ∀ k, dτ k = 2 * CFL / √((∑ j, B k j) / D k)) {z : ℂ} {w v : n → ℂ}
    (hne : w ≠ 0 ∨ v ≠ 0)
    (hw : ∀ k, z * w k = Dyrel.α (c k) (dτ k) * w k - (∑ j, (A k j : ℂ) * v j) / (D k : ℂ))
    (hv : ∀ k, z * v k = v k + (Dyrel.β (c k) (dτ k) * dτ k : ℝ) * (z * w k)) : ‖z‖ < 1 := by
  -- Row bounds: `R_k dτ_k² < 4 D_k` with `R_k = Σ_j |A_kj|`.
  have hlam : ∀ k, 0 < (∑ j, B k j) / D k := fun k => by
    have hk := hpos (Pi.single k 1) (by simp)
    simp [Pi.single_apply] at hk
    exact div_pos (lt_of_lt_of_le (hk.trans_le ((le_abs_self _).trans (hAB k k)))
      (single_le_sum (fun j _ => (abs_nonneg _).trans (hAB k j)) (mem_univ k))) (hD k)
  have hpdτ : ∀ k, 0 < dτ k := fun k => by rw [hdτ]; have := hlam k; positivity
  have hR : ∀ k, (∑ j, |A k j|) * dτ k ^ 2 < 4 * D k := fun k => by
    have h := Dyrel.cfl_condition (hlam k) le_rfl h0 h1
    rw [← hdτ, div_mul_eq_mul_div, div_lt_iff₀ (hD k)] at h
    nlinarith [sum_le_sum fun j (_ : j ∈ univ) => hAB k j, pow_pos (hpdτ k) 2]
  -- Node coefficients: `b = β dτ`, `p = D / b`, and `|α| < 1`.
  set b : n → ℝ := fun k => Dyrel.β (c k) (dτ k) * dτ k
  set a : n → ℝ := fun k => Dyrel.α (c k) (dτ k)
  have hb : ∀ k, 0 < b k := fun k => by
    have := hc k; have := hpdτ k; simp only [b, Dyrel.β]; positivity
  have ha : ∀ k, |a k| < 1 := fun k => by
    have := mul_pos (hc k) (hpdτ k)
    simp only [a, Dyrel.α]; rw [abs_lt, lt_div_iff₀ (by linarith), div_lt_iff₀ (by linarith)]
    constructor <;> linarith
  have hpa : ∀ k, D k / b k * (2 + 2 * a k) = 4 * D k / dτ k ^ 2 := fun k => by
    have := mul_pos (hc k) (hpdτ k); have := hpdτ k; have := hc k
    have : 2 + c k * dτ k ≠ 0 := by positivity
    have : 2 + dτ k * c k ≠ 0 := by positivity
    simp only [a, b, Dyrel.α, Dyrel.β]; field_simp; ring
  by_cases hv0 : v = 0
  · subst hv0
    obtain ⟨k, hk⟩ := Function.ne_iff.mp (hne.resolve_right (not_not.mpr rfl))
    have := hv k
    simp only [Pi.zero_apply, mul_zero, zero_add] at this
    have hz : z * w k = 0 := (mul_eq_zero.mp this.symm).resolve_left (by exact_mod_cast (hb k).ne')
    simp [(mul_eq_zero.mp hz).resolve_right hk]
  -- Pair each node equation with `conj v_k`.
  set nsq : n → ℝ := fun k => Complex.normSq (v k)
  set re : n → ℝ := fun k => (v k).re
  set im : n → ℝ := fun k => (v k).im
  set κ := ∑ k, ∑ j, re k * A k j * re j + ∑ k, ∑ j, im k * A k j * im j
  have hnode : ∀ k, ((D k / b k : ℝ) : ℂ) * (z - 1) * (z - a k) * v k +
      z * ∑ j, (A k j : ℂ) * v j = 0 := fun k => by
    have hDk : (D k : ℂ) ≠ 0 := by exact_mod_cast (hD k).ne'
    have hbk : (b k : ℂ) ≠ 0 := by exact_mod_cast (hb k).ne'
    have e := hw k; have f := hv k
    change z * w k = (a k : ℂ) * w k - _ at e
    change z * v k = v k + (b k : ℂ) * (z * w k) at f
    push_cast
    field_simp at e ⊢
    linear_combination (D k * (z - a k)) * f + (b k * z) * e
  have hκ : ∑ k, (starRingEnd ℂ) (v k) * ∑ j, (A k j : ℂ) * v j = (κ : ℂ) := by
    apply Complex.ext
    · simp only [κ, Complex.re_sum, Complex.mul_re, Complex.mul_im, Complex.conj_re,
        Complex.conj_im, Complex.ofReal_re, Complex.ofReal_im, zero_mul, sub_zero,
        add_zero, mul_sum, ← sum_add_distrib, re, im]
      exact sum_congr rfl fun k _ => sum_congr rfl fun j _ => by ring
    · have hs : ∑ k, ∑ j, (v k).re * (A k j * (v j).im) = ∑ k, ∑ j, (v k).im * (A k j * (v j).re) := by
        rw [sum_comm]; exact sum_congr rfl fun k _ => sum_congr rfl fun j _ => by rw [hsym]; ring
      simp only [Complex.im_sum, Complex.mul_im, Complex.mul_re, Complex.conj_re, Complex.conj_im,
        Complex.ofReal_re, Complex.ofReal_im, zero_mul, add_zero, sub_zero,
        mul_sum]
      rw [show (0 : ℝ) = ∑ k, ∑ j, (v k).re * (A k j * (v j).im) -
          ∑ k, ∑ j, (v k).im * (A k j * (v j).re) by rw [hs, sub_self], ← sum_sub_distrib]
      exact sum_congr rfl fun k _ => by
        rw [← sum_sub_distrib]; exact sum_congr rfl fun j _ => by ring
  set P2 := ∑ k, D k / b k * nsq k
  set P1 := ∑ k, D k / b k * (1 + a k) * nsq k
  set P0 := ∑ k, D k / b k * a k * nsq k
  have hfirst : ∑ k, (starRingEnd ℂ) (v k) * (((D k / b k : ℝ) : ℂ) * (z - 1) * (z - a k) * v k) =
      (P2 : ℂ) * z ^ 2 - (P1 : ℂ) * z + (P0 : ℂ) := by
    simp only [P2, P1, P0, nsq]; push_cast
    rw [sum_mul, sum_mul, ← sum_sub_distrib, ← sum_add_distrib]
    exact sum_congr rfl fun k _ => by rw [Complex.normSq_eq_conj_mul_self]; ring
  have hquad : (P2 : ℂ) * z ^ 2 - ((P1 - κ : ℝ) : ℂ) * z + (P0 : ℂ) = 0 := by
    have hsum : ∑ k, (starRingEnd ℂ) (v k) * (((D k / b k : ℝ) : ℂ) * (z - 1) * (z - a k) * v k +
        z * ∑ j, (A k j : ℂ) * v j) = 0 := sum_eq_zero fun k _ => by rw [hnode k, mul_zero]
    rw [show ∑ k, (starRingEnd ℂ) (v k) * (((D k / b k : ℝ) : ℂ) * (z - 1) * (z - a k) * v k +
        z * ∑ j, (A k j : ℂ) * v j) = ∑ k, (starRingEnd ℂ) (v k) *
          (((D k / b k : ℝ) : ℂ) * (z - 1) * (z - a k) * v k) +
        z * ∑ k, (starRingEnd ℂ) (v k) * ∑ j, (A k j : ℂ) * v j by
      rw [mul_sum, ← sum_add_distrib]; exact sum_congr rfl fun k _ => by ring, hfirst, hκ] at hsum
    push_cast
    linear_combination hsum
  -- Jury.
  obtain ⟨k₀, hk₀⟩ := Function.ne_iff.mp hv0
  have hn0 : 0 < nsq k₀ := Complex.normSq_pos.mpr hk₀
  have hn : ∀ k, 0 ≤ nsq k := fun k => Complex.normSq_nonneg _
  have hp : ∀ k, 0 < D k / b k := fun k => div_pos (hD k) (hb k)
  have hP2 : 0 < P2 := sum_pos' (fun k _ => mul_nonneg (hp k).le (hn k))
    ⟨k₀, mem_univ _, mul_pos (hp k₀) hn0⟩
  have hnsq : ∀ k, nsq k = re k ^ 2 + im k ^ 2 := fun k => by
    simp only [nsq, re, im, Complex.normSq_apply]; ring
  have hκpos : 0 < κ := by
    have hq : ∀ x : n → ℝ, 0 ≤ ∑ k, ∑ j, x k * A k j * x j := fun x => by
      by_cases hx : x = 0
      · simp [hx]
      · exact (hpos x hx).le
    rcases (show re ≠ 0 ∨ im ≠ 0 by
      by_contra h; push Not at h
      exact hv0 (funext fun k => Complex.ext (congrFun h.1 k) (congrFun h.2 k))) with h | h
    · linarith [hpos re h, hq im]
    · linarith [hpos im h, hq re]
  have hκle : κ < P2 + P1 + P0 := by
    have h4 : ∑ k, (∑ j, |A k j|) * nsq k < P2 + P1 + P0 := by
      simp only [P2, P1, P0, ← sum_add_distrib]
      have hRk : ∀ k, ∑ j, |A k j| < D k / b k * (2 + 2 * a k) := fun k => by
        rw [hpa, lt_div_iff₀ (pow_pos (hpdτ k) 2)]; exact hR k
      have e : ∀ k, D k / b k * nsq k + D k / b k * (1 + a k) * nsq k + D k / b k * a k * nsq k =
          D k / b k * (2 + 2 * a k) * nsq k := fun k => by ring
      refine sum_lt_sum (fun k _ => ?_) ⟨k₀, mem_univ _, ?_⟩
      · rw [e]; exact mul_le_mul_of_nonneg_right (hRk k).le (hn k)
      · rw [e]; exact mul_lt_mul_of_pos_right (hRk k₀) hn0
    have := quad_le_rowsum A hsym re
    have := quad_le_rowsum A hsym im
    simp only [hnsq, mul_add, sum_add_distrib] at h4
    linarith
  refine Dyrel.jury (T := (P1 - κ) / P2) (D := P0 / P2) ?_ ?_ ?_ ?_
  · rw [abs_div, abs_of_pos hP2, div_lt_one hP2]
    refine (abs_sum_le_sum_abs _ _).trans_lt (sum_lt_sum (fun k _ => ?_) ⟨k₀, mem_univ _, ?_⟩)
    · rw [abs_mul, abs_mul, abs_of_pos (hp k), abs_of_nonneg (hn k)]
      exact mul_le_mul_of_nonneg_right (mul_le_of_le_one_right (hp k).le (ha k).le) (hn k)
    · rw [abs_mul, abs_mul, abs_of_pos (hp k₀), abs_of_nonneg (hn k₀)]
      exact mul_lt_mul_of_pos_right (mul_lt_of_lt_one_right (hp k₀) (ha k₀)) hn0
  · have : P2 - P1 + P0 = 0 := by
      simp only [P2, P1, P0, ← sum_sub_distrib, ← sum_add_distrib]
      exact sum_eq_zero fun k _ => by ring
    rw [show 1 - (P1 - κ) / P2 + P0 / P2 = (P2 - P1 + P0 + κ) / P2 by field_simp; ring, this,
      zero_add]
    exact div_pos hκpos hP2
  · rw [show 1 + (P1 - κ) / P2 + P0 / P2 = (P2 + P1 + P0 - κ) / P2 by field_simp; ring]
    exact div_pos (by linarith) hP2
  · have hP2c : (P2 : ℂ) ≠ 0 := by exact_mod_cast hP2.ne'
    push_cast at hquad ⊢
    field_simp
    linear_combination hquad

end Nodes

/-! #### Entries of a top-row closure row against the production Gershgorin entries

`s` is the positive spacing factor the entry and its production counterpart share. A top-row `Vx`
row of `_Gershgorin_Stokes2D_SchurComplement!` / `3D` uses, per adjacent top cell with viscosity
`η` and penalty `γ`, the normal entry `(γ + 4η/3) s` (closure: `4η s`), the entry of each `Vy` of
that cell's top layer `|γ - 2η/3 + ηe| s` with `ηe` the shear viscosity of the edge it shares
(closure, 3D: `(2η + ηe) s`), and the entry of each `Vz` below the cell
`|γ - 2η/3 + ηe| s` (closure: `ηe s`; in 2D this is the `Vy` below). The entries of the eliminated
`Vz_top` and of the surface vertices are zero under the closure; every other entry is unchanged. -/

theorem normal_entry_le {η γ s : ℝ} (hη : 0 ≤ η) (hγ : 8 / 3 * η ≤ γ) (hs : 0 ≤ s) :
    |4 * η * s| ≤ |(γ + 4 / 3 * η) * s| := by
  rw [abs_of_nonneg (by positivity), abs_of_nonneg (mul_nonneg (by linarith) hs)]
  exact mul_le_mul_of_nonneg_right (by linarith) hs

theorem cross_entry_le {η γ ηe s : ℝ} (hη : 0 ≤ η) (hηe : 0 ≤ ηe) (hγ : 8 / 3 * η ≤ γ)
    (hs : 0 ≤ s) : |(2 * η + ηe) * s| ≤ |(γ - 2 / 3 * η + ηe) * s| := by
  rw [abs_of_nonneg (by positivity), abs_of_nonneg (mul_nonneg (by linarith) hs)]
  exact mul_le_mul_of_nonneg_right (by linarith) hs

theorem shear_entry_le {η γ ηe s : ℝ} (hηe : 0 ≤ ηe) (hγ : 2 / 3 * η ≤ γ) (hs : 0 ≤ s) :
    |ηe * s| ≤ |(γ - 2 / 3 * η + ηe) * s| := by
  rw [abs_of_nonneg (by positivity), abs_of_nonneg (mul_nonneg (by linarith) hs)]
  exact mul_le_mul_of_nonneg_right (by linarith) hs

/-- Production absolute row sum (`Cxx + Cxy` of `_Gershgorin_Stokes2D_SchurComplement!`) of a
top-row `Vx` row on a uniform grid, both adjacent cells with `η`, `γ`; `ηN`, `ηS` are the surface
and lower vertex viscosities. -/
noncomputable def prodRow2D (η γ ηN ηS dx dy : ℝ) : ℝ :=
  2 * (ηN / dy ^ 2 + ηS / dy ^ 2 + 2 * ((γ + 4 / 3 * η) / dx ^ 2)) +
    (2 * |γ - 2 / 3 * η + ηN| + 2 * |γ - 2 / 3 * η + ηS|) / (dx * dy)

/-- Absolute row sum of the same row under the closure with zero surface shear. -/
noncomputable def closureRow2D (η ηS dx dy : ℝ) : ℝ :=
  2 * (ηS / dy ^ 2 + 2 * (4 * η / dx ^ 2)) + 2 * ηS / (dx * dy)

/-- `γ = 2η` does not suffice: with `η = ηN = ηS = 1`, `dx = 1`, `dy = 4` the closure row sum
`133/8` exceeds the production estimate `191/12`. -/
theorem two_eta_insufficient : prodRow2D 1 2 1 1 1 4 < closureRow2D 1 1 1 4 := by
  unfold prodRow2D closureRow2D
  rw [abs_of_pos (by norm_num : (0 : ℝ) < 2 - 2 / 3 * 1 + 1)]
  norm_num

/-- At `γ = 8η/3` the same row is covered. -/
theorem eight_thirds_covers : closureRow2D 1 1 1 4 ≤ prodRow2D 1 (8 / 3) 1 1 1 4 := by
  unfold prodRow2D closureRow2D
  rw [abs_of_pos (by norm_num : (0 : ℝ) < 8 / 3 - 2 / 3 * 1 + 1)]
  norm_num

end JustRelax.FreeSurface
