module

public import Mathlib.Analysis.Complex.Basic
public import Mathlib.Data.Matrix.Mul
public import Mathlib.Algebra.Order.BigOperators.Group.Finset
public import Mathlib.Tactic.FinCases
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Ring
public import Mathlib.Tactic.Linarith

@[expose] public section

/-!
# Fused residual and velocity update

A pass over the nodes that computes the residual of a node and updates its velocity:

    R = (f - A V) / D,   w ← α w + R,   V ← V + β dτ w.

The stresses and pressures are assembled before the pass, so they belong to the old velocity. The
horizontal free-surface term `θΔt Vₕ·∇ₕ(ρg)` of the vertical momentum rows reads the velocity
itself, and an entry it reads may already hold the new value. Which entries do depends on the order
of the loop. This is why `compute_DR_residual_update_V!` (`src/DYREL/velocity_kernels.jl`) leaves the
horizontal velocities unchanged when the stabilization is on: `update_horizontal_V!` adds their
increments after the pass, which gives the mask `exact` below.

The unknowns are split into the horizontal velocities `X` (in 3D both components) and the vertical
velocity `Y`. `E` is the matrix of the horizontal free-surface term and `κ = β dτ`. A mask
`fresh i j` says that the vertical row `i` reads the new value of the horizontal entry `j`. It
depends on the row: an entry is old for the rows visited before it and new for the others. A mask
`fun _ j => j ∉ S` with one set `S` for all rows is a special case. The exact iteration has the mask
`exact`, all entries old.

* `fixed_iff_exact`, `fixed_iff_solution`, `limit_is_solution`: the solution does not depend on the
  mask.
* `resY_sub_exact`, `resY_error_le`: the error of the reported residual.
* `sweeps_differ`: two loop orders give different iterates.

Convergence of the masked iteration is not proved. Prescribed velocities are not modeled.
-/

namespace JustRelax.FusedUpdate

open Matrix Finset

variable {X Y 𝕜 : Type*} [Fintype X] [Fintype Y]

/-- Matrices, loads, diagonals and per-node coefficients. -/
structure System (X Y 𝕜 : Type*) where
  /-- momentum operator without the horizontal free-surface term -/
  Axx : Matrix X X 𝕜
  Axy : Matrix X Y 𝕜
  Ayx : Matrix Y X 𝕜
  Ayy : Matrix Y Y 𝕜
  /-- horizontal free-surface term of the vertical rows -/
  E : Matrix Y X 𝕜
  fx : X → 𝕜
  fy : Y → 𝕜
  Dx : X → 𝕜
  Dy : Y → 𝕜
  αx : X → 𝕜
  αy : Y → 𝕜
  /-- `β dτ` -/
  κx : X → 𝕜
  κy : Y → 𝕜

/-- The rates `dVdτ` and the velocities. -/
@[ext] structure State (X Y 𝕜 : Type*) where
  wx : X → 𝕜
  wy : Y → 𝕜
  x : X → 𝕜
  y : Y → 𝕜

/-- Every row reads old values. -/
def exact : Y → X → Bool := fun _ _ => false

section Field

variable [Field 𝕜] (p : System X Y 𝕜) (fresh : Y → X → Bool) (s : State X Y 𝕜)

/-- Residual of the horizontal rows. -/
def resX (i : X) : 𝕜 := (p.fx i - (p.Axx *ᵥ s.x) i - (p.Axy *ᵥ s.y) i) / p.Dx i

/-- New rate of the horizontal rows. -/
def wx' (i : X) : 𝕜 := p.αx i * s.wx i + resX p s i

/-- New horizontal velocity. -/
def x' (i : X) : 𝕜 := s.x i + p.κx i * wx' p s i

/-- The horizontal velocity that the vertical row `i` reads. -/
def read (i : Y) (j : X) : 𝕜 := if fresh i j then x' p s j else s.x j

/-- Residual of the vertical rows, as the pass computes and stores it. -/
def resY (i : Y) : 𝕜 :=
  (p.fy i - (p.Ayx *ᵥ s.x) i - (p.Ayy *ᵥ s.y) i + ∑ j, p.E i j * read p fresh s i j) / p.Dy i

/-- New rate of the vertical rows. -/
def wy' (i : Y) : 𝕜 := p.αy i * s.wy i + resY p fresh s i

/-- One pass. -/
def step : State X Y 𝕜 where
  wx := wx' p s
  wy := wy' p fresh s
  x := x' p s
  y := fun i => s.y i + p.κy i * wy' p fresh s i

/-- `V` solves the momentum equations. -/
def Solves (x : X → 𝕜) (y : Y → 𝕜) : Prop :=
  p.Axx *ᵥ x + p.Axy *ᵥ y = p.fx ∧ p.Ayx *ᵥ x + p.Ayy *ᵥ y - p.E *ᵥ x = p.fy

theorem resY_exact (i : Y) : resY p exact s i =
    (p.fy i - (p.Ayx *ᵥ s.x) i - (p.Ayy *ᵥ s.y) i + (p.E *ᵥ s.x) i) / p.Dy i := by
  simp [resY, read, exact, mulVec, dotProduct]

/-- **Error of the reported residual.** The vertical residual of the pass minus the residual of the
velocity before the update is `E` applied to the increments `β dτ w` of the entries that were read
new, over `D`. -/
theorem resY_sub_exact (i : Y) : resY p fresh s i - resY p exact s i =
    (∑ j, if fresh i j then p.E i j * (p.κx j * wx' p s j) else 0) / p.Dy i := by
  rw [resY, resY, ← sub_div, add_sub_add_left_eq_sub, ← sum_sub_distrib]
  congr 1
  refine sum_congr rfl fun j _ => ?_
  by_cases h : fresh i j <;> simp [read, exact, h, x', mul_add]

/-- The same with one set `S` of old entries for all rows: `E (V_new - V_old) / D` with the
increment restricted to the complement of `S`. -/
theorem resY_sub_exact_set (S : Finset X) [DecidableEq X] (i : Y) :
    resY p (fun _ j => decide (j ∉ S)) s i - resY p exact s i =
      (p.E *ᵥ fun j => if j ∈ S then 0 else (step p exact s).x j - s.x j) i / p.Dy i := by
  rw [resY_sub_exact, mulVec, dotProduct]
  congr 1
  refine sum_congr rfl fun j _ => ?_
  by_cases h : j ∈ S <;> simp [h, step, x']

/-- The horizontal velocities of the two iterations agree after one pass, and the vertical ones
differ by `β dτ` times the error of the residual. -/
theorem step_sub_exact : (step p fresh s).x = (step p exact s).x ∧
    ∀ i, (step p fresh s).y i - (step p exact s).y i =
      p.κy i * (resY p fresh s i - resY p exact s i) :=
  ⟨rfl, fun i => by simp only [step, wy']; ring⟩

/-- If a pass leaves the horizontal velocity unchanged, the mask has no effect on it. -/
theorem step_eq_exact (h : x' p s = s.x) : step p fresh s = step p exact s := by
  have : resY p fresh s = resY p exact s := by
    funext i; simp [resY, read, h]
  ext i <;> simp [step, wy', this]

/-- **Fixed points.** For every mask the pass and the exact iteration have the same fixed points.
-/
theorem fixed_iff_exact : step p fresh s = s ↔ step p exact s = s := by
  constructor <;> intro h
  · rwa [← step_eq_exact p fresh s (congrArg State.x h)]
  · rwa [step_eq_exact p fresh s (congrArg State.x h)]

/-- **The fixed points are the solutions** of the momentum equations, with zero rate. -/
theorem fixed_iff_solution (hDx : ∀ i, p.Dx i ≠ 0) (hDy : ∀ i, p.Dy i ≠ 0) (hx : ∀ i, p.κx i ≠ 0)
    (hy : ∀ i, p.κy i ≠ 0) :
    step p fresh s = s ↔ s.wx = 0 ∧ s.wy = 0 ∧ Solves p s.x s.y := by
  rw [fixed_iff_exact]
  constructor
  · intro h
    have h1 : wx' p s = s.wx := congrArg State.wx h
    have h2 : wy' p exact s = s.wy := congrArg State.wy h
    have w1 : wx' p s = 0 := funext fun i => by
      have : s.x i + p.κx i * wx' p s i = s.x i := congrFun (congrArg State.x h) i
      simpa [hx i] using this
    have w2 : wy' p exact s = 0 := funext fun i => by
      have : s.y i + p.κy i * wy' p exact s i = s.y i := congrFun (congrArg State.y h) i
      simpa [hy i] using this
    have z1 : s.wx = 0 := h1 ▸ w1
    have z2 : s.wy = 0 := h2 ▸ w2
    refine ⟨z1, z2, funext fun i => ?_, funext fun i => ?_⟩
    · have := congrFun w1 i
      simp only [wx', z1, resX, Pi.zero_apply, mul_zero, zero_add, div_eq_zero_iff, hDx i,
        or_false] at this
      simp only [Pi.add_apply]
      linear_combination -this
    · have := congrFun w2 i
      simp only [wy', z2, resY_exact, Pi.zero_apply, mul_zero, zero_add, div_eq_zero_iff, hDy i,
        or_false] at this
      simp only [Pi.add_apply, Pi.sub_apply]
      linear_combination -this
  · rintro ⟨z1, z2, e1, e2⟩
    have r1 : wx' p s = 0 := funext fun i => by
      simp [wx', z1, resX, ← e1]
    have r2 : wy' p exact s = 0 := funext fun i => by
      rw [wy', z2, resY_exact, ← e2]
      simp only [Pi.add_apply, Pi.sub_apply, Pi.zero_apply]
      ring
    ext i
    · simp [step, r1, z1]
    · simp [step, r2, z2]
    · simp [step, x', r1]
    · simp [step, r2]

end Field

section Bound

variable [Field 𝕜] [LinearOrder 𝕜] [IsStrictOrderedRing 𝕜]

/-- **Bound.** The error of the reported residual is at most the row sum of `|E|` over `D` times the
largest velocity increment of the pass. -/
theorem resY_error_le (p : System X Y 𝕜) (fresh : Y → X → Bool) (s : State X Y 𝕜) {B : 𝕜}
    (hB : ∀ j, |p.κx j * wx' p s j| ≤ B) (i : Y) :
    |resY p fresh s i - resY p exact s i| ≤ (∑ j, |p.E i j|) / |p.Dy i| * B := by
  rw [resY_sub_exact, abs_div, div_mul_eq_mul_div, sum_mul]
  refine div_le_div_of_nonneg_right ((abs_sum_le_sum_abs _ _).trans (sum_le_sum fun j _ => ?_))
    (abs_nonneg _)
  have hB0 : 0 ≤ B := (abs_nonneg _).trans (hB j)
  split_ifs
  · rw [abs_mul]; exact mul_le_mul_of_nonneg_left (hB j) (abs_nonneg _)
  · rw [abs_zero]; positivity

end Bound

section Limit

open Filter Topology

/-- The iterates, with a mask that may change from pass to pass. -/
def run [Field 𝕜] (p : System X Y 𝕜) (fresh : ℕ → Y → X → Bool) (s : State X Y 𝕜) :
    ℕ → State X Y 𝕜
  | 0 => s
  | k + 1 => step p (fresh k) (run p fresh s k)

theorem tendsto_mulVec {Z W : Type*} [Fintype W] (A : Matrix Z W ℝ) {g : ℕ → W → ℝ} {l : W → ℝ}
    (h : ∀ j, Tendsto (fun k => g k j) atTop (𝓝 (l j))) (i : Z) :
    Tendsto (fun k => (A *ᵥ g k) i) atTop (𝓝 ((A *ᵥ l) i)) := by
  simp only [mulVec, dotProduct]
  exact tendsto_finsetSum _ fun j _ => (h j).const_mul (A i j)

/-- **Limits are solutions.** If the velocities of the pass converge, for any sequence of masks,
their limit solves the momentum equations. -/
theorem limit_is_solution (p : System X Y ℝ) (fresh : ℕ → Y → X → Bool) (s : State X Y ℝ)
    (hDx : ∀ i, p.Dx i ≠ 0) (hDy : ∀ i, p.Dy i ≠ 0) (hx : ∀ i, p.κx i ≠ 0) (hy : ∀ i, p.κy i ≠ 0)
    {x : X → ℝ} {y : Y → ℝ} (lx : Tendsto (fun k => (run p fresh s k).x) atTop (𝓝 x))
    (ly : Tendsto (fun k => (run p fresh s k).y) atTop (𝓝 y)) : Solves p x y := by
  have hs : ∀ k, run p fresh s (k + 1) = step p (fresh k) (run p fresh s k) := fun _ => rfl
  generalize run p fresh s = g at lx ly hs
  have cx := tendsto_pi_nhds.mp lx
  have cy := tendsto_pi_nhds.mp ly
  -- the rates vanish in the limit
  have wx1 : ∀ i, Tendsto (fun k => wx' p (g k) i) atTop (𝓝 0) := fun i => by
    have h := (((cx i).comp (tendsto_add_atTop_nat 1)).sub (cx i)).div_const (p.κx i)
    rw [sub_self, zero_div] at h
    refine h.congr fun k => ?_
    simp only [Function.comp, hs, step, x']
    field_simp [hx i]
    ring
  have wy1 : ∀ i, Tendsto (fun k => wy' p (fresh k) (g k) i) atTop (𝓝 0) := fun i => by
    have h := (((cy i).comp (tendsto_add_atTop_nat 1)).sub (cy i)).div_const (p.κy i)
    rw [sub_self, zero_div] at h
    refine h.congr fun k => ?_
    simp only [Function.comp, hs, step]
    field_simp [hy i]
    ring
  have wx0 : ∀ i, Tendsto (fun k => (g k).wx i) atTop (𝓝 0) := fun i =>
    (tendsto_add_atTop_iff_nat 1).mp ((wx1 i).congr fun k => by rw [hs]; rfl)
  have wy0 : ∀ i, Tendsto (fun k => (g k).wy i) atTop (𝓝 0) := fun i =>
    (tendsto_add_atTop_iff_nat 1).mp ((wy1 i).congr fun k => by rw [hs]; rfl)
  constructor
  · funext i
    have h1 : Tendsto (fun k => resX p (g k) i) atTop (𝓝 0) := by
      have := (wx1 i).sub ((wx0 i).const_mul (p.αx i))
      simp only [mul_zero, sub_zero] at this
      exact this.congr fun k => by simp [wx']
    have h2 : Tendsto (fun k => resX p (g k) i) atTop
        (𝓝 ((p.fx i - (p.Axx *ᵥ x) i - (p.Axy *ᵥ y) i) / p.Dx i)) := by
      have a := tendsto_mulVec p.Axx cx i
      have b := tendsto_mulVec p.Axy cy i
      unfold resX
      exact ((a.const_sub (p.fx i)).sub b).div_const _
    have := tendsto_nhds_unique h2 h1
    simp only [div_eq_zero_iff, hDx i, or_false] at this
    simp only [Pi.add_apply]
    linear_combination -this
  · funext i
    have h1 : Tendsto (fun k => resY p (fresh k) (g k) i) atTop (𝓝 0) := by
      have := (wy1 i).sub ((wy0 i).const_mul (p.αy i))
      simp only [mul_zero, sub_zero] at this
      exact this.congr fun k => by simp [wy']
    have hr : ∀ j, Tendsto (fun k => read p (fresh k) (g k) i j) atTop (𝓝 (x j)) := by
      intro j
      have h := (cx j).comp (tendsto_add_atTop_nat 1)
      have h' : Tendsto (fun k => x' p (g k) j) atTop (𝓝 (x j)) :=
        h.congr fun k => by simp only [Function.comp, hs]; rfl
      rw [Metric.tendsto_atTop] at h' ⊢
      intro ε hε
      obtain ⟨N₁, h₁⟩ := h' ε hε
      obtain ⟨N₂, h₂⟩ := Metric.tendsto_atTop.mp (cx j) ε hε
      refine ⟨max N₁ N₂, fun k hk => ?_⟩
      unfold read
      split_ifs
      · exact h₁ k (le_of_max_le_left hk)
      · exact h₂ k (le_of_max_le_right hk)
    have h2 : Tendsto (fun k => resY p (fresh k) (g k) i) atTop
        (𝓝 ((p.fy i - (p.Ayx *ᵥ x) i - (p.Ayy *ᵥ y) i + (p.E *ᵥ x) i) / p.Dy i)) := by
      have a := tendsto_mulVec p.Ayx cx i
      have b := tendsto_mulVec p.Ayy cy i
      have c : Tendsto (fun k => ∑ j, p.E i j * read p (fresh k) (g k) i j) atTop
          (𝓝 ((p.E *ᵥ x) i)) := by
        simp only [mulVec, dotProduct]
        exact tendsto_finsetSum _ fun j _ => (hr j).const_mul (p.E i j)
      unfold resY
      exact (((a.const_sub (p.fy i)).sub b).add c).div_const _
    have := tendsto_nhds_unique h2 h1
    simp only [div_eq_zero_iff, hDy i, or_false] at this
    simp only [Pi.add_apply, Pi.sub_apply]
    linear_combination -this

end Limit

section Order

/-! ### Two loop orders

Two loop indices, each holding one horizontal and one vertical unknown, the horizontal one updated
first. Every vertical row reads both horizontal entries. -/

/-- Loop index increasing: row `i` reads new values from the indices `j ≤ i`. -/
def forward : Fin 2 → Fin 2 → Bool := fun i j => decide (j ≤ i)

/-- Loop index decreasing. -/
def backward : Fin 2 → Fin 2 → Bool := fun i j => decide (i ≤ j)

/-- `A = 1`, `E = 1` in every entry, `f = (1, 0)`, no damping history. -/
def example₂ : System (Fin 2) (Fin 2) ℚ where
  Axx := 1
  Axy := 0
  Ayx := 0
  Ayy := 1
  E := fun _ _ => 1
  fx := fun _ => 1
  fy := fun _ => 0
  Dx := fun _ => 1
  Dy := fun _ => 1
  αx := fun _ => 0
  αy := fun _ => 0
  κx := fun _ => 1
  κy := fun _ => 1

/-- The state at rest. -/
def rest : State (Fin 2) (Fin 2) ℚ := ⟨0, 0, 0, 0⟩

/-- **The loop order matters.** From rest, the vertical velocity after one pass is `(0, 0)` for the
exact iteration, `(1, 2)` for an increasing loop and `(2, 1)` for a decreasing one. -/
theorem sweeps_differ :
    (step example₂ exact rest).y = ![0, 0] ∧ (step example₂ forward rest).y = ![1, 2] ∧
      (step example₂ backward rest).y = ![2, 1] := by
  refine ⟨?_, ?_, ?_⟩ <;> funext i <;> fin_cases i <;>
    norm_num [step, wy', resY, read, x', wx', resX, example₂, rest, exact, forward, backward,
      Fin.sum_univ_two, -Finset.sum_boole]

/-- With one set of old entries for all rows, the sets `{0, 1}`, `{0}` and `∅` differ as well. -/
theorem sets_differ :
    (step example₂ (fun _ j => decide (j ∉ ({0, 1} : Finset (Fin 2)))) rest).y = ![0, 0] ∧
      (step example₂ (fun _ j => decide (j ∉ ({0} : Finset (Fin 2)))) rest).y = ![1, 1] ∧
      (step example₂ (fun _ j => decide (j ∉ (∅ : Finset (Fin 2)))) rest).y = ![2, 2] := by
  refine ⟨?_, ?_, ?_⟩ <;> funext i <;> fin_cases i <;>
    norm_num [step, wy', resY, read, x', wx', resX, example₂, rest, Fin.sum_univ_two, -Finset.sum_boole]

/-- The mask of a loop is not of the form `j ∉ S` with one set for all rows. -/
theorem forward_not_set (S : Finset (Fin 2)) : forward ≠ fun _ j => decide (j ∉ S) := by
  intro h
  have h0 := congrFun (congrFun h 0) 1
  have h1 := congrFun (congrFun h 1) 1
  rw [← h1] at h0
  exact absurd h0 (by decide)

end Order

end JustRelax.FusedUpdate
