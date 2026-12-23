module

public import JustRelax.Grid
public import Mathlib.Analysis.Complex.Basic
public import Mathlib.Tactic.IntervalCases
public import Mathlib.Tactic.Positivity

@[expose] public section

/-!
The 2D momentum operator of the DYREL velocity solve as a sum of squares, in exact arithmetic, on
tensor-product nonuniform grids.

The grid has `N + 1` by `M + 1` cells, 0-based as in `JustRelax.Grid`. `u k j` is `Vx` on x-node `k`
and y-cell `j`, `v i l` is `Vy` on x-cell `i` and y-node `l`. The wall-normal velocity vanishes on the
walls. The operator is the linear part of minus the momentum residual of
`compute_DR_residual_update_V!`: old stresses, the pressure `P` and body forces are constant during
the velocity solve.

`Coeffs` holds nonnegative coefficients that already contain the rock fractions `ϕ` and the masks
`m ∈ {0, 1}` of `isvalid_c` and `isvalid_v`, with `ηve` the viscoelastic viscosity:

| Field | Full volume | Variational (`velocity_kernels_VS.jl`) | Diagonal (`Gershgorin_VS.jl`) |
| --- | --- | --- | --- |
| `e i j` | `ηve` of the cell | `m ϕ ηve` | `ϕ ηve` |
| `g i j` | `γ_eff` | `m ϕ² γ_eff` | `ϕ γ_eff` |
| `h i j` | `ηve` of the vertex | `m ϕ ηve` | `ϕ ηve` |
| `c i l` | vertical free-surface term `-θΔt min(∂y(ρg), 0)` | same, with `ϕ ρg` | same |

The last two columns differ, so the diagonal `D` the solver uses is built from its own `Coeffs`,
which bound those of the operator (`Coeffs.Le`).

A wall sets the tangential ghost velocity to `r` times the first interior one: `r = 1` for free slip
and `r = -1` for no slip. `D` uses the same entry for both, so it is not the diagonal of the operator
in a row next to a wall: it is larger for free slip and smaller for no slip.

* `energy`: `⟨w, S A x⟩` is a symmetric form of strain rates of `w` and `x`, with `S` the control
  volumes. `cellForm_self` writes its cell term as squares of functionals of at most four velocities.
* `eigenvalue_le_four`: every eigenvalue of `D⁻¹A` is at most 4.
* `advection_eigenvalue`: the horizontal free-surface term `θΔt Vx ∂x(ρg)` breaks this bound.
-/
namespace JustRelax.Operator

open JustRelax.Grid Finset

/-- Coefficients at cells (`e`, `g`), vertices (`h`) and y-faces (`c`). -/
structure Coeffs where
  e : ℕ → ℕ → ℝ
  g : ℕ → ℕ → ℝ
  h : ℕ → ℕ → ℝ
  c : ℕ → ℕ → ℝ

/-- Every coefficient is nonnegative. -/
structure Coeffs.Nonneg (a : Coeffs) : Prop where
  e : ∀ i j, 0 ≤ a.e i j
  g : ∀ i j, 0 ≤ a.g i j
  h : ∀ i j, 0 ≤ a.h i j
  c : ∀ i j, 0 ≤ a.c i j

/-- Every coefficient of `a` is at most that of `b`. -/
structure Coeffs.Le (a b : Coeffs) : Prop where
  e : ∀ i j, a.e i j ≤ b.e i j
  g : ∀ i j, a.g i j ≤ b.g i j
  h : ∀ i j, a.h i j ≤ b.h i j
  c : ∀ i j, a.c i j ≤ b.c i j

/-- Ghost ratios of the tangential velocity at the west, east, south and north walls. -/
structure Walls where
  w : ℝ
  e : ℝ
  s : ℝ
  n : ℝ

/-- Ghost ratios for which the diagonal of the solver suffices. No slip is `-1`, free slip `1`. -/
def Admissible (r : ℝ) : Prop := -3 ≤ r ∧ r ≤ 1

/-- Transverse derivative at node `j` of cell values `f` on `M + 1` cells, with the ghost ratios `lo`
and `hi`. A ghost node is the mirror image of the first center, one cell width away. -/
noncomputable def dt (y : ℕ → ℝ) (M : ℕ) (lo hi : ℝ) (f : ℕ → ℝ) : ℕ → ℝ
  | 0 => (f 0 - lo * f 0) / width y 0
  | j + 1 => if j = M then (hi * f M - f M) / width y M else (f (j + 1) - f j) / cdist y j

variable (x y : ℕ → ℝ) (N M : ℕ) (r : Walls) (a : Coeffs) (u v : ℕ → ℕ → ℝ)

/-- `∂Vx/∂x` in cell `(i, j)`. -/
noncomputable def ux (i j : ℕ) : ℝ := dxi x (fun k => u k j) i
/-- `∂Vy/∂y` in cell `(i, j)`. -/
noncomputable def vy (i j : ℕ) : ℝ := dxi y (fun l => v i l) j

/-- `τxx - θc` in cell `(i, j)`: twice the viscosity times the deviatoric strain rate, plus the
penalty term. -/
noncomputable def σx (i j : ℕ) : ℝ :=
  2 * a.e i j * (ux x u i j - (ux x u i j + vy y v i j) / 3) +
    a.g i j * (ux x u i j + vy y v i j)

/-- `τyy - θc` in cell `(i, j)`. -/
noncomputable def σy (i j : ℕ) : ℝ :=
  2 * a.e i j * (vy y v i j - (ux x u i j + vy y v i j) / 3) +
    a.g i j * (ux x u i j + vy y v i j)

/-- Twice the shear strain rate at vertex `(i, j)`. -/
noncomputable def shear (i j : ℕ) : ℝ :=
  dt y M r.s r.n (fun l => u i l) j + dt x N r.w r.e (fun k => v k j) i

/-- `τxy` at vertex `(i, j)`. -/
noncomputable def τ (i j : ℕ) : ℝ := a.h i j * shear x y N M r u v i j

/-- Row of `A` for `Vx` at the interior node `k + 1` and cell `j`. -/
noncomputable def rowX (k j : ℕ) : ℝ :=
  -(dxa x (fun i => σx x y a u v i j) k + dxi y (fun l => τ x y N M r a u v (k + 1) l) j)

/-- Row of `A` for `Vy` at the cell `i` and the interior node `l + 1`. -/
noncomputable def rowY (i l : ℕ) : ℝ :=
  -(dxa y (fun j => σy x y a u v i j) l + dxi x (fun k => τ x y N M r a u v k (l + 1)) i) +
    a.c i (l + 1) * v i (l + 1)

/-- Diagonal `Dx` of `_Gershgorin_Stokes2D_SchurComplement!`. The spacing `di.velocity` at a wall is
the width of the wall cell. -/
noncomputable def velDist (y : ℕ → ℝ) (M : ℕ) : ℕ → ℝ
  | 0 => width y 0
  | j + 1 => if j = M then width y M else cdist y j

@[inherit_doc velDist]
noncomputable def diagX (k j : ℕ) : ℝ :=
  a.h (k + 1) (j + 1) / (width y j * velDist y M (j + 1)) +
    a.h (k + 1) j / (width y j * velDist y M j) +
    (a.g (k + 1) j + 4 / 3 * a.e (k + 1) j) / (cdist x k * width x (k + 1)) +
    (a.g k j + 4 / 3 * a.e k j) / (cdist x k * width x k)

/-- Diagonal `Dy` of `_Gershgorin_Stokes2D_SchurComplement!`, with the vertical free-surface term. -/
noncomputable def diagY (i l : ℕ) : ℝ :=
  a.h (i + 1) (l + 1) / (width x i * velDist x N (i + 1)) +
    a.h i (l + 1) / (width x i * velDist x N i) +
    (a.g i (l + 1) + 4 / 3 * a.e i (l + 1)) / (cdist y l * width y (l + 1)) +
    (a.g i l + 4 / 3 * a.e i l) / (cdist y l * width y l) + a.c i (l + 1)

/-- The velocities vanish on the walls they are normal to. -/
structure Closed : Prop where
  w : ∀ j, u 0 j = 0
  e : ∀ j, u (N + 1) j = 0
  s : ∀ i, v i 0 = 0
  n : ∀ i, v i (M + 1) = 0

/-- `⟨(u', v'), S (p, q)⟩` over the interior velocity nodes, with the control volumes `S`. -/
noncomputable def pair (u' v' p q : ℕ → ℕ → ℝ) : ℝ :=
  ∑ j ∈ range (M + 1), ∑ k ∈ range N, cdist x k * width y j * (u' (k + 1) j * p k j) +
    ∑ i ∈ range (N + 1), ∑ l ∈ range M, width x i * cdist y l * (v' i (l + 1) * q i l)

/-! ### One-dimensional sums -/

section Sums
variable {N M}

theorem sum_normal (f p : ℕ → ℝ) (h0 : f 0 = 0) (h1 : f (N + 1) = 0) :
    ∑ k ∈ range N, f (k + 1) * -(p (k + 1) - p k) = ∑ i ∈ range (N + 1), p i * (f (i + 1) - f i) := by
  have e : ∀ n, ∑ i ∈ range (n + 1), p i * (f (i + 1) - f i) =
      ∑ k ∈ range n, f (k + 1) * -(p (k + 1) - p k) + p n * f (n + 1) - p 0 * f 0 := by
    intro n
    induction n with
    | zero => simp; ring
    | succ n ih => rw [sum_range_succ, ih, sum_range_succ _ n]; ring
  rw [e, h0, h1]; ring

theorem sum_normal_diag (P b : ℕ → ℝ) (h0 : b 0 = 0) (h1 : b (N + 1) = 0) :
    ∑ k ∈ range N, (P (k + 1) + P k) * b (k + 1) = ∑ i ∈ range (N + 1), P i * (b (i + 1) + b i) := by
  have e : ∀ n, ∑ i ∈ range (n + 1), P i * (b (i + 1) + b i) =
      ∑ k ∈ range n, (P (k + 1) + P k) * b (k + 1) + P n * b (n + 1) + P 0 * b 0 := by
    intro n
    induction n with
    | zero => simp; ring
    | succ n ih => rw [sum_range_succ, ih, sum_range_succ _ n]; ring
  rw [e, h0, h1]; ring

theorem sum_transverse (f t : ℕ → ℝ) :
    ∑ j ∈ range (M + 1), f j * -(t (j + 1) - t j) =
      ∑ j ∈ range M, t (j + 1) * (f (j + 1) - f j) + t 0 * f 0 - t (M + 1) * f M := by
  induction M with
  | zero => simp; ring
  | succ n ih => rw [sum_range_succ, ih, sum_range_succ _ n]; ring

theorem sum_transverse_diag (Q b : ℕ → ℝ) :
    ∑ j ∈ range (M + 1), (Q (j + 1) + Q j) * b j =
      ∑ j ∈ range M, Q (j + 1) * (b (j + 1) + b j) + Q 0 * b 0 + Q (M + 1) * b M := by
  induction M with
  | zero => simp; ring
  | succ n ih => rw [sum_range_succ, ih, sum_range_succ _ n]; ring

end Sums

/-! ### The form -/

/-- Cell term of the form, per unit area. -/
noncomputable def cellForm (e g a b a' b' : ℝ) : ℝ :=
  2 * e * (a * a' + b * b' - (a + b) * (a' + b') / 3) + g * ((a + b) * (a' + b'))

/-- The form `⟨w, S A x⟩` in strain rates: cells, interior vertices, the four walls, and the vertical
free-surface term. -/
noncomputable def form (u' v' u v : ℕ → ℕ → ℝ) : ℝ :=
  ∑ i ∈ range (N + 1), ∑ j ∈ range (M + 1), width x i * width y j *
      cellForm (a.e i j) (a.g i j) (ux x u i j) (vy y v i j) (ux x u' i j) (vy y v' i j) +
    ∑ k ∈ range N, ∑ l ∈ range M, cdist x k * cdist y l * (a.h (k + 1) (l + 1) *
      (shear x y N M r u v (k + 1) (l + 1) * shear x y N M r u' v' (k + 1) (l + 1))) +
    ∑ k ∈ range N, cdist x k * (a.h (k + 1) 0 * (1 - r.s) * (u (k + 1) 0 * u' (k + 1) 0) / width y 0 +
      a.h (k + 1) (M + 1) * (1 - r.n) * (u (k + 1) M * u' (k + 1) M) / width y M) +
    ∑ l ∈ range M, cdist y l * (a.h 0 (l + 1) * (1 - r.w) * (v 0 (l + 1) * v' 0 (l + 1)) / width x 0 +
      a.h (N + 1) (l + 1) * (1 - r.e) * (v N (l + 1) * v' N (l + 1)) / width x N) +
    ∑ i ∈ range (N + 1), ∑ l ∈ range M,
      width x i * cdist y l * (a.c i (l + 1) * (v i (l + 1) * v' i (l + 1)))

/-- The form is symmetric, so `S A` is a symmetric matrix. -/
theorem form_symm (u' v' : ℕ → ℕ → ℝ) :
    form x y N M r a u' v' u v = form x y N M r a u v u' v' := by
  unfold form cellForm
  congr 1
  · congr 1
    · congr 1
      · congr 1 <;> exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
      · exact sum_congr rfl fun _ _ => by ring
    · exact sum_congr rfl fun _ _ => by ring
  · exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

/-- The form is quadratic. -/
theorem form_smul (μ : ℝ) :
    form x y N M r a (fun i j => μ * u i j) (fun i j => μ * v i j) (fun i j => μ * u i j)
      (fun i j => μ * v i j) = μ ^ 2 * form x y N M r a u v u v := by
  have hd : ∀ (z : ℕ → ℝ) (K : ℕ) (lo hi : ℝ) (f : ℕ → ℝ) (j : ℕ),
      dt z K lo hi (fun l => μ * f l) j = μ * dt z K lo hi f j := by
    intro z K lo hi f j
    cases j with
    | zero => simp only [dt]; ring
    | succ j => simp only [dt]; split_ifs <;> ring
  have hs : ∀ i j, shear x y N M r (fun i j => μ * u i j) (fun i j => μ * v i j) i j =
      μ * shear x y N M r u v i j := by
    intro i j
    unfold shear
    rw [hd y M r.s r.n (fun l => u i l), hd x N r.w r.e (fun k => v k j)]
    ring
  have hx : ∀ i j, ux x (fun i j => μ * u i j) i j = μ * ux x u i j := by
    intro i j; unfold ux dxi; ring
  have hy : ∀ i j, vy y (fun i j => μ * v i j) i j = μ * vy y v i j := by
    intro i j; unfold vy dxi; ring
  unfold form cellForm
  simp only [hs, hx, hy, mul_add (μ ^ 2), mul_sum]
  congr 1
  · congr 1
    · congr 1
      · congr 1 <;> exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
      · exact sum_congr rfl fun _ _ => by ring
    · exact sum_congr rfl fun _ _ => by ring
  · exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

/-- The cell term as two squares, each of a functional of the four velocities of the cell. -/
theorem cellForm_self (e g a b : ℝ) :
    cellForm e g a b a b = e * (a - b) ^ 2 + (e / 3 + g) * (a + b) ^ 2 := by
  unfold cellForm; ring

variable {x y N M r a u v}

/-- Transverse part of a row family summed against `f'`: interior nodes and the two walls. -/
theorem transverse_part (hy : StrictNodes y (M + 1)) (h : ℕ → ℝ) (lo hi : ℝ) (f f' s : ℕ → ℝ)
    (h0 : s 0 = 0) (h1 : s (M + 1) = 0) :
    ∑ j ∈ range (M + 1), f' j * -(h (j + 1) * (dt y M lo hi f (j + 1) + s (j + 1)) -
        h j * (dt y M lo hi f j + s j)) =
      ∑ l ∈ range M, cdist y l * (h (l + 1) * ((dt y M lo hi f (l + 1) + s (l + 1)) *
        dt y M lo hi f' (l + 1))) +
      (h 0 * (1 - lo) * (f 0 * f' 0) / width y 0 +
        h (M + 1) * (1 - hi) * (f M * f' M) / width y M) := by
  rw [sum_transverse f' fun j => h j * (dt y M lo hi f j + s j)]
  have hs : ∀ l ∈ range M, h (l + 1) * (dt y M lo hi f (l + 1) + s (l + 1)) * (f' (l + 1) - f' l) =
      cdist y l * (h (l + 1) * ((dt y M lo hi f (l + 1) + s (l + 1)) * dt y M lo hi f' (l + 1))) := by
    intro l hl
    have hl' := mem_range.mp hl
    have hc := (cdist_pos hy (by omega : l + 1 < M + 1)).ne'
    have : dt y M lo hi f' (l + 1) = (f' (l + 1) - f' l) / cdist y l := by
      have hne : l ≠ M := by omega
      simp [dt, hne]
    rw [this]; field_simp
  rw [sum_congr rfl hs, h0, h1]
  simp only [dt, ite_true]
  ring

/-- **The operator is a symmetric form.** `⟨w, S A x⟩ = form w x` for velocities `w` that vanish on
the walls they are normal to: `S A` is the matrix of `form`. -/
theorem energy (hx : StrictNodes x (N + 1)) (hy : StrictNodes y (M + 1)) {u' v' : ℕ → ℕ → ℝ}
    (hc : Closed N M u v) (hc' : Closed N M u' v') :
    pair x y N M u' v' (rowX x y N M r a u v) (rowY x y N M r a u v) =
      form x y N M r a u' v' u v := by
  have zv : ∀ k, dt x N r.w r.e (fun k => v k 0) k = 0 := by
    intro k; cases k <;> simp [dt, hc.s]
  have zv1 : ∀ k, dt x N r.w r.e (fun k => v k (M + 1)) k = 0 := by
    intro k; cases k <;> simp [dt, hc.n]
  have zu : ∀ k, dt y M r.s r.n (fun l => u 0 l) k = 0 := by
    intro k; cases k <;> simp [dt, hc.w]
  have zu1 : ∀ k, dt y M r.s r.n (fun l => u (N + 1) l) k = 0 := by
    intro k; cases k <;> simp [dt, hc.e]
  -- `Vx` rows
  have hX : ∑ j ∈ range (M + 1), ∑ k ∈ range N,
        cdist x k * width y j * (u' (k + 1) j * rowX x y N M r a u v k j) =
      ∑ i ∈ range (N + 1), ∑ j ∈ range (M + 1),
          width x i * width y j * (σx x y a u v i j * ux x u' i j) +
        ∑ k ∈ range N, cdist x k * (∑ l ∈ range M, cdist y l * (a.h (k + 1) (l + 1) *
            (shear x y N M r u v (k + 1) (l + 1) * dt y M r.s r.n (fun l => u' (k + 1) l) (l + 1))) +
          (a.h (k + 1) 0 * (1 - r.s) * (u (k + 1) 0 * u' (k + 1) 0) / width y 0 +
            a.h (k + 1) (M + 1) * (1 - r.n) * (u (k + 1) M * u' (k + 1) M) / width y M)) := by
    have split : ∀ j ∈ range (M + 1), ∀ k ∈ range N,
        cdist x k * width y j * (u' (k + 1) j * rowX x y N M r a u v k j) =
          width y j * (u' (k + 1) j * -(σx x y a u v (k + 1) j - σx x y a u v k j)) +
          cdist x k * (u' (k + 1) j *
            -(τ x y N M r a u v (k + 1) (j + 1) - τ x y N M r a u v (k + 1) j)) := by
      intro j hj k hk
      have h1 := cdist_mul_dxa hx (fun i => σx x y a u v i j) (j := k)
        (by have := mem_range.mp hk; omega)
      have h2 := width_mul_dxi hy (fun l => τ x y N M r a u v (k + 1) l) (mem_range.mp hj)
      unfold rowX
      linear_combination (-(width y j * u' (k + 1) j)) * h1 - (cdist x k * u' (k + 1) j) * h2
    rw [sum_congr rfl fun j hj => sum_congr rfl (split j hj)]
    simp only [sum_add_distrib]
    congr 1
    · rw [sum_comm (s := range (N + 1))]
      refine sum_congr rfl fun j _ => ?_
      rw [← mul_sum, sum_normal (fun k => u' k j) (fun i => σx x y a u v i j) (hc'.w j) (hc'.e j),
        mul_sum]
      refine sum_congr rfl fun i hi => ?_
      have := width_mul_dxi hx (fun k => u' k j) (mem_range.mp hi)
      unfold ux
      linear_combination (-(width y j * σx x y a u v i j)) * this
    · rw [sum_comm]
      refine sum_congr rfl fun k _ => ?_
      rw [← mul_sum]
      congr 1
      exact transverse_part hy (fun l => a.h (k + 1) l) r.s r.n (fun l => u (k + 1) l)
        (fun l => u' (k + 1) l) (fun l => dt x N r.w r.e (fun k => v k l) (k + 1)) (zv _) (zv1 _)
  -- `Vy` rows
  have hY : ∑ i ∈ range (N + 1), ∑ l ∈ range M,
        width x i * cdist y l * (v' i (l + 1) * rowY x y N M r a u v i l) =
      ∑ i ∈ range (N + 1), ∑ j ∈ range (M + 1),
          width x i * width y j * (σy x y a u v i j * vy y v' i j) +
        ∑ l ∈ range M, cdist y l * (∑ k ∈ range N, cdist x k * (a.h (k + 1) (l + 1) *
            (shear x y N M r u v (k + 1) (l + 1) * dt x N r.w r.e (fun k => v' k (l + 1)) (k + 1))) +
          (a.h 0 (l + 1) * (1 - r.w) * (v 0 (l + 1) * v' 0 (l + 1)) / width x 0 +
            a.h (N + 1) (l + 1) * (1 - r.e) * (v N (l + 1) * v' N (l + 1)) / width x N)) +
        ∑ i ∈ range (N + 1), ∑ l ∈ range M,
          width x i * cdist y l * (a.c i (l + 1) * (v i (l + 1) * v' i (l + 1))) := by
    have split : ∀ i ∈ range (N + 1), ∀ l ∈ range M,
        width x i * cdist y l * (v' i (l + 1) * rowY x y N M r a u v i l) =
          width x i * (v' i (l + 1) * -(σy x y a u v i (l + 1) - σy x y a u v i l)) +
          cdist y l * (v' i (l + 1) *
            -(τ x y N M r a u v (i + 1) (l + 1) - τ x y N M r a u v i (l + 1))) +
          width x i * cdist y l * (a.c i (l + 1) * (v i (l + 1) * v' i (l + 1))) := by
      intro i hi l hl
      have h1 := cdist_mul_dxa hy (fun j => σy x y a u v i j) (j := l)
        (by have := mem_range.mp hl; omega)
      have h2 := width_mul_dxi hx (fun k => τ x y N M r a u v k (l + 1)) (mem_range.mp hi)
      unfold rowY
      linear_combination (-(width x i * v' i (l + 1))) * h1 - (cdist y l * v' i (l + 1)) * h2
    rw [sum_congr rfl fun i hi => sum_congr rfl (split i hi)]
    simp only [sum_add_distrib]
    congr 1
    congr 1
    · refine sum_congr rfl fun i _ => ?_
      rw [← mul_sum, sum_normal (fun l => v' i l) (fun j => σy x y a u v i j) (hc'.s i) (hc'.n i),
        mul_sum]
      refine sum_congr rfl fun j hj => ?_
      have := width_mul_dxi hy (fun l => v' i l) (mem_range.mp hj)
      unfold vy
      linear_combination (-(width x i * σy x y a u v i j)) * this
    · rw [sum_comm]
      refine sum_congr rfl fun l _ => ?_
      rw [← mul_sum]
      congr 1
      have := transverse_part hx (fun k => a.h k (l + 1)) r.w r.e (fun k => v k (l + 1))
        (fun k => v' k (l + 1)) (fun k => dt y M r.s r.n (fun l => u k l) (l + 1)) (zu _) (zu1 _)
      simp only [τ, shear]
      simp only [add_comm (dt x N r.w r.e _ _)] at this
      exact this
  rw [pair, hX, hY]
  have hcell : ∑ i ∈ range (N + 1), ∑ j ∈ range (M + 1), width x i * width y j *
        cellForm (a.e i j) (a.g i j) (ux x u i j) (vy y v i j) (ux x u' i j) (vy y v' i j) =
      ∑ i ∈ range (N + 1), ∑ j ∈ range (M + 1),
          width x i * width y j * (σx x y a u v i j * ux x u' i j) +
        ∑ i ∈ range (N + 1), ∑ j ∈ range (M + 1),
          width x i * width y j * (σy x y a u v i j * vy y v' i j) := by
    simp only [← sum_add_distrib]
    exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by unfold cellForm σx σy; ring
  have hvert : ∑ k ∈ range N, ∑ l ∈ range M, cdist x k * cdist y l * (a.h (k + 1) (l + 1) *
        (shear x y N M r u v (k + 1) (l + 1) * shear x y N M r u' v' (k + 1) (l + 1))) =
      ∑ k ∈ range N, cdist x k * ∑ l ∈ range M, cdist y l * (a.h (k + 1) (l + 1) *
          (shear x y N M r u v (k + 1) (l + 1) * dt y M r.s r.n (fun l => u' (k + 1) l) (l + 1))) +
        ∑ l ∈ range M, cdist y l * ∑ k ∈ range N, cdist x k * (a.h (k + 1) (l + 1) *
          (shear x y N M r u v (k + 1) (l + 1) *
            dt x N r.w r.e (fun k => v' k (l + 1)) (k + 1))) := by
    simp only [mul_sum]
    rw [sum_comm (s := range M), ← sum_add_distrib]
    refine sum_congr rfl fun k _ => ?_
    rw [← sum_add_distrib]
    refine sum_congr rfl fun l _ => ?_
    rw [show shear x y N M r u' v' (k + 1) (l + 1) = dt y M r.s r.n (fun l => u' (k + 1) l) (l + 1) +
      dt x N r.w r.e (fun k => v' k (l + 1)) (k + 1) from rfl]
    ring
  rw [form, hcell, hvert]
  simp only [mul_add, sum_add_distrib]
  ring

/-! ### The bound against the diagonal of the solver -/

/-- The diagonal of the solver, weighted by the control volumes, split over cells and vertices. -/
theorem diag_split (hx : StrictNodes x (N + 1)) (hy : StrictNodes y (M + 1)) (hc : Closed N M u v)
    (b : Coeffs) :
    pair x y N M u v (fun k j => diagX x y M b k j * u (k + 1) j)
        (fun i l => diagY x y N b i l * v i (l + 1)) =
      ∑ i ∈ range (N + 1), ∑ j ∈ range (M + 1),
          (width y j * ((b.g i j + 4 / 3 * b.e i j) / width x i * (u (i + 1) j ^ 2 + u i j ^ 2)) +
            width x i * ((b.g i j + 4 / 3 * b.e i j) / width y j * (v i (j + 1) ^ 2 + v i j ^ 2))) +
        ∑ k ∈ range N, ∑ l ∈ range M,
          (cdist x k * (b.h (k + 1) (l + 1) / cdist y l * (u (k + 1) (l + 1) ^ 2 + u (k + 1) l ^ 2)) +
            cdist y l * (b.h (k + 1) (l + 1) / cdist x k * (v (k + 1) (l + 1) ^ 2 + v k (l + 1) ^ 2))) +
        ∑ k ∈ range N, cdist x k * (b.h (k + 1) 0 / width y 0 * u (k + 1) 0 ^ 2 +
          b.h (k + 1) (M + 1) / width y M * u (k + 1) M ^ 2) +
        ∑ l ∈ range M, cdist y l * (b.h 0 (l + 1) / width x 0 * v 0 (l + 1) ^ 2 +
          b.h (N + 1) (l + 1) / width x N * v N (l + 1) ^ 2) +
        ∑ i ∈ range (N + 1), ∑ l ∈ range M,
          width x i * cdist y l * (b.c i (l + 1) * v i (l + 1) ^ 2) := by
  have inner : ∀ (z : ℕ → ℝ) (K : ℕ) (Q b : ℕ → ℝ), ∑ l ∈ range K, Q (l + 1) / velDist z K (l + 1) *
      (b (l + 1) + b l) = ∑ l ∈ range K, Q (l + 1) / cdist z l * (b (l + 1) + b l) := by
    intro z K Q b
    refine sum_congr rfl fun l hl => ?_
    have hne : l ≠ K := (mem_range.mp hl).ne
    simp [velDist, hne]
  have hX : ∑ j ∈ range (M + 1), ∑ k ∈ range N,
        cdist x k * width y j * (u (k + 1) j * (diagX x y M b k j * u (k + 1) j)) =
      ∑ i ∈ range (N + 1), ∑ j ∈ range (M + 1),
          width y j * ((b.g i j + 4 / 3 * b.e i j) / width x i * (u (i + 1) j ^ 2 + u i j ^ 2)) +
        ∑ k ∈ range N, cdist x k * (∑ l ∈ range M,
            b.h (k + 1) (l + 1) / cdist y l * (u (k + 1) (l + 1) ^ 2 + u (k + 1) l ^ 2) +
          b.h (k + 1) 0 / width y 0 * u (k + 1) 0 ^ 2 +
          b.h (k + 1) (M + 1) / width y M * u (k + 1) M ^ 2) := by
    have split : ∀ j ∈ range (M + 1), ∀ k ∈ range N,
        cdist x k * width y j * (u (k + 1) j * (diagX x y M b k j * u (k + 1) j)) =
          width y j * (((b.g (k + 1) j + 4 / 3 * b.e (k + 1) j) / width x (k + 1) +
            (b.g k j + 4 / 3 * b.e k j) / width x k) * u (k + 1) j ^ 2) +
          cdist x k * ((b.h (k + 1) (j + 1) / velDist y M (j + 1) +
            b.h (k + 1) j / velDist y M j) * u (k + 1) j ^ 2) := by
      intro j hj k hk
      have h1 := (cdist_pos hx (by have := mem_range.mp hk; omega : k + 1 < N + 1)).ne'
      have h2 := (width_pos hy (mem_range.mp hj)).ne'
      have e1 : cdist x k * (cdist x k)⁻¹ = 1 := mul_inv_cancel₀ h1
      have e2 : width y j * (width y j)⁻¹ = 1 := mul_inv_cancel₀ h2
      unfold diagX
      simp only [div_eq_mul_inv, mul_inv]
      linear_combination
        (width y j * u (k + 1) j ^ 2 * ((b.g (k + 1) j + 4 * 3⁻¹ * b.e (k + 1) j) * (width x (k + 1))⁻¹ +
          (b.g k j + 4 * 3⁻¹ * b.e k j) * (width x k)⁻¹)) * e1 +
        (cdist x k * u (k + 1) j ^ 2 * (b.h (k + 1) (j + 1) * (velDist y M (j + 1))⁻¹ +
          b.h (k + 1) j * (velDist y M j)⁻¹)) * e2
    rw [sum_congr rfl fun j hj => sum_congr rfl (split j hj)]
    simp only [sum_add_distrib]
    congr 1
    · rw [sum_comm (s := range (N + 1))]
      refine sum_congr rfl fun j _ => ?_
      rw [← mul_sum, sum_normal_diag (fun i => (b.g i j + 4 / 3 * b.e i j) / width x i)
        (fun k => u k j ^ 2) (by simp [hc.w]) (by simp [hc.e]), mul_sum]
    · rw [sum_comm]
      refine sum_congr rfl fun k _ => ?_
      rw [← mul_sum, sum_transverse_diag (fun j => b.h (k + 1) j / velDist y M j)
        (fun j => u (k + 1) j ^ 2), inner y M (fun j => b.h (k + 1) j) fun j => u (k + 1) j ^ 2]
      simp [velDist]
  have hY : ∑ i ∈ range (N + 1), ∑ l ∈ range M,
        width x i * cdist y l * (v i (l + 1) * (diagY x y N b i l * v i (l + 1))) =
      ∑ i ∈ range (N + 1), ∑ j ∈ range (M + 1),
          width x i * ((b.g i j + 4 / 3 * b.e i j) / width y j * (v i (j + 1) ^ 2 + v i j ^ 2)) +
        ∑ l ∈ range M, cdist y l * (∑ k ∈ range N,
            b.h (k + 1) (l + 1) / cdist x k * (v (k + 1) (l + 1) ^ 2 + v k (l + 1) ^ 2) +
          b.h 0 (l + 1) / width x 0 * v 0 (l + 1) ^ 2 +
          b.h (N + 1) (l + 1) / width x N * v N (l + 1) ^ 2) +
        ∑ i ∈ range (N + 1), ∑ l ∈ range M,
          width x i * cdist y l * (b.c i (l + 1) * v i (l + 1) ^ 2) := by
    have split : ∀ i ∈ range (N + 1), ∀ l ∈ range M,
        width x i * cdist y l * (v i (l + 1) * (diagY x y N b i l * v i (l + 1))) =
          width x i * (((b.g i (l + 1) + 4 / 3 * b.e i (l + 1)) / width y (l + 1) +
            (b.g i l + 4 / 3 * b.e i l) / width y l) * v i (l + 1) ^ 2) +
          cdist y l * ((b.h (i + 1) (l + 1) / velDist x N (i + 1) +
            b.h i (l + 1) / velDist x N i) * v i (l + 1) ^ 2) +
          width x i * cdist y l * (b.c i (l + 1) * v i (l + 1) ^ 2) := by
      intro i hi l hl
      have h1 := (cdist_pos hy (by have := mem_range.mp hl; omega : l + 1 < M + 1)).ne'
      have h2 := (width_pos hx (mem_range.mp hi)).ne'
      have e1 : cdist y l * (cdist y l)⁻¹ = 1 := mul_inv_cancel₀ h1
      have e2 : width x i * (width x i)⁻¹ = 1 := mul_inv_cancel₀ h2
      unfold diagY
      simp only [div_eq_mul_inv, mul_inv]
      linear_combination
        (width x i * v i (l + 1) ^ 2 * ((b.g i (l + 1) + 4 * 3⁻¹ * b.e i (l + 1)) *
          (width y (l + 1))⁻¹ + (b.g i l + 4 * 3⁻¹ * b.e i l) * (width y l)⁻¹)) * e1 +
        (cdist y l * v i (l + 1) ^ 2 * (b.h (i + 1) (l + 1) * (velDist x N (i + 1))⁻¹ +
          b.h i (l + 1) * (velDist x N i)⁻¹)) * e2
    rw [sum_congr rfl fun i hi => sum_congr rfl (split i hi)]
    simp only [sum_add_distrib]
    congr 1
    congr 1
    · refine sum_congr rfl fun i _ => ?_
      rw [← mul_sum, sum_normal_diag (fun j => (b.g i j + 4 / 3 * b.e i j) / width y j)
        (fun l => v i l ^ 2) (by simp [hc.s]) (by simp [hc.n]), mul_sum]
    · rw [sum_comm]
      refine sum_congr rfl fun l _ => ?_
      rw [← mul_sum, sum_transverse_diag (fun k => b.h k (l + 1) / velDist x N k)
        (fun k => v k (l + 1) ^ 2), inner x N (fun k => b.h k (l + 1)) fun k => v k (l + 1) ^ 2]
      simp [velDist]
  rw [pair, hX, hY]
  have hu : ∀ (F : ℕ → ℕ → ℝ) (B C : ℕ → ℝ), ∑ k ∈ range N, cdist x k * (∑ l ∈ range M, F k l + B k +
      C k) = ∑ k ∈ range N, ∑ l ∈ range M, cdist x k * F k l +
        ∑ k ∈ range N, cdist x k * (B k + C k) := by
    intro F B C
    rw [← sum_add_distrib]
    exact sum_congr rfl fun k _ => by rw [← mul_sum]; ring
  have hv : ∀ (F : ℕ → ℕ → ℝ) (B C : ℕ → ℝ), ∑ l ∈ range M, cdist y l * (∑ k ∈ range N, F k l + B l +
      C l) = ∑ k ∈ range N, ∑ l ∈ range M, cdist y l * F k l +
        ∑ l ∈ range M, cdist y l * (B l + C l) := by
    intro F B C
    rw [sum_comm, ← sum_add_distrib]
    exact sum_congr rfl fun k _ => by rw [← mul_sum]; ring
  rw [hu (fun k l => b.h (k + 1) (l + 1) / cdist y l * (u (k + 1) (l + 1) ^ 2 + u (k + 1) l ^ 2)),
    hv (fun k l => b.h (k + 1) (l + 1) / cdist x k * (v (k + 1) (l + 1) ^ 2 + v k (l + 1) ^ 2))]
  simp only [sum_add_distrib]
  ring

theorem cell_le {e g e' g' w w' u₀ u₁ v₀ v₁ : ℝ} (he : 0 ≤ e) (hg : 0 ≤ g) (hee : e ≤ e')
    (hgg : g ≤ g') (hw : 0 < w) (hw' : 0 < w') :
    w * w' * cellForm e g ((-u₀ + u₁) * w⁻¹) ((-v₀ + v₁) * w'⁻¹) ((-u₀ + u₁) * w⁻¹)
        ((-v₀ + v₁) * w'⁻¹) ≤
      4 * (w' * ((g' + 4 / 3 * e') / w * (u₁ ^ 2 + u₀ ^ 2)) +
        w * ((g' + 4 / 3 * e') / w' * (v₁ ^ 2 + v₀ ^ 2))) := by
  set U := (-u₀ + u₁) * w⁻¹ with hU
  set V := (-v₀ + v₁) * w'⁻¹ with hV
  have hd : ∀ {p q s : ℝ}, 0 < s → ((-p + q) * s⁻¹) ^ 2 ≤ 2 * ((q ^ 2 + p ^ 2) / s ^ 2) := by
    intro p q s hs
    rw [mul_pow, inv_pow, ← div_eq_mul_inv, ← mul_div_assoc]
    gcongr
    nlinarith [sq_nonneg (p + q)]
  have h1 : cellForm e g U V U V ≤ 2 * (g' + 4 / 3 * e') * (U ^ 2 + V ^ 2) := by
    have h2 : cellForm e g U V U V ≤ 2 * (g + 4 / 3 * e) * (U ^ 2 + V ^ 2) := by
      rw [cellForm_self]
      nlinarith [mul_nonneg he (sq_nonneg (U + V)), mul_nonneg he (sq_nonneg (U - V)),
        mul_nonneg hg (sq_nonneg (U - V))]
    refine h2.trans ?_
    gcongr
  have hk : 0 ≤ g' + 4 / 3 * e' := by linarith
  calc w * w' * cellForm e g U V U V
      ≤ w * w' * (2 * (g' + 4 / 3 * e') * (2 * ((u₁ ^ 2 + u₀ ^ 2) / w ^ 2) +
          2 * ((v₁ ^ 2 + v₀ ^ 2) / w' ^ 2))) := by
        refine mul_le_mul_of_nonneg_left (h1.trans ?_) (by positivity)
        exact mul_le_mul_of_nonneg_left (add_le_add (hd hw) (hd hw')) (by positivity)
    _ = _ := by field_simp; ring

theorem vertex_le {h h' w w' u₀ u₁ v₀ v₁ : ℝ} (h0 : 0 ≤ h) (hh : h ≤ h') (hw : 0 < w)
    (hw' : 0 < w') :
    w * w' * (h * (((u₁ - u₀) / w' + (v₁ - v₀) / w) * ((u₁ - u₀) / w' + (v₁ - v₀) / w))) ≤
      4 * (w * (h' / w' * (u₁ ^ 2 + u₀ ^ 2)) + w' * (h' / w * (v₁ ^ 2 + v₀ ^ 2))) := by
  have hd : ∀ {p q s : ℝ}, 0 < s → ((q - p) / s) ^ 2 ≤ 2 * ((q ^ 2 + p ^ 2) / s ^ 2) := by
    intro p q s hs
    rw [div_pow, ← mul_div_assoc]
    gcongr
    nlinarith [sq_nonneg (p + q)]
  have hu := hd (p := u₀) (q := u₁) hw'
  have hv := hd (p := v₀) (q := v₁) hw
  have h1 : ((u₁ - u₀) / w' + (v₁ - v₀) / w) * ((u₁ - u₀) / w' + (v₁ - v₀) / w) ≤
      4 * ((u₁ ^ 2 + u₀ ^ 2) / w' ^ 2 + (v₁ ^ 2 + v₀ ^ 2) / w ^ 2) := by
    nlinarith [sq_nonneg ((u₁ - u₀) / w' - (v₁ - v₀) / w)]
  calc _ ≤ w * w' * (h' * (4 * ((u₁ ^ 2 + u₀ ^ 2) / w' ^ 2 + (v₁ ^ 2 + v₀ ^ 2) / w ^ 2))) := by
        have := h0.trans hh
        have := mul_self_nonneg ((u₁ - u₀) / w' + (v₁ - v₀) / w)
        gcongr
    _ = _ := by field_simp

theorem wall_le {h h' w r u : ℝ} (h0 : 0 ≤ h) (hh : h ≤ h') (hw : 0 < w) (hr : Admissible r) :
    h * (1 - r) * (u * u) / w ≤ 4 * (h' / w * u ^ 2) := by
  have h1 : h * (1 - r) ≤ h' * 4 :=
    mul_le_mul hh (by linarith [hr.1]) (by linarith [hr.2]) (h0.trans hh)
  calc h * (1 - r) * (u * u) / w ≤ h' * 4 * (u * u) / w := by
        gcongr
        exact mul_self_nonneg u
    _ = _ := by ring

/-- Ghost ratios of all four walls between `-3` and `1`. -/
structure Walls.Admissible (r : Walls) : Prop where
  w : Operator.Admissible r.w
  e : Operator.Admissible r.e
  s : Operator.Admissible r.s
  n : Operator.Admissible r.n

/-- **`S A ≤ 4 S D`.** `a` holds the coefficients of the operator and `b` those of the diagonal of
the solver. -/
theorem form_le (hx : StrictNodes x (N + 1)) (hy : StrictNodes y (M + 1)) (hc : Closed N M u v)
    (ha : a.Nonneg) {b : Coeffs} (hab : a.Le b) (hr : r.Admissible) :
    form x y N M r a u v u v ≤
      4 * pair x y N M u v (fun k j => diagX x y M b k j * u (k + 1) j)
        (fun i l => diagY x y N b i l * v i (l + 1)) := by
  rw [diag_split hx hy hc, form]
  simp only [mul_add (4 : ℝ), mul_sum]
  have px : ∀ {i}, i ∈ range (N + 1) → 0 < width x i := fun h => width_pos hx (mem_range.mp h)
  have py : ∀ {j}, j ∈ range (M + 1) → 0 < width y j := fun h => width_pos hy (mem_range.mp h)
  have cx : ∀ {k}, k ∈ range N → 0 < cdist x k := fun h =>
    cdist_pos hx (by have := mem_range.mp h; omega)
  have cy : ∀ {k}, k ∈ range M → 0 < cdist y k := fun h =>
    cdist_pos hy (by have := mem_range.mp h; omega)
  refine add_le_add (add_le_add (add_le_add (add_le_add ?_ ?_) ?_) ?_) ?_
  · refine sum_le_sum fun i hi => sum_le_sum fun j hj => ?_
    rw [← mul_add]
    exact cell_le (ha.e i j) (ha.g i j) (hab.e i j) (hab.g i j) (px hi) (py hj)
  · refine sum_le_sum fun k hk => sum_le_sum fun l hl => ?_
    have h1 : k ≠ N := (mem_range.mp hk).ne
    have h2 : l ≠ M := (mem_range.mp hl).ne
    rw [← mul_add]
    simp only [shear, dt, h1, h2, ite_false]
    exact vertex_le (ha.h _ _) (hab.h _ _) (cx hk) (cy hl)
  · refine sum_le_sum fun k hk => ?_
    have h1 := wall_le (u := u (k + 1) 0) (ha.h (k + 1) 0) (hab.h _ _) (py (by simp : 0 ∈ _)) hr.s
    have h2 := wall_le (u := u (k + 1) M) (ha.h (k + 1) (M + 1)) (hab.h _ _)
      (py (by simp : M ∈ _)) hr.n
    nlinarith [mul_le_mul_of_nonneg_left (add_le_add h1 h2) (cx hk).le]
  · refine sum_le_sum fun l hl => ?_
    have h1 := wall_le (u := v 0 (l + 1)) (ha.h 0 (l + 1)) (hab.h _ _) (px (by simp : 0 ∈ _)) hr.w
    have h2 := wall_le (u := v N (l + 1)) (ha.h (N + 1) (l + 1)) (hab.h _ _)
      (px (by simp : N ∈ _)) hr.e
    nlinarith [mul_le_mul_of_nonneg_left (add_le_add h1 h2) (cy hl).le]
  · refine sum_le_sum fun i hi => sum_le_sum fun l hl => ?_
    have h1 : a.c i (l + 1) * (v i (l + 1) * v i (l + 1)) ≤ 4 * (b.c i (l + 1) * v i (l + 1) ^ 2) := by
      nlinarith [mul_le_mul_of_nonneg_right (hab.c i (l + 1)) (sq_nonneg (v i (l + 1))),
        mul_nonneg (ha.c i (l + 1)) (sq_nonneg (v i (l + 1)))]
    nlinarith [mul_le_mul_of_nonneg_left h1 (mul_pos (px hi) (cy hl)).le]

/-- `S A` is positive semidefinite. -/
theorem form_nonneg (hx : StrictNodes x (N + 1)) (hy : StrictNodes y (M + 1)) (ha : a.Nonneg)
    (hr : r.Admissible) : 0 ≤ form x y N M r a u v u v := by
  have px : ∀ {i}, i ∈ range (N + 1) → 0 < width x i := fun h => width_pos hx (mem_range.mp h)
  have py : ∀ {j}, j ∈ range (M + 1) → 0 < width y j := fun h => width_pos hy (mem_range.mp h)
  have cx : ∀ {k}, k ∈ range N → 0 < cdist x k := fun h =>
    cdist_pos hx (by have := mem_range.mp h; omega)
  have cy : ∀ {k}, k ∈ range M → 0 < cdist y k := fun h =>
    cdist_pos hy (by have := mem_range.mp h; omega)
  have wall : ∀ {h r w u : ℝ}, 0 ≤ h → Operator.Admissible r → 0 < w →
      0 ≤ h * (1 - r) * (u * u) / w := fun h0 h1 h2 =>
    div_nonneg (mul_nonneg (mul_nonneg h0 (by linarith [h1.2])) (mul_self_nonneg _)) h2.le
  unfold form
  refine add_nonneg (add_nonneg (add_nonneg (add_nonneg ?_ ?_) ?_) ?_) ?_
  · refine sum_nonneg fun i hi => sum_nonneg fun j hj => ?_
    have := px hi; have := py hj; have := ha.e i j; have := ha.g i j
    rw [cellForm_self]; positivity
  · refine sum_nonneg fun k hk => sum_nonneg fun l hl => ?_
    exact mul_nonneg (mul_pos (cx hk) (cy hl)).le (mul_nonneg (ha.h _ _) (mul_self_nonneg _))
  · refine sum_nonneg fun k hk => mul_nonneg (cx hk).le (add_nonneg ?_ ?_)
    · exact wall (ha.h _ _) hr.s (py (by simp))
    · exact wall (ha.h _ _) hr.n (py (by simp))
  · refine sum_nonneg fun k hk => mul_nonneg (cy hk).le (add_nonneg ?_ ?_)
    · exact wall (ha.h _ _) hr.w (px (by simp))
    · exact wall (ha.h _ _) hr.e (px (by simp))
  · refine sum_nonneg fun i hi => sum_nonneg fun l hl => ?_
    exact mul_nonneg (mul_pos (px hi) (cy hl)).le (mul_nonneg (ha.c _ _) (mul_self_nonneg _))

/-- `(u, v)` is an eigenvector of `D⁻¹A` with eigenvalue `μ` on the active nodes. Prescribed and
eliminated velocities are zero, and their rows are not part of the operator. -/
structure Eigenpair (x y : ℕ → ℝ) (N M : ℕ) (r : Walls) (a b : Coeffs) (u v : ℕ → ℕ → ℝ)
    (μ : ℝ) : Prop where
  closed : Closed N M u v
  rowX : ∀ k < N, ∀ j < M + 1, u (k + 1) j = 0 ∨
    0 < diagX x y M b k j ∧ rowX x y N M r a u v k j = μ * (diagX x y M b k j * u (k + 1) j)
  rowY : ∀ i < N + 1, ∀ l < M, v i (l + 1) = 0 ∨
    0 < diagY x y N b i l ∧ rowY x y N M r a u v i l = μ * (diagY x y N b i l * v i (l + 1))
  ne : (∃ k < N, ∃ j < M + 1, u (k + 1) j ≠ 0) ∨ ∃ i < N + 1, ∃ l < M, v i (l + 1) ≠ 0

/-- **Every eigenvalue of `D⁻¹A` lies in `[0, 4]`**, for `D` the diagonal of the solver: any
nonnegative viscosities, penalties and rock fractions, any spacing, free-slip and no-slip walls,
prescribed and eliminated rows, and the vertical free-surface term. By `form_symm` the
eigenvalues are real. -/
theorem eigenvalue_le_four (hx : StrictNodes x (N + 1)) (hy : StrictNodes y (M + 1))
    (ha : a.Nonneg) {b : Coeffs} (hab : a.Le b) (hr : r.Admissible) {μ : ℝ}
    (h : Eigenpair x y N M r a b u v μ) : 0 ≤ μ ∧ μ ≤ 4 := by
  have cx : ∀ {k}, k < N → 0 < cdist x k := fun h => cdist_pos hx (by omega)
  have cy : ∀ {k}, k < M → 0 < cdist y k := fun h => cdist_pos hy (by omega)
  set Q := pair x y N M u v (fun k j => diagX x y M b k j * u (k + 1) j)
        (fun i l => diagY x y N b i l * v i (l + 1)) with hQ
  have e : form x y N M r a u v u v = μ * Q := by
    rw [← energy hx hy h.closed h.closed, hQ, pair, pair, mul_add, mul_sum, mul_sum]
    congr 1
    · refine sum_congr rfl fun j hj => ?_
      rw [mul_sum]
      refine sum_congr rfl fun k hk => ?_
      rcases h.rowX k (mem_range.mp hk) j (mem_range.mp hj) with h0 | h0
      · rw [h0]; ring
      · rw [h0.2]; ring
    · refine sum_congr rfl fun i hi => ?_
      rw [mul_sum]
      refine sum_congr rfl fun l hl => ?_
      rcases h.rowY i (mem_range.mp hi) l (mem_range.mp hl) with h0 | h0
      · rw [h0]; ring
      · rw [h0.2]; ring
  have tX : ∀ j ∈ range (M + 1), ∀ k ∈ range N, 0 ≤ cdist x k * width y j *
      (u (k + 1) j * (diagX x y M b k j * u (k + 1) j)) := by
    intro j hj k hk
    have h1 := cx (mem_range.mp hk); have h2 := width_pos hy (mem_range.mp hj)
    rcases h.rowX k (mem_range.mp hk) j (mem_range.mp hj) with h0 | h0
    · rw [h0]; simp
    · have := h0.1
      rw [show u (k + 1) j * (diagX x y M b k j * u (k + 1) j) =
        diagX x y M b k j * u (k + 1) j ^ 2 by ring]
      positivity
  have tY : ∀ i ∈ range (N + 1), ∀ l ∈ range M, 0 ≤ width x i * cdist y l *
      (v i (l + 1) * (diagY x y N b i l * v i (l + 1))) := by
    intro i hi l hl
    have h1 := cy (mem_range.mp hl); have h2 := width_pos hx (mem_range.mp hi)
    rcases h.rowY i (mem_range.mp hi) l (mem_range.mp hl) with h0 | h0
    · rw [h0]; simp
    · have := h0.1
      rw [show v i (l + 1) * (diagY x y N b i l * v i (l + 1)) =
        diagY x y N b i l * v i (l + 1) ^ 2 by ring]
      positivity
  have hpos : 0 < Q := by
    rw [hQ, pair]
    rcases h.ne with ⟨k, hk, j, hj, h0⟩ | ⟨i, hi, l, hl, h0⟩
    · refine add_pos_of_pos_of_nonneg ?_ (sum_nonneg fun i hi => sum_nonneg (tY i hi))
      refine sum_pos' (fun j hj => sum_nonneg (tX j hj)) ⟨j, mem_range.mpr hj, ?_⟩
      refine sum_pos' (tX j (mem_range.mpr hj)) ⟨k, mem_range.mpr hk, ?_⟩
      have h1 := cx hk; have h2 := width_pos hy hj
      have h3 := ((h.rowX k hk j hj).resolve_left h0).1
      rw [show u (k + 1) j * (diagX x y M b k j * u (k + 1) j) =
        diagX x y M b k j * u (k + 1) j ^ 2 by ring]
      positivity
    · refine add_pos_of_nonneg_of_pos (sum_nonneg fun j hj => sum_nonneg (tX j hj)) ?_
      refine sum_pos' (fun j hj => sum_nonneg (tY j hj)) ⟨i, mem_range.mpr hi, ?_⟩
      refine sum_pos' (tY i (mem_range.mpr hi)) ⟨l, mem_range.mpr hl, ?_⟩
      have h1 := cy hl; have h2 := width_pos hx hi
      have h3 := ((h.rowY i hi l hl).resolve_left h0).1
      rw [show v i (l + 1) * (diagY x y N b i l * v i (l + 1)) =
        diagY x y N b i l * v i (l + 1) ^ 2 by ring]
      positivity
  have h4 := form_le (r := r) hx hy h.closed ha hab hr
  have h5 := form_nonneg (r := r) (u := u) (v := v) hx hy ha hr
  rw [e] at h4 h5
  exact ⟨nonneg_of_mul_nonneg_left h5 hpos, le_of_mul_le_mul_right h4 hpos⟩

/-! ### The horizontal free-surface term

`fssa_residual` adds `θΔt Vx ∂x(ρg)` to the `Vy` row, averaged over the four x-faces next to the
y-face. No `Vx` row has the matching term. -/

/-- `∂x(ρg)` at x-node `k` of cell row `j` (`_fssa_face_gradient`), zero on the walls. `ρ` is `ρg`,
times the rock fraction in the variational solver. -/
noncomputable def gradX (x : ℕ → ℝ) (N : ℕ) (ρ : ℕ → ℕ → ℝ) : ℕ → ℕ → ℝ
  | 0, _ => 0
  | k + 1, j => if k = N then 0 else (ρ (k + 1) j - ρ k j) / cdist x k

/-- Horizontal part of `fssa_residual` in the `Vy` row at cell `i` and node `l + 1`, with
`θdt = θΔt`. The row of the operator is `rowY - advection`. -/
noncomputable def advection (x : ℕ → ℝ) (N : ℕ) (θdt : ℝ) (ρ u : ℕ → ℕ → ℝ) (i l : ℕ) : ℝ :=
  θdt * ((u i l * gradX x N ρ i l + u i (l + 1) * gradX x N ρ i (l + 1) +
    u (i + 1) l * gradX x N ρ (i + 1) l + u (i + 1) (l + 1) * gradX x N ρ (i + 1) (l + 1)) / 4)

/-- Two by two unit cells, one of them four times as viscous. -/
def stiffCell : Coeffs where
  e i j := if i = 0 ∧ j = 0 then 4 else 1
  g _ _ := 0
  h _ _ := 1
  c _ _ := 0

/-- **No bound holds with the horizontal free-surface term.** On two by two unit cells with
free-slip walls and one stiffer cell, let `ρg` be `0` in the west cells and `G` in the east cells.
Its vertical gradient is zero. Every real number `μ`, negative or arbitrarily large, is an
eigenvalue of `D⁻¹A` for some `G`. -/
theorem advection_eigenvalue (μ : ℝ) : ∃ (G : ℝ) (u v : ℕ → ℕ → ℝ),
    Closed 1 1 u v ∧ u 1 0 + u 1 1 ≠ 0 ∧
    (∀ j < 2, rowX (fun i => (i : ℝ)) (fun i => (i : ℝ)) 1 1 ⟨1, 1, 1, 1⟩ stiffCell u v 0 j =
      μ * (diagX (fun i => (i : ℝ)) (fun i => (i : ℝ)) 1 stiffCell 0 j * u 1 j)) ∧
    ∀ i < 2, rowY (fun i => (i : ℝ)) (fun i => (i : ℝ)) 1 1 ⟨1, 1, 1, 1⟩ stiffCell u v i 0 -
        advection (fun i => (i : ℝ)) 1 1 (fun i _ => if i = 0 then 0 else G) u i 0 =
      μ * (diagY (fun i => (i : ℝ)) (fun i => (i : ℝ)) 1 stiffCell i 0 * v i 1) := by
  obtain ⟨t, rfl⟩ : ∃ t, μ = 1 - t := ⟨1 - μ, by ring⟩
  set p := 224 * t ^ 2 - 54 * t - 2 with hp
  set q := -(52 * t ^ 2 - 54 * t - 4) with hq
  set r := ((26 * t - 6) * p + (14 * t - 6) * q) / 6 with hr
  set s := r + 3 * p - (14 * t - 3) * q with hs
  have hpq : p + q ≠ 0 := by
    have : 0 < p + q := by rw [hp, hq]; nlinarith [sq_nonneg t]
    exact this.ne'
  refine ⟨4 / 3 * (-p + q - 3 * r + (14 * t - 3) * s) / (p + q),
    fun k j => if k = 1 then (if j = 0 then p else q) else 0,
    fun i l => if l = 1 then (if i = 0 then r else s) else 0,
    ⟨by simp, by simp, by simp, by simp⟩, by simpa using hpq, ?_, ?_⟩
  · intro j hj
    interval_cases j
    all_goals
      simp [rowX, σx, τ, shear, dt, ux, vy, dxa, dxi, diagX, velDist, width, cdist, center, stiffCell]
      rw [hs, hr]; ring
  · have hG : 4 / 3 * (-p + q - 3 * r + (14 * t - 3) * s) / (p + q) * (p + q) =
        4 / 3 * (-p + q - 3 * r + (14 * t - 3) * s) := div_mul_cancel₀ _ hpq
    set G := 4 / 3 * (-p + q - 3 * r + (14 * t - 3) * s) / (p + q)
    have hd : -4 * p - 2 * q + 26 * t * r - 14 * t * s = 0 := by
      rw [hs, hr, hp, hq]; ring
    have h1 : ((1 : ℝ) + 2) / 2 - 2⁻¹ = 1 := by norm_num
    have h2 : (2 : ℝ) - 1 = 1 := by norm_num
    intro i hi
    interval_cases i
    all_goals
      simp [rowY, σy, τ, shear, dt, ux, vy, dxa, dxi, diagY, velDist, width, cdist, center, stiffCell,
        advection, gradX, h1, h2]
    · linear_combination (-1 / 4) * hG + (1 / 3) * hd
    · linear_combination (-1 / 4) * hG

end JustRelax.Operator
