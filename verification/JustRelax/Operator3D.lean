module

public import Mathlib.Analysis.Complex.Basic
public import Mathlib.Tactic.FinCases
public import Mathlib.Tactic.Positivity

@[expose] public section

/-!
The 3D momentum operator of the DYREL velocity solve as a sum of squares, in exact arithmetic, on
tensor-product nonuniform grids, and the bound `λmax(D⁻¹A) ≤ 6`.

**Index set.** The cells form a finite set `ι` with one shift `s d` per direction, a permutation, so
the grid is wrapped around. A periodic direction is of this form.
A bounded direction gets one layer of cells outside the domain, whose lower face is the high wall and
whose upper face is the low wall. Nothing is unknown in that layer (`Unknowns`), so its coefficients
and widths do not matter. `Box3D` writes this out for a bounded box.

**Staggering.** With `e_d` the shift in direction `d`:
* `X (d, i)` is velocity component `d` on the lower `d`-face of cell `i`;
* normal strain rates, the divergence, `e` and `g` live in cell `i`;
* the shear strain rate `(c, d)` lives on the edge of cell `i` that is its lower corner in both `c`
  and `d`.

`w d i` is the width of cell `i`, and `dist d i` the distance across its lower `d`-face: between cell
centers inside, and the width of the wall cell at a wall (`di.velocity`).

`Coeffs` contain the rock fractions and masks: `e = ϕ ηve` and `g = ϕ² γ_eff` in cells, `h = ϕ ηve` on
edges, zero where `isvalid_*` fails, and `f` the vertical free-surface term
`-θΔt min(∂z(ρg), 0)` on z-faces. In 3D the residual (`variational_momentum3D`) and the diagonal
(`_weighted_penalty`, `_weighted_ηve_*`) use the same values. The theorems allow larger ones in `D`.

* `energy`: `⟨X', S A X⟩ = form X' X`, symmetric by `form_symm`, with `S` the control volumes.
* `eigenvalue_le_six`: every eigenvalue of `D⁻¹A` lies in `[0, 6]`, `D` being the diagonal of
  `_Gershgorin_Stokes3D_SchurComplement!`.
* `eigenvalue_le`: the bound is `max(4, 6 γ / (γ + 4/3 η))` over the cells, so `4` if `γ ≤ 8/3 η`.
-/
namespace JustRelax.Operator3D

open Finset

/-- A wrapped tensor-product grid with walls. -/
structure Grid (ι : Type*) where
  /-- The next cell in direction `d`. -/
  s : Fin 3 → Equiv.Perm ι
  w : Fin 3 → ι → ℝ
  dist : Fin 3 → ι → ℝ
  /-- The lower `d`-face of the cell is the low wall of the domain. -/
  low : Fin 3 → ι → Prop
  /-- The lower `d`-face of the cell is the high wall of the domain. -/
  high : Fin 3 → ι → Prop
  w_pos : ∀ d i, 0 < w d i
  dist_pos : ∀ d i, 0 < dist d i
  w_shift : ∀ {c d}, c ≠ d → ∀ i, w d (s c i) = w d i
  dist_shift : ∀ {c d}, c ≠ d → ∀ i, dist d (s c i) = dist d i
  low_shift : ∀ {c d}, c ≠ d → ∀ i, low d (s c i) ↔ low d i
  high_shift : ∀ {c d}, c ≠ d → ∀ i, high d (s c i) ↔ high d i

/-- Coefficients in cells (`e`, `g`), on the edges of each pair of directions (`h`) and on faces
(`f`, the free-surface term, zero except for the vertical component). -/
structure Coeffs (ι : Type*) where
  e : ι → ℝ
  g : ι → ℝ
  h : Fin 3 → Fin 3 → ι → ℝ
  f : Fin 3 → ι → ℝ
  symm : ∀ c d i, h c d i = h d c i

variable {ι : Type*}

/-- Every coefficient is nonnegative. -/
structure Coeffs.Nonneg (a : Coeffs ι) : Prop where
  e : ∀ i, 0 ≤ a.e i
  g : ∀ i, 0 ≤ a.g i
  h : ∀ c d i, 0 ≤ a.h c d i
  f : ∀ c i, 0 ≤ a.f c i

/-- Every coefficient of `a` is at most that of `b`. -/
structure Coeffs.Le (a b : Coeffs ι) : Prop where
  e : ∀ i, a.e i ≤ b.e i
  g : ∀ i, a.g i ≤ b.g i
  h : ∀ c d i, a.h c d i ≤ b.h c d i
  f : ∀ c i, a.f c i ≤ b.f c i

/-- A velocity node: component and cell. -/
abbrev Node (ι : Type*) := Fin 3 × ι

namespace Grid
variable (G : Grid ι)

/-- The previous cell in direction `d`. -/
def b (d : Fin 3) (i : ι) : ι := (G.s d).symm i

@[simp] theorem s_b (d : Fin 3) (i : ι) : G.s d (G.b d i) = i := (G.s d).apply_symm_apply i
@[simp] theorem b_s (d : Fin 3) (i : ι) : G.b d (G.s d i) = i := (G.s d).symm_apply_apply i

/-- Volume of the cell. -/
noncomputable def vol (i : ι) : ℝ := ∏ d, G.w d i

/-- Control volume of the velocity node `(c, i)`: `dist` along `c` and cell widths across. -/
noncomputable def cv (c : Fin 3) (i : ι) : ℝ := G.dist c i * ∏ d ∈ univ.erase c, G.w d i

theorem vol_eq (c : Fin 3) (i : ι) : G.vol i = G.w c i * ∏ d ∈ univ.erase c, G.w d i :=
  (mul_prod_erase univ (fun d => G.w d i) (mem_univ c)).symm

theorem vol_pos (i : ι) : 0 < G.vol i := prod_pos fun d _ => G.w_pos d i

theorem cv_eq (c : Fin 3) (i : ι) : G.cv c i = G.vol i * G.dist c i / G.w c i := by
  have := (G.w_pos c i).ne'
  rw [G.vol_eq c, cv]; field_simp

theorem cv_pos (c : Fin 3) (i : ι) : 0 < G.cv c i :=
  mul_pos (G.dist_pos c i) (prod_pos fun d _ => G.w_pos d i)

theorem area_shift (d : Fin 3) (i : ι) :
    G.vol (G.s d i) / G.w d (G.s d i) = G.vol i / G.w d i := by
  have h : ∀ j, G.vol j / G.w d j = ∏ b ∈ univ.erase d, G.w b j := fun j => by
    have := (G.w_pos d j).ne'
    rw [G.vol_eq d]; field_simp
  rw [h, h]
  exact prod_congr rfl fun b hb => G.w_shift (ne_of_mem_erase hb).symm i

theorem cv_shift {c d : Fin 3} (h : c ≠ d) (i : ι) :
    G.cv c (G.s d i) / G.w d (G.s d i) = G.cv c i / G.w d i := by
  have h1 := G.area_shift d i
  rw [cv_eq, cv_eq, G.dist_shift h.symm, G.w_shift h.symm]
  calc _ = G.vol (G.s d i) / G.w d (G.s d i) * (G.dist c i / G.w c i) := by ring
    _ = _ := by rw [h1]; ring

end Grid

variable (G : Grid ι) (r : Fin 3 → Fin 3 → ι → ℝ) (a : Coeffs ι) (X : Node ι → ℝ)

/-! ### The rows of the kernels -/

/-- Normal strain rate `∂V_d/∂x_d` in cell `i`. -/
noncomputable def nrm (d : Fin 3) (i : ι) : ℝ := (X (d, G.s d i) - X (d, i)) / G.w d i

/-- Divergence of cell `i`. -/
noncomputable def dvg (i : ι) : ℝ := ∑ d, nrm G X d i

/-- `τ_cc - θc` in cell `i`: twice the viscosity times the deviatoric strain rate, plus the penalty
term. -/
noncomputable def σ (c : Fin 3) (i : ι) : ℝ :=
  2 * a.e i * (nrm G X c i - dvg G X i / 3) + a.g i * dvg G X i

open Classical in
/-- `∂V_c/∂x_d` on the edge `i`, for `d ≠ c`. Beyond a wall the kernel reads the ghost value
`r c d i` times the first interior velocity: `1` for free slip, `-1` for no slip. -/
noncomputable def tdiff (c d : Fin 3) (i : ι) : ℝ :=
  (if G.low d i then X (c, i) - r c d i * X (c, i)
    else if G.high d i then r c d i * X (c, G.b d i) - X (c, G.b d i)
    else X (c, i) - X (c, G.b d i)) / G.dist d i

/-- Shear stress `τ_cd` on the edge `i`: the viscosity times twice the shear strain rate. -/
noncomputable def τ (c d : Fin 3) (i : ι) : ℝ :=
  a.h c d i * (tdiff G r X c d i + tdiff G r X d c i)

/-- Row of `A` for the node `(c, i)`: the linear part of minus the momentum residual. -/
noncomputable def row (c : Fin 3) (i : ι) : ℝ :=
  -((σ G a X c i - σ G a X c (G.b c i)) / G.dist c i +
      ∑ d ∈ univ.erase c, (τ G r a X c d (G.s d i) - τ G r a X c d i) / G.w d i) +
    a.f c i * X (c, i)

/-- The coefficient `γ + 4/3 η` of the normal couplings. -/
noncomputable def Coeffs.normal (i : ι) : ℝ := a.g i + 4 / 3 * a.e i

/-- Diagonal of `_Gershgorin_Stokes3D_SchurComplement!`, with the vertical free-surface term. -/
noncomputable def diag (c : Fin 3) (i : ι) : ℝ :=
  a.normal i / (G.dist c i * G.w c i) + a.normal (G.b c i) / (G.dist c i * G.w c (G.b c i)) +
    ∑ d ∈ univ.erase c, (a.h c d (G.s d i) / (G.w d i * G.dist d (G.s d i)) +
      a.h c d i / (G.w d i * G.dist d i)) +
    a.f c i

/-- `act` holds the unknowns, neither prescribed nor eliminated. Wall-normal velocities are not
unknowns, and neither is anything outside the domain. -/
structure Unknowns (act : Node ι → Prop) : Prop where
  low : ∀ d i, G.low d i → ¬act (d, i)
  high : ∀ d i, G.high d i → ¬act (d, i)
  below : ∀ {c d}, c ≠ d → ∀ i, G.low d i → ¬act (c, G.b d i)
  above : ∀ {c d}, c ≠ d → ∀ i, G.high d i → ¬act (c, i)

/-- Ghost ratios for which the diagonal of the solver suffices. No slip is `-1`, free slip `1`. -/
def Admissible : Prop := ∀ c d i, -3 ≤ r c d i ∧ r c d i ≤ 1

/-! ### Couplings

`K c d i` is the coupling of component `c` between the cells `G.b d i` and `i`, times the control
volume: minus the off-diagonal entry of `S A`. -/

/-- Coupling of `V_c` between cells `G.b d i` and `i`. -/
noncomputable def K (c d : Fin 3) (i : ι) : ℝ :=
  if d = c then G.cv c i / G.dist c i * (a.normal (G.b c i) / G.w c (G.b c i))
  else G.cv c i / G.w d i * (a.h c d i / G.dist d i)

open Classical in
/-- `1` on the edges that lie on a wall, where only one of the two nodes exists. -/
noncomputable def wall (c d : Fin 3) (i : ι) : ℝ := if d ≠ c ∧ (G.low d i ∨ G.high d i) then 1 else 0

/-- Difference of component `c` across the lower `d`-face of cell `i`. -/
def dif (c d : Fin 3) (i : ι) : ℝ := X (c, i) - X (c, G.b d i)

variable [Fintype ι]

/-- `Σ K (V_c(i) - V_c(i - e_d))²`, with the wall terms counted `1 + t` times, plus the free-surface
term: the part of the operator that couples a component to itself, as the solver's diagonal sees it. -/
noncomputable def lap (t : ℝ) : ℝ :=
  ∑ c, (∑ d, ∑ i, (1 + t * wall G c d i) * (K G a c d i * dif G X c d i ^ 2) +
    ∑ i, G.cv c i * (a.f c i * X (c, i) ^ 2))

/-- The form `⟨X', S A X⟩` in strain rates: cells, edges, and the free-surface term. -/
noncomputable def form (X' : Node ι → ℝ) : ℝ :=
  ∑ i, G.vol i * (2 * a.e i * (∑ c, nrm G X c i * nrm G X' c i - dvg G X i * dvg G X' i / 3) +
      a.g i * (dvg G X i * dvg G X' i)) +
    ∑ c, ∑ d ∈ univ.erase c, ∑ i, G.cv c i / G.w d i * (τ G r a X c d i * dif G X' c d i) +
    ∑ c, ∑ i, G.cv c i * (a.f c i * (X (c, i) * X' (c, i)))

variable {G r a X}

/-- Summation by parts along a permutation. -/
theorem sum_parts (e : Equiv.Perm ι) (A f p : ι → ℝ) (hA : ∀ i, A (e i) = A i) :
    ∑ i, A i * (f i * (p (e.symm i) - p i)) = ∑ i, A i * (p i * (f (e i) - f i)) := by
  have h : ∑ i, A i * (f i * p (e.symm i)) = ∑ i, A i * (p i * f (e i)) := by
    rw [← Equiv.sum_comp e]
    exact sum_congr rfl fun i _ => by rw [hA, Equiv.symm_apply_apply]; ring
  calc _ = ∑ i, A i * (f i * p (e.symm i)) - ∑ i, A i * (f i * p i) := by
        rw [← sum_sub_distrib]; exact sum_congr rfl fun i _ => by ring
    _ = _ := by rw [h, ← sum_sub_distrib]; exact sum_congr rfl fun i _ => by ring

/-- **The operator is the matrix of a form.** `⟨X', S A X⟩ = form X' X` for all velocities. -/
theorem energy (X' : Node ι → ℝ) :
    ∑ c, ∑ i, G.cv c i * (X' (c, i) * row G r a X c i) = form G r a X X' := by
  have normal : ∀ c, ∑ i, G.cv c i / G.dist c i *
      (X' (c, i) * (σ G a X c (G.b c i) - σ G a X c i)) =
      ∑ i, G.vol i * (σ G a X c i * nrm G X' c i) := by
    intro c
    have hA : ∀ i, G.cv c i / G.dist c i = G.vol i / G.w c i := fun i => by
      have := (G.dist_pos c i).ne'; have := (G.w_pos c i).ne'
      rw [G.cv_eq]; field_simp
    simp only [hA]
    refine (sum_parts (G.s c) (fun i => G.vol i / G.w c i) (fun i => X' (c, i)) (σ G a X c)
      (G.area_shift c)).trans (sum_congr rfl fun i _ => ?_)
    unfold nrm; ring
  have trans : ∀ c, ∀ d ∈ univ.erase c, ∑ i, G.cv c i / G.w d i *
      (X' (c, i) * (τ G r a X c d i - τ G r a X c d (G.s d i))) =
      ∑ i, G.cv c i / G.w d i * (τ G r a X c d i * dif G X' c d i) := by
    intro c d hd
    have h := sum_parts (G.s d).symm (fun i => G.cv c i / G.w d i) (fun i => X' (c, i))
      (τ G r a X c d) (fun i => by
        have := G.cv_shift (ne_of_mem_erase hd).symm ((G.s d).symm i)
        rw [Equiv.apply_symm_apply] at this; exact this.symm)
    simp only [Equiv.symm_symm] at h
    have e1 : ∑ i, G.cv c i / G.w d i * (X' (c, i) * (τ G r a X c d i - τ G r a X c d (G.s d i))) =
        -∑ i, G.cv c i / G.w d i * (X' (c, i) * (τ G r a X c d (G.s d i) - τ G r a X c d i)) := by
      rw [← sum_neg_distrib]; exact sum_congr rfl fun i _ => by ring
    rw [e1, h, ← sum_neg_distrib]
    exact sum_congr rfl fun i _ => by unfold dif Grid.b; ring
  have split : ∀ c, ∑ i, G.cv c i * (X' (c, i) * row G r a X c i) =
      ∑ i, G.vol i * (σ G a X c i * nrm G X' c i) +
        ∑ d ∈ univ.erase c, ∑ i, G.cv c i / G.w d i * (τ G r a X c d i * dif G X' c d i) +
        ∑ i, G.cv c i * (a.f c i * (X (c, i) * X' (c, i))) := by
    intro c
    rw [← normal, ← sum_congr rfl (trans c), sum_comm, ← sum_add_distrib, ← sum_add_distrib]
    refine sum_congr rfl fun i _ => ?_
    have e1 : ∑ d ∈ univ.erase c, G.cv c i / G.w d i *
        (X' (c, i) * (τ G r a X c d i - τ G r a X c d (G.s d i))) =
        -(G.cv c i * X' (c, i) *
          ∑ d ∈ univ.erase c, (τ G r a X c d (G.s d i) - τ G r a X c d i) / G.w d i) := by
      rw [mul_sum, ← sum_neg_distrib]; exact sum_congr rfl fun d _ => by ring
    rw [e1, row]; ring
  rw [sum_congr rfl fun c _ => split c]
  simp only [sum_add_distrib]
  rw [form, sum_comm (s := univ) (t := univ) (f := fun c i => G.vol i * (σ G a X c i * nrm G X' c i))]
  congr 2
  refine sum_congr rfl fun i _ => ?_
  rw [← mul_sum]
  congr 1
  simp only [σ, Fin.sum_univ_three, dvg]
  ring

/-! ### Edges -/

theorem sum_swap (F : Fin 3 → Fin 3 → ℝ) :
    ∑ c, ∑ d ∈ univ.erase c, F c d = ∑ c, ∑ d ∈ univ.erase c, F d c :=
  sum_comm' fun c d => by simp [ne_comm]

/-- `1 - r` on a wall edge, `1` elsewhere. -/
noncomputable def slip (G : Grid ι) (r : Fin 3 → Fin 3 → ι → ℝ) (c d : Fin 3) (i : ι) : ℝ :=
  open Classical in if G.low d i ∨ G.high d i then 1 - r c d i else 1

variable {act : Node ι → Prop}

omit [Fintype ι] in
theorem tdiff_eq (hU : Unknowns G act) (hX : ∀ n, ¬act n → X n = 0) {c d : Fin 3} (h : c ≠ d)
    (i : ι) : tdiff G r X c d i = slip G r c d i * (dif G X c d i / G.dist d i) := by
  unfold tdiff slip dif
  by_cases h1 : G.low d i
  · simp only [h1, true_or, ite_true, hX _ (hU.below h i h1)]; ring
  · by_cases h2 : G.high d i
    · simp only [h1, h2, or_true, ite_true, ite_false, hX _ (hU.above h i h2)]; ring
    · simp only [h1, h2, or_self, ite_false]; ring

omit [Fintype ι] in
/-- The velocity normal to a wall vanishes on it, and so does its difference along the wall. -/
theorem dif_wall (hU : Unknowns G act) (hX : ∀ n, ¬act n → X n = 0) {c d : Fin 3} (h : c ≠ d)
    {i : ι} (hw : G.low d i ∨ G.high d i) : dif G X d c i = 0 := by
  have hb : G.low d (G.b c i) ∨ G.high d (G.b c i) := by
    have h1 := G.low_shift h (G.b c i); have h2 := G.high_shift h (G.b c i)
    rw [G.s_b] at h1 h2
    rwa [← h1, ← h2]
  have z : ∀ j, G.low d j ∨ G.high d j → X (d, j) = 0 := fun j hj =>
    hX _ (hj.elim (hU.low d j) (hU.high d j))
  rw [dif, z i hw, z _ hb, sub_zero]

/-- Edge term, symmetric in the two directions and in the two velocities. -/
noncomputable def edge (G : Grid ι) (r : Fin 3 → Fin 3 → ι → ℝ) (a : Coeffs ι) (X X' : Node ι → ℝ)
    (c d : Fin 3) (i : ι) : ℝ :=
  G.vol i * (G.dist c i / G.w c i) * (G.dist d i / G.w d i) * (a.h c d i *
    ((slip G r c d i * (dif G X c d i / G.dist d i) + slip G r d c i * (dif G X d c i / G.dist c i)) *
      (dif G X' c d i / G.dist d i + dif G X' d c i / G.dist c i)))

theorem two_shear (hU : Unknowns G act) (hX : ∀ n, ¬act n → X n = 0) (X' : Node ι → ℝ) :
    2 * ∑ c, ∑ d ∈ univ.erase c, ∑ i, G.cv c i / G.w d i * (τ G r a X c d i * dif G X' c d i) =
      ∑ c, ∑ d ∈ univ.erase c, ∑ i, edge G r a X X' c d i := by
  set F : Fin 3 → Fin 3 → ℝ := fun c d =>
    ∑ i, G.cv c i / G.w d i * (τ G r a X c d i * dif G X' c d i) with hF
  have h : 2 * ∑ c, ∑ d ∈ univ.erase c, F c d = ∑ c, ∑ d ∈ univ.erase c, (F c d + F d c) := by
    simp only [sum_add_distrib]
    rw [← sum_swap F]; ring
  rw [h]
  refine sum_congr rfl fun c _ => sum_congr rfl fun d hd => ?_
  have hcd : c ≠ d := (ne_of_mem_erase hd).symm
  simp only [hF]
  rw [← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  have := (G.dist_pos c i).ne'; have := (G.dist_pos d i).ne'
  have := (G.w_pos c i).ne'; have := (G.w_pos d i).ne'
  unfold τ edge
  rw [tdiff_eq hU hX hcd, tdiff_eq hU hX hcd.symm, G.cv_eq, G.cv_eq, a.symm d c]
  field_simp
  ring

/-- **`S A` is symmetric** on the unknowns. -/
theorem form_symm (hU : Unknowns G act) (hX : ∀ n, ¬act n → X n = 0) {X' : Node ι → ℝ}
    (hX' : ∀ n, ¬act n → X' n = 0) : form G r a X X' = form G r a X' X := by
  have h : ∑ c, ∑ d ∈ univ.erase c, ∑ i, G.cv c i / G.w d i * (τ G r a X c d i * dif G X' c d i) =
      ∑ c, ∑ d ∈ univ.erase c, ∑ i, G.cv c i / G.w d i * (τ G r a X' c d i * dif G X c d i) := by
    have h1 := two_shear (r := r) (a := a) hU hX X'
    have h2 := two_shear (r := r) (a := a) hU hX' X
    have h3 : ∑ c, ∑ d ∈ univ.erase c, ∑ i, edge G r a X X' c d i =
        ∑ c, ∑ d ∈ univ.erase c, ∑ i, edge G r a X' X c d i := by
      refine sum_congr rfl fun c _ => sum_congr rfl fun d hd => sum_congr rfl fun i _ => ?_
      have hcd : c ≠ d := (ne_of_mem_erase hd).symm
      unfold edge
      by_cases w1 : G.low d i ∨ G.high d i
      · rw [dif_wall hU hX hcd w1, dif_wall hU hX' hcd w1]; ring
      · by_cases w2 : G.low c i ∨ G.high c i
        · rw [dif_wall hU hX hcd.symm w2, dif_wall hU hX' hcd.symm w2]; ring
        · simp only [slip, w1, w2, ite_false]; ring
    linarith
  unfold form
  rw [h]
  congr 1
  · congr 1
    refine sum_congr rfl fun i _ => ?_
    simp only [Fin.sum_univ_three]; ring
  · exact sum_congr rfl fun c _ => sum_congr rfl fun i _ => by ring

/-! ### The bound -/

omit [Fintype ι] in
theorem K_nonneg (ha : a.Nonneg) (c d : Fin 3) (i : ι) : 0 ≤ K G a c d i := by
  have h1 := G.cv_pos c i; have h2 := G.dist_pos c i; have h3 := G.w_pos c (G.b c i)
  have h4 := G.w_pos d i; have h5 := G.dist_pos d i
  have := ha.e (G.b c i); have := ha.g (G.b c i); have := ha.h c d i
  unfold K Coeffs.normal
  split_ifs <;> positivity

omit [Fintype ι] in
/-- **The diagonal of the solver.** `S D` at a node is the sum of the six couplings that end there,
walls included, plus the free-surface term. -/
theorem cv_mul_diag (c : Fin 3) (i : ι) :
    G.cv c i * diag G a c i = ∑ d, (K G a c d i + K G a c d (G.s d i)) + G.cv c i * a.f c i := by
  rw [← add_sum_erase _ _ (mem_univ c)]
  have h0 : ∑ d ∈ univ.erase c, (K G a c d i + K G a c d (G.s d i)) =
      G.cv c i * ∑ d ∈ univ.erase c, (a.h c d (G.s d i) / (G.w d i * G.dist d (G.s d i)) +
        a.h c d i / (G.w d i * G.dist d i)) := by
    rw [mul_sum]
    refine sum_congr rfl fun d hd => ?_
    have hdc := ne_of_mem_erase hd
    simp only [K, hdc, ite_false]
    rw [G.cv_shift hdc.symm]
    simp only [div_eq_mul_inv, mul_inv]; ring
  have h1 : K G a c c (G.s c i) = G.cv c i / G.dist c i * (a.normal i / G.w c i) := by
    have e : ∀ j, G.cv c j / G.dist c j = G.vol j / G.w c j := fun j => by
      have := (G.dist_pos c j).ne'; have := (G.w_pos c j).ne'
      rw [G.cv_eq]; field_simp
    simp only [K, ite_true, G.b_s, e, G.area_shift]
  have h2 : K G a c c i = G.cv c i / G.dist c i * (a.normal (G.b c i) / G.w c (G.b c i)) := by
    simp only [K, ite_true]
  rw [h0, h1, h2, diag]
  simp only [div_eq_mul_inv, mul_inv]; ring

omit [Fintype ι] in
theorem wall_bounds (c d : Fin 3) (i : ι) : 0 ≤ wall G c d i ∧ wall G c d i ≤ 1 := by
  unfold wall; split_ifs <;> norm_num

theorem lap_nonneg (ha : a.Nonneg) {t : ℝ} (ht : 0 ≤ t) : 0 ≤ lap G a X t := by
  refine sum_nonneg fun c _ => add_nonneg (sum_nonneg fun d _ => sum_nonneg fun i _ => ?_)
    (sum_nonneg fun i _ => ?_)
  · have := (wall_bounds (G := G) c d i).1; have := K_nonneg (G := G) ha c d i
    positivity
  · have := G.cv_pos c i; have := ha.f c i
    positivity

omit [Fintype ι] in
/-- Across a wall edge at most one of the two velocities is not zero. -/
theorem wall_dif (hU : Unknowns G act) (hX : ∀ n, ¬act n → X n = 0) {c d : Fin 3} {i : ι} :
    wall G c d i * dif G X c d i ^ 2 = wall G c d i * (X (c, i) ^ 2 + X (c, G.b d i) ^ 2) := by
  unfold wall dif
  split_ifs with h
  · rcases h with ⟨h0, h1 | h1⟩
    · rw [hX _ (hU.below h0.symm i h1)]; ring
    · rw [hX _ (hU.above h0.symm i h1)]; ring
  · ring

theorem sum_diag :
    ∑ c, ∑ i, G.cv c i * (diag G a c i * X (c, i) ^ 2) =
      ∑ c, (∑ d, ∑ i, K G a c d i * (X (c, i) ^ 2 + X (c, G.b d i) ^ 2) +
        ∑ i, G.cv c i * (a.f c i * X (c, i) ^ 2)) := by
  refine sum_congr rfl fun c _ => ?_
  have h : ∀ d, ∑ i, K G a c d i * (X (c, i) ^ 2 + X (c, G.b d i) ^ 2) =
      ∑ i, (K G a c d i + K G a c d (G.s d i)) * X (c, i) ^ 2 := by
    intro d
    simp only [mul_add, add_mul, sum_add_distrib]
    congr 1
    rw [← Equiv.sum_comp (G.s d)]
    exact sum_congr rfl fun i _ => by rw [G.b_s]
  rw [sum_congr rfl fun d _ => h d, sum_comm, ← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  rw [← mul_assoc, cv_mul_diag, ← sum_mul]; ring

/-- The one-component part, walls counted twice, is at most `2 S D`. -/
theorem lap_le_diag (hU : Unknowns G act) (hX : ∀ n, ¬act n → X n = 0) (ha : a.Nonneg) :
    lap G a X 1 ≤ 2 * ∑ c, ∑ i, G.cv c i * (diag G a c i * X (c, i) ^ 2) := by
  rw [sum_diag, lap, mul_sum]
  refine sum_le_sum fun c _ => ?_
  rw [mul_add, mul_sum, mul_sum]
  refine add_le_add (sum_le_sum fun d _ => ?_) (sum_le_sum fun i _ => ?_)
  · rw [mul_sum]
    refine sum_le_sum fun i _ => ?_
    have hK := K_nonneg (G := G) ha c d i
    have hw := wall_dif (G := G) (c := c) (d := d) (i := i) hU hX
    obtain ⟨w0, w1⟩ := wall_bounds (G := G) c d i
    have h1 : (1 + 1 * wall G c d i) * dif G X c d i ^ 2 ≤
        2 * (X (c, i) ^ 2 + X (c, G.b d i) ^ 2) := by
      by_cases hz : d ≠ c ∧ (G.low d i ∨ G.high d i)
      · have e : wall G c d i = 1 := by unfold wall; rw [ite_eq_left hz]
        rw [e] at hw ⊢; linarith
      · have e : wall G c d i = 0 := by unfold wall; rw [ite_eq_right hz]
        rw [e]; unfold dif
        nlinarith [sq_nonneg (X (c, i) + X (c, G.b d i))]
    calc _ = K G a c d i * ((1 + 1 * wall G c d i) * dif G X c d i ^ 2) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left h1 hK
      _ = _ := by ring
  · have := G.cv_pos c i; have := ha.f c i
    have : 0 ≤ G.cv c i * (a.f c i * X (c, i) ^ 2) := by positivity
    linarith

/-- Two of the squares behind a cell: the deviatoric part and the divergence, with
`Σ_c a_c² - (Σ_c a_c)² / 3 ≥ 0`. -/
theorem cell_nonneg {e g : ℝ} (he : 0 ≤ e) (hg : 0 ≤ g) (a : Fin 3 → ℝ) :
    0 ≤ 2 * e * (∑ c, a c * a c - (∑ c, a c) * (∑ c, a c) / 3) +
      g * ((∑ c, a c) * (∑ c, a c)) := by
  simp only [Fin.sum_univ_three]
  have h1 : 0 ≤ a 0 * a 0 + a 1 * a 1 + a 2 * a 2 -
      (a 0 + a 1 + a 2) * (a 0 + a 1 + a 2) / 3 := by
    nlinarith [sq_nonneg (a 0 - a 1), sq_nonneg (a 0 - a 2), sq_nonneg (a 1 - a 2)]
  have := mul_self_nonneg (a 0 + a 1 + a 2)
  positivity

/-- **Cell bound.** The form of a cell has the eigenvalues `2η` (twice) and `3γ` on the three normal
strain rates. The solver's coefficient is `γ + 4/3 η`. -/
theorem cell_le {e g κ Λ : ℝ} (h1 : 4 * e ≤ Λ * κ) (h2 : 6 * g ≤ Λ * κ)
    (a : Fin 3 → ℝ) :
    2 * e * (∑ c, a c * a c - (∑ c, a c) * (∑ c, a c) / 3) + g * ((∑ c, a c) * (∑ c, a c)) ≤
      Λ / 2 * (κ * ∑ c, a c ^ 2) := by
  simp only [Fin.sum_univ_three]
  have h3 : 0 ≤ a 0 * a 0 + a 1 * a 1 + a 2 * a 2 -
      (a 0 + a 1 + a 2) * (a 0 + a 1 + a 2) / 3 := by
    nlinarith [sq_nonneg (a 0 - a 1), sq_nonneg (a 0 - a 2), sq_nonneg (a 1 - a 2)]
  have h4 := mul_self_nonneg (a 0 + a 1 + a 2)
  nlinarith [mul_nonneg (sub_nonneg.mpr h1) h3, mul_nonneg (sub_nonneg.mpr h2) h4]

/-- `S A` is positive semidefinite. -/
theorem form_nonneg (hU : Unknowns G act) (hX : ∀ n, ¬act n → X n = 0) (ha : a.Nonneg)
    (hr : Admissible r) : 0 ≤ form G r a X X := by
  have hS : 0 ≤ ∑ c, ∑ d ∈ univ.erase c, ∑ i, edge G r a X X c d i := by
    refine sum_nonneg fun c _ => sum_nonneg fun d hd => sum_nonneg fun i _ => ?_
    have hcd : c ≠ d := (ne_of_mem_erase hd).symm
    have := G.vol_pos i; have := G.dist_pos c i; have := G.dist_pos d i
    have := G.w_pos c i; have := G.w_pos d i; have := ha.h c d i
    unfold edge
    refine mul_nonneg (by positivity) (mul_nonneg (by positivity) ?_)
    by_cases w1 : G.low d i ∨ G.high d i
    · rw [dif_wall hU hX hcd w1]
      simp only [slip, w1, ite_true, zero_div, mul_zero, add_zero]
      nlinarith [mul_nonneg (sub_nonneg.mpr (hr c d i).2)
        (mul_self_nonneg (dif G X c d i / G.dist d i))]
    · by_cases w2 : G.low c i ∨ G.high c i
      · rw [dif_wall hU hX hcd.symm w2]
        simp only [slip, w2, ite_true, zero_div, mul_zero, zero_add]
        nlinarith [mul_nonneg (sub_nonneg.mpr (hr d c i).2)
          (mul_self_nonneg (dif G X d c i / G.dist c i))]
      · simp only [slip, w1, w2, ite_false, one_mul]
        exact mul_self_nonneg _
  rw [← two_shear hU hX] at hS
  have h1 : 0 ≤ ∑ i, G.vol i * (2 * a.e i * (∑ c, nrm G X c i * nrm G X c i -
      dvg G X i * dvg G X i / 3) + a.g i * (dvg G X i * dvg G X i)) :=
    sum_nonneg fun i _ => mul_nonneg (G.vol_pos i).le (cell_nonneg (ha.e i) (ha.g i) _)
  have h2 : 0 ≤ ∑ c, ∑ i, G.cv c i * (a.f c i * (X (c, i) * X (c, i))) :=
    sum_nonneg fun c _ => sum_nonneg fun i _ =>
      mul_nonneg (G.cv_pos c i).le (mul_nonneg (ha.f c i) (mul_self_nonneg _))
  unfold form
  linarith

/-- **Cell bound with two normal strain rates**, as in 2D: the form of a cell has the eigenvalues `2η`
and `2/3 η + 2γ`. -/
theorem cell_le_planar {e g κ Λ : ℝ} (h1 : 4 * e ≤ Λ * κ) (h2 : 4 * g + 4 / 3 * e ≤ Λ * κ)
    (a : Fin 3 → ℝ) (h0 : a 2 = 0) :
    2 * e * (∑ c, a c * a c - (∑ c, a c) * (∑ c, a c) / 3) + g * ((∑ c, a c) * (∑ c, a c)) ≤
      Λ / 2 * (κ * ∑ c, a c ^ 2) := by
  simp only [Fin.sum_univ_three, h0]
  nlinarith [mul_nonneg (sub_nonneg.mpr h1) (sq_nonneg (a 0 - a 1)),
    mul_nonneg (sub_nonneg.mpr h2) (sq_nonneg (a 0 + a 1))]

/-- The cell term of `form` at a cell is at most `Λ/2` times the solver's normal coefficient times the
squared normal strain rates. -/
def CellBound (G : Grid ι) (a b : Coeffs ι) (X : Node ι → ℝ) (Λ : ℝ) : Prop :=
  ∀ i, 2 * a.e i * (∑ c, nrm G X c i * nrm G X c i - dvg G X i * dvg G X i / 3) +
    a.g i * (dvg G X i * dvg G X i) ≤ Λ / 2 * (b.normal i * ∑ c, nrm G X c i ^ 2)

omit [Fintype ι] in
theorem normal_bounds (ha : a.Nonneg) {b : Coeffs ι} (hab : a.Le b) {Λ : ℝ} (h4 : 4 ≤ Λ) (i : ι) :
    4 * a.e i ≤ Λ * b.normal i ∧ 4 * a.g i + 4 / 3 * a.e i ≤ Λ * b.normal i := by
  have hn : 0 ≤ b.normal i := by
    have := (ha.e i).trans (hab.e i); have := (ha.g i).trans (hab.g i)
    unfold Coeffs.normal; positivity
  have : 4 * b.normal i ≤ Λ * b.normal i := mul_le_mul_of_nonneg_right h4 hn
  have := hab.e i; have := hab.g i; have := ha.g i; have := ha.e i
  unfold Coeffs.normal at *
  constructor <;> linarith

omit [Fintype ι] in
/-- The cell bound in 3D: `Λ ≥ 4` and `6 γ ≤ Λ (γ + 4/3 η)`. -/
theorem cellBound (ha : a.Nonneg) {b : Coeffs ι} (hab : a.Le b) {Λ : ℝ} (h4 : 4 ≤ Λ)
    (hΛ : ∀ i, 6 * b.g i ≤ Λ * b.normal i) : CellBound G a b X Λ := fun i =>
  cell_le (normal_bounds ha hab h4 i).1 (le_trans (by linarith [hab.g i]) (hΛ i)) _

omit [Fintype ι] in
/-- **The cell bound without the third component**: with `X (2, ·) = 0`, `Λ ≥ 4` suffices for any
penalty. -/
theorem cellBound_planar (ha : a.Nonneg) {b : Coeffs ι} (hab : a.Le b) {Λ : ℝ} (h4 : 4 ≤ Λ)
    (hz : ∀ i, X (2, i) = 0) : CellBound G a b X Λ := fun i =>
  cell_le_planar (normal_bounds ha hab h4 i).1 (normal_bounds ha hab h4 i).2 _
    (by simp only [nrm, hz, sub_self, zero_div])

/-- **`S A ≤ (Λ/2) · (one-component part)`.** `a` holds the coefficients of the operator, `b` those of
the diagonal. `Λ` is at least `4`, and the cell terms satisfy `CellBound`. -/
theorem form_le_lap_of (hU : Unknowns G act) (hX : ∀ n, ¬act n → X n = 0) (ha : a.Nonneg)
    {b : Coeffs ι} (hab : a.Le b) (hr : Admissible r) {Λ : ℝ} (h4 : 4 ≤ Λ)
    (hC : CellBound G a b X Λ) : form G r a X X ≤ Λ / 2 * lap G b X 1 := by
  have cells : ∑ i, G.vol i * (2 * a.e i * (∑ c, nrm G X c i * nrm G X c i -
      dvg G X i * dvg G X i / 3) + a.g i * (dvg G X i * dvg G X i)) ≤
      Λ / 2 * ∑ c, ∑ i, (1 + 1 * wall G c c i) * (K G b c c i * dif G X c c i ^ 2) := by
    have e : ∀ c, ∑ i, (1 + 1 * wall G c c i) * (K G b c c i * dif G X c c i ^ 2) =
        ∑ i, G.vol i * (b.normal i * nrm G X c i ^ 2) := by
      intro c
      rw [← Equiv.sum_comp (G.s c)]
      refine sum_congr rfl fun i _ => ?_
      have e : ∀ j, G.cv c j / G.dist c j = G.vol j / G.w c j := fun j => by
        have := (G.dist_pos c j).ne'; have := (G.w_pos c j).ne'
        rw [G.cv_eq]; field_simp
      have := (G.w_pos c i).ne'
      simp only [K, ite_true, G.b_s, e, G.area_shift, wall, ne_eq, not_true, false_and, ite_false,
        dif, nrm]
      field_simp; ring
    rw [sum_congr rfl fun c _ => e c, sum_comm, mul_sum]
    refine sum_le_sum fun i _ => ?_
    rw [← mul_sum, ← mul_sum]
    calc _ ≤ G.vol i * (Λ / 2 * (b.normal i * ∑ c, nrm G X c i ^ 2)) :=
          mul_le_mul_of_nonneg_left (hC i) (G.vol_pos i).le
      _ = _ := by ring
  have edges : ∑ c, ∑ d ∈ univ.erase c, ∑ i, G.cv c i / G.w d i *
      (τ G r a X c d i * dif G X c d i) ≤
      Λ / 2 * ∑ c, ∑ d ∈ univ.erase c, ∑ i,
        (1 + 1 * wall G c d i) * (K G b c d i * dif G X c d i ^ 2) := by
    set F : Fin 3 → Fin 3 → ι → ℝ := fun c d i =>
      (1 + 1 * wall G c d i) * (K G b c d i * dif G X c d i ^ 2) with hF
    have h2 : 2 * ∑ c, ∑ d ∈ univ.erase c, ∑ i, F c d i =
        ∑ c, ∑ d ∈ univ.erase c, ∑ i, (F c d i + F d c i) := by
      simp only [sum_add_distrib]
      rw [← sum_swap fun c d => ∑ i, F c d i]; ring
    have h3 : ∑ c, ∑ d ∈ univ.erase c, ∑ i, edge G r a X X c d i ≤
        ∑ c, ∑ d ∈ univ.erase c, ∑ i, Λ / 2 * (F c d i + F d c i) := by
      refine sum_le_sum fun c _ => sum_le_sum fun d hd => sum_le_sum fun i _ => ?_
      have hdc := ne_of_mem_erase hd
      have hcd : c ≠ d := hdc.symm
      have v := G.vol_pos i; have dc := G.dist_pos c i; have dd := G.dist_pos d i
      have wc := G.w_pos c i; have wd := G.w_pos d i
      have ha' := ha.h c d i; have hb' := hab.h c d i
      set p := dif G X c d i / G.dist d i with hp
      set q := dif G X d c i / G.dist c i with hq
      set E := G.vol i * (G.dist c i / G.w c i) * (G.dist d i / G.w d i) with hE
      have E0 : 0 < E := by positivity
      have eF : F c d i = E * (b.h c d i * ((1 + 1 * wall G c d i) * p ^ 2)) := by
        simp only [hF, K, hdc, ite_false, G.cv_eq, hE, hp]
        field_simp
      have eF' : F d c i = E * (b.h c d i * ((1 + 1 * wall G d c i) * q ^ 2)) := by
        simp only [hF, K, hcd, ite_false, G.cv_eq, hE, hq, b.symm d c]
        field_simp
      have main : (slip G r c d i * p + slip G r d c i * q) * (p + q) ≤
          Λ / 2 * ((1 + 1 * wall G c d i) * p ^ 2 + (1 + 1 * wall G d c i) * q ^ 2) := by
        by_cases w1 : G.low d i ∨ G.high d i
        · have q0 : q = 0 := by rw [hq, dif_wall hU hX hcd w1, zero_div]
          have : wall G c d i = 1 := by unfold wall; rw [ite_eq_left ⟨hdc, w1⟩]
          have e1 : slip G r c d i = 1 - r c d i := by unfold slip; rw [ite_eq_left w1]
          rw [this, q0, e1]
          nlinarith [mul_nonneg (by linarith [(hr c d i).1] : 0 ≤ Λ - (1 - r c d i)) (sq_nonneg p)]
        · by_cases w2 : G.low c i ∨ G.high c i
          · have p0 : p = 0 := by rw [hp, dif_wall hU hX hcd.symm w2, zero_div]
            have : wall G d c i = 1 := by unfold wall; rw [ite_eq_left ⟨hcd, w2⟩]
            have e1 : slip G r d c i = 1 - r d c i := by unfold slip; rw [ite_eq_left w2]
            rw [this, p0, e1]
            nlinarith [mul_nonneg (by linarith [(hr d c i).1] : 0 ≤ Λ - (1 - r d c i))
              (sq_nonneg q)]
          · have e1 : slip G r c d i = 1 := by unfold slip; rw [ite_eq_right w1]
            have e2 : slip G r d c i = 1 := by unfold slip; rw [ite_eq_right w2]
            have e3 : wall G c d i = 0 := by unfold wall; rw [ite_eq_right fun h => w1 h.2]
            have e4 : wall G d c i = 0 := by unfold wall; rw [ite_eq_right fun h => w2 h.2]
            rw [e1, e2, e3, e4]
            nlinarith [sq_nonneg (p - q), mul_nonneg (by linarith : 0 ≤ Λ / 2 - 2)
              (add_nonneg (sq_nonneg p) (sq_nonneg q))]
      have R0 : 0 ≤ Λ / 2 * ((1 + 1 * wall G c d i) * p ^ 2 + (1 + 1 * wall G d c i) * q ^ 2) := by
        have := (wall_bounds (G := G) c d i).1; have := (wall_bounds (G := G) d c i).1
        have : 0 ≤ Λ := by linarith
        positivity
      have eE : edge G r a X X c d i =
          E * (a.h c d i * ((slip G r c d i * p + slip G r d c i * q) * (p + q))) := rfl
      rw [eF, eF', eE]
      calc _ ≤ E * (b.h c d i * (Λ / 2 * ((1 + 1 * wall G c d i) * p ^ 2 +
              (1 + 1 * wall G d c i) * q ^ 2))) :=
            mul_le_mul_of_nonneg_left ((mul_le_mul_of_nonneg_left main ha').trans
              (mul_le_mul_of_nonneg_right hb' R0)) E0.le
        _ = _ := by ring
    have h4 := two_shear (r := r) (a := a) hU hX X
    simp only [← mul_sum] at h3
    rw [← h2] at h3
    linarith
  have free : ∑ c, ∑ i, G.cv c i * (a.f c i * (X (c, i) * X (c, i))) ≤
      Λ / 2 * ∑ c, ∑ i, G.cv c i * (b.f c i * X (c, i) ^ 2) := by
    simp only [mul_sum]
    refine sum_le_sum fun c _ => sum_le_sum fun i _ => ?_
    have h1 : a.f c i * (X (c, i) * X (c, i)) ≤ b.f c i * X (c, i) ^ 2 := by
      rw [pow_two]; exact mul_le_mul_of_nonneg_right (hab.f c i) (mul_self_nonneg _)
    have h2 := mul_le_mul_of_nonneg_left h1 (G.cv_pos c i).le
    have h3 : 0 ≤ G.cv c i * (b.f c i * X (c, i) ^ 2) := by
      have := G.cv_pos c i; have := (ha.f c i).trans (hab.f c i); positivity
    nlinarith
  have e : lap G b X 1 = ∑ c, ∑ i, (1 + 1 * wall G c c i) * (K G b c c i * dif G X c c i ^ 2) +
      ∑ c, ∑ d ∈ univ.erase c, ∑ i, (1 + 1 * wall G c d i) * (K G b c d i * dif G X c d i ^ 2) +
      ∑ c, ∑ i, G.cv c i * (b.f c i * X (c, i) ^ 2) := by
    rw [lap, sum_add_distrib]
    congr 1
    rw [← sum_add_distrib]
    exact sum_congr rfl fun c _ => (add_sum_erase _ _ (mem_univ c)).symm
  rw [e, form]
  linarith

/-- **`S A ≤ (Λ/2) · (one-component part)`** for `Λ ≥ 4` and `6 γ ≤ Λ (γ + 4/3 η)` in every cell. -/
theorem form_le_lap (hU : Unknowns G act) (hX : ∀ n, ¬act n → X n = 0) (ha : a.Nonneg)
    {b : Coeffs ι} (hab : a.Le b) (hr : Admissible r) {Λ : ℝ} (h4 : 4 ≤ Λ)
    (hΛ : ∀ i, 6 * b.g i ≤ Λ * b.normal i) : form G r a X X ≤ Λ / 2 * lap G b X 1 :=
  form_le_lap_of hU hX ha hab hr h4 (cellBound ha hab h4 hΛ)

omit [Fintype ι] in
theorem Coeffs.Nonneg.of_le (ha : a.Nonneg) {b : Coeffs ι} (hab : a.Le b) : b.Nonneg :=
  ⟨fun i => (ha.e i).trans (hab.e i), fun i => (ha.g i).trans (hab.g i),
    fun c d i => (ha.h c d i).trans (hab.h c d i), fun c i => (ha.f c i).trans (hab.f c i)⟩

/-- **Jacobi bound in terms of the penalty.** Every eigenvalue of `D⁻¹A` on the unknowns lies in
`[0, Λ]` if `Λ ≥ 4` and `6 γ ≤ Λ (γ + 4/3 η)` in every cell. -/
theorem eigenvalue_le (hU : Unknowns G act) (ha : a.Nonneg) {b : Coeffs ι} (hab : a.Le b)
    (hr : Admissible r) {Λ : ℝ} (h4 : 4 ≤ Λ) (hΛ : ∀ i, 6 * b.g i ≤ Λ * b.normal i)
    (hD : ∀ c i, act (c, i) → 0 < diag G b c i) (hX : ∀ n, ¬act n → X n = 0) (hne : X ≠ 0) {μ : ℝ}
    (h : ∀ c i, act (c, i) → row G r a X c i = μ * (diag G b c i * X (c, i))) :
    0 ≤ μ ∧ μ ≤ Λ := by
  set Q := ∑ c, ∑ i, G.cv c i * (diag G b c i * X (c, i) ^ 2) with hQ
  have e : form G r a X X = μ * Q := by
    rw [← energy, hQ, mul_sum]
    refine sum_congr rfl fun c _ => ?_
    rw [mul_sum]
    refine sum_congr rfl fun i _ => ?_
    by_cases hi : act (c, i)
    · rw [h c i hi]; ring
    · rw [hX _ hi]; ring
  have nn : ∀ c i, 0 ≤ G.cv c i * (diag G b c i * X (c, i) ^ 2) := by
    intro c i
    by_cases hi : act (c, i)
    · have := G.cv_pos c i; have := hD c i hi; positivity
    · rw [hX _ hi]; simp
  have pos : 0 < Q := by
    obtain ⟨⟨c, i⟩, hn⟩ := Function.ne_iff.mp hne
    have hn : X (c, i) ≠ 0 := hn
    have hi : act (c, i) := by by_contra hi; exact hn (hX _ hi)
    refine sum_pos' (fun c _ => sum_nonneg fun i _ => nn c i) ⟨c, mem_univ _, ?_⟩
    refine sum_pos' (fun i _ => nn c i) ⟨i, mem_univ _, ?_⟩
    have := G.cv_pos c i; have := hD c i hi; positivity
  have h1 := form_le_lap hU hX ha hab hr h4 hΛ
  have h2 := lap_le_diag hU hX (ha.of_le hab)
  have h3 := form_nonneg hU hX ha hr
  rw [e] at h1 h3
  refine ⟨nonneg_of_mul_nonneg_left h3 pos, le_of_mul_le_mul_right ?_ pos⟩
  nlinarith [mul_le_mul_of_nonneg_left h2 (by linarith : 0 ≤ Λ / 2)]

/-- **Every eigenvalue of `D⁻¹A` lies in `[0, 6]`**, for `D` the 3D diagonal of the solver: any
nonnegative viscosities, penalties and rock fractions, any spacing, periodic directions, free-slip and
no-slip walls, prescribed and eliminated rows, and the vertical free-surface term. -/
theorem eigenvalue_le_six (hU : Unknowns G act) (ha : a.Nonneg) {b : Coeffs ι} (hab : a.Le b)
    (hr : Admissible r) (hD : ∀ c i, act (c, i) → 0 < diag G b c i) (hX : ∀ n, ¬act n → X n = 0)
    (hne : X ≠ 0) {μ : ℝ}
    (h : ∀ c i, act (c, i) → row G r a X c i = μ * (diag G b c i * X (c, i))) : 0 ≤ μ ∧ μ ≤ 6 :=
  eigenvalue_le hU ha hab hr (by norm_num) (fun i => by
    have := (ha.of_le hab).e i; unfold Coeffs.normal; linarith) hD hX hne h

/-- With `γ ≤ 8/3 η` in every cell the constant is `4`, as in 2D. -/
theorem eigenvalue_le_four (hU : Unknowns G act) (ha : a.Nonneg) {b : Coeffs ι} (hab : a.Le b)
    (hr : Admissible r) (hγ : ∀ i, b.g i ≤ 8 / 3 * b.e i)
    (hD : ∀ c i, act (c, i) → 0 < diag G b c i) (hX : ∀ n, ¬act n → X n = 0) (hne : X ≠ 0) {μ : ℝ}
    (h : ∀ c i, act (c, i) → row G r a X c i = μ * (diag G b c i * X (c, i))) : 0 ≤ μ ∧ μ ≤ 4 :=
  eigenvalue_le hU ha hab hr le_rfl (fun i => by
    have := hγ i; unfold Coeffs.normal; linarith) hD hX hne h

end JustRelax.Operator3D
