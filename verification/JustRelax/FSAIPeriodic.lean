module

public import JustRelax.FSAIBound3D

@[expose] public section

/-!
`λmax(M A) ≤ 4` for the FSAI preconditioner of `src/preconditioner/fsai.jl` on a doubly periodic 2D
grid.

`torus` is the grid of `nx × ny` cells with the shifts of `JustRelax.Operator3D` wrapped in x and y and
a single cell layer in z (`s 2 = 1`). `planar` holds 2D coefficients on it: no couplings across z, and
the free-surface term on the y-faces. The rows of `G` hold a node and its west and south neighbors,
`G.b 0` and `G.b 1`; along a periodic axis the first row takes the last one as its neighbor
(`b_first`), as `fsai_factor!` does.

* `eigenvalue_le_four`: every eigenvalue of `M A` is at most `4`, for any number of cells.
* `K_z_planar`: with `planar` coefficients the coupling across z vanishes, so the lower neighbors of
  a row are its west and south neighbors.

A bounded direction is the wall layer of `JustRelax.Operator3D` in place of the wrap, and
`FSAIBound3D.eigenvalue_le_four_planar` covers it, so the bound holds for x-periodic, y-periodic and
doubly periodic grids alike.
-/
namespace JustRelax.FSAIPeriodic

open JustRelax.Operator3D JustRelax.FSAIBound3D Finset

variable {nx ny : ℕ}

/-- Shift in each direction: wrapped in x and y, the identity in z. -/
def shift (nx ny : ℕ) : Fin 3 → Equiv.Perm (Fin nx × Fin ny) :=
  ![(finRotate nx).prodCongr (Equiv.refl _), (Equiv.refl _).prodCongr (finRotate ny), Equiv.refl _]

/-- The doubly periodic grid with cell widths `wx`, `wy` and distances `dx`, `dy` across the lower
faces of the cells. -/
def torus (wx dx : Fin nx → ℝ) (wy dy : Fin ny → ℝ) (hwx : ∀ i, 0 < wx i) (hdx : ∀ i, 0 < dx i)
    (hwy : ∀ j, 0 < wy j) (hdy : ∀ j, 0 < dy j) : Grid (Fin nx × Fin ny) where
  s := shift nx ny
  w := ![fun i => wx i.1, fun i => wy i.2, fun _ => 1]
  dist := ![fun i => dx i.1, fun i => dy i.2, fun _ => 1]
  low _ _ := False
  high _ _ := False
  w_pos d i := by
    fin_cases d
    · exact hwx _
    · exact hwy _
    · exact one_pos
  dist_pos d i := by
    fin_cases d
    · exact hdx _
    · exact hdy _
    · exact one_pos
  w_shift {c d} h i := by fin_cases c <;> fin_cases d <;> first | exact absurd rfl h | rfl
  dist_shift {c d} h i := by fin_cases c <;> fin_cases d <;> first | exact absurd rfl h | rfl
  low_shift _ _ := Iff.rfl
  high_shift _ _ := Iff.rfl

/-- 2D coefficients: the shear coefficient `hxy` on the edges of x and y, none across z, and the
free-surface term `fy` on the y-faces. -/
def planar (e g hxy fy : Fin nx × Fin ny → ℝ) : Coeffs (Fin nx × Fin ny) where
  e := e
  g := g
  h c d i := ![![0, hxy i, 0], ![hxy i, 0, 0], ![0, 0, 0]] c d
  f c i := ![0, fy i, 0] c
  symm c d i := by fin_cases c <;> fin_cases d <;> rfl

variable {wx dx : Fin nx → ℝ} {wy dy : Fin ny → ℝ} {hwx : ∀ i, 0 < wx i} {hdx : ∀ i, 0 < dx i}
  {hwy : ∀ j, 0 < wy j} {hdy : ∀ j, 0 < dy j}

/-- **The seam.** The west neighbor of the first cell in x is the last one, and likewise in y. -/
theorem b_first {m n : ℕ} {wx dx : Fin (m + 1) → ℝ} {wy dy : Fin (n + 1) → ℝ}
    {hwx : ∀ i, 0 < wx i} {hdx : ∀ i, 0 < dx i} {hwy : ∀ j, 0 < wy j} {hdy : ∀ j, 0 < dy j}
    (i : Fin (m + 1)) (j : Fin (n + 1)) :
    (torus wx dx wy dy hwx hdx hwy hdy).b 0 (0, j) = (Fin.last m, j) ∧
      (torus wx dx wy dy hwx hdx hwy hdy).b 1 (i, 0) = (i, Fin.last n) := by
  constructor
  · rw [Grid.b, Equiv.symm_apply_eq]
    simp [torus, shift]
  · rw [Grid.b, Equiv.symm_apply_eq]
    simp [torus, shift]

/-- Nothing lies outside the domain. -/
theorem unknowns (act : Node (Fin nx × Fin ny) → Prop) :
    Unknowns (torus wx dx wy dy hwx hdx hwy hdy) act :=
  ⟨fun _ _ h => h.elim, fun _ _ h => h.elim, fun _ _ h => h.elim, fun _ _ h => h.elim⟩

/-- **The pattern.** With `planar` coefficients the coupling across z vanishes, so the lower neighbors
of a row of `Vx` or `Vy` are its west and south neighbors. -/
theorem K_z_planar (e g hxy fy : Fin nx × Fin ny → ℝ) {c : Fin 3} (hc : c ≠ 2)
    (i : Fin nx × Fin ny) : K (torus wx dx wy dy hwx hdx hwy hdy) (planar e g hxy fy) c 2 i = 0 := by
  fin_cases c
  · simp [K, planar]
  · simp [K, planar]
  · exact absurd rfl hc

/-- **`λmax(M A) ≤ 4` for FSAI on the doubly periodic grid**, with the wrapped pattern, for any
nonnegative coefficients and any number of cells. `Vz` is no unknown; the diagonals and pivots of the
unknowns must be positive. -/
theorem eigenvalue_le_four {a b : Coeffs (Fin nx × Fin ny)} {act : Node (Fin nx × Fin ny) → Prop}
    [DecidablePred act] (ha : a.Nonneg) (hab : a.Le b) (hz : ∀ i, ¬act (2, i))
    (hD : ∀ s, 0 < SD (torus wx dx wy dy hwx hdx hwy hdy) b act s)
    (hp : ∀ s, act s → 0 < FSAI.pivotSum (lower (torus wx dx wy dy hwx hdx hwy hdy) b act)
      (SD (torus wx dx wy dy hwx hdx hwy hdy) b act) s)
    {X : Node (Fin nx × Fin ny) → ℝ} {μ : ℝ} (hX : ∀ s, ¬act s → X s = 0) (hne : X ≠ 0)
    (h : ∀ s, backward (torus wx dx wy dy hwx hdx hwy hdy) b act
      (forward (torus wx dx wy dy hwx hdx hwy hdy) b act
        (applySA (torus wx dx wy dy hwx hdx hwy hdy) (fun _ _ _ => 1) a act X)) s = μ * X s) :
    μ ≤ 4 :=
  eigenvalue_le_four_planar (unknowns act) ha hab (fun _ _ _ => by norm_num) hz hD hp hX hne h

end JustRelax.FSAIPeriodic
