module

public import JustRelax.Operator
public import JustRelax.Operator3D
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds

@[expose] public section

/-!
The 3D momentum operator on a bounded box, written with the finite differences of `JustRelax.Grid`,
as an instance of `JustRelax.Operator3D`.

The box has `(N + 1) (M + 1) (L + 1)` cells, 0-based. `u k j l` is `Vx` on x-node `k`, `v i m l` is
`Vy` on y-node `m`, `w i j q` is `Vz` on z-node `q`; the other two indices are cells. `rowX`, `rowY`,
`rowZ` follow `compute_DR_residual_update_V!`, and `diagX`, `diagY`, `diagZ` follow
`_Gershgorin_Stokes3D_SchurComplement!`.

* `eigenvalue_le_six`: every eigenvalue of `D⁻¹A` lies in `[0, 6]`. `eigenvalue_le` refines the
  constant.
* `checkerboard`: an explicit eigenvector on a uniform grid. `six_sharp`: no constant below `6` holds
  for all penalties. `default_penalty`: with `γ = 20 η`, three cells per direction give an eigenvalue
  above `4`, so the constant of 2D does not hold.
-/
namespace JustRelax.Box3D

open JustRelax.Grid JustRelax.Operator Finset

/-- Coefficients at cells (`e`, `g`), edges (`hxy`, `hxz`, `hyz`) and z-faces (`f`). -/
structure Coeffs where
  e : ℕ → ℕ → ℕ → ℝ
  g : ℕ → ℕ → ℕ → ℝ
  hxy : ℕ → ℕ → ℕ → ℝ
  hxz : ℕ → ℕ → ℕ → ℝ
  hyz : ℕ → ℕ → ℕ → ℝ
  f : ℕ → ℕ → ℕ → ℝ

/-- Every coefficient is nonnegative. -/
structure Coeffs.Nonneg (a : Coeffs) : Prop where
  e : ∀ i j l, 0 ≤ a.e i j l
  g : ∀ i j l, 0 ≤ a.g i j l
  hxy : ∀ i j l, 0 ≤ a.hxy i j l
  hxz : ∀ i j l, 0 ≤ a.hxz i j l
  hyz : ∀ i j l, 0 ≤ a.hyz i j l
  f : ∀ i j l, 0 ≤ a.f i j l

/-- Every coefficient of `a` is at most that of `b`. -/
structure Coeffs.Le (a b : Coeffs) : Prop where
  e : ∀ i j l, a.e i j l ≤ b.e i j l
  g : ∀ i j l, a.g i j l ≤ b.g i j l
  hxy : ∀ i j l, a.hxy i j l ≤ b.hxy i j l
  hxz : ∀ i j l, a.hxz i j l ≤ b.hxz i j l
  hyz : ∀ i j l, a.hyz i j l ≤ b.hyz i j l
  f : ∀ i j l, a.f i j l ≤ b.f i j l

variable (x y z : ℕ → ℝ) (N M L : ℕ) (lo hi : Fin 3 → Fin 3 → ℝ) (a : Coeffs)
  (u v w : ℕ → ℕ → ℕ → ℝ)

/-- `∂Vx/∂x + ∂Vy/∂y + ∂Vz/∂z` in cell `(i, j, l)`. -/
noncomputable def dvg (i j l : ℕ) : ℝ :=
  dxi x (fun k => u k j l) i + dxi y (fun m => v i m l) j + dxi z (fun q => w i j q) l

/-- `τ_dd - θc` in cell `(i, j, l)` for the normal strain rate `s`. -/
noncomputable def σ (s : ℝ) (i j l : ℕ) : ℝ :=
  2 * a.e i j l * (s - dvg x y z u v w i j l / 3) + a.g i j l * dvg x y z u v w i j l

/-- `τxy` at x-node `k`, y-node `m`, cell `l`. `lo c d` and `hi c d` are the ghost ratios of component
`c` at the low and high wall in direction `d`. -/
noncomputable def τxy (k m l : ℕ) : ℝ := a.hxy k m l *
  (dt y M (lo 0 1) (hi 0 1) (fun j => u k j l) m + dt x N (lo 1 0) (hi 1 0) (fun i => v i m l) k)

/-- `τxz` at x-node `k`, cell `j`, z-node `q`. -/
noncomputable def τxz (k j q : ℕ) : ℝ := a.hxz k j q *
  (dt z L (lo 0 2) (hi 0 2) (fun l => u k j l) q + dt x N (lo 2 0) (hi 2 0) (fun i => w i j q) k)

/-- `τyz` at cell `i`, y-node `m`, z-node `q`. -/
noncomputable def τyz (i m q : ℕ) : ℝ := a.hyz i m q *
  (dt z L (lo 1 2) (hi 1 2) (fun l => v i m l) q + dt y M (lo 2 1) (hi 2 1) (fun j => w i j q) m)

/-- Row of `A` for `Vx` at the interior node `k + 1`. -/
noncomputable def rowX (k j l : ℕ) : ℝ :=
  -(dxa x (fun i => σ x y z a u v w (dxi x (fun k => u k j l) i) i j l) k +
    dxi y (fun m => τxy x y N M lo hi a u v (k + 1) m l) j +
    dxi z (fun q => τxz x z N L lo hi a u w (k + 1) j q) l)

/-- Row of `A` for `Vy` at the interior node `m + 1`. -/
noncomputable def rowY (i m l : ℕ) : ℝ :=
  -(dxa y (fun j => σ x y z a u v w (dxi y (fun m => v i m l) j) i j l) m +
    dxi x (fun k => τxy x y N M lo hi a u v k (m + 1) l) i +
    dxi z (fun q => τyz y z M L lo hi a v w i (m + 1) q) l)

/-- Row of `A` for `Vz` at the interior node `q + 1`, with the vertical free-surface term. -/
noncomputable def rowZ (i j q : ℕ) : ℝ :=
  -(dxa z (fun l => σ x y z a u v w (dxi z (fun q => w i j q) l) i j l) q +
    dxi x (fun k => τxz x z N L lo hi a u w k j (q + 1)) i +
    dxi y (fun m => τyz y z M L lo hi a v w i m (q + 1)) j) + a.f i j (q + 1) * w i j (q + 1)

/-- Diagonal `Dx` of `_Gershgorin_Stokes3D_SchurComplement!`. -/
noncomputable def diagX (k j l : ℕ) : ℝ :=
  (a.g k j l + 4 / 3 * a.e k j l) / (cdist x k * width x k) +
    (a.g (k + 1) j l + 4 / 3 * a.e (k + 1) j l) / (cdist x k * width x (k + 1)) +
    a.hxy (k + 1) j l / (width y j * velDist y M j) +
    a.hxy (k + 1) (j + 1) l / (width y j * velDist y M (j + 1)) +
    a.hxz (k + 1) j l / (width z l * velDist z L l) +
    a.hxz (k + 1) j (l + 1) / (width z l * velDist z L (l + 1))

/-- Diagonal `Dy`. -/
noncomputable def diagY (i m l : ℕ) : ℝ :=
  a.hxy i (m + 1) l / (width x i * velDist x N i) +
    a.hxy (i + 1) (m + 1) l / (width x i * velDist x N (i + 1)) +
    (a.g i m l + 4 / 3 * a.e i m l) / (cdist y m * width y m) +
    (a.g i (m + 1) l + 4 / 3 * a.e i (m + 1) l) / (cdist y m * width y (m + 1)) +
    a.hyz i (m + 1) l / (width z l * velDist z L l) +
    a.hyz i (m + 1) (l + 1) / (width z l * velDist z L (l + 1))

/-- Diagonal `Dz`, with the vertical free-surface term. -/
noncomputable def diagZ (i j q : ℕ) : ℝ :=
  a.hxz i j (q + 1) / (width x i * velDist x N i) +
    a.hxz (i + 1) j (q + 1) / (width x i * velDist x N (i + 1)) +
    a.hyz i j (q + 1) / (width y j * velDist y M j) +
    a.hyz i (j + 1) (q + 1) / (width y j * velDist y M (j + 1)) +
    (a.g i j q + 4 / 3 * a.e i j q) / (cdist z q * width z q) +
    (a.g i j (q + 1) + 4 / 3 * a.e i j (q + 1)) / (cdist z q * width z (q + 1)) + a.f i j (q + 1)

/-! ### The wrapped grid of the box -/

/-- Cells with one extra layer per direction, the last index. -/
abbrev Idx (N M L : ℕ) := Fin (N + 2) × Fin (M + 2) × Fin (L + 2)

/-- `i ↦ i + 1` with wrap-around. -/
def rot (n : ℕ) : Equiv.Perm (Fin (n + 2)) := Equiv.addRight 1

theorem rot_mk {n k : ℕ} (h : k + 1 < n + 2) : rot n ⟨k, by omega⟩ = ⟨k + 1, h⟩ := by
  apply Fin.ext
  simp only [rot, Equiv.coe_addRight, Fin.val_add]
  rw [Fin.val_one, Nat.mod_eq_of_lt h]

theorem rot_symm_mk {n k : ℕ} (h : k + 1 < n + 2) : (rot n).symm ⟨k + 1, h⟩ = ⟨k, by omega⟩ := by
  rw [Equiv.symm_apply_eq, rot_mk h]

/-- Shift in each direction. -/
def shift (N M L : ℕ) : Fin 3 → Equiv.Perm (Idx N M L) :=
  ![(rot N).prodCongr (Equiv.refl _), (Equiv.refl _).prodCongr ((rot M).prodCongr (Equiv.refl _)),
    (Equiv.refl _).prodCongr ((Equiv.refl _).prodCongr (rot L))]

/-- Coordinate of a cell in each direction. -/
def coord (d : Fin 3) (i : Idx N M L) : ℕ := ![i.1.1, i.2.1.1, i.2.2.1] d

/-- Cell width, `1` in the extra layer. -/
noncomputable def wid (x : ℕ → ℝ) (n i : ℕ) : ℝ := if i < n + 1 then width x i else 1

variable {x y z N M L}

theorem velDist_pos {n : ℕ} (hx : StrictNodes x (n + 1)) {i : ℕ} (h : i < n + 2) :
    0 < velDist x n i := by
  cases i with
  | zero => exact width_pos hx (by omega)
  | succ q =>
    simp only [velDist]; split_ifs with h1
    · exact width_pos hx (by omega)
    · exact cdist_pos hx (by omega)

theorem wid_pos {n : ℕ} (hx : StrictNodes x (n + 1)) (i : ℕ) : 0 < wid x n i := by
  unfold wid; split_ifs with h
  · exact width_pos hx h
  · exact one_pos

/-- The box as a wrapped grid. -/
noncomputable def grid (hx : StrictNodes x (N + 1)) (hy : StrictNodes y (M + 1))
    (hz : StrictNodes z (L + 1)) : Operator3D.Grid (Idx N M L) where
  s := shift N M L
  w := ![fun i => wid x N i.1, fun i => wid y M i.2.1, fun i => wid z L i.2.2]
  dist := ![fun i => velDist x N i.1, fun i => velDist y M i.2.1, fun i => velDist z L i.2.2]
  low d i := coord N M L d i = 0
  high d i := coord N M L d i = ![N, M, L] d + 1
  w_pos d i := by fin_cases d <;> exact wid_pos (by assumption) _
  dist_pos d i := by
    fin_cases d
    · exact velDist_pos hx i.1.2
    · exact velDist_pos hy i.2.1.2
    · exact velDist_pos hz i.2.2.2
  w_shift {c d} h i := by fin_cases c <;> fin_cases d <;> first | exact absurd rfl h | rfl
  dist_shift {c d} h i := by fin_cases c <;> fin_cases d <;> first | exact absurd rfl h | rfl
  low_shift {c d} h i := by fin_cases c <;> fin_cases d <;> first | exact absurd rfl h | exact Iff.rfl
  high_shift {c d} h i := by
    fin_cases c <;> fin_cases d <;> first | exact absurd rfl h | exact Iff.rfl

/-- The coefficients on the wrapped grid. -/
def coeffs (N M L : ℕ) (a : Coeffs) : Operator3D.Coeffs (Idx N M L) where
  e i := a.e i.1 i.2.1 i.2.2
  g i := a.g i.1 i.2.1 i.2.2
  h c d i := ![![0, a.hxy i.1 i.2.1 i.2.2, a.hxz i.1 i.2.1 i.2.2],
    ![a.hxy i.1 i.2.1 i.2.2, 0, a.hyz i.1 i.2.1 i.2.2],
    ![a.hxz i.1 i.2.1 i.2.2, a.hyz i.1 i.2.1 i.2.2, 0]] c d
  f c i := ![0, 0, a.f i.1 i.2.1 i.2.2] c
  symm c d i := by fin_cases c <;> fin_cases d <;> rfl

/-- Ghost ratios on the wrapped grid. -/
def ratio (N M L : ℕ) (lo hi : Fin 3 → Fin 3 → ℝ) (c d : Fin 3) (i : Idx N M L) : ℝ :=
  if coord N M L d i = 0 then lo c d else hi c d

/-- The velocities on the wrapped grid, zero in the extra layers. -/
def field (N M L : ℕ) (u v w : ℕ → ℕ → ℕ → ℝ) : Operator3D.Node (Idx N M L) → ℝ := fun n =>
  ![if (n.2.2.1 : ℕ) < M + 1 ∧ (n.2.2.2 : ℕ) < L + 1 then u n.2.1 n.2.2.1 n.2.2.2 else 0,
    if (n.2.1 : ℕ) < N + 1 ∧ (n.2.2.2 : ℕ) < L + 1 then v n.2.1 n.2.2.1 n.2.2.2 else 0,
    if (n.2.1 : ℕ) < N + 1 ∧ (n.2.2.1 : ℕ) < M + 1 then w n.2.1 n.2.2.1 n.2.2.2 else 0] n.1

variable (hx : StrictNodes x (N + 1)) (hy : StrictNodes y (M + 1)) (hz : StrictNodes z (L + 1))

@[simp] theorem field_x {i j l : ℕ} (hi : i < N + 2) (hj : j < M + 1) (hl : l < L + 1) :
    field N M L u v w (0, (⟨i, hi⟩, ⟨j, by omega⟩, ⟨l, by omega⟩)) = u i j l := by
  simp [field, hj, hl]

@[simp] theorem field_y {i j l : ℕ} (hi : i < N + 1) (hj : j < M + 2) (hl : l < L + 1) :
    field N M L u v w (1, (⟨i, by omega⟩, ⟨j, hj⟩, ⟨l, by omega⟩)) = v i j l := by
  simp [field, hi, hl]

@[simp] theorem field_z {i j l : ℕ} (hi : i < N + 1) (hj : j < M + 1) (hl : l < L + 2) :
    field N M L u v w (2, (⟨i, by omega⟩, ⟨j, by omega⟩, ⟨l, hl⟩)) = w i j l := by
  simp [field, hi, hj]

/-- `dt` with the ghost values written out. -/
theorem dt_eq (n : ℕ) (r₀ r₁ : ℝ) (f : ℕ → ℝ) : ∀ p, dt x n r₀ r₁ f p =
    (if p = 0 then f 0 - r₀ * f 0 else if p = n + 1 then r₁ * f n - f n else f p - f (p - 1)) /
      velDist x n p
  | 0 => by simp [dt, velDist]
  | p + 1 => by by_cases h : p = n <;> simp [dt, velDist, h]

section Bridge
variable {i j l : ℕ}

theorem s0 (hi : i < N + 1) (J : Fin (M + 2) × Fin (L + 2)) :
    (grid hx hy hz).s 0 (⟨i, by omega⟩, J) = (⟨i + 1, by omega⟩, J) :=
  Prod.ext (rot_mk (by omega)) rfl

theorem s1 (hj : j < M + 1) (I : Fin (N + 2)) (K : Fin (L + 2)) :
    (grid hx hy hz).s 1 (I, ⟨j, by omega⟩, K) = (I, ⟨j + 1, by omega⟩, K) :=
  Prod.ext rfl (Prod.ext (rot_mk (by omega)) rfl)

theorem s2 (hl : l < L + 1) (I : Fin (N + 2)) (J : Fin (M + 2)) :
    (grid hx hy hz).s 2 (I, J, ⟨l, by omega⟩) = (I, J, ⟨l + 1, by omega⟩) :=
  Prod.ext rfl (Prod.ext rfl (rot_mk (by omega)))

theorem b0 (hi : i < N + 1) (J : Fin (M + 2) × Fin (L + 2)) :
    (grid hx hy hz).b 0 (⟨i + 1, by omega⟩, J) = (⟨i, by omega⟩, J) :=
  Prod.ext (rot_symm_mk (by omega)) rfl

theorem b1 (hj : j < M + 1) (I : Fin (N + 2)) (K : Fin (L + 2)) :
    (grid hx hy hz).b 1 (I, ⟨j + 1, by omega⟩, K) = (I, ⟨j, by omega⟩, K) :=
  Prod.ext rfl (Prod.ext (rot_symm_mk (by omega)) rfl)

theorem b2 (hl : l < L + 1) (I : Fin (N + 2)) (J : Fin (M + 2)) :
    (grid hx hy hz).b 2 (I, J, ⟨l + 1, by omega⟩) = (I, J, ⟨l, by omega⟩) :=
  Prod.ext rfl (Prod.ext rfl (rot_symm_mk (by omega)))

theorem w0 (hi : i < N + 1) (J : Fin (M + 2) × Fin (L + 2)) :
    (grid hx hy hz).w 0 (⟨i, by omega⟩, J) = width x i := ite_eq_left hi
theorem w1 (hj : j < M + 1) (I : Fin (N + 2)) (K : Fin (L + 2)) :
    (grid hx hy hz).w 1 (I, ⟨j, by omega⟩, K) = width y j := ite_eq_left hj
theorem w2 (hl : l < L + 1) (I : Fin (N + 2)) (J : Fin (M + 2)) :
    (grid hx hy hz).w 2 (I, J, ⟨l, by omega⟩) = width z l := ite_eq_left hl

/-- Normal strain rates agree. -/
theorem nrm_eq (hi : i < N + 1) (hj : j < M + 1) (hl : l < L + 1) :
    let I : Idx N M L := (⟨i, by omega⟩, ⟨j, by omega⟩, ⟨l, by omega⟩)
    Operator3D.nrm (grid hx hy hz) (field N M L u v w) 0 I = dxi x (fun k => u k j l) i ∧
      Operator3D.nrm (grid hx hy hz) (field N M L u v w) 1 I = dxi y (fun m => v i m l) j ∧
      Operator3D.nrm (grid hx hy hz) (field N M L u v w) 2 I = dxi z (fun q => w i j q) l := by
  refine ⟨?_, ?_, ?_⟩
  · rw [Operator3D.nrm, s0 hx hy hz hi, w0 hx hy hz hi, field_x _ _ _ (by omega) hj hl,
      field_x _ _ _ (by omega) hj hl]
    unfold dxi; ring
  · rw [Operator3D.nrm, s1 hx hy hz hj, w1 hx hy hz hj, field_y _ _ _ hi (by omega) hl,
      field_y _ _ _ hi (by omega) hl]
    unfold dxi; ring
  · rw [Operator3D.nrm, s2 hx hy hz hl, w2 hx hy hz hl, field_z _ _ _ hi hj (by omega),
      field_z _ _ _ hi hj (by omega)]
    unfold dxi; ring

/-- Cell stresses agree. -/
theorem σ_eq (hi : i < N + 1) (hj : j < M + 1) (hl : l < L + 1) (c : Fin 3) :
    Operator3D.σ (grid hx hy hz) (coeffs N M L a) (field N M L u v w) c
        (⟨i, by omega⟩, ⟨j, by omega⟩, ⟨l, by omega⟩) =
      σ x y z a u v w (![dxi x (fun k => u k j l) i, dxi y (fun m => v i m l) j,
        dxi z (fun q => w i j q) l] c) i j l := by
  obtain ⟨h0, h1, h2⟩ := nrm_eq u v w hx hy hz hi hj hl
  have hd : Operator3D.dvg (grid hx hy hz) (field N M L u v w)
      (⟨i, by omega⟩, ⟨j, by omega⟩, ⟨l, by omega⟩) = dvg x y z u v w i j l := by
    rw [Operator3D.dvg, Fin.sum_univ_three, h0, h1, h2]; rfl
  unfold Operator3D.σ σ
  rw [hd]
  fin_cases c
  · exact congrArg (fun s => 2 * a.e i j l * (s - _) + _) h0
  · exact congrArg (fun s => 2 * a.e i j l * (s - _) + _) h1
  · exact congrArg (fun s => 2 * a.e i j l * (s - _) + _) h2

/-- One transverse derivative: `F` is the field along the direction, `B` the value one cell below. -/
theorem tdiff_aux {n p : ℕ} (hp : p < n + 2) (X : Fin (n + 2) → ℝ) (F : ℕ → ℝ)
    (h : ∀ q (hq : q < n + 1), X ⟨q, by omega⟩ = F q) (r₀ r₁ : ℝ) :
    (if p = 0 then X ⟨p, hp⟩ - r₀ * X ⟨p, hp⟩
      else if p = n + 1 then r₁ * X ((rot n).symm ⟨p, hp⟩) - X ((rot n).symm ⟨p, hp⟩)
      else X ⟨p, hp⟩ - X ((rot n).symm ⟨p, hp⟩)) / velDist x n p = dt x n r₀ r₁ F p := by
  rw [dt_eq]
  congr 1
  cases p with
  | zero => simp only [ite_true]; rw [h 0 (by omega)]
  | succ p =>
    rw [rot_symm_mk hp]
    by_cases h1 : p = n
    · subst h1; simp only [ite_true, Nat.succ_ne_zero, ite_false]; rw [h p (by omega)]
    · have h2 : ¬p + 1 = n + 1 := by omega
      simp only [h2, Nat.succ_ne_zero, ite_false, Nat.add_sub_cancel]
      rw [h _ (by omega), h _ (by omega)]

theorem ratio_split {c d : Fin 3} (I : Idx N M L) (A B C : ℝ) :
    (if coord N M L d I = 0 then A - ratio N M L lo hi c d I * A
      else if coord N M L d I = ![N, M, L] d + 1 then ratio N M L lo hi c d I * B - B else C) =
    if coord N M L d I = 0 then A - lo c d * A
      else if coord N M L d I = ![N, M, L] d + 1 then hi c d * B - B else C := by
  unfold ratio; split_ifs <;> rfl

theorem tdiff_split (X : Operator3D.Node (Idx N M L) → ℝ) (c d : Fin 3) (I : Idx N M L) :
    Operator3D.tdiff (grid hx hy hz) (ratio N M L lo hi) X c d I =
      (if coord N M L d I = 0 then X (c, I) - lo c d * X (c, I)
        else if coord N M L d I = ![N, M, L] d + 1 then
          hi c d * X (c, (grid hx hy hz).b d I) - X (c, (grid hx hy hz).b d I)
        else X (c, I) - X (c, (grid hx hy hz).b d I)) / (grid hx hy hz).dist d I := by
  rw [← ratio_split]
  unfold Operator3D.tdiff
  congr 1
  split_ifs <;> first | rfl | contradiction

theorem tdiff_x1 (hi' : i < N + 2) (hj : j < M + 2) (hl : l < L + 1) :
    Operator3D.tdiff (grid hx hy hz) (ratio N M L lo hi) (field N M L u v w) 0 1
      (⟨i, hi'⟩, ⟨j, hj⟩, ⟨l, by omega⟩) = dt y M (lo 0 1) (hi 0 1) (fun j => u i j l) j := by
  rw [tdiff_split]
  exact tdiff_aux hj (fun J => field N M L u v w (0, (⟨i, hi'⟩, J, ⟨l, by omega⟩))) _
    (fun q hq => field_x _ _ _ hi' hq hl) _ _

theorem tdiff_x2 (hi' : i < N + 2) (hj : j < M + 1) (hl : l < L + 2) :
    Operator3D.tdiff (grid hx hy hz) (ratio N M L lo hi) (field N M L u v w) 0 2
      (⟨i, hi'⟩, ⟨j, by omega⟩, ⟨l, hl⟩) = dt z L (lo 0 2) (hi 0 2) (fun l => u i j l) l := by
  rw [tdiff_split]
  exact tdiff_aux hl (fun J => field N M L u v w (0, (⟨i, hi'⟩, ⟨j, by omega⟩, J))) _
    (fun q hq => field_x _ _ _ hi' hj hq) _ _

theorem tdiff_y0 (hi' : i < N + 2) (hj : j < M + 2) (hl : l < L + 1) :
    Operator3D.tdiff (grid hx hy hz) (ratio N M L lo hi) (field N M L u v w) 1 0
      (⟨i, hi'⟩, ⟨j, hj⟩, ⟨l, by omega⟩) = dt x N (lo 1 0) (hi 1 0) (fun i => v i j l) i := by
  rw [tdiff_split]
  exact tdiff_aux hi' (fun J => field N M L u v w (1, (J, ⟨j, hj⟩, ⟨l, by omega⟩))) _
    (fun q hq => field_y _ _ _ hq hj hl) _ _

theorem tdiff_y2 (hi' : i < N + 1) (hj : j < M + 2) (hl : l < L + 2) :
    Operator3D.tdiff (grid hx hy hz) (ratio N M L lo hi) (field N M L u v w) 1 2
      (⟨i, by omega⟩, ⟨j, hj⟩, ⟨l, hl⟩) = dt z L (lo 1 2) (hi 1 2) (fun l => v i j l) l := by
  rw [tdiff_split]
  exact tdiff_aux hl (fun J => field N M L u v w (1, (⟨i, by omega⟩, ⟨j, hj⟩, J))) _
    (fun q hq => field_y _ _ _ hi' hj hq) _ _

theorem tdiff_z0 (hi' : i < N + 2) (hj : j < M + 1) (hl : l < L + 2) :
    Operator3D.tdiff (grid hx hy hz) (ratio N M L lo hi) (field N M L u v w) 2 0
      (⟨i, hi'⟩, ⟨j, by omega⟩, ⟨l, hl⟩) = dt x N (lo 2 0) (hi 2 0) (fun i => w i j l) i := by
  rw [tdiff_split]
  exact tdiff_aux hi' (fun J => field N M L u v w (2, (J, ⟨j, by omega⟩, ⟨l, hl⟩))) _
    (fun q hq => field_z _ _ _ hq hj hl) _ _

theorem tdiff_z1 (hi' : i < N + 1) (hj : j < M + 2) (hl : l < L + 2) :
    Operator3D.tdiff (grid hx hy hz) (ratio N M L lo hi) (field N M L u v w) 2 1
      (⟨i, by omega⟩, ⟨j, hj⟩, ⟨l, hl⟩) = dt y M (lo 2 1) (hi 2 1) (fun j => w i j l) j := by
  rw [tdiff_split]
  exact tdiff_aux hj (fun J => field N M L u v w (2, (⟨i, by omega⟩, J, ⟨l, hl⟩))) _
    (fun q hq => field_z _ _ _ hi' hq hl) _ _

/-- Edge stresses agree. -/
theorem τxy_eq (hi' : i < N + 2) (hj : j < M + 2) (hl : l < L + 1) :
    let I : Idx N M L := (⟨i, hi'⟩, ⟨j, hj⟩, ⟨l, by omega⟩)
    let T := Operator3D.τ (grid hx hy hz) (ratio N M L lo hi) (coeffs N M L a) (field N M L u v w)
    T 0 1 I = τxy x y N M lo hi a u v i j l ∧ T 1 0 I = τxy x y N M lo hi a u v i j l := by
  constructor
  · rw [Operator3D.τ, tdiff_x1 _ _ _ _ _ hx hy hz hi' hj hl, tdiff_y0 _ _ _ _ _ hx hy hz hi' hj hl]
    rfl
  · rw [Operator3D.τ, tdiff_x1 _ _ _ _ _ hx hy hz hi' hj hl, tdiff_y0 _ _ _ _ _ hx hy hz hi' hj hl]
    exact congrArg (a.hxy i j l * ·) (add_comm _ _)

theorem τxz_eq (hi' : i < N + 2) (hj : j < M + 1) (hl : l < L + 2) :
    let I : Idx N M L := (⟨i, hi'⟩, ⟨j, by omega⟩, ⟨l, hl⟩)
    let T := Operator3D.τ (grid hx hy hz) (ratio N M L lo hi) (coeffs N M L a) (field N M L u v w)
    T 0 2 I = τxz x z N L lo hi a u w i j l ∧ T 2 0 I = τxz x z N L lo hi a u w i j l := by
  constructor
  · rw [Operator3D.τ, tdiff_x2 _ _ _ _ _ hx hy hz hi' hj hl, tdiff_z0 _ _ _ _ _ hx hy hz hi' hj hl]
    rfl
  · rw [Operator3D.τ, tdiff_x2 _ _ _ _ _ hx hy hz hi' hj hl, tdiff_z0 _ _ _ _ _ hx hy hz hi' hj hl]
    exact congrArg (a.hxz i j l * ·) (add_comm _ _)

theorem τyz_eq (hi' : i < N + 1) (hj : j < M + 2) (hl : l < L + 2) :
    let I : Idx N M L := (⟨i, by omega⟩, ⟨j, hj⟩, ⟨l, hl⟩)
    let T := Operator3D.τ (grid hx hy hz) (ratio N M L lo hi) (coeffs N M L a) (field N M L u v w)
    T 1 2 I = τyz y z M L lo hi a v w i j l ∧ T 2 1 I = τyz y z M L lo hi a v w i j l := by
  constructor
  · rw [Operator3D.τ, tdiff_y2 _ _ _ _ _ hx hy hz hi' hj hl, tdiff_z1 _ _ _ _ _ hx hy hz hi' hj hl]
    rfl
  · rw [Operator3D.τ, tdiff_y2 _ _ _ _ _ hx hy hz hi' hj hl, tdiff_z1 _ _ _ _ _ hx hy hz hi' hj hl]
    exact congrArg (a.hyz i j l * ·) (add_comm _ _)

theorem velDist_succ {n k : ℕ} (h : k < n) : velDist x n (k + 1) = cdist x k := by
  simp [velDist, h.ne]

theorem erase0 (F : Fin 3 → ℝ) : ∑ d ∈ univ.erase (0 : Fin 3), F d = F 1 + F 2 := by
  rw [show univ.erase (0 : Fin 3) = {1, 2} by decide]; simp
theorem erase1 (F : Fin 3 → ℝ) : ∑ d ∈ univ.erase (1 : Fin 3), F d = F 0 + F 2 := by
  rw [show univ.erase (1 : Fin 3) = {0, 2} by decide]; simp
theorem erase2 (F : Fin 3 → ℝ) : ∑ d ∈ univ.erase (2 : Fin 3), F d = F 0 + F 1 := by
  rw [show univ.erase (2 : Fin 3) = {0, 1} by decide]; simp

/-- **The rows agree** with those of the wrapped grid, and so do the diagonals. -/
theorem rowX_eq (hi' : i < N) (hj : j < M + 1) (hl : l < L + 1) :
    let I : Idx N M L := (⟨i + 1, by omega⟩, ⟨j, by omega⟩, ⟨l, by omega⟩)
    Operator3D.row (grid hx hy hz) (ratio N M L lo hi) (coeffs N M L a) (field N M L u v w) 0 I =
        rowX x y z N M L lo hi a u v w i j l ∧
      Operator3D.diag (grid hx hy hz) (coeffs N M L a) 0 I = diagX x y z M L a i j l := by
  have d : (grid hx hy hz).dist 0 (⟨i + 1, by omega⟩, ⟨j, by omega⟩, ⟨l, by omega⟩) = cdist x i :=
    velDist_succ hi'
  constructor
  · rw [Operator3D.row, erase0, b0 hx hy hz (by omega), s1 hx hy hz hj, s2 hx hy hz hl,
      σ_eq a u v w hx hy hz (by omega) hj hl, σ_eq a u v w hx hy hz (by omega) hj hl,
      (τxy_eq lo hi a u v w hx hy hz (by omega) (by omega) hl).1,
      (τxy_eq lo hi a u v w hx hy hz (by omega) (by omega) hl).1,
      (τxz_eq lo hi a u v w hx hy hz (by omega) hj (by omega)).1,
      (τxz_eq lo hi a u v w hx hy hz (by omega) hj (by omega)).1,
      w1 hx hy hz hj, w2 hx hy hz hl, d]
    have : (coeffs N M L a).f 0 (⟨i + 1, by omega⟩, ⟨j, by omega⟩, ⟨l, by omega⟩) = 0 := rfl
    rw [this]
    simp only [rowX, dxi, dxa, Matrix.cons_val_zero]
    ring
  · rw [Operator3D.diag, erase0, b0 hx hy hz (by omega), s1 hx hy hz hj, s2 hx hy hz hl,
      w0 hx hy hz (by omega), w0 hx hy hz (by omega), w1 hx hy hz hj, w2 hx hy hz hl, d]
    simp only [Operator3D.Coeffs.normal, coeffs, grid, diagX, Matrix.cons_val_zero,
      Matrix.cons_val_one, Matrix.cons_val]
    ring

theorem rowY_eq (hi' : i < N + 1) (hj : j < M) (hl : l < L + 1) :
    let I : Idx N M L := (⟨i, by omega⟩, ⟨j + 1, by omega⟩, ⟨l, by omega⟩)
    Operator3D.row (grid hx hy hz) (ratio N M L lo hi) (coeffs N M L a) (field N M L u v w) 1 I =
        rowY x y z N M L lo hi a u v w i j l ∧
      Operator3D.diag (grid hx hy hz) (coeffs N M L a) 1 I = diagY x y z N L a i j l := by
  have d : (grid hx hy hz).dist 1 (⟨i, by omega⟩, ⟨j + 1, by omega⟩, ⟨l, by omega⟩) = cdist y j :=
    velDist_succ hj
  constructor
  · rw [Operator3D.row, erase1, b1 hx hy hz (by omega), s0 hx hy hz hi', s2 hx hy hz hl,
      σ_eq a u v w hx hy hz hi' (by omega) hl, σ_eq a u v w hx hy hz hi' (by omega) hl,
      (τxy_eq lo hi a u v w hx hy hz (by omega) (by omega) hl).2,
      (τxy_eq lo hi a u v w hx hy hz (by omega) (by omega) hl).2,
      (τyz_eq lo hi a u v w hx hy hz hi' (by omega) (by omega)).1,
      (τyz_eq lo hi a u v w hx hy hz hi' (by omega) (by omega)).1,
      w0 hx hy hz hi', w2 hx hy hz hl, d]
    have : (coeffs N M L a).f 1 (⟨i, by omega⟩, ⟨j + 1, by omega⟩, ⟨l, by omega⟩) = 0 := rfl
    rw [this]
    simp only [rowY, dxi, dxa, Matrix.cons_val_one, Matrix.cons_val_zero]
    ring
  · rw [Operator3D.diag, erase1, b1 hx hy hz (by omega), s0 hx hy hz hi', s2 hx hy hz hl,
      w1 hx hy hz (by omega), w1 hx hy hz (by omega), w0 hx hy hz hi', w2 hx hy hz hl, d]
    simp only [Operator3D.Coeffs.normal, coeffs, grid, diagY, Matrix.cons_val_zero,
      Matrix.cons_val_one, Matrix.cons_val]
    ring

theorem rowZ_eq (hi' : i < N + 1) (hj : j < M + 1) (hl : l < L) :
    let I : Idx N M L := (⟨i, by omega⟩, ⟨j, by omega⟩, ⟨l + 1, by omega⟩)
    Operator3D.row (grid hx hy hz) (ratio N M L lo hi) (coeffs N M L a) (field N M L u v w) 2 I =
        rowZ x y z N M L lo hi a u v w i j l ∧
      Operator3D.diag (grid hx hy hz) (coeffs N M L a) 2 I = diagZ x y z N M a i j l := by
  have d : (grid hx hy hz).dist 2 (⟨i, by omega⟩, ⟨j, by omega⟩, ⟨l + 1, by omega⟩) = cdist z l :=
    velDist_succ hl
  constructor
  · rw [Operator3D.row, erase2, b2 hx hy hz (by omega), s0 hx hy hz hi', s1 hx hy hz hj,
      σ_eq a u v w hx hy hz hi' hj (by omega), σ_eq a u v w hx hy hz hi' hj (by omega),
      (τxz_eq lo hi a u v w hx hy hz (by omega) hj (by omega)).2,
      (τxz_eq lo hi a u v w hx hy hz (by omega) hj (by omega)).2,
      (τyz_eq lo hi a u v w hx hy hz hi' (by omega) (by omega)).2,
      (τyz_eq lo hi a u v w hx hy hz hi' (by omega) (by omega)).2,
      w0 hx hy hz hi', w1 hx hy hz hj, d, field_z _ _ _ hi' hj (by omega)]
    have : (coeffs N M L a).f 2 (⟨i, by omega⟩, ⟨j, by omega⟩, ⟨l + 1, by omega⟩) =
      a.f i j (l + 1) := rfl
    rw [this]
    simp only [rowZ, dxi, dxa, Matrix.cons_val]
    ring
  · rw [Operator3D.diag, erase2, b2 hx hy hz (by omega), s0 hx hy hz hi', s1 hx hy hz hj,
      w2 hx hy hz (by omega), w2 hx hy hz (by omega), w0 hx hy hz hi', w1 hx hy hz hj, d]
    simp only [Operator3D.Coeffs.normal, coeffs, grid, diagZ, Matrix.cons_val_zero,
      Matrix.cons_val_one, Matrix.cons_val]
    ring

end Bridge

/-! ### The bound on the box -/

/-- The velocities vanish on the walls they are normal to. -/
structure Closed (N M L : ℕ) (u v w : ℕ → ℕ → ℕ → ℝ) : Prop where
  west : ∀ j l, u 0 j l = 0
  east : ∀ j l, u (N + 1) j l = 0
  south : ∀ i l, v i 0 l = 0
  north : ∀ i l, v i (M + 1) l = 0
  bottom : ∀ i j, w i j 0 = 0
  top : ∀ i j, w i j (L + 1) = 0

/-- `(u, v, w)` is an eigenvector of `D⁻¹A` with eigenvalue `μ` on the active nodes. Prescribed and
eliminated velocities are zero, and their rows are not part of the operator. -/
structure Eigenpair (x y z : ℕ → ℝ) (N M L : ℕ) (lo hi : Fin 3 → Fin 3 → ℝ) (a b : Coeffs)
    (u v w : ℕ → ℕ → ℕ → ℝ) (μ : ℝ) : Prop where
  closed : Closed N M L u v w
  rowX : ∀ k < N, ∀ j < M + 1, ∀ l < L + 1, u (k + 1) j l = 0 ∨ 0 < diagX x y z M L b k j l ∧
    rowX x y z N M L lo hi a u v w k j l = μ * (diagX x y z M L b k j l * u (k + 1) j l)
  rowY : ∀ i < N + 1, ∀ m < M, ∀ l < L + 1, v i (m + 1) l = 0 ∨ 0 < diagY x y z N L b i m l ∧
    rowY x y z N M L lo hi a u v w i m l = μ * (diagY x y z N L b i m l * v i (m + 1) l)
  rowZ : ∀ i < N + 1, ∀ j < M + 1, ∀ q < L, w i j (q + 1) = 0 ∨ 0 < diagZ x y z N M b i j q ∧
    rowZ x y z N M L lo hi a u v w i j q = μ * (diagZ x y z N M b i j q * w i j (q + 1))
  ne : (∃ k < N, ∃ j < M + 1, ∃ l < L + 1, u (k + 1) j l ≠ 0) ∨
    (∃ i < N + 1, ∃ m < M, ∃ l < L + 1, v i (m + 1) l ≠ 0) ∨
    ∃ i < N + 1, ∃ j < M + 1, ∃ q < L, w i j (q + 1) ≠ 0

variable {lo hi a u v w}

/-- **Jacobi bound on the box in terms of the penalty**: `Λ ≥ 4` and `6 γ ≤ Λ (γ + 4/3 η)` in every
cell. -/
theorem eigenvalue_le (hx : StrictNodes x (N + 1)) (hy : StrictNodes y (M + 1))
    (hz : StrictNodes z (L + 1)) (ha : a.Nonneg) {b : Coeffs} (hab : a.Le b)
    (hlo : ∀ c d, Admissible (lo c d)) (hhi : ∀ c d, Admissible (hi c d)) {Λ : ℝ} (h4 : 4 ≤ Λ)
    (hΛ : ∀ i j l, 6 * b.g i j l ≤ Λ * (b.g i j l + 4 / 3 * b.e i j l)) {μ : ℝ}
    (h : Eigenpair x y z N M L lo hi a b u v w μ) : 0 ≤ μ ∧ μ ≤ Λ := by
  set X := field N M L u v w with hX
  have node : ∀ n, X n ≠ 0 →
      (∃ k j l, ∃ (hk : k < N) (hj : j < M + 1) (hl : l < L + 1),
        n = (0, (⟨k + 1, by omega⟩, ⟨j, by omega⟩, ⟨l, by omega⟩))) ∨
      (∃ i m l, ∃ (hi : i < N + 1) (hm : m < M) (hl : l < L + 1),
        n = (1, (⟨i, by omega⟩, ⟨m + 1, by omega⟩, ⟨l, by omega⟩))) ∨
      ∃ i j q, ∃ (hi : i < N + 1) (hj : j < M + 1) (hq : q < L),
        n = (2, (⟨i, by omega⟩, ⟨j, by omega⟩, ⟨q + 1, by omega⟩)) := by
    rintro ⟨c, ⟨i, hi⟩, ⟨j, hj⟩, ⟨l, hl⟩⟩ hn
    have inner : ∀ {n p : ℕ} {f : ℕ → ℝ}, p < n + 2 → f 0 = 0 → f (n + 1) = 0 → f p ≠ 0 →
        ∃ q < n, p = q + 1 := by
      intro n p f hp h0 h1 hf
      cases p with
      | zero => exact absurd h0 hf
      | succ q => exact ⟨q, by
          by_contra hq
          have : q = n := by omega
          exact hf (this ▸ h1), rfl⟩
    fin_cases c
    · simp only [hX, field, Fin.zero_eta, Matrix.cons_val_zero, ne_eq, ite_eq_right_iff,
        Classical.not_imp] at hn
      obtain ⟨⟨h1, h2⟩, h3⟩ := hn
      obtain ⟨q, hq, rfl⟩ := inner (f := fun p => u p j l) hi (h.closed.west j l) (h.closed.east j l) h3
      exact .inl ⟨q, j, l, hq, h1, h2, rfl⟩
    · simp only [hX, field, Fin.mk_one, Matrix.cons_val_one, Matrix.cons_val_zero, ne_eq,
        ite_eq_right_iff, Classical.not_imp] at hn
      obtain ⟨⟨h1, h2⟩, h3⟩ := hn
      obtain ⟨q, hq, rfl⟩ := inner (f := fun p => v i p l) hj (h.closed.south i l) (h.closed.north i l) h3
      exact .inr (.inl ⟨i, q, l, h1, hq, h2, rfl⟩)
    · simp only [hX, field, Fin.reduceFinMk, Matrix.cons_val, ne_eq, ite_eq_right_iff,
        Classical.not_imp] at hn
      obtain ⟨⟨h1, h2⟩, h3⟩ := hn
      obtain ⟨q, hq, rfl⟩ := inner (f := fun p => w i j p) hl (h.closed.bottom i j) (h.closed.top i j) h3
      exact .inr (.inr ⟨i, j, q, h1, h2, hq, rfl⟩)
  have hU : Operator3D.Unknowns (grid hx hy hz) (fun n => X n ≠ 0) := by
    have inside : ∀ n, X n ≠ 0 → 0 < coord N M L n.1 n.2 ∧
        coord N M L n.1 n.2 < ![N, M, L] n.1 + 1 ∧
        ∀ d, d ≠ n.1 → coord N M L d n.2 < ![N, M, L] d + 1 := by
      intro n hn
      rcases node n hn with ⟨k, j, l, h1, h2, h3, rfl⟩ | ⟨k, j, l, h1, h2, h3, rfl⟩ |
        ⟨k, j, l, h1, h2, h3, rfl⟩ <;>
      refine ⟨by simp [coord], by simp [coord]; omega, fun d hd => ?_⟩ <;>
      fin_cases d <;> simp [coord] at hd ⊢ <;> omega
    refine ⟨fun d i hl hn => ?_, fun d i hh hn => ?_, fun {c d} hcd i hl hn => ?_,
      fun {c d} hcd i hh hn => ?_⟩
    · have := (inside _ hn).1; have hl : coord N M L d i = 0 := hl
      simp only at this; omega
    · have := (inside _ hn).2.1; have hh : coord N M L d i = ![N, M, L] d + 1 := hh
      simp only at this; omega
    · have h1 := (inside _ hn).2.2 d hcd.symm
      have hl : coord N M L d i = 0 := hl
      obtain ⟨⟨i, hi⟩, ⟨j, hj⟩, ⟨l, hl'⟩⟩ := i
      have wrap : ∀ n, (((rot n).symm ⟨0, by omega⟩ : Fin (n + 2)) : ℕ) = n + 1 := by
        intro n
        have : (rot n).symm ⟨0, by omega⟩ = ⟨n + 1, by omega⟩ := by
          rw [Equiv.symm_apply_eq]
          apply Fin.ext
          simp [rot, Fin.val_add]
        rw [this]
      fin_cases d
      · have hl : i = 0 := hl
        subst hl
        exact absurd h1 (by
          change ¬(((rot N).symm ⟨0, hi⟩ : Fin (N + 2)) : ℕ) < N + 1
          rw [wrap]; omega)
      · have hl : j = 0 := hl
        subst hl
        exact absurd h1 (by
          change ¬(((rot M).symm ⟨0, hj⟩ : Fin (M + 2)) : ℕ) < M + 1
          rw [wrap]; omega)
      · have hl : l = 0 := hl
        subst hl
        exact absurd h1 (by
          change ¬(((rot L).symm ⟨0, hl'⟩ : Fin (L + 2)) : ℕ) < L + 1
          rw [wrap]; omega)
    · have h1 := (inside _ hn).2.2 d hcd.symm
      have hh : coord N M L d i = ![N, M, L] d + 1 := hh
      simp only at h1; omega
  have eqs : ∀ c i, X (c, i) ≠ 0 → 0 < Operator3D.diag (grid hx hy hz) (coeffs N M L b) c i ∧
      Operator3D.row (grid hx hy hz) (ratio N M L lo hi) (coeffs N M L a) X c i =
        μ * (Operator3D.diag (grid hx hy hz) (coeffs N M L b) c i * X (c, i)) := by
    intro c i hn
    rcases node _ hn with ⟨k, j, l, h1, h2, h3, e⟩ | ⟨k, j, l, h1, h2, h3, e⟩ |
      ⟨k, j, l, h1, h2, h3, e⟩ <;> obtain ⟨rfl, rfl⟩ := Prod.mk.inj e
    · rw [(rowX_eq lo hi a u v w hx hy hz h1 h2 h3).1, (rowX_eq lo hi b u v w hx hy hz h1 h2 h3).2]
      rw [hX, field_x _ _ _ (by omega) h2 h3] at hn ⊢
      exact (h.rowX k h1 j h2 l h3).resolve_left hn
    · rw [(rowY_eq lo hi a u v w hx hy hz h1 h2 h3).1, (rowY_eq lo hi b u v w hx hy hz h1 h2 h3).2]
      rw [hX, field_y _ _ _ h1 (by omega) h3] at hn ⊢
      exact (h.rowY k h1 j h2 l h3).resolve_left hn
    · rw [(rowZ_eq lo hi a u v w hx hy hz h1 h2 h3).1, (rowZ_eq lo hi b u v w hx hy hz h1 h2 h3).2]
      rw [hX, field_z _ _ _ h1 h2 (by omega)] at hn ⊢
      exact (h.rowZ k h1 j h2 l h3).resolve_left hn
  refine Operator3D.eigenvalue_le (act := fun n => X n ≠ 0) (a := coeffs N M L a)
    (b := coeffs N M L b) (r := ratio N M L lo hi) (X := X) hU ?_ ?_ ?_ h4
    (fun i => hΛ _ _ _) (fun c i hn => (eqs c i hn).1) (fun n hn => not_not.mp hn) ?_
    (fun c i hn => (eqs c i hn).2)
  · refine ⟨fun i => ha.e _ _ _, fun i => ha.g _ _ _, fun c d i => ?_, fun c i => ?_⟩
    · fin_cases c <;> fin_cases d <;>
        first | exact le_rfl | exact ha.hxy _ _ _ | exact ha.hxz _ _ _ | exact ha.hyz _ _ _
    · fin_cases c <;> first | exact le_rfl | exact ha.f _ _ _
  · refine ⟨fun i => hab.e _ _ _, fun i => hab.g _ _ _, fun c d i => ?_, fun c i => ?_⟩
    · fin_cases c <;> fin_cases d <;>
        first | exact le_rfl | exact hab.hxy _ _ _ | exact hab.hxz _ _ _ | exact hab.hyz _ _ _
    · fin_cases c <;> first | exact le_rfl | exact hab.f _ _ _
  · intro c d i
    unfold ratio; split_ifs
    · exact hlo c d
    · exact hhi c d
  · intro h0
    rcases h.ne with ⟨k, h1, j, h2, l, h3, hn⟩ | ⟨k, h1, j, h2, l, h3, hn⟩ |
      ⟨k, h1, j, h2, l, h3, hn⟩
    · exact hn ((field_x u v w (by omega : k + 1 < N + 2) h2 h3).symm.trans (congrFun h0 _))
    · exact hn ((field_y u v w h1 (by omega : j + 1 < M + 2) h3).symm.trans (congrFun h0 _))
    · exact hn ((field_z u v w h1 h2 (by omega : l + 1 < L + 2)).symm.trans (congrFun h0 _))

/-- **Every eigenvalue of `D⁻¹A` lies in `[0, 6]`** for the 3D operator on a bounded box and the
diagonal of the solver. -/
theorem eigenvalue_le_six (hx : StrictNodes x (N + 1)) (hy : StrictNodes y (M + 1))
    (hz : StrictNodes z (L + 1)) (ha : a.Nonneg) {b : Coeffs} (hab : a.Le b)
    (hlo : ∀ c d, Admissible (lo c d)) (hhi : ∀ c d, Admissible (hi c d)) {μ : ℝ}
    (h : Eigenpair x y z N M L lo hi a b u v w μ) : 0 ≤ μ ∧ μ ≤ 6 :=
  eigenvalue_le hx hy hz ha hab hlo hhi (by norm_num) (fun i j l => by
    linarith [(ha.e i j l).trans (hab.e i j l)]) h

/-! ### Sharpness -/

/-- Alternating sine on the nodes `0, …, n + 1`, zero at both ends. -/
noncomputable def pn (n k : ℕ) : ℝ := (-1) ^ k * Real.sin (k * (Real.pi / (n + 1)))

/-- Its difference across cell `i`. -/
noncomputable def qc (n i : ℕ) : ℝ := pn n (i + 1) - pn n i

/-- Eigenvalue `2 + 2 cos(π / (n + 1))` of the second difference on `pn`. -/
noncomputable def sn (n : ℕ) : ℝ := 2 + 2 * Real.cos (Real.pi / (n + 1))

theorem qc_diff (n k : ℕ) : qc n (k + 1) - qc n k = -sn n * pn n (k + 1) := by
  unfold qc sn pn
  set θ := Real.pi / (n + 1)
  have h1 : (((k + 1 + 1 : ℕ) : ℝ)) * θ = ((k + 1 : ℕ) : ℝ) * θ + θ := by push_cast; ring
  have h2 : ((k : ℕ) : ℝ) * θ = ((k + 1 : ℕ) : ℝ) * θ - θ := by push_cast; ring
  rw [h1, h2, Real.sin_add, Real.sin_sub, pow_succ, pow_succ]
  ring

theorem pn_zero (n : ℕ) : pn n 0 = 0 := by simp [pn]

theorem pn_last (n : ℕ) : pn n (n + 1) = 0 := by
  have : ((n + 1 : ℕ) : ℝ) * (Real.pi / (n + 1)) = Real.pi := by
    have : ((n : ℝ) + 1) ≠ 0 := by positivity
    push_cast; field_simp
  rw [pn, this, Real.sin_pi, mul_zero]

/-- Unit spacing. -/
def unit (i : ℕ) : ℝ := i

theorem width_unit (i : ℕ) : width unit i = 1 := by simp [width, unit]
theorem cdist_unit (i : ℕ) : cdist unit i = 1 := by simp [cdist, center, unit]; ring
theorem strict_unit (n : ℕ) : StrictNodes unit n := fun i _ => by simp [unit]
theorem velDist_unit (n i : ℕ) : velDist unit n i = 1 := by
  cases i with
  | zero => exact width_unit 0
  | succ i => simp only [velDist, width_unit, cdist_unit, ite_self]

theorem dt_qc (n : ℕ) (c : ℝ) {F : ℕ → ℝ} (h : ∀ j, F j = c * qc n j) (m : ℕ) (hm : m < n + 2) :
    dt unit n 1 1 F m = -sn n * c * pn n m := by
  cases m with
  | zero => simp [dt, pn_zero]
  | succ j =>
    by_cases hj : j = n
    · subst hj; simp [dt, pn_last]
    · simp only [dt, hj, ite_false, h, cdist_unit, div_one, ← mul_sub, qc_diff]; ring

/-- Constant viscosity `η` and penalty `γ`. -/
def const (η γ : ℝ) : Coeffs :=
  ⟨fun _ _ _ => η, fun _ _ _ => γ, fun _ _ _ => η, fun _ _ _ => η, fun _ _ _ => η, fun _ _ _ => 0⟩

/-- **An explicit eigenvector.** On `(n + 1)³` unit cells with constant `η`, `γ` and free slip,
the alternating mode has the eigenvalue
`(3γ + 4η) (2 + 2 cos(π / (n + 1))) / (2γ + 20/3 η)`. -/
theorem checkerboard {n : ℕ} (hn : 0 < n) {η γ : ℝ} (hη : 0 < η) (hγ : 0 < γ) :
    Eigenpair unit unit unit n n n (fun _ _ => 1) (fun _ _ => 1) (const η γ) (const η γ)
      (fun k j l => pn n k * qc n j * qc n l) (fun i m l => qc n i * pn n m * qc n l)
      (fun i j q => qc n i * qc n j * pn n q)
      ((3 * γ + 4 * η) * sn n / (2 * γ + 20 / 3 * η)) := by
  have hd : 0 < 2 * γ + 20 / 3 * η := by positivity
  have dv : ∀ i j l, dvg unit unit unit (fun k j l => pn n k * qc n j * qc n l)
      (fun i m l => qc n i * pn n m * qc n l) (fun i j q => qc n i * qc n j * pn n q) i j l =
      3 * (qc n i * qc n j * qc n l) := by
    intro i j l
    simp only [dvg, dxi, width_unit]
    unfold qc; ring
  have gx : ∀ k j l, diagX unit unit unit n n (const η γ) k j l = 2 * γ + 20 / 3 * η := by
    intro k j l; simp only [diagX, cdist_unit, width_unit, velDist_unit, const]; ring
  have gy : ∀ k j l, diagY unit unit unit n n (const η γ) k j l = 2 * γ + 20 / 3 * η := by
    intro k j l; simp only [diagY, cdist_unit, width_unit, velDist_unit, const]; ring
  have gz : ∀ k j l, diagZ unit unit unit n n (const η γ) k j l = 2 * γ + 20 / 3 * η := by
    intro k j l; simp only [diagZ, cdist_unit, width_unit, velDist_unit, const]; ring
  have txy : ∀ k m l, k < n + 2 → m < n + 2 → τxy unit unit n n (fun _ _ => 1) (fun _ _ => 1)
      (const η γ) (fun k j l => pn n k * qc n j * qc n l) (fun i m l => qc n i * pn n m * qc n l)
      k m l = -2 * η * sn n * (pn n k * pn n m * qc n l) := by
    intro k m l hk hm
    simp only [τxy, const]
    rw [dt_qc n (pn n k * qc n l) (fun j => by ring) m hm,
      dt_qc n (pn n m * qc n l) (fun j => by ring) k hk]
    ring
  have txz : ∀ k j q, k < n + 2 → q < n + 2 → τxz unit unit n n (fun _ _ => 1) (fun _ _ => 1)
      (const η γ) (fun k j l => pn n k * qc n j * qc n l) (fun i j q => qc n i * qc n j * pn n q)
      k j q = -2 * η * sn n * (pn n k * qc n j * pn n q) := by
    intro k j q hk hq
    simp only [τxz, const]
    rw [dt_qc n (pn n k * qc n j) (fun j => by ring) q hq,
      dt_qc n (qc n j * pn n q) (fun j => by ring) k hk]
    ring
  have tyz : ∀ i m q, m < n + 2 → q < n + 2 → τyz unit unit n n (fun _ _ => 1) (fun _ _ => 1)
      (const η γ) (fun i m l => qc n i * pn n m * qc n l) (fun i j q => qc n i * qc n j * pn n q)
      i m q = -2 * η * sn n * (qc n i * pn n m * pn n q) := by
    intro i m q hm hq
    simp only [τyz, const]
    rw [dt_qc n (qc n i * pn n m) (fun j => by ring) q hq,
      dt_qc n (qc n i * pn n q) (fun j => by ring) m hm]
    ring
  have ev : ∀ t : ℝ, (3 * γ + 4 * η) * sn n / (2 * γ + 20 / 3 * η) *
      ((2 * γ + 20 / 3 * η) * t) = (3 * γ + 4 * η) * sn n * t := fun t => by field_simp
  refine ⟨⟨?_, ?_, ?_, ?_, ?_, ?_⟩, ?_, ?_, ?_, ?_⟩
  · intro j l; simp [pn_zero]
  · intro j l; simp [pn_last]
  · intro j l; simp [pn_zero]
  · intro j l; simp [pn_last]
  · intro j l; simp [pn_zero]
  · intro j l; simp [pn_last]
  · intro k hk j hj l hl
    refine .inr ⟨by rw [gx]; exact hd, ?_⟩
    rw [gx, ev, rowX]
    simp only [dxa, dxi, width_unit, cdist_unit, σ, dv]
    rw [txy _ _ _ (by omega) (by omega), txy _ _ _ (by omega) (by omega),
      txz _ _ _ (by omega) (by omega), txz _ _ _ (by omega) (by omega)]
    have h := qc_diff n k
    simp only [const]
    unfold qc at h ⊢
    linear_combination (-3 * γ * ((pn n (j + 1) - pn n j) * (pn n (l + 1) - pn n l))) * h
  · intro i hi m hm l hl
    refine .inr ⟨by rw [gy]; exact hd, ?_⟩
    rw [gy, ev, rowY]
    simp only [dxa, dxi, width_unit, cdist_unit, σ, dv]
    rw [txy _ _ _ (by omega) (by omega), txy _ _ _ (by omega) (by omega),
      tyz _ _ _ (by omega) (by omega), tyz _ _ _ (by omega) (by omega)]
    have h := qc_diff n m
    simp only [const]
    unfold qc at h ⊢
    linear_combination (-3 * γ * ((pn n (i + 1) - pn n i) * (pn n (l + 1) - pn n l))) * h
  · intro i hi j hj q hq
    refine .inr ⟨by rw [gz]; exact hd, ?_⟩
    rw [gz, ev, rowZ]
    simp only [dxa, dxi, width_unit, cdist_unit, σ, dv]
    rw [txz _ _ _ (by omega) (by omega), txz _ _ _ (by omega) (by omega),
      tyz _ _ _ (by omega) (by omega), tyz _ _ _ (by omega) (by omega)]
    have h := qc_diff n q
    simp only [const]
    unfold qc at h ⊢
    linear_combination (-3 * γ * ((pn n (i + 1) - pn n i) * (pn n (j + 1) - pn n j))) * h
  · refine .inl ⟨0, hn, 0, by omega, 0, by omega, ?_⟩
    have h1 : pn n 1 ≠ 0 := by
      have h2 : (0 : ℝ) < n := by exact_mod_cast hn
      have h3 : 0 < Real.sin (Real.pi / (n + 1)) := by
        refine Real.sin_pos_of_pos_of_lt_pi (by positivity) ?_
        rw [div_lt_iff₀ (by positivity)]
        nlinarith [Real.pi_pos]
      simp [pn, h3.ne']
    simp [qc, pn_zero, h1]

/-- **`6` is the best constant.** For every `ε > 0` there are a uniform grid and a constant penalty
with an eigenvalue of `D⁻¹A` above `6 - ε`. -/
theorem six_sharp {ε : ℝ} (hε : 0 < ε) : ∃ (n : ℕ) (γ : ℝ) (u v w : ℕ → ℕ → ℕ → ℝ) (μ : ℝ),
    0 < γ ∧ 6 - ε < μ ∧ Eigenpair unit unit unit n n n (fun _ _ => 1) (fun _ _ => 1) (const 1 γ)
      (const 1 γ) u v w μ := by
  obtain ⟨n, hn⟩ := exists_nat_gt (36 / ε + 4)
  have h0 : 0 < 36 / ε := by positivity
  have hn0 : 0 < n := by
    have : (0 : ℝ) < n := by linarith
    exact_mod_cast this
  set m : ℝ := n + 1 with hm
  have m4 : 4 < m := by linarith
  have mε : 36 / m < ε := by
    rw [div_lt_iff₀ (by linarith), ← div_lt_iff₀' hε]; linarith
  refine ⟨n, m, _, _, _, _, by linarith, ?_, checkerboard hn0 one_pos (by linarith)⟩
  have hs : 4 - 16 / m ≤ sn n := by
    have h1 := Real.one_sub_sq_div_two_le_cos (x := Real.pi / (n + 1))
    have h2 : (Real.pi / (n + 1)) ^ 2 ≤ 16 / m := by
      rw [← hm, div_pow, div_le_div_iff₀ (by positivity) (by linarith)]
      have : Real.pi ^ 2 ≤ 16 := by nlinarith [Real.pi_pos, Real.pi_le_four]
      nlinarith
    unfold sn; linarith
  have h1 : 6 - 36 / m ≤ (3 * m + 4 * 1) * (4 - 16 / m) / (2 * m + 20 / 3 * 1) := by
    rw [le_div_iff₀ (by linarith)]
    have : (6 - 36 / m) * (2 * m + 20 / 3 * 1) = 12 * m - 32 - 240 / m := by field_simp; ring
    have : (3 * m + 4 * 1) * (4 - 16 / m) = 12 * m - 32 - 64 / m := by field_simp; ring
    have : 64 / m ≤ 240 / m := by gcongr; norm_num
    linarith
  have h2 : (3 * m + 4 * 1) * (4 - 16 / m) / (2 * m + 20 / 3 * 1) ≤
      (3 * m + 4 * 1) * sn n / (2 * m + 20 / 3 * 1) := by gcongr
  linarith

/-- **The 2D constant fails at the default penalty.** With `γ = 20 η` (`γfact = 20`) and three cells
per direction, `144/35 > 4` is an eigenvalue. -/
theorem default_penalty : ∃ u v w : ℕ → ℕ → ℕ → ℝ,
    Eigenpair unit unit unit 2 2 2 (fun _ _ => 1) (fun _ _ => 1) (const 1 20) (const 1 20) u v w
      (144 / 35) := by
  have h := checkerboard (n := 2) (by norm_num) (η := 1) (γ := 20) one_pos (by norm_num)
  have hs : sn 2 = 3 := by
    unfold sn
    rw [show Real.pi / ((2 : ℕ) + 1 : ℝ) = Real.pi / 3 by norm_num, Real.cos_pi_div_three]; norm_num
  rw [hs, show (3 * 20 + 4 * 1) * 3 / (2 * 20 + 20 / 3 * 1) = (144 / 35 : ℝ) by norm_num] at h
  exact ⟨_, _, _, h⟩

end JustRelax.Box3D
