module

public import JustRelax.FSAIBound
public import JustRelax.TrialStress

@[expose] public section

/-!
Computable versions, over the rationals, of the definitions the preconditioner theorems are about.
`Operator`, `FSAI` and `FSAIBound` work over the reals, where nothing can be evaluated.
`ExportPreconditioners.lean` evaluates the definitions of this file and writes the reference data of
the Julia kernels. Every exported number is tied to the real definition by a theorem:

| Exported | Theorem | Real definition |
| --- | --- | --- |
| rows of `A V` | `rowX_cast`, `rowY_cast` | `Operator.rowX`, `Operator.rowY` |
| horizontal free-surface term | `advection_cast` | `Operator.advection` |
| diagonal of the solver | `diagX_cast`, `diagY_cast` | `Operator.diagX`, `Operator.diagY` |
| `g²`, `g·gW`, `g·gS` | `gSq_cast`, `coupling_cast` | `FSAIBound.gDiag`, entries of `FSAIBound.forward` |
| `M r` | `applyM_cast` | `FSAIBound.backward (FSAIBound.forward (S r))` |
| `M A V` | `applyM_cast`, `applySA_cast` | the operator of `FSAIBound.eigenvalue_le_four` |

`opCoeffs` and `diagCoeffs` build the coefficients of `Operator.Coeffs` from viscosities, penalty, rock
fractions and `ρg`, as the kernels do. `opCoeffs_nonneg` and `opCoeffs_le` show that they satisfy the
hypotheses of the eigenvalue bounds.
-/
namespace JustRelax.Reference

open JustRelax.Grid JustRelax.FSAIBound Finset

/-! ### The operator -/

/-- Rational `Operator.Coeffs`. -/
structure Coeffs where
  e : ℕ → ℕ → ℚ
  g : ℕ → ℕ → ℚ
  h : ℕ → ℕ → ℚ
  c : ℕ → ℕ → ℚ

/-- The same coefficients over the reals. -/
def Coeffs.real (a : Coeffs) : Operator.Coeffs :=
  ⟨fun i j => a.e i j, fun i j => a.g i j, fun i j => a.h i j, fun i j => a.c i j⟩

/-- Rational `Operator.Walls`. -/
structure Walls where
  w : ℚ
  e : ℚ
  s : ℚ
  n : ℚ

/-- The same ghost ratios over the reals. -/
def Walls.real (r : Walls) : Operator.Walls := ⟨r.w, r.e, r.s, r.n⟩

/-- `Operator.dt`. -/
def dt (y : ℕ → ℚ) (M : ℕ) (lo hi : ℚ) (f : ℕ → ℚ) : ℕ → ℚ
  | 0 => (f 0 - lo * f 0) / width y 0
  | j + 1 => if j = M then (hi * f M - f M) / width y M else (f (j + 1) - f j) / cdist y j

variable (x y : ℕ → ℚ) (N M : ℕ) (r : Walls) (a : Coeffs) (u v : ℕ → ℕ → ℚ)

/-- `Operator.ux`. -/
def ux (i j : ℕ) : ℚ := dxi x (fun k => u k j) i
/-- `Operator.vy`. -/
def vy (i j : ℕ) : ℚ := dxi y (fun l => v i l) j

/-- `Operator.σx`. -/
def σx (i j : ℕ) : ℚ :=
  2 * a.e i j * (ux x u i j - (ux x u i j + vy y v i j) / 3) +
    a.g i j * (ux x u i j + vy y v i j)

/-- `Operator.σy`. -/
def σy (i j : ℕ) : ℚ :=
  2 * a.e i j * (vy y v i j - (ux x u i j + vy y v i j) / 3) +
    a.g i j * (ux x u i j + vy y v i j)

/-- `Operator.shear`. -/
def shear (i j : ℕ) : ℚ :=
  dt y M r.s r.n (fun l => u i l) j + dt x N r.w r.e (fun k => v k j) i

/-- `Operator.τ`. -/
def τ (i j : ℕ) : ℚ := a.h i j * shear x y N M r u v i j

/-- `Operator.rowX`. -/
def rowX (k j : ℕ) : ℚ :=
  -(dxa x (fun i => σx x y a u v i j) k + dxi y (fun l => τ x y N M r a u v (k + 1) l) j)

/-- `Operator.rowY`. -/
def rowY (i l : ℕ) : ℚ :=
  -(dxa y (fun j => σy x y a u v i j) l + dxi x (fun k => τ x y N M r a u v k (l + 1)) i) +
    a.c i (l + 1) * v i (l + 1)

/-- `Operator.velDist`. -/
def velDist (y : ℕ → ℚ) (M : ℕ) : ℕ → ℚ
  | 0 => width y 0
  | j + 1 => if j = M then width y M else cdist y j

/-- `Operator.diagX`. -/
def diagX (k j : ℕ) : ℚ :=
  a.h (k + 1) (j + 1) / (width y j * velDist y M (j + 1)) +
    a.h (k + 1) j / (width y j * velDist y M j) +
    (a.g (k + 1) j + 4 / 3 * a.e (k + 1) j) / (cdist x k * width x (k + 1)) +
    (a.g k j + 4 / 3 * a.e k j) / (cdist x k * width x k)

/-- `Operator.diagY`. -/
def diagY (i l : ℕ) : ℚ :=
  a.h (i + 1) (l + 1) / (width x i * velDist x N (i + 1)) +
    a.h i (l + 1) / (width x i * velDist x N i) +
    (a.g i (l + 1) + 4 / 3 * a.e i (l + 1)) / (cdist y l * width y (l + 1)) +
    (a.g i l + 4 / 3 * a.e i l) / (cdist y l * width y l) + a.c i (l + 1)

/-- `Operator.gradX`. -/
def gradX (ρ : ℕ → ℕ → ℚ) : ℕ → ℕ → ℚ
  | 0, _ => 0
  | k + 1, j => if k = N then 0 else (ρ (k + 1) j - ρ k j) / cdist x k

/-- `Operator.advection`. -/
def advection (θdt : ℚ) (ρ u : ℕ → ℕ → ℚ) (i l : ℕ) : ℚ :=
  θdt * ((u i l * gradX x N ρ i l + u i (l + 1) * gradX x N ρ i (l + 1) +
    u (i + 1) l * gradX x N ρ (i + 1) l + u (i + 1) (l + 1) * gradX x N ρ (i + 1) (l + 1)) / 4)

section Cast

/-- Values over the reals. -/
abbrev real (f : ℕ → ℚ) : ℕ → ℝ := fun i => f i
/-- Values over the reals. -/
abbrev real₂ (f : ℕ → ℕ → ℚ) : ℕ → ℕ → ℝ := fun i j => f i j

theorem width_cast (i : ℕ) : width (real x) i = (width x i : ℚ) := by simp [width]
theorem cdist_cast (i : ℕ) : cdist (real x) i = (cdist x i : ℚ) := by simp [cdist, center]
theorem dxi_cast (f : ℕ → ℚ) (i : ℕ) : dxi (real x) (real f) i = (dxi x f i : ℚ) := by
  simp [dxi, width]
theorem dxa_cast (f : ℕ → ℚ) (i : ℕ) : dxa (real x) (real f) i = (dxa x f i : ℚ) := by
  simp [dxa, cdist, center]

theorem dt_cast (lo hi : ℚ) (f : ℕ → ℚ) (j : ℕ) :
    Operator.dt (real y) M lo hi (real f) j = (dt y M lo hi f j : ℚ) := by
  cases j with
  | zero => simp [Operator.dt, dt, width_cast]
  | succ j => simp only [Operator.dt, dt, width_cast, cdist_cast]; split_ifs <;> push_cast <;> rfl

theorem velDist_cast (j : ℕ) : Operator.velDist (real y) M j = (velDist y M j : ℚ) := by
  cases j with
  | zero => simp [Operator.velDist, velDist, width_cast]
  | succ j => simp only [Operator.velDist, velDist, width_cast, cdist_cast]; split_ifs <;> rfl

theorem σx_cast (i j : ℕ) : Operator.σx (real x) (real y) a.real (real₂ u) (real₂ v) i j =
    (σx x y a u v i j : ℚ) := by
  have h1 : Operator.ux (real x) (real₂ u) i j = (ux x u i j : ℚ) := dxi_cast x _ i
  have h2 : Operator.vy (real y) (real₂ v) i j = (vy y v i j : ℚ) := dxi_cast y _ j
  simp only [Operator.σx, σx, h1, h2, Coeffs.real]; push_cast; rfl

theorem σy_cast (i j : ℕ) : Operator.σy (real x) (real y) a.real (real₂ u) (real₂ v) i j =
    (σy x y a u v i j : ℚ) := by
  have h1 : Operator.ux (real x) (real₂ u) i j = (ux x u i j : ℚ) := dxi_cast x _ i
  have h2 : Operator.vy (real y) (real₂ v) i j = (vy y v i j : ℚ) := dxi_cast y _ j
  simp only [Operator.σy, σy, h1, h2, Coeffs.real]; push_cast; rfl

theorem τ_cast (i j : ℕ) : Operator.τ (real x) (real y) N M r.real a.real (real₂ u) (real₂ v) i j =
    (τ x y N M r a u v i j : ℚ) := by
  have h1 := dt_cast y M r.s r.n (fun l => u i l) j
  have h2 := dt_cast x N r.w r.e (fun k => v k j) i
  simp only [Operator.τ, Operator.shear, τ, shear, Walls.real, Coeffs.real]
  rw [h1, h2]; push_cast; rfl

theorem rowX_cast (k j : ℕ) :
    Operator.rowX (real x) (real y) N M r.real a.real (real₂ u) (real₂ v) k j =
      (rowX x y N M r a u v k j : ℚ) := by
  simp only [Operator.rowX, rowX, σx_cast, τ_cast]
  rw [dxa_cast x (fun i => σx x y a u v i j), dxi_cast y fun l => τ x y N M r a u v (k + 1) l]
  push_cast; rfl

theorem rowY_cast (i l : ℕ) :
    Operator.rowY (real x) (real y) N M r.real a.real (real₂ u) (real₂ v) i l =
      (rowY x y N M r a u v i l : ℚ) := by
  simp only [Operator.rowY, rowY, σy_cast, τ_cast]
  rw [dxa_cast y (fun j => σy x y a u v i j), dxi_cast x fun k => τ x y N M r a u v k (l + 1)]
  simp only [Coeffs.real]; push_cast; rfl

theorem diagX_cast (k j : ℕ) :
    Operator.diagX (real x) (real y) M a.real k j = (diagX x y M a k j : ℚ) := by
  simp only [Operator.diagX, diagX, velDist_cast, width_cast, cdist_cast, Coeffs.real]; push_cast; rfl

theorem diagY_cast (i l : ℕ) :
    Operator.diagY (real x) (real y) N a.real i l = (diagY x y N a i l : ℚ) := by
  simp only [Operator.diagY, diagY, velDist_cast, width_cast, cdist_cast, Coeffs.real]; push_cast; rfl

theorem gradX_cast (ρ : ℕ → ℕ → ℚ) (k j : ℕ) :
    Operator.gradX (real x) N (real₂ ρ) k j = (gradX x N ρ k j : ℚ) := by
  cases k with
  | zero => simp [Operator.gradX, gradX]
  | succ k => simp only [Operator.gradX, gradX, cdist_cast]; split_ifs <;> push_cast <;> rfl

theorem advection_cast (θdt : ℚ) (ρ u : ℕ → ℕ → ℚ) (i l : ℕ) :
    Operator.advection (real x) N θdt (real₂ ρ) (real₂ u) i l = (advection x N θdt ρ u i l : ℚ) := by
  simp only [Operator.advection, advection, gradX_cast]; push_cast; rfl

end Cast

/-! ### Coefficients of the kernels -/

/-- Rock fractions of a `RockRatio`: cells, vertices, x-faces and y-faces. -/
structure Rock where
  c : ℕ → ℕ → ℚ
  v : ℕ → ℕ → ℚ
  fx : ℕ → ℕ → ℚ
  fy : ℕ → ℕ → ℚ

/-- Fractions between 0 and 1. -/
def Rock.Fractions (ϕ : Rock) : Prop :=
  (∀ i j, 0 ≤ ϕ.c i j ∧ ϕ.c i j ≤ 1) ∧ ∀ i j, 0 ≤ ϕ.v i j

/-- `isvalid_c`. -/
def Rock.validC (ϕ : Rock) (i j : ℕ) : Bool :=
  0 < ϕ.c i j && 0 < ϕ.fx i j && 0 < ϕ.fx (i + 1) j && 0 < ϕ.fy i j && 0 < ϕ.fy i (j + 1)

/-- `isvalid_v`. -/
def Rock.validV (ϕ : Rock) (N M i j : ℕ) : Bool :=
  0 < ϕ.v i j && 0 < ϕ.fx i (min j M) && 0 < ϕ.fx i (j - 1) && 0 < ϕ.fy (min i N) j && 0 < ϕ.fy (i - 1) j

/-- Material fields: viscosity at cells `η` and vertices `ηv`, penalty `γ_eff`, `inv(G dt)`, `ρg` at
cells, and `θΔt` of the free-surface stabilization. -/
structure Material where
  η : ℕ → ℕ → ℚ
  ηv : ℕ → ℕ → ℚ
  γ : ℕ → ℕ → ℚ
  invGdt : ℚ
  ρg : ℕ → ℕ → ℚ
  θdt : ℚ

/-- `ϕ ρg` of `_fssa_ρg`. -/
def rockLoad (ϕ : Rock) (m : Material) (i j : ℕ) : ℚ := m.ρg i j * ϕ.c i j

/-- `-θΔt min(∂y(ρg), 0)` at the y-face `l`: `fssa_normal_gradient`. The face takes the density of the
second cell above it if the next face up is not an unknown (`_fssa_above`). -/
def fsCoeff (y : ℕ → ℚ) (M : ℕ) (ϕ : Rock) (m : Material) (i : ℕ) : ℕ → ℚ
  | 0 => 0
  | l + 1 =>
    let above := if l + 2 < M + 1 ∧ ϕ.fy i (l + 2) = 0 then l + 2 else l + 1
    m.θdt * -min ((rockLoad ϕ m i above - rockLoad ϕ m i l) * (cdist y l)⁻¹) 0

/-- Coefficients of the operator: `velocity_kernels_VS.jl`, and `velocity_kernels.jl` for `ϕ = 1`. -/
def opCoeffs (y : ℕ → ℚ) (N M : ℕ) (ϕ : Rock) (m : Material) : Coeffs where
  e i j := if ϕ.validC i j then ϕ.c i j * TrialStress.ηve (m.η i j) m.invGdt else 0
  g i j := if ϕ.validC i j then ϕ.c i j ^ 2 * m.γ i j else 0
  h i j := if ϕ.validV N M i j then ϕ.v i j * TrialStress.ηve (m.ηv i j) m.invGdt else 0
  c := fsCoeff y M ϕ m

/-- Coefficients of the diagonal: `Gershgorin_VS.jl`, and `Gershgorin.jl` for `ϕ = 1`. -/
def diagCoeffs (y : ℕ → ℚ) (M : ℕ) (ϕ : Rock) (m : Material) : Coeffs where
  e i j := ϕ.c i j * TrialStress.ηve (m.η i j) m.invGdt
  g i j := ϕ.c i j * m.γ i j
  h i j := ϕ.v i j * TrialStress.ηve (m.ηv i j) m.invGdt
  c := fsCoeff y M ϕ m

/-- Nonnegative material fields. -/
structure Material.Nonneg (m : Material) : Prop where
  η : ∀ i j, 0 ≤ m.η i j
  ηv : ∀ i j, 0 ≤ m.ηv i j
  γ : ∀ i j, 0 ≤ m.γ i j
  invGdt : 0 ≤ m.invGdt
  θdt : 0 ≤ m.θdt

variable {ϕ : Rock} {m : Material}

theorem ηve_nonneg {η g : ℚ} (hη : 0 ≤ η) (hg : 0 ≤ g) : 0 ≤ TrialStress.ηve η g := by
  unfold TrialStress.ηve; positivity

theorem fsCoeff_nonneg (hm : m.Nonneg) (i l : ℕ) : 0 ≤ fsCoeff y M ϕ m i l := by
  cases l with
  | zero => exact le_rfl
  | succ l =>
    simp only [fsCoeff]
    exact mul_nonneg hm.θdt (neg_nonneg.mpr (min_le_right _ _))

/-- The coefficients of the operator are nonnegative: `Operator.Coeffs.Nonneg` of the bounds. -/
theorem opCoeffs_nonneg (hm : m.Nonneg) (hϕ : ϕ.Fractions) : (opCoeffs y N M ϕ m).real.Nonneg where
  e i j := by
    simp only [Coeffs.real, opCoeffs]
    have := ηve_nonneg (hm.η i j) hm.invGdt
    split_ifs
    · exact_mod_cast mul_nonneg (hϕ.1 i j).1 this
    · simp
  g i j := by
    simp only [Coeffs.real, opCoeffs]
    split_ifs
    · exact_mod_cast mul_nonneg (sq_nonneg (ϕ.c i j)) (hm.γ i j)
    · simp
  h i j := by
    simp only [Coeffs.real, opCoeffs]
    have := ηve_nonneg (hm.ηv i j) hm.invGdt
    split_ifs
    · exact_mod_cast mul_nonneg (hϕ.2 i j) this
    · simp
  c i l := by
    simp only [Coeffs.real, opCoeffs]
    exact_mod_cast fsCoeff_nonneg y M hm i l

/-- The coefficients of the diagonal bound those of the operator: `Operator.Coeffs.Le` of the bounds. -/
theorem opCoeffs_le (hm : m.Nonneg) (hϕ : ϕ.Fractions) :
    (opCoeffs y N M ϕ m).real.Le (diagCoeffs y M ϕ m).real where
  e i j := by
    have := mul_nonneg (hϕ.1 i j).1 (ηve_nonneg (hm.η i j) hm.invGdt)
    simp only [Coeffs.real, opCoeffs, diagCoeffs]
    split_ifs
    · exact le_rfl
    · exact_mod_cast this
  g i j := by
    obtain ⟨h0, h1⟩ := hϕ.1 i j
    have := hm.γ i j
    simp only [Coeffs.real, opCoeffs, diagCoeffs]
    split_ifs
    · have h2 : ϕ.c i j ^ 2 * m.γ i j ≤ ϕ.c i j * m.γ i j :=
        mul_le_mul_of_nonneg_right (by nlinarith) this
      exact_mod_cast h2
    · exact_mod_cast mul_nonneg h0 this
  h i j := by
    have := mul_nonneg (hϕ.2 i j) (ηve_nonneg (hm.ηv i j) hm.invGdt)
    simp only [Coeffs.real, opCoeffs, diagCoeffs]
    split_ifs
    · exact le_rfl
    · exact_mod_cast this
  c i l := le_rfl

/-! ### The preconditioner -/

/-- Values at the velocity nodes, stored: a function would be evaluated again at every use. -/
structure Table (N M : ℕ) where
  x : Vector (Vector ℚ (M + 1)) N
  y : Vector (Vector ℚ M) (N + 1)

variable {N M : ℕ}

/-- The table of `f`. -/
def Table.of (f : Node N M → ℚ) : Table N M :=
  ⟨Vector.ofFn fun k => Vector.ofFn fun j => f (.inl (k, j)),
    Vector.ofFn fun i => Vector.ofFn fun l => f (.inr (i, l))⟩

/-- Value at a node. -/
def Table.get (t : Table N M) : Node N M → ℚ
  | .inl (k, j) => t.x[k][j]
  | .inr (i, l) => t.y[i][l]

@[simp] theorem Table.get_of (f : Node N M → ℚ) (s : Node N M) : (Table.of f).get s = f s := by
  rcases s with ⟨k, j⟩ | ⟨i, l⟩ <;> simp [Table.of, Table.get]

/-- `FSAIBound.uOf`. -/
def uOf (X : Table N M) : ℕ → ℕ → ℚ
  | 0, _ => 0
  | k + 1, j => if h : k < N ∧ j < M + 1 then X.get (.inl (⟨k, h.1⟩, ⟨j, h.2⟩)) else 0

/-- `FSAIBound.vOf`. -/
def vOf (X : Table N M) (i : ℕ) : ℕ → ℚ
  | 0 => 0
  | l + 1 => if h : i < N + 1 ∧ l < M then X.get (.inr (⟨i, h.1⟩, ⟨l, h.2⟩)) else 0

variable (b : Coeffs) (act : Node N M → Bool)

/-- Control volume of a node. -/
def volume : Node N M → ℚ
  | .inl (k, j) => cdist x k * width y j
  | .inr (i, l) => width x i * cdist y l

/-- Diagonal of the solver at a node. -/
def diag : Node N M → ℚ
  | .inl (k, j) => diagX x y M b k j
  | .inr (i, l) => diagY x y N b i l

/-- `FSAIBound.SD`. -/
def SD (s : Node N M) : ℚ := if act s then volume x y s * diag x y b s else 1

/-- `FSAIBound.lower₀`. -/
def lower₀ : Node N M → Node N M → ℚ
  | .inl (k, j), .inl (k', j') =>
    (if j' = j then (if (k' : ℕ) + 1 = k then
      width y j * ((b.g k j + 4 / 3 * b.e k j) / width x k) else 0) else 0) +
    (if k' = k then (if (j' : ℕ) + 1 = j then
      cdist x k * (b.h (k + 1) j / cdist y j') else 0) else 0)
  | .inr (i, l), .inr (i', l') =>
    (if l' = l then (if (i' : ℕ) + 1 = i then
      cdist y l * (b.h i (l + 1) / cdist x i') else 0) else 0) +
    (if i' = i then (if (l' : ℕ) + 1 = l then
      width x i * ((b.g i l + 4 / 3 * b.e i l) / width y l) else 0) else 0)
  | _, _ => 0

/-- `FSAIBound.lower`. -/
def lower (r s : Node N M) : ℚ := if act r && act s then lower₀ x y b r s else 0

/-- Rows of `S A X` at the unknowns: `FSAIBound.applySA`. -/
def applySA (r : Walls) (a : Coeffs) (X : Table N M) : Table N M :=
  Table.of fun s => if act s then (match s with
    | .inl (k, j) => cdist x k * width y j * rowX x y N M r a (uOf X) (vOf X) k j
    | .inr (i, l) => width x i * cdist y l * rowY x y N M r a (uOf X) (vOf X) i l) else 0

/-- The factor: `S D`, the pivots, and `g²`, which is rational where `g` is not. -/
structure Factor (N M : ℕ) where
  sd : Table N M
  pivot : Table N M
  gSq : Table N M

/-- The factor of `fsai_factor!`. -/
def factor : Factor N M :=
  let sd := Table.of (SD x y b act)
  let pivot := Table.of fun r => sd.get r - ∑ s, lower x y b act r s ^ 2 / sd.get s
  ⟨sd, pivot, Table.of fun r => if act r then (pivot.get r)⁻¹ else 0⟩

/-- The entry of `G` at the column `s` over the diagonal entry `g` of the row `r`. -/
def coupling (F : Factor N M) (r s : Node N M) : ℚ := lower x y b act r s / F.sd.get s

/-- `GᵀG w`. The square roots of the two factors cancel. -/
def applyM (F : Factor N M) (w : Table N M) : Table N M :=
  let z := Table.of fun r => w.get r + ∑ s, coupling x y b act F r s * w.get s
  Table.of fun s => F.gSq.get s * z.get s + ∑ r, coupling x y b act F r s * (F.gSq.get r * z.get r)

section Cast

/-- The values of a table over the reals. -/
abbrev Table.real (X : Table N M) : Node N M → ℝ := fun s => X.get s

/-- The unknowns as a proposition. -/
abbrev active (act : Node N M → Bool) : Node N M → Prop := fun s => act s = true

theorem uOf_cast (X : Table N M) : FSAIBound.uOf X.real = real₂ (uOf X) := by
  funext k j
  cases k with
  | zero => simp [FSAIBound.uOf, uOf, real₂]
  | succ k => simp only [FSAIBound.uOf, uOf, real₂]; split_ifs <;> simp

theorem vOf_cast (X : Table N M) : FSAIBound.vOf X.real = real₂ (vOf X) := by
  funext i l
  cases l with
  | zero => simp [FSAIBound.vOf, vOf, real₂]
  | succ l => simp only [FSAIBound.vOf, vOf, real₂]; split_ifs <;> simp

theorem SD_cast (s : Node N M) :
    FSAIBound.SD (real x) (real y) b.real (active act) s = (SD x y b act s : ℚ) := by
  rcases s with ⟨k, j⟩ | ⟨i, l⟩
  · simp only [FSAIBound.SD, SD, volume, diag, diagX_cast, width_cast, cdist_cast]
    split_ifs <;> push_cast <;> rfl
  · simp only [FSAIBound.SD, SD, volume, diag, diagY_cast, width_cast, cdist_cast]
    split_ifs <;> push_cast <;> rfl

theorem lower_cast (r s : Node N M) :
    FSAIBound.lower (real x) (real y) b.real (active act) r s = (lower x y b act r s : ℚ) := by
  have h0 : FSAIBound.lower₀ (real x) (real y) b.real r s = (lower₀ x y b r s : ℚ) := by
    rcases r with ⟨k, j⟩ | ⟨i, l⟩ <;> rcases s with ⟨k', j'⟩ | ⟨i', l'⟩ <;>
      simp only [FSAIBound.lower₀, lower₀, width_cast, cdist_cast, Coeffs.real, Rat.cast_zero] <;>
      push_cast [apply_ite (Rat.cast : ℚ → ℝ)] <;> rfl
  simp only [FSAIBound.lower, lower, h0, Bool.and_eq_true]
  split_ifs <;> simp

/-- `S A X` is the vector of `FSAIBound.eigenvalue_le_four`. -/
theorem applySA_cast (r : Walls) (a : Coeffs) (X : Table N M) (s : Node N M) :
    FSAIBound.applySA (real x) (real y) r.real a.real (active act) X.real s =
      ((applySA x y act r a X).get s : ℚ) := by
  rcases s with ⟨k, j⟩ | ⟨i, l⟩
  · simp only [FSAIBound.applySA, applySA, Table.get_of, uOf_cast, vOf_cast, rowX_cast, width_cast,
      cdist_cast]
    split_ifs <;> push_cast <;> rfl
  · simp only [FSAIBound.applySA, applySA, Table.get_of, uOf_cast, vOf_cast, rowY_cast, width_cast,
      cdist_cast]
    split_ifs <;> push_cast <;> rfl

theorem sd_cast (s : Node N M) :
    FSAIBound.SD (real x) (real y) b.real (active act) s = ((factor x y b act).sd.get s : ℚ) := by
  simp [factor, SD_cast]

theorem pivot_cast (s : Node N M) :
    FSAI.pivotSum (FSAIBound.lower (real x) (real y) b.real (active act))
      (FSAIBound.SD (real x) (real y) b.real (active act)) s = ((factor x y b act).pivot.get s : ℚ) := by
  simp only [FSAI.pivotSum, lower_cast, sd_cast]
  simp [factor]

theorem coupling_cast (r s : Node N M) :
    FSAIBound.lower (real x) (real y) b.real (active act) r s /
      FSAIBound.SD (real x) (real y) b.real (active act) s =
        (coupling x y b act (factor x y b act) r s : ℚ) := by
  rw [lower_cast, sd_cast, coupling]; push_cast; rfl

/-- `g²` for nonnegative pivots. With `coupling_cast`, `g·gW` and `g·gS` are the couplings times it. -/
theorem gSq_cast (s : Node N M) (hp : 0 ≤ (factor x y b act).pivot.get s) :
    FSAIBound.gDiag (real x) (real y) b.real (active act) s *
      FSAIBound.gDiag (real x) (real y) b.real (active act) s =
        ((factor x y b act).gSq.get s : ℚ) := by
  have hq : (factor x y b act).gSq.get s = if act s then ((factor x y b act).pivot.get s)⁻¹ else 0 := by
    simp [factor]
  rw [FSAIBound.gDiag, pivot_cast, hq]
  split_ifs
  · rw [← mul_inv, Real.mul_self_sqrt (by exact_mod_cast hp)]; push_cast; rfl
  · simp

/-- **`GᵀG w`** is the product of the two sweeps of the solver, for nonnegative pivots. -/
theorem applyM_cast (hp : ∀ s, 0 ≤ (factor x y b act).pivot.get s) (w : Table N M) (s : Node N M) :
    FSAIBound.backward (real x) (real y) b.real (active act)
      (FSAIBound.forward (real x) (real y) b.real (active act) w.real) s =
        ((applyM x y b act (factor x y b act) w).get s : ℚ) := by
  have hf : ∀ r, FSAIBound.forward (real x) (real y) b.real (active act) w.real r =
      FSAIBound.gDiag (real x) (real y) b.real (active act) r *
        ((w.get r + ∑ t, coupling x y b act (factor x y b act) r t * w.get t : ℚ) : ℝ) := by
    intro r
    simp only [FSAIBound.forward, coupling_cast]
    push_cast
    rw [mul_add, mul_sum]
    congr 1
    exact sum_congr rfl fun t _ => by ring
  simp only [FSAIBound.backward, hf, coupling_cast, applyM, Table.get_of]
  push_cast
  congr 1
  · rw [← mul_assoc, gSq_cast x y b act s (hp s)]
  · refine sum_congr rfl fun r _ => ?_
    rw [← gSq_cast x y b act r (hp r)]
    ring

end Cast

end JustRelax.Reference
