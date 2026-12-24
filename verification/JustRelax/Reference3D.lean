module

public import JustRelax.Averages
public import JustRelax.FreeSurfaceTerm3D
public import JustRelax.Gershgorin3D
public import JustRelax.Reference

@[expose] public section

/-!
Computable versions, over the rationals, of the 3D operator of the DYREL velocity solve and of what the
`Jacobi` preconditioner derives from it. `ExportOperators3D.lean` evaluates the definitions of this file
and writes the reference data of the Julia kernels. Each of these is tied to the real definition by a
theorem:

| Exported | Theorem | Real definition |
| --- | --- | --- |
| rows of `A V` | `rowX_cast`, `rowY_cast`, `rowZ_cast` | `Box3D.rowX`, `Box3D.rowY`, `Box3D.rowZ` |
| horizontal free-surface term | `advection_cast` | `Box3D.advection` |
| diagonal of the solver | `diagX_cast`, `diagY_cast`, `diagZ_cast` | `Box3D.diagX`, `Box3D.diagY`, `Box3D.diagZ` |
| row sums of the solver | `sumX_cast`, `sumY_cast`, `sumZ_cast` | `Gershgorin3D.rowSum` on `Box3D.grid` |

`advectionSum`, the row sum of the horizontal free-surface term, has no real counterpart;
`abs_advection_le` proves that it bounds the term.

`opCoeffs` builds the coefficients from viscosities, penalty, rock fractions and `ρg`, as the kernels do.
`opCoeffs_nonneg` shows that they satisfy the hypotheses of the eigenvalue bounds. That `opCoeffs` and the
masks `validC`, `validXY`, `validXZ` and `validYZ` follow the Julia kernels rests on the reference data
only.
-/
namespace JustRelax.Reference3D

open JustRelax.Grid JustRelax.Reference Finset

/-- Values on a 3D grid. -/
abbrev Values := ℕ → ℕ → ℕ → ℚ

/-- Rational `Box3D.Coeffs`. -/
structure Coeffs where
  e : Values
  g : Values
  hxy : Values
  hxz : Values
  hyz : Values
  f : Values

/-- Values over the reals. -/
abbrev real₃ (f : Values) : ℕ → ℕ → ℕ → ℝ := fun i j l => f i j l

/-- The same coefficients over the reals. -/
def Coeffs.real (a : Coeffs) : Box3D.Coeffs :=
  ⟨real₃ a.e, real₃ a.g, real₃ a.hxy, real₃ a.hxz, real₃ a.hyz, real₃ a.f⟩

/-- The same ghost ratios over the reals. -/
abbrev ratios (r : Fin 3 → Fin 3 → ℚ) : Fin 3 → Fin 3 → ℝ := fun c d => r c d

variable (x y z : ℕ → ℚ) (N M L : ℕ) (lo hi : Fin 3 → Fin 3 → ℚ) (a : Coeffs) (u v w : Values)

/-! ### The operator -/

/-- `Box3D.dvg`. -/
def dvg (i j l : ℕ) : ℚ :=
  dxi x (fun k => u k j l) i + dxi y (fun m => v i m l) j + dxi z (fun q => w i j q) l

/-- `Box3D.σ`. -/
def σ (s : ℚ) (i j l : ℕ) : ℚ :=
  2 * a.e i j l * (s - dvg x y z u v w i j l / 3) + a.g i j l * dvg x y z u v w i j l

/-- `Box3D.τxy`. -/
def τxy (k m l : ℕ) : ℚ := a.hxy k m l *
  (dt y M (lo 0 1) (hi 0 1) (fun j => u k j l) m + dt x N (lo 1 0) (hi 1 0) (fun i => v i m l) k)

/-- `Box3D.τxz`. -/
def τxz (k j q : ℕ) : ℚ := a.hxz k j q *
  (dt z L (lo 0 2) (hi 0 2) (fun l => u k j l) q + dt x N (lo 2 0) (hi 2 0) (fun i => w i j q) k)

/-- `Box3D.τyz`. -/
def τyz (i m q : ℕ) : ℚ := a.hyz i m q *
  (dt z L (lo 1 2) (hi 1 2) (fun l => v i m l) q + dt y M (lo 2 1) (hi 2 1) (fun j => w i j q) m)

/-- `Box3D.rowX`. -/
def rowX (k j l : ℕ) : ℚ :=
  -(dxa x (fun i => σ x y z a u v w (dxi x (fun k => u k j l) i) i j l) k +
    dxi y (fun m => τxy x y N M lo hi a u v (k + 1) m l) j +
    dxi z (fun q => τxz x z N L lo hi a u w (k + 1) j q) l)

/-- `Box3D.rowY`. -/
def rowY (i m l : ℕ) : ℚ :=
  -(dxa y (fun j => σ x y z a u v w (dxi y (fun m => v i m l) j) i j l) m +
    dxi x (fun k => τxy x y N M lo hi a u v k (m + 1) l) i +
    dxi z (fun q => τyz y z M L lo hi a v w i (m + 1) q) l)

/-- `Box3D.rowZ`. -/
def rowZ (i j q : ℕ) : ℚ :=
  -(dxa z (fun l => σ x y z a u v w (dxi z (fun q => w i j q) l) i j l) q +
    dxi x (fun k => τxz x z N L lo hi a u w k j (q + 1)) i +
    dxi y (fun m => τyz y z M L lo hi a v w i m (q + 1)) j) + a.f i j (q + 1) * w i j (q + 1)

/-- `Box3D.advection`. -/
def advection (θdt : ℚ) (ρ : Values) (i j q : ℕ) : ℚ :=
  let gx := fun k l => gradX x N (fun i l => ρ i j l) k l
  let gy := fun m l => gradX y M (fun j l => ρ i j l) m l
  θdt * ((u i j q * gx i q + u i j (q + 1) * gx i (q + 1) +
      u (i + 1) j q * gx (i + 1) q + u (i + 1) j (q + 1) * gx (i + 1) (q + 1) +
    (v i j q * gy j q + v i j (q + 1) * gy j (q + 1) +
      v i (j + 1) q * gy (j + 1) q + v i (j + 1) (q + 1) * gy (j + 1) (q + 1))) / 4)

/-! ### The diagonal and the row sums -/

/-- `Box3D.diagX`. -/
def diagX (k j l : ℕ) : ℚ :=
  (a.g k j l + 4 / 3 * a.e k j l) / (cdist x k * width x k) +
    (a.g (k + 1) j l + 4 / 3 * a.e (k + 1) j l) / (cdist x k * width x (k + 1)) +
    a.hxy (k + 1) j l / (width y j * velDist y M j) +
    a.hxy (k + 1) (j + 1) l / (width y j * velDist y M (j + 1)) +
    a.hxz (k + 1) j l / (width z l * velDist z L l) +
    a.hxz (k + 1) j (l + 1) / (width z l * velDist z L (l + 1))

/-- `Box3D.diagY`. -/
def diagY (i m l : ℕ) : ℚ :=
  a.hxy i (m + 1) l / (width x i * velDist x N i) +
    a.hxy (i + 1) (m + 1) l / (width x i * velDist x N (i + 1)) +
    (a.g i m l + 4 / 3 * a.e i m l) / (cdist y m * width y m) +
    (a.g i (m + 1) l + 4 / 3 * a.e i (m + 1) l) / (cdist y m * width y (m + 1)) +
    a.hyz i (m + 1) l / (width z l * velDist z L l) +
    a.hyz i (m + 1) (l + 1) / (width z l * velDist z L (l + 1))

/-- `Box3D.diagZ`. -/
def diagZ (i j q : ℕ) : ℚ :=
  a.hxz i j (q + 1) / (width x i * velDist x N i) +
    a.hxz (i + 1) j (q + 1) / (width x i * velDist x N (i + 1)) +
    a.hyz i j (q + 1) / (width y j * velDist y M j) +
    a.hyz i (j + 1) (q + 1) / (width y j * velDist y M (j + 1)) +
    (a.g i j q + 4 / 3 * a.e i j q) / (cdist z q * width z q) +
    (a.g i j (q + 1) + 4 / 3 * a.e i j (q + 1)) / (cdist z q * width z (q + 1)) + a.f i j (q + 1)

/-- `Gershgorin3D.mixed`. -/
def mixed (i j l : ℕ) : ℚ := a.g i j l - 2 / 3 * a.e i j l

/-- The four couplings of a row to another component: `p` and `q` are the mixed coefficients of the two
cells at the face, `s` and `t` the shear coefficients of the two edges, `A` the area. -/
def cross {K : Type*} [Field K] [Lattice K] (p q s t A : K) : K :=
  (|p + t| + |p + s| + |q + t| + |q + s|) / A

/-- Row sum `Cx` of `_Gershgorin_Stokes3D_SchurComplement!`. -/
def sumX (k j l : ℕ) : ℚ :=
  2 * diagX x y z M L a k j l +
    (cross (mixed a (k + 1) j l) (mixed a k j l) (a.hxy (k + 1) j l) (a.hxy (k + 1) (j + 1) l)
      (cdist x k * width y j) +
    cross (mixed a (k + 1) j l) (mixed a k j l) (a.hxz (k + 1) j l) (a.hxz (k + 1) j (l + 1))
      (cdist x k * width z l))

/-- Row sum `Cy`. -/
def sumY (i m l : ℕ) : ℚ :=
  2 * diagY x y z N L a i m l +
    (cross (mixed a i (m + 1) l) (mixed a i m l) (a.hxy i (m + 1) l) (a.hxy (i + 1) (m + 1) l)
      (cdist y m * width x i) +
    cross (mixed a i (m + 1) l) (mixed a i m l) (a.hyz i (m + 1) l) (a.hyz i (m + 1) (l + 1))
      (cdist y m * width z l))

/-- Row sum `Cz`, with the vertical free-surface term once, as in the solver. -/
def sumZ (i j q : ℕ) : ℚ :=
  2 * diagZ x y z N M a i j q - a.f i j (q + 1) +
    (cross (mixed a i j (q + 1)) (mixed a i j q) (a.hxz i j (q + 1)) (a.hxz (i + 1) j (q + 1))
      (cdist z q * width x i) +
    cross (mixed a i j (q + 1)) (mixed a i j q) (a.hyz i j (q + 1)) (a.hyz i (j + 1) (q + 1))
      (cdist z q * width y j))

/-- Row sum of the horizontal free-surface term: `fssa_row_sum`. -/
def advectionSum (θdt : ℚ) (ρ : Values) (i j q : ℕ) : ℚ :=
  let gx := fun k l => |gradX x N (fun i l => ρ i j l) k l|
  let gy := fun m l => |gradX y M (fun j l => ρ i j l) m l|
  |θdt| * ((gx i q + gx i (q + 1) + gx (i + 1) q + gx (i + 1) (q + 1) +
    (gy j q + gy j (q + 1) + gy (j + 1) q + gy (j + 1) (q + 1))) / 4)

/-- **`advectionSum` is a row sum**: it bounds the horizontal free-surface term of velocities of absolute
value at most `B`. -/
theorem abs_advection_le (θdt : ℚ) (ρ : Values) (i j q : ℕ) {B : ℚ} (hu : ∀ i j l, |u i j l| ≤ B)
    (hv : ∀ i j l, |v i j l| ≤ B) :
    |advection x y N M u v θdt ρ i j q| ≤ advectionSum x y N M θdt ρ i j q * B := by
  have t : ∀ {p : ℚ} (g : ℚ), |p| ≤ B → |p * g| ≤ |g| * B := fun g h => by
    rw [abs_mul, mul_comm]; exact mul_le_mul_of_nonneg_left h (abs_nonneg g)
  have four : ∀ {p₁ p₂ p₃ p₄ : ℚ} (g₁ g₂ g₃ g₄ : ℚ), |p₁| ≤ B → |p₂| ≤ B → |p₃| ≤ B → |p₄| ≤ B →
      |p₁ * g₁ + p₂ * g₂ + p₃ * g₃ + p₄ * g₄| ≤ (|g₁| + |g₂| + |g₃| + |g₄|) * B := by
    intro p₁ p₂ p₃ p₄ g₁ g₂ g₃ g₄ h₁ h₂ h₃ h₄
    have a₁ := abs_add_le (p₁ * g₁ + p₂ * g₂ + p₃ * g₃) (p₄ * g₄)
    have a₂ := abs_add_le (p₁ * g₁ + p₂ * g₂) (p₃ * g₃)
    have a₃ := abs_add_le (p₁ * g₁) (p₂ * g₂)
    linarith [t g₁ h₁, t g₂ h₂, t g₃ h₃, t g₄ h₄]
  simp only [advection, advectionSum]
  rw [abs_mul, mul_assoc]
  refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg θdt)
  rw [abs_div, abs_of_pos (by norm_num : (0 : ℚ) < 4), div_mul_eq_mul_div]
  refine div_le_div_of_nonneg_right ?_ (by norm_num)
  rw [add_mul]
  exact (abs_add_le _ _).trans (add_le_add
    (four _ _ _ _ (hu _ _ _) (hu _ _ _) (hu _ _ _) (hu _ _ _))
    (four _ _ _ _ (hv _ _ _) (hv _ _ _) (hv _ _ _) (hv _ _ _)))

section Cast

theorem dvg_cast (i j l : ℕ) :
    Box3D.dvg (real x) (real y) (real z) (real₃ u) (real₃ v) (real₃ w) i j l =
      (dvg x y z u v w i j l : ℚ) := by
  have h1 := dxi_cast x (fun k => u k j l) i
  have h2 := dxi_cast y (fun m => v i m l) j
  have h3 := dxi_cast z (fun q => w i j q) l
  simp only [Box3D.dvg, dvg]
  rw [h1, h2, h3]; push_cast; rfl

theorem σ_cast (s : ℚ) (i j l : ℕ) :
    Box3D.σ (real x) (real y) (real z) a.real (real₃ u) (real₃ v) (real₃ w) s i j l =
      (σ x y z a u v w s i j l : ℚ) := by
  simp only [Box3D.σ, σ, dvg_cast, Coeffs.real]; push_cast; rfl

theorem τxy_cast (k m l : ℕ) :
    Box3D.τxy (real x) (real y) N M (ratios lo) (ratios hi) a.real (real₃ u) (real₃ v) k m l =
      (τxy x y N M lo hi a u v k m l : ℚ) := by
  have h1 := dt_cast y M (lo 0 1) (hi 0 1) (fun j => u k j l) m
  have h2 := dt_cast x N (lo 1 0) (hi 1 0) (fun i => v i m l) k
  simp only [Box3D.τxy, τxy, Coeffs.real]
  rw [h1, h2]; push_cast; rfl

theorem τxz_cast (k j q : ℕ) :
    Box3D.τxz (real x) (real z) N L (ratios lo) (ratios hi) a.real (real₃ u) (real₃ w) k j q =
      (τxz x z N L lo hi a u w k j q : ℚ) := by
  have h1 := dt_cast z L (lo 0 2) (hi 0 2) (fun l => u k j l) q
  have h2 := dt_cast x N (lo 2 0) (hi 2 0) (fun i => w i j q) k
  simp only [Box3D.τxz, τxz, Coeffs.real]
  rw [h1, h2]; push_cast; rfl

theorem τyz_cast (i m q : ℕ) :
    Box3D.τyz (real y) (real z) M L (ratios lo) (ratios hi) a.real (real₃ v) (real₃ w) i m q =
      (τyz y z M L lo hi a v w i m q : ℚ) := by
  have h1 := dt_cast z L (lo 1 2) (hi 1 2) (fun l => v i m l) q
  have h2 := dt_cast y M (lo 2 1) (hi 2 1) (fun j => w i j q) m
  simp only [Box3D.τyz, τyz, Coeffs.real]
  rw [h1, h2]; push_cast; rfl

theorem rowX_cast (k j l : ℕ) :
    Box3D.rowX (real x) (real y) (real z) N M L (ratios lo) (ratios hi) a.real (real₃ u) (real₃ v)
      (real₃ w) k j l = (rowX x y z N M L lo hi a u v w k j l : ℚ) := by
  have h : ∀ i, dxi (real x) (fun k => real₃ u k j l) i = (dxi x (fun k => u k j l) i : ℚ) :=
    dxi_cast x fun k => u k j l
  simp only [Box3D.rowX, rowX, h, σ_cast, τxy_cast, τxz_cast]
  rw [dxa_cast x fun i => σ x y z a u v w (dxi x (fun k => u k j l) i) i j l,
    dxi_cast y fun m => τxy x y N M lo hi a u v (k + 1) m l,
    dxi_cast z fun q => τxz x z N L lo hi a u w (k + 1) j q]
  push_cast; rfl

theorem rowY_cast (i m l : ℕ) :
    Box3D.rowY (real x) (real y) (real z) N M L (ratios lo) (ratios hi) a.real (real₃ u) (real₃ v)
      (real₃ w) i m l = (rowY x y z N M L lo hi a u v w i m l : ℚ) := by
  have h : ∀ j, dxi (real y) (fun m => real₃ v i m l) j = (dxi y (fun m => v i m l) j : ℚ) :=
    dxi_cast y fun m => v i m l
  simp only [Box3D.rowY, rowY, h, σ_cast, τxy_cast, τyz_cast]
  rw [dxa_cast y fun j => σ x y z a u v w (dxi y (fun m => v i m l) j) i j l,
    dxi_cast x fun k => τxy x y N M lo hi a u v k (m + 1) l,
    dxi_cast z fun q => τyz y z M L lo hi a v w i (m + 1) q]
  push_cast; rfl

theorem rowZ_cast (i j q : ℕ) :
    Box3D.rowZ (real x) (real y) (real z) N M L (ratios lo) (ratios hi) a.real (real₃ u) (real₃ v)
      (real₃ w) i j q = (rowZ x y z N M L lo hi a u v w i j q : ℚ) := by
  have h : ∀ l, dxi (real z) (fun q => real₃ w i j q) l = (dxi z (fun q => w i j q) l : ℚ) :=
    dxi_cast z fun q => w i j q
  simp only [Box3D.rowZ, rowZ, h, σ_cast, τxz_cast, τyz_cast]
  rw [dxa_cast z fun l => σ x y z a u v w (dxi z (fun q => w i j q) l) i j l,
    dxi_cast x fun k => τxz x z N L lo hi a u w k j (q + 1),
    dxi_cast y fun m => τyz y z M L lo hi a v w i m (q + 1)]
  simp only [Coeffs.real]; push_cast; rfl

theorem advection_cast (θdt : ℚ) (ρ : Values) (i j q : ℕ) :
    Box3D.advection (real x) (real y) N M θdt (real₃ ρ) (real₃ u) (real₃ v) i j q =
      (advection x y N M u v θdt ρ i j q : ℚ) := by
  have h1 : ∀ k l, Operator.gradX (real x) N (fun i l => real₃ ρ i j l) k l =
      (gradX x N (fun i l => ρ i j l) k l : ℚ) := gradX_cast x N fun i l => ρ i j l
  have h2 : ∀ m l, Operator.gradX (real y) M (fun j l => real₃ ρ i j l) m l =
      (gradX y M (fun j l => ρ i j l) m l : ℚ) := gradX_cast y M fun j l => ρ i j l
  simp only [Box3D.advection, advection, h1, h2]; push_cast; rfl

theorem diagX_cast (k j l : ℕ) :
    Box3D.diagX (real x) (real y) (real z) M L a.real k j l = (diagX x y z M L a k j l : ℚ) := by
  simp only [Box3D.diagX, diagX, velDist_cast, width_cast, cdist_cast, Coeffs.real]; push_cast; rfl

theorem diagY_cast (i m l : ℕ) :
    Box3D.diagY (real x) (real y) (real z) N L a.real i m l = (diagY x y z N L a i m l : ℚ) := by
  simp only [Box3D.diagY, diagY, velDist_cast, width_cast, cdist_cast, Coeffs.real]; push_cast; rfl

theorem diagZ_cast (i j q : ℕ) :
    Box3D.diagZ (real x) (real y) (real z) N M a.real i j q = (diagZ x y z N M a i j q : ℚ) := by
  simp only [Box3D.diagZ, diagZ, velDist_cast, width_cast, cdist_cast, Coeffs.real]; push_cast; rfl

theorem cross_cast (p q s t A : ℚ) :
    cross (p : ℝ) q s t A = (cross p q s t A : ℚ) := by
  simp only [cross]; push_cast; rfl

variable {x y z N M L}
variable (hx : StrictNodes (real x) (N + 1)) (hy : StrictNodes (real y) (M + 1))
  (hz : StrictNodes (real z) (L + 1))

/-- **The row sum of a `Vx` row** is that of `Gershgorin3D.row_le` on the grid of the box. -/
theorem sumX_cast {k j l : ℕ} (hk : k < N) (hj : j < M + 1) (hl : l < L + 1) :
    Gershgorin3D.rowSum (Box3D.grid hx hy hz) (Box3D.coeffs N M L a.real) 0
      (⟨k + 1, by omega⟩, ⟨j, by omega⟩, ⟨l, by omega⟩) = (sumX x y z M L a k j l : ℚ) := by
  have d : (Box3D.grid hx hy hz).dist 0 (⟨k + 1, by omega⟩, ⟨j, by omega⟩, ⟨l, by omega⟩) =
    cdist (real x) k := Box3D.velDist_succ hk
  rw [Gershgorin3D.rowSum, (Box3D.rowX_eq (lo := fun _ _ => 0) (hi := fun _ _ => 0) a.real
      (fun _ _ _ => 0) (fun _ _ _ => 0) (fun _ _ _ => 0) hx hy hz hk hj hl).2, diagX_cast,
    Box3D.erase0, d, Box3D.b0 hx hy hz (by omega), Box3D.s1 hx hy hz hj, Box3D.s2 hx hy hz hl,
    Box3D.w1 hx hy hz hj, Box3D.w2 hx hy hz hl, width_cast, width_cast, cdist_cast]
  simp only [sumX, cross, mixed]
  push_cast
  simp only [Gershgorin3D.mixed, Box3D.coeffs, Coeffs.real, real₃]
  simp

/-- The row sum of a `Vy` row. -/
theorem sumY_cast {i m l : ℕ} (hi : i < N + 1) (hm : m < M) (hl : l < L + 1) :
    Gershgorin3D.rowSum (Box3D.grid hx hy hz) (Box3D.coeffs N M L a.real) 1
      (⟨i, by omega⟩, ⟨m + 1, by omega⟩, ⟨l, by omega⟩) = (sumY x y z N L a i m l : ℚ) := by
  have d : (Box3D.grid hx hy hz).dist 1 (⟨i, by omega⟩, ⟨m + 1, by omega⟩, ⟨l, by omega⟩) =
    cdist (real y) m := Box3D.velDist_succ hm
  rw [Gershgorin3D.rowSum, (Box3D.rowY_eq (lo := fun _ _ => 0) (hi := fun _ _ => 0) a.real
      (fun _ _ _ => 0) (fun _ _ _ => 0) (fun _ _ _ => 0) hx hy hz hi hm hl).2, diagY_cast,
    Box3D.erase1, d, Box3D.b1 hx hy hz (by omega), Box3D.s0 hx hy hz hi, Box3D.s2 hx hy hz hl,
    Box3D.w0 hx hy hz hi, Box3D.w2 hx hy hz hl, width_cast, width_cast, cdist_cast]
  simp only [sumY, cross, mixed]
  push_cast
  simp only [Gershgorin3D.mixed, Box3D.coeffs, Coeffs.real, real₃]
  simp

/-- The row sum of a `Vz` row. -/
theorem sumZ_cast {i j q : ℕ} (hi : i < N + 1) (hj : j < M + 1) (hq : q < L) :
    Gershgorin3D.rowSum (Box3D.grid hx hy hz) (Box3D.coeffs N M L a.real) 2
      (⟨i, by omega⟩, ⟨j, by omega⟩, ⟨q + 1, by omega⟩) = (sumZ x y z N M a i j q : ℚ) := by
  have d : (Box3D.grid hx hy hz).dist 2 (⟨i, by omega⟩, ⟨j, by omega⟩, ⟨q + 1, by omega⟩) =
    cdist (real z) q := Box3D.velDist_succ hq
  rw [Gershgorin3D.rowSum, (Box3D.rowZ_eq (lo := fun _ _ => 0) (hi := fun _ _ => 0) a.real
      (fun _ _ _ => 0) (fun _ _ _ => 0) (fun _ _ _ => 0) hx hy hz hi hj hq).2, diagZ_cast,
    Box3D.erase2, d, Box3D.b2 hx hy hz (by omega), Box3D.s0 hx hy hz hi, Box3D.s1 hx hy hz hj,
    Box3D.w0 hx hy hz hi, Box3D.w1 hx hy hz hj, width_cast, width_cast, cdist_cast]
  simp only [sumZ, cross, mixed]
  push_cast
  simp only [Gershgorin3D.mixed, Box3D.coeffs, Coeffs.real, real₃]
  simp

end Cast

/-! ### Coefficients of the kernels -/

/-- Rock fractions of a `RockRatio`: cells, vertices, faces and edges. -/
structure Rock where
  c : Values
  v : Values
  fx : Values
  fy : Values
  fz : Values
  yz : Values
  xz : Values
  xy : Values

/-- Every fraction is nonnegative. -/
def Rock.Nonneg (ϕ : Rock) : Prop :=
  ∀ i j l, 0 ≤ ϕ.c i j l ∧ 0 ≤ ϕ.xy i j l ∧ 0 ≤ ϕ.xz i j l ∧ 0 ≤ ϕ.yz i j l

/-- `isvalid_c`. -/
def Rock.validC (ϕ : Rock) (i j l : ℕ) : Bool :=
  0 < ϕ.c i j l && 0 < ϕ.fx i j l && 0 < ϕ.fx (i + 1) j l && 0 < ϕ.fy i j l && 0 < ϕ.fy i (j + 1) l &&
    0 < ϕ.fz i j l && 0 < ϕ.fz i j (l + 1)

/-- `isvalid_xy`. -/
def Rock.validXY (ϕ : Rock) (N M i j l : ℕ) : Bool :=
  0 < ϕ.v i j l && 0 < ϕ.v i j (l + 1) && 0 < ϕ.fx i (j - 1) l && 0 < ϕ.fx i (min j M) l &&
    0 < ϕ.fy (i - 1) j l && 0 < ϕ.fy (min i N) j l

/-- `isvalid_xz`. -/
def Rock.validXZ (ϕ : Rock) (N L i j l : ℕ) : Bool :=
  0 < ϕ.v i j l && 0 < ϕ.v i (j + 1) l && 0 < ϕ.fx i j (l - 1) && 0 < ϕ.fx i j (min l L) &&
    0 < ϕ.fz (i - 1) j l && 0 < ϕ.fz (min i N) j l

/-- `isvalid_yz`. -/
def Rock.validYZ (ϕ : Rock) (M L i j l : ℕ) : Bool :=
  0 < ϕ.v i j l && 0 < ϕ.v (i + 1) j l && 0 < ϕ.fy i j (l - 1) && 0 < ϕ.fy i j (min l L) &&
    0 < ϕ.fz i (j - 1) l && 0 < ϕ.fz i (min j M) l

/-- Material fields: viscosity `η` and penalty `γ_eff` at cells, `inv(G dt)`, `ρg` at cells, and `θΔt`
of the free-surface stabilization. -/
structure Material where
  η : Values
  γ : Values
  invGdt : ℚ
  ρg : Values
  θdt : ℚ

/-- Viscosity at an edge between the cells `i - 1`, `i` and `j - 1`, `j`, whose indices are clamped to
the grid: `harm_clamped_*`. -/
def edgeViscosity (η : ℕ → ℕ → ℚ) (N M i j : ℕ) : ℚ :=
  Averages.harm (univ : Finset (Fin 4))
    ![η (i - 1) (j - 1), η (min i N) (j - 1), η (i - 1) (min j M), η (min i N) (min j M)]

/-- `ϕ ρg` of `_fssa_ρg`. -/
def rockLoad (ϕ : Rock) (m : Material) : Values := fun i j l => m.ρg i j l * ϕ.c i j l

/-- `-θΔt min(∂z(ρg), 0)` at the z-face `q`: `fssa_normal_gradient`. The face takes the density of the
second cell above it if the next face up is not an unknown (`_fssa_above`). -/
def fsCoeff (z : ℕ → ℚ) (L : ℕ) (ϕ : Rock) (m : Material) (i j : ℕ) : ℕ → ℚ
  | 0 => 0
  | q + 1 =>
    let above := if q + 2 < L + 1 ∧ ϕ.fz i j (q + 2) = 0 then q + 2 else q + 1
    m.θdt * -min ((rockLoad ϕ m i j above - rockLoad ϕ m i j q) * (cdist z q)⁻¹) 0

/-- Coefficients of the operator, the diagonal and the row sums: `variational3D.jl` with the
`_weighted_*` helpers of the diagonal, and `velocity_kernels.jl` with `Gershgorin.jl` for `ϕ = 1`. -/
def opCoeffs (z : ℕ → ℚ) (N M L : ℕ) (ϕ : Rock) (m : Material) : Coeffs where
  e i j l := if ϕ.validC i j l then ϕ.c i j l * TrialStress.ηve (m.η i j l) m.invGdt else 0
  g i j l := if ϕ.validC i j l then ϕ.c i j l ^ 2 * m.γ i j l else 0
  hxy i j l := if ϕ.validXY N M i j l then
    ϕ.xy i j l * TrialStress.ηve (edgeViscosity (fun i j => m.η i j l) N M i j) m.invGdt else 0
  hxz i j l := if ϕ.validXZ N L i j l then
    ϕ.xz i j l * TrialStress.ηve (edgeViscosity (fun i l => m.η i j l) N L i l) m.invGdt else 0
  hyz i j l := if ϕ.validYZ M L i j l then
    ϕ.yz i j l * TrialStress.ηve (edgeViscosity (fun j l => m.η i j l) M L j l) m.invGdt else 0
  f := fsCoeff z L ϕ m

/-- Nonnegative material fields. -/
structure Material.Nonneg (m : Material) : Prop where
  η : ∀ i j l, 0 ≤ m.η i j l
  γ : ∀ i j l, 0 ≤ m.γ i j l
  invGdt : 0 ≤ m.invGdt
  θdt : 0 ≤ m.θdt

theorem edgeViscosity_nonneg {η : ℕ → ℕ → ℚ} (h : ∀ i j, 0 ≤ η i j) (i j : ℕ) :
    0 ≤ edgeViscosity η N M i j := by
  refine div_nonneg (Nat.cast_nonneg _) (sum_nonneg fun k _ => inv_nonneg.mpr ?_)
  fin_cases k <;> exact h _ _

/-- The coefficients are nonnegative: the hypothesis `Box3D.Coeffs.Nonneg` of the bounds. -/
theorem opCoeffs_nonneg {ϕ : Rock} {m : Material} (hm : m.Nonneg) (hϕ : ϕ.Nonneg) :
    (opCoeffs z N M L ϕ m).real.Nonneg := by
  have he : ∀ {c η : ℚ} (b : Bool), 0 ≤ c → 0 ≤ η →
      (0 : ℝ) ≤ ((if b then c * TrialStress.ηve η m.invGdt else 0 : ℚ) : ℝ) := by
    intro c η b hc hη
    have := mul_nonneg hc (ηve_nonneg hη hm.invGdt)
    split_ifs
    · exact_mod_cast this
    · simp
  constructor
  · exact fun i j l => he _ (hϕ i j l).1 (hm.η i j l)
  · intro i j l
    have := mul_nonneg (sq_nonneg (ϕ.c i j l)) (hm.γ i j l)
    simp only [Coeffs.real, opCoeffs, real₃]
    split_ifs
    · exact_mod_cast this
    · simp
  · exact fun i j l => he _ (hϕ i j l).2.1 (edgeViscosity_nonneg _ _ (fun _ _ => hm.η _ _ _) _ _)
  · exact fun i j l => he _ (hϕ i j l).2.2.1 (edgeViscosity_nonneg _ _ (fun _ _ => hm.η _ _ _) _ _)
  · exact fun i j l => he _ (hϕ i j l).2.2.2 (edgeViscosity_nonneg _ _ (fun _ _ => hm.η _ _ _) _ _)
  · intro i j l
    have : 0 ≤ fsCoeff z L ϕ m i j l := by
      cases l with
      | zero => exact le_rfl
      | succ l =>
        simp only [fsCoeff]
        exact mul_nonneg hm.θdt (neg_nonneg.mpr (min_le_right _ _))
    simp only [Coeffs.real, opCoeffs, real₃]
    exact_mod_cast this

end JustRelax.Reference3D
