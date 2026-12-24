module

public import JustRelax.FSAIPivot
public import Mathlib.Algebra.Order.Chebyshev
public import Mathlib.Analysis.Complex.Norm

@[expose] public section

/-!
The horizontal free-surface term `θΔt Vx ∂x(ρg)` as a perturbation of the 2D momentum operator.

`E` is the matrix of `Operator.advection`. It couples `Vy` rows to `Vx` columns only, so `S (A - E)` is
not symmetric and its eigenvalues `p + i q` can be complex. `A` contains the vertical term.

* `eigenvalue_shift`, `fsai_eigenvalue_shift`: the eigenvalues move by at most `ε = √(R K) / 2` for
  Jacobi and `χ ε` for FSAI, with `R` and `K` the row and column sums of `E` over `D`.
* `eigenvalue_sector`, `fsai_eigenvalue_sector`: a bound of `θΔt` that does not depend on the resolution
  keeps the real part positive and the eigenvalues in a sector around the real axis.
* `critical_example`: an eigenvalue 0 where that bound is violated.
* `ellipse_stable`, `sector_step_stable`: the damped iteration also needs a small imaginary part.

`eigenvalue_sector` needs a positive viscosity in every cell and at every interior vertex, so it does not
cover eliminated cells. The shift bounds do.
-/
namespace JustRelax.FSSAShift

open JustRelax.Grid JustRelax.Operator Finset

variable (x y : ℕ → ℝ) (N M : ℕ) (θdt : ℝ) (ρ : ℕ → ℕ → ℝ)

/-! ### The term as a bilinear form -/

/-- `⟨v, S E u⟩`. -/
noncomputable def advForm (v u : ℕ → ℕ → ℝ) : ℝ :=
  ∑ i ∈ range (N + 1), ∑ l ∈ range M,
    width x i * cdist y l * (v i (l + 1) * advection x N θdt ρ u i l)

/-- `fssa_row_sum`: the absolute row sum of `E` in the `Vy` row at cell `i` and node `l + 1`. -/
noncomputable def rowSum (i l : ℕ) : ℝ :=
  θdt * ((|gradX x N ρ i l| + |gradX x N ρ i (l + 1)| + |gradX x N ρ (i + 1) l| +
    |gradX x N ρ (i + 1) (l + 1)|) / 4)

/-- Center distance at the interior node `l`, zero at the walls. -/
noncomputable def faceDist (y : ℕ → ℝ) (M : ℕ) : ℕ → ℝ
  | 0 => 0
  | l + 1 => if l = M then 0 else cdist y l

/-- Column sum of `S |E|` over the control volume, in the `Vx` column at node `k + 1` and cell `j`. On a
uniform grid it is `θΔt |∂x(ρg)|`, and half of it in the cell rows at the walls. -/
noncomputable def colSum (k j : ℕ) : ℝ :=
  θdt * |gradX x N ρ (k + 1) j| * ((faceDist y M (j + 1) + faceDist y M j) / (2 * width y j))

/-- `Σ S D u²` over the `Vx` nodes. -/
noncomputable def normX (b : Coeffs) (u : ℕ → ℕ → ℝ) : ℝ :=
  ∑ j ∈ range (M + 1), ∑ k ∈ range N, cdist x k * width y j * (diagX x y M b k j * u (k + 1) j ^ 2)

/-- `Σ S D v²` over the `Vy` nodes. -/
noncomputable def normY (b : Coeffs) (v : ℕ → ℕ → ℝ) : ℝ :=
  ∑ i ∈ range (N + 1), ∑ l ∈ range M,
    width x i * cdist y l * (diagY x y N b i l * v i (l + 1) ^ 2)

variable {x y N M θdt ρ}

theorem gradX_east (ρ : ℕ → ℕ → ℝ) (j : ℕ) : gradX x N ρ (N + 1) j = 0 := by simp [gradX]

/-- Sum over the two cells next to each x-node. -/
theorem sum_width (G : ℕ → ℝ) (h0 : G 0 = 0) (h1 : G (N + 1) = 0) :
    ∑ i ∈ range (N + 1), width x i * (G i + G (i + 1)) =
      ∑ k ∈ range N, 2 * cdist x k * G (k + 1) := by
  have := sum_normal_diag (fun i => width x i) G h0 h1
  simp only [add_comm (G _) (G (_ + 1))]
  rw [← this]
  refine sum_congr rfl fun k _ => ?_
  rw [cdist_eq]; unfold width; ring

/-- Sum over the two y-nodes next to each cell row. -/
theorem sum_cdist (F : ℕ → ℝ) :
    ∑ l ∈ range M, cdist y l * (F l + F (l + 1)) =
      ∑ j ∈ range (M + 1), (faceDist y M (j + 1) + faceDist y M j) * F j := by
  rw [sum_transverse_diag (faceDist y M) F]
  simp only [faceDist, ite_true, zero_mul, add_zero]
  refine sum_congr rfl fun l hl => ?_
  have : l ≠ M := (mem_range.mp hl).ne
  simp only [this, ite_false]; ring

/-- **Schur test.** If `R` bounds the row sums and `K` the column sums of `E` relative to `D` on the
unknowns, then `⟨v, S E u⟩² ≤ R K ⟨v, S D v⟩ ⟨u, S D u⟩`. -/
theorem advForm_sq_le (hx : StrictNodes x (N + 1)) (hy : StrictNodes y (M + 1)) (hθ : 0 ≤ θdt)
    {b : Coeffs} {R K : ℝ} {u v : ℕ → ℕ → ℝ}
    (hR : ∀ i < N + 1, ∀ l < M, v i (l + 1) = 0 ∨ rowSum x N θdt ρ i l ≤ R * diagY x y N b i l)
    (hK : ∀ k < N, ∀ j < M + 1, u (k + 1) j = 0 ∨
      colSum x y N M θdt ρ k j ≤ K * diagX x y M b k j) :
    advForm x y N M θdt ρ v u ^ 2 ≤ (R * normY x y N M b v) * (K * normX x y N M b u) := by
  have px : ∀ {i}, i ∈ range (N + 1) → 0 < width x i := fun h => width_pos hx (mem_range.mp h)
  have py : ∀ {j}, j ∈ range (M + 1) → 0 < width y j := fun h => width_pos hy (mem_range.mp h)
  have cx : ∀ {k}, k ∈ range N → 0 < cdist x k := fun h =>
    cdist_pos hx (by have := mem_range.mp h; omega)
  have cy : ∀ {k}, k ∈ range M → 0 < cdist y k := fun h =>
    cdist_pos hy (by have := mem_range.mp h; omega)
  set g := gradX x N ρ with hg
  -- the two weighted sums of the Cauchy-Schwarz inequality
  set P := ∑ i ∈ range (N + 1), ∑ l ∈ range M,
    width x i * cdist y l * (rowSum x N θdt ρ i l * v i (l + 1) ^ 2) with hP
  set W := fun i l => θdt * ((|g i l| * u i l ^ 2 + |g i (l + 1)| * u i (l + 1) ^ 2 +
    |g (i + 1) l| * u (i + 1) l ^ 2 + |g (i + 1) (l + 1)| * u (i + 1) (l + 1) ^ 2) / 4) with hW
  have W0 : ∀ i l, 0 ≤ W i l := fun i l => by rw [hW]; positivity
  have R0 : ∀ i l, 0 ≤ rowSum x N θdt ρ i l := fun i l => by unfold rowSum; positivity
  have adv : ∀ i l, advection x N θdt ρ u i l ^ 2 ≤ rowSum x N θdt ρ i l * W i l := by
    intro i l
    have key : ∀ a b c d p q r s : ℝ, (p * a + q * b + r * c + s * d) ^ 2 ≤
        (|a| + |b| + |c| + |d|) * (|a| * p ^ 2 + |b| * q ^ 2 + |c| * r ^ 2 + |d| * s ^ 2) := by
      intro a b c d p q r s
      have := sum_sq_le_sum_mul_sum_of_sq_le_mul (univ : Finset (Fin 4))
        (r := ![|p| * |a|, |q| * |b|, |r| * |c|, |s| * |d|]) (f := ![|a|, |b|, |c|, |d|])
        (g := ![|a| * p ^ 2, |b| * q ^ 2, |c| * r ^ 2, |d| * s ^ 2])
        (by intro i _; fin_cases i <;> simp)
        (by intro i _; fin_cases i <;> simp <;> positivity)
        (by intro i _; fin_cases i <;> simp only [Fin.zero_eta, Fin.mk_one, Fin.reduceFinMk, Matrix.cons_val, Matrix.cons_val_zero,
            Matrix.cons_val_one, mul_pow, sq_abs] <;> rw [← mul_assoc, abs_mul_abs_self] <;>
            exact le_of_eq (by ring))
      simp only [Fin.sum_univ_four, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val] at this
      refine le_trans ?_ this
      refine sq_le_sq' ?_ ?_ <;>
        [have t := neg_abs_le (p * a + q * b + r * c + s * d);
         have t := le_abs_self (p * a + q * b + r * c + s * d)] <;>
        have h1 := abs_add_le (p * a + q * b + r * c) (s * d) <;>
        have h2 := abs_add_le (p * a + q * b) (r * c) <;>
        have h3 := abs_add_le (p * a) (q * b) <;>
        rw [abs_mul] at h1 h2 h3 <;> rw [abs_mul] at h3 <;> linarith
    have := key (g i l) (g i (l + 1)) (g (i + 1) l) (g (i + 1) (l + 1)) (u i l) (u i (l + 1))
      (u (i + 1) l) (u (i + 1) (l + 1))
    unfold advection rowSum
    rw [hW]
    have h2 : 0 ≤ θdt ^ 2 / 16 := by positivity
    calc _ = θdt ^ 2 / 16 * (u i l * g i l + u i (l + 1) * g i (l + 1) +
          u (i + 1) l * g (i + 1) l + u (i + 1) (l + 1) * g (i + 1) (l + 1)) ^ 2 := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left this h2
      _ = _ := by ring
  have cs : advForm x y N M θdt ρ v u ^ 2 ≤
      P * ∑ i ∈ range (N + 1), ∑ l ∈ range M, width x i * cdist y l * W i l := by
    rw [hP, advForm, ← sum_product', ← sum_product', ← sum_product']
    refine sum_sq_le_sum_mul_sum_of_sq_le_mul _ (fun p hp => ?_) (fun p hp => ?_) fun p hp => ?_
    all_goals
      obtain ⟨h1, h2⟩ := mem_product.mp hp
      have h3 := px h1; have h4 := cy h2
    · have := R0 p.1 p.2; positivity
    · have := W0 p.1 p.2; positivity
    · have := mul_le_mul_of_nonneg_left (adv p.1 p.2)
        (by positivity : 0 ≤ (width x p.1 * cdist y p.2) ^ 2 * v p.1 (p.2 + 1) ^ 2)
      calc _ = (width x p.1 * cdist y p.2) ^ 2 * v p.1 (p.2 + 1) ^ 2 *
            advection x N θdt ρ u p.1 p.2 ^ 2 := by ring
        _ ≤ _ := this
        _ = _ := by ring
  have hP' : P ≤ R * normY x y N M b v := by
    rw [hP, normY, mul_sum]
    refine sum_le_sum fun i hi => ?_
    rw [mul_sum]
    refine sum_le_sum fun l hl => ?_
    rcases hR i (mem_range.mp hi) l (mem_range.mp hl) with h | h
    · rw [h]; simp
    · have h3 := px hi; have h4 := cy hl
      calc _ ≤ width x i * cdist y l * (R * diagY x y N b i l * v i (l + 1) ^ 2) := by gcongr
        _ = _ := by ring
  have hQ : ∑ i ∈ range (N + 1), ∑ l ∈ range M, width x i * cdist y l * W i l ≤
      K * normX x y N M b u := by
    set G := fun k j => |g k j| * u k j ^ 2 with hG
    have e1 : ∑ i ∈ range (N + 1), ∑ l ∈ range M, width x i * cdist y l * W i l =
        ∑ j ∈ range (M + 1), ∑ k ∈ range N,
          θdt / 2 * cdist x k * (faceDist y M (j + 1) + faceDist y M j) * G (k + 1) j := by
      have a1 : ∀ i ∈ range (N + 1), ∑ l ∈ range M, width x i * cdist y l * W i l =
          ∑ j ∈ range (M + 1), θdt / 4 * (faceDist y M (j + 1) + faceDist y M j) *
            (width x i * (G i j + G (i + 1) j)) := by
        intro i _
        have := sum_cdist (y := y) (M := M) fun j => θdt / 4 * width x i * (G i j + G (i + 1) j)
        calc _ = ∑ l ∈ range M, cdist y l * (θdt / 4 * width x i * (G i l + G (i + 1) l) +
              θdt / 4 * width x i * (G i (l + 1) + G (i + 1) (l + 1))) :=
              sum_congr rfl fun l _ => by simp only [hW, hG]; ring
          _ = _ := this
          _ = _ := sum_congr rfl fun j _ => by ring
      rw [sum_congr rfl a1, sum_comm]
      refine sum_congr rfl fun j _ => ?_
      rw [← mul_sum, sum_width (fun i => G i j) (by simp [hG, hg, gradX])
        (by simp [hG, hg, gradX_east]), mul_sum]
      exact sum_congr rfl fun k _ => by ring
    rw [e1, normX, mul_sum]
    refine sum_le_sum fun j hj => ?_
    rw [mul_sum]
    refine sum_le_sum fun k hk => ?_
    have h3 := cx hk; have h4 := py hj
    rcases hK k (mem_range.mp hk) j (mem_range.mp hj) with h | h
    · simp [hG, h]
    · have h5 := mul_le_mul_of_nonneg_left h
        (by positivity : 0 ≤ cdist x k * width y j * u (k + 1) j ^ 2)
      calc _ = cdist x k * width y j * u (k + 1) j ^ 2 * colSum x y N M θdt ρ k j := by
            unfold colSum; simp only [hG, hg]; field_simp
        _ ≤ _ := h5
        _ = _ := by ring
  have hP0 : 0 ≤ P := by
    rw [hP]
    refine sum_nonneg fun i hi => sum_nonneg fun l hl => ?_
    have h3 := px hi; have h4 := cy hl; have := R0 i l
    positivity
  have hQ0 : 0 ≤ ∑ i ∈ range (N + 1), ∑ l ∈ range M, width x i * cdist y l * W i l :=
    sum_nonneg fun i hi => sum_nonneg fun l hl => by
      have h3 := px hi; have h4 := cy hl; have := W0 i l
      positivity
  exact cs.trans (mul_le_mul hP' hQ hQ0 (hP0.trans hP'))

/-- From the Schur test: `|⟨v, S E u⟩| ≤ √(R K) / 2 (⟨v, S D v⟩ + ⟨u, S D u⟩)`. -/
theorem abs_le_of_sq_le {t R K A B : ℝ} (hRK : 0 ≤ R * K) (hA : 0 ≤ A) (hB : 0 ≤ B)
    (h : t ^ 2 ≤ (R * A) * (K * B)) : |t| ≤ √(R * K) / 2 * (A + B) := by
  refine abs_le_of_sq_le_sq ?_ (by positivity)
  have e := Real.sq_sqrt hRK
  calc t ^ 2 ≤ R * K * (A * B) := by linarith
    _ ≤ R * K * ((A + B) ^ 2 / 4) :=
      mul_le_mul_of_nonneg_left (by nlinarith [sq_nonneg (A - B)]) hRK
    _ = _ := by rw [mul_pow, div_pow, e]; ring

/-! ### Gradients bounded by the form -/

/-- `Σ S (∂x u)² ` over cells. -/
noncomputable def gradUx (x y : ℕ → ℝ) (N M : ℕ) (u : ℕ → ℕ → ℝ) : ℝ :=
  ∑ i ∈ range (N + 1), ∑ j ∈ range (M + 1), width x i * width y j * ux x u i j ^ 2

/-- `Σ S (∂y v)²` over cells. -/
noncomputable def gradVy (x y : ℕ → ℝ) (N M : ℕ) (v : ℕ → ℕ → ℝ) : ℝ :=
  ∑ i ∈ range (N + 1), ∑ j ∈ range (M + 1), width x i * width y j * vy y v i j ^ 2

/-- `Σ S (∂x v)²` over interior vertices. -/
noncomputable def gradVx (x y : ℕ → ℝ) (N M : ℕ) (v : ℕ → ℕ → ℝ) : ℝ :=
  ∑ k ∈ range N, ∑ l ∈ range M,
    cdist x k * cdist y l * ((v (k + 1) (l + 1) - v k (l + 1)) / cdist x k) ^ 2

/-- `Σ ∂y u ∂x v` over vertices is `Σ ∂x u ∂y v` over cells: the discrete identity behind Korn's
inequality on a box. -/
theorem cross_sum {u v : ℕ → ℕ → ℝ} (hc : Closed N M u v) :
    ∑ i ∈ range (N + 1), ∑ j ∈ range (M + 1), (u (i + 1) j - u i j) * (v i (j + 1) - v i j) =
      ∑ k ∈ range N, ∑ l ∈ range M,
        (u (k + 1) (l + 1) - u (k + 1) l) * (v (k + 1) (l + 1) - v k (l + 1)) := by
  rw [sum_comm]
  have h1 : ∀ j ∈ range (M + 1),
      ∑ i ∈ range (N + 1), (u (i + 1) j - u i j) * (v i (j + 1) - v i j) =
        ∑ k ∈ range N, u (k + 1) j *
          -((v (k + 1) (j + 1) - v k (j + 1)) - (v (k + 1) j - v k j)) := by
    intro j _
    have := sum_normal (N := N) (fun k => u k j) (fun i => v i (j + 1) - v i j) (hc.w j) (hc.e j)
    calc _ = ∑ i ∈ range (N + 1), (v i (j + 1) - v i j) * (u (i + 1) j - u i j) :=
          sum_congr rfl fun _ _ => by ring
      _ = _ := this.symm
      _ = _ := sum_congr rfl fun _ _ => by ring
  rw [sum_congr rfl h1, sum_comm]
  refine sum_congr rfl fun k _ => ?_
  rw [sum_transverse (M := M) (fun j => u (k + 1) j) fun j => v (k + 1) j - v k j]
  simp only [hc.s, hc.n, sub_self, zero_mul, add_zero, sub_zero]
  exact sum_congr rfl fun _ _ => by ring

/-- **Korn's inequality for the operator.** Where the viscosity of every cell and interior vertex is at
least `η₀`, the form bounds `η₀` times the squared velocity gradient. -/
theorem grad_le_form (hx : StrictNodes x (N + 1)) (hy : StrictNodes y (M + 1)) {r : Walls}
    {a : Coeffs} (ha : a.Nonneg) (hr : r.Admissible) {η₀ : ℝ} (h0 : 0 ≤ η₀)
    (he : ∀ i < N + 1, ∀ j < M + 1, η₀ ≤ a.e i j)
    (hh : ∀ k < N, ∀ l < M, η₀ ≤ a.h (k + 1) (l + 1)) {u v : ℕ → ℕ → ℝ} (hc : Closed N M u v) :
    η₀ * (gradUx x y N M u + (gradVy x y N M v + gradVx x y N M v)) ≤ form x y N M r a u v u v := by
  have px : ∀ {i}, i ∈ range (N + 1) → 0 < width x i := fun h => width_pos hx (mem_range.mp h)
  have py : ∀ {j}, j ∈ range (M + 1) → 0 < width y j := fun h => width_pos hy (mem_range.mp h)
  have cx : ∀ {k}, k ∈ range N → 0 < cdist x k := fun h =>
    cdist_pos hx (by have := mem_range.mp h; omega)
  have cy : ∀ {k}, k ∈ range M → 0 < cdist y k := fun h =>
    cdist_pos hy (by have := mem_range.mp h; omega)
  have wall : ∀ {h r w u : ℝ}, 0 ≤ h → Operator.Admissible r → 0 < w →
      0 ≤ h * (1 - r) * (u * u) / w := fun h0 h1 h2 =>
    div_nonneg (mul_nonneg (mul_nonneg h0 (by linarith [h1.2])) (mul_self_nonneg _)) h2.le
  have w1 : 0 ≤ ∑ k ∈ range N, cdist x k *
      (a.h (k + 1) 0 * (1 - r.s) * (u (k + 1) 0 * u (k + 1) 0) / width y 0 +
      a.h (k + 1) (M + 1) * (1 - r.n) * (u (k + 1) M * u (k + 1) M) / width y M) :=
    sum_nonneg fun k hk => mul_nonneg (cx hk).le (add_nonneg (wall (ha.h _ _) hr.s (py (by simp)))
      (wall (ha.h _ _) hr.n (py (by simp))))
  have w2 : 0 ≤ ∑ l ∈ range M, cdist y l *
      (a.h 0 (l + 1) * (1 - r.w) * (v 0 (l + 1) * v 0 (l + 1)) / width x 0 +
      a.h (N + 1) (l + 1) * (1 - r.e) * (v N (l + 1) * v N (l + 1)) / width x N) :=
    sum_nonneg fun k hk => mul_nonneg (cy hk).le (add_nonneg (wall (ha.h _ _) hr.w (px (by simp)))
      (wall (ha.h _ _) hr.e (px (by simp))))
  have w3 : 0 ≤ ∑ i ∈ range (N + 1), ∑ l ∈ range M,
      width x i * cdist y l * (a.c i (l + 1) * (v i (l + 1) * v i (l + 1))) :=
    sum_nonneg fun i hi => sum_nonneg fun l hl =>
      mul_nonneg (mul_pos (px hi) (cy hl)).le (mul_nonneg (ha.c _ _) (mul_self_nonneg _))
  set X := ∑ i ∈ range (N + 1), ∑ j ∈ range (M + 1), (u (i + 1) j - u i j) * (v i (j + 1) - v i j)
    with hX
  have cells : η₀ * (gradUx x y N M u + gradVy x y N M v) - 2 * η₀ * X ≤
      ∑ i ∈ range (N + 1), ∑ j ∈ range (M + 1), width x i * width y j *
        cellForm (a.e i j) (a.g i j) (ux x u i j) (vy y v i j) (ux x u i j) (vy y v i j) := by
    rw [hX, gradUx, gradVy, ← sum_add_distrib, mul_sum, mul_sum, ← sum_sub_distrib]
    refine sum_le_sum fun i hi => ?_
    rw [← sum_add_distrib, mul_sum, mul_sum, ← sum_sub_distrib]
    refine sum_le_sum fun j hj => ?_
    have h1 := px hi; have h2 := py hj
    have e1 : u (i + 1) j - u i j = width x i * ux x u i j :=
      (width_mul_dxi hx (fun k => u k j) (mem_range.mp hi)).symm
    have e2 : v i (j + 1) - v i j = width y j * vy y v i j :=
      (width_mul_dxi hy (fun l => v i l) (mem_range.mp hj)).symm
    rw [e1, e2, cellForm_self]
    set U := ux x u i j; set V := vy y v i j
    have h3 := he i (mem_range.mp hi) j (mem_range.mp hj)
    have h4 := ha.g i j; have h5 := ha.e i j
    have h6 : η₀ * (U - V) ^ 2 ≤ a.e i j * (U - V) ^ 2 + (a.e i j / 3 + a.g i j) * (U + V) ^ 2 := by
      have := mul_le_mul_of_nonneg_right h3 (sq_nonneg (U - V))
      have : 0 ≤ (a.e i j / 3 + a.g i j) * (U + V) ^ 2 := by positivity
      linarith
    calc _ = width x i * width y j * (η₀ * (U - V) ^ 2) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left h6 (mul_pos h1 h2).le
  have verts : η₀ * gradVx x y N M v + 2 * η₀ * X ≤
      ∑ k ∈ range N, ∑ l ∈ range M, cdist x k * cdist y l * (a.h (k + 1) (l + 1) *
        (shear x y N M r u v (k + 1) (l + 1) * shear x y N M r u v (k + 1) (l + 1))) := by
    rw [hX, cross_sum hc, gradVx, mul_sum, mul_sum, ← sum_add_distrib]
    refine sum_le_sum fun k hk => ?_
    rw [mul_sum, mul_sum, ← sum_add_distrib]
    refine sum_le_sum fun l hl => ?_
    have h1 := cx hk; have h2 := cy hl
    have n1 : k ≠ N := (mem_range.mp hk).ne
    have n2 : l ≠ M := (mem_range.mp hl).ne
    simp only [shear, dt, n1, n2, ite_false]
    set p := u (k + 1) (l + 1) - u (k + 1) l
    set q := v (k + 1) (l + 1) - v k (l + 1)
    have h3 := hh k (mem_range.mp hk) l (mem_range.mp hl)
    calc _ ≤ cdist x k * cdist y l * (η₀ * ((p / cdist y l + q / cdist x k) *
          (p / cdist y l + q / cdist x k))) := by
          have : 0 ≤ cdist x k * cdist y l * (η₀ * (p / cdist y l) ^ 2) := by positivity
          have e : cdist x k * cdist y l * (η₀ * ((p / cdist y l + q / cdist x k) *
              (p / cdist y l + q / cdist x k))) = cdist x k * cdist y l * (η₀ * (p / cdist y l) ^ 2) +
              (η₀ * (cdist x k * cdist y l * (q / cdist x k) ^ 2) + 2 * η₀ * (p * q)) := by
            field_simp; ring
          rw [e]; linarith
      _ ≤ _ := mul_le_mul_of_nonneg_left
          (mul_le_mul_of_nonneg_right h3 (mul_self_nonneg _)) (mul_pos h1 h2).le
  unfold form
  linarith

/-! ### Pointwise bounds of the velocities -/

theorem abs_sub_le_sum (f : ℕ → ℝ) {m n : ℕ} (h : m ≤ n) :
    |f n - f m| ≤ ∑ i ∈ Ico m n, |f (i + 1) - f i| := by
  rw [← sum_Ico_sub f h]; exact abs_sum_le_sum_abs _ _

/-- Values on nodes that vanish at both ends: `f² ≤ L/4 Σ w (Δf / w)²`. -/
theorem sq_le_dirichlet {n : ℕ} {w f d : ℕ → ℝ} (hw : ∀ i < n, 0 ≤ w i)
    (hd : ∀ i < n, f (i + 1) - f i = w i * d i) (h0 : f 0 = 0) (h1 : f n = 0) {k : ℕ} (hk : k ≤ n) :
    f k ^ 2 ≤ (∑ i ∈ range n, w i) / 4 * ∑ i ∈ range n, w i * d i ^ 2 := by
  have h2 : 2 * |f k| ≤ ∑ i ∈ range n, |f (i + 1) - f i| := by
    have a1 := abs_sub_le_sum f (Nat.zero_le k)
    have a2 := abs_sub_le_sum f hk
    rw [h0, sub_zero] at a1
    rw [h1, zero_sub, abs_neg] at a2
    rw [range_eq_Ico, ← sum_Ico_consecutive _ (Nat.zero_le k) hk]
    linarith
  have h3 := sum_sq_le_sum_mul_sum_of_sq_le_mul (range n) (r := fun i => |f (i + 1) - f i|)
    (f := w) (g := fun i => w i * d i ^ 2) (fun i hi => hw i (mem_range.mp hi))
    (fun i hi => mul_nonneg (hw i (mem_range.mp hi)) (sq_nonneg _))
    (fun i hi => by rw [sq_abs, hd i (mem_range.mp hi)]; exact le_of_eq (by ring))
  have h4 := mul_self_le_mul_self (by positivity) h2
  nlinarith [sq_abs (f k)]

/-- The difference of two cell values: `(f i - f i')² ≤ Σ c Σ c (Δf / c)²`. -/
theorem sq_sub_le {n : ℕ} {c f : ℕ → ℝ} (hc : ∀ i < n, 0 < c i) {i j : ℕ} (hi : i ≤ n) (hj : j ≤ n) :
    (f i - f j) ^ 2 ≤ (∑ k ∈ range n, c k) * ∑ k ∈ range n, c k * ((f (k + 1) - f k) / c k) ^ 2 := by
  wlog h : j ≤ i generalizing i j
  · have := this hj hi (by omega)
    calc _ = (f j - f i) ^ 2 := by ring
      _ ≤ _ := this
  have h2 : |f i - f j| ≤ ∑ k ∈ range n, |f (k + 1) - f k| := by
    refine (abs_sub_le_sum f h).trans (sum_le_sum_of_subset_of_nonneg ?_ fun _ _ _ => abs_nonneg _)
    intro k hk
    rw [mem_Ico] at hk; exact mem_range.mpr (by omega)
  have h3 := sum_sq_le_sum_mul_sum_of_sq_le_mul (range n) (r := fun i => |f (i + 1) - f i|)
    (f := c) (g := fun k => c k * ((f (k + 1) - f k) / c k) ^ 2)
    (fun i hi => (hc i (mem_range.mp hi)).le)
    (fun i hi => mul_nonneg (hc i (mem_range.mp hi)).le (sq_nonneg _))
    (fun i hi => by have := hc i (mem_range.mp hi); rw [sq_abs]; exact le_of_eq (by field_simp))
  have h4 := mul_self_le_mul_self (abs_nonneg _) h2
  nlinarith [sq_abs (f i - f j)]

theorem sum_width_eq (x : ℕ → ℝ) (n : ℕ) : ∑ i ∈ range n, width x i = x n - x 0 := by
  exact sum_range_sub x n

theorem sum_cdist_le (hx : StrictNodes x (N + 1)) : ∑ k ∈ range N, cdist x k ≤ x (N + 1) - x 0 := by
  have h : ∑ k ∈ range N, cdist x k = center x N - center x 0 := by
    simp only [cdist]; exact sum_range_sub (center x) N
  have h1 := width_pos hx (Nat.lt_succ_self N)
  have h2 := width_pos hx (Nat.succ_pos N)
  rw [h]; unfold center; unfold width at h1 h2
  linarith

/-- `Vx` at any node, by the stretching of its cell row. -/
theorem u_sq_le (hx : StrictNodes x (N + 1)) {u v : ℕ → ℕ → ℝ} (hc : Closed N M u v) (j : ℕ) {k : ℕ}
    (hk : k ≤ N + 1) :
    u k j ^ 2 ≤ (x (N + 1) - x 0) / 4 * ∑ i ∈ range (N + 1), width x i * ux x u i j ^ 2 := by
  rw [← sum_width_eq]
  exact sq_le_dirichlet (f := fun k => u k j) (fun i hi => (width_pos hx hi).le)
    (fun i hi => (width_mul_dxi hx (fun k => u k j) hi).symm) (hc.w j) (hc.e j) hk

/-- `Vy` at any node, by the stretching of its cell column. -/
theorem v_sq_le (hy : StrictNodes y (M + 1)) {u v : ℕ → ℕ → ℝ} (hc : Closed N M u v) (i : ℕ) {l : ℕ}
    (hl : l ≤ M + 1) :
    v i l ^ 2 ≤ (y (M + 1) - y 0) / 4 * ∑ j ∈ range (M + 1), width y j * vy y v i j ^ 2 := by
  rw [← sum_width_eq]
  exact sq_le_dirichlet (f := fun l => v i l) (fun i hi => (width_pos hy hi).le)
    (fun j hj => (width_mul_dxi hy (fun l => v i l) hj).symm) (hc.s i) (hc.n i) hl

/-- Bound of `Vy²` over the node row `l + 1`, for a split `s > 0` between its mean and its variation. -/
noncomputable def rowSup (x : ℕ → ℝ) (N : ℕ) (s : ℝ) (v : ℕ → ℕ → ℝ) (l : ℕ) : ℝ :=
  (1 + s) / (x (N + 1) - x 0) * ∑ i ∈ range (N + 1), width x i * v i (l + 1) ^ 2 +
    (1 + s⁻¹) * (x (N + 1) - x 0) *
      ∑ k ∈ range N, cdist x k * ((v (k + 1) (l + 1) - v k (l + 1)) / cdist x k) ^ 2

theorem length_pos {n : ℕ} (hx : StrictNodes x (n + 1)) : 0 < x (n + 1) - x 0 := by
  rw [← sum_width_eq]
  exact sum_pos (fun i hi => width_pos hx (mem_range.mp hi)) ⟨0, by simp⟩

theorem v_sq_le_rowSup (hx : StrictNodes x (N + 1)) {s : ℝ} (hs : 0 < s) (v : ℕ → ℕ → ℝ) (l : ℕ)
    {i : ℕ} (hi : i < N + 1) : v i (l + 1) ^ 2 ≤ rowSup x N s v l := by
  have hL := length_pos hx
  set L := x (N + 1) - x 0 with hLd
  set Z := ∑ k ∈ range N, cdist x k * ((v (k + 1) (l + 1) - v k (l + 1)) / cdist x k) ^ 2 with hZ
  have cx : ∀ k < N, 0 < cdist x k := fun k h => cdist_pos hx (by omega)
  have hZ0 : 0 ≤ Z := sum_nonneg fun k hk => mul_nonneg (cx k (mem_range.mp hk)).le (sq_nonneg _)
  have h1 : ∀ i' ∈ range (N + 1), width x i' * v i (l + 1) ^ 2 ≤
      width x i' * ((1 + s) * v i' (l + 1) ^ 2 + (1 + s⁻¹) * (L * Z)) := by
    intro i' hi'
    have h2 := sq_sub_le (f := fun i => v i (l + 1)) cx (by omega : i ≤ N)
      (by have := mem_range.mp hi'; omega : i' ≤ N)
    have h3 : (v i (l + 1) - v i' (l + 1)) ^ 2 ≤ L * Z :=
      h2.trans (mul_le_mul_of_nonneg_right (sum_cdist_le hx) hZ0)
    have h4 := width_pos hx (mem_range.mp hi')
    refine mul_le_mul_of_nonneg_left ?_ h4.le
    set A := v i (l + 1); set B := v i' (l + 1)
    have h5 : A ^ 2 ≤ (1 + s) * B ^ 2 + (1 + s⁻¹) * (A - B) ^ 2 := by
      have e : (1 + s) * B ^ 2 + (1 + s⁻¹) * (A - B) ^ 2 - A ^ 2 = s⁻¹ * (s * B - (A - B)) ^ 2 := by
        field_simp; ring
      have : 0 ≤ s⁻¹ * (s * B - (A - B)) ^ 2 := by positivity
      linarith
    have h6 : (1 + s⁻¹) * (A - B) ^ 2 ≤ (1 + s⁻¹) * (L * Z) :=
      mul_le_mul_of_nonneg_left h3 (by positivity)
    linarith
  have h7 := sum_le_sum h1
  rw [← sum_mul, sum_width_eq] at h7
  simp only [mul_add, sum_add_distrib] at h7
  rw [← sum_mul (f := fun i => width x i), sum_width_eq] at h7
  have h8 : L * v i (l + 1) ^ 2 ≤ L * rowSup x N s v l := by
    have : L * rowSup x N s v l = ∑ i ∈ range (N + 1), width x i * ((1 + s) * v i (l + 1) ^ 2) +
        L * ((1 + s⁻¹) * (L * Z)) := by
      rw [rowSup, ← hLd, ← hZ]
      have : ∑ i ∈ range (N + 1), width x i * ((1 + s) * v i (l + 1) ^ 2) =
          (1 + s) * ∑ i ∈ range (N + 1), width x i * v i (l + 1) ^ 2 := by
        rw [mul_sum]; exact sum_congr rfl fun _ _ => by ring
      rw [this]; field_simp
    rw [this]; simpa [mul_add] using h7
  exact le_of_mul_le_mul_left h8 hL

/-- `rowSup` summed over the node rows, with the split that weights both gradients of `Vy` alike. -/
theorem sum_rowSup (hx : StrictNodes x (N + 1)) (hy : StrictNodes y (M + 1)) {u v : ℕ → ℕ → ℝ}
    (hc : Closed N M u v) :
    ∑ l ∈ range M, cdist y l * rowSup x N (4 * (x (N + 1) - x 0) ^ 2 / (y (M + 1) - y 0) ^ 2) v l ≤
      ((x (N + 1) - x 0) + (y (M + 1) - y 0) ^ 2 / (4 * (x (N + 1) - x 0))) *
        (gradVy x y N M v + gradVx x y N M v) := by
  have hL := length_pos hx
  have hH := length_pos hy
  set L := x (N + 1) - x 0 with hLd
  set H := y (M + 1) - y 0 with hHd
  have cy : ∀ {k}, k ∈ range M → 0 < cdist y k := fun h =>
    cdist_pos hy (by have := mem_range.mp h; omega)
  have e1 : ∑ l ∈ range M, cdist y l * ∑ i ∈ range (N + 1), width x i * v i (l + 1) ^ 2 ≤
      H ^ 2 / 4 * gradVy x y N M v := by
    have : ∀ i ∈ range (N + 1), ∑ l ∈ range M, cdist y l * (width x i * v i (l + 1) ^ 2) ≤
        H ^ 2 / 4 * ∑ j ∈ range (M + 1), width x i * width y j * vy y v i j ^ 2 := by
      intro i hi
      have hw := width_pos hx (mem_range.mp hi)
      set B := ∑ j ∈ range (M + 1), width y j * vy y v i j ^ 2 with hB
      have hB0 : 0 ≤ B := sum_nonneg fun j hj =>
        mul_nonneg (width_pos hy (mem_range.mp hj)).le (sq_nonneg _)
      have e : ∑ j ∈ range (M + 1), width x i * width y j * vy y v i j ^ 2 = width x i * B := by
        rw [hB, mul_sum]; exact sum_congr rfl fun _ _ => by ring
      rw [e]
      calc _ ≤ ∑ l ∈ range M, cdist y l * (width x i * (H / 4 * B)) := by
            refine sum_le_sum fun l hl => ?_
            have h1 := cy hl
            have h2 := v_sq_le hy hc i (l := l + 1) (by have := mem_range.mp hl; omega)
            gcongr
        _ = (∑ l ∈ range M, cdist y l) * (width x i * (H / 4 * B)) := by rw [sum_mul]
        _ ≤ H * (width x i * (H / 4 * B)) :=
            mul_le_mul_of_nonneg_right (sum_cdist_le hy) (by positivity)
        _ = _ := by ring
    calc _ = ∑ i ∈ range (N + 1), ∑ l ∈ range M, cdist y l * (width x i * v i (l + 1) ^ 2) := by
          rw [sum_comm]; simp only [mul_sum]
      _ ≤ _ := sum_le_sum this
      _ = _ := by rw [gradVy, mul_sum]
  have e2 : ∑ l ∈ range M, cdist y l * ∑ k ∈ range N,
      cdist x k * ((v (k + 1) (l + 1) - v k (l + 1)) / cdist x k) ^ 2 = gradVx x y N M v := by
    rw [gradVx, sum_comm]
    refine sum_congr rfl fun l _ => ?_
    rw [mul_sum]; exact sum_congr rfl fun _ _ => by ring
  set s := 4 * L ^ 2 / H ^ 2 with hs
  have hs0 : 0 < s := by positivity
  calc _ = (1 + s) / L * (∑ l ∈ range M, cdist y l * ∑ i ∈ range (N + 1),
        width x i * v i (l + 1) ^ 2) + (1 + s⁻¹) * L * gradVx x y N M v := by
        rw [← e2, mul_sum, mul_sum, ← sum_add_distrib]
        exact sum_congr rfl fun l _ => by rw [rowSup, ← hLd]; ring
    _ ≤ (1 + s) / L * (H ^ 2 / 4 * gradVy x y N M v) + (1 + s⁻¹) * L * gradVx x y N M v := by
        gcongr
    _ = _ := by rw [hs]; field_simp; ring

/-! ### The term against the form -/

/-- **The term against the dissipation.** `J` bounds `Σ |Δx(ρg)|` along every cell row, and `ω` the
spacing ratio `(cdist (j-1) + cdist j) / (2 width j)` of the cell rows, 1 on a uniform grid. With
`c = θΔt J √(ω (Lx² + Ly²/4)) / 4`, the term is at most `c` times the squared velocity gradient. -/
theorem abs_advForm_le (hx : StrictNodes x (N + 1)) (hy : StrictNodes y (M + 1)) (hθ : 0 ≤ θdt)
    {J ω : ℝ} (hJ : ∀ j < M + 1, ∑ k ∈ range N, |ρ (k + 1) j - ρ k j| ≤ J) (hω : 0 < ω)
    (hωy : ∀ j < M + 1, faceDist y M (j + 1) + faceDist y M j ≤ 2 * ω * width y j)
    {u v u' v' : ℕ → ℕ → ℝ} (hc : Closed N M u v') (hc' : Closed N M u' v) :
    |advForm x y N M θdt ρ v u| ≤
      θdt * J * √(ω * ((x (N + 1) - x 0) ^ 2 + (y (M + 1) - y 0) ^ 2 / 4)) / 4 *
        (gradUx x y N M u + (gradVy x y N M v + gradVx x y N M v)) := by
  have hL := length_pos hx
  have hH := length_pos hy
  have hrow := sum_rowSup hx hy hc'
  set L := x (N + 1) - x 0 with hLd
  set H := y (M + 1) - y 0 with hHd
  set s := 4 * L ^ 2 / H ^ 2 with hs
  have hs0 : 0 < s := by positivity
  set C := L + H ^ 2 / (4 * L) with hC
  have hC0 : 0 < C := by positivity
  set q := √(ω * (L ^ 2 + H ^ 2 / 4)) with hq
  have hq0 : 0 < q := Real.sqrt_pos.mpr (by positivity)
  have hq2 : q ^ 2 = ω * L * C := by
    rw [hq, Real.sq_sqrt (by positivity), hC]; field_simp
  have px : ∀ {i}, i ∈ range (N + 1) → 0 < width x i := fun h => width_pos hx (mem_range.mp h)
  have py : ∀ {j}, j ∈ range (M + 1) → 0 < width y j := fun h => width_pos hy (mem_range.mp h)
  have cx : ∀ {k}, k ∈ range N → 0 < cdist x k := fun h =>
    cdist_pos hx (by have := mem_range.mp h; omega)
  have cy : ∀ {k}, k ∈ range M → 0 < cdist y k := fun h =>
    cdist_pos hy (by have := mem_range.mp h; omega)
  have hJ0 : 0 ≤ J := (sum_nonneg fun _ _ => abs_nonneg _).trans (hJ 0 (Nat.succ_pos M))
  set A := fun j => L / 4 * ∑ i ∈ range (N + 1), width x i * ux x u i j ^ 2 with hA
  have hA0 : ∀ j, 0 ≤ A j := fun j => mul_nonneg (by positivity)
    (sum_nonneg fun i hi => mul_nonneg (px hi).le (sq_nonneg _))
  set B := rowSup x N s v with hB
  -- weight of the arithmetic-geometric mean
  set t := q / (2 * C) with ht
  have ht0 : 0 < t := by positivity
  set g := gradX x N ρ with hg
  have amgm : ∀ {a b P Q : ℝ}, a ^ 2 ≤ P → b ^ 2 ≤ Q → |a| * |b| ≤ (t * P + t⁻¹ * Q) / 2 := by
    intro a b P Q h1 h2
    have e : t * |a| ^ 2 + t⁻¹ * |b| ^ 2 - 2 * (|a| * |b|) = t⁻¹ * (t * |a| - |b|) ^ 2 := by
      field_simp; ring
    have h3 : 0 ≤ t⁻¹ * (t * |a| - |b|) ^ 2 := by positivity
    rw [sq_abs, sq_abs] at e
    have h4 := mul_le_mul_of_nonneg_left h1 ht0.le
    have h5 := mul_le_mul_of_nonneg_left h2 (inv_pos.mpr ht0).le
    linarith
  have term : ∀ i ∈ range (N + 1), ∀ l ∈ range M,
      |width x i * cdist y l * (v i (l + 1) * advection x N θdt ρ u i l)| ≤
        θdt / 4 * cdist y l * (width x i * (|g i l| + |g (i + 1) l|) * ((t * B l + t⁻¹ * A l) / 2) +
          width x i * (|g i (l + 1)| + |g (i + 1) (l + 1)|) * ((t * B l + t⁻¹ * A (l + 1)) / 2)) := by
    intro i hi l hl
    have h1 := px hi; have h2 := cy hl
    have hi' := mem_range.mp hi
    have hv : v i (l + 1) ^ 2 ≤ B l := v_sq_le_rowSup hx hs0 v l hi'
    have hu : ∀ j, ∀ k ≤ N + 1, u k j ^ 2 ≤ A j := fun j k hk => u_sq_le hx hc j hk
    have b1 := amgm hv (hu l i (by omega))
    have b2 := amgm hv (hu (l + 1) i (by omega))
    have b3 := amgm hv (hu l (i + 1) (by omega))
    have b4 := amgm hv (hu (l + 1) (i + 1) (by omega))
    have c1 := mul_le_mul_of_nonneg_left b1 (abs_nonneg (g i l))
    have c2 := mul_le_mul_of_nonneg_left b2 (abs_nonneg (g i (l + 1)))
    have c3 := mul_le_mul_of_nonneg_left b3 (abs_nonneg (g (i + 1) l))
    have c4 := mul_le_mul_of_nonneg_left b4 (abs_nonneg (g (i + 1) (l + 1)))
    have tri : |v i (l + 1) * (u i l * g i l + u i (l + 1) * g i (l + 1) + u (i + 1) l * g (i + 1) l +
        u (i + 1) (l + 1) * g (i + 1) (l + 1))| ≤
        |g i l| * (|v i (l + 1)| * |u i l|) + |g i (l + 1)| * (|v i (l + 1)| * |u i (l + 1)|) +
        |g (i + 1) l| * (|v i (l + 1)| * |u (i + 1) l|) +
        |g (i + 1) (l + 1)| * (|v i (l + 1)| * |u (i + 1) (l + 1)|) := by
      simp only [← abs_mul]
      refine le_trans (le_of_eq ?_) ((abs_add_le _ _).trans (add_le_add_left
        ((abs_add_le _ _).trans (add_le_add_left (abs_add_le _ _) _)) _))
      congr 1; ring
    have e : width x i * cdist y l * (v i (l + 1) * advection x N θdt ρ u i l) =
        θdt / 4 * cdist y l * width x i * (v i (l + 1) * (u i l * g i l + u i (l + 1) * g i (l + 1) +
          u (i + 1) l * g (i + 1) l + u (i + 1) (l + 1) * g (i + 1) (l + 1))) := by
      unfold advection; ring
    have h3 : 0 ≤ θdt / 4 * cdist y l * width x i := by positivity
    rw [e, abs_mul, abs_of_nonneg h3]
    calc _ ≤ θdt / 4 * cdist y l * width x i * (|g i l| * ((t * B l + t⁻¹ * A l) / 2) +
          |g i (l + 1)| * ((t * B l + t⁻¹ * A (l + 1)) / 2) +
          |g (i + 1) l| * ((t * B l + t⁻¹ * A l) / 2) +
          |g (i + 1) (l + 1)| * ((t * B l + t⁻¹ * A (l + 1)) / 2)) :=
          mul_le_mul_of_nonneg_left (by linarith) h3
      _ = _ := by ring
  have rows : ∀ j < M + 1, ∑ i ∈ range (N + 1), width x i * (|g i j| + |g (i + 1) j|) ≤ 2 * J := by
    intro j hj
    rw [sum_width (fun i => |g i j|) (by simp [hg, gradX]) (by simp [hg, gradX_east])]
    calc _ = 2 * ∑ k ∈ range N, |ρ (k + 1) j - ρ k j| := by
          rw [mul_sum]
          refine sum_congr rfl fun k hk => ?_
          have h1 := cx hk
          have h2 : k ≠ N := (mem_range.mp hk).ne
          simp only [hg, gradX, h2, ite_false, abs_div, abs_of_pos h1]
          field_simp
      _ ≤ _ := by linarith [hJ j hj]
  have hB0 : ∀ l, 0 ≤ B l := fun l =>
    (sq_nonneg _).trans (v_sq_le_rowSup hx hs0 v l (Nat.succ_pos N))
  have sumA : ∑ l ∈ range M, cdist y l * (A l + A (l + 1)) ≤ 2 * ω * (L / 4) * gradUx x y N M u := by
    rw [sum_cdist A, gradUx, sum_comm, mul_sum]
    refine sum_le_sum fun j hj => ?_
    calc _ ≤ 2 * ω * width y j * A j := mul_le_mul_of_nonneg_right (hωy j (mem_range.mp hj)) (hA0 j)
      _ = _ := by
        simp only [hA, mul_sum]
        exact sum_congr rfl fun _ _ => by ring
  have step : |advForm x y N M θdt ρ v u| ≤ θdt * J / 4 *
      (2 * t * ∑ l ∈ range M, cdist y l * B l + t⁻¹ * ∑ l ∈ range M, cdist y l * (A l + A (l + 1))) := by
    calc _ ≤ ∑ i ∈ range (N + 1), ∑ l ∈ range M,
          |width x i * cdist y l * (v i (l + 1) * advection x N θdt ρ u i l)| :=
          (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => abs_sum_le_sum_abs _ _)
      _ ≤ _ := sum_le_sum fun i hi => sum_le_sum (term i hi)
      _ = ∑ l ∈ range M, θdt / 4 * cdist y l *
          ((∑ i ∈ range (N + 1), width x i * (|g i l| + |g (i + 1) l|)) *
              ((t * B l + t⁻¹ * A l) / 2) +
            (∑ i ∈ range (N + 1), width x i * (|g i (l + 1)| + |g (i + 1) (l + 1)|)) *
              ((t * B l + t⁻¹ * A (l + 1)) / 2)) := by
          rw [sum_comm]
          refine sum_congr rfl fun l _ => ?_
          rw [sum_mul, sum_mul, ← sum_add_distrib, mul_sum]
      _ ≤ ∑ l ∈ range M, θdt / 4 * cdist y l * (2 * J * ((t * B l + t⁻¹ * A l) / 2) +
            2 * J * ((t * B l + t⁻¹ * A (l + 1)) / 2)) := by
          refine sum_le_sum fun l hl => ?_
          have h2 := cy hl
          have hl' := mem_range.mp hl
          have := hB0 l; have := hA0 l; have := hA0 (l + 1)
          have r1 := rows l (by omega); have r2 := rows (l + 1) (by omega)
          gcongr
      _ = _ := by
          rw [mul_add, mul_sum, mul_sum, mul_sum, mul_sum, ← sum_add_distrib]
          exact sum_congr rfl fun l _ => by ring
  have t1 : 2 * t * C = q := by rw [ht]; field_simp
  have t2 : t⁻¹ * (2 * ω * (L / 4)) = q := by
    rw [ht, inv_div]; field_simp; linarith [hq2]
  have hGU : 0 ≤ gradUx x y N M u := sum_nonneg fun i hi => sum_nonneg fun j hj =>
    mul_nonneg (mul_pos (px hi) (py hj)).le (sq_nonneg _)
  calc _ ≤ _ := step
    _ ≤ θdt * J / 4 * (2 * t * (C * (gradVy x y N M v + gradVx x y N M v)) +
        t⁻¹ * (2 * ω * (L / 4) * gradUx x y N M u)) := by gcongr
    _ = θdt * J / 4 * ((2 * t * C) * (gradVy x y N M v + gradVx x y N M v) +
        (t⁻¹ * (2 * ω * (L / 4))) * gradUx x y N M u) := by ring
    _ = _ := by rw [t1, t2]; ring

/-! ### Complex eigenpairs -/

variable {r : Walls} {a b : Coeffs}

/-- `⟨w, S (A - E) x⟩ = form w x - ⟨w, S E x⟩`. -/
theorem energy_adv (hx : StrictNodes x (N + 1)) (hy : StrictNodes y (M + 1)) {u v u' v' : ℕ → ℕ → ℝ}
    (hc : Closed N M u v) (hc' : Closed N M u' v') :
    pair x y N M u' v' (Operator.rowX x y N M r a u v)
        (fun i l => Operator.rowY x y N M r a u v i l - advection x N θdt ρ u i l) =
      form x y N M r a u' v' u v - advForm x y N M θdt ρ v' u := by
  rw [← energy hx hy hc hc', pair, pair, advForm, add_sub_assoc, ← sum_sub_distrib]
  congr 1
  refine sum_congr rfl fun i _ => ?_
  rw [← sum_sub_distrib]
  exact sum_congr rfl fun l _ => by ring

/-- `p + i q` is an eigenvalue of `D⁻¹(A - E)` with eigenvector `(u, v) + i (u', v')`, the operator with
the horizontal free-surface term. `a` holds the coefficients of `A` and `b` those of `D`. Prescribed and
eliminated velocities are zero, and their rows are not part of the operator. -/
structure ComplexEigenpair (x y : ℕ → ℝ) (N M : ℕ) (r : Walls) (a b : Coeffs) (θdt : ℝ)
    (ρ u v u' v' : ℕ → ℕ → ℝ) (p q : ℝ) : Prop where
  re : Closed N M u v
  im : Closed N M u' v'
  rowX : ∀ k < N, ∀ j < M + 1, u (k + 1) j = 0 ∧ u' (k + 1) j = 0 ∨ 0 < diagX x y M b k j ∧
    Operator.rowX x y N M r a u v k j =
      diagX x y M b k j * (p * u (k + 1) j - q * u' (k + 1) j) ∧
    Operator.rowX x y N M r a u' v' k j =
      diagX x y M b k j * (p * u' (k + 1) j + q * u (k + 1) j)
  rowY : ∀ i < N + 1, ∀ l < M, v i (l + 1) = 0 ∧ v' i (l + 1) = 0 ∨ 0 < diagY x y N b i l ∧
    Operator.rowY x y N M r a u v i l - advection x N θdt ρ u i l =
      diagY x y N b i l * (p * v i (l + 1) - q * v' i (l + 1)) ∧
    Operator.rowY x y N M r a u' v' i l - advection x N θdt ρ u' i l =
      diagY x y N b i l * (p * v' i (l + 1) + q * v i (l + 1))
  ne : (∃ k < N, ∃ j < M + 1, u (k + 1) j ≠ 0 ∨ u' (k + 1) j ≠ 0) ∨
    ∃ i < N + 1, ∃ l < M, v i (l + 1) ≠ 0 ∨ v' i (l + 1) ≠ 0

/-- `⟨x, S D x⟩`. -/
noncomputable def norm (x y : ℕ → ℝ) (N M : ℕ) (b : Coeffs) (u v : ℕ → ℕ → ℝ) : ℝ :=
  normY x y N M b v + normX x y N M b u

/-- Real and imaginary part of `⟨x, S (A - E) x⟩ = (p + i q) ⟨x, S D x⟩`, and the positive norm. -/
theorem ComplexEigenpair.rayleigh (hx : StrictNodes x (N + 1)) (hy : StrictNodes y (M + 1))
    {u v u' v' : ℕ → ℕ → ℝ} {p q : ℝ} (h : ComplexEigenpair x y N M r a b θdt ρ u v u' v' p q) :
    0 ≤ normX x y N M b u ∧ 0 ≤ normX x y N M b u' ∧ 0 ≤ normY x y N M b v ∧
    0 ≤ normY x y N M b v' ∧ 0 < norm x y N M b u v + norm x y N M b u' v' ∧
    p * (norm x y N M b u v + norm x y N M b u' v') =
      form x y N M r a u v u v + form x y N M r a u' v' u' v' -
        (advForm x y N M θdt ρ v u + advForm x y N M θdt ρ v' u') ∧
    q * (norm x y N M b u v + norm x y N M b u' v') =
      advForm x y N M θdt ρ v' u - advForm x y N M θdt ρ v u' := by
  have cx : ∀ {k}, k < N → 0 < cdist x k := fun h => cdist_pos hx (by omega)
  have cy : ∀ {k}, k < M → 0 < cdist y k := fun h => cdist_pos hy (by omega)
  -- products of the rows with a vector supported on the unknowns
  have prod : ∀ (f g f₁ g₁ f₂ g₂ : ℕ → ℕ → ℝ) (P Q : ℕ → ℕ → ℝ) (s t : ℝ),
      (∀ k < N, ∀ j < M + 1, f (k + 1) j * P k j =
        diagX x y M b k j * (f (k + 1) j * (s * f₁ (k + 1) j + t * f₂ (k + 1) j))) →
      (∀ i < N + 1, ∀ l < M, g i (l + 1) * Q i l =
        diagY x y N b i l * (g i (l + 1) * (s * g₁ i (l + 1) + t * g₂ i (l + 1)))) →
      pair x y N M f g P Q =
        s * pair x y N M f g (fun k j => diagX x y M b k j * f₁ (k + 1) j)
          (fun i l => diagY x y N b i l * g₁ i (l + 1)) +
        t * pair x y N M f g (fun k j => diagX x y M b k j * f₂ (k + 1) j)
          (fun i l => diagY x y N b i l * g₂ i (l + 1)) := by
    intro f g f₁ g₁ f₂ g₂ P Q s t h1 h2
    simp only [pair, mul_add, mul_sum]
    rw [add_add_add_comm]
    simp only [← sum_add_distrib]
    congr 1
    · refine sum_congr rfl fun j hj => sum_congr rfl fun k hk => ?_
      rw [h1 k (mem_range.mp hk) j (mem_range.mp hj)]; ring
    · refine sum_congr rfl fun i hi => sum_congr rfl fun l hl => ?_
      rw [h2 i (mem_range.mp hi) l (mem_range.mp hl)]; ring
  have self : ∀ f g : ℕ → ℕ → ℝ, pair x y N M f g (fun k j => diagX x y M b k j * f (k + 1) j)
      (fun i l => diagY x y N b i l * g i (l + 1)) = norm x y N M b f g := by
    intro f g
    rw [pair, norm, normX, normY, add_comm]
    congr 1 <;> exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
  have symm : pair x y N M u v (fun k j => diagX x y M b k j * u' (k + 1) j)
      (fun i l => diagY x y N b i l * v' i (l + 1)) =
      pair x y N M u' v' (fun k j => diagX x y M b k j * u (k + 1) j)
      (fun i l => diagY x y N b i l * v i (l + 1)) := by
    unfold pair
    congr 1 <;> exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
  have e := fun (f g : ℕ → ℕ → ℝ) (hf : f = u ∧ g = v ∨ f = u' ∧ g = v') =>
    prod f g u v u' v' (Operator.rowX x y N M r a u v)
      (fun i l => Operator.rowY x y N M r a u v i l - advection x N θdt ρ u i l) p (-q)
      (fun k hk j hj => by
        rcases h.rowX k hk j hj with h0 | h0
        · rcases hf with hf | hf <;> rw [hf.1] <;> simp [h0.1, h0.2]
        · rw [h0.2.1]; ring)
      (fun i hi l hl => by
        rcases h.rowY i hi l hl with h0 | h0
        · rcases hf with hf | hf <;> rw [hf.2] <;> simp [h0.1, h0.2]
        · rw [h0.2.1]; ring)
  have e' := fun (f g : ℕ → ℕ → ℝ) (hf : f = u ∧ g = v ∨ f = u' ∧ g = v') =>
    prod f g u' v' u v (Operator.rowX x y N M r a u' v')
      (fun i l => Operator.rowY x y N M r a u' v' i l - advection x N θdt ρ u' i l) p q
      (fun k hk j hj => by
        rcases h.rowX k hk j hj with h0 | h0
        · rcases hf with hf | hf <;> rw [hf.1] <;> simp [h0.1, h0.2]
        · rw [h0.2.2]; ring)
      (fun i hi l hl => by
        rcases h.rowY i hi l hl with h0 | h0
        · rcases hf with hf | hf <;> rw [hf.2] <;> simp [h0.1, h0.2]
        · rw [h0.2.2]; ring)
  have e1 := e u v (.inl ⟨rfl, rfl⟩)
  have e2 := e u' v' (.inr ⟨rfl, rfl⟩)
  have e3 := e' u v (.inl ⟨rfl, rfl⟩)
  have e4 := e' u' v' (.inr ⟨rfl, rfl⟩)
  rw [energy_adv hx hy h.re h.re, self, symm] at e1
  rw [energy_adv hx hy h.re h.im, self] at e2
  rw [energy_adv hx hy h.im h.re, self, symm] at e3
  rw [energy_adv hx hy h.im h.im, self] at e4
  have fs := form_symm x y N M r a u v u' v'
  have tX : ∀ f : ℕ → ℕ → ℝ, (f = u ∨ f = u') → ∀ j ∈ range (M + 1), ∀ k ∈ range N,
      0 ≤ cdist x k * width y j * (diagX x y M b k j * f (k + 1) j ^ 2) := by
    intro f hf j hj k hk
    have h1 := cx (mem_range.mp hk); have h2 := width_pos hy (mem_range.mp hj)
    rcases h.rowX k (mem_range.mp hk) j (mem_range.mp hj) with h0 | h0
    · rcases hf with rfl | rfl <;> simp [h0.1, h0.2]
    · have := h0.1; positivity
  have tY : ∀ g : ℕ → ℕ → ℝ, (g = v ∨ g = v') → ∀ i ∈ range (N + 1), ∀ l ∈ range M,
      0 ≤ width x i * cdist y l * (diagY x y N b i l * g i (l + 1) ^ 2) := by
    intro g hg i hi l hl
    have h1 := cy (mem_range.mp hl); have h2 := width_pos hx (mem_range.mp hi)
    rcases h.rowY i (mem_range.mp hi) l (mem_range.mp hl) with h0 | h0
    · rcases hg with rfl | rfl <;> simp [h0.1, h0.2]
    · have := h0.1; positivity
  have nX : ∀ f, (f = u ∨ f = u') → 0 ≤ normX x y N M b f := fun f hf =>
    sum_nonneg fun j hj => sum_nonneg (tX f hf j hj)
  have nY : ∀ g, (g = v ∨ g = v') → 0 ≤ normY x y N M b g := fun g hg =>
    sum_nonneg fun i hi => sum_nonneg (tY g hg i hi)
  have pX : ∀ f, (f = u ∨ f = u') → ∀ k < N, ∀ j < M + 1, f (k + 1) j ≠ 0 →
      0 < normX x y N M b f := by
    intro f hf k hk j hj h0
    refine sum_pos' (fun j hj => sum_nonneg (tX f hf j hj)) ⟨j, mem_range.mpr hj, ?_⟩
    refine sum_pos' (tX f hf j (mem_range.mpr hj)) ⟨k, mem_range.mpr hk, ?_⟩
    have h1 := cx hk; have h2 := width_pos hy hj
    rcases h.rowX k hk j hj with h3 | h3
    · rcases hf with rfl | rfl
      · exact absurd h3.1 h0
      · exact absurd h3.2 h0
    · have := h3.1; positivity
  have pY : ∀ g, (g = v ∨ g = v') → ∀ i < N + 1, ∀ l < M, g i (l + 1) ≠ 0 →
      0 < normY x y N M b g := by
    intro g hg i hi l hl h0
    refine sum_pos' (fun i hi => sum_nonneg (tY g hg i hi)) ⟨i, mem_range.mpr hi, ?_⟩
    refine sum_pos' (tY g hg i (mem_range.mpr hi)) ⟨l, mem_range.mpr hl, ?_⟩
    have h1 := cy hl; have h2 := width_pos hx hi
    rcases h.rowY i hi l hl with h3 | h3
    · rcases hg with rfl | rfl
      · exact absurd h3.1 h0
      · exact absurd h3.2 h0
    · have := h3.1; positivity
  have n1 := nX u (.inl rfl); have n2 := nX u' (.inr rfl)
  have n3 := nY v (.inl rfl); have n4 := nY v' (.inr rfl)
  refine ⟨n1, n2, n3, n4, ?_, by linarith, by linarith⟩
  unfold norm
  rcases h.ne with ⟨k, hk, j, hj, h0 | h0⟩ | ⟨i, hi, l, hl, h0 | h0⟩
  · linarith [pX u (.inl rfl) k hk j hj h0]
  · linarith [pX u' (.inr rfl) k hk j hj h0]
  · linarith [pY v (.inl rfl) i hi l hl h0]
  · linarith [pY v' (.inr rfl) i hi l hl h0]

/-- **Shift of the eigenvalues.** Let `R` bound the row sums `fssa_row_sum / Dy` and `K` the column sums
`colSum / Dx`, and let `lo` be a lower bound of the spectrum of `D⁻¹A` (`0` always is one, by
`form_nonneg`). Every eigenvalue `p + i q` of `D⁻¹(A - E)` satisfies `lo - ε ≤ p ≤ 4 + ε` and `|q| ≤ ε`
with `ε = √(R K) / 2`. -/
theorem eigenvalue_shift (hx : StrictNodes x (N + 1)) (hy : StrictNodes y (M + 1)) (hθ : 0 ≤ θdt)
    (ha : a.Nonneg) (hab : a.Le b) (hr : r.Admissible) {u v u' v' : ℕ → ℕ → ℝ} {p q R K lo : ℝ}
    (h : ComplexEigenpair x y N M r a b θdt ρ u v u' v' p q) (hR0 : 0 ≤ R) (hK0 : 0 ≤ K)
    (hR : ∀ i < N + 1, ∀ l < M, 0 < diagY x y N b i l →
      rowSum x N θdt ρ i l ≤ R * diagY x y N b i l)
    (hK : ∀ k < N, ∀ j < M + 1, 0 < diagX x y M b k j →
      colSum x y N M θdt ρ k j ≤ K * diagX x y M b k j)
    (hlo : ∀ f g : ℕ → ℕ → ℝ, Closed N M f g →
      lo * norm x y N M b f g ≤ form x y N M r a f g f g) :
    lo - √(R * K) / 2 ≤ p ∧ p ≤ 4 + √(R * K) / 2 ∧ |q| ≤ √(R * K) / 2 := by
  obtain ⟨n1, n2, n3, n4, hpos, hp, hq⟩ := h.rayleigh hx hy
  have hRK := mul_nonneg hR0 hK0
  have bd : ∀ f g : ℕ → ℕ → ℝ, (f = u ∨ f = u') → (g = v ∨ g = v') → 0 ≤ normX x y N M b f →
      0 ≤ normY x y N M b g → |advForm x y N M θdt ρ g f| ≤
        √(R * K) / 2 * (normY x y N M b g + normX x y N M b f) := by
    intro f g hf hg hfn hgn
    refine abs_le_of_sq_le hRK hgn hfn (advForm_sq_le hx hy hθ (fun i hi l hl => ?_)
      fun k hk j hj => ?_)
    · rcases h.rowY i hi l hl with h0 | h0
      · rcases hg with rfl | rfl
        · exact .inl h0.1
        · exact .inl h0.2
      · exact .inr (hR i hi l hl h0.1)
    · rcases h.rowX k hk j hj with h0 | h0
      · rcases hf with rfl | rfl
        · exact .inl h0.1
        · exact .inl h0.2
      · exact .inr (hK k hk j hj h0.1)
  have b1 := abs_le.mp (bd u v (.inl rfl) (.inl rfl) n1 n3)
  have b2 := abs_le.mp (bd u' v' (.inr rfl) (.inr rfl) n2 n4)
  have b3 := abs_le.mp (bd u v' (.inl rfl) (.inr rfl) n1 n4)
  have b4 := abs_le.mp (bd u' v (.inr rfl) (.inl rfl) n2 n3)
  have norm_eq : ∀ f g, pair x y N M f g (fun k j => diagX x y M b k j * f (k + 1) j)
      (fun i l => diagY x y N b i l * g i (l + 1)) = norm x y N M b f g := by
    intro f g
    rw [pair, norm, normX, normY, add_comm]
    congr 1 <;> exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
  have u1 := form_le (r := r) hx hy h.re ha hab hr
  have u2 := form_le (r := r) hx hy h.im ha hab hr
  rw [norm_eq] at u1 u2
  have l1 := hlo u v h.re; have l2 := hlo u' v' h.im
  set ε := √(R * K) / 2
  unfold norm at *
  refine ⟨le_of_mul_le_mul_right ?_ hpos, le_of_mul_le_mul_right ?_ hpos,
    abs_le.mpr ⟨le_of_mul_le_mul_right ?_ hpos, le_of_mul_le_mul_right ?_ hpos⟩⟩
  · rw [hp]; linarith [b1.2, b2.2]
  · rw [hp]; linarith [b1.1, b2.1]
  · rw [hq]; linarith [b3.1, b4.2]
  · rw [hq]; linarith [b3.2, b4.1]

/-! ### The time step condition -/

/-- `θΔt J √(ω (Lx² + Ly²/4)) / (4 η₀)`: the time step over the largest one the condition admits, with
`J` the largest `Σ |Δx(ρg)|` of a cell row, `ω` the spacing ratio (1 on a uniform grid) and `η₀` the
smallest viscoelastic viscosity. -/
noncomputable def stepRatio (x y : ℕ → ℝ) (N M : ℕ) (θdt J ω η₀ : ℝ) : ℝ :=
  θdt * J * √(ω * ((x (N + 1) - x 0) ^ 2 + (y (M + 1) - y 0) ^ 2 / 4)) / (4 * η₀)

/-- What the condition assumes about grid, viscosity and density. -/
structure Bounds (x y : ℕ → ℝ) (N M : ℕ) (a : Coeffs) (ρ : ℕ → ℕ → ℝ) (J ω η₀ : ℝ) : Prop where
  viscosity_pos : 0 < η₀
  ratio_pos : 0 < ω
  cell : ∀ i < N + 1, ∀ j < M + 1, η₀ ≤ a.e i j
  vertex : ∀ k < N, ∀ l < M, η₀ ≤ a.h (k + 1) (l + 1)
  jump : ∀ j < M + 1, ∑ k ∈ range N, |ρ (k + 1) j - ρ k j| ≤ J
  spacing : ∀ j < M + 1, faceDist y M (j + 1) + faceDist y M j ≤ 2 * ω * width y j

theorem stepRatio_nonneg {J ω η₀ : ℝ} (hθ : 0 ≤ θdt) (hB : Bounds x y N M a ρ J ω η₀) :
    0 ≤ stepRatio x y N M θdt J ω η₀ := by
  have hJ0 : 0 ≤ J := (sum_nonneg fun _ _ => abs_nonneg _).trans (hB.jump 0 (Nat.succ_pos M))
  have := hB.viscosity_pos
  unfold stepRatio; positivity

/-- The four products of a complex vector with the term, bounded by the form. -/
theorem adv_le_form (hx : StrictNodes x (N + 1)) (hy : StrictNodes y (M + 1)) (hθ : 0 ≤ θdt)
    (ha : a.Nonneg) (hr : r.Admissible) {J ω η₀ : ℝ} (hB : Bounds x y N M a ρ J ω η₀)
    {u v u' v' : ℕ → ℕ → ℝ} (hc : Closed N M u v) (hc' : Closed N M u' v') :
    |advForm x y N M θdt ρ v u + advForm x y N M θdt ρ v' u'| ≤ stepRatio x y N M θdt J ω η₀ *
        (form x y N M r a u v u v + form x y N M r a u' v' u' v') ∧
    |advForm x y N M θdt ρ v' u - advForm x y N M θdt ρ v u'| ≤ stepRatio x y N M θdt J ω η₀ *
        (form x y N M r a u v u v + form x y N M r a u' v' u' v') := by
  have h0 := stepRatio_nonneg (a := a) hθ hB
  have k1 := grad_le_form (r := r) hx hy ha hr hB.viscosity_pos.le hB.cell hB.vertex hc
  have k2 := grad_le_form (r := r) hx hy ha hr hB.viscosity_pos.le hB.cell hB.vertex hc'
  have k3 := mul_le_mul_of_nonneg_left (add_le_add k1 k2) h0
  have e : ∀ G, θdt * J * √(ω * ((x (N + 1) - x 0) ^ 2 + (y (M + 1) - y 0) ^ 2 / 4)) / 4 * G =
      stepRatio x y N M θdt J ω η₀ * (η₀ * G) := by
    intro G
    have := hB.viscosity_pos
    unfold stepRatio; field_simp
  have b1 := abs_advForm_le (ρ := ρ) hx hy hθ hB.jump hB.ratio_pos hB.spacing hc hc
  have b2 := abs_advForm_le (ρ := ρ) hx hy hθ hB.jump hB.ratio_pos hB.spacing hc' hc'
  have b3 := abs_advForm_le (ρ := ρ) hx hy hθ hB.jump hB.ratio_pos hB.spacing hc hc'
  have b4 := abs_advForm_le (ρ := ρ) hx hy hθ hB.jump hB.ratio_pos hB.spacing hc' hc
  rw [e] at b1 b2 b3 b4
  constructor
  · refine (abs_add_le _ _).trans (le_trans (add_le_add b1 b2) (le_trans (le_of_eq ?_) k3)); ring
  · refine (abs_sub _ _).trans (le_trans (add_le_add b3 b4) (le_trans (le_of_eq ?_) k3)); ring

/-- The form is positive on nonzero velocities. -/
theorem form_pos (hx : StrictNodes x (N + 1)) (hy : StrictNodes y (M + 1)) (ha : a.Nonneg)
    (hr : r.Admissible) {J ω η₀ : ℝ} (hB : Bounds x y N M a ρ J ω η₀) {u v : ℕ → ℕ → ℝ}
    (hc : Closed N M u v) (hne : (∃ k < N, ∃ j < M + 1, u (k + 1) j ≠ 0) ∨
      ∃ i < N + 1, ∃ l < M, v i (l + 1) ≠ 0) : 0 < form x y N M r a u v u v := by
  have px : ∀ {i}, i ∈ range (N + 1) → 0 < width x i := fun h => width_pos hx (mem_range.mp h)
  have py : ∀ {j}, j ∈ range (M + 1) → 0 < width y j := fun h => width_pos hy (mem_range.mp h)
  have g1 : 0 ≤ gradUx x y N M u := sum_nonneg fun i hi => sum_nonneg fun j hj =>
    mul_nonneg (mul_pos (px hi) (py hj)).le (sq_nonneg _)
  have g2 : 0 ≤ gradVy x y N M v := sum_nonneg fun i hi => sum_nonneg fun j hj =>
    mul_nonneg (mul_pos (px hi) (py hj)).le (sq_nonneg _)
  have g3 : 0 ≤ gradVx x y N M v := sum_nonneg fun i hi => sum_nonneg fun j hj =>
    mul_nonneg (mul_pos (cdist_pos hx (by have := mem_range.mp hi; omega))
      (cdist_pos hy (by have := mem_range.mp hj; omega))).le (sq_nonneg _)
  refine lt_of_lt_of_le (mul_pos hB.viscosity_pos ?_)
    (grad_le_form (r := r) hx hy ha hr hB.viscosity_pos.le hB.cell hB.vertex hc)
  rcases hne with ⟨k, hk, j, hj, h0⟩ | ⟨i, hi, l, hl, h0⟩
  · have h1 := u_sq_le hx hc j (by omega : k + 1 ≤ N + 1)
    have h2 : 0 < u (k + 1) j ^ 2 := by positivity
    have h3 := pos_of_mul_pos_right (h2.trans_le h1) (by have := length_pos hx; positivity)
    have h4 : 0 < gradUx x y N M u := by
      unfold gradUx; rw [sum_comm]
      refine sum_pos' (fun j hj => sum_nonneg fun i hi =>
        mul_nonneg (mul_pos (px hi) (py hj)).le (sq_nonneg _)) ⟨j, mem_range.mpr hj, ?_⟩
      have : ∑ i ∈ range (N + 1), width x i * width y j * ux x u i j ^ 2 =
          width y j * ∑ i ∈ range (N + 1), width x i * ux x u i j ^ 2 := by
        rw [mul_sum]; exact sum_congr rfl fun _ _ => by ring
      rw [this]; exact mul_pos (py (mem_range.mpr hj)) h3
    linarith
  · have h1 := v_sq_le hy hc i (by omega : l + 1 ≤ M + 1)
    have h2 : 0 < v i (l + 1) ^ 2 := by positivity
    have h3 := pos_of_mul_pos_right (h2.trans_le h1) (by have := length_pos hy; positivity)
    have h4 : 0 < gradVy x y N M v := by
      refine sum_pos' (fun i hi => sum_nonneg fun j hj =>
        mul_nonneg (mul_pos (px hi) (py hj)).le (sq_nonneg _)) ⟨i, mem_range.mpr hi, ?_⟩
      have : ∑ j ∈ range (M + 1), width x i * width y j * vy y v i j ^ 2 =
          width x i * ∑ j ∈ range (M + 1), width y j * vy y v i j ^ 2 := by
        rw [mul_sum]; exact sum_congr rfl fun _ _ => by ring
      rw [this]; exact mul_pos (px (mem_range.mpr hi)) h3
    linarith

theorem form_pos_complex (hx : StrictNodes x (N + 1)) (hy : StrictNodes y (M + 1)) (ha : a.Nonneg)
    (hr : r.Admissible) {J ω η₀ : ℝ} (hB : Bounds x y N M a ρ J ω η₀) {u v u' v' : ℕ → ℕ → ℝ}
    (hc : Closed N M u v) (hc' : Closed N M u' v')
    (hne : (∃ k < N, ∃ j < M + 1, u (k + 1) j ≠ 0 ∨ u' (k + 1) j ≠ 0) ∨
      ∃ i < N + 1, ∃ l < M, v i (l + 1) ≠ 0 ∨ v' i (l + 1) ≠ 0) :
    0 < form x y N M r a u v u v + form x y N M r a u' v' u' v' := by
  have n1 := form_nonneg (r := r) (u := u) (v := v) hx hy ha hr
  have n2 := form_nonneg (r := r) (u := u') (v := v') hx hy ha hr
  have p1 := form_pos (u := u) (v := v) hx hy ha hr hB hc
  have p2 := form_pos (u := u') (v := v') hx hy ha hr hB hc'
  rcases hne with ⟨k, hk, j, hj, h0 | h0⟩ | ⟨i, hi, l, hl, h0 | h0⟩
  · linarith [p1 (.inl ⟨k, hk, j, hj, h0⟩)]
  · linarith [p2 (.inl ⟨k, hk, j, hj, h0⟩)]
  · linarith [p1 (.inr ⟨i, hi, l, hl, h0⟩)]
  · linarith [p2 (.inr ⟨i, hi, l, hl, h0⟩)]

/-- **Time step condition, Jacobi.** If `δ = stepRatio < 1`, that is
`θΔt < 4 η₀ / (J √(ω (Lx² + Ly²/4)))`, every eigenvalue `p + i q` of `D⁻¹(A - E)` has `0 < p` and lies in
the sector `|q| (1 - δ) ≤ δ p`, with `(1 - δ) lo ≤ p ≤ 4 (1 + δ)`. The bound of `Δt` does not depend on
the resolution. -/
theorem eigenvalue_sector (hx : StrictNodes x (N + 1)) (hy : StrictNodes y (M + 1)) (hθ : 0 ≤ θdt)
    (ha : a.Nonneg) (hab : a.Le b) (hr : r.Admissible) {J ω η₀ : ℝ}
    (hB : Bounds x y N M a ρ J ω η₀) (hδ : stepRatio x y N M θdt J ω η₀ < 1)
    {u v u' v' : ℕ → ℕ → ℝ} {p q lo : ℝ}
    (h : ComplexEigenpair x y N M r a b θdt ρ u v u' v' p q)
    (hlo : ∀ f g : ℕ → ℕ → ℝ, Closed N M f g →
      lo * norm x y N M b f g ≤ form x y N M r a f g f g) :
    0 < p ∧ (1 - stepRatio x y N M θdt J ω η₀) * lo ≤ p ∧
      p ≤ 4 * (1 + stepRatio x y N M θdt J ω η₀) ∧
      |q| * (1 - stepRatio x y N M θdt J ω η₀) ≤ stepRatio x y N M θdt J ω η₀ * p := by
  obtain ⟨-, -, -, -, hpos, hp, hq⟩ := h.rayleigh hx hy
  obtain ⟨b1, b2⟩ := adv_le_form (r := r) hx hy hθ ha hr hB h.re h.im
  have hF := form_pos_complex (r := r) hx hy ha hr hB h.re h.im h.ne
  have h0 := stepRatio_nonneg (a := a) hθ hB
  have norm_eq : ∀ f g, pair x y N M f g (fun k j => diagX x y M b k j * f (k + 1) j)
      (fun i l => diagY x y N b i l * g i (l + 1)) = norm x y N M b f g := by
    intro f g
    rw [pair, norm, normX, normY, add_comm]
    congr 1 <;> exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
  have u1 := form_le (r := r) hx hy h.re ha hab hr
  have u2 := form_le (r := r) hx hy h.im ha hab hr
  rw [norm_eq] at u1 u2
  have l1 := hlo u v h.re; have l2 := hlo u' v' h.im
  set δ := stepRatio x y N M θdt J ω η₀
  set F := form x y N M r a u v u v + form x y N M r a u' v' u' v'
  set Q := norm x y N M b u v + norm x y N M b u' v' with hQ
  rw [← hq, abs_mul, abs_of_pos hpos] at b2
  have b1' := abs_le.mp b1
  have pl : (1 - δ) * F ≤ p * Q := by rw [hp]; linarith [b1'.2]
  have pu : p * Q ≤ (1 + δ) * F := by rw [hp]; linarith [b1'.1]
  have d1 : 0 < 1 - δ := by linarith
  refine ⟨pos_of_mul_pos_left (lt_of_lt_of_le (mul_pos d1 hF) pl) hpos.le,
    le_of_mul_le_mul_right ?_ hpos, le_of_mul_le_mul_right ?_ hpos, le_of_mul_le_mul_right ?_ hpos⟩
  · have := mul_le_mul_of_nonneg_left (add_le_add l1 l2) d1.le
    calc _ = (1 - δ) * (lo * norm x y N M b u v + lo * norm x y N M b u' v') := by rw [hQ]; ring
      _ ≤ _ := this.trans pl
  · have := mul_le_mul_of_nonneg_left (add_le_add u1 u2) (by linarith : 0 ≤ 1 + δ)
    calc _ ≤ _ := pu.trans this
      _ = _ := by rw [hQ]; ring
  · have := mul_le_mul_of_nonneg_left b2 d1.le
    have := mul_le_mul_of_nonneg_left pl h0
    calc |q| * (1 - δ) * Q = (1 - δ) * (|q| * Q) := by ring
      _ ≤ (1 - δ) * (δ * F) := by assumption
      _ = δ * ((1 - δ) * F) := by ring
      _ ≤ _ := by linarith

/-! ### FSAI -/

section FSAI

open JustRelax.FSAI JustRelax.FSAIBound

variable {act : Node N M → Prop} [DecidablePred act]

/-- `S (A - E) X` on the unknowns, zero in the other rows. -/
noncomputable def applySAE (x y : ℕ → ℝ) (r : Walls) (a : Coeffs) (θdt : ℝ) (ρ : ℕ → ℕ → ℝ)
    (act : Node N M → Prop) [DecidablePred act] (X : Node N M → ℝ) (s : Node N M) : ℝ :=
  if act s then (match s with
    | .inl (k, j) => cdist x k * width y j * Operator.rowX x y N M r a (uOf X) (vOf X) k j
    | .inr (i, l) => width x i * cdist y l *
        (Operator.rowY x y N M r a (uOf X) (vOf X) i l - advection x N θdt ρ (uOf X) i l)) else 0

/-- `p + i q` is an eigenvalue of `M (A - E)`, `M = Gᵀ G S`, with eigenvector `X + i X'`. -/
structure FSAIEigenpair (x y : ℕ → ℝ) (r : Walls) (a b : Coeffs) (θdt : ℝ) (ρ : ℕ → ℕ → ℝ)
    (act : Node N M → Prop) [DecidablePred act] (X X' : Node N M → ℝ) (p q : ℝ) : Prop where
  supp : ∀ s, ¬act s → X s = 0 ∧ X' s = 0
  ne : X ≠ 0 ∨ X' ≠ 0
  re : ∀ s, backward x y b act (forward x y b act (applySAE x y r a θdt ρ act X)) s =
    p * X s - q * X' s
  im : ∀ s, backward x y b act (forward x y b act (applySAE x y r a θdt ρ act X')) s =
    p * X' s + q * X s

/-- `form` at the velocities of node vectors. -/
noncomputable def nodeForm (x y : ℕ → ℝ) (r : Walls) (a : Coeffs) (X Y : Node N M → ℝ) : ℝ :=
  form x y N M r a (uOf X) (vOf X) (uOf Y) (vOf Y)

/-- `advForm` at the velocities of node vectors. -/
noncomputable def nodeAdv (x y : ℕ → ℝ) (θdt : ℝ) (ρ : ℕ → ℕ → ℝ) (X Y : Node N M → ℝ) : ℝ :=
  advForm x y N M θdt ρ (vOf X) (uOf Y)

theorem sum_applySAE (hx : StrictNodes x (N + 1)) (hy : StrictNodes y (M + 1)) {X Y : Node N M → ℝ}
    (hX : ∀ s, ¬act s → X s = 0) :
    ∑ s, X s * applySAE x y r a θdt ρ act Y s = nodeForm x y r a X Y - nodeAdv x y θdt ρ X Y := by
  rw [nodeForm, nodeAdv, ← energy_adv hx hy (closed_of Y) (closed_of X), pair_eq]
  refine sum_congr rfl fun s _ => ?_
  by_cases hs : act s
  · rcases s with ⟨k, j⟩ | ⟨i, l⟩ <;> simp only [applySAE, hs, ite_true]
  · rw [hX s hs]; ring

theorem uOf_comb (s t : ℝ) (X Y : Node N M → ℝ) :
    uOf (fun n => s * X n + t * Y n) = fun k j => s * uOf X k j + t * uOf Y k j := by
  funext k j
  cases k with
  | zero => simp [uOf]
  | succ k => simp only [uOf]; split_ifs <;> simp

theorem vOf_comb (s t : ℝ) (X Y : Node N M → ℝ) :
    vOf (fun n => s * X n + t * Y n) = fun i l => s * vOf X i l + t * vOf Y i l := by
  funext i l
  cases l with
  | zero => simp [vOf]
  | succ l => simp only [vOf]; split_ifs <;> simp

/-- Multiplying a complex vector by `p + i q` scales the form by `p² + q²`. -/
theorem form_rotate (p q : ℝ) (u v u' v' : ℕ → ℕ → ℝ) :
    form x y N M r a (fun i j => p * u i j + -q * u' i j) (fun i j => p * v i j + -q * v' i j)
        (fun i j => p * u i j + -q * u' i j) (fun i j => p * v i j + -q * v' i j) +
      form x y N M r a (fun i j => p * u' i j + q * u i j) (fun i j => p * v' i j + q * v i j)
        (fun i j => p * u' i j + q * u i j) (fun i j => p * v' i j + q * v i j) =
      (p ^ 2 + q ^ 2) * (form x y N M r a u v u v + form x y N M r a u' v' u' v') := by
  have hd : ∀ (z : ℕ → ℝ) (K : ℕ) (lo hi s t : ℝ) (f g : ℕ → ℝ) (j : ℕ),
      dt z K lo hi (fun l => s * f l + t * g l) j = s * dt z K lo hi f j + t * dt z K lo hi g j := by
    intro z K lo hi s t f g j
    cases j with
    | zero => simp only [dt]; ring
    | succ j => simp only [dt]; split_ifs <;> ring
  have hs : ∀ (s t : ℝ) (u v u' v' : ℕ → ℕ → ℝ) i j,
      shear x y N M r (fun i j => s * u i j + t * u' i j) (fun i j => s * v i j + t * v' i j) i j =
        s * shear x y N M r u v i j + t * shear x y N M r u' v' i j := by
    intro s t u v u' v' i j
    unfold shear
    rw [hd y M r.s r.n s t (fun l => u i l) fun l => u' i l,
      hd x N r.w r.e s t (fun k => v k j) fun k => v' k j]
    ring
  have hx : ∀ (s t : ℝ) (u u' : ℕ → ℕ → ℝ) i j, ux x (fun i j => s * u i j + t * u' i j) i j =
      s * ux x u i j + t * ux x u' i j := by
    intro s t u u' i j; unfold ux dxi; ring
  have hy : ∀ (s t : ℝ) (v v' : ℕ → ℕ → ℝ) i j, vy y (fun i j => s * v i j + t * v' i j) i j =
      s * vy y v i j + t * vy y v' i j := by
    intro s t v v' i j; unfold vy dxi; ring
  unfold form cellForm
  simp only [hs, hx, hy]
  have r5 : ∀ a1 a2 a3 a4 a5 b1 b2 b3 b4 b5 c1 c2 c3 c4 c5 d1 d2 d3 d4 d5 w : ℝ,
      a1 + b1 = w * (c1 + d1) → a2 + b2 = w * (c2 + d2) → a3 + b3 = w * (c3 + d3) →
      a4 + b4 = w * (c4 + d4) → a5 + b5 = w * (c5 + d5) →
      (a1 + a2 + a3 + a4 + a5) + (b1 + b2 + b3 + b4 + b5) =
        w * ((c1 + c2 + c3 + c4 + c5) + (d1 + d2 + d3 + d4 + d5)) := by
    intros; linarith
  apply r5
  · simp only [← sum_add_distrib, mul_sum]
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
  · simp only [← sum_add_distrib, mul_sum]
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
  · simp only [← sum_add_distrib, mul_sum]
    exact sum_congr rfl fun _ _ => by ring
  · simp only [← sum_add_distrib, mul_sum]
    exact sum_congr rfl fun _ _ => by ring
  · simp only [← sum_add_distrib, mul_sum]
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

/-- `λ |z|² = |λ|² ⟨X, S (A - E) X⟩` with `z = G S (A - E) X`, in real and imaginary part, and the form
at `Gᵀ z = λ X`. -/
theorem FSAIEigenpair.rayleigh (hx : StrictNodes x (N + 1)) (hy : StrictNodes y (M + 1))
    {X X' : Node N M → ℝ} {p q : ℝ} (h : FSAIEigenpair x y r a b θdt ρ act X X' p q) :
    ∃ z z' : Node N M → ℝ,
      z = forward x y b act (applySAE x y r a θdt ρ act X) ∧
      z' = forward x y b act (applySAE x y r a θdt ρ act X') ∧
      backward x y b act z = (fun s => p * X s + -q * X' s) ∧
      backward x y b act z' = (fun s => p * X' s + q * X s) ∧
      p * (∑ s, z s ^ 2 + ∑ s, z' s ^ 2) = (p ^ 2 + q ^ 2) *
        (nodeForm x y r a X X + nodeForm x y r a X' X' -
          (nodeAdv x y θdt ρ X X + nodeAdv x y θdt ρ X' X')) ∧
      q * (∑ s, z s ^ 2 + ∑ s, z' s ^ 2) = (p ^ 2 + q ^ 2) *
        (nodeAdv x y θdt ρ X' X - nodeAdv x y θdt ρ X X') ∧
      nodeForm x y r a (backward x y b act z) (backward x y b act z) +
        nodeForm x y r a (backward x y b act z') (backward x y b act z') =
          (p ^ 2 + q ^ 2) * (nodeForm x y r a X X + nodeForm x y r a X' X') := by
  refine ⟨_, _, rfl, rfl, funext fun s => by rw [h.re s]; ring, funext h.im, ?_⟩
  set w := applySAE x y r a θdt ρ act X with hw
  set w' := applySAE x y r a θdt ρ act X' with hw'
  set z := forward x y b act w with hz
  set z' := forward x y b act w' with hz'
  have hX := fun s hs => (h.supp s hs).1
  have hX' := fun s hs => (h.supp s hs).2
  have H11 := sum_applySAE (r := r) (a := a) (θdt := θdt) (ρ := ρ) (Y := X) hx hy hX
  have H12 := sum_applySAE (r := r) (a := a) (θdt := θdt) (ρ := ρ) (Y := X') hx hy hX
  have H21 := sum_applySAE (r := r) (a := a) (θdt := θdt) (ρ := ρ) (Y := X) hx hy hX'
  have H22 := sum_applySAE (r := r) (a := a) (θdt := θdt) (ρ := ρ) (Y := X') hx hy hX'
  rw [← hw] at H11 H21
  rw [← hw'] at H12 H22
  have fs : nodeForm x y r a X X' = nodeForm x y r a X' X := form_symm x y N M r a _ _ _ _
  have split : ∀ (s t : ℝ) (A B W : Node N M → ℝ), ∑ n, (s * A n + t * B n) * W n =
      s * ∑ n, A n * W n + t * ∑ n, B n * W n := by
    intro s t A B W
    rw [mul_sum, mul_sum, ← sum_add_distrib]; exact sum_congr rfl fun _ _ => by ring
  have hb1 : backward x y b act z = fun s => p * X s + -q * X' s :=
    funext fun s => by rw [h.re s]; ring
  have hb2 : backward x y b act z' = fun s => p * X' s + q * X s := funext h.im
  have Z11 := forward_backward (x := x) (y := y) (b := b) (act := act) w z
  have Z12 := forward_backward (x := x) (y := y) (b := b) (act := act) w' z
  have Z21 := forward_backward (x := x) (y := y) (b := b) (act := act) w z'
  have Z22 := forward_backward (x := x) (y := y) (b := b) (act := act) w' z'
  rw [hb1, split, ← hz, H11, H21] at Z11
  rw [hb1, split, ← hz', H12, H22] at Z12
  rw [hb2, split, ← hz, H21, H11] at Z21
  rw [hb2, split, ← hz', H22, H12] at Z22
  have c : ∑ n, z' n * z n = ∑ n, z n * z' n := sum_congr rfl fun _ _ => by ring
  have s1 : ∑ n, z n ^ 2 = ∑ n, z n * z n := sum_congr rfl fun _ _ => by ring
  have s2 : ∑ n, z' n ^ 2 = ∑ n, z' n * z' n := sum_congr rfl fun _ _ => by ring
  rw [c] at Z21
  rw [s1, s2, ← Z11, ← Z22]
  have k := Z12.trans Z21.symm
  rw [fs] at k ⊢
  refine ⟨by linear_combination q * k, by linear_combination (-p) * k, ?_⟩
  rw [hb1, hb2]
  unfold nodeForm
  rw [uOf_comb, vOf_comb, uOf_comb, vOf_comb]
  exact form_rotate p q _ _ _ _

/-- `Gᵀ` in the norm of `D`, for a matrix: `c d` bounds the column sums of `L`. -/
theorem lift_norm_le {n : Type*} [Fintype n] {L : n → n → ℝ} {d : n → ℝ} (hL : ∀ r s, 0 ≤ L r s)
    (hd : ∀ r, 0 < d r) {c : ℝ} (hc : 0 < c) (hcol : ∀ s, ∑ r, L r s ≤ c * d s) (f : n → ℝ) :
    ∑ s, d s * FSAI.lift L d f s ^ 2 ≤ (1 + c) * ∑ r, (d r + ∑ s, L r s) * f r ^ 2 := by
  have e : ∑ r, (d r + ∑ s, L r s) * f r ^ 2 = ∑ s, (d s * f s ^ 2 + ∑ r, L r s * f r ^ 2) := by
    simp only [add_mul, sum_add_distrib, sum_mul]
    rw [sum_comm (f := fun r s => L r s * f r ^ 2)]
  rw [e, mul_sum]
  refine sum_le_sum fun s _ => ?_
  have h0 := hd s
  set T := ∑ r, L r s * f r with hT
  set Z := ∑ r, L r s * f r ^ 2 with hZ
  have hZ0 : 0 ≤ Z := sum_nonneg fun r _ => mul_nonneg (hL r s) (sq_nonneg _)
  have h1 : T ^ 2 ≤ c * d s * Z :=
    (sum_sq_le_sum_mul_sum_of_sq_le_mul univ (fun r _ => hL r s)
      (fun r _ => mul_nonneg (hL r s) (sq_nonneg (f r))) fun r _ => le_of_eq (by ring)).trans
      (mul_le_mul_of_nonneg_right (hcol s) hZ0)
  have h2 : FSAI.lift L d f s = f s + T / d s := rfl
  rw [h2]
  have h3 : T ^ 2 / d s ≤ c * Z := by rw [div_le_iff₀ h0]; linarith
  have h4 : 2 * (f s * T) ≤ c * (d s * f s ^ 2) + Z := by
    have k : 0 ≤ c * d s * (f s - T / (c * d s)) ^ 2 := by positivity
    have k1 : c * d s * (f s - T / (c * d s)) ^ 2 =
        c * (d s * f s ^ 2) - 2 * (f s * T) + T ^ 2 / (c * d s) := by field_simp; ring
    have k2 : T ^ 2 / (c * d s) ≤ Z := by rw [div_le_iff₀ (by positivity)]; linarith
    linarith
  calc _ = d s * f s ^ 2 + 2 * (f s * T) + T ^ 2 / d s := by field_simp; ring
    _ ≤ _ := by linarith

/-- `Gᵀ` in the norm of `D`. `c` bounds the column sums of the couplings over the diagonal; `1` always
does. -/
theorem backward_norm_le (hx : StrictNodes x (N + 1)) (hy : StrictNodes y (M + 1)) (hb : b.Nonneg)
    (hD : ∀ s, 0 < SD x y b act s) {c χ : ℝ} (hc : 0 < c) (hχ : 0 ≤ χ)
    (hcol : ∀ s, ∑ r, lower x y b act r s ≤ c * SD x y b act s)
    (hp : ∀ s, act s → 0 < pivotSum (lower x y b act) (SD x y b act) s)
    (hpiv : ∀ s, act s → (1 + c) * (SD x y b act s + ∑ t, lower x y b act s t) ≤
      χ * pivotSum (lower x y b act) (SD x y b act) s) (z : Node N M → ℝ) :
    ∑ s, SD x y b act s * backward x y b act z s ^ 2 ≤ χ * ∑ s, z s ^ 2 := by
  rw [backward_eq]
  refine (lift_norm_le (lower_nonneg hx hy hb) hD hc hcol _).trans ?_
  rw [mul_sum, mul_sum]
  refine sum_le_sum fun s _ => ?_
  by_cases hs : act s
  · have h1 := hp s hs
    simp only [gDiag, hs, ite_true]
    rw [mul_pow, inv_pow, Real.sq_sqrt h1.le, ← mul_assoc, ← mul_assoc]
    refine mul_le_mul_of_nonneg_right ?_ (sq_nonneg _)
    rw [← div_eq_mul_inv, div_le_iff₀ h1]
    exact hpiv s hs
  · simp only [gDiag, hs, ite_false, zero_mul]
    have := sq_nonneg (z s)
    simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, mul_zero]
    positivity

/-- `1` bounds the column sums of the couplings over the diagonal. -/
theorem column_sum_le (hx : StrictNodes x (N + 1)) (hy : StrictNodes y (M + 1)) (hb : b.Nonneg)
    (s : Node N M) : ∑ r, lower x y b act r s ≤ 1 * SD x y b act s := by
  have h1 := outer_nonneg (act := act) hx hy hb s
  have h2 : 0 ≤ ∑ t, lower x y b act s t := sum_nonneg fun t _ => lower_nonneg hx hy hb s t
  unfold outer at h1; linarith

/-- The norm of `D` over the nodes. -/
theorem node_norm {X : Node N M → ℝ} (hX : ∀ s, ¬act s → X s = 0) :
    ∑ s, SD x y b act s * X s ^ 2 = norm x y N M b (uOf X) (vOf X) := by
  have e : norm x y N M b (uOf X) (vOf X) = pair x y N M (uOf X) (vOf X)
      (fun k j => diagX x y M b k j * uOf X (k + 1) j)
      (fun i l => diagY x y N b i l * vOf X i (l + 1)) := by
    rw [pair, norm, normX, normY, add_comm]
    congr 1 <;> exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
  rw [e, pair_eq]
  refine sum_congr rfl fun s _ => ?_
  by_cases hs : act s
  · rcases s with ⟨k, j⟩ | ⟨i, l⟩
    · simp only [SD, hs, ite_true, uOf_node]; ring
    · simp only [SD, hs, ite_true, vOf_node]; ring
  · rw [hX s hs]; ring

theorem squares_zero {n : Type*} [Fintype n] {z z' : n → ℝ}
    (h : ∑ s, z s ^ 2 + ∑ s, z' s ^ 2 = 0) (s : n) : z s = 0 ∧ z' s = 0 := by
  have k1 := single_le_sum (f := fun s => z s ^ 2) (fun _ _ => sq_nonneg _) (mem_univ s)
  have k2 := single_le_sum (f := fun s => z' s ^ 2) (fun _ _ => sq_nonneg _) (mem_univ s)
  have k3 : 0 ≤ ∑ s, z s ^ 2 := sum_nonneg fun _ _ => sq_nonneg _
  have k4 : 0 ≤ ∑ s, z' s ^ 2 := sum_nonneg fun _ _ => sq_nonneg _
  have k5 := sq_nonneg (z s); have k6 := sq_nonneg (z' s)
  constructor <;> refine pow_eq_zero_iff two_ne_zero |>.mp (le_antisymm ?_ (sq_nonneg _)) <;> linarith

theorem rotate_zero {n : Type*} {X X' : n → ℝ} {p q : ℝ} (hne : X ≠ 0 ∨ X' ≠ 0)
    (g1 : ∀ s, p * X s + -q * X' s = 0) (g2 : ∀ s, p * X' s + q * X s = 0) : p = 0 ∧ q = 0 := by
  obtain ⟨s, hs⟩ : ∃ s, X s ≠ 0 ∨ X' s ≠ 0 := by
    rcases hne with h1 | h1
    · obtain ⟨s, hs⟩ := Function.ne_iff.mp h1; exact ⟨s, .inl hs⟩
    · obtain ⟨s, hs⟩ := Function.ne_iff.mp h1; exact ⟨s, .inr hs⟩
  have k : (p ^ 2 + q ^ 2) * (X s ^ 2 + X' s ^ 2) = 0 := by
    linear_combination (p * X s - q * X' s) * g1 s + (p * X' s + q * X s) * g2 s
  have k1 : 0 < X s ^ 2 + X' s ^ 2 := by rcases hs with hs | hs <;> positivity
  have k2 : p ^ 2 + q ^ 2 = 0 := (mul_eq_zero.mp k).resolve_right k1.ne'
  have k3 := sq_nonneg p; have k4 := sq_nonneg q
  constructor <;> refine pow_eq_zero_iff two_ne_zero |>.mp (le_antisymm ?_ (sq_nonneg _)) <;> linarith

/-- **Shift of the eigenvalues, FSAI.** `R` and `K` bound the row and column sums of `E` over `D` as in
`eigenvalue_shift`, and `χ` bounds `(1 + c) (d + Σ L) / pivot` over the rows of the factor. Every
eigenvalue `p + i q` of `M (A - E)` satisfies `p ≤ 4 + χ ε` and `|q| ≤ χ ε` with `ε = √(R K) / 2`. If it
is not zero, `lo - χ ε ≤ p` for every lower bound `lo` of `G S A Gᵀ`. -/
theorem fsai_eigenvalue_shift (hx : StrictNodes x (N + 1)) (hy : StrictNodes y (M + 1))
    (hθ : 0 ≤ θdt) (ha : a.Nonneg) (hb : b.Nonneg) (hab : a.Le b) (hr : r.Admissible)
    (hD : ∀ s, 0 < SD x y b act s)
    (hp : ∀ s, act s → 0 < pivotSum (lower x y b act) (SD x y b act) s) {c χ R K lo : ℝ}
    (hc : 0 < c) (hχ : 0 ≤ χ) (hcol : ∀ s, ∑ r, lower x y b act r s ≤ c * SD x y b act s)
    (hpiv : ∀ s, act s → (1 + c) * (SD x y b act s + ∑ t, lower x y b act s t) ≤
      χ * pivotSum (lower x y b act) (SD x y b act) s) (hR0 : 0 ≤ R) (hK0 : 0 ≤ K)
    (hR : ∀ (i : Fin (N + 1)) (l : Fin M), act (.inr (i, l)) →
      rowSum x N θdt ρ i l ≤ R * diagY x y N b i l)
    (hK : ∀ (k : Fin N) (j : Fin (M + 1)), act (.inl (k, j)) →
      colSum x y N M θdt ρ k j ≤ K * diagX x y M b k j)
    (hlo : ∀ z : Node N M → ℝ, lo * ∑ s, z s ^ 2 ≤
      nodeForm x y r a (backward x y b act z) (backward x y b act z))
    {X X' : Node N M → ℝ} {p q : ℝ} (h : FSAIEigenpair x y r a b θdt ρ act X X' p q) :
    p ≤ 4 + χ * (√(R * K) / 2) ∧ |q| ≤ χ * (√(R * K) / 2) ∧
      (p ≠ 0 ∨ q ≠ 0 → lo - χ * (√(R * K) / 2) ≤ p) := by
  obtain ⟨z, z', -, -, b1, b2, hP, hQ, hF⟩ := h.rayleigh hx hy
  have hRK := mul_nonneg hR0 hK0
  have hε : 0 ≤ √(R * K) / 2 := by positivity
  set ε := √(R * K) / 2 with hεd
  have hX := fun s hs => (h.supp s hs).1
  have hX' := fun s hs => (h.supp s hs).2
  -- positivity of the two parts of the norm
  have nn : ∀ Y : Node N M → ℝ, (∀ s, ¬act s → Y s = 0) →
      0 ≤ normX x y N M b (uOf Y) ∧ 0 ≤ normY x y N M b (vOf Y) := by
    intro Y hY
    constructor
    · refine sum_nonneg fun j hj => sum_nonneg fun k hk => ?_
      have hk' := mem_range.mp hk; have hj' := mem_range.mp hj
      by_cases hs : act (.inl (⟨k, hk'⟩, ⟨j, hj'⟩))
      · have h1 := hD (.inl (⟨k, hk'⟩, ⟨j, hj'⟩))
        simp only [SD, hs, ite_true] at h1
        rw [← mul_assoc]; exact mul_nonneg h1.le (sq_nonneg _)
      · have h1 : uOf Y (k + 1) j = 0 := by
          have := uOf_node Y ⟨k, hk'⟩ ⟨j, hj'⟩
          simp only at this; rw [this, hY _ hs]
        simp [h1]
    · refine sum_nonneg fun i hi => sum_nonneg fun l hl => ?_
      have hi' := mem_range.mp hi; have hl' := mem_range.mp hl
      by_cases hs : act (.inr (⟨i, hi'⟩, ⟨l, hl'⟩))
      · have h1 := hD (.inr (⟨i, hi'⟩, ⟨l, hl'⟩))
        simp only [SD, hs, ite_true] at h1
        rw [← mul_assoc]; exact mul_nonneg h1.le (sq_nonneg _)
      · have h1 : vOf Y i (l + 1) = 0 := by
          have := vOf_node Y ⟨i, hi'⟩ ⟨l, hl'⟩
          simp only at this; rw [this, hY _ hs]
        simp [h1]
  have bd : ∀ V U : Node N M → ℝ, (∀ s, ¬act s → V s = 0) → (∀ s, ¬act s → U s = 0) →
      |nodeAdv x y θdt ρ V U| ≤ ε * (normY x y N M b (vOf V) + normX x y N M b (uOf U)) := by
    intro V U hV hU
    refine abs_le_of_sq_le hRK (nn V hV).2 (nn U hU).1 (advForm_sq_le hx hy hθ
      (fun i hi l hl => ?_) fun k hk j hj => ?_)
    · by_cases hs : act (.inr (⟨i, hi⟩, ⟨l, hl⟩))
      · exact .inr (hR ⟨i, hi⟩ ⟨l, hl⟩ hs)
      · left
        have := vOf_node V ⟨i, hi⟩ ⟨l, hl⟩
        simp only at this; rw [this, hV _ hs]
    · by_cases hs : act (.inl (⟨k, hk⟩, ⟨j, hj⟩))
      · exact .inr (hK ⟨k, hk⟩ ⟨j, hj⟩ hs)
      · left
        have := uOf_node U ⟨k, hk⟩ ⟨j, hj⟩
        simp only at this; rw [this, hU _ hs]
  have e1 := abs_le.mp (bd X X hX hX)
  have e2 := abs_le.mp (bd X' X' hX' hX')
  have e3 := abs_le.mp (bd X' X hX' hX)
  have e4 := abs_le.mp (bd X X' hX hX')
  have m1 := node_norm (x := x) (y := y) (b := b) hX
  have m2 := node_norm (x := x) (y := y) (b := b) hX'
  -- the norm of `λ X` in terms of `z`
  have d1 := backward_norm_le hx hy hb hD hc hχ hcol hp hpiv z
  have d2 := backward_norm_le hx hy hb hD hc hχ hcol hp hpiv z'
  set Q := ∑ s, SD x y b act s * X s ^ 2 + ∑ s, SD x y b act s * X' s ^ 2 with hQd
  set Z := ∑ s, z s ^ 2 + ∑ s, z' s ^ 2 with hZ
  have hZ0 : 0 ≤ Z := add_nonneg (sum_nonneg fun _ _ => sq_nonneg _) (sum_nonneg fun _ _ => sq_nonneg _)
  have dQ : (p ^ 2 + q ^ 2) * Q ≤ χ * Z := by
    have : (p ^ 2 + q ^ 2) * Q = ∑ s, SD x y b act s * backward x y b act z s ^ 2 +
        ∑ s, SD x y b act s * backward x y b act z' s ^ 2 := by
      rw [b1, b2, hQd, mul_add, mul_sum, mul_sum, ← sum_add_distrib, ← sum_add_distrib]
      exact sum_congr rfl fun _ _ => by ring
    rw [this, hZ]; linarith
  have w0 : 0 ≤ p ^ 2 + q ^ 2 := by positivity
  have adv1 : |nodeAdv x y θdt ρ X X + nodeAdv x y θdt ρ X' X'| ≤ ε * Q := by
    rw [hQd, m1, m2]; unfold norm
    rw [abs_le]; constructor <;> linarith [e1.1, e1.2, e2.1, e2.2]
  have adv2 : |nodeAdv x y θdt ρ X' X - nodeAdv x y θdt ρ X X'| ≤ ε * Q := by
    rw [hQd, m1, m2]; unfold norm
    rw [abs_le]; constructor <;> linarith [e3.1, e3.2, e4.1, e4.2]
  have sc : ∀ {t : ℝ}, |t| ≤ ε * Q → |(p ^ 2 + q ^ 2) * t| ≤ χ * ε * Z := by
    intro t ht
    rw [abs_mul, abs_of_nonneg w0]
    calc _ ≤ (p ^ 2 + q ^ 2) * (ε * Q) := mul_le_mul_of_nonneg_left ht w0
      _ = ε * ((p ^ 2 + q ^ 2) * Q) := by ring
      _ ≤ ε * (χ * Z) := mul_le_mul_of_nonneg_left dQ hε
      _ = _ := by ring
  have s1 := abs_le.mp (sc adv1)
  have s2 := sc adv2
  rw [← hQ, abs_mul, abs_of_nonneg hZ0] at s2
  have f1 := form_backward_le (act := act) hx hy ha hb hab hr hD hp z
  have f2 := form_backward_le (act := act) hx hy ha hb hab hr hD hp z'
  have f3 : nodeForm x y r a (backward x y b act z) (backward x y b act z) +
      nodeForm x y r a (backward x y b act z') (backward x y b act z') ≤ 4 * Z := by
    unfold nodeForm; rw [hZ]; linarith
  have l1 := hlo z; have l2 := hlo z'
  rw [hF] at f3
  have up : p * Z ≤ (4 + χ * ε) * Z := by rw [hP]; linarith [s1.1]
  have low : (lo - χ * ε) * Z ≤ p * Z := by
    have : lo * Z ≤ (p ^ 2 + q ^ 2) * (nodeForm x y r a X X + nodeForm x y r a X' X') := by
      rw [← hF, hZ]; linarith
    rw [hP]; linarith [s1.2]
  rcases hZ0.eq_or_lt with h0 | h0
  · -- `z = 0` leaves only the eigenvalue zero
    have hz := squares_zero h0.symm
    have g1 : ∀ s, p * X s + -q * X' s = 0 := fun s => by
      rw [← congrFun b1 s]; simp [backward, fun s => (hz s).1]
    have g2 : ∀ s, p * X' s + q * X s = 0 := fun s => by
      rw [← congrFun b2 s]; simp [backward, fun s => (hz s).2]
    obtain ⟨hp0, hq0⟩ := rotate_zero h.ne g1 g2
    refine ⟨by rw [hp0]; positivity, by rw [hq0, abs_zero]; positivity, fun h1 => ?_⟩
    rcases h1 with h1 | h1
    · exact absurd hp0 h1
    · exact absurd hq0 h1
  · exact ⟨le_of_mul_le_mul_right up h0, le_of_mul_le_mul_right s2 h0,
      fun _ => le_of_mul_le_mul_right low h0⟩

/-- `G` is invertible on the unknowns. -/
theorem forward_injective (hp : ∀ s, act s → 0 < pivotSum (lower x y b act) (SD x y b act) s)
    {w : Node N M → ℝ} (hw : ∀ s, ¬act s → w s = 0) (h : ∀ s, forward x y b act w s = 0) :
    ∀ s, w s = 0 := by
  let idx : Node N M → ℕ := fun s => match s with
    | .inl (k, j) => k + j
    | .inr (i, l) => i + l
  have low : ∀ r s : Node N M, idx r ≤ idx s → lower x y b act r s = 0 := by
    intro r s hrs
    unfold lower
    split_ifs
    · rcases r with ⟨k, j⟩ | ⟨i, l⟩ <;> rcases s with ⟨k', j'⟩ | ⟨i', l'⟩ <;>
        simp only [lower₀, idx] at hrs ⊢
      · rw [ite_eq_right_iff.mpr, ite_eq_right_iff.mpr, add_zero]
        · intro e; rw [ite_eq_right_iff]; intro e'; subst e; omega
        · intro e; rw [ite_eq_right_iff]; intro e'; subst e; omega
      · rw [ite_eq_right_iff.mpr, ite_eq_right_iff.mpr, add_zero]
        · intro e; rw [ite_eq_right_iff]; intro e'; subst e; omega
        · intro e; rw [ite_eq_right_iff]; intro e'; subst e; omega
    · rfl
  have : ∀ n, ∀ s, idx s = n → w s = 0 := by
    intro n
    induction n using Nat.strong_induction_on with
    | _ n ih =>
      intro s hs
      by_cases ha : act s
      · have h1 := h s
        unfold forward at h1
        rw [sum_eq_zero, add_zero] at h1
        · have h2 : 0 < gDiag x y b act s := by
            simp only [gDiag, ha, ite_true]
            exact inv_pos.mpr (Real.sqrt_pos.mpr (hp s ha))
          exact (mul_eq_zero.mp h1).resolve_left h2.ne'
        · intro t _
          by_cases ht : idx s ≤ idx t
          · rw [low s t ht]; ring
          · rw [ih (idx t) (by omega) t rfl]; ring
      · exact hw s ha
  exact fun s => this _ s rfl

/-- **Time step condition, FSAI.** The condition of `eigenvalue_sector` gives the same sector for the
eigenvalues of `M (A - E)`. -/
theorem fsai_eigenvalue_sector (hx : StrictNodes x (N + 1)) (hy : StrictNodes y (M + 1))
    (hθ : 0 ≤ θdt) (ha : a.Nonneg) (hb : b.Nonneg) (hab : a.Le b) (hr : r.Admissible)
    (hD : ∀ s, 0 < SD x y b act s)
    (hp : ∀ s, act s → 0 < pivotSum (lower x y b act) (SD x y b act) s) {J ω η₀ : ℝ}
    (hB : Bounds x y N M a ρ J ω η₀) (hδ : stepRatio x y N M θdt J ω η₀ < 1)
    {X X' : Node N M → ℝ} {p q : ℝ} (h : FSAIEigenpair x y r a b θdt ρ act X X' p q) :
    0 < p ∧ p ≤ 4 * (1 + stepRatio x y N M θdt J ω η₀) ∧
      |q| * (1 - stepRatio x y N M θdt J ω η₀) ≤ stepRatio x y N M θdt J ω η₀ * p := by
  obtain ⟨z, z', hz, hz', b1, b2, hP, hQ, hF⟩ := h.rayleigh hx hy
  obtain ⟨g1, g2⟩ := adv_le_form (r := r) hx hy hθ ha hr hB (closed_of X) (closed_of X')
  have h0 := stepRatio_nonneg (a := a) hθ hB
  have hne : (∃ k < N, ∃ j < M + 1, uOf X (k + 1) j ≠ 0 ∨ uOf X' (k + 1) j ≠ 0) ∨
      ∃ i < N + 1, ∃ l < M, vOf X i (l + 1) ≠ 0 ∨ vOf X' i (l + 1) ≠ 0 := by
    obtain ⟨s, hs⟩ : ∃ s, X s ≠ 0 ∨ X' s ≠ 0 := by
      rcases h.ne with h1 | h1
      · obtain ⟨s, hs⟩ := Function.ne_iff.mp h1; exact ⟨s, .inl hs⟩
      · obtain ⟨s, hs⟩ := Function.ne_iff.mp h1; exact ⟨s, .inr hs⟩
    rcases s with ⟨k, j⟩ | ⟨i, l⟩
    · exact .inl ⟨k, k.2, j, j.2, by simpa using hs⟩
    · exact .inr ⟨i, i.2, l, l.2, by simpa using hs⟩
  have hFp := form_pos_complex (r := r) hx hy ha hr hB (closed_of X) (closed_of X') hne
  change |nodeAdv x y θdt ρ X X + nodeAdv x y θdt ρ X' X'| ≤
    _ * (nodeForm x y r a X X + nodeForm x y r a X' X') at g1
  change |nodeAdv x y θdt ρ X' X - nodeAdv x y θdt ρ X X'| ≤
    _ * (nodeForm x y r a X X + nodeForm x y r a X' X') at g2
  change 0 < nodeForm x y r a X X + nodeForm x y r a X' X' at hFp
  have f1 := form_backward_le (act := act) hx hy ha hb hab hr hD hp z
  have f2 := form_backward_le (act := act) hx hy ha hb hab hr hD hp z'
  set δ := stepRatio x y N M θdt J ω η₀
  set F := nodeForm x y r a X X + nodeForm x y r a X' X' with hFd
  set Z := ∑ s, z s ^ 2 + ∑ s, z' s ^ 2 with hZ
  have f3 : (p ^ 2 + q ^ 2) * F ≤ 4 * Z := by
    rw [← hF]; unfold nodeForm; rw [hZ]; linarith
  have g1' := abs_le.mp g1
  have d1 : 0 < 1 - δ := by linarith
  have k1 : (1 - δ) * F ≤ F - (nodeAdv x y θdt ρ X X + nodeAdv x y θdt ρ X' X') := by
    linarith [g1'.2]
  have k2 : F - (nodeAdv x y θdt ρ X X + nodeAdv x y θdt ρ X' X') ≤ (1 + δ) * F := by
    linarith [g1'.1]
  have hXs := fun s hs => (h.supp s hs).1
  have hXs' := fun s hs => (h.supp s hs).2
  have hZ0 : 0 < Z := by
    refine lt_of_le_of_ne (add_nonneg (sum_nonneg fun _ _ => sq_nonneg _)
      (sum_nonneg fun _ _ => sq_nonneg _)) fun h1 => ?_
    have zz := squares_zero h1.symm
    have w1 := forward_injective hp (w := applySAE x y r a θdt ρ act X)
      (fun s hs => by simp [applySAE, hs]) fun s => by rw [← hz]; exact (zz s).1
    have w2 := forward_injective hp (w := applySAE x y r a θdt ρ act X')
      (fun s hs => by simp [applySAE, hs]) fun s => by rw [← hz']; exact (zz s).2
    have H11 := sum_applySAE (r := r) (a := a) (θdt := θdt) (ρ := ρ) (Y := X) hx hy hXs
    have H22 := sum_applySAE (r := r) (a := a) (θdt := θdt) (ρ := ρ) (Y := X') hx hy hXs'
    simp only [w1, w2, mul_zero, sum_const_zero] at H11 H22
    have := mul_pos d1 hFp
    linarith
  have w0 : 0 < p ^ 2 + q ^ 2 := by
    refine lt_of_le_of_ne (by positivity) fun h1 => ?_
    have hp0 : p = 0 := pow_eq_zero_iff two_ne_zero |>.mp (by nlinarith [sq_nonneg p, sq_nonneg q])
    have hq0 : q = 0 := pow_eq_zero_iff two_ne_zero |>.mp (by nlinarith [sq_nonneg p, sq_nonneg q])
    -- `Gᵀ z = 0` with `z = G w` and `|z|² = ⟨Gᵀ z, w⟩`
    have t1 := forward_backward (x := x) (y := y) (b := b) (act := act)
      (applySAE x y r a θdt ρ act X) z
    have t2 := forward_backward (x := x) (y := y) (b := b) (act := act)
      (applySAE x y r a θdt ρ act X') z'
    rw [← hz, b1] at t1
    rw [← hz', b2] at t2
    simp only [hp0, hq0, zero_mul, neg_zero, add_zero, sum_const_zero] at t1 t2
    have : Z = ∑ s, z s * z s + ∑ s, z' s * z' s := by
      rw [hZ]; congr 1 <;> exact sum_congr rfl fun _ _ => by ring
    linarith
  have pl : (p ^ 2 + q ^ 2) * ((1 - δ) * F) ≤ p * Z := by
    rw [hP]; exact mul_le_mul_of_nonneg_left k1 w0.le
  have pu : p * Z ≤ (p ^ 2 + q ^ 2) * ((1 + δ) * F) := by
    rw [hP]; exact mul_le_mul_of_nonneg_left k2 w0.le
  have ql : |q| * Z ≤ (p ^ 2 + q ^ 2) * (δ * F) := by
    have : |q| * Z = |q * Z| := by rw [abs_mul, abs_of_pos hZ0]
    rw [this, hQ, abs_mul, abs_of_pos w0]
    exact mul_le_mul_of_nonneg_left g2 w0.le
  refine ⟨pos_of_mul_pos_left (lt_of_lt_of_le (mul_pos w0 (mul_pos d1 hFp)) pl) hZ0.le,
    le_of_mul_le_mul_right ?_ hZ0, le_of_mul_le_mul_right ?_ hZ0⟩
  · have := mul_le_mul_of_nonneg_left f3 (by linarith : 0 ≤ 1 + δ)
    calc _ ≤ _ := pu
      _ = (1 + δ) * ((p ^ 2 + q ^ 2) * F) := by ring
      _ ≤ _ := this
      _ = _ := by ring
  · have c1 := mul_le_mul_of_nonneg_left ql d1.le
    have c2 := mul_le_mul_of_nonneg_left pl h0
    calc |q| * (1 - δ) * Z = (1 - δ) * (|q| * Z) := by ring
      _ ≤ _ := c1
      _ = δ * ((p ^ 2 + q ^ 2) * ((1 - δ) * F)) := by ring
      _ ≤ _ := c2
      _ = _ := by ring

end FSAI

/-! ### Relaxation with a complex eigenvalue -/

/-- **Relaxation with a complex eigenvalue.** The roots of `z² - (1 + m - β μ) z + m = 0`, the
characteristic polynomial of `Accelerated.step`, lie inside the unit circle if `β μ = β p + i β q` lies
inside the ellipse with center `1 + m` and semi-axes `1 + m` and `1 - m`. A positive real part is not
enough: at damping `m` near 1 the ellipse is flat. -/
theorem ellipse_stable {m P Q : ℝ} (hm0 : 0 ≤ m) (hm1 : m < 1)
    (h : (1 - m) ^ 2 * (1 + m - P) ^ 2 + (1 + m) ^ 2 * Q ^ 2 < (1 - m) ^ 2 * (1 + m) ^ 2) {z : ℂ}
    (hz : z ^ 2 - (1 + m - (P + Q * Complex.I)) * z + m = 0) : ‖z‖ < 1 := by
  by_contra hc
  have hn : 1 ≤ Complex.normSq z := by
    rw [Complex.normSq_eq_norm_sq]; nlinarith [not_lt.mp hc]
  obtain ⟨s, t⟩ := z
  rw [Complex.normSq_mk] at hn
  have hre := congrArg Complex.re hz
  have him := congrArg Complex.im hz
  simp [pow_two] at hre him
  set n := s * s + t * t with hnd
  have e1 : (1 + m - P) * n = s * (n + m) := by rw [hnd]; linear_combination (-s) * hre - t * him
  have e2 : Q * n = t * (m - n) := by rw [hnd]; linear_combination s * him - t * hre
  have k : 0 ≤ (n - 1) * (n - m ^ 2) := mul_nonneg (by linarith) (by nlinarith)
  have k1 : n * (1 + m) ^ 2 ≤ (n + m) ^ 2 := by nlinarith
  have k2 : n * (1 - m) ^ 2 ≤ (m - n) ^ 2 := by nlinarith
  have l1 := mul_le_mul_of_nonneg_left k1 (by positivity : 0 ≤ (1 - m) ^ 2 * s ^ 2)
  have l2 := mul_le_mul_of_nonneg_left k2 (by positivity : 0 ≤ (1 + m) ^ 2 * t ^ 2)
  have l3 := mul_lt_mul_of_pos_right h (by positivity : 0 < n ^ 2)
  have e3 : ((1 - m) ^ 2 * (1 + m - P) ^ 2 + (1 + m) ^ 2 * Q ^ 2) * n ^ 2 =
      (1 - m) ^ 2 * s ^ 2 * (n + m) ^ 2 + (1 + m) ^ 2 * t ^ 2 * (m - n) ^ 2 := by
    linear_combination (1 - m) ^ 2 * ((1 + m - P) * n + s * (n + m)) * e1 +
      (1 + m) ^ 2 * (Q * n + t * (m - n)) * e2
  have e4 : (1 - m) ^ 2 * (1 + m) ^ 2 * n ^ 2 = (1 - m) ^ 2 * s ^ 2 * (n * (1 + m) ^ 2) +
      (1 + m) ^ 2 * t ^ 2 * (n * (1 - m) ^ 2) := by
    rw [hnd]; ring
  linarith

/-- **Relaxation under the sector condition.** For an eigenvalue `p + i q` with `0 < p` and `|q| ≤ σ p`,
the step `β = 4 CFL² / Λ (1 + m) / 2` of `Accelerated.solver_step_stable` is stable if
`CFL² p (1 + σ² ((1 + m) / (1 - m))²) < Λ`. -/
theorem sector_step_stable {m CFL Λ p q σ : ℝ} (hm0 : 0 ≤ m) (hm1 : m < 1) (hC : 0 < CFL) (hΛ : 0 < Λ)
    (hp : 0 < p) (hq : |q| ≤ σ * p)
    (h : CFL ^ 2 * (p * (1 + σ ^ 2 * ((1 + m) / (1 - m)) ^ 2)) < Λ) {z : ℂ}
    (hz : z ^ 2 - (1 + m - (((4 * CFL ^ 2 / Λ * (1 + m) / 2 * p : ℝ) : ℂ) +
      ((4 * CFL ^ 2 / Λ * (1 + m) / 2 * q : ℝ) : ℂ) * Complex.I)) * z + m = 0) : ‖z‖ < 1 := by
  refine ellipse_stable hm0 hm1 ?_ hz
  have d : 0 < 1 - m := by linarith
  have q2 : q ^ 2 ≤ σ ^ 2 * p ^ 2 := by
    rw [← sq_abs q, ← mul_pow]; exact pow_le_pow_left₀ (abs_nonneg q) hq 2
  set t := CFL ^ 2 / Λ with ht
  have ht0 : 0 < t := by positivity
  have h1 : t * (p * ((1 - m) ^ 2 + σ ^ 2 * (1 + m) ^ 2)) < (1 - m) ^ 2 := by
    have : CFL ^ 2 * (p * (1 + σ ^ 2 * ((1 + m) / (1 - m)) ^ 2)) / Λ < 1 := (div_lt_one hΛ).mpr h
    have h2 := mul_lt_mul_of_pos_right this (by positivity : 0 < (1 - m) ^ 2)
    calc _ = CFL ^ 2 * (p * (1 + σ ^ 2 * ((1 + m) / (1 - m)) ^ 2)) / Λ * (1 - m) ^ 2 := by
          rw [ht]; field_simp
      _ < _ := by linarith
  have e : ∀ s, 4 * CFL ^ 2 / Λ * (1 + m) / 2 * s = 2 * (1 + m) * (t * s) := by
    intro s; rw [ht]; field_simp; ring
  rw [e, e]
  have k1 : 0 < 4 * (1 + m) ^ 2 * (t * p) := by positivity
  have k2 := mul_lt_mul_of_pos_left h1 k1
  have k3 := mul_le_mul_of_nonneg_left q2 (by positivity : 0 ≤ 4 * (1 + m) ^ 4 * t ^ 2)
  nlinarith

/-! ### A violated condition -/

/-- `ρg` of `advection_eigenvalue`: `0` in the west cells and `18400/261 ≈ 70.5` in the east cells. -/
noncomputable def criticalLoad : ℕ → ℕ → ℝ := fun i _ => if i = 0 then 0 else 18400 / 261

/-- **Without the condition the real part can vanish.** On two by two unit cells of viscosity 1, one of
them 4, with free-slip walls and `θΔt = 1`, the density jump `18400/261` satisfies every hypothesis of
`eigenvalue_sector` except `stepRatio < 1`, and `D⁻¹(A - E)` has the eigenvalue 0. -/
theorem critical_example :
    Bounds (fun i => (i : ℝ)) (fun i => (i : ℝ)) 1 1 stiffCell criticalLoad (18400 / 261) (1 / 2) 1 ∧
    1 < stepRatio (fun i => (i : ℝ)) (fun i => (i : ℝ)) 1 1 1 (18400 / 261) (1 / 2) 1 ∧
    ∃ u v : ℕ → ℕ → ℝ, ComplexEigenpair (fun i => (i : ℝ)) (fun i => (i : ℝ)) 1 1 ⟨1, 1, 1, 1⟩
      stiffCell stiffCell 1 criticalLoad u v (fun _ _ => 0) (fun _ _ => 0) 0 0 := by
  have c1 : ((1 : ℝ) + 2) / 2 - 2⁻¹ = 1 := by norm_num
  have c2 : (2 : ℝ) - 1 = 1 := by norm_num
  refine ⟨⟨by norm_num, by norm_num, ?_, ?_, ?_, ?_⟩, ?_,
    fun k j => if k = 1 then (if j = 0 then 168 else 6) else 0,
    fun i l => if l = 1 then (if i = 0 then 568 else 1006) else 0,
    ⟨by simp, by simp, by simp, by simp⟩, ⟨by simp, by simp, by simp, by simp⟩, ?_, ?_, ?_⟩
  · intro i _ j _; simp only [stiffCell]; split_ifs <;> norm_num
  · intro k _ l _; simp [stiffCell]
  · intro j _; simp [criticalLoad]; exact (abs_of_pos (by norm_num)).le
  · intro j hj
    interval_cases j <;> simp [faceDist, cdist, center, width] <;> norm_num
  · unfold stepRatio
    have h : (1 : ℝ) ≤ √(1 / 2 * (((1 + 1 : ℕ) : ℝ) - ((0 : ℕ) : ℝ)) ^ 2 +
        1 / 2 * ((((1 + 1 : ℕ) : ℝ) - ((0 : ℕ) : ℝ)) ^ 2 / 4)) := Real.one_le_sqrt.mpr (by norm_num)
    rw [← mul_add] at h
    simp only
    rw [lt_div_iff₀ (by norm_num)]
    linarith
  · intro k hk j hj
    right
    interval_cases k
    interval_cases j <;>
      simp [Operator.rowX, σx, τ, shear, dt, ux, vy, dxa, dxi, diagX, velDist, width, cdist, center,
        stiffCell] <;> norm_num
  · intro i hi l hl
    right
    interval_cases l
    interval_cases i <;>
      simp [Operator.rowY, σy, τ, shear, dt, ux, vy, dxa, dxi, diagY, velDist, width, cdist, center,
        stiffCell, advection, gradX, criticalLoad] <;> norm_num
  · exact .inl ⟨0, by norm_num, 0, by norm_num, .inl (by simp)⟩

end JustRelax.FSSAShift
