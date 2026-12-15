module

public import JustRelax.Stokes3D
public import JustRelax.FreeSurface

@[expose] public section

/-!
The 3D velocity operator of DYREL with the free-surface closure, in exact arithmetic, on a
tensor-product nonuniform grid of `(nx + 1) × (ny + 1) × (nz + 1)` cells whose top layer is
`l = nz`.

`pairing` is the weighted sum of the test velocities against the momentum residuals of
`compute_DR_residual_update_V!` for given cell and edge stresses (`pairing_eq`). The closure
supplies the stresses: every cell has the deviatoric stress `2η (e - ∇·V/3)` and the penalty
`γ ∇·V`; the top cells also carry `P_top = τzz + ρg dt Vz_top` (`ρgdt = ρg dt`, the homogeneous
part of the load); the top velocity makes the top cells divergence-free; the side walls are free
slip and the surface carries no shear stress; the bottom wall stress is `κ` times the adjacent
velocity (`κ = 0` free slip, `κ > 0` no slip). Under these conditions the pairing is `-energy`
(`closure_pairing`), a form that is symmetric (`energy_symm`), nonnegative (`energy_nonneg`) and
zero only for the zero velocity field (`energy_eq_zero`).

`FreeSurface.dyrel_nodes_stable` turns these properties into convergence of DYREL with per-node
pseudo-time steps.
-/
namespace JustRelax.FreeSurface3D

open JustRelax.Grid JustRelax.Stokes3D JustRelax.FreeSurface Finset

variable {x y z : ℕ → ℝ} {nx ny nz : ℕ}

/-- Normal strain rates of cell `(i, j, l)`. -/
noncomputable def ex (x : ℕ → ℝ) (u : ℕ → ℕ → ℕ → ℝ) (i j l : ℕ) : ℝ := dxi x (fun a => u a j l) i
noncomputable def ey (y : ℕ → ℝ) (v : ℕ → ℕ → ℕ → ℝ) (i j l : ℕ) : ℝ := dxi y (fun a => v i a l) j
noncomputable def ez (z : ℕ → ℝ) (w : ℕ → ℕ → ℕ → ℝ) (i j l : ℕ) : ℝ := dxi z (fun a => w i j a) l

/-- Shear rates of the interior edges `(k + 1, q + 1, ·)`. -/
noncomputable def gxy (x y : ℕ → ℝ) (u v : ℕ → ℕ → ℕ → ℝ) (k q l : ℕ) : ℝ :=
  dxa y (fun b => u (k + 1) b l) q + dxa x (fun a => v a (q + 1) l) k
noncomputable def gxz (x z : ℕ → ℝ) (u w : ℕ → ℕ → ℕ → ℝ) (k j q : ℕ) : ℝ :=
  dxa z (fun b => u (k + 1) j b) q + dxa x (fun a => w a j (q + 1)) k
noncomputable def gyz (y z : ℕ → ℝ) (v w : ℕ → ℕ → ℕ → ℝ) (i k q : ℕ) : ℝ :=
  dxa z (fun b => v i (k + 1) b) q + dxa y (fun a => w i a (q + 1)) k

/-- Weighted sum of the test velocities `u v w` against the momentum residuals of the stresses. -/
noncomputable def pairing (x y z : ℕ → ℝ) (nx ny nz : ℕ)
    (u v w sxx syy szz txy txz tyz : ℕ → ℕ → ℕ → ℝ) : ℝ :=
  ∑ k ∈ range nx, ∑ j ∈ range (ny + 1), ∑ l ∈ range (nz + 1),
      cdist x k * width y j * width z l * u (k + 1) j l *
        (dxa x (fun a => sxx a j l) k + dxi y (fun b => txy (k + 1) b l) j +
          dxi z (fun b => txz (k + 1) j b) l) +
    ∑ i ∈ range (nx + 1), ∑ m ∈ range ny, ∑ l ∈ range (nz + 1),
      width x i * cdist y m * width z l * v i (m + 1) l *
        (dxa y (fun a => syy i a l) m + dxi x (fun a => txy a (m + 1) l) i +
          dxi z (fun b => tyz i (m + 1) b) l) +
    ∑ i ∈ range (nx + 1), ∑ j ∈ range (ny + 1), ∑ q ∈ range nz,
      width x i * width y j * cdist z q * w i j (q + 1) *
        (dxa z (fun a => szz i j a) q + dxi x (fun a => txz a j (q + 1)) i +
          dxi y (fun a => tyz i a (q + 1)) j)

/-- Summation by parts of the whole operator: cell terms, the top boundary term of the `Vz` rows,
and the three edge families with their wall terms. -/
theorem pairing_eq (hx : StrictNodes x (nx + 1)) (hy : StrictNodes y (ny + 1))
    (hz : StrictNodes z (nz + 1)) (u v w sxx syy szz txy txz tyz : ℕ → ℕ → ℕ → ℝ)
    (hu : ∀ j l, u 0 j l = 0 ∧ u (nx + 1) j l = 0) (hv : ∀ i l, v i 0 l = 0 ∧ v i (ny + 1) l = 0)
    (hw : ∀ i j, w i j 0 = 0) :
    pairing x y z nx ny nz u v w sxx syy szz txy txz tyz =
      -∑ i ∈ range (nx + 1), ∑ j ∈ range (ny + 1), ∑ l ∈ range (nz + 1),
          width x i * width y j * width z l * dxi x (fun a => u a j l) i * sxx i j l -
        ∑ i ∈ range (nx + 1), ∑ j ∈ range (ny + 1), ∑ l ∈ range (nz + 1),
          width x i * width y j * width z l * dxi y (fun a => v i a l) j * syy i j l +
        (∑ i ∈ range (nx + 1), ∑ j ∈ range (ny + 1),
            width x i * width y j * w i j (nz + 1) * szz i j nz -
          ∑ i ∈ range (nx + 1), ∑ j ∈ range (ny + 1), ∑ l ∈ range (nz + 1),
            width x i * width y j * width z l * dxi z (fun a => w i j a) l * szz i j l) +
        ∑ l ∈ range (nz + 1), width z l *
          (-∑ k ∈ range nx, ∑ q ∈ range ny, cdist x k * cdist y q * txy (k + 1) (q + 1) l *
              (dxa y (fun b => u (k + 1) b l) q + dxa x (fun a => v a (q + 1) l) k) +
            ∑ k ∈ range nx, cdist x k *
              (txy (k + 1) (ny + 1) l * u (k + 1) ny l - txy (k + 1) 0 l * u (k + 1) 0 l) +
            ∑ q ∈ range ny, cdist y q *
              (txy (nx + 1) (q + 1) l * v nx (q + 1) l - txy 0 (q + 1) l * v 0 (q + 1) l)) +
        ∑ j ∈ range (ny + 1), width y j *
          (-∑ k ∈ range nx, ∑ q ∈ range nz, cdist x k * cdist z q * txz (k + 1) j (q + 1) *
              (dxa z (fun b => u (k + 1) j b) q + dxa x (fun a => w a j (q + 1)) k) +
            ∑ k ∈ range nx, cdist x k *
              (txz (k + 1) j (nz + 1) * u (k + 1) j nz - txz (k + 1) j 0 * u (k + 1) j 0) +
            ∑ q ∈ range nz, cdist z q *
              (txz (nx + 1) j (q + 1) * w nx j (q + 1) - txz 0 j (q + 1) * w 0 j (q + 1))) +
        ∑ i ∈ range (nx + 1), width x i *
          (-∑ k ∈ range ny, ∑ q ∈ range nz, cdist y k * cdist z q * tyz i (k + 1) (q + 1) *
              (dxa z (fun b => v i (k + 1) b) q + dxa y (fun a => w i a (q + 1)) k) +
            ∑ k ∈ range ny, cdist y k *
              (tyz i (k + 1) (nz + 1) * v i (k + 1) nz - tyz i (k + 1) 0 * v i (k + 1) 0) +
            ∑ q ∈ range nz, cdist z q *
              (tyz i (ny + 1) (q + 1) * w i ny (q + 1) - tyz i 0 (q + 1) * w i 0 (q + 1))) := by
  have h1 := normal_x (y := y) (z := z) (ny := ny) (nz := nz) hx u sxx hu
  have h2 := normal_y (x := x) (z := z) (nx := nx) (nz := nz) hy v syy hv
  have h3 := normal_z (x := x) (y := y) (nx := nx) (ny := ny) hz w szz hw
  have h4 := shear_xy (z := z) (nz := nz) hx hy u v txy
  have h5 := shear_xz (y := y) (ny := ny) hx hz u w txz
  have h6 := shear_yz (x := x) (nx := nx) hy hz v w tyz
  unfold pairing
  simp only [mul_add, Finset.sum_add_distrib] at h1 h2 h3 h4 h5 h6 ⊢
  linear_combination h1 + h2 + h3 + h4 + h5 + h6

/-! ### The closure -/

/-- Energy form of the closure operator: cells, top load, edges and bottom wall. -/
noncomputable def energy (x y z : ℕ → ℝ) (nx ny nz : ℕ) (η γ ηxy ηxz ηyz κx κy : ℕ → ℕ → ℕ → ℝ)
    (ρgdt : ℕ → ℕ → ℝ) (u v w u' v' w' : ℕ → ℕ → ℕ → ℝ) : ℝ :=
  ∑ i ∈ range (nx + 1), ∑ j ∈ range (ny + 1), ∑ l ∈ range (nz + 1),
      width x i * width y j * width z l *
        cellForm (η i j l) (γ i j l) (ex x u i j l) (ey y v i j l) (ez z w i j l)
          (ex x u' i j l) (ey y v' i j l) (ez z w' i j l) +
    ∑ i ∈ range (nx + 1), ∑ j ∈ range (ny + 1),
      width x i * width y j * ρgdt i j * w i j (nz + 1) * w' i j (nz + 1) +
    ∑ l ∈ range (nz + 1), width z l * ∑ k ∈ range nx, ∑ q ∈ range ny,
      cdist x k * cdist y q * ηxy (k + 1) (q + 1) l * gxy x y u v k q l * gxy x y u' v' k q l +
    ∑ j ∈ range (ny + 1), width y j * ∑ k ∈ range nx, ∑ q ∈ range nz,
      cdist x k * cdist z q * ηxz (k + 1) j (q + 1) * gxz x z u w k j q * gxz x z u' w' k j q +
    ∑ i ∈ range (nx + 1), width x i * ∑ k ∈ range ny, ∑ q ∈ range nz,
      cdist y k * cdist z q * ηyz i (k + 1) (q + 1) * gyz y z v w i k q * gyz y z v' w' i k q +
    ∑ j ∈ range (ny + 1), width y j * ∑ k ∈ range nx,
      cdist x k * κx (k + 1) j 0 * u (k + 1) j 0 * u' (k + 1) j 0 +
    ∑ i ∈ range (nx + 1), width x i * ∑ k ∈ range ny,
      cdist y k * κy i (k + 1) 0 * v i (k + 1) 0 * v' i (k + 1) 0

theorem energy_symm (η γ ηxy ηxz ηyz κx κy : ℕ → ℕ → ℕ → ℝ) (ρgdt : ℕ → ℕ → ℝ)
    (u v w u' v' w' : ℕ → ℕ → ℕ → ℝ) :
    energy x y z nx ny nz η γ ηxy ηxz ηyz κx κy ρgdt u v w u' v' w' =
      energy x y z nx ny nz η γ ηxy ηxz ηyz κx κy ρgdt u' v' w' u v w := by
  unfold energy
  simp_rw [cellForm_symm (η _ _ _) (γ _ _ _) (ex x u _ _ _)]
  congr 1; congr 1; congr 1; congr 1; congr 1; congr 1
  all_goals first
    | (refine Finset.sum_congr rfl fun _ _ => ?_; congr 1;
       refine Finset.sum_congr rfl fun _ _ => ?_; refine Finset.sum_congr rfl fun _ _ => ?_; ring)
    | (refine Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => ?_; ring)
    | (refine Finset.sum_congr rfl fun _ _ => ?_; congr 1;
       refine Finset.sum_congr rfl fun _ _ => ?_; ring)

/-- Cell term of the pairing for the stress `2η (e - d/3) + γ d - Ph`. -/
theorem cell_pairing (η γ Ph e1 e2 e3 d1 d2 d3 : ℝ) :
    d1 * (2 * η * (e1 - (e1 + e2 + e3) / 3) + γ * (e1 + e2 + e3) - Ph) +
      d2 * (2 * η * (e2 - (e1 + e2 + e3) / 3) + γ * (e1 + e2 + e3) - Ph) +
      d3 * (2 * η * (e3 - (e1 + e2 + e3) / 3) + γ * (e1 + e2 + e3) - Ph) =
      cellForm η γ e1 e2 e3 d1 d2 d3 - Ph * (d1 + d2 + d3) := by
  unfold cellForm; ring

/-- One edge family, summed over its passive axis `o`: interior edges carry `η g`, the side
walls and the top carry no stress and the bottom stress is `κ U`. -/
theorem edge_family {O N M : ℕ} {wO wA wB : ℕ → ℝ} {t η g g' : ℕ → ℕ → ℕ → ℝ}
    {A B C D κ U : ℕ → ℕ → ℝ}
    (ht : ∀ o k q, k < N → q < M → t o (k + 1) (q + 1) = η o (k + 1) (q + 1) * g o k q)
    (hs : ∀ o q, q < M → t o 0 (q + 1) = 0 ∧ t o (N + 1) (q + 1) = 0)
    (hb : ∀ o k, k < N → t o (k + 1) (M + 1) = 0 ∧ t o (k + 1) 0 = κ o k * U o k) :
    ∑ o ∈ range O, wO o *
        (-∑ k ∈ range N, ∑ q ∈ range M, wA k * wB q * t o (k + 1) (q + 1) * g' o k q +
          ∑ k ∈ range N, wA k * (t o (k + 1) (M + 1) * A o k - t o (k + 1) 0 * B o k) +
          ∑ q ∈ range M, wB q * (t o (N + 1) (q + 1) * C o q - t o 0 (q + 1) * D o q)) =
      -∑ o ∈ range O, wO o * ∑ k ∈ range N, ∑ q ∈ range M,
          wA k * wB q * η o (k + 1) (q + 1) * g o k q * g' o k q -
        ∑ o ∈ range O, wO o * ∑ k ∈ range N, wA k * κ o k * U o k * B o k := by
  rw [← sum_neg_distrib, ← sum_sub_distrib]
  refine sum_congr rfl fun o _ => ?_
  have h1 : ∑ k ∈ range N, wA k * (t o (k + 1) (M + 1) * A o k - t o (k + 1) 0 * B o k) =
      -∑ k ∈ range N, wA k * κ o k * U o k * B o k := by
    rw [← sum_neg_distrib]
    exact sum_congr rfl fun k hk => by rw [(hb o k (mem_range.mp hk)).1, (hb o k (mem_range.mp hk)).2]; ring
  have h2 : ∑ q ∈ range M, wB q * (t o (N + 1) (q + 1) * C o q - t o 0 (q + 1) * D o q) = 0 :=
    sum_eq_zero fun q hq => by rw [(hs o q (mem_range.mp hq)).1, (hs o q (mem_range.mp hq)).2]; ring
  have h3 : ∑ k ∈ range N, ∑ q ∈ range M, wA k * wB q * t o (k + 1) (q + 1) * g' o k q =
      ∑ k ∈ range N, ∑ q ∈ range M, wA k * wB q * η o (k + 1) (q + 1) * g o k q * g' o k q :=
    sum_congr rfl fun k hk => sum_congr rfl fun q hq => by
      rw [ht o k q (mem_range.mp hk) (mem_range.mp hq)]; ring
  rw [h1, h2, h3]; ring

/-- The closure operator is the negative gradient of `energy`: for the closure stresses of
`(u, v, w)` the pairing with any test field `(u', v', w')` that also satisfies the walls and the
closure is `-energy`. `Ph` is the pressure the closure writes, zero below the top layer and
`τzz + ρg dt Vz_top` in it. -/
theorem closure_pairing (hx : StrictNodes x (nx + 1)) (hy : StrictNodes y (ny + 1))
    (hz : StrictNodes z (nz + 1))
    (η γ ηxy ηxz ηyz κx κy Ph sxx syy szz txy txz tyz : ℕ → ℕ → ℕ → ℝ) (ρgdt : ℕ → ℕ → ℝ)
    (u v w u' v' w' : ℕ → ℕ → ℕ → ℝ)
    (hu' : ∀ j l, u' 0 j l = 0 ∧ u' (nx + 1) j l = 0)
    (hv' : ∀ i l, v' i 0 l = 0 ∧ v' i (ny + 1) l = 0) (hw' : ∀ i j, w' i j 0 = 0)
    (hc : ∀ i j, ex x u i j nz + ey y v i j nz + ez z w i j nz = 0)
    (hc' : ∀ i j, ex x u' i j nz + ey y v' i j nz + ez z w' i j nz = 0)
    (hsxx : ∀ i j l, sxx i j l = 2 * η i j l * (ex x u i j l -
      (ex x u i j l + ey y v i j l + ez z w i j l) / 3) +
      γ i j l * (ex x u i j l + ey y v i j l + ez z w i j l) - Ph i j l)
    (hsyy : ∀ i j l, syy i j l = 2 * η i j l * (ey y v i j l -
      (ex x u i j l + ey y v i j l + ez z w i j l) / 3) +
      γ i j l * (ex x u i j l + ey y v i j l + ez z w i j l) - Ph i j l)
    (hszz : ∀ i j l, szz i j l = 2 * η i j l * (ez z w i j l -
      (ex x u i j l + ey y v i j l + ez z w i j l) / 3) +
      γ i j l * (ex x u i j l + ey y v i j l + ez z w i j l) - Ph i j l)
    (hPh : ∀ i j l, l < nz → Ph i j l = 0)
    (hPt : ∀ i j, Ph i j nz = 2 * η i j nz * (ez z w i j nz -
      (ex x u i j nz + ey y v i j nz + ez z w i j nz) / 3) + ρgdt i j * w i j (nz + 1))
    (htxy : ∀ k q l, k < nx → q < ny → txy (k + 1) (q + 1) l = ηxy (k + 1) (q + 1) l * gxy x y u v k q l)
    (htxy_y : ∀ k l, k < nx → txy (k + 1) 0 l = 0 ∧ txy (k + 1) (ny + 1) l = 0)
    (htxy_x : ∀ q l, q < ny → txy 0 (q + 1) l = 0 ∧ txy (nx + 1) (q + 1) l = 0)
    (htxz : ∀ k j q, k < nx → q < nz → txz (k + 1) j (q + 1) = ηxz (k + 1) j (q + 1) * gxz x z u w k j q)
    (htxz_x : ∀ j q, q < nz → txz 0 j (q + 1) = 0 ∧ txz (nx + 1) j (q + 1) = 0)
    (htxz_z : ∀ k j, k < nx → txz (k + 1) j (nz + 1) = 0 ∧ txz (k + 1) j 0 = κx (k + 1) j 0 * u (k + 1) j 0)
    (htyz : ∀ i k q, k < ny → q < nz → tyz i (k + 1) (q + 1) = ηyz i (k + 1) (q + 1) * gyz y z v w i k q)
    (htyz_y : ∀ i q, q < nz → tyz i 0 (q + 1) = 0 ∧ tyz i (ny + 1) (q + 1) = 0)
    (htyz_z : ∀ i k, k < ny → tyz i (k + 1) (nz + 1) = 0 ∧ tyz i (k + 1) 0 = κy i (k + 1) 0 * v i (k + 1) 0) :
    pairing x y z nx ny nz u' v' w' sxx syy szz txy txz tyz =
      -energy x y z nx ny nz η γ ηxy ηxz ηyz κx κy ρgdt u v w u' v' w' := by
  rw [pairing_eq hx hy hz u' v' w' sxx syy szz txy txz tyz hu' hv' hw']
  unfold energy
  simp only [ex, ey, ez, gxy, gxz, gyz] at *
  have hcell : ∑ i ∈ range (nx + 1), ∑ j ∈ range (ny + 1), ∑ l ∈ range (nz + 1),
        width x i * width y j * width z l * dxi x (fun a => u' a j l) i * sxx i j l +
      ∑ i ∈ range (nx + 1), ∑ j ∈ range (ny + 1), ∑ l ∈ range (nz + 1),
        width x i * width y j * width z l * dxi y (fun a => v' i a l) j * syy i j l +
      ∑ i ∈ range (nx + 1), ∑ j ∈ range (ny + 1), ∑ l ∈ range (nz + 1),
        width x i * width y j * width z l * dxi z (fun a => w' i j a) l * szz i j l =
      ∑ i ∈ range (nx + 1), ∑ j ∈ range (ny + 1), ∑ l ∈ range (nz + 1),
        width x i * width y j * width z l *
          cellForm (η i j l) (γ i j l) (dxi x (fun a => u a j l) i) (dxi y (fun a => v i a l) j)
            (dxi z (fun a => w i j a) l) (dxi x (fun a => u' a j l) i)
            (dxi y (fun a => v' i a l) j) (dxi z (fun a => w' i j a) l) := by
    rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun l hl => ?_
    have hP : Ph i j l * (dxi x (fun a => u' a j l) i + dxi y (fun a => v' i a l) j +
        dxi z (fun a => w' i j a) l) = 0 := by
      rcases Nat.lt_succ_iff_lt_or_eq.mp (Finset.mem_range.mp hl) with h | h
      · rw [hPh i j l h, zero_mul]
      · subst h; rw [hc' i j, mul_zero]
    have hcp := cell_pairing (η i j l) (γ i j l) (Ph i j l) (dxi x (fun a => u a j l) i)
      (dxi y (fun a => v i a l) j) (dxi z (fun a => w i j a) l) (dxi x (fun a => u' a j l) i)
      (dxi y (fun a => v' i a l) j) (dxi z (fun a => w' i j a) l)
    rw [hsxx, hsyy, hszz]
    linear_combination (width x i * width y j * width z l) * hcp -
      (width x i * width y j * width z l) * hP
  have hB : ∑ i ∈ range (nx + 1), ∑ j ∈ range (ny + 1),
        width x i * width y j * w' i j (nz + 1) * szz i j nz =
      -∑ i ∈ range (nx + 1), ∑ j ∈ range (ny + 1),
        width x i * width y j * ρgdt i j * w i j (nz + 1) * w' i j (nz + 1) := by
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [hszz, hPt]
    linear_combination (width x i * width y j * w' i j (nz + 1) * γ i j nz) * hc i j
  have hXY := edge_family (O := nz + 1) (wO := width z) (wA := cdist x) (wB := cdist y)
    (t := fun l a b => txy a b l) (η := fun l a b => ηxy a b l)
    (g := fun l k q => gxy x y u v k q l) (g' := fun l k q => gxy x y u' v' k q l)
    (A := fun l k => u' (k + 1) ny l) (B := fun l k => u' (k + 1) 0 l)
    (C := fun l q => v' nx (q + 1) l) (D := fun l q => v' 0 (q + 1) l)
    (κ := fun _ _ => 0) (U := fun _ _ => 0) (fun l k q hk hq => htxy k q l hk hq)
    (fun l q hq => htxy_x q l hq) (fun l k hk => ⟨(htxy_y k l hk).2, by simp [(htxy_y k l hk).1]⟩)
  have hXZ := edge_family (O := ny + 1) (wO := width y) (wA := cdist x) (wB := cdist z)
    (t := fun j a b => txz a j b) (η := fun j a b => ηxz a j b)
    (g := fun j k q => gxz x z u w k j q) (g' := fun j k q => gxz x z u' w' k j q)
    (A := fun j k => u' (k + 1) j nz) (B := fun j k => u' (k + 1) j 0)
    (C := fun j q => w' nx j (q + 1)) (D := fun j q => w' 0 j (q + 1))
    (κ := fun j k => κx (k + 1) j 0) (U := fun j k => u (k + 1) j 0)
    (fun j k q hk hq => htxz k j q hk hq) (fun j q hq => htxz_x j q hq) (fun j k hk => htxz_z k j hk)
  have hYZ := edge_family (O := nx + 1) (wO := width x) (wA := cdist y) (wB := cdist z) (t := tyz) (η := ηyz)
    (g := fun i k q => gyz y z v w i k q) (g' := fun i k q => gyz y z v' w' i k q)
    (A := fun i k => v' i (k + 1) nz) (B := fun i k => v' i (k + 1) 0)
    (C := fun i q => w' i ny (q + 1)) (D := fun i q => w' i 0 (q + 1))
    (κ := fun i k => κy i (k + 1) 0) (U := fun i k => v i (k + 1) 0) htyz htyz_y htyz_z
  simp only [gxy, gxz, gyz, mul_zero, zero_mul, sum_const_zero, sub_zero] at hXY hXZ hYZ
  linear_combination (-1 : ℝ) * hcell + hB + hXY + hXZ + hYZ

private theorem nn4 {a b c d : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (hc : 0 ≤ c) : 0 ≤ a * b * c * d * d := by
  have := mul_nonneg (mul_nonneg (mul_nonneg ha hb) hc) (mul_self_nonneg d); linarith

private theorem nn3 {a b d : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ a * b * d * d := by
  have := mul_nonneg (mul_nonneg ha hb) (mul_self_nonneg d); linarith

theorem energy_nonneg (hx : StrictNodes x (nx + 1)) (hy : StrictNodes y (ny + 1))
    (hz : StrictNodes z (nz + 1)) {η γ ηxy ηxz ηyz κx κy : ℕ → ℕ → ℕ → ℝ} {ρgdt : ℕ → ℕ → ℝ}
    (hη : ∀ i j l, 0 ≤ η i j l) (hγ : ∀ i j l, 0 ≤ γ i j l) (hxy : ∀ i j l, 0 ≤ ηxy i j l)
    (hxz : ∀ i j l, 0 ≤ ηxz i j l) (hyz : ∀ i j l, 0 ≤ ηyz i j l) (hκx : ∀ i j l, 0 ≤ κx i j l)
    (hκy : ∀ i j l, 0 ≤ κy i j l) (hρ : ∀ i j, 0 ≤ ρgdt i j) (u v w : ℕ → ℕ → ℕ → ℝ) :
    0 ≤ energy x y z nx ny nz η γ ηxy ηxz ηyz κx κy ρgdt u v w u v w := by
  have wx := fun i (h : i ∈ range (nx + 1)) => (width_pos hx (mem_range.mp h)).le
  have wy := fun j (h : j ∈ range (ny + 1)) => (width_pos hy (mem_range.mp h)).le
  have wz := fun l (h : l ∈ range (nz + 1)) => (width_pos hz (mem_range.mp h)).le
  have cx := fun k (h : k ∈ range nx) => (cdist_pos hx (by simpa using mem_range.mp h)).le
  have cy := fun k (h : k ∈ range ny) => (cdist_pos hy (by simpa using mem_range.mp h)).le
  have cz := fun k (h : k ∈ range nz) => (cdist_pos hz (by simpa using mem_range.mp h)).le
  unfold energy
  refine add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg ?_ ?_) ?_) ?_) ?_) ?_) ?_
  · exact sum_nonneg fun i hi => sum_nonneg fun j hj => sum_nonneg fun l hl =>
      mul_nonneg (mul_nonneg (mul_nonneg (wx i hi) (wy j hj)) (wz l hl)) (cellForm_nonneg (hη ..) (hγ ..) ..)
  · exact sum_nonneg fun i hi => sum_nonneg fun j hj => nn4 (wx i hi) (wy j hj) (hρ ..)
  · exact sum_nonneg fun l hl => mul_nonneg (wz l hl) <| sum_nonneg fun k hk => sum_nonneg fun q hq =>
      nn4 (cx k hk) (cy q hq) (hxy ..)
  · exact sum_nonneg fun j hj => mul_nonneg (wy j hj) <| sum_nonneg fun k hk => sum_nonneg fun q hq =>
      nn4 (cx k hk) (cz q hq) (hxz ..)
  · exact sum_nonneg fun i hi => mul_nonneg (wx i hi) <| sum_nonneg fun k hk => sum_nonneg fun q hq =>
      nn4 (cy k hk) (cz q hq) (hyz ..)
  · exact sum_nonneg fun j hj => mul_nonneg (wy j hj) <| sum_nonneg fun k hk =>
      nn3 (cx k hk) (hκx ..)
  · exact sum_nonneg fun i hi => mul_nonneg (wx i hi) <| sum_nonneg fun k hk =>
      nn3 (cy k hk) (hκy ..)

theorem cellForm_eq_zero {η γ e1 e2 e3 : ℝ} (hη : 0 < η) (hγ : 0 < γ)
    (h : cellForm η γ e1 e2 e3 e1 e2 e3 = 0) : e1 = 0 ∧ e2 = 0 ∧ e3 = 0 := by
  unfold cellForm at h
  have hdev : 0 ≤ e1 * e1 + e2 * e2 + e3 * e3 - (e1 + e2 + e3) * (e1 + e2 + e3) / 3 := by
    nlinarith [sq_nonneg (e1 - e2), sq_nonneg (e2 - e3), sq_nonneg (e1 - e3)]
  have h1 := mul_nonneg (mul_nonneg zero_le_two hη.le) hdev
  have h2 := mul_nonneg hγ.le (mul_self_nonneg (e1 + e2 + e3))
  have hd := (mul_eq_zero.mp (by linarith : 2 * η * (e1 * e1 + e2 * e2 + e3 * e3 -
    (e1 + e2 + e3) * (e1 + e2 + e3) / 3) = 0)).resolve_left (by positivity)
  have hs := (mul_eq_zero.mp (by linarith : γ * ((e1 + e2 + e3) * (e1 + e2 + e3)) = 0)).resolve_left hγ.ne'
  have hsq : e1 * e1 + e2 * e2 + e3 * e3 = 0 := by linarith
  refine ⟨mul_self_eq_zero.mp ?_, mul_self_eq_zero.mp ?_, mul_self_eq_zero.mp ?_⟩ <;>
    nlinarith [mul_self_nonneg e1, mul_self_nonneg e2, mul_self_nonneg e3]

/-- A node field with `f 0 = 0` and zero differences on the first `n + 1` cells vanishes. -/
theorem zero_of_dxi {X : ℕ → ℝ} {n : ℕ} (hX : StrictNodes X (n + 1)) {f : ℕ → ℝ} (h0 : f 0 = 0)
    (h : ∀ i < n + 1, dxi X f i = 0) : ∀ i ≤ n + 1, f i = 0 := by
  intro i hi
  induction i with
  | zero => exact h0
  | succ i ih =>
    have := width_mul_dxi hX f (show i < n + 1 by omega)
    rw [h i (by omega), mul_zero, ih (by omega)] at this
    linarith

/-- The closure operator has no zero-energy mode: with `η, γ > 0` a field that satisfies the walls
and has zero energy vanishes on every velocity node. -/
theorem energy_eq_zero (hx : StrictNodes x (nx + 1)) (hy : StrictNodes y (ny + 1))
    (hz : StrictNodes z (nz + 1)) {η γ ηxy ηxz ηyz κx κy : ℕ → ℕ → ℕ → ℝ} {ρgdt : ℕ → ℕ → ℝ}
    (hη : ∀ i j l, 0 < η i j l) (hγ : ∀ i j l, 0 < γ i j l) (hxy : ∀ i j l, 0 ≤ ηxy i j l)
    (hxz : ∀ i j l, 0 ≤ ηxz i j l) (hyz : ∀ i j l, 0 ≤ ηyz i j l) (hκx : ∀ i j l, 0 ≤ κx i j l)
    (hκy : ∀ i j l, 0 ≤ κy i j l) (hρ : ∀ i j, 0 ≤ ρgdt i j) {u v w : ℕ → ℕ → ℕ → ℝ}
    (hu : ∀ j l, u 0 j l = 0) (hv : ∀ i l, v i 0 l = 0) (hw : ∀ i j, w i j 0 = 0)
    (h : energy x y z nx ny nz η γ ηxy ηxz ηyz κx κy ρgdt u v w u v w = 0) :
    (∀ i ≤ nx + 1, ∀ j < ny + 1, ∀ l < nz + 1, u i j l = 0) ∧
      (∀ i < nx + 1, ∀ j ≤ ny + 1, ∀ l < nz + 1, v i j l = 0) ∧
      (∀ i < nx + 1, ∀ j < ny + 1, ∀ l ≤ nz + 1, w i j l = 0) := by
  set F := fun i j l => width x i * width y j * width z l *
    cellForm (η i j l) (γ i j l) (ex x u i j l) (ey y v i j l) (ez z w i j l)
      (ex x u i j l) (ey y v i j l) (ez z w i j l)
  have hF : ∀ i ∈ range (nx + 1), ∀ j ∈ range (ny + 1), ∀ l ∈ range (nz + 1), 0 ≤ F i j l :=
    fun i hi j hj l hl => by
      have := width_pos hx (mem_range.mp hi); have := width_pos hy (mem_range.mp hj)
      have := width_pos hz (mem_range.mp hl)
      exact mul_nonneg (by positivity) (cellForm_nonneg (hη i j l).le (hγ i j l).le ..)
  have hrest := energy_nonneg (η := fun _ _ _ => 0) (γ := fun _ _ _ => 0) hx hy hz
    (fun _ _ _ => le_rfl) (fun _ _ _ => le_rfl) hxy hxz hyz hκx hκy hρ u v w
  have hsplit : energy x y z nx ny nz η γ ηxy ηxz ηyz κx κy ρgdt u v w u v w =
      ∑ i ∈ range (nx + 1), ∑ j ∈ range (ny + 1), ∑ l ∈ range (nz + 1), F i j l +
      energy x y z nx ny nz (fun _ _ _ => 0) (fun _ _ _ => 0) ηxy ηxz ηyz κx κy ρgdt u v w u v w := by
    unfold energy; simp only [F, cellForm, zero_mul, mul_zero, add_zero, sum_const_zero, zero_add]; ring
  have hC : ∑ i ∈ range (nx + 1), ∑ j ∈ range (ny + 1), ∑ l ∈ range (nz + 1), F i j l = 0 :=
    le_antisymm (by linarith) (sum_nonneg fun i hi => sum_nonneg fun j hj => sum_nonneg (hF i hi j hj))
  have hcell : ∀ i < nx + 1, ∀ j < ny + 1, ∀ l < nz + 1,
      ex x u i j l = 0 ∧ ey y v i j l = 0 ∧ ez z w i j l = 0 := by
    intro i hi j hj l hl
    have hi' := mem_range.mpr hi; have hj' := mem_range.mpr hj; have hl' := mem_range.mpr hl
    have h1 := (sum_eq_zero_iff_of_nonneg fun i hi => sum_nonneg fun j hj =>
      sum_nonneg (hF i hi j hj)).mp hC i hi'
    have h2 := (sum_eq_zero_iff_of_nonneg fun j hj => sum_nonneg (hF i hi' j hj)).mp h1 j hj'
    have h3 := (sum_eq_zero_iff_of_nonneg (hF i hi' j hj')).mp h2 l hl'
    have hw3 : 0 < width x i * width y j * width z l := by
      have := width_pos hx hi; have := width_pos hy hj; have := width_pos hz hl; positivity
    exact cellForm_eq_zero (hη i j l) (hγ i j l) ((mul_eq_zero.mp h3).resolve_left hw3.ne')
  refine ⟨fun i hi j hj l hl => zero_of_dxi hx (hu j l) (fun i hi => (hcell i hi j hj l hl).1) i hi,
    fun i hi j hj l hl => zero_of_dxi hy (hv i l) (fun j hj => (hcell i hi j hj l hl).2.1) j hj,
    fun i hi j hj l hl => zero_of_dxi hz (hw i j) (fun l hl => (hcell i hi j hj l hl).2.2) l hl⟩

end JustRelax.FreeSurface3D
