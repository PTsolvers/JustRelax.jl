module

public import JustRelax.FSAI
public import JustRelax.Accelerated
public import Mathlib.Analysis.Normed.Algebra.GelfandFormula
public import Mathlib.Analysis.Matrix.Normed

@[expose] public section

/-!
# Mirror symmetry of the momentum iteration

`P` is a reflection of the velocity nodes: `P² = 1` and `Pᵀ = P`. The mirror `x ↦ -x` also changes
the sign of the normal velocity component, so `P` is a signed permutation (`signedPerm`), not a
permutation. A problem is mirror symmetric when `P` commutes with the operator `A` and fixes the
load `f`. A vector is symmetric when `P x = x` and antisymmetric when `P x = -x`.

* `run_symmetric`, `jacobi_symmetric`: if the preconditioner `M` commutes with `P`, all iterates of
  a symmetric start stay symmetric, for any sequence of damping coefficients.
* `antisymmetric_orthogonal`, `symmetric_rate`, `symmetric_converges`, `jacobi_symmetric_converges`,
  `rayleigh_symmetric`: from a symmetric start the iteration sees the eigenvalues of `M A` with a
  symmetric eigenvector only.
* `avg_commute`, `avg_posDef`, `avg_quad_le`: the mirror average `½ (M + P M P)`.
* `fsai_breaks_symmetry`: on 2 by 2 nodes the factor with west and south neighbors does not commute
  with the mirror.
* `chain_reflect`: with one neighbor per row, as on a line, it does.

The statements are in exact arithmetic, for a linear operator and coefficients of the diagonal
matrices `D`, `dτ` that are themselves mirror symmetric.
-/

namespace JustRelax.MirrorSymmetry

open Matrix Filter Topology

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- A symmetric involution. -/
structure IsReflection (P : Matrix n n ℝ) : Prop where
  sq : P * P = 1
  symm : Pᵀ = P

/-- `(P x) i = ε i x (σ i)`. -/
def signedPerm (σ : n → n) (ε : n → ℝ) : Matrix n n ℝ := of fun i j => if j = σ i then ε i else 0

theorem signedPerm_mulVec (σ : n → n) (ε x : n → ℝ) (i : n) :
    (signedPerm σ ε *ᵥ x) i = ε i * x (σ i) := by
  simp [signedPerm, mulVec, dotProduct]

/-- An involution of the nodes with signs `±1` that agree on mirrored nodes is a reflection. -/
theorem signedPerm_isReflection {σ : n → n} {ε : n → ℝ} (hσ : ∀ i, σ (σ i) = i)
    (hε : ∀ i, ε i * ε i = 1) (hs : ∀ i, ε (σ i) = ε i) : IsReflection (signedPerm σ ε) := by
  constructor
  · ext i j
    rw [Matrix.mul_apply,
      Finset.sum_eq_single (σ i) (fun k _ hk => by simp [signedPerm, hk]) (by simp)]
    by_cases h : i = j
    · subst h; simp [signedPerm, hσ, hs, hε]
    · simp [signedPerm, hσ, h, Ne.symm h]
  · ext i j
    simp only [signedPerm, transpose_apply, of_apply]
    by_cases h : i = σ j
    · subst h; simp [hσ, hs]
    · have : j ≠ σ i := fun h' => h (by rw [h', hσ])
      simp [h, this]

/-- A function of a mirror-symmetric nodal field is mirror symmetric. -/
theorem diagonal_commute {P : Matrix n n ℝ} {d : n → ℝ}
    (h : P * diagonal d = diagonal d * P) (g : ℝ → ℝ) :
    P * diagonal (fun i => g (d i)) = diagonal (fun i => g (d i)) * P := by
  ext i j
  have := congrFun (congrFun h i) j
  simp only [mul_diagonal, diagonal_mul] at this ⊢
  by_cases hp : P i j = 0
  · simp [hp]
  · rw [mul_comm (d i), mul_right_inj' hp] at this
    rw [this, mul_comm]

omit [DecidableEq n] in
theorem mulVec_symmetric {P B : Matrix n n ℝ} (h : P * B = B * P) {x : n → ℝ} (hx : P *ᵥ x = x) :
    P *ᵥ (B *ᵥ x) = B *ᵥ x := by
  rw [mulVec_mulVec, h, ← mulVec_mulVec, hx]

/-! ### The iterates stay symmetric -/

section Iterates

variable (M A : Matrix n n ℝ) (f : n → ℝ)

/-- `w ← a w + M (f - A V)`, `V ← V + b w` on `(w, V)`. -/
def pstep (a b : Matrix n n ℝ) (s : (n → ℝ) × (n → ℝ)) : (n → ℝ) × (n → ℝ) :=
  let w := a *ᵥ s.1 + M *ᵥ (f - A *ᵥ s.2)
  (w, s.2 + b *ᵥ w)

/-- The iterates, with coefficients that change every iteration. -/
def run (a b : ℕ → Matrix n n ℝ) (s : (n → ℝ) × (n → ℝ)) : ℕ → (n → ℝ) × (n → ℝ)
  | 0 => s
  | k + 1 => pstep M A f (a k) (b k) (run a b s k)

variable {M A f}

omit [DecidableEq n] in
/-- **Symmetric iterates.** If the preconditioner, the operator and the coefficients commute with
`P` and the load and the start are symmetric, every iterate is. The coefficients are any sequence,
so they may be computed from the iterates. -/
theorem run_symmetric {P : Matrix n n ℝ} (hM : P * M = M * P) (hA : P * A = A * P)
    (hf : P *ᵥ f = f) {a b : ℕ → Matrix n n ℝ} (ha : ∀ k, P * a k = a k * P)
    (hb : ∀ k, P * b k = b k * P) {s : (n → ℝ) × (n → ℝ)} (h1 : P *ᵥ s.1 = s.1)
    (h2 : P *ᵥ s.2 = s.2) (k : ℕ) :
    P *ᵥ (run M A f a b s k).1 = (run M A f a b s k).1 ∧
      P *ᵥ (run M A f a b s k).2 = (run M A f a b s k).2 := by
  induction k with
  | zero => exact ⟨h1, h2⟩
  | succ k ih =>
    have hr : P *ᵥ (f - A *ᵥ (run M A f a b s k).2) = f - A *ᵥ (run M A f a b s k).2 := by
      rw [mulVec_sub, hf, mulVec_symmetric hA ih.2]
    have hw : P *ᵥ (run M A f a b s (k + 1)).1 = (run M A f a b s (k + 1)).1 := by
      simp only [run, pstep]
      rw [mulVec_add, mulVec_symmetric (ha k) ih.1, mulVec_symmetric hM hr]
    refine ⟨hw, ?_⟩
    have e : (run M A f a b s (k + 1)).2 =
        (run M A f a b s k).2 + b k *ᵥ (run M A f a b s (k + 1)).1 := rfl
    rw [e, mulVec_add, ih.2, mulVec_symmetric (hb k) hw]

/-- **Jacobi iteration of the solver.** `D` and `dτ` are symmetric nodal fields, and `α`, `β` follow
from `dτ` and the damping `c k` as in `_update_α_β!`. Every sequence `c` is allowed, in particular
`c = 2 √λmin` with the Rayleigh quotient `λmin` of the iterates. -/
theorem jacobi_symmetric {P : Matrix n n ℝ} {d dτ : n → ℝ} (hd : P * diagonal d = diagonal d * P)
    (hτ : P * diagonal dτ = diagonal dτ * P) (hA : P * A = A * P) (hf : P *ᵥ f = f) (c : ℕ → ℝ)
    {V₀ : n → ℝ} (h0 : P *ᵥ V₀ = V₀) (k : ℕ) :
    P *ᵥ (run (diagonal fun i => (d i)⁻¹) A f (fun k => diagonal fun i => Dyrel.α (c k) (dτ i))
      (fun k => diagonal fun i => Dyrel.β (c k) (dτ i) * dτ i) (0, V₀) k).2 =
    (run (diagonal fun i => (d i)⁻¹) A f (fun k => diagonal fun i => Dyrel.α (c k) (dτ i))
      (fun k => diagonal fun i => Dyrel.β (c k) (dτ i) * dτ i) (0, V₀) k).2 :=
  (run_symmetric (diagonal_commute hd fun t => t⁻¹) hA hf
    (fun k => diagonal_commute hτ (Dyrel.α (c k)))
    (fun k => diagonal_commute hτ fun t => Dyrel.β (c k) t * t) (mulVec_zero P) h0 k).2

end Iterates

/-! ### The spectrum the iteration sees -/

section Spectrum

variable {P : Matrix n n ℝ}

omit [DecidableEq n] in
/-- A symmetric vector has no component along an antisymmetric one, in every inner product `H` that
commutes with `P`, such as `S A` or `S D`. -/
theorem antisymmetric_orthogonal (hP : Pᵀ = P) {H : Matrix n n ℝ} (hH : P * H = H * P)
    {u x : n → ℝ} (hu : P *ᵥ u = -u) (hx : P *ᵥ x = x) : u ⬝ᵥ (H *ᵥ x) = 0 := by
  have h : u ⬝ᵥ (H *ᵥ x) = -(u ⬝ᵥ (H *ᵥ x)) := by
    calc u ⬝ᵥ (H *ᵥ x) = u ⬝ᵥ (P *ᵥ (H *ᵥ x)) := by rw [mulVec_mulVec, hH, ← mulVec_mulVec, hx]
      _ = (P *ᵥ u) ⬝ᵥ (H *ᵥ x) := by rw [dotProduct_mulVec, ← mulVec_transpose, hP]
      _ = _ := by rw [hu, neg_dotProduct]
  linarith

/-- The eigenvectors of `B`. -/
def eigenvectors (B : Matrix n n ℝ) : Set (n → ℝ) := {u | ∃ μ : ℝ, B *ᵥ u = μ • u}

/-- `N K` with `N` symmetric positive definite and `K` symmetric has a basis of eigenvectors. For
`M = N S` this is `M A` with `K = S A`. -/
theorem span_eigenvectors {N K : Matrix n n ℝ} (hN : N.PosDef) (hK : K.IsHermitian) :
    Submodule.span ℝ (eigenvectors (N * K)) = ⊤ := by
  open scoped MatrixOrder in
  obtain ⟨C, hC, rfl⟩ := CStarAlgebra.isStrictlyPositive_iff_eq_star_mul_self.mp
    hN.isStrictlyPositive
  have hCt : IsUnit (star C) := hC.star
  have hH : (C * K * star C).IsHermitian := by
    simpa [star_eq_conjTranspose] using isHermitian_mul_mul_conjTranspose C hK
  rw [eq_top_iff]
  rintro x -
  set b := hH.eigenvectorBasis
  have hx : x = star C *ᵥ ((star C)⁻¹ *ᵥ x) := by
    rw [mulVec_mulVec, mul_nonsing_inv _ ((isUnit_iff_isUnit_det _).mp hCt), one_mulVec]
  have hs := congrArg (WithLp.ofLp) (b.sum_repr (WithLp.toLp 2 ((star C)⁻¹ *ᵥ x)))
  rw [hx, show (star C)⁻¹ *ᵥ x = (WithLp.toLp 2 ((star C)⁻¹ *ᵥ x)).ofLp from rfl, ← hs]
  simp only [WithLp.ofLp_sum, WithLp.ofLp_smul, mulVec_sum, mulVec_smul]
  refine Submodule.sum_mem _ fun i _ => Submodule.smul_mem _ _ (Submodule.subset_span ?_)
  refine ⟨hH.eigenvalues i, ?_⟩
  have h := hH.mulVec_eigenvectorBasis i
  calc (star C * C * K) *ᵥ (star C *ᵥ (b i).ofLp)
      = star C *ᵥ ((C * K * star C) *ᵥ (b i).ofLp) := by
        simp only [mulVec_mulVec, Matrix.mul_assoc]
    _ = _ := by rw [h, mulVec_smul]

/-- Every symmetric vector is a combination of symmetric eigenvectors. -/
theorem mem_span_symmetric {B : Matrix n n ℝ} (hP : P * P = 1) (hB : P * B = B * P)
    (hs : Submodule.span ℝ (eigenvectors B) = ⊤) {x : n → ℝ} (hx : P *ᵥ x = x) :
    x ∈ Submodule.span ℝ {u | u ∈ eigenvectors B ∧ P *ᵥ u = u} := by
  have key : ∀ y ∈ Submodule.span ℝ (eigenvectors B),
      (1 / 2 : ℝ) • (y + P *ᵥ y) ∈ Submodule.span ℝ {u | u ∈ eigenvectors B ∧ P *ᵥ u = u} := by
    intro y hy
    induction hy using Submodule.span_induction with
    | mem u hu =>
      obtain ⟨μ, hμ⟩ := hu
      refine Submodule.subset_span ⟨⟨μ, ?_⟩, ?_⟩
      · rw [mulVec_smul, mulVec_add, mulVec_mulVec, ← hB, ← mulVec_mulVec, hμ, mulVec_smul,
          ← smul_add, smul_comm]
      · rw [mulVec_smul, mulVec_add, mulVec_mulVec, hP, one_mulVec, add_comm]
    | zero => simp
    | add u v _ _ hu hv =>
      have : (1 / 2 : ℝ) • (u + v + P *ᵥ (u + v)) =
          (1 / 2 : ℝ) • (u + P *ᵥ u) + (1 / 2 : ℝ) • (v + P *ᵥ v) := by
        rw [mulVec_add]; module
      rw [this]; exact Submodule.add_mem _ hu hv
    | smul c u _ hu =>
      have : (1 / 2 : ℝ) • (c • u + P *ᵥ (c • u)) = c • ((1 / 2 : ℝ) • (u + P *ᵥ u)) := by
        rw [mulVec_smul]; module
      rw [this]; exact Submodule.smul_mem _ _ hu
  have h := key x (hs ▸ Submodule.mem_top)
  have e : (1 / 2 : ℝ) • (x + P *ᵥ x) = x := by rw [hx]; module
  rwa [e] at h

/-- The powers of a matrix whose complex eigenvalues have modulus below `ρ` are `o(ρᵏ)`. -/
theorem pow_decay {ι : Type*} [Fintype ι] [DecidableEq ι] (T : Matrix ι ι ℝ) {ρ : ℝ} (hρ : 0 < ρ)
    (h : ∀ z ∈ spectrum ℂ (T.map (algebraMap ℝ ℂ)), ‖z‖ < ρ) (p : ι → ℝ) :
    Tendsto (fun k => (ρ⁻¹) ^ k • ((T ^ k) *ᵥ p)) atTop (𝓝 0) := by
  cases isEmpty_or_nonempty ι
  · exact tendsto_pi_nhds.mpr fun i => isEmptyElim i
  let _ : NormedRing (Matrix ι ι ℂ) := Matrix.linftyOpNormedRing
  let _ : NormedAlgebra ℂ (Matrix ι ι ℂ) := Matrix.linftyOpNormedAlgebra
  have : CompleteSpace (Matrix ι ι ℂ) := FiniteDimensional.completeSpace ℂ _
  set A := T.map (algebraMap ℝ ℂ)
  lift ρ to NNReal using hρ.le
  have h1 : spectralRadius ℂ A < ρ :=
    spectrum.spectralRadius_lt_of_forall_lt A fun z hz => by exact_mod_cast h z hz
  obtain ⟨r, hr1, hr2⟩ := ENNReal.lt_iff_exists_nnreal_btwn.mp h1
  have hr2 : r < ρ := by exact_mod_cast hr2
  have hev := (spectrum.pow_nnNorm_pow_one_div_tendsto_nhds_spectralRadius A).eventually_lt_const hr1
  have hb : ∀ᶠ k : ℕ in atTop, ‖A ^ k‖ ≤ (r : ℝ) ^ k := by
    filter_upwards [hev, eventually_gt_atTop 0] with k hk hk0
    have h2 := ENNReal.rpow_le_rpow hk.le (Nat.cast_nonneg k : (0 : ℝ) ≤ k)
    rw [← ENNReal.rpow_mul, one_div, inv_mul_cancel₀ (by exact_mod_cast hk0.ne'), ENNReal.rpow_one,
      ENNReal.rpow_natCast] at h2
    exact_mod_cast h2
  set q : ι → ℂ := fun i => (p i : ℂ)
  have hq : ∀ k i, (((T ^ k) *ᵥ p) i : ℂ) = ((A ^ k) *ᵥ q) i := by
    intro k i
    have : A ^ k = (T ^ k).map (algebraMap ℝ ℂ) := (Matrix.map_pow T (algebraMap ℝ ℂ) k).symm
    rw [this]
    simp [mulVec, dotProduct, q]
  refine tendsto_pi_nhds.mpr fun i => ?_
  have hlim : Tendsto (fun k : ℕ => ((r : ℝ) / ρ) ^ k * ‖q‖) atTop (𝓝 0) := by
    have hrρ : (r : ℝ) / ρ < 1 := (div_lt_one hρ).mpr (by exact_mod_cast hr2)
    simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one (by positivity) hrρ).mul_const ‖q‖
  refine squeeze_zero_norm' ?_ hlim
  filter_upwards [hb] with k hk
  have h3 : ‖((T ^ k) *ᵥ p) i‖ ≤ (r : ℝ) ^ k * ‖q‖ := by
    rw [← Complex.norm_real, hq]
    exact (norm_le_pi_norm _ i).trans ((Matrix.linfty_opNorm_mulVec _ _).trans
      (mul_le_mul_of_nonneg_right hk (norm_nonneg _)))
  rw [Pi.smul_apply, smul_eq_mul, norm_mul, norm_pow, norm_inv, Real.norm_of_nonneg hρ.le, div_pow,
    inv_pow]
  calc ((ρ : ℝ) ^ k)⁻¹ * ‖((T ^ k) *ᵥ p) i‖ ≤ ((ρ : ℝ) ^ k)⁻¹ * ((r : ℝ) ^ k * ‖q‖) :=
        mul_le_mul_of_nonneg_left h3 (by positivity)
    _ = _ := by ring

/-- `w ← m w - B e`, `e ← e + β w`: the iteration for the error `e` with `B = M A`. -/
def errStep (m β : ℝ) (B : Matrix n n ℝ) : Module.End ℝ ((n → ℝ) × (n → ℝ)) where
  toFun s := (m • s.1 - B *ᵥ s.2, s.2 + β • (m • s.1 - B *ᵥ s.2))
  map_add' s t := by
    ext i <;> simp only [Prod.fst_add, Prod.snd_add, mulVec_add, Pi.add_apply, Pi.sub_apply,
      Pi.smul_apply, smul_eq_mul] <;> ring
  map_smul' c s := by
    ext i <;> simp only [Prod.smul_fst, Prod.smul_snd, mulVec_smul, Pi.add_apply, Pi.sub_apply,
      Pi.smul_apply, smul_eq_mul, RingHom.id_apply] <;> ring

omit [DecidableEq n] in
/-- On an eigenvector the iteration is `Accelerated.iterationMatrix`. -/
theorem errStep_mode {B : Matrix n n ℝ} {u : n → ℝ} {μ : ℝ} (hu : B *ᵥ u = μ • u) (m β : ℝ)
    (p : Fin 2 → ℝ) (k : ℕ) : (errStep m β B ^ k) (p 0 • u, p 1 • u) =
      ((Accelerated.iterationMatrix m β μ ^ k *ᵥ p) 0 • u,
        (Accelerated.iterationMatrix m β μ ^ k *ᵥ p) 1 • u) := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [pow_succ', mul_apply_eq_comp, ih, pow_succ', ← mulVec_mulVec]
    set q := Accelerated.iterationMatrix m β μ ^ k *ᵥ p
    ext i <;> simp [errStep, mulVec_smul, hu, Accelerated.iterationMatrix, mulVec, dotProduct,
      Fin.sum_univ_two] <;> ring

/-- **Rate on symmetric vectors.** Let `ρ` exceed the moduli of the amplification factors of all
eigenvalues of `B` that have a symmetric eigenvector. Then the error of a symmetric start is
`o(ρᵏ)`. The other eigenvalues do not enter, even if they are slower or unstable. -/
theorem symmetric_rate {B : Matrix n n ℝ} (hP : P * P = 1) (hB : P * B = B * P)
    (hs : Submodule.span ℝ (eigenvectors B) = ⊤) {m β ρ : ℝ} (hρ : 0 < ρ)
    (h : ∀ (μ : ℝ) (u : n → ℝ), u ≠ 0 → B *ᵥ u = μ • u → P *ᵥ u = u →
      ∀ z ∈ spectrum ℂ ((Accelerated.iterationMatrix m β μ).map (algebraMap ℝ ℂ)), ‖z‖ < ρ)
    {w e : n → ℝ} (hw : P *ᵥ w = w) (he : P *ᵥ e = e) :
    Tendsto (fun k => (ρ⁻¹) ^ k • (errStep m β B ^ k) (w, e)) atTop (𝓝 0) := by
  have mode : ∀ u ∈ {u | u ∈ eigenvectors B ∧ P *ᵥ u = u}, ∀ p : Fin 2 → ℝ,
      Tendsto (fun k => (ρ⁻¹) ^ k • (errStep m β B ^ k) (p 0 • u, p 1 • u)) atTop (𝓝 0) := by
    rintro u ⟨⟨μ, hμ⟩, hu⟩ p
    by_cases h0 : u = 0
    · subst h0
      simp only [smul_zero, Prod.mk_zero_zero, map_zero]
      exact tendsto_const_nhds
    have hd := tendsto_pi_nhds.mp
      (pow_decay (Accelerated.iterationMatrix m β μ) hρ (h μ u h0 hμ hu) p)
    have h1 := ((hd 0).smul_const u).prodMk_nhds ((hd 1).smul_const u)
    simp only [Pi.zero_apply, zero_smul] at h1
    refine h1.congr fun k => ?_
    rw [errStep_mode hμ]
    simp [Prod.smul_mk, smul_smul]
  have lin : ∀ (g : (n → ℝ) → (n → ℝ) × (n → ℝ)), g 0 = 0 → (∀ x y, g (x + y) = g x + g y) →
      (∀ (c : ℝ) x, g (c • x) = c • g x) →
      (∀ u ∈ {u | u ∈ eigenvectors B ∧ P *ᵥ u = u},
        Tendsto (fun k => (ρ⁻¹) ^ k • (errStep m β B ^ k) (g u)) atTop (𝓝 0)) →
      ∀ x, P *ᵥ x = x → Tendsto (fun k => (ρ⁻¹) ^ k • (errStep m β B ^ k) (g x)) atTop (𝓝 0) := by
    intro g g0 ga gs hg x hx
    have hx' := mem_span_symmetric hP hB hs hx
    clear hx
    induction hx' using Submodule.span_induction with
    | mem u hu => exact hg u hu
    | zero => simp only [g0, map_zero, smul_zero]; exact tendsto_const_nhds
    | add x y _ _ h1 h2 => simpa only [ga, map_add, smul_add, add_zero] using h1.add h2
    | smul c x _ h1 =>
      have := h1.const_smul c
      rw [smul_zero] at this
      exact this.congr fun k => by rw [gs, map_smul, smul_comm]
  have h1 := lin (fun x => (x, 0)) rfl (fun x y => by simp) (fun c x => by simp)
    (fun u hu => by simpa using mode u hu ![1, 0]) w hw
  have h2 := lin (fun x => (0, x)) rfl (fun x y => by simp) (fun c x => by simp)
    (fun u hu => by simpa using mode u hu ![0, 1]) e he
  have h3 := h1.add h2
  simp only [← smul_add, ← map_add, Prod.mk_add_mk, add_zero, zero_add] at h3
  exact h3

/-- The error of `run` with constant scalar coefficients follows `errStep`. -/
theorem run_error {M A : Matrix n n ℝ} {f V : n → ℝ} (hV : A *ᵥ V = f) (m β : ℝ)
    (s : (n → ℝ) × (n → ℝ)) (k : ℕ) :
    ((run M A f (fun _ => m • 1) (fun _ => β • 1) s k).1,
      (run M A f (fun _ => m • 1) (fun _ => β • 1) s k).2 - V) =
    (errStep m β (M * A) ^ k) (s.1, s.2 - V) := by
  induction k with
  | zero => simp [run]
  | succ k ih =>
    rw [pow_succ', mul_apply_eq_comp, ← ih]
    set t := run M A f (fun _ => m • 1) (fun _ => β • 1) s k with ht
    have hr : M *ᵥ (f - A *ᵥ t.2) = -((M * A) *ᵥ (t.2 - V)) := by
      rw [← mulVec_mulVec, mulVec_sub A, hV, ← mulVec_neg, neg_sub]
    simp only [run, ← ht, pstep, hr, smul_mulVec, one_mulVec, errStep, LinearMap.coe_mk,
      AddHom.coe_mk, Prod.mk.injEq]
    constructor <;> module

/-- **Convergence.** Let `M = N S` with `N` symmetric positive definite, `S A` symmetric positive
definite, and let `P` commute with `M` and `A` and fix the load. If the modes with a symmetric
eigenvector of `M A` are stable, the iteration converges to the solution from every symmetric start.
Nothing is assumed about the antisymmetric modes. -/
theorem symmetric_converges {N S A : Matrix n n ℝ} (hN : N.PosDef) (hK : (S * A).PosDef)
    (hP : P * P = 1) (hM : P * (N * S) = N * S * P) (hA : P * A = A * P) {f V V₀ : n → ℝ}
    (hf : P *ᵥ f = f) (hV : A *ᵥ V = f) (h0 : P *ᵥ V₀ = V₀) {m β : ℝ}
    (h : ∀ (μ : ℝ) (u : n → ℝ), u ≠ 0 → (N * S * A) *ᵥ u = μ • u → P *ᵥ u = u →
      Accelerated.Stable m β μ) :
    Tendsto (fun k => (run (N * S) A f (fun _ => m • 1) (fun _ => β • 1) (0, V₀) k).2) atTop
      (𝓝 V) := by
  have hVs : P *ᵥ V = V := by
    refine mulVec_injective_of_isUnit hK.isUnit ?_
    change (S * A) *ᵥ (P *ᵥ V) = (S * A) *ᵥ V
    rw [← mulVec_mulVec, ← mulVec_mulVec, mulVec_mulVec V A P, ← hA, ← mulVec_mulVec, hV, hf]
  have hs : Submodule.span ℝ (eigenvectors (N * S * A)) = ⊤ := by
    rw [Matrix.mul_assoc]; exact span_eigenvectors hN hK.1
  have hB : P * (N * S * A) = N * S * A * P := by
    rw [← Matrix.mul_assoc, hM, Matrix.mul_assoc, hA, ← Matrix.mul_assoc]
  have h1 := symmetric_rate hP hB hs one_pos h (mulVec_zero P)
    (show P *ᵥ (V₀ - V) = V₀ - V by rw [mulVec_sub, h0, hVs])
  simp only [inv_one, one_pow, one_smul] at h1
  have h2 := (continuous_snd.tendsto _).comp h1
  have h3 := h2.add_const V
  simp only [Prod.snd_zero, zero_add] at h3
  refine h3.congr fun k => ?_
  have := congrArg Prod.snd (run_error (M := N * S) hV m β (0, V₀) k)
  simp only [Function.comp]
  rw [← this, sub_add_cancel]

/-- **Convergence, Jacobi.** The same for `M = D⁻¹` with the control volumes `s`. -/
theorem jacobi_symmetric_converges {s d : n → ℝ} (hs : ∀ i, 0 < s i) (hd : ∀ i, 0 < d i)
    {A : Matrix n n ℝ} (hK : (diagonal s * A).PosDef) (hP : P * P = 1)
    (hPd : P * diagonal d = diagonal d * P) (hA : P * A = A * P) {f V V₀ : n → ℝ}
    (hf : P *ᵥ f = f) (hV : A *ᵥ V = f) (h0 : P *ᵥ V₀ = V₀) {m β : ℝ}
    (h : ∀ (μ : ℝ) (u : n → ℝ), u ≠ 0 → (diagonal (fun i => (d i)⁻¹) * A) *ᵥ u = μ • u →
      P *ᵥ u = u → Accelerated.Stable m β μ) :
    Tendsto (fun k => (run (diagonal fun i => (d i)⁻¹) A f (fun _ => m • 1) (fun _ => β • 1)
      (0, V₀) k).2) atTop (𝓝 V) := by
  have e : diagonal (fun i => (d i)⁻¹) = diagonal (fun i => (s i * d i)⁻¹) * diagonal s := by
    rw [diagonal_mul_diagonal]
    congr 1; funext i
    have := (hs i).ne'; have := (hd i).ne'
    field_simp
  have hM := diagonal_commute hPd fun t => t⁻¹
  simp only [e] at hM h ⊢
  exact symmetric_converges
    (posDef_diagonal_iff.mpr fun i => inv_pos.mpr (mul_pos (hs i) (hd i))) hK hP hM hA hf hV h0 h

/-- **Damping estimate.** The Rayleigh quotient of a symmetric vector is at least the smallest
eigenvalue of `D⁻¹K` that has a symmetric eigenvector. The estimate of `λmin` therefore does not
see a smaller antisymmetric eigenvalue. -/
theorem rayleigh_symmetric (hP : IsReflection P) {d : n → ℝ} (hd : ∀ i, 0 < d i)
    (hPd : P * diagonal d = diagonal d * P) {K : Matrix n n ℝ} (hK : K.IsHermitian)
    (hPK : P * K = K * P) {a : ℝ}
    (h : ∀ (μ : ℝ) (u : n → ℝ), u ≠ 0 → K *ᵥ u = μ • (diagonal d *ᵥ u) → P *ᵥ u = u → a ≤ μ)
    {x : n → ℝ} (hx : P *ᵥ x = x) : a * (x ⬝ᵥ (diagonal d *ᵥ x)) ≤ x ⬝ᵥ (K *ᵥ x) := by
  -- `K` on symmetric vectors and `a D` on antisymmetric ones
  set K' := (1 / 2 : ℝ) • (K + K * P) + (a / 2) • (diagonal d - diagonal d * P)
  have hKt : Kᵀ = K := by simpa using hK.eq
  have hK' : K'.IsHermitian := by
    rw [IsHermitian, conjTranspose_eq_transpose_of_trivial]
    simp only [K', transpose_add, transpose_sub, transpose_smul, transpose_mul, hKt, hP.symm,
      diagonal_transpose, hPK, hPd]
  have hdinj : ∀ {y : n → ℝ}, diagonal d *ᵥ y = 0 → y = 0 := fun {y} hy => by
    funext i
    have := congrFun hy i
    simpa [mulVec_diagonal, (hd i).ne'] using this
  have L := SymmScale.loewner_of_eigenvalues hd hK' (a := a) fun μ v hv hμ => by
    have hPv := congrArg (P *ᵥ ·) hμ
    simp only [K', add_mulVec, sub_mulVec, smul_mulVec, mulVec_add, mulVec_sub, mulVec_smul,
      ← mulVec_mulVec] at hμ hPv
    have cK : ∀ y, P *ᵥ (K *ᵥ y) = K *ᵥ (P *ᵥ y) := fun y => by
      rw [mulVec_mulVec, hPK, mulVec_mulVec]
    have cd : ∀ y, P *ᵥ (diagonal d *ᵥ y) = diagonal d *ᵥ (P *ᵥ y) := fun y => by
      rw [mulVec_mulVec, hPd, mulVec_mulVec]
    have cP : ∀ y, P *ᵥ (P *ᵥ y) = y := fun y => by rw [mulVec_mulVec, hP.sq, one_mulVec]
    simp only [cK, cd, cP] at hPv
    by_cases hsym : v + P *ᵥ v = 0
    · -- antisymmetric
      have hv' : P *ᵥ v = -v := by rw [eq_neg_iff_add_eq_zero, add_comm]; exact hsym
      rw [hv'] at hμ
      simp only [mulVec_neg] at hμ
      have h2 : diagonal d *ᵥ ((a - μ) • v) = 0 := by
        rw [mulVec_smul, sub_smul, ← hμ]; module
      have h3 := hdinj h2
      rcases smul_eq_zero.mp h3 with h4 | h4
      · linarith
      · exact absurd h4 hv
    · refine h μ (v + P *ᵥ v) hsym ?_ ?_
      · have h5 := congrArg₂ (· + ·) hμ hPv
        rw [mulVec_add, mulVec_add, smul_add, ← h5]
        module
      · rw [mulVec_add, cP, add_comm]
  have h1 := L.dotProduct_mulVec_nonneg x
  have h2 : (K' - a • diagonal d) *ᵥ x = K *ᵥ x - a • (diagonal d *ᵥ x) := by
    simp only [K', add_mulVec, sub_mulVec, smul_mulVec, ← mulVec_mulVec, hx]
    module
  rw [h2, star_trivial, dotProduct_sub, dotProduct_smul, smul_eq_mul] at h1
  linarith

end Spectrum

/-! ### The mirror average -/

section Average

variable {P : Matrix n n ℝ}

/-- `½ (M + P M P)`. -/
noncomputable def avg (P M : Matrix n n ℝ) : Matrix n n ℝ := (1 / 2 : ℝ) • (M + P * M * P)

/-- The mirror average commutes with `P`, for every `M`. -/
theorem avg_commute (hP : P * P = 1) (M : Matrix n n ℝ) : P * avg P M = avg P M * P := by
  simp only [avg, Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_add, Matrix.add_mul]
  rw [← Matrix.mul_assoc P (P * M) P, ← Matrix.mul_assoc P P M, hP, Matrix.one_mul,
    Matrix.mul_assoc (P * M) P P, hP, Matrix.mul_one, add_comm]

/-- The mirror average of a symmetric positive definite matrix is symmetric positive definite. -/
theorem avg_posDef (hP : IsReflection P) {N : Matrix n n ℝ} (hN : N.PosDef) :
    (avg P N).PosDef := by
  have hu : IsUnit P := IsUnit.of_mul_eq_one P hP.sq
  have h := hN.conjTranspose_mul_mul_same (mulVec_injective_of_isUnit hu)
  rw [conjTranspose_eq_transpose_of_trivial, hP.symm] at h
  exact (hN.add h).smul (by norm_num : (0 : ℝ) < 1 / 2)

omit [DecidableEq n] in
/-- With symmetric control volumes `S`, averaging `M = N S` averages `N`. -/
theorem avg_mul {S : Matrix n n ℝ} (hS : P * S = S * P) (N : Matrix n n ℝ) :
    avg P (N * S) = avg P N * S := by
  simp only [avg, Matrix.smul_mul, Matrix.add_mul, Matrix.mul_assoc, hS]

omit [DecidableEq n] in
/-- On a symmetric vector the average is the symmetric part of `M x`. -/
theorem avg_mulVec (M : Matrix n n ℝ) {x : n → ℝ} (hx : P *ᵥ x = x) :
    avg P M *ᵥ x = (1 / 2 : ℝ) • (M *ᵥ x + P *ᵥ (M *ᵥ x)) := by
  simp only [avg, smul_mulVec, add_mulVec, ← mulVec_mulVec, hx]

omit [DecidableEq n] in
/-- Averaging keeps an upper bound `N ≤ c Q` for symmetric `Q`. With `Q = (S A)⁻¹` this is a bound
`c` on the eigenvalues of `N S A`. -/
theorem avg_quad_le (hP : Pᵀ = P) {N Q : Matrix n n ℝ} {c : ℝ} (hQ : P * Q * P = Q)
    (h : ∀ x : n → ℝ, x ⬝ᵥ (N *ᵥ x) ≤ c * (x ⬝ᵥ (Q *ᵥ x))) (x : n → ℝ) :
    x ⬝ᵥ (avg P N *ᵥ x) ≤ c * (x ⬝ᵥ (Q *ᵥ x)) := by
  have conj : ∀ B : Matrix n n ℝ, x ⬝ᵥ ((P * B * P) *ᵥ x) = (P *ᵥ x) ⬝ᵥ (B *ᵥ (P *ᵥ x)) :=
    fun B => by
      rw [Matrix.mul_assoc, ← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec, ← mulVec_transpose,
        hP]
  have h1 := h x
  have h2 := h (P *ᵥ x)
  rw [← conj, ← conj, hQ] at h2
  simp only [avg, smul_mulVec, add_mulVec, dotProduct_smul, dotProduct_add, smul_eq_mul]
  linarith

end Average

/-! ### The factor with west and south neighbors -/

section Example

/-- Five-point operator on 2 by 2 nodes, `0, 1` the lower row and `2, 3` the upper one. -/
def K₄ : Matrix (Fin 4) (Fin 4) ℝ := !![4, -1, -1, 0; -1, 4, 0, -1; -1, 0, 4, -1; 0, -1, -1, 4]

/-- The mirror `x ↦ -x`, which swaps `0` with `1` and `2` with `3`. -/
def P₄ : Matrix (Fin 4) (Fin 4) ℝ := !![0, 1, 0, 0; 1, 0, 0, 0; 0, 0, 0, 1; 0, 0, 1, 0]

/-- West neighbors. A node without one gets a node it does not couple to. -/
def west : Fin 4 → Fin 4 := ![3, 0, 1, 2]

/-- South neighbors, likewise. -/
def south : Fin 4 → Fin 4 := ![3, 2, 0, 1]

/-- The factor of `fsai.jl`, row by row. -/
noncomputable def G₄ : Matrix (Fin 4) (Fin 4) ℝ := of fun r => FSAI.row K₄ r (west r) (south r)

theorem P₄_isReflection : IsReflection P₄ := by
  constructor <;> ext i j <;> fin_cases i <;> fin_cases j <;>
    simp [P₄, Matrix.mul_apply, Fin.sum_univ_four]

/-- The operator commutes with the mirror, and so does its diagonal `4`. -/
theorem K₄_commute : P₄ * K₄ = K₄ * P₄ ∧
    P₄ * diagonal (fun i => K₄ i i) = diagonal (fun i => K₄ i i) * P₄ := by
  constructor <;> ext i j <;> fin_cases i <;> fin_cases j <;>
    simp [P₄, K₄, Matrix.mul_apply, Fin.sum_univ_four, diagonal]

theorem rowDiag_mul_self {d aW aS dW dS : ℝ} (h : 0 ≤ FSAI.pivot d aW aS dW dS) :
    FSAI.rowDiag d aW aS dW dS * FSAI.rowDiag d aW aS dW dS = (FSAI.pivot d aW aS dW dS)⁻¹ := by
  rw [FSAI.rowDiag, ← mul_inv, Real.mul_self_sqrt h]

/-- `Gᵀ G` for `K₄`. -/
theorem fsai₄ : G₄ᵀ * G₄ = !![17 / 60, 1 / 15, 1 / 15, 0; 1 / 15, 239 / 840, 1 / 56, 1 / 14;
    1 / 15, 1 / 56, 239 / 840, 1 / 14; 0, 1 / 14, 1 / 14, 2 / 7] := by
  have g0 : FSAI.rowDiag 4 0 0 4 4 * FSAI.rowDiag 4 0 0 4 4 = 1 / 4 := by
    rw [rowDiag_mul_self] <;> norm_num [FSAI.pivot]
  have g1 : FSAI.rowDiag 4 1 0 4 4 * FSAI.rowDiag 4 1 0 4 4 = 4 / 15 := by
    rw [rowDiag_mul_self] <;> norm_num [FSAI.pivot]
  have g2 : FSAI.rowDiag 4 0 1 4 4 * FSAI.rowDiag 4 0 1 4 4 = 4 / 15 := by
    rw [rowDiag_mul_self] <;> norm_num [FSAI.pivot]
  have g3 : FSAI.rowDiag 4 1 1 4 4 * FSAI.rowDiag 4 1 1 4 4 = 2 / 7 := by
    rw [rowDiag_mul_self] <;> norm_num [FSAI.pivot]
  have hG : G₄ = !![FSAI.rowDiag 4 0 0 4 4, 0, 0, 0;
      1 / 4 * FSAI.rowDiag 4 1 0 4 4, FSAI.rowDiag 4 1 0 4 4, 0, 0;
      1 / 4 * FSAI.rowDiag 4 0 1 4 4, 0, FSAI.rowDiag 4 0 1 4 4, 0;
      0, 1 / 4 * FSAI.rowDiag 4 1 1 4 4, 1 / 4 * FSAI.rowDiag 4 1 1 4 4,
        FSAI.rowDiag 4 1 1 4 4] := by
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [G₄, FSAI.row, west, south, K₄]
  rw [hG]
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [Matrix.mul_apply, Fin.sum_univ_four] <;> linarith

/-- **The factor breaks the symmetry.** `K₄` and its diagonal commute with the mirror, but the
preconditioner `Gᵀ G` does not, and it maps the symmetric vector `(1, 1, 1, 1)` to a vector with the
entries `5/12` and `37/84` at the mirrored nodes `0` and `1`. -/
theorem fsai_breaks_symmetry : P₄ * (G₄ᵀ * G₄) ≠ G₄ᵀ * G₄ * P₄ ∧
    P₄ *ᵥ (fun _ => 1) = (fun _ => 1) ∧ ((G₄ᵀ * G₄) *ᵥ fun _ => 1) 0 = 5 / 12 ∧
    ((G₄ᵀ * G₄) *ᵥ fun _ => 1) 1 = 37 / 84 := by
  rw [fsai₄]
  refine ⟨fun h => ?_, ?_, ?_, ?_⟩
  · have := congrFun (congrFun h 0) 1
    norm_num [P₄, Matrix.mul_apply, Fin.sum_univ_four] at this
  · ext i; fin_cases i <;> simp [P₄, mulVec, dotProduct, Fin.sum_univ_four]
  · norm_num [mulVec, dotProduct, Fin.sum_univ_four]
  · norm_num [mulVec, dotProduct, Fin.sum_univ_four]

end Example

/-! ### One neighbor per row

On a line of nodes `0, …, m` with the diagonal `d` and the coupling `-a r` between `r` and `r + 1`,
the factor has the previous node only. `chain` is `xᵀ Gᵀ G x`. -/

section Chain

/-- `x₀² / d₀ + Σ (x (r+1) + a r / d r · x r)² / pivot`. -/
noncomputable def chain (d a x : ℕ → ℝ) (m : ℕ) : ℝ :=
  x 0 ^ 2 / d 0 + ∑ r ∈ Finset.range m,
    (x (r + 1) + a r / d r * x r) ^ 2 / (d (r + 1) - a r * (a r / d r))

/-- A row is the inverse of the 2 by 2 block of its two nodes minus the inverse diagonal of the
previous one. The block does not distinguish the two directions. -/
theorem chain_row {d e a x y : ℝ} (hd : 0 < d) (h : a ^ 2 < d * e) :
    (y + a / d * x) ^ 2 / (e - a * (a / d)) =
      (e * x ^ 2 + 2 * a * (x * y) + d * y ^ 2) / (d * e - a ^ 2) - x ^ 2 / d := by
  have h1 : d * e - a ^ 2 ≠ 0 := by linarith
  have h2 : e - a * (a / d) = (d * e - a ^ 2) / d := by field_simp
  rw [h2]
  field_simp
  ring

/-- **On a line the factor is mirror symmetric.** Building it from the other end gives the same
preconditioner, for all positive diagonals and couplings with positive pivots. The asymmetry of
`fsai_breaks_symmetry` needs rows with two neighbors. -/
theorem chain_reflect {d a : ℕ → ℝ} {m : ℕ} (x : ℕ → ℝ) (hd : ∀ r ≤ m, 0 < d r)
    (h : ∀ r < m, a r ^ 2 < d r * d (r + 1)) :
    chain (fun r => d (m - r)) (fun r => a (m - 1 - r)) (fun r => x (m - r)) m = chain d a x m := by
  -- the direction-free form: blocks minus the interior nodes
  have key : ∀ (d a x : ℕ → ℝ) (k : ℕ), (∀ r ≤ k + 1, 0 < d r) →
      (∀ r < k + 1, a r ^ 2 < d r * d (r + 1)) → chain d a x (k + 1) =
      ∑ r ∈ Finset.range (k + 1), (d (r + 1) * x r ^ 2 + 2 * a r * (x r * x (r + 1)) +
        d r * x (r + 1) ^ 2) / (d r * d (r + 1) - a r ^ 2) -
      ∑ r ∈ Finset.range k, x (r + 1) ^ 2 / d (r + 1) := by
    intro d a x k hd h
    rw [chain, Finset.sum_congr rfl fun r hr => chain_row (hd r (Finset.mem_range.mp hr).le)
      (h r (Finset.mem_range.mp hr)), Finset.sum_sub_distrib,
      Finset.sum_range_succ' (fun r => x r ^ 2 / d r)]
    ring
  cases m with
  | zero => simp [chain]
  | succ k =>
    rw [key d a x k hd h, key _ _ _ k (fun r _ => hd _ (by omega)) ?_]
    · congr 1
      · rw [← Finset.sum_range_reflect]
        refine Finset.sum_congr rfl fun r hr => ?_
        have hr := Finset.mem_range.mp hr
        rw [show k + 1 - (k + 1 - 1 - r) = r + 1 by omega,
          show k + 1 - (k + 1 - 1 - r + 1) = r by omega,
          show k + 1 - 1 - (k + 1 - 1 - r) = r by omega]
        ring
      · rw [← Finset.sum_range_reflect]
        refine Finset.sum_congr rfl fun r hr => ?_
        have hr := Finset.mem_range.mp hr
        rw [show k + 1 - (k - 1 - r + 1) = r + 1 by omega]
    · intro r hr
      have := h (k - r) (by omega)
      rw [show k + 1 - r = k - r + 1 by omega, show k + 1 - (r + 1) = k - r by omega,
        show k + 1 - 1 - r = k - r by omega, mul_comm]
      exact this

end Chain

end JustRelax.MirrorSymmetry
