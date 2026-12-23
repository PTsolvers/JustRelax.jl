module

public import JustRelax.Operator3D
public import Mathlib.Algebra.BigOperators.Field

@[expose] public section

/-!
The row sums of `_Gershgorin_Stokes3D_SchurComplement!` for the operator of `JustRelax.Operator3D`.

* `row_le`, `eigenvalue_le`: the kernel's row sum bounds the row of the operator, walls included, so
  the largest ratio `rowSum / diag` bounds every eigenvalue of `D⁻¹A`.
* `rowSum_uniform`: on cubic cells with constant coefficients the ratio is
  `(12 γ + 16 η) / (2 γ + 20/3 η) < 6`, the supremum of `Box3D.checkerboard`.
* `rowSum_anisotropic`: with cells twice as long in one direction it exceeds `7`. The row-sum bound and
  the bound `6` are independent, and their minimum is a valid bound.
-/
namespace JustRelax.Gershgorin3D

open JustRelax.Operator3D Finset

variable {ι : Type*} (G : Grid ι) (r : Fin 3 → Fin 3 → ι → ℝ) (a : Coeffs ι) (X : Node ι → ℝ)

/-- `γ - 2/3 η`, the coefficient of the mixed normal couplings. -/
noncomputable def mixed (i : ι) : ℝ := a.g i - 2 / 3 * a.e i

/-- Row sum `Cx`, `Cy`, `Cz` of the kernel: the diagonal, the couplings within the component, which
add up to the viscous diagonal, and four couplings to each of the other components. -/
noncomputable def rowSum (c : Fin 3) (i : ι) : ℝ :=
  2 * diag G a c i - a.f c i + ∑ d ∈ univ.erase c,
    (|mixed a i + a.h c d (G.s d i)| + |mixed a i + a.h c d i| +
      |mixed a (G.b c i) + a.h c d (G.s d i)| + |mixed a (G.b c i) + a.h c d i|) /
      (G.dist c i * G.w d i)

variable {G r a X} {act : Node ι → Prop}

/-- **Row sums.** For velocities of absolute value at most `B`, the row of an unknown is at most
`rowSum · B`. Ghost ratios lie in `[-1, 1]`. -/
theorem row_le (comm : ∀ c d i, G.b c (G.s d i) = G.s d (G.b c i)) (hU : Unknowns G act)
    (hX : ∀ n, ¬act n → X n = 0) (ha : a.Nonneg) (hr : ∀ c d i, -1 ≤ r c d i ∧ r c d i ≤ 1) {B : ℝ}
    (hB : ∀ n, |X n| ≤ B) {c : Fin 3} {i : ι} (hi : act (c, i)) :
    |row G r a X c i| ≤ rowSum G a c i * B := by
  have B0 : 0 ≤ B := (abs_nonneg _).trans (hB (c, i))
  have dc := G.dist_pos c i
  have hκ : ∀ j, 0 ≤ a.normal j := fun j => by
    have := ha.e j; have := ha.g j; unfold Coeffs.normal; positivity
  -- normal differences
  have hn : ∀ j, |a.normal j * nrm G X c j| ≤ 2 * (a.normal j / G.w c j) * B := by
    intro j
    have w0 := G.w_pos c j
    rw [abs_mul, abs_of_nonneg (hκ j), nrm, abs_div, abs_of_pos w0]
    have : |X (c, G.s c j) - X (c, j)| ≤ 2 * B := by
      have := abs_sub (X (c, G.s c j)) (X (c, j)); have := hB (c, G.s c j); have := hB (c, j)
      linarith
    calc _ ≤ a.normal j * (2 * B / G.w c j) := by have := hκ j; gcongr
      _ = _ := by ring
  -- transverse differences, with the ghosts
  have ht : ∀ d, d ≠ c → ∀ j, |a.h c d j * tdiff G r X c d j| ≤
      2 * (a.h c d j / G.dist d j) * B := by
    intro d hd j
    have d0 := G.dist_pos d j
    have h0 := ha.h c d j
    rw [abs_mul, abs_of_nonneg h0, tdiff_eq hU hX hd.symm, ← mul_div_assoc, abs_div, abs_of_pos d0]
    have : |slip G r c d j * dif G X c d j| ≤ 2 * B := by
      unfold slip dif
      split_ifs with hw
      · have h2 : |1 - r c d j| ≤ 2 := by
          rw [abs_le]; constructor <;> linarith [(hr c d j).1, (hr c d j).2]
        have h3 : |X (c, j) - X (c, G.b d j)| ≤ B := by
          rcases hw with h | h
          · rw [hX _ (hU.below hd.symm j h), sub_zero]; exact hB _
          · rw [hX _ (hU.above hd.symm j h), zero_sub, abs_neg]; exact hB _
        rw [abs_mul]
        exact mul_le_mul h2 h3 (abs_nonneg _) (by norm_num)
      · have := abs_sub (X (c, j)) (X (c, G.b d j)); have := hB (c, j); have := hB (c, G.b d j)
        rw [one_mul]; linarith
    calc _ ≤ a.h c d j * (2 * B / G.dist d j) := by gcongr
      _ = _ := by ring
  -- couplings to another component
  have hc : ∀ d, d ≠ c → |(mixed a (G.b c i) * nrm G X d (G.b c i) - mixed a i * nrm G X d i) /
      G.dist c i - (a.h c d (G.s d i) * tdiff G r X d c (G.s d i) - a.h c d i * tdiff G r X d c i) /
        G.w d i| ≤
      (|mixed a i + a.h c d (G.s d i)| + |mixed a i + a.h c d i| +
        |mixed a (G.b c i) + a.h c d (G.s d i)| + |mixed a (G.b c i) + a.h c d i|) /
        (G.dist c i * G.w d i) * B := by
    intro d hd
    have w0 := G.w_pos d i
    have nl : ¬(G.low c i ∨ G.high c i) := fun h => h.elim (hU.low c i · hi) (hU.high c i · hi)
    have nl' : ¬(G.low c (G.s d i) ∨ G.high c (G.s d i)) := by
      rwa [G.low_shift hd, G.high_shift hd]
    have wb : G.w d (G.b c i) = G.w d i := by
      have := G.w_shift hd.symm (G.b c i); rw [G.s_b] at this; exact this.symm
    have e : (mixed a (G.b c i) * nrm G X d (G.b c i) - mixed a i * nrm G X d i) /
        G.dist c i - (a.h c d (G.s d i) * tdiff G r X d c (G.s d i) -
          a.h c d i * tdiff G r X d c i) / G.w d i =
        ((mixed a (G.b c i) + a.h c d (G.s d i)) * X (d, G.s d (G.b c i)) -
          (mixed a (G.b c i) + a.h c d i) * X (d, G.b c i) -
          (mixed a i + a.h c d (G.s d i)) * X (d, G.s d i) +
          (mixed a i + a.h c d i) * X (d, i)) / (G.dist c i * G.w d i) := by
      rw [tdiff_eq hU hX hd, tdiff_eq hU hX hd]
      simp only [slip, nl, nl', ite_false, dif, nrm, wb, comm, G.dist_shift hd]
      field_simp; ring
    have t : ∀ (p : ℝ) n, |p * X n| ≤ |p| * B := fun p n => by
      rw [abs_mul]; exact mul_le_mul_of_nonneg_left (hB n) (abs_nonneg p)
    have t1 := t (mixed a (G.b c i) + a.h c d (G.s d i)) (d, G.s d (G.b c i))
    have t2 := t (mixed a (G.b c i) + a.h c d i) (d, G.b c i)
    have t3 := t (mixed a i + a.h c d (G.s d i)) (d, G.s d i)
    have t4 := t (mixed a i + a.h c d i) (d, i)
    rw [e, abs_div, abs_of_pos (mul_pos dc w0), div_mul_eq_mul_div]
    refine div_le_div_of_nonneg_right ?_ (mul_pos dc w0).le
    rw [abs_le] at *
    constructor <;> linarith [t1.1, t1.2, t2.1, t2.2, t3.1, t3.2, t4.1, t4.2]
  have hs : ∀ j, σ G a X c j = a.normal j * nrm G X c j +
      ∑ d ∈ univ.erase c, mixed a j * nrm G X d j := by
    intro j
    rw [← mul_sum, σ, dvg, ← add_sum_erase _ _ (mem_univ c)]
    unfold mixed Coeffs.normal; ring
  have e : row G r a X c i =
      (a.normal (G.b c i) * nrm G X c (G.b c i) - a.normal i * nrm G X c i) / G.dist c i +
      ∑ d ∈ univ.erase c, (a.h c d i * tdiff G r X c d i -
        a.h c d (G.s d i) * tdiff G r X c d (G.s d i)) / G.w d i +
      ∑ d ∈ univ.erase c, ((mixed a (G.b c i) * nrm G X d (G.b c i) - mixed a i * nrm G X d i) /
        G.dist c i - (a.h c d (G.s d i) * tdiff G r X d c (G.s d i) -
          a.h c d i * tdiff G r X d c i) / G.w d i) +
      a.f c i * X (c, i) := by
    have : ∑ d ∈ univ.erase c, (a.h c d i * tdiff G r X c d i -
        a.h c d (G.s d i) * tdiff G r X c d (G.s d i)) / G.w d i +
      ∑ d ∈ univ.erase c, ((mixed a (G.b c i) * nrm G X d (G.b c i) - mixed a i * nrm G X d i) /
        G.dist c i - (a.h c d (G.s d i) * tdiff G r X d c (G.s d i) -
          a.h c d i * tdiff G r X d c i) / G.w d i) =
      (∑ d ∈ univ.erase c, mixed a (G.b c i) * nrm G X d (G.b c i) -
        ∑ d ∈ univ.erase c, mixed a i * nrm G X d i) / G.dist c i -
      ∑ d ∈ univ.erase c, (τ G r a X c d (G.s d i) - τ G r a X c d i) / G.w d i := by
      rw [← sum_sub_distrib, sum_div, ← sum_sub_distrib, ← sum_add_distrib]
      exact sum_congr rfl fun d _ => by unfold τ; ring
    rw [add_assoc (_ / _), this, row, hs, hs]; ring
  have hd : rowSum G a c i * B =
      (2 * (a.normal (G.b c i) / G.w c (G.b c i)) * B + 2 * (a.normal i / G.w c i) * B) /
        G.dist c i +
      ∑ d ∈ univ.erase c, (2 * (a.h c d i / G.dist d i) * B +
        2 * (a.h c d (G.s d i) / G.dist d (G.s d i)) * B) / G.w d i +
      ∑ d ∈ univ.erase c, (|mixed a i + a.h c d (G.s d i)| + |mixed a i + a.h c d i| +
        |mixed a (G.b c i) + a.h c d (G.s d i)| + |mixed a (G.b c i) + a.h c d i|) /
        (G.dist c i * G.w d i) * B + a.f c i * B := by
    have : ∑ d ∈ univ.erase c, (2 * (a.h c d i / G.dist d i) * B +
        2 * (a.h c d (G.s d i) / G.dist d (G.s d i)) * B) / G.w d i =
        2 * B * ∑ d ∈ univ.erase c, (a.h c d (G.s d i) / (G.w d i * G.dist d (G.s d i)) +
          a.h c d i / (G.w d i * G.dist d i)) := by
      rw [mul_sum]
      exact sum_congr rfl fun d _ => by simp only [div_eq_mul_inv, mul_inv]; ring
    rw [this, ← sum_mul, rowSum, Operator3D.diag]
    simp only [div_eq_mul_inv, mul_inv]; ring
  rw [e, hd]
  refine (abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add
    ((abs_add_le _ _).trans (add_le_add ?_ ?_)) ?_)) ?_)
  · rw [abs_div, abs_of_pos dc]
    exact div_le_div_of_nonneg_right ((abs_sub _ _).trans (add_le_add (hn _) (hn _))) dc.le
  · refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun d hd => ?_)
    have w0 := G.w_pos d i
    rw [abs_div, abs_of_pos w0]
    exact div_le_div_of_nonneg_right ((abs_sub _ _).trans
      (add_le_add (ht d (ne_of_mem_erase hd) _) (ht d (ne_of_mem_erase hd) _))) w0.le
  · exact (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun d hd => hc d (ne_of_mem_erase hd))
  · rw [abs_mul, abs_of_nonneg (ha.f c i)]
    exact mul_le_mul_of_nonneg_left (hB _) (ha.f c i)

/-- **The estimate of the solver is an upper bound**: if `rowSum ≤ Λ · diag` in every row of an
unknown, every eigenvalue of `D⁻¹A` is at most `Λ`. -/
theorem eigenvalue_le [Fintype ι] (comm : ∀ c d i, G.b c (G.s d i) = G.s d (G.b c i))
    (hU : Unknowns G act) (ha : a.Nonneg) (hr : ∀ c d i, -1 ≤ r c d i ∧ r c d i ≤ 1)
    (hX : ∀ n, ¬act n → X n = 0) (hne : X ≠ 0) (hD : ∀ c i, act (c, i) → 0 < diag G a c i) {Λ : ℝ}
    (hΛ : ∀ c i, act (c, i) → rowSum G a c i ≤ Λ * diag G a c i) {μ : ℝ}
    (h : ∀ c i, act (c, i) → row G r a X c i = μ * (diag G a c i * X (c, i))) : μ ≤ Λ := by
  obtain ⟨m, hm⟩ := Function.ne_iff.mp hne
  have : Nonempty (Node ι) := ⟨m⟩
  obtain ⟨⟨c, i⟩, hn⟩ := Finite.exists_max fun n => |X n|
  have h0 : 0 < |X (c, i)| := (abs_pos.mpr hm).trans_le (hn m)
  have hi : act (c, i) := by
    by_contra hi; rw [hX _ hi, abs_zero] at h0; exact lt_irrefl _ h0
  have h1 := row_le comm hU hX ha hr hn hi
  have hd := hD c i hi
  rw [h c i hi, abs_mul, abs_mul, abs_of_pos hd] at h1
  have h2 : |μ| * (diag G a c i * |X (c, i)|) ≤ Λ * (diag G a c i * |X (c, i)|) := by
    refine h1.trans ?_
    rw [← mul_assoc]
    exact mul_le_mul_of_nonneg_right (hΛ c i hi) h0.le
  exact (le_abs_self μ).trans (le_of_mul_le_mul_right h2 (mul_pos hd h0))

/-- One periodic cell of size `(ℓ, 1, 1)`. The spacings of its rows are those of any uniform grid with
such cells. -/
noncomputable def cell (ℓ : ℝ) (h : 0 < ℓ) : Grid Unit where
  s _ := Equiv.refl _
  w d _ := ![ℓ, 1, 1] d
  dist d _ := ![ℓ, 1, 1] d
  low _ _ := False
  high _ _ := False
  w_pos d _ := by fin_cases d <;> first | exact h | exact one_pos
  dist_pos d _ := by fin_cases d <;> first | exact h | exact one_pos
  w_shift _ _ := rfl
  dist_shift _ _ := rfl
  low_shift _ _ := Iff.rfl
  high_shift _ _ := Iff.rfl

/-- Constant viscosity `η` and penalty `γ`. -/
def const (η γ : ℝ) : Coeffs Unit := ⟨fun _ => η, fun _ => γ, fun _ _ _ => η, fun _ _ => 0, fun _ _ _ => rfl⟩

theorem rowSum_cell {ℓ η γ : ℝ} (h : 0 < ℓ) (hη : 0 < η) (hγ : 0 ≤ γ) :
    rowSum (cell ℓ h) (const η γ) 0 () =
        4 * (γ + 4 / 3 * η) / ℓ ^ 2 + 8 * η + 8 * (γ + η / 3) / ℓ ∧
      diag (cell ℓ h) (const η γ) 0 () = 2 * (γ + 4 / 3 * η) / ℓ ^ 2 + 4 * η := by
  have e : (univ.erase (0 : Fin 3)) = {1, 2} := by decide
  have d : diag (cell ℓ h) (const η γ) 0 () = 2 * (γ + 4 / 3 * η) / ℓ ^ 2 + 4 * η := by
    simp [Operator3D.diag, e, cell, const, Coeffs.normal]
    field_simp; ring
  refine ⟨?_, d⟩
  have hp : |γ - 2 / 3 * η + η| = γ + η / 3 := by
    rw [abs_of_nonneg (by linarith)]; ring
  rw [rowSum, d]
  simp [e, cell, const, mixed, hp]
  field_simp; ring

/-- On cubic cells the ratio is `(12 γ + 16 η) / (2 γ + 20/3 η)`, below `6`. -/
theorem rowSum_uniform {η γ : ℝ} (hη : 0 < η) (hγ : 0 ≤ γ) :
    rowSum (cell 1 one_pos) (const η γ) 0 () / diag (cell 1 one_pos) (const η γ) 0 () =
        (12 * γ + 16 * η) / (2 * γ + 20 / 3 * η) ∧
      (12 * γ + 16 * η) / (2 * γ + 20 / 3 * η) < 6 := by
  obtain ⟨h1, h2⟩ := rowSum_cell one_pos hη hγ
  constructor
  · rw [h1, h2]; congr 1 <;> ring
  · rw [div_lt_iff₀ (by positivity)]; linarith

/-- **The estimate of the solver can exceed `6`**: on cells of size `(2, 1, 1)` with `γ = 20 η` it is
`83/11 > 7`. -/
theorem rowSum_anisotropic : rowSum (cell 2 two_pos) (const 1 20) 0 () /
    diag (cell 2 two_pos) (const 1 20) 0 () = 83 / 11 := by
  obtain ⟨h1, h2⟩ := rowSum_cell two_pos one_pos (by norm_num : (0 : ℝ) ≤ 20)
  rw [h1, h2]; norm_num

end JustRelax.Gershgorin3D
