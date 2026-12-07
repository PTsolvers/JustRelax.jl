module

public import Mathlib.Algebra.BigOperators.Ring.Finset
public import Mathlib.Algebra.Order.BigOperators.Group.Finset
public import Mathlib.Algebra.Order.Field.Basic
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Positivity
public import Mathlib.Tactic.Ring
public import JustRelax.Grid

@[expose] public section

/-!
Stencil averages of `src/MiniKernels.jl`, in exact arithmetic.

A stencil is a finite set `s` of cells and `a` the cell values (viscosities, in the solvers).
The 2D and 3D helpers are the instances

| Lean | Julia |
| --- | --- |
| `arith s a`, `card s = 2` | `_av_xa`, `_av_ya`, `_av_xi`, `_av_yi`, `_av_x`, `_av_y`, `_av_z` |
| `arith s a`, `card s = 4` | `_av`, `_av_a`, `_av_xy`, `_av_xz`, `_av_yz`, `_av_xyi`, `_av_xzi`, `_av_yzi` |
| `arith s a`, `card s = 8` | 3D `_av` |
| `harm s a`, `card s = 2` | `_harm_xa`, `_harm_ya`, `_harm_x`, `_harm_y`, `_harm_z` |
| `harm s a`, `card s = 4` | `_harm`, `_harm_a`, `_harm_xy`, `_harm_xz`, `_harm_yz`, `_harm_xyi`, `_harm_xzi`, `_harm_yzi` |
-/
namespace JustRelax.Averages

variable {ι K : Type*} [Field K]

/-- Arithmetic mean `Σ a / n` over the `n` cells of `s`. -/
def arith (s : Finset ι) (a : ι → K) : K := (∑ i ∈ s, a i) / s.card

/-- Harmonic mean `n / Σ (1 / a)` over the `n` cells of `s`: `n * inv(mysum(inv, A, …))`. -/
def harm (s : Finset ι) (a : ι → K) : K := s.card / ∑ i ∈ s, (a i)⁻¹

theorem arith_const (s : Finset ι) (hs : s.Nonempty) (c : K) [CharZero K] :
    arith s (fun _ => c) = c := by
  have : (s.card : K) ≠ 0 := Nat.cast_ne_zero.mpr hs.card_pos.ne'
  simp [arith, Finset.sum_const, nsmul_eq_mul]
  field_simp

theorem harm_const (s : Finset ι) (hs : s.Nonempty) {c : K} (hc : c ≠ 0) [CharZero K] :
    harm s (fun _ => c) = c := by
  have : (s.card : K) ≠ 0 := Nat.cast_ne_zero.mpr hs.card_pos.ne'
  simp [harm, Finset.sum_const, nsmul_eq_mul]
  field_simp

section Ordered

variable [LinearOrder K] [IsStrictOrderedRing K]

/-- `n² ≤ (Σ a)(Σ 1/a)` for positive `a`: the AM–HM inequality without square roots. -/
theorem card_sq_le_sum_mul_sum_inv (s : Finset ι) (a : ι → K) (ha : ∀ i ∈ s, 0 < a i) :
    (s.card : K) ^ 2 ≤ (∑ i ∈ s, a i) * ∑ i ∈ s, (a i)⁻¹ := by
  have key : ∀ i ∈ s, ∀ j ∈ s, (2 : K) ≤ a i * (a j)⁻¹ + a j * (a i)⁻¹ := by
    intro i hi j hj
    have hi' := ha i hi
    have hj' := ha j hj
    have h : a i * (a j)⁻¹ + a j * (a i)⁻¹ - 2 = (a i - a j) ^ 2 / (a i * a j) := by
      field_simp
      ring
    have : 0 ≤ (a i - a j) ^ 2 / (a i * a j) := by positivity
    linarith
  have hsum := Finset.sum_le_sum fun i hi => Finset.sum_le_sum fun j hj => key i hi j hj
  have hprod : ∀ f g : ι → K, ∑ i ∈ s, ∑ j ∈ s, f i * g j = (∑ i ∈ s, f i) * ∑ j ∈ s, g j :=
    fun f g => (Finset.sum_mul_sum s s f g).symm
  simp only [Finset.sum_add_distrib, Finset.sum_const, nsmul_eq_mul] at hsum
  rw [hprod a (fun j => (a j)⁻¹), Finset.sum_comm, hprod a (fun j => (a j)⁻¹)] at hsum
  nlinarith [hsum]

theorem sum_inv_pos (s : Finset ι) (hs : s.Nonempty) (a : ι → K) (ha : ∀ i ∈ s, 0 < a i) :
    0 < ∑ i ∈ s, (a i)⁻¹ :=
  Finset.sum_pos (fun i hi => inv_pos.mpr (ha i hi)) hs

/-- The harmonic mean of positive values never exceeds their arithmetic mean. -/
theorem harm_le_arith (s : Finset ι) (hs : s.Nonempty) (a : ι → K) (ha : ∀ i ∈ s, 0 < a i) :
    harm s a ≤ arith s a := by
  have hn : (0 : K) < s.card := Nat.cast_pos.mpr hs.card_pos
  have hS := sum_inv_pos s hs a ha
  unfold harm arith
  rw [div_le_div_iff₀ hS hn]
  nlinarith [card_sq_le_sum_mul_sum_inv s a ha]

/-- A lower bound of the values bounds their harmonic mean. -/
theorem le_harm (s : Finset ι) (hs : s.Nonempty) (a : ι → K) {m : K} (hm : 0 < m)
    (ha : ∀ i ∈ s, m ≤ a i) : m ≤ harm s a := by
  have hpos : ∀ i ∈ s, 0 < a i := fun i hi => lt_of_lt_of_le hm (ha i hi)
  have hS := sum_inv_pos s hs a hpos
  have hle : ∑ i ∈ s, (a i)⁻¹ ≤ s.card * m⁻¹ := by
    calc ∑ i ∈ s, (a i)⁻¹ ≤ ∑ _i ∈ s, m⁻¹ :=
          Finset.sum_le_sum fun i hi => inv_anti₀ hm (ha i hi)
      _ = s.card * m⁻¹ := by simp [Finset.sum_const, nsmul_eq_mul]
  unfold harm
  rw [le_div_iff₀ hS]
  calc m * ∑ i ∈ s, (a i)⁻¹ ≤ m * (s.card * m⁻¹) := mul_le_mul_of_nonneg_left hle hm.le
    _ = s.card := by field_simp

/-- An upper bound of the values bounds their arithmetic mean. -/
theorem arith_le (s : Finset ι) (hs : s.Nonempty) (a : ι → K) {M : K}
    (ha : ∀ i ∈ s, a i ≤ M) : arith s a ≤ M := by
  have hn : (0 : K) < s.card := Nat.cast_pos.mpr hs.card_pos
  unfold arith
  rw [div_le_iff₀ hn]
  calc ∑ i ∈ s, a i ≤ ∑ _i ∈ s, M := Finset.sum_le_sum ha
    _ = M * s.card := by simp [Finset.sum_const, nsmul_eq_mul, mul_comm]

/-- `min ≤ harm ≤ arith ≤ max` for positive values bounded by `m` and `M`. -/
theorem harm_arith_bounds (s : Finset ι) (hs : s.Nonempty) (a : ι → K) {m M : K} (hm : 0 < m)
    (hlo : ∀ i ∈ s, m ≤ a i) (hhi : ∀ i ∈ s, a i ≤ M) :
    m ≤ harm s a ∧ harm s a ≤ arith s a ∧ arith s a ≤ M :=
  ⟨le_harm s hs a hm hlo,
    harm_le_arith s hs a fun i hi => lt_of_lt_of_le hm (hlo i hi),
    arith_le s hs a hhi⟩

end Ordered

open JustRelax.Grid

/-- The four-corner average (`vertex2center!`, `_av`) of a bilinear field on any nonuniform
tensor-product cell is its value at the cell center. -/
theorem corner_average_bilinear [CharZero K] (x y : ℕ → K) (a b c d : K) (i j : ℕ) :
    let f := fun k l => a + b * x k + c * y l + d * x k * y l
    (f i j + f (i + 1) j + f i (j + 1) + f (i + 1) (j + 1)) / 4 =
      a + b * center x i + c * center y j + d * center x i * center y j := by
  simp only [center]
  field_simp
  ring

/-- The unweighted average of the two cell-center values next to interior node `j + 1`
(`center2vertex!`, `_av_xa` on cell values) misses an affine field `a + b x` at the node by
`b (width (j + 1) - width j) / 4`: exact only where neighboring cells have equal widths. -/
theorem center_average_affine_error [CharZero K] (x : ℕ → K) (a b : K) (j : ℕ) :
    ((a + b * center x j) + (a + b * center x (j + 1))) / 2 - (a + b * x (j + 1)) =
      b * (width x (j + 1) - width x j) / 4 := by
  simp only [center, width]
  field_simp
  ring

end JustRelax.Averages
