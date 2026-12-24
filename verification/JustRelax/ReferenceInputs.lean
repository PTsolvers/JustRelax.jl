module

public import Mathlib.Algebra.Order.Field.Basic
public import Mathlib.Data.Rat.Init

@[expose] public section

/-!
Pseudo-random inputs and text output of `ExportPreconditioners.lean` and `ExportOperators3D.lean`.

The inputs come from the linear congruential generator `s ↦ (1103515245 s + 12345) mod 2³¹`, seeded per
case, whose draw from `0, …, n - 1` is `(s / 2¹⁶) mod n`. They are dyadic, so `Float64` holds them
exactly.
-/
namespace JustRelax.ReferenceInputs

def rationalText (q : Rat) : String := s!"{q.num}/{q.den}"

def listText (qs : List Rat) : String := String.intercalate "," (qs.map rationalText)

/-- One line of a fixture. -/
def emit (name key value : String) : IO Unit := IO.println s!"{name}\t{key}\t{value}"

abbrev Gen := StateM Nat

def draw (n : Nat) : Gen Nat := do
  let s := (1103515245 * (← get) + 12345) % 2 ^ 31
  set s
  return s / 2 ^ 16 % n

/-- `n + 1` nodes with cell widths between 1/4 and 7/4. -/
def drawNodes (n : Nat) : Gen (Array Rat) := do
  let mut x := #[(-3 / 8 : Rat)]
  for _ in [0:n] do
    x := x.push (x.back! + (4 + (← draw 25) : Nat) / 16)
  return x

/-- Between 1 and 7680, uniform in the exponent. -/
def drawViscosity : Gen Rat := do
  let e ← draw 13
  return 2 ^ e * (1 + (← draw 8 : Nat) / 8)

/-- Between -1 and 1. -/
def drawSigned : Gen Rat := return ((← draw 65 : Nat) - 32) / 32

/-- A rock fraction: 1 with probability 1/2, 0 with probability 1/8, otherwise a cut value. -/
def drawFraction : Gen Rat := do
  match ← draw 8 with
  | 0 => return 0
  | 1 | 2 | 3 => return (1 + (← draw 15) : Nat) / 16
  | _ => return 1

end JustRelax.ReferenceInputs
