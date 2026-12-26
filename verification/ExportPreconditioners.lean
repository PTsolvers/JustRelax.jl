module

public import JustRelax

public section

/-!
Reference data of the preconditioner kernels, evaluated with the definitions of
`JustRelax/Reference.lean`, `JustRelax/BPXTransfers.lean` and `JustRelax/BPXPeriodic.lean`. The 3D transfers
are the products of `JustRelax/BPX3D.lean`.

The inputs come from the generator of `JustRelax/ReferenceInputs.lean`.
-/

open JustRelax.Reference JustRelax.ReferenceInputs JustRelax.FSAIBound

/-! ### Random inputs -/

abbrev Grid2 := Array (Array Rat)

/-- `nx` by `ny` values, the first index running fastest. -/
def drawGrid (nx ny : Nat) (g : Gen Rat) : Gen Grid2 := do
  let mut rows := Array.replicate nx #[]
  for _ in [0:ny] do
    for i in [0:nx] do
      let q ← g
      rows := rows.modify i (·.push q)
  return rows

def gridOf (nx ny : Nat) (f : Nat → Nat → Rat) : Grid2 :=
  Array.ofFn fun i : Fin nx => Array.ofFn fun j : Fin ny => f i j

/-- Values outside the array are 0. -/
def at2 (a : Grid2) (i j : Nat) : Rat := (a.getD i #[]).getD j 0

def gridText (a : Grid2) : String :=
  listText <| (List.range (a.getD 0 #[]).size).flatMap fun j => (List.range a.size).map fun i => at2 a i j

/-! ### Cases -/

structure Rocks where
  c : Grid2
  v : Grid2
  fx : Grid2
  fy : Grid2

/-- One problem on `N + 1` by `M + 1` cells. `fixedX` and `fixedY` mark prescribed velocities. -/
structure Problem where
  name : String
  N : Nat
  M : Nat
  x : Array Rat
  y : Array Rat
  walls : Walls
  η : Grid2
  ηv : Grid2
  γ : Grid2
  invGdt : Rat
  fixedX : Grid2
  fixedY : Grid2
  rock : Option Rocks
  ρg : Grid2
  θdt : Rat

structure Options where
  walls : Walls := ⟨1, 1, 1, 1⟩
  invGdt : Rat := 0
  prescribed : Bool := false
  rock : Option (Nat → Nat → Gen Rocks) := none
  θdt : Rat := 0

def drawProblem (name : String) (nx ny : Nat) (o : Options) : Gen Problem := do
  let x ← drawNodes nx
  let y ← drawNodes ny
  let η ← drawGrid nx ny drawViscosity
  let ηv ← drawGrid (nx + 1) (ny + 1) drawViscosity
  let γ ← drawGrid nx ny (return 16 * (← drawViscosity))
  let mark : Gen Rat := do if o.prescribed && (← draw 4) = 0 then return 1 else return 0
  let fixedX ← drawGrid (nx - 1) ny mark
  let fixedY ← drawGrid nx (ny - 1) mark
  let rock ← o.rock.mapM fun f => f nx ny
  let ρg ← drawGrid nx ny (if o.θdt = 0 then return 0 else return 64 * (1 + (← drawSigned)))
  return { name, N := nx - 1, M := ny - 1, x, y, walls := o.walls, η, ηv, γ, invGdt := o.invGdt,
           fixedX, fixedY, rock, ρg, θdt := o.θdt }

/-- Independent fractions at every location. -/
def randomRocks (nx ny : Nat) : Gen Rocks := do
  return { c := ← drawGrid nx ny drawFraction, v := ← drawGrid (nx + 1) (ny + 1) drawFraction,
           fx := ← drawGrid (nx + 1) ny drawFraction, fy := ← drawGrid nx (ny + 1) drawFraction }

/-- A stepped surface in the cell row below the top one, which is air. In the first three columns the cut
cells are filled to 3/8 and the faces above them are dry, so their pressure and those faces are
eliminated. In the others they are filled to 3/4 and those faces hold 1/4. -/
def steppedRocks (nx ny : Nat) : Gen Rocks := do
  let cut := ny - 2
  let cell (i j : Nat) : Rat := if j < cut then 1 else if j = cut then (if i < 3 then 3 / 8 else 3 / 4) else 0
  let face (i j : Nat) : Rat :=
    if j < cut then 1 else if j = cut then (if i < 3 then 7 / 8 else 1)
    else if j = cut + 1 then (if i < 3 then 0 else 1 / 4) else 0
  return { c := gridOf nx ny cell, v := gridOf (nx + 1) (ny + 1) face,
           fx := gridOf (nx + 1) ny cell, fy := gridOf nx (ny + 1) face }

def allWalls : List Walls :=
  (List.range 16).map fun k =>
    let r (b : Nat) : Rat := if k / 2 ^ b % 2 = 0 then 1 else -1
    ⟨r 0, r 1, r 2, r 3⟩

def wallName (r : Walls) : String :=
  String.join ([r.w, r.e, r.s, r.n].map fun g => if g = 1 then "f" else "n")

def sizes : Array (Nat × Nat) := #[(4, 4), (5, 4), (4, 5), (6, 4)]

def moduli : Array Rat := #[0, 1 / 64, 1 / 1024]

/-- Seed, size, name and options. The letters of `walls-…` are the west, east, south and north wall, `f`
for free slip and `n` for no slip. -/
def problems : List Problem :=
  let walls := allWalls.zipIdx.map fun (r, k) =>
    let (nx, ny) := sizes[k % sizes.size]!
    (k + 1, nx, ny, s!"walls-{wallName r}", { walls := r, invGdt := moduli[k % moduli.size]! : Options })
  let others : List (Nat × Nat × Nat × String × Options) :=
    [(101, 8, 6, "large", { walls := ⟨1, -1, -1, 1⟩, invGdt := 1 / 64 }),
     (102, 6, 5, "prescribed", { walls := ⟨-1, 1, 1, -1⟩, prescribed := true }),
     (103, 5, 5, "load", { walls := ⟨1, 1, -1, 1⟩, θdt := 1 / 2 }),
     (104, 6, 6, "variational-stepped", { walls := ⟨1, 1, -1, 1⟩, rock := some steppedRocks, invGdt := 1 / 64 }),
     (105, 6, 6, "variational-stepped-load", { rock := some steppedRocks, θdt := 1 / 2 }),
     (106, 6, 5, "variational-random", { walls := ⟨-1, 1, 1, -1⟩, rock := some randomRocks }),
     (107, 6, 5, "variational-prescribed", { rock := some randomRocks, prescribed := true, invGdt := 1 / 64 })]
  (walls ++ others).map fun (seed, nx, ny, name, o) => ((drawProblem name nx ny o).run seed).1

/-! ### Output -/

def emitTable {N M : Nat} (name key : String) (f : Node N M → Rat) : IO Unit := do
  emit name s!"{key}x" <| listText <|
    (List.finRange (M + 1)).flatMap fun j => (List.finRange N).map fun k => f (.inl (k, j))
  emit name s!"{key}y" <| listText <|
    (List.finRange M).flatMap fun l => (List.finRange (N + 1)).map fun i => f (.inr (i, l))

def drawTable (N M : Nat) : Gen (Table N M) := do
  let u ← drawGrid N (M + 1) drawSigned
  let v ← drawGrid (N + 1) M drawSigned
  return Table.of fun
    | .inl (k, j) => at2 u k j
    | .inr (i, l) => at2 v i l

def emitProblem (p : Problem) (seed : Nat) : IO Unit := do
  let { name, N, M, .. } := p
  let x : Nat → Rat := fun i => p.x[i]!
  let y : Nat → Rat := fun i => p.y[i]!
  let ϕ : Rock := match p.rock with
    | none => ⟨fun _ _ => 1, fun _ _ => 1, fun _ _ => 1, fun _ _ => 1⟩
    | some r => ⟨at2 r.c, at2 r.v, at2 r.fx, at2 r.fy⟩
  let m : Material := ⟨at2 p.η, at2 p.ηv, at2 p.γ, p.invGdt, at2 p.ρg, p.θdt⟩
  let a := opCoeffs y N M ϕ m
  let b := diagCoeffs y M ϕ m
  let fixed : Node N M → Bool
    | .inl (k, j) => at2 p.fixedX k j = 1
    | .inr (i, l) => at2 p.fixedY i l = 1
  let rock : Node N M → Bool
    | .inl (k, j) => 0 < ϕ.fx (k + 1) j
    | .inr (i, l) => 0 < ϕ.fy i (l + 1)
  -- 0 marks a row without a diagonal, for which the kernels store 1
  let D := Table.of fun s => if rock s then diag x y b s else 0
  let active := Table.of fun s => if 0 < D.get s ∧ !fixed s then 1 else 0
  let act : Node N M → Bool := fun s => active.get s = 1
  let nodes := (List.finRange N).flatMap (fun k => (List.finRange (M + 1)).map fun j => (.inl (k, j) : Node N M)) ++
    (List.finRange (N + 1)).flatMap fun i => (List.finRange M).map fun l => .inr (i, l)
  let F := factor x y b act
  -- `gSq_cast` and `applyM_cast` assume it
  unless nodes.all fun s => 0 < F.sd.get s ∧ (!act s || 0 < F.pivot.get s) do
    throw <| IO.userError s!"{name}: a diagonal or pivot is not positive"
  let west : Node N M → Rat
    | .inl (⟨k + 1, h⟩, j) => coupling x y b act F (.inl (⟨k + 1, h⟩, j)) (.inl (⟨k, by omega⟩, j))
    | .inr (⟨i + 1, h⟩, l) => coupling x y b act F (.inr (⟨i + 1, h⟩, l)) (.inr (⟨i, by omega⟩, l))
    | _ => 0
  let south : Node N M → Rat
    | .inl (k, ⟨j + 1, h⟩) => coupling x y b act F (.inl (k, ⟨j + 1, h⟩)) (.inl (k, ⟨j, by omega⟩))
    | .inr (i, ⟨l + 1, h⟩) => coupling x y b act F (.inr (i, ⟨l + 1, h⟩)) (.inr (i, ⟨l, by omega⟩))
    | _ => 0
  emit name "x" (listText p.x.toList)
  emit name "y" (listText p.y.toList)
  emit name "ghosts" (listText [p.walls.w, p.walls.e, p.walls.s, p.walls.n])
  emit name "eta" (gridText p.η)
  emit name "etav" (gridText p.ηv)
  emit name "gamma" (gridText p.γ)
  emit name "invGdt" (rationalText p.invGdt)
  if !nodes.all (!fixed ·) then
    emitTable name "fixed" fun s => if fixed s then 1 else 0
  if let some r := p.rock then
    emit name "rock_center" (gridText r.c)
    emit name "rock_vertex" (gridText r.v)
    emit name "rock_Vx" (gridText r.fx)
    emit name "rock_Vy" (gridText r.fy)
  if p.θdt ≠ 0 then
    emit name "rhog" (gridText p.ρg)
    emit name "theta_dt" (rationalText p.θdt)
  emitTable name "D" D.get
  emitTable name "g2" F.gSq.get
  emitTable name "ggW" fun s => west s * F.gSq.get s
  emitTable name "ggS" fun s => south s * F.gSq.get s
  let (V, seed) := (drawTable N M).run (seed + 1000)
  let (r, _) := (drawTable N M).run seed
  let sAV := applySA x y act p.walls a V
  emitTable name "V" V.get
  emitTable name "AV" fun s => sAV.get s / volume x y s - match s with
    | .inl _ => 0
    | .inr (i, l) => if act s then advection x N p.θdt (rockLoad ϕ m) (uOf V) i l else 0
  -- `applySA` leaves the horizontal free-surface term out
  if p.θdt = 0 then
    emitTable name "MAV" (applyM x y b act F sAV).get
  emitTable name "r" r.get
  emitTable name "Mr" (applyM x y b act F (Table.of fun s => volume x y s * r.get s)).get

/-! ### Transfers of the multilevel preconditioner -/

open JustRelax.BPXTransfers JustRelax.BPXPeriodic in
/-- Prolongation matrices with fine rows and coarse columns, first index fastest. The restrictions are
their transposes. -/
def emitTransfers (n : Nat) : IO Unit := do
  let out {f : Nat} (name : String) (nodes ghosts : List Rat) (P : Matrix (Fin f) (Fin n) Rat) : IO Unit := do
    let name := s!"transfer-{name}-{n}"
    unless nodes.isEmpty do emit name "nodes" (listText nodes)
    unless ghosts.isEmpty do emit name "ghosts" (listText ghosts)
    emit name "size" (listText [(f : Rat), (n : Rat)])
    emit name "P" <| listText <|
      (List.finRange n).flatMap fun j => (List.finRange f).map fun i => P i j
  let slips : List (String × Rat × Rat) := [("ff", 1, 1), ("fn", 1, -1), ("nf", -1, 1), ("nn", -1, -1)]
  let (x, _) := (drawNodes (2 * n + 3)).run (200 + n)
  let v : Int → Rat := fun i => x[i.toNat]!
  let nodes (cells : Nat) := (x.toList.take (cells + 1))
  out "faces" [] [] (Pface n)
  out "faces-coordinates" (nodes (2 * n + 2)) [] (ofTable (m := 2 * n + 1) fun i => fracParentFaces (tFace v) i n)
  out "faces-merged" (nodes (2 * n + 3)) [] (ofTable (m := 2 * n + 2) fun i => mergedParentFaces (tFaceMerged v n) i n)
  for (s, g₀, g₁) in slips do
    out s!"cells-{s}" [] [g₀, g₁] (Pcell .linear n g₀ g₁)
    out s!"cells-coordinates-{s}" (nodes (2 * n)) [g₀, g₁]
      (ofTable (m := 2 * n) fun i => fracParentCells (tCell v n) i n g₀ g₁)
    out s!"cells-merged-{s}" (nodes (2 * n + 1)) [g₀, g₁]
      (ofTable (m := 2 * n + 1) fun i => mergedParentCells (midBelow v n) (tCellMerged v n) i n g₀ g₁)
  let unit : Int → Rat := uniform 0 1
  out "periodic-faces" [] [] (Pcyc (tFace unit) n)
  out "periodic-faces-coordinates" (nodes (2 * n)) [] (Pcyc (tFace v) n)
  out "periodic-cells" [] [] (Pcyc (ptCell unit n) n)
  out "periodic-cells-coordinates" (nodes (2 * n)) [] (Pcyc (ptCell v n) n)

/-- An axis of a 3D grid with its prolongation matrices for faces and for cells. -/
structure Axis where
  nodes : Array Rat
  periodic : Bool := false
  ghosts : Rat × Rat := (1, 1)
  (faces cells coarseFaces coarseCells : Nat)
  P : Matrix (Fin faces) (Fin coarseFaces) Rat
  Q : Matrix (Fin cells) (Fin coarseCells) Rat

open JustRelax.BPXTransfers JustRelax.BPXPeriodic in
/-- A periodic axis of 4 cells, a nonuniform one of 5 with a merged last cell and a uniform one of 6. -/
def axes3D : Axis × Axis × Axis :=
  let nodes (cells : Nat) : Array Rat := ((drawNodes cells).run (300 + cells)).1
  let at1 (x : Array Rat) : Int → Rat := fun i => x[i.toNat]!
  let v := at1 (nodes 4)
  let w := at1 (nodes 5)
  let u : Array Rat := Array.ofFn fun i : Fin 7 => (i : Nat) / 2
  ({ nodes := nodes 4, periodic := true, faces := 4, cells := 4, coarseFaces := 2, coarseCells := 2,
      P := Pcyc (tFace v) 2, Q := Pcyc (ptCell v 2) 2 },
    { nodes := nodes 5, ghosts := (1, -1), faces := 4, cells := 5, coarseFaces := 1, coarseCells := 2,
      P := ofTable fun i => mergedParentFaces (tFaceMerged w 1) i 1,
      Q := ofTable fun i => mergedParentCells (midBelow w 2) (tCellMerged w 2) i 2 1 (-1) },
    { nodes := u, ghosts := (-1, 1), faces := 5, cells := 6, coarseFaces := 2, coarseCells := 3,
      P := ofTable fun i => fracParentFaces (tFace (at1 u)) i 2,
      Q := ofTable fun i => fracParentCells (tCell (at1 u) 3) i 3 (-1) 1 })

open scoped Kronecker in
/-- Prolongation matrices of the three velocity components, fine rows and coarse columns, first index fastest. -/
def emitTransfers3D (name : String) (x y z : Axis) : IO Unit := do
  let out {a b c A B C : Nat} (key : String) (P : Matrix (Fin a) (Fin A) Rat) (Q : Matrix (Fin b) (Fin B) Rat)
      (R : Matrix (Fin c) (Fin C) Rat) : IO Unit :=
    let M := P ⊗ₖ (Q ⊗ₖ R)
    emit name key <| listText <|
      (List.finRange C).flatMap fun K => (List.finRange B).flatMap fun J => (List.finRange A).flatMap fun I =>
        (List.finRange c).flatMap fun k => (List.finRange b).flatMap fun j => (List.finRange a).map fun i =>
          M (i, j, k) (I, J, K)
  let axes := [x, y, z]
  for (key, a) in ["x", "y", "z"].zip axes do
    emit name key (listText a.nodes.toList)
  emit name "ghosts" (listText (axes.flatMap fun a => [a.ghosts.1, a.ghosts.2]))
  emit name "periodic" (listText (axes.map fun a => if a.periodic then 1 else 0))
  out "Px" x.P y.Q z.Q
  out "Py" x.Q y.P z.Q
  out "Pz" x.Q y.Q z.P

def main : IO Unit := do
  IO.println "# Generated by verification/ExportPreconditioners.lean."
  IO.println "# case<TAB>quantity<TAB>values; rationals are numerator/denominator, the first index runs fastest."
  IO.println "# ghosts: ghost over first interior velocity at the west, east, south and north wall, 1 free slip, -1 no slip."
  IO.println "# Suffixes x and y: rows of Vx and Vy at the interior velocity nodes. D is 0 in rows without a diagonal."
  IO.println "# g2, ggW, ggS: g², g·gW, g·gS of the FSAI factor. Mr = GᵀG S r, MAV = GᵀG S A V."
  IO.println "# transfer-*: prolongation matrix P with fine rows and coarse columns."
  IO.println "# transfer3D-*: Px, Py, Pz for the rows of Vx, Vy, Vz; ghosts at the lower and upper end of each axis, 1 on the periodic one."
  for (p, k) in problems.zipIdx do
    emitProblem p k
  for n in [2, 3, 4] do
    emitTransfers n
  let (a, b, c) := axes3D
  emitTransfers3D "transfer3D-periodic-x" a b c
  emitTransfers3D "transfer3D-periodic-y" c a b
  emitTransfers3D "transfer3D-periodic-z" b c a
