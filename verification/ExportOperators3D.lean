module

public import JustRelax

public section

/-!
Reference data of the 3D DYREL kernels, evaluated with the definitions of `JustRelax/Reference3D.lean`.
The inputs come from the generator of `JustRelax/ReferenceInputs.lean`.
-/

open JustRelax.Reference3D JustRelax.ReferenceInputs

abbrev Grid3 := Array (Array (Array Rat))

def gridOf (nx ny nz : Nat) (f : Nat → Nat → Nat → Rat) : Grid3 :=
  Array.ofFn fun i : Fin nx => Array.ofFn fun j : Fin ny => Array.ofFn fun l : Fin nz => f i j l

/-- `nx` by `ny` by `nz` values, the first index running fastest. -/
def drawGrid (nx ny nz : Nat) (g : Gen Rat) : Gen Grid3 := do
  let mut qs := #[]
  for _ in [0:nx * ny * nz] do
    qs := qs.push (← g)
  return gridOf nx ny nz fun i j l => qs[i + nx * (j + ny * l)]!

/-- Values outside the array are 0. -/
def at3 (a : Grid3) (i j l : Nat) : Rat := ((a.getD i #[]).getD j #[]).getD l 0

/-! ### Cases -/

structure Rocks where
  c : Grid3
  v : Grid3
  fx : Grid3
  fy : Grid3
  fz : Grid3
  yz : Grid3
  xz : Grid3
  xy : Grid3

/-- Walls: ghost over first interior velocity at the west, east, south, north, bottom and top wall. -/
structure Options where
  walls : List Rat := [1, 1, 1, 1, 1, 1]
  invGdt : Rat := 0
  rock : Option (Nat → Nat → Nat → Gen Rocks) := none
  θdt : Rat := 0

/-- Independent fractions at every location. -/
def randomRocks (nx ny nz : Nat) : Gen Rocks := do
  return { c := ← drawGrid nx ny nz drawFraction,
           v := ← drawGrid (nx + 1) (ny + 1) (nz + 1) drawFraction,
           fx := ← drawGrid (nx + 1) ny nz drawFraction, fy := ← drawGrid nx (ny + 1) nz drawFraction,
           fz := ← drawGrid nx ny (nz + 1) drawFraction,
           yz := ← drawGrid nx (ny + 1) (nz + 1) drawFraction,
           xz := ← drawGrid (nx + 1) ny (nz + 1) drawFraction,
           xy := ← drawGrid (nx + 1) (ny + 1) nz drawFraction }

/-- A stepped surface in the cell layer below the top one, which is air. In the first two columns along
x the cut cells are filled to 3/8 and the z-faces above them are dry, so their pressure and those faces
are eliminated. In the others they are filled to 3/4 and those faces hold 1/4. -/
def steppedRocks (nx ny nz : Nat) : Gen Rocks := do
  let cut := nz - 2
  let cell (i _ l : Nat) : Rat := if l < cut then 1 else if l = cut then (if i < 2 then 3 / 8 else 3 / 4) else 0
  let node (i _ l : Nat) : Rat :=
    if l < cut then 1 else if l = cut then (if i < 2 then 7 / 8 else 1)
    else if l = cut + 1 then (if i < 2 then 0 else 1 / 4) else 0
  return { c := gridOf nx ny nz cell, v := gridOf (nx + 1) (ny + 1) (nz + 1) node,
           fx := gridOf (nx + 1) ny nz cell, fy := gridOf nx (ny + 1) nz cell,
           fz := gridOf nx ny (nz + 1) node, yz := gridOf nx (ny + 1) (nz + 1) node,
           xz := gridOf (nx + 1) ny (nz + 1) node, xy := gridOf (nx + 1) (ny + 1) nz cell }

def wallName (r : List Rat) : String := String.join (r.map fun g => if g = 1 then "f" else "n")

/-- Size, name and options. The letters of `walls-…` are the west, east, south, north, bottom and top
wall, `f` for free slip and `n` for no slip. -/
def cases : List ((Nat × Nat × Nat) × String × Options) :=
  let walls (n : Nat × Nat × Nat) (invGdt : Rat) (r : List Rat) := (n, s!"walls-{wallName r}",
    { walls := r, invGdt : Options })
  [walls (3, 4, 5) 0 [1, 1, 1, 1, 1, 1],
   walls (3, 4, 5) (1 / 64) [-1, -1, -1, -1, -1, -1],
   walls (4, 3, 3) (1 / 1024) [-1, 1, 1, 1, 1, 1],
   walls (3, 4, 3) 0 [1, -1, 1, 1, 1, 1],
   walls (3, 3, 4) (1 / 64) [1, 1, -1, 1, 1, 1],
   walls (4, 3, 3) (1 / 1024) [1, 1, 1, -1, 1, 1],
   walls (3, 4, 3) 0 [1, 1, 1, 1, -1, 1],
   walls (3, 3, 4) (1 / 64) [1, 1, 1, 1, 1, -1],
   ((3, 4, 5), "load", { θdt := 1 / 2 }),
   ((4, 3, 4), "load-walls", { walls := [-1, 1, 1, -1, -1, 1], θdt := 1 / 2, invGdt := 1 / 64 }),
   ((4, 3, 5), "variational-stepped", { walls := [1, 1, 1, 1, -1, 1], rock := some steppedRocks, invGdt := 1 / 64 }),
   ((4, 3, 5), "variational-stepped-load", { rock := some steppedRocks, θdt := 1 / 2 }),
   ((4, 4, 4), "variational-random", { walls := [-1, 1, 1, -1, 1, 1], rock := some randomRocks }),
   ((4, 4, 4), "variational-random-load", { rock := some randomRocks, invGdt := 1 / 64, θdt := 1 / 2 })]

/-! ### Output -/

def gridText (nx ny nz : Nat) (f : Nat → Nat → Nat → Rat) : String :=
  listText <| (List.range nz).flatMap fun l => (List.range ny).flatMap fun j =>
    (List.range nx).map fun i => f i j l

def emitCase (n : Nat × Nat × Nat) (name : String) (o : Options) : Gen (IO Unit) := do
  let (nx, ny, nz) := n
  let xs ← drawNodes nx
  let ys ← drawNodes ny
  let zs ← drawNodes nz
  let ηs ← drawGrid nx ny nz drawViscosity
  let γs ← drawGrid nx ny nz (return 16 * (← drawViscosity))
  let rocks ← o.rock.mapM fun f => f nx ny nz
  let ρs ← drawGrid nx ny nz (if o.θdt = 0 then return 0 else return 64 * (1 + (← drawSigned)))
  let us ← drawGrid (nx + 1) ny nz drawSigned
  let vs ← drawGrid nx (ny + 1) nz drawSigned
  let ws ← drawGrid nx ny (nz + 1) drawSigned
  let (N, M, L) := (nx - 1, ny - 1, nz - 1)
  let x : Nat → Rat := fun i => xs[i]!
  let y : Nat → Rat := fun i => ys[i]!
  let z : Nat → Rat := fun i => zs[i]!
  let one : Values := fun _ _ _ => 1
  let ϕ : Rock := match rocks with
    | none => ⟨one, one, one, one, one, one, one, one⟩
    | some r => ⟨at3 r.c, at3 r.v, at3 r.fx, at3 r.fy, at3 r.fz, at3 r.yz, at3 r.xz, at3 r.xy⟩
  let m : Material := ⟨at3 ηs, at3 γs, o.invGdt, at3 ρs, o.θdt⟩
  let a := opCoeffs z N M L ϕ m
  let ratio (side : Nat) : Fin 3 → Fin 3 → Rat := fun _ d => o.walls[2 * d.val + side]!
  let lo := ratio 0
  let hi := ratio 1
  -- velocities vanish on the walls and on faces without rock
  let u : Values := fun k j l => if 0 < k ∧ k < nx ∧ 0 < ϕ.fx k j l then at3 us k j l else 0
  let v : Values := fun i m l => if 0 < m ∧ m < ny ∧ 0 < ϕ.fy i m l then at3 vs i m l else 0
  let w : Values := fun i j q => if 0 < q ∧ q < nz ∧ 0 < ϕ.fz i j q then at3 ws i j q else 0
  let ρ := rockLoad ϕ m
  -- rows of eliminated velocities are 0
  let emitRows (key : String) (X Y Z : Values) : IO Unit := do
    emit name s!"{key}x" <| gridText N ny nz fun k j l => if 0 < ϕ.fx (k + 1) j l then X k j l else 0
    emit name s!"{key}y" <| gridText nx M nz fun i m l => if 0 < ϕ.fy i (m + 1) l then Y i m l else 0
    emit name s!"{key}z" <| gridText nx ny L fun i j q => if 0 < ϕ.fz i j (q + 1) then Z i j q else 0
  return do
    emit name "x" (listText xs.toList)
    emit name "y" (listText ys.toList)
    emit name "z" (listText zs.toList)
    emit name "ghosts" (listText o.walls)
    emit name "eta" (gridText nx ny nz m.η)
    emit name "gamma" (gridText nx ny nz m.γ)
    emit name "invGdt" (rationalText o.invGdt)
    if o.rock.isSome then
      emit name "rock_center" (gridText nx ny nz ϕ.c)
      emit name "rock_vertex" (gridText (nx + 1) (ny + 1) (nz + 1) ϕ.v)
      emit name "rock_Vx" (gridText (nx + 1) ny nz ϕ.fx)
      emit name "rock_Vy" (gridText nx (ny + 1) nz ϕ.fy)
      emit name "rock_Vz" (gridText nx ny (nz + 1) ϕ.fz)
      emit name "rock_yz" (gridText nx (ny + 1) (nz + 1) ϕ.yz)
      emit name "rock_xz" (gridText (nx + 1) ny (nz + 1) ϕ.xz)
      emit name "rock_xy" (gridText (nx + 1) (ny + 1) nz ϕ.xy)
    if o.θdt ≠ 0 then
      emit name "rhog" (gridText nx ny nz m.ρg)
      emit name "theta_dt" (rationalText o.θdt)
    emitRows "D" (diagX x y z M L a) (diagY x y z N L a) (diagZ x y z N M a)
    emitRows "C" (sumX x y z M L a) (sumY x y z N L a) fun i j q =>
      sumZ x y z N M a i j q + advectionSum x y N M o.θdt ρ i j q
    emitRows "V" (fun k j l => u (k + 1) j l) (fun i m l => v i (m + 1) l) fun i j q => w i j (q + 1)
    emitRows "AV" (rowX x y z N M L lo hi a u v w) (rowY x y z N M L lo hi a u v w) fun i j q =>
      rowZ x y z N M L lo hi a u v w i j q - advection x y N M u v o.θdt ρ i j q

def main : IO Unit := do
  IO.println "# Generated by verification/ExportOperators3D.lean."
  IO.println "# case<TAB>quantity<TAB>values; rationals are numerator/denominator, the first index runs fastest."
  IO.println "# ghosts: ghost over first interior velocity at the west, east, south, north, bottom and top wall, 1 free slip, -1 no slip."
  IO.println "# Suffixes x, y and z: rows of Vx, Vy and Vz at the interior velocity nodes, 0 where the velocity is eliminated."
  IO.println "# D: diagonal, C: sum of the absolute entries as the solver estimates it, AV: operator applied to V."
  for ((n, name, o), k) in cases.zipIdx do
    ((emitCase n name o).run (301 + k)).1
