module

public import JustRelax

public section

/-!
Reference data of the 3D DYREL kernels, evaluated with the definitions of `JustRelax/Reference3D.lean`.
The inputs come from the generator of `JustRelax/ReferenceInputs.lean`.
-/

open JustRelax.Reference3D JustRelax.ReferenceInputs JustRelax.Grid
open JustRelax.Reference (velDist)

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

/-- The rock fraction `f x y z` at every location, with coordinates in cell widths from the
lower corner of the grid. -/
def levelRocks (f : Rat → Rat → Rat → Rat) (nx ny nz : Nat) : Gen Rocks := do
  let loc (dx dy dz : Rat) (i j l : Nat) : Rat := f (i + dx) (j + dy) (l + dz)
  return { c := gridOf nx ny nz (loc (1 / 2) (1 / 2) (1 / 2)), v := gridOf (nx + 1) (ny + 1) (nz + 1) (loc 0 0 0),
           fx := gridOf (nx + 1) ny nz (loc 0 (1 / 2) (1 / 2)), fy := gridOf nx (ny + 1) nz (loc (1 / 2) 0 (1 / 2)),
           fz := gridOf nx ny (nz + 1) (loc (1 / 2) (1 / 2) 0), yz := gridOf nx (ny + 1) (nz + 1) (loc (1 / 2) 0 0),
           xz := gridOf (nx + 1) ny (nz + 1) (loc 0 (1 / 2) 0), xy := gridOf (nx + 1) (ny + 1) nz (loc 0 0 (1 / 2)) }

/-- Rock below a sloping surface that crosses the cell layer below the top one. -/
def slabRocks (nx ny nz : Nat) : Gen Rocks :=
  levelRocks (fun x y z => max 0 (min 1 ((nz : Rat) - 3 / 2 + x / 8 + y / 16 - z))) nx ny nz

/-- Rock everywhere but in cell (1, 1, 2) and its six faces, a pocket of air the rock encloses. -/
def airPocketRocks (nx ny nz : Nat) : Gen Rocks :=
  levelRocks (fun x y z => if (x - 3 / 2) ^ 2 + (y - 3 / 2) ^ 2 + (z - 5 / 2) ^ 2 < 1 / 2 then 0 else 1) nx ny nz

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
   ((4, 4, 5), "variational-slab", { walls := [-1, 1, 1, -1, 1, 1], rock := some slabRocks }),
   ((4, 3, 5), "variational-slab-load", { rock := some slabRocks, invGdt := 1 / 64, θdt := 1 / 2 }),
   ((3, 3, 4), "variational-air-pocket", { walls := [1, 1, -1, 1, -1, 1], rock := some airPocketRocks, θdt := 1 / 2 })]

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
  let (N, M, L) := (nx - 1, ny - 1, nz - 1)
  let us ← drawGrid (nx + 1) ny nz drawSigned
  let vs ← drawGrid nx (ny + 1) nz drawSigned
  let ws ← drawGrid nx ny (nz + 1) drawSigned
  let rs ← drawGrid N ny nz drawSigned
  let ss ← drawGrid nx M nz drawSigned
  let ts ← drawGrid nx ny L drawSigned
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
  -- FSAI with the pattern {self, W, S, B}: component `c` and indices `i j l` of a momentum row
  let rowSize : Nat → Nat × Nat × Nat
    | 0 => (N, ny, nz)
    | 1 => (nx, M, nz)
    | _ => (nx, ny, L)
  let inRows (c i j l : Nat) : Bool := let (p, q, r) := rowSize c; i < p && j < q && l < r
  let rock : Nat → Nat → Nat → Nat → Bool
    | 0, k, j, l => 0 < ϕ.fx (k + 1) j l
    | 1, i, m, l => 0 < ϕ.fy i (m + 1) l
    | _, i, j, q => 0 < ϕ.fz i j (q + 1)
  let vol : Nat → Nat → Nat → Nat → Rat
    | 0, i, j, l => cdist x i * width y j * width z l
    | 1, i, j, l => width x i * cdist y j * width z l
    | _, i, j, l => width x i * width y j * cdist z l
  let diag : Nat → Nat → Nat → Nat → Rat
    | 0, i, j, l => diagX x y z M L a i j l
    | 1, i, j, l => diagY x y z N L a i j l
    | _, i, j, l => diagZ x y z N M a i j l
  let act (c i j l : Nat) : Bool := inRows c i j l && rock c i j l && 0 < diag c i j l
  let SD (c i j l : Nat) : Rat := if act c i j l then vol c i j l * diag c i j l else 1
  let normal (i j l : Nat) : Rat := a.g i j l + 4 / 3 * a.e i j l
  -- the term of the diagonal for the lower neighbor along axis `d`, times the control volume
  let low : Nat → Nat → Nat → Nat → Nat → Rat
    | 0, 0, i, j, l => normal i j l * width y j * width z l / width x i
    | 0, 1, i, j, l => a.hxy (i + 1) j l * cdist x i * width z l / velDist y M j
    | 0, _, i, j, l => a.hxz (i + 1) j l * cdist x i * width y j / velDist z L l
    | 1, 0, i, j, l => a.hxy i (j + 1) l * cdist y j * width z l / velDist x N i
    | 1, 1, i, j, l => normal i j l * width x i * width z l / width y j
    | 1, _, i, j, l => a.hyz i (j + 1) l * width x i * cdist y j / velDist z L l
    | _, 0, i, j, l => a.hxz i j (l + 1) * width y j * cdist z l / velDist x N i
    | _, 1, i, j, l => a.hyz i j (l + 1) * width x i * cdist z l / velDist y M j
    | _, _, i, j, l => normal i j l * width x i * width y j / width z l
  let lower : Nat → Nat → Nat → Nat → Option (Nat × Nat × Nat)
    | 0, i, j, l => if 0 < i then some (i - 1, j, l) else none
    | 1, i, j, l => if 0 < j then some (i, j - 1, l) else none
    | _, i, j, l => if 0 < l then some (i, j, l - 1) else none
  let upper : Nat → Nat → Nat → Nat → Nat × Nat × Nat
    | 0, i, j, l => (i + 1, j, l)
    | 1, i, j, l => (i, j + 1, l)
    | _, i, j, l => (i, j, l + 1)
  -- `G` has `g` on the diagonal and `f g` at the lower neighbors
  let f (c d i j l : Nat) : Rat := match lower d i j l with
    | some (p, q, r) => if act c i j l && act c p q r then low c d i j l / SD c p q r else 0
    | none => 0
  let pivot (c i j l : Nat) : Rat := SD c i j l - (List.range 3).foldl (fun s d => s + low c d i j l * f c d i j l) 0
  let g2 (c i j l : Nat) : Rat := if act c i j l then 1 / pivot c i j l else 0
  let tables (F : Nat → Nat → Nat → Nat → Rat) : Array Grid3 :=
    #[0, 1, 2].map fun c => let (p, q, r) := rowSize c; gridOf p q r (F c)
  -- `M y = Σ_r g_r² (v_r · y) v_r`, with `v_r` the row of `G` over `g_r`
  let applyM (y : Array Grid3) : Array Grid3 :=
    let yv (c : Nat) (n : Option (Nat × Nat × Nat)) : Rat := match n with
      | some (p, q, r) => at3 y[c]! p q r
      | none => 0
    let w := tables fun c i j l =>
      g2 c i j l * (at3 y[c]! i j l + (List.range 3).foldl (fun s d => s + f c d i j l * yv c (lower d i j l)) 0)
    tables fun c i j l => at3 w[c]! i j l + (List.range 3).foldl (fun s d =>
      let (p, q, r) := upper d i j l; s + f c d p q r * at3 w[c]! p q r) 0
  let F := tables fun c i j l => if act c i j l then pivot c i j l else 1
  let positive := (List.range 3).all fun c => let (p, q, r) := rowSize c
    (List.range p).all fun i => (List.range q).all fun j => (List.range r).all fun l => 0 < at3 F[c]! i j l
  let rTab : Array Grid3 := #[gridOf N ny nz (at3 rs), gridOf nx M nz (at3 ss), gridOf nx ny L (at3 ts)]
  let Mr := applyM (tables fun c i j l => vol c i j l * at3 rTab[c]! i j l)
  let AVrow : Nat → Nat → Nat → Nat → Rat
    | 0, k, j, l => rowX x y z N M L lo hi a u v w k j l
    | 1, i, m, l => rowY x y z N M L lo hi a u v w i m l
    | _, i, j, q => rowZ x y z N M L lo hi a u v w i j q
  let MAV := applyM (tables fun c i j l => if rock c i j l then vol c i j l * AVrow c i j l else 0)
  let table3 (key : String) (T : Array Grid3) := emitRows key (at3 T[0]!) (at3 T[1]!) (at3 T[2]!)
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
    -- a pivot that is not positive marks a singular operator, which has no FSAI factor
    if positive then
      table3 "g2" (tables g2)
      table3 "ggW" (tables fun c i j l => f c 0 i j l * g2 c i j l)
      table3 "ggS" (tables fun c i j l => f c 1 i j l * g2 c i j l)
      table3 "ggB" (tables fun c i j l => f c 2 i j l * g2 c i j l)
      table3 "r" rTab
      table3 "Mr" Mr
      -- the horizontal free-surface term is not part of `S A`
      if o.θdt = 0 then
        table3 "MAV" MAV
    else
      emit name "singular" "1/1"

def main : IO Unit := do
  IO.println "# Generated by verification/ExportOperators3D.lean."
  IO.println "# case<TAB>quantity<TAB>values; rationals are numerator/denominator, the first index runs fastest."
  IO.println "# ghosts: ghost over first interior velocity at the west, east, south, north, bottom and top wall, 1 free slip, -1 no slip."
  IO.println "# Suffixes x, y and z: rows of Vx, Vy and Vz at the interior velocity nodes, 0 where the velocity is eliminated."
  IO.println "# D: diagonal, C: sum of the absolute entries as the solver estimates it, AV: operator applied to V."
  IO.println "# g2, ggW, ggS, ggB: g², g·gW, g·gS, g·gB of the FSAI factor. Mr = GᵀG S r, MAV = GᵀG S A V."
  IO.println "# singular: a pivot of the FSAI factor is not positive, and the case has no factor."
  for ((n, name, o), k) in cases.zipIdx do
    ((emitCase n name o).run (301 + k)).1
