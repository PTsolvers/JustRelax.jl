# Boundary conditions

## Flow boundary conditions

Supported boundary conditions:

1. Free slip

    $\frac{\partial u_t}{\partial n} = 0$ for the tangential velocity $u_t$ at the boundary $\Gamma$

2. No slip

    $u_i = 0$ at the boundary $\Gamma$

3. Periodic velocity or displacement across paired boundaries

### Defining the boundary conditions
We have two ways of defining the boundary condition formulations:
    - `VelocityBoundaryConditions`, and
    - `DisplacementBoundaryConditions`.
The first one is used for the velocity-pressure formulation, and the second one is used for the displacement-pressure formulation. The flow boundary conditions can be switched on and off by setting them as `true` or `false` at the appropriate boundaries. Valid boundary names are `left` and `right`, `top` and `bot`, and for the 3D case, `front` and `back`.


For example, if we want to have free free-slip in every single boundary in a 2D simulation, we need to instantiate `VelocityBoundaryConditions` or `DisplacementBoundaryConditions` as:
```julia
bcs = VelocityBoundaryConditions(;
    no_slip      = (left=false, right=false, top=false, bot=false),
    free_slip    = (left=true, right=true, top=true, bot=true),
)
bcs = DisplacementBoundaryConditions(;
    no_slip      = (left=false, right=false, top=false, bot=false),
    free_slip    = (left=true, right=true, top=true, bot=true),
)
```

The equivalent for the 3D case would be:
```julia
bcs = VelocityBoundaryConditions(;
    no_slip      = (left=false, right=false, top=false, bot=false, front=false, back=false),
    free_slip    = (left=true, right=true, top=true, bot=true, front=true, back=true),
)
bcs = DisplacementBoundaryConditions(;
    no_slip      = (left=false, right=false, top=false, bot=false, front=false, back=false),
    free_slip    = (left=true, right=true, top=true, bot=true, front=true, back=true),
)
```

The face convention is `left/right` = x-min/x-max, `front/back` = y-min/y-max,
and `bot/top` = z-min/z-max in 3D. Flow ghost values are written with the
staggered-grid reflection rules appropriate to each component. The kernels run
on the selected ParallelStencil backend, including CUDA and AMDGPU extensions.

![A 2D box with faces left, right, bot and top, and a 3D box with faces left, right, front, back, bot and top](../assets/bc_faces.svg)

*Face names of the boundary-condition tuples in 2D and 3D, shared by the flow and thermal boundary conditions.*

At a free-slip or no-slip face, `flow_bcs!` writes the ghost row of the
tangential velocity and, for no slip, zeroes the normal velocity on the wall. A
free-slip face leaves the normal velocity on the wall as the caller set it, for
example zero for a closed box or a background strain rate.

Ghost cells on edges and corners belong to faces of two or three directions.
Free-slip and periodic conditions are applied one direction at a time, first
`bot`/`top`, then `front`/`back` in 3D, then `left`/`right`, so a later direction
copies values the earlier ones have set.

![Ghost-node values at a left wall: free slip copies the interior tangential velocity into the ghost column, no slip copies it with the opposite sign and zeroes the normal velocity on the wall](../assets/bc_ghost_nodes.svg)

*Free-slip and no-slip ghost values at the left face of the staggered grid.*

Periodic faces are set through the `periodic` keyword and must be enabled in
pairs (`left`/`right`, `front`/`back`, or `bot`/`top`):

```julia
bcs = VelocityBoundaryConditions(;
    no_slip      = (left=false, right=false, top=false, bot=false),
    free_slip    = (left=false, right=false, top=true,  bot=true),
    periodic     = (left=true,  right=true,  top=false, bot=false),
)
```

![A row of cells along a periodic x direction: each ghost Vy copies the last interior Vy of the opposite side, and Vx on the left and right walls is a single unknown](../assets/bc_periodic.svg)

*Ghost copies of a periodic `left`/`right` pair.*

A face can carry at most one of `no_slip`, `free_slip`, and `periodic`;
the constructor throws otherwise. `free_surface=true` requires a free-slip top
face, which also rules out a periodic one. Faces where all three are `false` are
left untouched by `flow_bcs!`, which is how a prescribed velocity or
displacement is imposed: the caller writes those boundary and ghost values
itself.

#### Free surface at the top boundary

`free_surface=true` makes the top boundary a free surface in `solve_DYREL!`
(2D and 3D) and in the 2D viscous `solve!`; the other solvers reject the flag,
and the variational ones carry free surfaces through `RockRatio` instead. The
top unknowns are eliminated: the surface vertical velocity makes each top cell
divergence-free, the tangential ghost velocities make the surface free of shear
stress, and the top-cell pressure is the normal deviatoric stress plus the
weight of the half cell above its center, `P = τn + ρg (Δz/2 + dt Vn)`, where
`dt` enters only with the solver's free-surface stabilization. The closure
therefore treats the top cells as incompressible: it ignores their
compressibility, thermal expansion, and volume sources, which suits a top layer
of sticky air. The velocity operator stays symmetric, and DYREL's Gershgorin
estimates bound it when the penalty in the top cells is at least `8η/3`, which
the default global penalty meets when the top layer is weak.

With a closed top, the solvers do not fix the absolute pressure: the
Powell–Hestenes passes keep the volume-weighted mean of the initial pressure, so
the pressure level is whatever the initial guess sets. This matters for
pressure-dependent rheology with sticky air, where an initial lithostatic
pressure measured from the top of the air rather than from the rock surface
shifts the yield stress everywhere. Either set `free_surface=true`, which pins
the level at the top of the air, or initialize the pressure from the rock
surface.

![Two boxes with rock below a curved surface and a sticky-air layer above: on the left a closed free-slip top, on the right a stress-free top with free_surface = true](../assets/bc_free_surface.svg)

*Sticky-air layer under a closed top and under a free-surface top.*

#### Periodic boundaries in the Stokes solvers

The two coincident faces of a periodic direction are a single physical plane, so
they share one momentum unknown. That extra unknown only exists if the
containers are built from the boundary conditions, which is what the `bcs`
argument of `StokesArrays` is for:

```julia
bcs    = VelocityBoundaryConditions(; periodic = (left = true, right = true, top = false, bot = false))
stokes = StokesArrays(backend, ni, bcs)   # NOT StokesArrays(backend, ni)
```

Building `stokes` without them leaves the seam out of the momentum residual, and
its velocity stays pinned to whatever the initial guess put there. The solvers
check the two against each other and throw if they disagree, so the boundary
conditions have to be constructed first.

Periodic flow boundaries are currently implemented for `solve_DYREL!` in 2D and
3D, and for `solve_VariationalDYREL!` in 2D. `solve!` and
`solve_VariationalStokes!` reject them rather than silently leaving the seam
unsolved.

For the variational solver the volume fractions have to be periodic too: on the
`Vx` and `vertex` arrays of a `RockRatio`, index `1` and index `end` along a
periodic direction are the same plane and must carry the same fraction,
otherwise the reduced space itself is not periodic.

Two further restrictions are checked at solve time. A nonuniform grid must be
built with its periodic directions marked, `Geometry(TA, xv, yv; periodic = (true, false))`,
so that the velocity ghost nodes are the wrapped boundary cells and the seam
spacing is the distance between them; the uniform `Geometry(ni, li)` needs
nothing extra. And the run must be on a single MPI rank. In particular, do
*not* pass `periodx`/`periody`/`periodz` to `init_global_grid` for these models:
ImplicitGlobalGrid then reports a global grid shrunk by the halo overlap, which
does not match the `Geometry` the solver is given. The periodicity is carried
entirely by the velocity boundary conditions.

For what a periodic direction changes inside the solver — the seam momentum row,
the wrapping stencils, and the preconditioner — see
[Periodic boundaries in the Stokes solvers](@ref).

For a *thermal* periodic model there is no momentum row involved: configure the
faces on `TemperatureBoundaryConditions` as shown below and, for a distributed
run, mirror the directions in ImplicitGlobalGrid (`periodx`, `periody`,
`periodz`) and update the halos after applying the boundary conditions.

### Prescribing the velocity/displacement boundary conditions
Normally, one would prescribe the velocity/displacement boundary conditions by setting the velocity/displacement field at the boundary through the application of a background strain rate `εbg`.
Depending on the formulation, the velocity/displacement field is set as follows for the 2D case:
#### Velocity formulation
```julia
stokes.V.Vx .= PTArray(backend)([ x*εbg for x in xvi[1], _ in 1:ny+2]) # Velocity in x direction
stokes.V.Vy .= PTArray(backend)([-y*εbg for _ in 1:nx+2, y in xvi[2]]) # Velocity in y direction
```

For a pure-shear background field, the package provides a backend-aware,
ParallelStencil implementation:

```julia
pureshear_bc!(stokes, xci, xvi, εbg)
```

In 2D it sets `Vx = εbg*x` and `Vy = -εbg*y`; in 3D it sets `Vx = εbg*x`,
`Vy = εbg*y`, and `Vz = -εbg*z`. Each component uses the vertex coordinates of
its own direction. The backend is inferred from `stokes`. Only the staggered
interior ranges are initialized; ghost layers remain available for the
configured boundary conditions.

For an xy simple-shear background field, use:

```julia
simpleshear_bc!(stokes, xci, xvi, γbg)
```

This sets `Vx = γbg*y` and sets the other velocity components to zero:
`Vy = 0` in 2D, and `Vy = Vz = 0` in 3D. The coordinate `y` is taken from
the cell-center coordinates `xci[2]`, while `xvi` is retained in the API for
consistency with `pureshear_bc!`. As with pure shear, only staggered-grid
interior values are initialized; ghost layers are left untouched.

Make sure to apply the set velocity to the boundary conditions. You do this by calling the `flow_bcs!` function,
```julia
flow_bcs!(stokes, flow_bcs)
```
and then applying the velocities to the halo
```julia
update_halo!(@velocity(stokes)...)
```
#### Displacement formulation
```julia
stokes.U.Ux .= PTArray(backend)([ x*εbg*lx*dt for x in xvi[1], _ in 1:ny+2]) # Displacement in x direction
stokes.U.Uy .= PTArray(backend)([-y*εbg*ly*dt for _ in 1:nx+2, y in xvi[2]]) # Displacement in y direction
flow_bcs!(stokes, flow_bcs)
```
Make sure to initialize the displacement according to the extent of your domain. Here, lx and ly are the domain lengths in the x and y directions, respectively.
Also for the displacement formulation it is important that the displacement is converted to velocity before updating the halo. This can be done by calling the `displacement2velocity!` function.
```julia
displacement2velocity!(stokes, dt) # convert displacement to velocity
update_halo!(@velocity(stokes)...)
```

### Prescribed velocities inside the domain

To hold the velocity fixed inside the domain, for example a block pushed at plate velocity,
pass a mask per velocity component to `dirichlet`. A mask is sized like its component
(`(nx+1, ny+2)` for `Vx`, `(nx+2, ny+1)` for `Vy`) and is 1 where the velocity is
prescribed. Only interior nodes are held; mask entries on the walls and ghost nodes are not
enforced.

```julia
flow_bcs = VelocityBoundaryConditions(;
    free_slip = (left = true, right = true, top = true, bot = true),
    dirichlet = (;
        Vx = (; constant = 5.0e-2 / (365.25 * 24 * 3600), mask = mask_x), # 5 cm/yr
        Vy = (; constant = 0.0, mask = mask_y),
    ),
)
```

Omitted components are unconstrained. For a value that varies in space, pass
`DirichletBoundaryCondition(value, Mask(mask))`. Interior Dirichlet velocities are supported
by the 2D `solve_DYREL!` and `solve_VariationalDYREL!`. In the latter, they
are not imposed at nodes that the rock ratio passed to the solve marks as air, so a box that
the free surface moves through is held only where it is rock.

## Thermal boundary conditions

Thermal boundary conditions are collected in `TemperatureBoundaryConditions`.
The same type is used in 2D and 3D.

Supported thermal boundary conditions:

1. No flux

    $\frac{\partial T}{\partial x_i} = 0$ at the boundary $\Gamma$

2. Constant temperature on the outer boundary

    $T = T_\Gamma$ at the boundary $\Gamma$

3. Constant heat flux in the pseudo-transient diffusion kernels

    $q_T = q_\Gamma$ at the boundary $\Gamma$

4. Periodic temperature

    $T(\Gamma_i) = T(\Gamma_j)$ across paired boundaries

5. Mask-based Dirichlet values inside the domain

    $T = f(x_i)$ at selected points in $\Omega$

### Face Names

The thermal faces carry the same names as the flow faces (see the face-name
figure above). In 2D, boundary tuples use `left`, `right`, `top`, and `bot`.
In 3D, add `front` and `back`:

```julia
thermal_bc = TemperatureBoundaryConditions(;
    no_flux = (
        left = true,
        right = true,
        front = true,
        back = true,
        top = false,
        bot = false,
    ),
)
```

Faces omitted from `no_flux`, `constant_flux`, `constant_value`, or `periodic`
are treated as inactive for that condition. The dimensionality is inferred from
the longest tuple you provide, and the defaults are four-face 2D tuples: pass a
complete six-face tuple to obtain a 3D boundary-condition set. A tuple with any
other number of faces is rejected.

### No-Flux Boundaries

Use `no_flux` to copy the adjacent interior temperature into the ghost layer.
For example, this applies no-flux boundaries on the left and right sides of a 2D
domain:

```julia
thermal_bc = TemperatureBoundaryConditions(;
    no_flux = (left = true, right = true, top = false, bot = false),
)

thermal_bcs!(thermal, thermal_bc)
```

### Constant-Value Boundaries

Use `constant_value` for fixed-temperature outer boundaries. These values are
applied by `thermal_bcs!` through the ghost-cell relation
`Tghost = 2 * Tboundary - Tinterior`. Edge and corner ghost cells are filled in the
same order of directions as for the [flow boundary conditions](@ref "Flow boundary conditions").

```julia
thermal_bc = TemperatureBoundaryConditions(;
    no_flux = (left = true, right = true, top = false, bot = false),
    constant_value = (left = false, right = false, top = 273.0, bot = 1573.0),
)

thermal_bcs!(thermal, thermal_bc)
```

If `no_flux` and `constant_value` are both active on the same face, `thermal_bcs!`
applies `constant_value` first and `no_flux` second.

### Periodic Boundaries

Use `periodic` to copy the opposite interior temperature into the ghost layer.
For example, this applies periodic temperature boundaries on the left and right
sides of a 2D domain:

```julia
thermal_bc = TemperatureBoundaryConditions(;
    no_flux = (left = false, right = false, top = false, bot = false),
    periodic = (left = true, right = true, top = false, bot = false),
)

thermal_bcs!(thermal, thermal_bc)
```

In 3D, include `front` and `back` when those faces should also be periodic:

```julia
thermal_bc = TemperatureBoundaryConditions(;
    no_flux = (
        left = false,
        right = false,
        front = false,
        back = false,
        top = false,
        bot = false,
    ),
    periodic = (
        left = true,
        right = true,
        front = true,
        back = true,
        top = false,
        bot = false,
    ),
)
```

Periodic faces must be paired by direction and cannot also carry `no_flux`,
`constant_flux`, or `constant_value`.

For a single-process run, `periodic` in the boundary-condition object is
sufficient. For a distributed run, also configure the same directions in
ImplicitGlobalGrid and exchange halos after applying boundary conditions:

```julia
igg = IGG(init_global_grid(nx, ny, 1; periodx = true)...)
thermal_bcs!(thermal, thermal_bc)
update_halo!(thermal.T)
```

Use `periodx`, `periody`, and `periodz` for the `left/right`, `front/back`, and
`bot/top` pairs, respectively. The same grid topology is used by periodic Stokes
velocity halos.

### Constant-Flux Boundaries

Use `constant_flux` to prescribe flux values in the pseudo-transient heat diffusion
solver. These values are consumed by the PT `compute_flux!` kernels, not by
`thermal_bcs!`.

A `constant_flux` face cannot also carry `no_flux` or `constant_value`. Because
`no_flux.left` defaults to `true`, pass `no_flux` explicitly when prescribing a flux
on the left face. Under MPI, the prescribed flux is applied only on physical domain
boundaries, not on faces shared with another rank.

```julia
thermal_bc = TemperatureBoundaryConditions(;
    no_flux = (
        left = true,
        right = true,
        front = true,
        back = true,
        top = false,
        bot = false,
    ),
    constant_flux = (
        left = false,
        right = false,
        front = false,
        back = false,
        top = 0.0,
        bot = 0.03,
    ),
)
```

### Mask-Based Dirichlet Conditions

Use `dirichlet` for fixed values inside the domain, selected by a mask:

```julia
thermal_bc = TemperatureBoundaryConditions(;
    no_flux = (left = true, right = true, top = false, bot = false),
    dirichlet = (; constant = 273.0, mask = mask),
)
```
