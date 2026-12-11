# Field advection

## Particles-in-Cell
[JustRelax.jl](https://github.com/PTsolvers/JustRelax.jl) relies on [JustPIC.jl](https://github.com/JuliaGeodynamics/JustPIC.jl) for advections of particles containing material information.

Particles are initialized from the staggered velocity grids stored in `Geometry`:

```julia
using JustRelax
using JustPIC

grid = Geometry(ni, li; origin = origin)

nxcell = 24
max_xcell = 36
min_xcell = 12

particles = init_particles(backend, nxcell, max_xcell, min_xcell, grid.xi_vel...)
pT, pPhases = init_cell_arrays(particles, Val(2))
particle_args = (pT, pPhases)
phase_ratios = PhaseRatios(backend, nphases, ni)
```

`grid.xi_vel` stores the staggered velocity coordinates used to initialize particles. In most cases you should pass `grid.xi_vel...` directly to `init_particles` instead of rebuilding the velocity grids manually from `xci`, `xvi`, and `di`.

JustPIC uses ghosted particle grids by default for grid-to-particle,
particle-to-grid and particle-to-centroid interpolation. When exchanging data with a ghost-free
buffer such as `T_buffer`, disable the corresponding ghost dimensions
explicitly. For example, in 2D use `ghost_1 = false, ghost_2 = false` (and add
`ghost_3 = false` in 3D).

## Typical particle operations

Each time step moves material information between the grid and the particles:

![Particle-in-cell cycle of one time step: the Stokes and thermal solves on the grid, grid2particle! to the particles, advection! and move_particles! to move them, inject_particles_phase! to refill sparse cells, then update_phase_ratios! and particle2grid! back to the grid](../assets/pic_cycle.svg)

*Particle-in-cell cycle of one time step: green runs on the grid, purple on the particles, blue transfers between them.*

The common particle operations are:

```julia
grid2particle!(pT, T_buffer, particles; ghost_1 = false, ghost_2 = false)
particle2grid!(T_buffer, pT, particles; ghost_1 = false, ghost_2 = false)

advection!(particles, RungeKutta2(), @velocity(stokes), dt)
move_particles!(particles, particle_args)
inject_particles_phase!(particles, pPhases, (pT,), (T_buffer,))
update_phase_ratios!(phase_ratios, particles, pPhases)
```

Particle fields (`pT`, `pPhases`, ...) are cell arrays: individual particle entries are read and written with `@index`, as described in [Indexing cell arrays](@ref).

If you use subgrid diffusion, the matching workflow is:

```julia
subgrid_arrays = SubgridDiffusionCellArrays(particles)
dt₀ = similar(stokes.P)

subgrid_characteristic_time!(
    subgrid_arrays, particles, dt₀, phase_ratios, rheology, thermal, stokes
)
centroid2particle!(subgrid_arrays.dt₀, dt₀, particles)
subgrid_diffusion!(pT, T_buffer, thermal.ΔT[2:end-1, :], subgrid_arrays, particles, dt)
```

## Velocity grids

`velocity_grids(xci, xvi, di)` is still available when you need the staggered coordinates explicitly, for example for analysis or custom utilities. When you already have a [`Geometry`](@ref), prefer `grid.xi_vel`.

## Marker-chain free surfaces

For a 2D free surface represented by a `JustPIC.MarkerChain`, the chain must be
advanced with the same velocity field and timestep as the material particles.

![Marker chain along a free surface over a grid of 6 by 3 cells: markers along the surface, the surface height at each cell vertex, rock particles below, air particles above, and one air particle below the surface marked for removal](../assets/marker_chain.svg)

*Marker-chain free surface: the chain separates air from rock particles and stores the surface height at the cell vertices.*

The recommended robust update is semi-Lagrangian:

```julia
semilagrangian_advection_markerchain!(
    chain, RungeKutta2(), @velocity(stokes), grid_vxi, xvi, dt
)
```

This updates fixed surface vertices by backtracking, limits steep slopes,
conserves the mean height, and reconstructs a regular marker chain. The direct
Lagrangian alternative is:

```julia
advect_markerchain!(chain, RungeKutta2(), @velocity(stokes), grid_vxi, dt)
```

The direct form does not take `xvi`; it moves and resamples the chain markers,
then reconstructs its topography internally. After either update, invalidate
particles on the wrong side of the chain, replenish particle slots, update
particle phase ratios, and finally recompute any `RockRatio` field derived from
the chain.
