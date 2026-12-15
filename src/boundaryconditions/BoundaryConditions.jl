# BOUNDARY CONDITIONS KERNELS
include("free_slip.jl")
include("constant_value.jl")
include("periodic.jl")
include("free_surface.jl")
include("no_slip.jl")
include("pure_shear.jl")
include("simple_shear.jl")

@inline bc_index(x::T) where {T <: AbstractArray{_T, 2} where {_T}} = max(size(x)...)
@inline bc_index(x::T) where {T <: AbstractArray{_T, 3} where {_T}} =
    max(size(x)...), max(size(x)...)

@inline bc_index(x::NTuple{2, T}) where {T} = mapreduce(xi -> max(size(xi)...), max, x)
@inline function bc_index(x::NTuple{3, T}) where {T}
    n = mapreduce(xi -> max(size(xi)...), max, x)
    return n, n
end

# `!==`, not `!=`: a prescribed value of 0.0 compares equal to `false`
@inline do_bc(bc) = any(x -> x !== false, values(bc))

# Splits `bc` into one set of faces per direction, the other faces set to `false`. Faces of
# different directions share edge and corner ghost cells: one kernel launch per direction, in this
# order, gives them a value that does not depend on the thread schedule.
@inline function directional_bcs(bc)
    off = map(_ -> false, bc)
    vertical = merge(off, NamedTuple{(:bot, :top)}(bc))
    x = merge(off, NamedTuple{(:left, :right)}(bc))
    haskey(bc, :front) || return vertical, x
    return vertical, merge(off, NamedTuple{(:front, :back)}(bc)), x
end

"""
    thermal_bcs!(thermal, bcs::TemperatureBoundaryConditions)
    thermal_bcs!(T::AbstractArray, bcs::TemperatureBoundaryConditions)

Apply thermal ghost-cell boundary conditions to a temperature field.

`thermal_bcs!` applies the scalar temperature conditions stored in `bcs`:

- `constant_value` faces are applied first using `Tghost = 2 * value - Tinterior`.
- `no_flux` faces are applied next by copying the adjacent interior temperature.
- `periodic` faces are applied last by copying the opposite interior temperature
  into the ghost layer.

Each condition is applied one direction at a time, `bot`/`top`, then `front`/`back` in
3D, then `left`/`right`, which defines the ghost cells on edges and corners.

Faces set to `false` are ignored. Periodic faces must be paired by direction and
cannot also carry another thermal condition. Prescribed `constant_flux` values are
not applied here; they are consumed by the pseudo-transient heat-diffusion
`compute_flux!` kernels.
"""
thermal_bcs!(thermal, bcs) = thermal_bcs!(backend(thermal), thermal, bcs)
function thermal_bcs!(
        ::CPUBackendTrait, thermal::JustRelax.ThermalArrays, bcs::TemperatureBoundaryConditions
    )
    return thermal_bcs!(thermal.T, bcs)
end

function thermal_bcs!(T::AbstractArray, bcs::TemperatureBoundaryConditions)
    n = bc_index(T)

    foreach(directional_bcs(bcs.constant_value)) do bc
        do_bc(bc) && (@parallel (@idx n) dirichlet_boundary!(T, bc))
    end
    foreach(directional_bcs(bcs.no_flux)) do bc
        do_bc(bc) && (@parallel (@idx n) free_slip!(T, bc))
    end
    foreach(directional_bcs(bcs.periodic)) do bc
        do_bc(bc) && (@parallel (@idx n) periodic_boundary!(T, bc))
    end

    return nothing
end

"""
    flow_bcs!(stokes, bcs::VelocityBoundaryConditions)
    flow_bcs!(stokes, bcs::DisplacementBoundaryConditions)
    flow_bcs!(bcs, Vx, Vy[, Vz])

Apply no-slip, free-slip, and periodic flow boundary conditions to staggered
velocity or displacement arrays. The array form accepts the boundary-condition
object first; the `stokes` form accepts it second. Boundary updates are executed
through ParallelStencil kernels on the selected backend.

The three conditions are applied in the order no-slip, free-slip, periodic, so a
face carrying more than one of them would keep only the last. The constructors
reject such combinations. Faces where all three are `false` are left untouched.
Periodic conditions match normal components at paired boundary planes and copy
opposite interior values into tangential ghost planes.
"""
flow_bcs!(stokes, bcs) = flow_bcs!(backend(stokes), stokes, bcs)

function flow_bcs!(::CPUBackendTrait, stokes, bcs::VelocityBoundaryConditions)
    return _flow_bcs!(bcs, @velocity(stokes))
end

function flow_bcs!(::CPUBackendTrait, stokes, bcs::DisplacementBoundaryConditions)
    return _flow_bcs!(bcs, @displacement(stokes))
end

function flow_bcs!(bcs, V::Vararg{T, N}) where {T, N}
    return _flow_bcs!(bcs, tuple(V...))
end

# Kernels on one stream run in launch order, so a single synchronization at the end covers all
# boundary kernels. `async = true` skips it for callers that synchronize before the next halo
# exchange themselves.
function _flow_bcs!(bcs, V, async::Bool = false)
    n = bc_index(V)
    # no slip boundary conditions
    if do_bc(bcs.no_slip)
        no_slip!(V..., bcs.no_slip)
    end
    # free slip boundary conditions
    # in 2D each component has ghost cells in one direction only, so its faces share none
    foreach(length(V) == 2 ? (bcs.free_slip,) : directional_bcs(bcs.free_slip)) do bc
        do_bc(bc) && (@parallel_async (@idx n) free_slip!(V..., bc))
    end
    foreach(directional_bcs(bcs.periodic)) do bc
        do_bc(bc) && (@parallel_async (@idx n) periodic_boundary!(V..., bc))
    end
    async || @synchronize

    return nothing
end
