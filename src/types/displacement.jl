# Velocity to displacement interpolation
"""
    velocity2displacement!(stokes::StokesArrays, dt)
    velocity2displacement!(stokes::StokesArrays, dt, flow_bcs::AbstractFlowBoundaryConditions)

Set `stokes.U` (displacement) to `stokes.V * dt` (velocity times the time step), in place.
The 3-argument method is a no-op when `flow_bcs isa VelocityBoundaryConditions`.
"""
velocity2displacement!(stokes, dt) = velocity2displacement!(backend(stokes), stokes, dt)

function velocity2displacement!(stokes, dt, ::DisplacementBoundaryConditions)
    return velocity2displacement!(backend(stokes), stokes, dt)
end

velocity2displacement!(::Any, ::Any, ::VelocityBoundaryConditions) = nothing

function velocity2displacement!(::ModuleTrait, stokes::JustRelax.StokesArrays, dt)
    return _velocity2displacement!(stokes, dt)
end

function _velocity2displacement!(stokes::JustRelax.StokesArrays, dt)
    ni = size(stokes.P)
    (; V, U) = stokes
    @parallel (@idx ni .+ 2) _velocity2displacement_kernel!(
        V.Vx, V.Vy, V.Vz, U.Ux, U.Uy, U.Uz, dt
    )
    return nothing
end

@parallel_indices (I...) function _velocity2displacement_kernel!(Vx, Vy, Vz, Ux, Uy, Uz, dt)
    if all(I .≤ size(Ux))
        @inbounds Ux[I...] = Vx[I...] * dt
    end
    if all(I .≤ size(Uy))
        @inbounds Uy[I...] = Vy[I...] * dt
    end
    if !isnothing(Vz) && all(I .≤ size(Uz))
        @inbounds Uz[I...] = Vz[I...] * dt
    end
    return nothing
end

# Displacement to velocity interpolation

"""
    displacement2velocity!(stokes::StokesArrays, dt)
    displacement2velocity!(stokes::StokesArrays, dt, flow_bcs::AbstractFlowBoundaryConditions)

Set `stokes.V` (velocity) to `stokes.U / dt` (displacement divided by the time step), in
place — the inverse of [`velocity2displacement!`](@ref). The 3-argument method is a no-op
when `flow_bcs isa VelocityBoundaryConditions` (velocity is already the primary variable).
"""
displacement2velocity!(stokes, dt) = displacement2velocity!(backend(stokes), stokes, dt)

function displacement2velocity!(::ModuleTrait, stokes::JustRelax.StokesArrays, dt)
    return _displacement2velocity!(stokes, dt)
end

function _displacement2velocity!(stokes::JustRelax.StokesArrays, dt)
    ni = size(stokes.P)
    (; V, U) = stokes
    @parallel (@idx ni .+ 2) _displacement2velocity_kernel!(
        U.Ux, U.Uy, U.Uz, V.Vx, V.Vy, V.Vz, inv(dt)
    )
    return nothing
end

@parallel_indices (I...) function _displacement2velocity_kernel!(
        Ux, Uy, Uz, Vx, Vy, Vz, _dt
    )
    if all(I .≤ size(Ux))
        @inbounds Vx[I...] = Ux[I...] * _dt
    end
    if all(I .≤ size(Uy))
        @inbounds Vy[I...] = Uy[I...] * _dt
    end
    if !isnothing(Vz) && all(I .≤ size(Uz))
        @inbounds Vz[I...] = Uz[I...] * _dt
    end
    return nothing
end

function displacement2velocity!(stokes, dt, ::DisplacementBoundaryConditions)
    return displacement2velocity!(backend(stokes), stokes, dt)
end

displacement2velocity!(::Any, ::Any, ::VelocityBoundaryConditions) = nothing

function displacement2velocity!(::Any, ::Any, ::T) where {T}
    throw(ArgumentError("Unknown boundary conditions type: $T"))
end
