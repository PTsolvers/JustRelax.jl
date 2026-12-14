# Free surface at the top boundary; `verification/JustRelax/FreeSurface3D.lean` proves it symmetric.

function reject_free_surface_bcs(flow_bcs, solver)
    flow_bcs.free_surface && throw(
        ArgumentError(
            "`$solver` does not support a free surface at the top boundary (`flow_bcs.free_surface = true`); `solve_DYREL!` and the viscous 2D `solve!` do",
        ),
    )
    return nothing
end

# `free_surface` is the stabilization factor θ: `false`/0 (off), `true` (θ = 1), or a real in [1/2, 1].
function check_free_surface(θ)
    (iszero(θ) || 1 / 2 ≤ θ ≤ 1) || throw(
        ArgumentError(
            "`free_surface = $θ`: the free-surface stabilization factor θ must be 0 (off) or in [1/2, 1]; θ < 1/2 is unstable for large time steps",
        ),
    )
    return nothing
end

function on_top_rank(::Val{N}) where {N}
    ImplicitGlobalGrid.grid_is_initialized() || return true
    g = ImplicitGlobalGrid.global_grid()
    return g.coords[N] == g.dims[N] - 1
end

function free_surface_bcs!(stokes, bcs::AbstractFlowBoundaryConditions, di, ::Val{2})
    (bcs.free_surface && on_top_rank(Val(2))) || return nothing
    Vx, Vy = @velocity(stokes)
    @parallel (@idx size(stokes.P, 1)) FreeSurface_Vy!(Vx, Vy, di.vertex)
    @parallel (@idx size(Vx, 1) - 2) zero_surface_shear!(Vx, Vy, di.velocity[1], di.velocity[2])
    return nothing
end

function free_surface_bcs!(stokes, bcs::AbstractFlowBoundaryConditions, di, ::Val{3})
    (bcs.free_surface && on_top_rank(Val(3))) || return nothing
    Vx, Vy, Vz = @velocity(stokes)
    nx, ny = size(stokes.P, 1), size(stokes.P, 2)
    @parallel (@idx (nx, ny)) FreeSurface_Vz!(Vx, Vy, Vz, di.vertex)
    @parallel (@idx (nx + 1, ny + 1)) zero_surface_shear!(Vx, Vy, Vz, di.velocity...)
    return nothing
end

@parallel_indices (i) function FreeSurface_Vy!(Vx::AbstractArray{T, 2}, Vy, di_vertex) where {T}
    dx, dy = @dxi(di_vertex, i, size(Vy, 2) - 1)
    Vy[i + 1, end] = Vy[i + 1, end - 1] - dy * (Vx[i + 1, end - 1] - Vx[i, end - 1]) / dx
    return nothing
end

@parallel_indices (i, j) function FreeSurface_Vz!(Vx::AbstractArray{T, 3}, Vy, Vz, di_vertex) where {T}
    dx, dy, dz = @dxi(di_vertex, i, j, size(Vz, 3) - 1)
    divh = (Vx[i + 1, j + 1, end - 1] - Vx[i, j + 1, end - 1]) / dx +
        (Vy[i + 1, j + 1, end - 1] - Vy[i + 1, j, end - 1]) / dy
    Vz[i + 1, j + 1, end] = Vz[i + 1, j + 1, end - 1] - divh * dz
    return nothing
end

# same spacings as the strain-rate kernels, so the surface shear rate is exactly zero
@parallel_indices (i) function zero_surface_shear!(Vx::AbstractArray{T, 2}, Vy, di_vx, di_vy) where {T}
    k = i + 1
    Vx[k, end] = Vx[k, end - 1] -
        @dy(di_vx, size(Vx, 2) - 1) * (Vy[k + 1, end] - Vy[k, end]) / @dx(di_vy, k)
    return nothing
end

@parallel_indices (i, j) function zero_surface_shear!(
        Vx::AbstractArray{T, 3}, Vy, Vz, di_vx, di_vy, di_vz
    ) where {T}
    nz = size(Vz, 3)
    if 1 < i < size(Vx, 1) && j < size(Vx, 2) - 1
        Vx[i, j + 1, end] = Vx[i, j + 1, end - 1] -
            @dz(di_vx, nz) * (Vz[i + 1, j + 1, end] - Vz[i, j + 1, end]) / @dx(di_vz, i)
    end
    if i < size(Vy, 1) - 1 && 1 < j < size(Vy, 2)
        Vy[i + 1, j, end] = Vy[i + 1, j, end - 1] -
            @dz(di_vy, nz) * (Vz[i + 1, j + 1, end] - Vz[i + 1, j, end]) / @dy(di_vz, j)
    end
    return nothing
end

# `weight` without the top cells the free-surface closure prescribes: their RP is zeroed and must not
# count in the continuity norm
function without_free_surface_row(weight, bcs::AbstractFlowBoundaryConditions, ::Val{N}) where {N}
    (bcs.free_surface && on_top_rank(Val(N))) || return weight
    weight = copy(weight)
    selectdim(weight, N, lastindex(weight, N)) .= false
    return weight
end

# the closure fixes the top-cell pressure, so its corrections (RP, ΔPψ, DYREL's θc) are zeroed
function free_surface_pressure_bcs!(
        stokes, bcs::AbstractFlowBoundaryConditions, ρg, di, dt, ::Val{2}, θc = nothing
    )
    (bcs.free_surface && on_top_rank(Val(2))) || return nothing
    @parallel (@idx size(stokes.P, 1)) free_surface_pressure!(
        stokes.P, stokes.τ.yy, stokes.R.RP, stokes.ΔPψ, θc, ρg[end], stokes.V.Vy, di.vertex, dt
    )
    return nothing
end

function free_surface_pressure_bcs!(
        stokes, bcs::AbstractFlowBoundaryConditions, ρg, di, dt, ::Val{3}, θc = nothing
    )
    (bcs.free_surface && on_top_rank(Val(3))) || return nothing
    @parallel (@idx (size(stokes.P, 1), size(stokes.P, 2))) free_surface_pressure!(
        stokes.P, stokes.τ.zz, stokes.R.RP, stokes.ΔPψ, θc, ρg[end], stokes.V.Vz, di.vertex, dt
    )
    return nothing
end

@parallel_indices (i) function free_surface_pressure!(
        P::AbstractArray{T, 2}, τn, RP, ΔPψ, θc, ρgn, Vn, di_vertex, dt
    ) where {T}
    dy = @dy(di_vertex, size(P, 2))
    P[i, end] = τn[i, end] + ρgn[i, end] * (dy / 2 + dt * Vn[i + 1, end])
    RP[i, end] = ΔPψ[i, end] = zero(T)
    isnothing(θc) || (θc[i, end] = zero(T))
    return nothing
end

@parallel_indices (i, j) function free_surface_pressure!(
        P::AbstractArray{T, 3}, τn, RP, ΔPψ, θc, ρgn, Vn, di_vertex, dt
    ) where {T}
    dz = @dz(di_vertex, size(P, 3))
    P[i, j, end] = τn[i, j, end] + ρgn[i, j, end] * (dz / 2 + dt * Vn[i + 1, j + 1, end])
    RP[i, j, end] = ΔPψ[i, j, end] = zero(T)
    isnothing(θc) || (θc[i, j, end] = zero(T))
    return nothing
end
