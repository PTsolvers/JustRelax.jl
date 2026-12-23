## VARIATIONAL (masked) DYREL VELOCITY KERNELS
#
# Masked (RockRatio ϕ) counterparts of the fused DYREL kernels in velocity_kernels.jl, used by the
# variational solver (solver_VS.jl). The 3D kernels live in variational3D.jl.

## BODY FORCE FOR THE FREE-SURFACE STABILIZATION
# View of the normal body force for the free-surface stabilization. `above[I...]` is the buoyancy,
# masked by `ϕ.center`, of the cell above cell `I`, or of `I` itself at the top of the domain. The
# normal gradient of a column's last momentum row reads two cells up, which on a rank below
# another one lies outside the local arrays.
struct SurfaceBuoyancy{T, N, A <: AbstractArray{T, N}} <: AbstractArray{T, N}
    ρg::A
    above::A
end

Adapt.@adapt_structure SurfaceBuoyancy

Base.size(B::SurfaceBuoyancy) = size(B.ρg)
Base.@propagate_inbounds Base.getindex(B::SurfaceBuoyancy{T, N}, I::Vararg{Int, N}) where {T, N} = B.ρg[I...]

# The body forces `ρg` with the normal one, the last, as a `SurfaceBuoyancy`
surface_buoyancy(ρg) = (Base.front(ρg)..., SurfaceBuoyancy(last(ρg), zero(last(ρg))))

# Refresh `above` after a change of the body force; it is read only with the stabilization on.
function update_surface_buoyancy!(ρg, ϕ, free_surface)
    iszero(free_surface) && return nothing
    B = last(ρg)
    @parallel (@idx size(B)) masked_cell_above!(B.above, B.ρg, ϕ)
    update_halo_synced!(B.above)
    return nothing
end

@parallel_indices (I...) function masked_cell_above!(above, ρg, ϕ)
    N = length(I)
    K = ntuple(m -> m == N ? min(I[m] + 1, size(ρg, m)) : I[m], Val(N))
    above[I...] = ρg[K...] * ϕ.center[K...]
    return nothing
end

Base.@propagate_inbounds @inline function fssa_normal_gradient(B::SurfaceBuoyancy, ϕ::JustRelax.RockRatio, _dn, I::NTuple{N, Integer}) where {N}
    K = ntuple(m -> m == N ? wrap_next(I[m], size(B, m)) : I[m], Val(N))
    top_face = _fssa_normal_face(ϕ, Val(N))[ntuple(m -> K[m] + (m == N), Val(N))...]
    ρg_N = ifelse(iszero(top_face), B.above[K...], _fssa_ρg(B, ϕ, K...))
    return fssa_gradient(_fssa_ρg(B, ϕ, I...), ρg_N, _dn)
end

Base.@propagate_inbounds @inline _face_body_force(B::SurfaceBuoyancy, ϕ::AbstractArray, ϕface, d::Val, I::Vararg{Integer, N}) where {N} =
    _face_body_force(B.ρg, ϕ, ϕface, d, I...)

## DIVERGENCE + DEVIATORIC STRAIN RATE + PRESSURE RESIDUAL (fused, masked)
# Masked analogue of `compute_∇V_strain_rate_RP!`: divergence, deviatoric strain rate and the
# pressure residual RP are computed in a single pass over the (rock) valid cells, reusing the
# in-register divergence instead of reading ∇V back. As in the non-variational fused kernel, ∇V
# itself is NOT stored inside the loop (RP is derived from the in-register `div_ij`); the public
# `stokes.∇V` diagnostic is recomputed once from the converged velocity field after the loop.
# ε.*_c interpolation is likewise skipped in-loop (the stress kernel reads ε.xy at vertices).
# ϕ selects which entries are written but does not scale ε: the rock fraction reaches the
# deviatoric term once, in the stress divergence taken by the momentum kernels below.
function compute_∇V_strain_rate_RP!(
        stokes, dyrel, rheology, phase_ratios, ϕ::JustRelax.RockRatio, _di, ni, dt, do_strain_rate = true;
        ΔT = nothing, melt_fraction = nothing, air_phase::Integer = 0, kwargs...,
    )
    if ndims(stokes.P) == 3
        return compute_variational_kinematics3D!(stokes, dyrel, rheology, phase_ratios, ϕ, _di, ni, dt, do_strain_rate, ΔT, melt_fraction, air_phase)
    end
    @parallel_async (@idx ni .+ 1) compute_∇V_strain_rate_RP!(
        @strain(stokes)...,
        @velocity(stokes)...,
        stokes.R.RP,
        stokes.P,
        stokes.P0,
        stokes.Q,
        dyrel.ηb,
        ϕ,
        _di.vertex,
        _di.velocity...,
        rheology,
        phase_ratios.center,
        air_phase,
        ΔT,
        melt_fraction,
        dt,
        do_strain_rate,
    )
    return nothing
end

@parallel_indices (i, j) function compute_∇V_strain_rate_RP!(
        εxx::AbstractArray{T, 2},
        εyy,
        εxy,
        Vx,
        Vy,
        RP,
        P,
        P0,
        Q,
        ηb,
        ϕ::JustRelax.RockRatio,
        _di_vertex,
        _di_vx,
        _di_vy,
        rheology,
        phase_ratio,
        air_phase,
        ΔT,
        melt_fraction,
        dt,
        do_strain_rate,
    ) where {T}
    compute_∇V_strain_rate_RP_point!(
        εxx, εyy, εxy, Vx, Vy, RP, P, P0, Q, ηb, ϕ, _di_vertex, _di_vx, _di_vy, rheology,
        phase_ratio, air_phase, ΔT, melt_fraction, dt, do_strain_rate, i, j,
    )
    return nothing
end

# Body of `compute_∇V_strain_rate_RP!` at point (i, j), as a separate function so the kernel can be
# evaluated, or differentiated, one point at a time.
@inline function compute_∇V_strain_rate_RP_point!(
        εxx::AbstractArray{T, 2},
        εyy,
        εxy,
        Vx,
        Vy,
        RP,
        P,
        P0,
        Q,
        ηb,
        ϕ::JustRelax.RockRatio,
        _di_vertex,
        _di_vx,
        _di_vy,
        rheology,
        phase_ratio,
        air_phase,
        ΔT,
        melt_fraction,
        dt,
        do_strain_rate,
        i::Integer, j::Integer,
    ) where {T}

    third = T(1) / T(3)

    @inbounds begin
        vx_s = Vx[i, j]
        vx_n = Vx[i, j + 1]
        vy_w = Vy[i, j]
        vy_e = Vy[i + 1, j]

        if i ≤ size(εxy, 1) && j ≤ size(εxy, 2)
            if isvalid_v(ϕ, i, j)
                if do_strain_rate
                    _dy_vx = @dy(_di_vx, j)
                    _dx_vy = @dx(_di_vy, i)
                    dVx_dy = (vx_n - vx_s) * _dy_vx
                    dVy_dx = (vy_e - vy_w) * _dx_vy
                    εxy[i, j] = 0.5 * (dVx_dy + dVy_dx)
                end
            else
                do_strain_rate && (εxy[i, j] = zero(T))
            end
        end

        if i ≤ size(εxx, 1) && j ≤ size(εxx, 2)
            if isvalid_c(ϕ, i, j)
                vx_ne = Vx[i + 1, j + 1]
                vy_ne = Vy[i + 1, j + 1]
                _dx, _dy = @dxi(_di_vertex, i, j)

                dVx_dx = (vx_ne - vx_n) * _dx
                dVy_dy = (vy_ne - vy_e) * _dy
                div_ij = dVx_dx + dVy_dy

                if do_strain_rate
                    div_third = div_ij * third
                    εxx[i, j] = dVx_dx - div_third
                    εyy[i, j] = dVy_dy - div_third
                end

                # pressure residual (reuses `div_ij` in-register). Assembled unweighted and
                # scaled by the rock fraction once, so divergence, compressibility and the
                # volumetric sources all carry it exactly once. Recomputed with
                # do_strain_rate = false before the pressure update so it reflects the final
                # velocity.
                RP[i, j] = variational_continuity_residual(
                    _RP_cell(P[i, j], P0[i, j], div_ij, Q[i, j], ηb[i, j], dt, rheology, phase_ratio, air_phase, ΔT, melt_fraction, i, j),
                    ϕ.center[i, j],
                )
            else
                if do_strain_rate
                    εxx[i, j] = zero(T)
                    εyy[i, j] = zero(T)
                end
                RP[i, j] = zero(T)
            end
        end
    end

    return nothing
end

## RESIDUALS (masked)

# The masked PH residual includes the ϕ-weighted free-surface stabilization term
# (`fssa_residual`). Passing `dt = 0` disables it without a duplicate kernel.
@parallel_indices (i, j) function compute_PH_residual_V!(
        Rx::AbstractArray{T, 2},
        Ry,
        Vx,
        Vy,
        P,
        ΔPψ,
        τxx,
        τyy,
        τxy,
        ρgx,
        ρgy,
        ϕ::JustRelax.RockRatio,
        _di_center,
        _di_vertex,
        dt,
        dirichlet,
    ) where {T}
    compute_PH_residual_V_point!(
        Rx, Ry, Vx, Vy, P, ΔPψ, τxx, τyy, τxy, ρgx, ρgy, ϕ, _di_center, _di_vertex, dt, dirichlet, i, j,
    )
    return nothing
end

# Body of `compute_PH_residual_V!` at point (i, j), as a separate function so the kernel can be
# evaluated, or differentiated, one point at a time.
@inline function compute_PH_residual_V_point!(
        Rx::AbstractArray{T, 2},
        Ry,
        Vx,
        Vy,
        P,
        ΔPψ,
        τxx,
        τyy,
        τxy,
        ρgx,
        ρgy,
        ϕ::JustRelax.RockRatio,
        _di_center,
        _di_vertex,
        dt,
        dirichlet,
        i::Integer, j::Integer,
    ) where {T}
    # Cell-centred fields are differenced with the wrapping stencil: a momentum row reaches the
    # last cell index only when its direction is periodic, and that row is the seam face, whose
    # forward neighbour is cell 1. Vertex reads (`τxy`, `ϕ.vertex`) need no wrap -- index `nx + 1`
    # is the seam plane of those arrays already.

    @inbounds begin
        if all((i, j) .≤ size(Rx))
            _dx_c = @dx(_di_center, i)
            _dy_v = @dy(_di_vertex, j)
            Base.@propagate_inbounds @inline d_xa(A, ϕ) = _d_xa_wrap(A, ϕ, _dx_c, i, j)
            Base.@propagate_inbounds @inline d_yi(A, ϕ) = _d_yi(A, ϕ, _dy_v, i, j)
            Rx[i, j] = if isvalid_vx(ϕ, i + 1, j) && !isdirichlet(dirichlet.Vx, i + 1, j + 1)
                d_xa(τxx, ϕ.center) + d_yi(τxy, ϕ.vertex) - variational_pressure_gradient(P, ϕ, Val(1), _dx_c, i, j) - d_xa(ΔPψ, ϕ.center) - _face_body_force(ρgx, ϕ.center, ϕ.Vx[i + 1, j], Val(1), i, j)
            else
                0.0e0
            end
        end
        if all((i, j) .≤ size(Ry))
            _dy_c = @dy(_di_center, j)
            _dx_v = @dx(_di_vertex, i)
            Base.@propagate_inbounds @inline d_ya(A, ϕ) = _d_ya_wrap(A, ϕ, _dy_c, i, j)
            Base.@propagate_inbounds @inline d_xi(A, ϕ) = _d_xi(A, ϕ, _dx_v, i, j)
            Ry[i, j] = if isvalid_vy(ϕ, i, j + 1) && !isdirichlet(dirichlet.Vy, i + 1, j + 1)
                ρg_correction = fssa_residual(dt, Vy, (Vx,), ρgy, ϕ, _di_center, (size(Rx, 1) == size(ρgy, 1), false), (i, j))

                d_ya(τyy, ϕ.center) + d_xi(τxy, ϕ.vertex) - variational_pressure_gradient(P, ϕ, Val(2), _dy_c, i, j) - d_ya(ΔPψ, ϕ.center) - _face_body_force(ρgy, ϕ.center, ϕ.Vy[i, j + 1], Val(2), i, j) + ρg_correction
            else
                0.0e0
            end
        end
    end
    return nothing
end

# The masked fused DR kernel includes the same ϕ-weighted FSSA term as the PH residual. Passing
# `dt = 0` disables it without a duplicate kernel.
@parallel_indices (i, j) function compute_DR_residual_update_V!(
        Rx::AbstractArray{T, 2},
        Ry,
        Vx,
        Vy,
        dVxdτ,
        dVydτ,
        P,
        θc,
        τxx,
        τyy,
        τxy,
        ρgx,
        ρgy,
        Dx,
        Dy,
        αVx,
        αVy,
        βVx,
        βVy,
        dτVx,
        dτVy,
        ϕ::JustRelax.RockRatio,
        _di_center,
        _di_vertex,
        dt,
        dirichlet,
    ) where {T}
    compute_DR_residual_update_V_point!(
        Rx, Ry, Vx, Vy, dVxdτ, dVydτ, P, θc, τxx, τyy, τxy, ρgx, ρgy,
        Dx, Dy, αVx, αVy, βVx, βVy, dτVx, dτVy, ϕ, _di_center, _di_vertex,
        dt, dirichlet, i, j,
    )
    return nothing
end

@inline function compute_DR_residual_update_V_point!(
        Rx::AbstractArray{T, 2},
        Ry,
        Vx,
        Vy,
        dVxdτ,
        dVydτ,
        P,
        θc,
        τxx,
        τyy,
        τxy,
        ρgx,
        ρgy,
        Dx,
        Dy,
        αVx,
        αVy,
        βVx,
        βVy,
        dτVx,
        dτVy,
        ϕ::JustRelax.RockRatio,
        _di_center,
        _di_vertex,
        dt,
        dirichlet,
        i::Integer,
        j::Integer,
    ) where {T}
    # Cell-centred fields are differenced with the wrapping stencil: a momentum row reaches the
    # last cell index only when its direction is periodic, and that row is the seam face, whose
    # forward neighbour is cell 1. Vertex reads (`τxy`, `ϕ.vertex`) need no wrap -- index `nx + 1`
    # is the seam plane of those arrays already.

    @inbounds begin
        # An eliminated (void) row stays eliminated; a prescribed velocity on a valid row is
        # re-imposed every iteration and contributes no residual or damping history.
        if all((i, j) .≤ size(Rx))
            _dx_c = @dx(_di_center, i)
            _dy_v = @dy(_di_vertex, j)
            Base.@propagate_inbounds @inline d_xa(A, ϕ) = _d_xa_wrap(A, ϕ, _dx_c, i, j)
            Base.@propagate_inbounds @inline d_yi(A, ϕ) = _d_yi(A, ϕ, _dy_v, i, j)
            if isvalid_vx(ϕ, i + 1, j) && isdirichlet(dirichlet.Vx, i + 1, j + 1)
                apply_dirichlet!(Vx, dirichlet.Vx, i + 1, j + 1)
                Rx[i, j] = zero(T)
                dVxdτ[i, j] = zero(T)
            elseif isvalid_vx(ϕ, i + 1, j)
                Rx_ij = (d_xa(τxx, ϕ.center) + d_yi(τxy, ϕ.vertex) - variational_pressure_gradient(P, ϕ, Val(1), _dx_c, i, j) - d_xa(θc, ϕ.center) - _face_body_force(ρgx, ϕ.center, ϕ.Vx[i + 1, j], Val(1), i, j)) / Dx[i, j]
                Rx[i, j] = Rx_ij
                dVx_new, ΔVx = damped_update_V(dVxdτ[i, j], Rx_ij, αVx[i, j], βVx[i, j], dτVx[i, j])
                dVxdτ[i, j] = dVx_new
                iszero(dt) && (Vx[i + 1, j + 1] += ΔVx)
            else
                Rx[i, j] = zero(T)
                dVxdτ[i, j] = zero(T)
                Vx[i + 1, j + 1] = zero(T)
            end
        end
        if all((i, j) .≤ size(Ry))
            _dy_c = @dy(_di_center, j)
            _dx_v = @dx(_di_vertex, i)
            Base.@propagate_inbounds @inline d_ya(A, ϕ) = _d_ya_wrap(A, ϕ, _dy_c, i, j)
            Base.@propagate_inbounds @inline d_xi(A, ϕ) = _d_xi(A, ϕ, _dx_v, i, j)
            if isvalid_vy(ϕ, i, j + 1) && isdirichlet(dirichlet.Vy, i + 1, j + 1)
                apply_dirichlet!(Vy, dirichlet.Vy, i + 1, j + 1)
                Ry[i, j] = zero(T)
                dVydτ[i, j] = zero(T)
            elseif isvalid_vy(ϕ, i, j + 1)
                ρg_correction = fssa_residual(dt, Vy, (Vx,), ρgy, ϕ, _di_center, (size(Rx, 1) == size(ρgy, 1), false), (i, j))

                Ry_ij = (d_ya(τyy, ϕ.center) + d_xi(τxy, ϕ.vertex) - variational_pressure_gradient(P, ϕ, Val(2), _dy_c, i, j) - d_ya(θc, ϕ.center) - _face_body_force(ρgy, ϕ.center, ϕ.Vy[i, j + 1], Val(2), i, j) + ρg_correction) / Dy[i, j]
                Ry[i, j] = Ry_ij
                dVy_new, ΔVy = damped_update_V(dVydτ[i, j], Ry_ij, αVy[i, j], βVy[i, j], dτVy[i, j])
                dVydτ[i, j] = dVy_new
                Vy[i + 1, j + 1] += ΔVy
            else
                Ry[i, j] = zero(T)
                dVydτ[i, j] = zero(T)
                Vy[i + 1, j + 1] = zero(T)
            end
        end
    end

    return nothing
end
