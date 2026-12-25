## DIVERGENCE + DEVIATORIC STRAIN RATE TENSOR

function compute_∇V_strain_rate!(stokes, _di, ni, dim)
    @parallel (@idx ni .+ 1) compute_∇V_strain_rate!(
        stokes.∇V,
        @strain(stokes)...,
        @velocity(stokes)...,
        _di.vertex,
        _di.velocity...
    )
    return interpolate_shear_ε_to_centers(stokes, dim)
end

function interpolate_shear_ε_to_centers(stokes, ::Val{2})
    periodic = periodic_dims(stokes)
    vertex2center!(stokes.ε.xy_c, stokes.ε.xy; periodic_x = periodic[1], periodic_y = periodic[2])
    return nothing
end

function interpolate_shear_ε_to_centers(stokes, ::Val{3})
    vertex2center!(stokes.ε.yz_c, stokes.ε.yz)
    vertex2center!(stokes.ε.xz_c, stokes.ε.xz)
    vertex2center!(stokes.ε.xy_c, stokes.ε.xy)
    return nothing
end

@parallel_indices (i, j) function compute_∇V_strain_rate!(
        ∇V::AbstractArray{T, 2},
        εxx::AbstractArray{T, 2},
        εyy,
        εxy,
        Vx,
        Vy,
        _di_vertex,
        _di_vx,
        _di_vy,
    ) where {T}

    third = T(1) / T(3)

    @inbounds begin
        vx_s = Vx[i, j]
        vx_n = Vx[i, j + 1]
        vy_w = Vy[i, j]
        vy_e = Vy[i + 1, j]

        if i ≤ size(εxy, 1) && j ≤ size(εxy, 2)
            _dy_vx = @dy(_di_vx, j)
            _dx_vy = @dx(_di_vy, i)

            dVx_dy = (vx_n - vx_s) * _dy_vx
            dVy_dx = (vy_e - vy_w) * _dx_vy
            εxy[i, j] = 0.5 * (dVx_dy + dVy_dx)
        end

        if i ≤ size(∇V, 1) && j ≤ size(∇V, 2)
            vx_ne = Vx[i + 1, j + 1]
            vy_ne = Vy[i + 1, j + 1]
            _dx, _dy = @dxi(_di_vertex, i, j)

            dVx_dx = (vx_ne - vx_n) * _dx
            dVy_dy = (vy_ne - vy_e) * _dy
            div_ij = dVx_dx + dVy_dy
            ∇V[i, j] = div_ij

            div_third = div_ij * third
            εxx[i, j] = dVx_dx - div_third
            εyy[i, j] = dVy_dy - div_third
        end
    end

    return nothing
end

@parallel_indices (i, j, k) function compute_∇V_strain_rate!(
        ∇V::AbstractArray{T, 3},
        εxx,
        εyy,
        εzz,
        εyz,
        εxz,
        εxy,
        Vx,
        Vy,
        Vz,
        _di_vertex,
        _di_vx,
        _di_vy,
        _di_vz,
    ) where {T}

    third = T(1) / T(3)

    @inbounds begin
        if all((i, j, k) .≤ size(∇V))
            _dx, _dy, _dz = @dxi(_di_vertex, i, j, k)
            dVx_dx = (Vx[i + 1, j + 1, k + 1] - Vx[i, j + 1, k + 1]) * _dx
            dVy_dy = (Vy[i + 1, j + 1, k + 1] - Vy[i + 1, j, k + 1]) * _dy
            dVz_dz = (Vz[i + 1, j + 1, k + 1] - Vz[i + 1, j + 1, k]) * _dz
            div_ijk = dVx_dx + dVy_dy + dVz_dz
            ∇V[i, j, k] = div_ijk

            div_third = div_ijk * third
            εxx[i, j, k] = dVx_dx - div_third
            εyy[i, j, k] = dVy_dy - div_third
            εzz[i, j, k] = dVz_dz - div_third
        end

        if all((i, j, k) .≤ size(εyz))
            _dz_vy = @dz(_di_vy, k)
            _dy_vz = @dy(_di_vz, j)
            εyz[i, j, k] =
                0.5 * (
                _dz_vy * (Vy[i + 1, j, k + 1] - Vy[i + 1, j, k]) +
                    _dy_vz * (Vz[i + 1, j + 1, k] - Vz[i + 1, j, k])
            )
        end

        if all((i, j, k) .≤ size(εxz))
            _dz_vx = @dz(_di_vx, k)
            _dx_vz = @dx(_di_vz, i)
            εxz[i, j, k] =
                0.5 * (
                _dz_vx * (Vx[i, j + 1, k + 1] - Vx[i, j + 1, k]) +
                    _dx_vz * (Vz[i + 1, j + 1, k] - Vz[i, j + 1, k])
            )
        end

        if all((i, j, k) .≤ size(εxy))
            _dy_vx = @dy(_di_vx, j)
            _dx_vy = @dx(_di_vy, i)
            εxy[i, j, k] =
                0.5 * (
                _dy_vx * (Vx[i, j + 1, k + 1] - Vx[i, j, k + 1]) +
                    _dx_vy * (Vy[i + 1, j, k + 1] - Vy[i, j, k + 1])
            )
        end
    end

    return nothing
end

## DIVERGENCE + DEVIATORIC STRAIN RATE + PRESSURE RESIDUAL (fused)
# Same as `compute_∇V_strain_rate!` but additionally evaluates the pressure residual RP in the same
# pass, reusing the in-register divergence `div_ij` instead of reading ∇V back. RP is a local
# per-center write (no halo needed). The numerical pressure P_num = γ_eff·RP is NOT materialized
# here — it is folded with the (similarly small) plastic pressure correction ΔPψ into the single
# `θc` correction array by the stress kernel. Only these two small corrections are summed; the large
# hydrostatic P is kept separate in the momentum kernel to preserve precision (see
# `update_center_θc_and_viscosity!` in stress_kernels.jl).
# NB: ∇V itself is NOT stored here — it is dead inside the DYREL/PH loop (RP is derived from the
# in-register `div_ij`, and nothing on this path reads ∇V back). The public `stokes.∇V` diagnostic
# is recomputed once from the converged velocity field after the loop in `_solve_DYREL!`.

function compute_∇V_strain_rate_RP!(
        stokes, dyrel, rheology, phase_ratios, _di, ni, dt, do_strain_rate = true;
        ΔT = nothing, melt_fraction = nothing, kwargs...,
    )
    @parallel_async (@idx ni .+ 1) compute_∇V_strain_rate_RP!(
        @strain(stokes)...,
        @velocity(stokes)...,
        stokes.R.RP,
        stokes.P,
        stokes.P0,
        stokes.Q,
        dyrel.ηb,
        _di.vertex,
        _di.velocity...,
        rheology,
        phase_ratios.center,
        ΔT,
        melt_fraction,
        dt,
        do_strain_rate,
    )
    # NB: no vertex→center shear-strain interpolation here — ε.*_c is not read inside the DYREL
    # loop (stress reads ε.xy at vertices; τII viscosity reads τ.xy_c). The center strain arrays
    # are re-derived once after the loop by shear2center!(stokes.ε).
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
        _di_vertex,
        _di_vx,
        _di_vy,
        rheology,
        phase_ratio,
        ΔT,
        melt_fraction,
        dt,
        do_strain_rate,
    ) where {T}
    compute_∇V_strain_rate_RP_point!(
        εxx, εyy, εxy, Vx, Vy, RP, P, P0, Q, ηb, _di_vertex, _di_vx, _di_vy, rheology,
        phase_ratio, ΔT, melt_fraction, dt, do_strain_rate, i, j,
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
        _di_vertex,
        _di_vx,
        _di_vy,
        rheology,
        phase_ratio,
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

        if do_strain_rate && i ≤ size(εxy, 1) && j ≤ size(εxy, 2)
            _dy_vx = @dy(_di_vx, j)
            _dx_vy = @dx(_di_vy, i)

            dVx_dy = (vx_n - vx_s) * _dy_vx
            dVy_dx = (vy_e - vy_w) * _dx_vy
            εxy[i, j] = 0.5 * (dVx_dy + dVy_dx)
        end

        if i ≤ size(εxx, 1) && j ≤ size(εxx, 2)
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
            # fused pressure residual (reuses `div_ij` in-register); the numerical pressure
            # P_num = γ_eff·RP is folded into θc (with ΔPψ) downstream by the stress kernel.
            RP[i, j] = _RP_cell(P[i, j], P0[i, j], div_ij, Q[i, j], ηb[i, j], dt, rheology, phase_ratio, 0, ΔT, melt_fraction, i, j)
        end
    end

    return nothing
end

@parallel_indices (i, j, k) function compute_∇V_strain_rate_RP!(
        εxx::AbstractArray{T, 3},
        εyy,
        εzz,
        εyz,
        εxz,
        εxy,
        Vx,
        Vy,
        Vz,
        RP,
        P,
        P0,
        Q,
        ηb,
        _di_vertex,
        _di_vx,
        _di_vy,
        _di_vz,
        rheology,
        phase_ratio,
        ΔT,
        melt_fraction,
        dt,
        do_strain_rate,
    ) where {T}

    third = T(1) / T(3)

    @inbounds begin
        if all((i, j, k) .≤ size(εxx))
            _dx, _dy, _dz = @dxi(_di_vertex, i, j, k)
            dVx_dx = (Vx[i + 1, j + 1, k + 1] - Vx[i, j + 1, k + 1]) * _dx
            dVy_dy = (Vy[i + 1, j + 1, k + 1] - Vy[i + 1, j, k + 1]) * _dy
            dVz_dz = (Vz[i + 1, j + 1, k + 1] - Vz[i + 1, j + 1, k]) * _dz
            div_ijk = dVx_dx + dVy_dy + dVz_dz

            if do_strain_rate
                div_third = div_ijk * third
                εxx[i, j, k] = dVx_dx - div_third
                εyy[i, j, k] = dVy_dy - div_third
                εzz[i, j, k] = dVz_dz - div_third
            end
            # fused pressure residual (reuses `div_ijk` in-register); the numerical pressure
            # P_num = γ_eff·RP is folded into θc (with ΔPψ) downstream by the stress kernel.
            RP[i, j, k] = _RP_cell(P[i, j, k], P0[i, j, k], div_ijk, Q[i, j, k], ηb[i, j, k], dt, rheology, phase_ratio, 0, ΔT, melt_fraction, i, j, k)
        end

        if do_strain_rate && all((i, j, k) .≤ size(εyz))
            _dz_vy = @dz(_di_vy, k)
            _dy_vz = @dy(_di_vz, j)
            εyz[i, j, k] =
                0.5 * (
                _dz_vy * (Vy[i + 1, j, k + 1] - Vy[i + 1, j, k]) +
                    _dy_vz * (Vz[i + 1, j + 1, k] - Vz[i + 1, j, k])
            )
        end

        if do_strain_rate && all((i, j, k) .≤ size(εxz))
            _dz_vx = @dz(_di_vx, k)
            _dx_vz = @dx(_di_vz, i)
            εxz[i, j, k] =
                0.5 * (
                _dz_vx * (Vx[i, j + 1, k + 1] - Vx[i, j + 1, k]) +
                    _dx_vz * (Vz[i + 1, j + 1, k] - Vz[i, j + 1, k])
            )
        end

        if do_strain_rate && all((i, j, k) .≤ size(εxy))
            _dy_vx = @dy(_di_vx, j)
            _dx_vy = @dx(_di_vy, i)
            εxy[i, j, k] =
                0.5 * (
                _dy_vx * (Vx[i, j + 1, k + 1] - Vx[i, j, k + 1]) +
                    _dx_vy * (Vy[i + 1, j, k + 1] - Vy[i, j, k + 1])
            )
        end
    end

    return nothing
end

## RESIDUALS

@parallel_indices (i, j) function compute_PH_residual_V!(
        Rx::AbstractArray{T, 2}, Ry, P, ΔPψ, τxx, τyy, τxy, ρgx, ρgy, _di_center, _di_vertex
    ) where {T}
    # Cell-centred fields are differenced with the wrapping stencil: `Rx` reaches `i = nx` only
    # when the x-direction is periodic, and that row is the seam face at `Vx[nx + 1, :]`, whose
    # east neighbour is cell 1. The vertex field `τxy` needs no wrap -- `τxy[nx + 1, :]` is the
    # seam vertex itself.
    Base.@propagate_inbounds @inline av_xa(A) = _av_xa_wrap(A, i, j)
    Base.@propagate_inbounds @inline av_ya(A) = _av_ya_wrap(A, i, j)

    if i ≤ size(Rx, 1) && j ≤ size(Rx, 2)
        _dx_c = @dx(_di_center, i)
        _dy_v = @dy(_di_vertex, j)
        Base.@propagate_inbounds @inline d_xa(A) = _d_xa_wrap(A, _dx_c, i, j)
        Base.@propagate_inbounds @inline d_yi(A) = _d_yi(A, _dy_v, i, j)
        Rx[i, j] = d_xa(τxx) + d_yi(τxy) - d_xa(P) - d_xa(ΔPψ) - av_xa(ρgx)
    end
    if i ≤ size(Ry, 1) && j ≤ size(Ry, 2)
        _dy_c = @dy(_di_center, j)
        _dx_v = @dx(_di_vertex, i)
        Base.@propagate_inbounds @inline d_ya(A) = _d_ya_wrap(A, _dy_c, i, j)
        Base.@propagate_inbounds @inline d_xi(A) = _d_xi(A, _dx_v, i, j)
        Ry[i, j] = d_ya(τyy) + d_xi(τxy) - d_ya(P) - d_ya(ΔPψ) - av_ya(ρgy)
    end
    return nothing
end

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
        _di_center,
        _di_vertex,
        dt,
        dirichlet,
    ) where {T}
    compute_PH_residual_V_point!(
        Rx, Ry, Vx, Vy, P, ΔPψ, τxx, τyy, τxy, ρgx, ρgy, _di_center, _di_vertex, dt, dirichlet, i, j,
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
        _di_center,
        _di_vertex,
        dt,
        dirichlet,
        i::Integer, j::Integer,
    ) where {T}
    # See the overload above: cell-centred fields wrap, the vertex field `τxy` does not.
    Base.@propagate_inbounds @inline av_xa(A) = _av_xa_wrap(A, i, j)
    Base.@propagate_inbounds @inline av_ya(A) = _av_ya_wrap(A, i, j)

    if i ≤ size(Rx, 1) && j ≤ size(Rx, 2)
        _dx_c = @dx(_di_center, i)
        _dy_v = @dy(_di_vertex, j)
        Base.@propagate_inbounds @inline d_xa(A) = _d_xa_wrap(A, _dx_c, i, j)
        Base.@propagate_inbounds @inline d_yi(A) = _d_yi(A, _dy_v, i, j)
        # momentum row (i, j) drives Vx[i + 1, j + 1]; a prescribed velocity has no residual
        Rx[i, j] = isdirichlet(dirichlet.Vx, i + 1, j + 1) ? zero(T) :
            d_xa(τxx) + d_yi(τxy) - d_xa(P) - d_xa(ΔPψ) - av_xa(ρgx)
    end

    if i ≤ size(Ry, 1) && j ≤ size(Ry, 2)
        _dy_c = @dy(_di_center, j)
        _dx_v = @dx(_di_vertex, i)
        Base.@propagate_inbounds @inline d_ya(A) = _d_ya_wrap(A, _dy_c, i, j)
        Base.@propagate_inbounds @inline d_xi(A) = _d_xi(A, _dx_v, i, j)
        ρg_correction = fssa_residual(dt, Vy, (Vx,), ρgy, nothing, _di_center, (size(Rx, 1) == size(ρgy, 1), false), (i, j))

        Ry[i, j] = isdirichlet(dirichlet.Vy, i + 1, j + 1) ? zero(T) :
            d_ya(τyy) + d_xi(τxy) - d_ya(P) - d_ya(ΔPψ) - av_ya(ρgy) + ρg_correction
    end

    return nothing
end

@parallel_indices (i, j, k) function compute_PH_residual_V!(
        Rx::AbstractArray{T, 3}, Ry, Rz, P, ΔPψ, τxx, τyy, τzz, τyz, τxz, τxy, ρgx, ρgy, ρgz, _di_center, _di_vertex
    ) where {T}

    # Cell-centred fields are differenced with the wrapping stencil: a momentum row reaches the
    # last cell index only when its direction is periodic, and that row is the seam face, whose
    # forward neighbour is cell 1. The vertex reads (`τxy`, `τxz`, `τyz`) and the velocity writes
    # land on the seam plane of their own arrays and need no wrap.
    Base.@propagate_inbounds @inline d_xa(A, _dx) = _d_xa_wrap(A, _dx, i, j, k)
    Base.@propagate_inbounds @inline d_ya(A, _dy) = _d_ya_wrap(A, _dy, i, j, k)
    Base.@propagate_inbounds @inline d_za(A, _dz) = _d_za_wrap(A, _dz, i, j, k)
    Base.@propagate_inbounds @inline av_x(A) = _av_xa_wrap(A, i, j, k)
    Base.@propagate_inbounds @inline av_y(A) = _av_ya_wrap(A, i, j, k)
    Base.@propagate_inbounds @inline av_z(A) = _av_za_wrap(A, i, j, k)

    if i ≤ size(Rx, 1) && j ≤ size(Rx, 2) && k ≤ size(Rx, 3)
        _dx = @dx(_di_center, i)
        _dy = @dy(_di_vertex, j)
        _dz = @dz(_di_vertex, k)

        Rx[i, j, k] =
            d_xa(τxx, _dx) +
            _dy * (τxy[i + 1, j + 1, k] - τxy[i + 1, j, k]) +
            _dz * (τxz[i + 1, j, k + 1] - τxz[i + 1, j, k]) -
            d_xa(P, _dx) - d_xa(ΔPψ, _dx) - av_x(ρgx)
    end
    if i ≤ size(Ry, 1) && j ≤ size(Ry, 2) && k ≤ size(Ry, 3)
        _dx = @dx(_di_vertex, i)
        _dy = @dy(_di_center, j)
        _dz = @dz(_di_vertex, k)

        Ry[i, j, k] =
            d_ya(τyy, _dy) +
            _dx * (τxy[i + 1, j + 1, k] - τxy[i, j + 1, k]) +
            _dz * (τyz[i, j + 1, k + 1] - τyz[i, j + 1, k]) -
            d_ya(P, _dy) - d_ya(ΔPψ, _dy) - av_y(ρgy)
    end
    if i ≤ size(Rz, 1) && j ≤ size(Rz, 2) && k ≤ size(Rz, 3)
        _dx = @dx(_di_vertex, i)
        _dy = @dy(_di_vertex, j)
        _dz = @dz(_di_center, k)

        Rz[i, j, k] =
            d_za(τzz, _dz) +
            _dx * (τxz[i + 1, j, k + 1] - τxz[i, j, k + 1]) +
            _dy * (τyz[i, j + 1, k + 1] - τyz[i, j, k + 1]) -
            d_za(P, _dz) - d_za(ΔPψ, _dz) - av_z(ρgz)
    end
    return nothing
end

@parallel_indices (i, j, k) function compute_PH_residual_V!(
        Rx::AbstractArray{T, 3}, Ry, Rz, Vx, Vy, Vz, P, ΔPψ, τxx, τyy, τzz, τyz, τxz, τxy, ρgx, ρgy, ρgz, _di_center, _di_vertex, dt, dirichlet
    ) where {T}
    # `dirichlet` is always empty in 3D; see `check_velocity_dirichlet`
    R, V, τ, ρg = (Rx, Ry, Rz), (Vx, Vy, Vz), (τxx, τyy, τzz, τyz, τxz, τxy), (ρgx, ρgy, ρgz)
    periodic = (size(Rx, 1) == size(ρgz, 1), size(Ry, 2) == size(ρgz, 2), false)
    Base.Cartesian.@nexprs 3 d -> begin
        if i ≤ size(R[d], 1) && j ≤ size(R[d], 2) && k ≤ size(R[d], 3)
            R[d][i, j, k] = momentum_residual3D(Val(d), V, P, ΔPψ, τ, ρg, _di_center, _di_vertex, dt, periodic, i, j, k)
        end
    end
    return nothing
end

# Momentum residual of velocity component `d` in row (i, j, k), with the free-surface stabilization
# in the z row. Cell-centred fields are differenced with the wrapping stencil: a momentum row reaches
# the last cell index only when its direction is periodic, and that row is the seam face, whose
# forward neighbour is cell 1. The vertex reads (`τxy`, `τxz`, `τyz`) land on the seam plane of their
# own arrays and need no wrap.
Base.@propagate_inbounds @inline function momentum_residual3D(::Val{1}, V, P, ΔPψ, τ, ρg, _di_center, _di_vertex, dt, periodic, i, j, k)
    τxx, _, _, _, τxz, τxy = τ
    _dx = @dx(_di_center, i)
    _dy = @dy(_di_vertex, j)
    _dz = @dz(_di_vertex, k)
    return _d_xa_wrap(τxx, _dx, i, j, k) +
        _dy * (τxy[i + 1, j + 1, k] - τxy[i + 1, j, k]) +
        _dz * (τxz[i + 1, j, k + 1] - τxz[i + 1, j, k]) -
        _d_xa_wrap(P, _dx, i, j, k) - _d_xa_wrap(ΔPψ, _dx, i, j, k) - _av_xa_wrap(ρg[1], i, j, k)
end

Base.@propagate_inbounds @inline function momentum_residual3D(::Val{2}, V, P, ΔPψ, τ, ρg, _di_center, _di_vertex, dt, periodic, i, j, k)
    _, τyy, _, τyz, _, τxy = τ
    _dx = @dx(_di_vertex, i)
    _dy = @dy(_di_center, j)
    _dz = @dz(_di_vertex, k)
    return _d_ya_wrap(τyy, _dy, i, j, k) +
        _dx * (τxy[i + 1, j + 1, k] - τxy[i, j + 1, k]) +
        _dz * (τyz[i, j + 1, k + 1] - τyz[i, j + 1, k]) -
        _d_ya_wrap(P, _dy, i, j, k) - _d_ya_wrap(ΔPψ, _dy, i, j, k) - _av_ya_wrap(ρg[2], i, j, k)
end

Base.@propagate_inbounds @inline function momentum_residual3D(::Val{3}, V, P, ΔPψ, τ, ρg, _di_center, _di_vertex, dt, periodic, i, j, k)
    _, _, τzz, τyz, τxz, _ = τ
    _dx = @dx(_di_vertex, i)
    _dy = @dy(_di_vertex, j)
    _dz = @dz(_di_center, k)
    ρg_correction = fssa_residual(dt, V[3], (V[1], V[2]), ρg[3], nothing, _di_center, periodic, (i, j, k))
    return _d_za_wrap(τzz, _dz, i, j, k) +
        _dx * (τxz[i + 1, j, k + 1] - τxz[i, j, k + 1]) +
        _dy * (τyz[i, j + 1, k + 1] - τyz[i, j, k + 1]) -
        _d_za_wrap(P, _dz, i, j, k) - _d_za_wrap(ΔPψ, _dz, i, j, k) - _av_za_wrap(ρg[3], i, j, k) + ρg_correction
end

# Non-fused 3D DR residual (no damped velocity update). Used to probe the discretized momentum
# operator column-by-column (see the Gershgorin row-sum test), where only the raw residual per
# unit input is needed, not the pseudo-time state (dVdτ, α, β, dτV) carried by
# `compute_DR_residual_update_V!`.
@parallel_indices (i, j, k) function compute_DR_residual_V!(
        Rx::AbstractArray{T, 3},
        Ry,
        Rz,
        P,
        P_num,
        ΔPψ,
        τxx,
        τyy,
        τzz,
        τyz,
        τxz,
        τxy,
        ρgx,
        ρgy,
        ρgz,
        Dx,
        Dy,
        Dz,
        _di_center,
        _di_vertex,
    ) where {T}

    # Cell-centred fields are differenced with the wrapping stencil: a momentum row reaches the
    # last cell index only when its direction is periodic, and that row is the seam face, whose
    # forward neighbour is cell 1. The vertex reads (`τxy`, `τxz`, `τyz`) and the velocity writes
    # land on the seam plane of their own arrays and need no wrap.
    Base.@propagate_inbounds @inline d_xa(A, _dx) = _d_xa_wrap(A, _dx, i, j, k)
    Base.@propagate_inbounds @inline d_ya(A, _dy) = _d_ya_wrap(A, _dy, i, j, k)
    Base.@propagate_inbounds @inline d_za(A, _dz) = _d_za_wrap(A, _dz, i, j, k)
    Base.@propagate_inbounds @inline av_x(A) = _av_xa_wrap(A, i, j, k)
    Base.@propagate_inbounds @inline av_y(A) = _av_ya_wrap(A, i, j, k)
    Base.@propagate_inbounds @inline av_z(A) = _av_za_wrap(A, i, j, k)

    if i ≤ size(Rx, 1) && j ≤ size(Rx, 2) && k ≤ size(Rx, 3)
        _dx = @dx(_di_center, i)
        _dy = @dy(_di_vertex, j)
        _dz = @dz(_di_vertex, k)

        Rx[i, j, k] =
            (
            d_xa(τxx, _dx) +
                _dy * (τxy[i + 1, j + 1, k] - τxy[i + 1, j, k]) +
                _dz * (τxz[i + 1, j, k + 1] - τxz[i + 1, j, k]) -
                d_xa(P, _dx) - d_xa(P_num, _dx) - d_xa(ΔPψ, _dx) - av_x(ρgx)
        ) / Dx[i, j, k]
    end
    if i ≤ size(Ry, 1) && j ≤ size(Ry, 2) && k ≤ size(Ry, 3)
        _dx = @dx(_di_vertex, i)
        _dy = @dy(_di_center, j)
        _dz = @dz(_di_vertex, k)

        Ry[i, j, k] =
            (
            d_ya(τyy, _dy) +
                _dx * (τxy[i + 1, j + 1, k] - τxy[i, j + 1, k]) +
                _dz * (τyz[i, j + 1, k + 1] - τyz[i, j + 1, k]) -
                d_ya(P, _dy) - d_ya(P_num, _dy) - d_ya(ΔPψ, _dy) - av_y(ρgy)
        ) / Dy[i, j, k]
    end
    if i ≤ size(Rz, 1) && j ≤ size(Rz, 2) && k ≤ size(Rz, 3)
        _dx = @dx(_di_vertex, i)
        _dy = @dy(_di_vertex, j)
        _dz = @dz(_di_center, k)

        Rz[i, j, k] =
            (
            d_za(τzz, _dz) +
                _dx * (τxz[i + 1, j, k + 1] - τxz[i, j, k + 1]) +
                _dy * (τyz[i, j + 1, k + 1] - τyz[i, j, k + 1]) -
                d_za(P, _dz) - d_za(P_num, _dz) - d_za(ΔPψ, _dz) - av_z(ρgz)
        ) / Dz[i, j, k]
    end

    return nothing
end

@parallel_indices (I...) function compute_dV!(
        dV::NTuple{N, AbstractArray{T, N}},
        dVdτ::NTuple{N, AbstractArray{T, N}},
        βV::NTuple{N, AbstractArray{T, N}},
        dτV::NTuple{N, AbstractArray{T, N}},
    ) where {N, T}

    ntuple(Val(N)) do d
        @inline
        if all(I .≤ size(dV[d]))
            dV[d][I...] = dVdτ[d][I...] * βV[d][I...] * dτV[d][I...]
        end
    end

    return nothing
end

@parallel_indices (I...) function update_cV!(
        cV::NTuple{N, AbstractArray{T, N}}, cV_I
    ) where {N, T}

    ntuple(Val(N)) do d
        @inline
        if all(I .≤ size(cV[d]))
            cV[d][I...] = cV_I
        end
    end

    return nothing
end

## DR VELOCITY RESIDUAL + DAMPED UPDATE (fused)
# Per-index damped pseudo-transient velocity update of the fused residual kernels. Returns
# (dVdτⁿ⁺¹, ΔV) so the caller can update V without re-reading the residual from global memory.
# GPU-safe (tuple return).
@inline function damped_update_V(dVdτ, R, α, β, dτ)
    dVdτ_new = α * dVdτ + R
    return dVdτ_new, dVdτ_new * β * dτ
end

"""
    update_horizontal_V!(V, dVdτ, βV, dτV, dt)

Add the damped increment `dVdτ * βV * dτV` to the horizontal velocities, which
`compute_DR_residual_update_V!` leaves unchanged when the free-surface stabilization is on.
`dt` is the one passed to that kernel; without stabilization (`dt = 0`) this is a no-op.
"""
function update_horizontal_V!(V, dVdτ, βV, dτV, dt)
    iszero(dt) && return nothing
    for d in 1:(length(V) - 1)
        @parallel_async (@idx size(dVdτ[d])) _update_V!(V[d], dVdτ[d], βV[d], dτV[d])
    end
    return nothing
end

@parallel_indices (I...) function _update_V!(V, dVdτ, βV, dτV)
    @inbounds V[(I .+ 1)...] += dVdτ[I...] * βV[I...] * dτV[I...]
    return nothing
end

# Fuses the velocity residual (R = ∂ⱼτiⱼ − ∂ᵢ(P + θc) − ρgᵢ, /Dᵢ, where the
# small pressure correction θc = P_num + ΔPψ is assembled once per iteration by the stress kernel)
# with the damped update `damped_update_V`. Folding only the two small corrections (not the
# large hydrostatic P) collapses three neighbour-stencil reads into two while keeping P differenced
# at full precision. R[I] is written to global memory (needed by the residual norm / λmin) and
# immediately reused in-register for the velocity update.
# With free-surface stabilization (`dt` ≠ 0) the normal momentum rows read the horizontal velocities
# of neighboring faces, so the kernel leaves these unchanged and `update_horizontal_V!` must follow.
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
        _di_center,
        _di_vertex,
        dt,
        dirichlet,
    ) where {T}
    # Cell-centred fields are differenced with the wrapping stencil: a momentum row reaches the
    # last cell index only when its direction is periodic, and that row is the seam face, whose
    # forward neighbour is cell 1. Vertex reads (`τxy`) and the velocity write land on the seam
    # plane of their own arrays and need no wrap.
    Base.@propagate_inbounds @inline av_xa(A) = _av_xa_wrap(A, i, j)
    Base.@propagate_inbounds @inline av_ya(A) = _av_ya_wrap(A, i, j)

    @inbounds begin
        # A prescribed velocity is re-imposed every iteration and contributes no residual or
        # damping history.
        if i ≤ size(Rx, 1) && j ≤ size(Rx, 2) && isdirichlet(dirichlet.Vx, i + 1, j + 1)
            apply_dirichlet!(Vx, dirichlet.Vx, i + 1, j + 1)
            Rx[i, j] = zero(T)
            dVxdτ[i, j] = zero(T)
        elseif i ≤ size(Rx, 1) && j ≤ size(Rx, 2)
            _dx_c = @dx(_di_center, i)
            _dy_v = @dy(_di_vertex, j)
            Base.@propagate_inbounds @inline d_xa(A) = _d_xa_wrap(A, _dx_c, i, j)
            Base.@propagate_inbounds @inline d_yi(A) = _d_yi(A, _dy_v, i, j)
            Rx_ij = (d_xa(τxx) + d_yi(τxy) - d_xa(P) - d_xa(θc) - av_xa(ρgx)) / Dx[i, j]
            Rx[i, j] = Rx_ij

            dVx_new, ΔVx = damped_update_V(dVxdτ[i, j], Rx_ij, αVx[i, j], βVx[i, j], dτVx[i, j])
            dVxdτ[i, j] = dVx_new
            iszero(dt) && (Vx[i + 1, j + 1] += ΔVx)
        end
        if i ≤ size(Ry, 1) && j ≤ size(Ry, 2) && isdirichlet(dirichlet.Vy, i + 1, j + 1)
            apply_dirichlet!(Vy, dirichlet.Vy, i + 1, j + 1)
            Ry[i, j] = zero(T)
            dVydτ[i, j] = zero(T)
        elseif i ≤ size(Ry, 1) && j ≤ size(Ry, 2)
            _dy_c = @dy(_di_center, j)
            _dx_v = @dx(_di_vertex, i)
            Base.@propagate_inbounds @inline d_ya(A) = _d_ya_wrap(A, _dy_c, i, j)
            Base.@propagate_inbounds @inline d_xi(A) = _d_xi(A, _dx_v, i, j)
            ρg_correction = fssa_residual(dt, Vy, (Vx,), ρgy, nothing, _di_center, (size(Rx, 1) == size(ρgy, 1), false), (i, j))
            Ry_ij = (d_ya(τyy) + d_xi(τxy) - d_ya(P) - d_ya(θc) - av_ya(ρgy) + ρg_correction) / Dy[i, j]
            Ry[i, j] = Ry_ij

            dVy_new, ΔVy = damped_update_V(dVydτ[i, j], Ry_ij, αVy[i, j], βVy[i, j], dτVy[i, j])
            dVydτ[i, j] = dVy_new
            Vy[i + 1, j + 1] += ΔVy
        end
    end

    return nothing
end

@parallel_indices (i, j, k) function compute_DR_residual_update_V!(
        Rx::AbstractArray{T, 3},
        Ry,
        Rz,
        Vx,
        Vy,
        Vz,
        dVxdτ,
        dVydτ,
        dVzdτ,
        P,
        θc,
        τxx,
        τyy,
        τzz,
        τyz,
        τxz,
        τxy,
        ρgx,
        ρgy,
        ρgz,
        Dx,
        Dy,
        Dz,
        αVx,
        αVy,
        αVz,
        βVx,
        βVy,
        βVz,
        dτVx,
        dτVy,
        dτVz,
        _di_center,
        _di_vertex,
        dt,
        dirichlet,
    ) where {T}
    # `dirichlet` is always empty in 3D; see `check_velocity_dirichlet`

    # Cell-centred fields are differenced with the wrapping stencil: a momentum row reaches the
    # last cell index only when its direction is periodic, and that row is the seam face, whose
    # forward neighbour is cell 1. The vertex reads (`τxy`, `τxz`, `τyz`) and the velocity writes
    # land on the seam plane of their own arrays and need no wrap.
    Base.@propagate_inbounds @inline d_xa(A, _dx) = _d_xa_wrap(A, _dx, i, j, k)
    Base.@propagate_inbounds @inline d_ya(A, _dy) = _d_ya_wrap(A, _dy, i, j, k)
    Base.@propagate_inbounds @inline d_za(A, _dz) = _d_za_wrap(A, _dz, i, j, k)
    Base.@propagate_inbounds @inline av_x(A) = _av_xa_wrap(A, i, j, k)
    Base.@propagate_inbounds @inline av_y(A) = _av_ya_wrap(A, i, j, k)
    Base.@propagate_inbounds @inline av_z(A) = _av_za_wrap(A, i, j, k)

    @inbounds begin
        if i ≤ size(Rx, 1) && j ≤ size(Rx, 2) && k ≤ size(Rx, 3)
            _dx = @dx(_di_center, i)
            _dy = @dy(_di_vertex, j)
            _dz = @dz(_di_vertex, k)

            Rx_ijk =
                (
                d_xa(τxx, _dx) +
                    _dy * (τxy[i + 1, j + 1, k] - τxy[i + 1, j, k]) +
                    _dz * (τxz[i + 1, j, k + 1] - τxz[i + 1, j, k]) -
                    d_xa(P, _dx) - d_xa(θc, _dx) - av_x(ρgx)
            ) / Dx[i, j, k]
            Rx[i, j, k] = Rx_ijk

            dVx_new, ΔVx = damped_update_V(dVxdτ[i, j, k], Rx_ijk, αVx[i, j, k], βVx[i, j, k], dτVx[i, j, k])
            dVxdτ[i, j, k] = dVx_new
            iszero(dt) && (Vx[i + 1, j + 1, k + 1] += ΔVx)
        end
        if i ≤ size(Ry, 1) && j ≤ size(Ry, 2) && k ≤ size(Ry, 3)
            _dx = @dx(_di_vertex, i)
            _dy = @dy(_di_center, j)
            _dz = @dz(_di_vertex, k)

            Ry_ijk =
                (
                d_ya(τyy, _dy) +
                    _dx * (τxy[i + 1, j + 1, k] - τxy[i, j + 1, k]) +
                    _dz * (τyz[i, j + 1, k + 1] - τyz[i, j + 1, k]) -
                    d_ya(P, _dy) - d_ya(θc, _dy) - av_y(ρgy)
            ) / Dy[i, j, k]
            Ry[i, j, k] = Ry_ijk

            dVy_new, ΔVy = damped_update_V(dVydτ[i, j, k], Ry_ijk, αVy[i, j, k], βVy[i, j, k], dτVy[i, j, k])
            dVydτ[i, j, k] = dVy_new
            iszero(dt) && (Vy[i + 1, j + 1, k + 1] += ΔVy)
        end
        if i ≤ size(Rz, 1) && j ≤ size(Rz, 2) && k ≤ size(Rz, 3)
            _dx = @dx(_di_vertex, i)
            _dy = @dy(_di_vertex, j)
            _dz = @dz(_di_center, k)
            ρg_correction = fssa_residual(dt, Vz, (Vx, Vy), ρgz, nothing, _di_center, (size(Rx, 1) == size(ρgz, 1), size(Ry, 2) == size(ρgz, 2), false), (i, j, k))
            Rz_ijk =
                (
                d_za(τzz, _dz) +
                    _dx * (τxz[i + 1, j, k + 1] - τxz[i, j, k + 1]) +
                    _dy * (τyz[i, j + 1, k + 1] - τyz[i, j, k + 1]) -
                    d_za(P, _dz) - d_za(θc, _dz) - av_z(ρgz) + ρg_correction
            ) / Dz[i, j, k]
            Rz[i, j, k] = Rz_ijk

            dVz_new, ΔVz = damped_update_V(dVzdτ[i, j, k], Rz_ijk, αVz[i, j, k], βVz[i, j, k], dτVz[i, j, k])
            dVzdτ[i, j, k] = dVz_new
            Vz[i + 1, j + 1, k + 1] += ΔVz
        end
    end

    return nothing
end
