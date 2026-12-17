"""
    compute_∇V!(∇V, V, ϕ, _di)

Compute the divergence of the velocity field `V` and store it in `∇V`, taking into account the rock ratio `ϕ` and grid spacing `_di`.

The divergence is evaluated only for retained pressure cells. The local
continuity degree of freedom is eliminated when one of its surrounding
staggered velocity faces is disconnected:

                 Vy[i, j+1]
                       o
                       |
        Vx[i, j]  o--- p[i,j] ---o  Vx[i+1, j]
                       |
                       o
                 Vy[i, j]

This is null-space elimination, not an air velocity equation.
"""
@parallel_indices (I...) function compute_∇V!(
        ∇V::AbstractArray{T, N}, V::NTuple{N}, ϕ::JustRelax.RockRatio, _di::NTuple{N}
    ) where {T, N}
    @inbounds ∇V[I...] =
        isvalid_c(ϕ, I...) ? div(V..., @dxi(_di, I...)..., I...) : zero(T)
    return nothing
end

"""
    compute_strain_rate!(εxx, εyy, εxy, ∇V, Vx, Vy, ϕ, _di_vertex, _di_vx, _di_vy)

Compute the components of the strain rate tensor `ε` from the velocity field `V` and its divergence `∇V`, taking into account the rock ratio `ϕ`.

The normal components take the inverse cell widths `_di_vertex`; `εxy` takes the inverse
spacing of the velocity component it differentiates (`_di_vx`, `_di_vy`, as in
`grid._di.velocity`).

`ϕ` selects which entries are computed at all; it does not scale them. The rock
fraction enters the momentum balance once, where the stress divergence is taken
(`d_xa(τxx, ϕ.center)`, `d_yi(τxy, ϕ.vertex)`). Scaling `ε` by it as well would
weight the deviatoric term by `ϕ²` while pressure and buoyancy carry `ϕ`, which
softens partially filled cells relative to the rest of the momentum equation.
"""
@parallel_indices (i, j) function compute_strain_rate!(
        εxx::AbstractArray{T, 2},
        εyy,
        εxy,
        ∇V,
        Vx,
        Vy,
        ϕ::JustRelax.RockRatio,
        _di_vertex,
        _di_vx,
        _di_vy,
    ) where {T}
    _dy_vx = @dy(_di_vx, j)
    _dx_vy = @dx(_di_vy, i)

    Vx1 = Vx[i, j]
    Vx2 = Vx[i, j + 1]
    Vy1 = Vy[i, j]
    Vy2 = Vy[i + 1, j]
    if all((i, j) .≤ size(εxx))
        _dx, _dy = @dxi(_di_vertex, i, j)
        @inbounds if isvalid_c(ϕ, i, j)
            Vx3 = Vx[i + 1, j + 1]
            Vy3 = Vy[i + 1, j + 1]

            ∇V_ij = ∇V[i, j] / 3
            εxx[i, j] = (Vx3 - Vx2) * _dx - ∇V_ij
            εyy[i, j] = (Vy3 - Vy2) * _dy - ∇V_ij
        else
            εxx[i, j] = zero(T)
            εyy[i, j] = zero(T)
        end
    end
    @inbounds if isvalid_v(ϕ, i, j)
        εxy[i, j] = 0.5 * ((Vx2 - Vx1) * _dy_vx + (Vy2 - Vy1) * _dx_vy)
    else
        εxy[i, j] = zero(T)
    end

    return nothing
end

"""
    compute_strain_rate_from_increment!(εxx, εyy, εxy, Δεxx, Δεyy, Δεxy, ϕ, _dt)

Compute the components of the strain rate tensor `ε` from the strain increments `Δε`, taking into account the rock ratio `ϕ` and time step `_dt`.

As in `compute_strain_rate!`, `ϕ` only selects which entries are computed; the
rock fraction is applied once, in the stress divergence.
"""
@parallel_indices (i, j) function compute_strain_rate_from_increment!(
        εxx::AbstractArray{T, 2}, εyy, εxy, Δεxx, Δεyy, Δεxy, ϕ::JustRelax.RockRatio, _dt
    ) where {T}

    if all((i, j) .≤ size(εxx))
        if isvalid_c(ϕ, i, j)
            εxx[i, j] = Δεxx[i, j] * _dt
            εyy[i, j] = Δεyy[i, j] * _dt
        else
            εxx[i, j] = zero(T)
            εyy[i, j] = zero(T)
        end

    end

    εxy[i, j] = if isvalid_v(ϕ, i, j)
        Δεxy[i, j] * _dt
    else
        zero(T)
    end


    return nothing
end

"""
    compute_strain_rate!(∇V, εxx, εyy, εzz, εyz, εxz, εxy, Vx, Vy, Vz, ϕ, _di_vertex, _di_vx, _di_vy, _di_vz)

Compute the 3D components of the strain rate tensor `ε` from the velocity field `V` and its divergence `∇V`, taking into account the rock ratio `ϕ`.

The normal components take the inverse cell widths `_di_vertex`; each shear component
takes the inverse spacing of the velocity component it differentiates (`_di_vx`,
`_di_vy`, `_di_vz`, as in `grid._di.velocity`). Each may be a uniform scalar or a
per-index vector.
"""
@parallel_indices (i, j, k) function compute_strain_rate!(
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
        ϕ::JustRelax.RockRatio,
        _di_vertex,
        _di_vx,
        _di_vy,
        _di_vz,
    ) where {T}
    @inbounds begin
        # normal components are all located @ cell centers
        if all((i, j, k) .≤ size(εxx))
            if isvalid_c(ϕ, i, j, k)
                _dx, _dy, _dz = @dxi(_di_vertex, i, j, k)
                ∇Vijk = ∇V[i, j, k] * inv(3)
                # Compute ε_xx
                εxx[i, j, k] = _d_xi(Vx, _dx, i, j, k) - ∇Vijk
                # Compute ε_yy
                εyy[i, j, k] = _d_yi(Vy, _dy, i, j, k) - ∇Vijk
                # Compute ε_zz
                εzz[i, j, k] = _d_zi(Vz, _dz, i, j, k) - ∇Vijk
            else
                εxx[i, j, k] = zero(T)
                εyy[i, j, k] = zero(T)
                εzz[i, j, k] = zero(T)
            end
        end
        # Compute ε_yz
        if all((i, j, k) .≤ size(εyz))
            if isvalid_yz(ϕ, i, j, k)
                εyz[i, j, k] =
                    0.5 * (
                    @dz(_di_vy, k) * (Vy[i + 1, j, k + 1] - Vy[i + 1, j, k]) +
                        @dy(_di_vz, j) * (Vz[i + 1, j + 1, k] - Vz[i + 1, j, k])
                )
            else
                εyz[i, j, k] = zero(T)
            end
        end
        # Compute ε_xz
        if all((i, j, k) .≤ size(εxz))
            if isvalid_xz(ϕ, i, j, k)
                εxz[i, j, k] =
                    0.5 * (
                    @dz(_di_vx, k) * (Vx[i, j + 1, k + 1] - Vx[i, j + 1, k]) +
                        @dx(_di_vz, i) * (Vz[i + 1, j + 1, k] - Vz[i, j + 1, k])
                )
            else
                εxz[i, j, k] = zero(T)
            end
        end
        # Compute ε_xy
        if all((i, j, k) .≤ size(εxy))
            if isvalid_xy(ϕ, i, j, k)
                εxy[i, j, k] =
                    0.5 * (
                    @dy(_di_vx, j) * (Vx[i, j + 1, k + 1] - Vx[i, j, k + 1]) +
                        @dx(_di_vy, i) * (Vy[i + 1, j, k + 1] - Vy[i, j, k + 1])
                )
            else
                εxy[i, j, k] = zero(T)
            end
        end
    end
    return nothing
end

"""
    compute_V!(Vx, Vy, Rx, Ry, P, τxx, τyy, τxy, ηdτ, ρgx, ρgy, ητ, ϕ, _di_center, _di_vertex)

Compute the velocity field `V` from the pressure `P`, stress components `τ`, and other parameters, taking into account the rock ratio `ϕ` and the inverse grid spacings at cell centers and vertices (`_di_center`, `_di_vertex`, as in `grid._di`).

Each active face update uses its own liquid face mass. When the density-gradient
free-surface correction is enabled, it is included implicitly in that local
diagonal; inactive faces receive zero velocity and zero residual.
"""
@parallel_indices (i, j) function compute_V!(
        Vx::AbstractArray{T, 2},
        Vy,
        Rx,
        Ry,
        P,
        τxx,
        τyy,
        τxy,
        ηdτ,
        ρgx,
        ρgy,
        ητ,
        ϕ::JustRelax.RockRatio,
        _di_center,
        _di_vertex,
    ) where {T}
    Base.@propagate_inbounds @inline av_xa(A, ϕ) = _av_xa(A, ϕ, i, j)
    Base.@propagate_inbounds @inline av_ya(A, ϕ) = _av_ya(A, ϕ, i, j)
    Base.@propagate_inbounds @inline av_xa(A) = _av_xa(A, i, j)
    Base.@propagate_inbounds @inline av_ya(A) = _av_ya(A, i, j)

    if all((i, j) .< size(Vx) .- 1)
        _dx_c = @dx(_di_center, i)
        _dy_v = @dy(_di_vertex, j)
        Base.@propagate_inbounds @inline d_xa(A, ϕ) = _d_xa(A, ϕ, _dx_c, i, j)
        Base.@propagate_inbounds @inline d_yi(A, ϕ) = _d_yi(A, ϕ, _dy_v, i, j)
        if isvalid_vx(ϕ, i + 1, j)
            Rx[i, j] =
                R_Vx = (
                -variational_pressure_gradient(P, ϕ, Val(1), _dx_c, i, j) + d_xa(τxx, ϕ.center) + d_yi(τxy, ϕ.vertex) -
                    _face_body_force(ρgx, ϕ.center, ϕ.Vx[i + 1, j], Val(1), i, j)
            )
            Vx[i + 1, j + 1] += R_Vx * ηdτ / (variational_face_mass(ϕ.Vx[i + 1, j]) * av_xa(ητ))
        else
            Rx[i, j] = zero(T)
            Vx[i + 1, j + 1] = zero(T)
        end
    end

    if all((i, j) .< size(Vy) .- 1)
        _dy_c = @dy(_di_center, j)
        _dx_v = @dx(_di_vertex, i)
        Base.@propagate_inbounds @inline d_ya(A, ϕ) = _d_ya(A, ϕ, _dy_c, i, j)
        Base.@propagate_inbounds @inline d_xi(A, ϕ) = _d_xi(A, ϕ, _dx_v, i, j)
        if isvalid_vy(ϕ, i, j + 1)
            Ry[i, j] =
                R_Vy =
                -variational_pressure_gradient(P, ϕ, Val(2), _dy_c, i, j) + d_ya(τyy, ϕ.center) + d_xi(τxy, ϕ.vertex) -
                _face_body_force(ρgy, ϕ.center, ϕ.Vy[i, j + 1], Val(2), i, j)
            Vy[i + 1, j + 1] += R_Vy * ηdτ / (variational_face_mass(ϕ.Vy[i, j + 1]) * av_ya(ητ))
        else
            Ry[i, j] = zero(T)
            Vy[i + 1, j + 1] = zero(T)
        end
    end

    return nothing
end

"""
    compute_Vx!(Vx, Rx, P, τxx, τxy, ηdτ, ρgx, ητ, ϕ, _di_center, _di_vertex)

Compute the x-component of the velocity field `Vx` from the pressure `P`, stress components `τ`, and other parameters, taking into account the rock ratio `ϕ` and the inverse grid spacings at cell centers and vertices (`_di_center`, `_di_vertex`, as in `grid._di`).
"""
@parallel_indices (i, j) function compute_Vx!(
        Vx::AbstractArray{T, 2},
        Rx,
        P,
        τxx,
        τxy,
        ηdτ,
        ρgx,
        ητ,
        ϕ::JustRelax.RockRatio,
        _di_center,
        _di_vertex,
    ) where {T}
    Base.@propagate_inbounds @inline av_xa(A, ϕ) = _av_xa(A, ϕ, i, j)
    Base.@propagate_inbounds @inline av_xa(A) = _av_xa(A, i, j)

    if all((i, j) .< size(Vx) .- 1)
        _dx_c = @dx(_di_center, i)
        _dy_v = @dy(_di_vertex, j)
        Base.@propagate_inbounds @inline d_xa(A, ϕ) = _d_xa(A, ϕ, _dx_c, i, j)
        Base.@propagate_inbounds @inline d_yi(A, ϕ) = _d_yi(A, ϕ, _dy_v, i, j)
        if isvalid_vx(ϕ, i + 1, j)
            Rx[i, j] =
                R_Vx = (
                -variational_pressure_gradient(P, ϕ, Val(1), _dx_c, i, j) + d_xa(τxx, ϕ.center) + d_yi(τxy, ϕ.vertex) -
                    _face_body_force(ρgx, ϕ.center, ϕ.Vx[i + 1, j], Val(1), i, j)
            )
            Vx[i + 1, j + 1] += R_Vx * ηdτ / (variational_face_mass(ϕ.Vx[i + 1, j]) * av_xa(ητ))
        else
            Rx[i, j] = zero(T)
            Vx[i + 1, j + 1] = zero(T)
        end
    end

    return nothing
end

"""
    compute_Vy!(Vy, Vx, Ry, P, τyy, τxy, ηdτ, ρgy, ητ, ϕ, _di_center, _di_vertex, dt)

Compute the y-component of the velocity field `Vy` from the pressure `P`, stress components `τ`, and other parameters, taking into account the rock ratio `ϕ`, the inverse grid spacings at cell centers and vertices (`_di_center`, `_di_vertex`, as in `grid._di`), and time step `dt`.
"""
@parallel_indices (i, j) function compute_Vy!(
        Vy::AbstractArray{T, 2},
        Vx,
        Ry,
        P,
        τyy,
        τxy,
        ηdτ,
        ρgy,
        ητ,
        ϕ::JustRelax.RockRatio,
        _di_center,
        _di_vertex,
        dt,
    ) where {T}
    Base.@propagate_inbounds @inline av_ya(A, ϕ) = _av_ya(A, ϕ, i, j)
    Base.@propagate_inbounds @inline av_ya(A) = _av_ya(A, i, j)

    @inbounds begin
        if all((i, j) .< size(Vy) .- 1)
            _dy_c = @dy(_di_center, j)
            _dx_v = @dx(_di_vertex, i)
            Base.@propagate_inbounds @inline d_ya(A, ϕ) = _d_ya(A, ϕ, _dy_c, i, j)
            Base.@propagate_inbounds @inline d_xi(A, ϕ) = _d_xi(A, ϕ, _dx_v, i, j)
            if isvalid_vy(ϕ, i, j + 1)
                # Treat the normal free-surface stabilization term implicitly in Vy. Adding it
                # explicitly is unstable for geodynamic timesteps because the correction is
                # evaluated at the old face velocity but is scaled by the physical dt.
                c_fs = -dt * fssa_normal_gradient(ρgy, ϕ, _dy_c, (i, j))
                R_Vy =
                    -variational_pressure_gradient(P, ϕ, Val(2), _dy_c, i, j) + d_ya(τyy, ϕ.center) + d_xi(τxy, ϕ.vertex) -
                    _face_body_force(ρgy, ϕ.center, ϕ.Vy[i, j + 1], Val(2), i, j) +
                    fssa_residual(dt, Vy, (Vx,), ρgy, ϕ, _di_center, (false, false), (i, j))
                face_mass = variational_face_mass(ϕ.Vy[i, j + 1])
                Ry[i, j] = R_Vy
                Vy[i + 1, j + 1] += ηdτ * R_Vy / (face_mass * av_ya(ητ) + ηdτ * c_fs)

            else
                Ry[i, j] = zero(T)
                Vy[i + 1, j + 1] = zero(T)
            end
        end
    end
    return nothing
end

"""
    compute_V!(Vx, Vy, Rx, Ry, P, τxx, τyy, τxy, ηdτ, ρgx, ρgy, ητ, ϕ, _di_center, _di_vertex, dt)

Compute the velocity field `V` from the pressure `P`, stress components `τ`, and other parameters, taking into account the rock ratio `ϕ`, the inverse grid spacings at cell centers and vertices (`_di_center`, `_di_vertex`, as in `grid._di`), and time step `dt`.
"""
@parallel_indices (i, j) function compute_V!(
        Vx::AbstractArray{T, 2},
        Vy,
        Rx,
        Ry,
        P,
        τxx,
        τyy,
        τxy,
        ηdτ,
        ρgx,
        ρgy,
        ητ,
        ϕ::JustRelax.RockRatio,
        _di_center,
        _di_vertex,
        dt,
    ) where {T}
    Base.@propagate_inbounds @inline av_xa(A, ϕ) = _av_xa(A, ϕ, i, j)
    Base.@propagate_inbounds @inline av_ya(A, ϕ) = _av_ya(A, ϕ, i, j)
    Base.@propagate_inbounds @inline av_xa(A) = _av_xa(A, i, j)
    Base.@propagate_inbounds @inline av_ya(A) = _av_ya(A, i, j)

    if all((i, j) .< size(Vx) .- 1)
        _dx_c = @dx(_di_center, i)
        _dy_v = @dy(_di_vertex, j)
        Base.@propagate_inbounds @inline d_xa(A, ϕ) = _d_xa(A, ϕ, _dx_c, i, j)
        Base.@propagate_inbounds @inline d_yi(A, ϕ) = _d_yi(A, ϕ, _dy_v, i, j)
        @inbounds if isvalid_vx(ϕ, i + 1, j)
            Rx[i, j] =
                R_Vx = @inbounds (
                -variational_pressure_gradient(P, ϕ, Val(1), _dx_c, i, j) + d_xa(τxx, ϕ.center) + d_yi(τxy, ϕ.vertex) -
                    _face_body_force(ρgx, ϕ.center, ϕ.Vx[i + 1, j], Val(1), i, j)
            )
            Vx[i + 1, j + 1] += R_Vx * ηdτ / (variational_face_mass(ϕ.Vx[i + 1, j]) * av_xa(ητ))
        else
            Rx[i, j] = zero(T)
            Vx[i + 1, j + 1] = zero(T)
        end
    end

    if all((i, j) .< size(Vy) .- 1)
        _dy_c = @dy(_di_center, j)
        _dx_v = @dx(_di_vertex, i)
        Base.@propagate_inbounds @inline d_ya(A, ϕ) = _d_ya(A, ϕ, _dy_c, i, j)
        Base.@propagate_inbounds @inline d_xi(A, ϕ) = _d_xi(A, ϕ, _dx_v, i, j)
        @inbounds if isvalid_vy(ϕ, i, j + 1)
            # Free-surface stabilization taken implicitly; see `compute_Vy!`.
            c_fs = -dt * fssa_normal_gradient(ρgy, ϕ, _dy_c, (i, j))
            R_Vy =
                @inbounds -variational_pressure_gradient(P, ϕ, Val(2), _dy_c, i, j) + d_ya(τyy, ϕ.center) + d_xi(τxy, ϕ.vertex) -
                _face_body_force(ρgy, ϕ.center, ϕ.Vy[i, j + 1], Val(2), i, j) +
                fssa_residual(dt, Vy, (Vx,), ρgy, ϕ, _di_center, (false, false), (i, j))
            face_mass = variational_face_mass(ϕ.Vy[i, j + 1])
            Ry[i, j] = R_Vy
            Vy[i + 1, j + 1] += ηdτ * R_Vy / (face_mass * av_ya(ητ) + ηdτ * c_fs)
        else
            Ry[i, j] = zero(T)
            Vy[i + 1, j + 1] = zero(T)
        end
    end
    return nothing
end

"""
    compute_V!(Vx, Vy, Vz, Rx, Ry, Rz, P, fx, fy, fz, τxx, τyy, τzz, τyz, τxz, τxy, ητ, ηdτ, ϕ, _di, dt)

Compute the 3D velocity field `V` from the pressure `P`, stress components `τ`, body forces `f`, and other parameters, with the rock ratio `ϕ`, the inverse grid spacing `_di` (`grid._di.center`), and time step `dt`; `dt = 0` disables the free-surface stabilization.
"""
@parallel_indices (i, j, k) function compute_V!(
        Vx::AbstractArray{T, 3},
        Vy,
        Vz,
        Rx,
        Ry,
        Rz,
        P,
        fx,
        fy,
        fz,
        τxx,
        τyy,
        τzz,
        τyz,
        τxz,
        τxy,
        ητ,
        ηdτ,
        ϕ::JustRelax.RockRatio,
        _di,
        dt,
    ) where {T}
    _dx, _dy, _dz = @dxi(_di, i, j, k)
    Base.@propagate_inbounds @inline d_xa(A, ϕ) = _d_xa(A, ϕ, _dx, i, j, k)
    Base.@propagate_inbounds @inline d_ya(A, ϕ) = _d_ya(A, ϕ, _dy, i, j, k)
    Base.@propagate_inbounds @inline d_za(A, ϕ) = _d_za(A, ϕ, _dz, i, j, k)
    Base.@propagate_inbounds @inline av_x(A) = _av_x(A, i, j, k)
    Base.@propagate_inbounds @inline av_y(A) = _av_y(A, i, j, k)
    Base.@propagate_inbounds @inline av_z(A) = _av_z(A, i, j, k)
    Base.@propagate_inbounds @inline av_x(A, ϕ) = _av_xa(A, ϕ, i, j, k)
    Base.@propagate_inbounds @inline av_y(A, ϕ) = _av_ya(A, ϕ, i, j, k)
    Base.@propagate_inbounds @inline av_z(A, ϕ) = _av_za(A, ϕ, i, j, k)
    # shear stress weighted by the rock fraction stored at the same edge
    Base.@propagate_inbounds @inline m(A, ϕ, I...) = A[I...] * ϕ[I...]

    @inbounds begin
        if all((i, j, k) .< size(Vx) .- 1)
            if isvalid_vx(ϕ, i + 1, j, k)
                Rx_ijk =
                    Rx[i, j, k] =
                    d_xa(τxx, ϕ.center) +
                    _dy * (m(τxy, ϕ.xy, i + 1, j + 1, k) - m(τxy, ϕ.xy, i + 1, j, k)) +
                    _dz * (m(τxz, ϕ.xz, i + 1, j, k + 1) - m(τxz, ϕ.xz, i + 1, j, k)) -
                    variational_pressure_gradient(P, ϕ, Val(1), _dx, i, j, k) - _face_body_force(fx, ϕ.center, ϕ.Vx[i + 1, j, k], Val(1), i, j, k)
                Vx[i + 1, j + 1, k + 1] +=
                    Rx_ijk * ηdτ / (variational_face_mass(ϕ.Vx[i + 1, j, k]) * av_x(ητ))
            else
                Rx[i, j, k] = zero(T)
                Vx[i + 1, j + 1, k + 1] = zero(T)
            end
        end
        if all((i, j, k) .< size(Vy) .- 1)
            if isvalid_vy(ϕ, i, j + 1, k)
                Ry_ijk =
                    Ry[i, j, k] =
                    _dx * (m(τxy, ϕ.xy, i + 1, j + 1, k) - m(τxy, ϕ.xy, i, j + 1, k)) +
                    d_ya(τyy, ϕ.center) +
                    _dz * (m(τyz, ϕ.yz, i, j + 1, k + 1) - m(τyz, ϕ.yz, i, j + 1, k)) -
                    variational_pressure_gradient(P, ϕ, Val(2), _dy, i, j, k) - _face_body_force(fy, ϕ.center, ϕ.Vy[i, j + 1, k], Val(2), i, j, k)
                Vy[i + 1, j + 1, k + 1] +=
                    Ry_ijk * ηdτ / (variational_face_mass(ϕ.Vy[i, j + 1, k]) * av_y(ητ))
            else
                Ry[i, j, k] = zero(T)
                Vy[i + 1, j + 1, k + 1] = zero(T)
            end
        end
        if all((i, j, k) .< size(Vz) .- 1)
            if isvalid_vz(ϕ, i, j, k + 1)
                R_Vz =
                    _dx * (m(τxz, ϕ.xz, i + 1, j, k + 1) - m(τxz, ϕ.xz, i, j, k + 1)) +
                    _dy * (m(τyz, ϕ.yz, i, j + 1, k + 1) - m(τyz, ϕ.yz, i, j, k + 1)) +
                    d_za(τzz, ϕ.center) - variational_pressure_gradient(P, ϕ, Val(3), _dz, i, j, k) - _face_body_force(fz, ϕ.center, ϕ.Vz[i, j, k + 1], Val(3), i, j, k)
                # Free-surface stabilization, taken implicitly (see the 2D kernel); `dt = 0`
                # switches it off.
                c_fs = -dt * fssa_normal_gradient(fz, ϕ, _dz, (i, j, k))
                denominator = variational_face_mass(ϕ.Vz[i, j, k + 1]) * av_z(ητ) + ηdτ * c_fs
                Rz[i, j, k] = R_Vz + fssa_residual(dt, Vz, (Vx, Vy), fz, ϕ, _di, (false, false, false), (i, j, k))
                Vz[i + 1, j + 1, k + 1] += ηdτ * Rz[i, j, k] / denominator
            else
                Rz[i, j, k] = zero(T)
                Vz[i + 1, j + 1, k + 1] = zero(T)
            end
        end
    end

    return nothing
end


@parallel_indices (i, j) function compute_U!(
        Ux::AbstractArray{T, 2},
        Uy,
        Vy,
        Rx,
        Ry,
        P,
        τxx,
        τyy,
        τxy,
        ηdτ,
        ρgx,
        ρgy,
        ητ,
        lτ,
        Vpdτ,
        dt,
        ϕ::JustRelax.RockRatio,
        _dx,
        _dy,
    ) where {T}
    Base.@propagate_inbounds @inline d_xi(A, ϕ) = _d_xi(A, ϕ, _dx, i, j)
    Base.@propagate_inbounds @inline d_xa(A, ϕ) = _d_xa(A, ϕ, _dx, i, j)
    Base.@propagate_inbounds @inline d_yi(A, ϕ) = _d_yi(A, ϕ, _dy, i, j)
    Base.@propagate_inbounds @inline d_ya(A, ϕ) = _d_ya(A, ϕ, _dy, i, j)
    Base.@propagate_inbounds @inline av_xa(A, ϕ) = _av_xa(A, ϕ, i, j)
    Base.@propagate_inbounds @inline av_ya(A, ϕ) = _av_ya(A, ϕ, i, j)
    Base.@propagate_inbounds @inline av_xa(A) = _av_xa(A, i, j)
    Base.@propagate_inbounds @inline av_ya(A) = _av_ya(A, i, j)
    Base.@propagate_inbounds @inline harm_xa(A) = _av_xa(A, i, j)
    Base.@propagate_inbounds @inline harm_ya(A) = _av_ya(A, i, j)

    if all((i, j) .< size(Ux) .- 1)
        if isvalid_vx(ϕ, i + 1, j)
            Rx[i, j] =
                R_Ux = (
                -d_xa(P, ϕ.center) + d_xa(τxx, ϕ.center) + d_yi(τxy, ϕ.vertex) -
                    av_xa(ρgx, ϕ.center)
            )
            Ux[i + 1, j + 1] += R_Ux * ηdτ * dt / (av_xa(ητ))
        else
            Rx[i, j] = zero(T)
            Ux[i + 1, j + 1] = zero(T)
        end
    end

    if all((i, j) .< size(Uy) .- 1)
        if isvalid_vy(ϕ, i, j + 1)
            Ry[i, j] =
                R_Uy =
                -d_ya(P, ϕ.center) + d_ya(τyy, ϕ.center) + d_xi(τxy, ϕ.vertex) -
                av_ya(ρgy, ϕ.center)
            Uy[i + 1, j + 1] += R_Uy * ηdτ * dt / (av_ya(ητ))
        else
            Ry[i, j] = zero(T)
            Uy[i + 1, j + 1] = zero(T)
        end
    end

    return nothing
end


@parallel_indices (i, j) function compute_U!(
        Ux::AbstractArray{T, 2},
        Uy,
        Vy,
        Rx,
        Ry,
        P,
        τxx,
        τyy,
        τxy,
        ηdτ,
        ρgx,
        ρgy,
        ητ,
        lτ,
        Vpdτ,
        ϕ::JustRelax.RockRatio,
        _dx,
        _dy,
        dt,
        free_surface
    ) where {T}
    Base.@propagate_inbounds @inline d_xi(A, ϕ) = _d_xi(A, ϕ, _dx, i, j)
    Base.@propagate_inbounds @inline d_xa(A, ϕ) = _d_xa(A, ϕ, _dx, i, j)
    Base.@propagate_inbounds @inline d_yi(A, ϕ) = _d_yi(A, ϕ, _dy, i, j)
    Base.@propagate_inbounds @inline d_ya(A, ϕ) = _d_ya(A, ϕ, _dy, i, j)
    Base.@propagate_inbounds @inline av_xa(A, ϕ) = _av_xa(A, ϕ, i, j)
    Base.@propagate_inbounds @inline av_ya(A, ϕ) = _av_ya(A, ϕ, i, j)
    Base.@propagate_inbounds @inline av_xa(A) = _av_xa(A, i, j)
    Base.@propagate_inbounds @inline av_ya(A) = _av_ya(A, i, j)
    Base.@propagate_inbounds @inline harm_xa(A) = _av_xa(A, i, j)
    Base.@propagate_inbounds @inline harm_ya(A) = _av_ya(A, i, j)

    if all((i, j) .< size(Ux) .- 1)
        @inbounds if isvalid_vx(ϕ, i + 1, j)
            Rx[i, j] =
                R_Ux = @inbounds (
                -d_xa(P, ϕ.center) + d_xa(τxx, ϕ.center) + d_yi(τxy, ϕ.vertex) -
                    av_xa(ρgx, ϕ.center)
            )
            Ux[i + 1, j + 1] += R_Ux * ηdτ * dt / (av_xa(ητ))

        else
            Rx[i, j] = zero(T)
            Ux[i + 1, j + 1] = zero(T)
        end
    end

    if all((i, j) .< size(Uy) .- 1)
        @inbounds if isvalid_vy(ϕ, i, j + 1)
            θ = 1.0
            # Vertical velocity
            Vyᵢⱼ = Vy[i + 1, j + 1]
            # Get necessary buoyancy forces
            j_N = min(j + 1, size(ρgy, 2))
            ρg_S = ρgy[i, j] * ϕ.center[i, j]
            ρg_N = ρgy[i, j_N] * ϕ.center[i, j_N]
            # Spatial derivatives
            ∂ρg∂y = (ρg_N - ρg_S) * _dy
            # correction term
            ρg_correction = (Vyᵢⱼ * ∂ρg∂y) * θ * dt * free_surface
            Ry[i, j] =
                R_Uy =
                @inbounds -d_ya(P, ϕ.center) + d_ya(τyy, ϕ.center) + d_xi(τxy, ϕ.vertex) -
                av_ya(ρgy, ϕ.center) + ρg_correction
            Uy[i + 1, j + 1] += R_Uy * ηdτ * dt / (av_ya(ητ))

        else
            Ry[i, j] = zero(T)
            Uy[i + 1, j + 1] = zero(T)
        end
    end
    return nothing
end
