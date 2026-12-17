## DIVERGENCE

@parallel_indices (I...) function compute_∇V!(∇V::AbstractArray, V::NTuple, _di::NTuple)
    @inbounds ∇V[I...] = div(V..., @dxi(_di, I...)..., I...)
    return nothing
end

## DEVIATORIC STRAIN RATE TENSOR

@parallel_indices (i, j) function compute_strain_rate!(
        εxx::AbstractArray{T, 2}, εyy, εxy, ∇V, Vx, Vy, _di_vertex, _di_vx, _di_vy
    ) where {T}


    Base.@propagate_inbounds @inline d_xi(A, _dx) = _d_xi(A, _dx, i, j)
    Base.@propagate_inbounds @inline d_yi(A, _dy) = _d_yi(A, _dy, i, j)

    @inbounds begin
        # normal components are all located @ cell centers
        if all((i, j) .≤ size(εxx))

            _dx, _dy = @dxi(_di_vertex, i, j)

            ∇Vij = ∇V[i, j] * inv(3)
            # Compute ε_xx
            εxx[i, j] = d_xi(Vx, _dx) - ∇Vij
            # Compute ε_yy
            εyy[i, j] = d_yi(Vy, _dy) - ∇Vij
        end

        # Compute ε_xy
        if all((i, j) .≤ size(εxy))
            _dy_vx = @dy(_di_vx, j)
            _dx_vy = @dx(_di_vy, i)
            εxy[i, j] =
                0.5 * (
                _dy_vx * (Vx[i, j + 1] - Vx[i, j]) +
                    _dx_vy * (Vy[i + 1, j] - Vy[i, j])
            )
        end
    end

    return nothing
end

@parallel_indices (i, j) function compute_strain_rate_from_increment!(
        εxx::AbstractArray{T, 2}, εyy, εxy, Δεxx, Δεyy, Δεxy, _dt
    ) where {T}

    if all((i, j) .≤ size(εxx))
        εxx[i, j] = Δεxx[i, j] * _dt
        εyy[i, j] = Δεyy[i, j] * _dt
    end
    εxy[i, j] = Δεxy[i, j] * _dt

    return nothing
end

@parallel_indices (i, j, k) function compute_strain_rate!(
        ∇V::AbstractArray{T, 3}, εxx, εyy, εzz, εyz, εxz, εxy, Vx, Vy, Vz, _di
    ) where {T}
    @inbounds begin
        # normal components are all located @ cell centers
        if all((i, j, k) .≤ size(εxx))
            _dx, _dy, _dz = @dxi(_di, i, j, k)
            ∇Vijk = ∇V[i, j, k] * inv(3)
            # Compute ε_xx
            εxx[i, j, k] = _d_xi(Vx, _dx, i, j, k) - ∇Vijk
            # Compute ε_yy
            εyy[i, j, k] = _d_yi(Vy, _dy, i, j, k) - ∇Vijk
            # Compute ε_zz
            εzz[i, j, k] = _d_zi(Vz, _dz, i, j, k) - ∇Vijk
        end
        # Compute ε_yz
        if all((i, j, k) .≤ size(εyz))
            _dy = @dy(_di, j)
            _dz = @dz(_di, k)
            εyz[i, j, k] =
                0.5 * (
                _dz * (Vy[i + 1, j, k + 1] - Vy[i + 1, j, k]) +
                    _dy * (Vz[i + 1, j + 1, k] - Vz[i + 1, j, k])
            )
        end
        # Compute ε_xz
        if all((i, j, k) .≤ size(εxz))
            _dx = @dx(_di, i)
            _dz = @dz(_di, k)
            εxz[i, j, k] =
                0.5 * (
                _dz * (Vx[i, j + 1, k + 1] - Vx[i, j + 1, k]) +
                    _dx * (Vz[i + 1, j + 1, k] - Vz[i, j + 1, k])
            )
        end
        # Compute ε_xy
        if all((i, j, k) .≤ size(εxy))
            _dx = @dx(_di, i)
            _dy = @dy(_di, j)
            εxy[i, j, k] =
                0.5 * (
                _dy * (Vx[i, j + 1, k + 1] - Vx[i, j, k + 1]) +
                    _dx * (Vy[i + 1, j, k + 1] - Vy[i, j, k + 1])
            )
        end
    end
    return nothing
end

## VELOCITY

# Free-surface stabilization (Kaus et al., 2010): the normal momentum row gains θΔt (Vn min(∂n(ρg), 0) + Vh·∇h(ρg)); `dt` below is θΔt. Only the
# stabilizing sign of ∂n(ρg) enters, so the diagonal contribution -θΔt min(∂n(ρg), 0) is ≥ 0.
@inline function fssa_gradient(ρg_S, ρg_N, _dn)
    ∂ρg∂n = (ρg_N - ρg_S) * _dn
    return min(∂ρg∂n, zero(∂ρg∂n))
end
@inline free_surface_diagonal(ρg_S, ρg_N, _dy, dt) = -dt * fssa_gradient(ρg_S, ρg_N, _dy)

Base.@propagate_inbounds @inline _fssa_ρg(ρg, ::Nothing, I::Vararg{Integer, N}) where {N} = ρg[I...]
Base.@propagate_inbounds @inline _fssa_ρg(ρg, ϕ::JustRelax.RockRatio, I::Vararg{Integer, N}) where {N} =
    ρg[I...] * ϕ.center[I...]

# Clipped ∂n(ρg) across the normal face above cell `I`. With a `RockRatio`, a next face up that is
# not a degree of freedom passes its share of the gradient to this one, so a column carries the
# whole density jump of the surface however full the surface cell is.
Base.@propagate_inbounds @inline function fssa_normal_gradient(ρg, ϕ, _dn, I::NTuple{N, Integer}) where {N}
    k = _fssa_above(ϕ, wrap_next(I[N], size(ρg, N)), size(ρg, N), I)
    ρg_N = _fssa_ρg(ρg, ϕ, ntuple(m -> m == N ? k : I[m], Val(N))...)
    return fssa_gradient(_fssa_ρg(ρg, ϕ, I...), ρg_N, _dn)
end
@inline _fssa_above(::Nothing, k, n, I) = k
Base.@propagate_inbounds @inline function _fssa_above(ϕ::JustRelax.RockRatio, k, n, I::NTuple{N, Integer}) where {N}
    face = _fssa_normal_face(ϕ, Val(N))
    return ifelse((k < n) & iszero(face[ntuple(m -> m == N ? k + 1 : I[m], Val(N))...]), k + 1, k)
end
@inline _fssa_normal_face(ϕ, ::Val{2}) = ϕ.Vy
@inline _fssa_normal_face(ϕ, ::Val{3}) = ϕ.Vz

# ∂ρg/∂xᵈ across the d-face `I[d]`, between cells `I[d] - 1` and `I[d]`; `_d` maps the center spacing
# behind cell `I[d] - 1` to its inverse (`identity` for `_di.center`, `inv` for `di.center`). The
# wall faces span the seam between the last and first cells when d is periodic and carry no
# gradient otherwise.
Base.@propagate_inbounds @inline function _fssa_face_gradient(ρg, ϕ, di_center, _d::F, periodic::Bool, d, I::NTuple{N, Integer}) where {F, N}
    n = size(ρg, d)
    f = I[d]
    IW = ntuple(m -> m == d ? ifelse(f == 1, n, f - 1) : I[m], Val(N))
    IE = ntuple(m -> m == d ? ifelse(f > n, 1, f) : I[m], Val(N))
    ∂ρg = (_fssa_ρg(ρg, ϕ, IE...) - _fssa_ρg(ρg, ϕ, IW...)) * _d(@dxi(di_center, IW...)[d])
    return ifelse(periodic | (1 < f ≤ n), ∂ρg, zero(∂ρg))
end

# ¼ Σ_{d < N} Σ_{f ∈ (I[d], I[d] + 1)} Σ_{r ∈ (I[N], I[N] + 1)} g(d, J, ∂ρg/∂xᵈ) around the normal face
# above cell `I`, with `J` the index of the d-velocity at face f in cell row r.
Base.@propagate_inbounds @inline function _fssa_horizontal(g::G, ρg, ϕ, di_center, _d::F, periodic, I::NTuple{N, Integer}) where {G, F, N}
    r1, r2 = I[N], wrap_next(I[N], size(ρg, N))
    # unrolled: a loop here makes Enzyme's GPU reverse cache it on the device heap (~1000× slower)
    terms = ntuple(Val(N - 1)) do d
        @inline
        f1, f2, p = I[d], I[d] + 1, periodic[d]
        _fssa_face_term(g, ρg, ϕ, di_center, _d, p, d, f1, r1, I) +
            _fssa_face_term(g, ρg, ϕ, di_center, _d, p, d, f1, r2, I) +
            _fssa_face_term(g, ρg, ϕ, di_center, _d, p, d, f2, r1, I) +
            _fssa_face_term(g, ρg, ϕ, di_center, _d, p, d, f2, r2, I)
    end
    return sum(terms) / 4
end

# g(d, J, ∂ρg/∂xᵈ) at the d-face `f` in cell row `r`, `J` the index of its d-velocity.
Base.@propagate_inbounds @inline function _fssa_face_term(g::G, ρg, ϕ, di_center, _d::F, periodic::Bool, d, f, r, I::NTuple{N, Integer}) where {G, F, N}
    Ic = ntuple(m -> m == d ? f : m == N ? r : I[m], Val(N))
    ∂ρg = _fssa_face_gradient(ρg, ϕ, di_center, _d, periodic, d, Ic)
    return g(d, ntuple(m -> Ic[m] + (m != d), Val(N)), ∂ρg)
end

"""
    fssa_residual(dt, Vn, Vh, ρg, ϕ, _di_center, periodic, I)

Free-surface stabilization term `dt (Vn min(∂n(ρg), 0) + Vh·∇h(ρg))` of the normal momentum row
`I` (the normal face above cell `I`), with `dt = θΔt`, `Vh` the tuple of horizontal velocities,
and `ρg` masked by `ϕ.center` unless `ϕ` is `nothing`. `Vh·∇h(ρg)` averages the products at the
four horizontal faces of each direction next to the normal face; `periodic[d]` marks the
periodic horizontal directions. Zero when `dt` is.
"""
Base.@propagate_inbounds @inline function fssa_residual(dt, Vn, Vh, ρg, ϕ, _di_center, periodic, I::NTuple{N, Integer}) where {N}
    iszero(dt) && return zero(eltype(ρg))
    ∂ρg∂n = fssa_normal_gradient(ρg, ϕ, @dxi(_di_center, I...)[N], I)
    advection = _fssa_horizontal((d, J, ∂ρg) -> Vh[d][J...] * ∂ρg, ρg, ϕ, _di_center, identity, periodic, I)
    return dt * (Vn[(I .+ 1)...] * ∂ρg∂n + advection)
end

# Gershgorin row-sum increment of the horizontal couplings in `fssa_residual`; `di_center` holds
# spacings, not their inverses.
Base.@propagate_inbounds @inline fssa_row_sum(dt, ρg, ϕ, di_center, periodic, I) =
    abs(dt) * _fssa_horizontal((d, J, ∂ρg) -> abs(∂ρg), ρg, ϕ, di_center, inv, periodic, I)

@inline function free_surface_pseudotime(ηdτ, ητ, c_fs)
    denominator = ητ + ηdτ * c_fs
    return ifelse(denominator > zero(denominator), ηdτ / denominator, oftype(denominator, NaN))
end

@parallel_indices (i, j) function compute_V!(
        Vx::AbstractArray{T, 2}, Vy, P, τxx, τyy, τxy, ηdτ, ρgx, ρgy, ητ, _di_center, _di_vertex
    ) where {T}
    Base.@propagate_inbounds @inline av_xa(A) = _av_xa(A, i, j)
    Base.@propagate_inbounds @inline av_ya(A) = _av_ya(A, i, j)

    if all((i, j) .< size(Vx) .- 1)
        _dx_c = @dx(_di_center, i)
        _dy_v = @dy(_di_vertex, j)
        Base.@propagate_inbounds @inline d_xa(A) = _d_xa(A, _dx_c, i, j)
        Base.@propagate_inbounds @inline d_yi(A) = _d_yi(A, _dy_v, i, j)
        @inbounds Vx[i + 1, j + 1] +=
            (-d_xa(P) + d_xa(τxx) + d_yi(τxy) - av_xa(ρgx)) * ηdτ / av_xa(ητ)
    end
    if all((i, j) .< size(Vy) .- 1)
        _dy_c = @dy(_di_center, j)
        _dx_v = @dx(_di_vertex, i)
        Base.@propagate_inbounds @inline d_ya(A) = _d_ya(A, _dy_c, i, j)
        Base.@propagate_inbounds @inline d_xi(A) = _d_xi(A, _dx_v, i, j)
        @inbounds Vy[i + 1, j + 1] +=
            (-d_ya(P) + d_ya(τyy) + d_xi(τxy) - av_ya(ρgy)) * ηdτ / av_ya(ητ)
    end
    return nothing
end

# with free surface stabilization
@parallel_indices (i, j) function compute_V!(
        Vx::AbstractArray{T, 2}, Vy, P, τxx, τyy, τxy, ηdτ, ρgx, ρgy, ητ, _di_center, _di_vertex, dt
    ) where {T}

    Base.@propagate_inbounds @inline d_xi(A, __dx) = _d_xi(A, __dx, i, j)
    Base.@propagate_inbounds @inline d_yi(A, __dy) = _d_yi(A, __dy, i, j)
    Base.@propagate_inbounds @inline d_xa(A, __dx) = _d_xa(A, __dx, i, j)
    Base.@propagate_inbounds @inline d_ya(A, __dy) = _d_ya(A, __dy, i, j)
    Base.@propagate_inbounds @inline av_xa(A) = _av_xa(A, i, j)
    Base.@propagate_inbounds @inline av_ya(A) = _av_ya(A, i, j)

    nx, ny = size(ρgy)

    if all((i, j) .< size(Vx) .- 1)
        _dx = @dx(_di_center, i)
        _dy = @dy(_di_vertex, j)

        @inbounds Vx[i + 1, j + 1] +=
            (-d_xa(P, _dx) + d_xa(τxx, _dx) + d_yi(τxy, _dy) - av_xa(ρgx)) * ηdτ / av_xa(ητ)
    end

    @inbounds if all((i, j) .< size(Vy) .- 1)
        _dx = @dx(_di_vertex, i)
        _dy = @dy(_di_center, j)

        j_N = min(j + 1, ny)
        c_fs = free_surface_diagonal(ρgy[i, j], ρgy[i, j_N], _dy, dt)
        ρg_correction = fssa_residual(dt, Vy, (Vx,), ρgy, nothing, _di_center, (false, false), (i, j))

        Vy[i + 1, j + 1] +=
            (-d_ya(P, _dy) + d_ya(τyy, _dy) + d_xi(τxy, _dx) - av_ya(ρgy) + ρg_correction) *
            free_surface_pseudotime(ηdτ, av_ya(ητ), c_fs)
    end

    return nothing
end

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
        _di,
    ) where {T}
    _dx, _dy, _dz = @dxi(_di, i, j, k)
    Base.@propagate_inbounds @inline av_x(A) = _av_x(A, i, j, k)
    Base.@propagate_inbounds @inline av_y(A) = _av_y(A, i, j, k)
    Base.@propagate_inbounds @inline av_z(A) = _av_z(A, i, j, k)
    Base.@propagate_inbounds @inline d_xa(A) = _d_xa(A, _dx, i, j, k)
    Base.@propagate_inbounds @inline d_ya(A) = _d_ya(A, _dy, i, j, k)
    Base.@propagate_inbounds @inline d_za(A) = _d_za(A, _dz, i, j, k)

    @inbounds begin
        if all((i, j, k) .≤ size(Rx))
            Rx_ijk =
                Rx[i, j, k] =
                d_xa(τxx) +
                _dy * (τxy[i + 1, j + 1, k] - τxy[i + 1, j, k]) +
                _dz * (τxz[i + 1, j, k + 1] - τxz[i + 1, j, k]) - d_xa(P) - av_x(fx)
            Vx[i + 1, j + 1, k + 1] += Rx_ijk * ηdτ / av_x(ητ)
        end
        if all((i, j, k) .≤ size(Ry))
            Ry_ijk =
                Ry[i, j, k] =
                _dx * (τxy[i + 1, j + 1, k] - τxy[i, j + 1, k]) +
                _dy * (τyy[i, j + 1, k] - τyy[i, j, k]) +
                _dz * (τyz[i, j + 1, k + 1] - τyz[i, j + 1, k]) - d_ya(P) - av_y(fy)
            Vy[i + 1, j + 1, k + 1] += Ry_ijk * ηdτ / av_y(ητ)
        end
        if all((i, j, k) .≤ size(Rz))
            Rz_ijk =
                Rz[i, j, k] =
                _dx * (τxz[i + 1, j, k + 1] - τxz[i, j, k + 1]) +
                _dy * (τyz[i, j + 1, k + 1] - τyz[i, j, k + 1]) +
                d_za(τzz) - d_za(P) - av_z(fz)
            Vz[i + 1, j + 1, k + 1] += Rz_ijk * ηdτ / av_z(ητ)
        end
    end

    return nothing
end

## RESIDUALS

@parallel_indices (i, j) function compute_Res!(
        Rx::AbstractArray{T, 2}, Ry, P, τxx, τyy, τxy, ρgx, ρgy, _di_center, _di_vertex
    ) where {T}
    Base.@propagate_inbounds @inline av_xa(A) = _av_xa(A, i, j)
    Base.@propagate_inbounds @inline av_ya(A) = _av_ya(A, i, j)

    @inbounds begin
        if all((i, j) .≤ size(Rx))
            _dx_c = @dx(_di_center, i)
            _dy_v = @dy(_di_vertex, j)
            Base.@propagate_inbounds @inline d_xa(A) = _d_xa(A, _dx_c, i, j)
            Base.@propagate_inbounds @inline d_yi(A) = _d_yi(A, _dy_v, i, j)
            Rx[i, j] = d_xa(τxx) + d_yi(τxy) - d_xa(P) - av_xa(ρgx)
        end
        if all((i, j) .≤ size(Ry))
            _dy_c = @dy(_di_center, j)
            _dx_v = @dx(_di_vertex, i)
            Base.@propagate_inbounds @inline d_ya(A) = _d_ya(A, _dy_c, i, j)
            Base.@propagate_inbounds @inline d_xi(A) = _d_xi(A, _dx_v, i, j)
            Ry[i, j] = d_ya(τyy) + d_xi(τxy) - d_ya(P) - av_ya(ρgy)
        end
    end
    return nothing
end

@parallel_indices (i, j) function compute_Res!(
        Rx::AbstractArray{T, 2}, Ry, Vx, Vy, P, τxx, τyy, τxy, ρgx, ρgy, _di_center, _di_vertex, dt
    ) where {T}
    Base.@propagate_inbounds @inline av_xa(A) = _av_xa(A, i, j)
    Base.@propagate_inbounds @inline av_ya(A) = _av_ya(A, i, j)

    if all((i, j) .≤ size(Rx))
        _dx_c = @dx(_di_center, i)
        _dy_v = @dy(_di_vertex, j)
        Base.@propagate_inbounds @inline d_xa(A) = _d_xa(A, _dx_c, i, j)
        Base.@propagate_inbounds @inline d_yi(A) = _d_yi(A, _dy_v, i, j)
        @inbounds Rx[i, j] = d_xa(τxx) + d_yi(τxy) - d_xa(P) - av_xa(ρgx)
    end

    @inbounds if all((i, j) .≤ size(Ry))
        _dy_c = @dy(_di_center, j)
        _dx_v = @dx(_di_vertex, i)
        Base.@propagate_inbounds @inline d_ya(A) = _d_ya(A, _dy_c, i, j)
        Base.@propagate_inbounds @inline d_xi(A) = _d_xi(A, _dx_v, i, j)
        ρg_correction = fssa_residual(dt, Vy, (Vx,), ρgy, nothing, _di_center, (false, false), (i, j))
        Ry[i, j] = d_ya(τyy) + d_xi(τxy) - d_ya(P) - av_ya(ρgy) + ρg_correction
    end

    return nothing
end
