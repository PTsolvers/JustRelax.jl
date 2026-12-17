function Gershgorin_Stokes2D_SchurComplement!(Dx, Dy, λmaxVx, λmaxVy, η, ηv, γ_eff, phase_ratios, rheology, di, dt)
    ni = size(η)
    @parallel (@idx ni) _Gershgorin_Stokes2D_SchurComplement!(
        Dx,
        Dy,
        λmaxVx,
        λmaxVy,
        η,
        ηv,
        γ_eff,
        di.center,
        di.vertex,
        di.velocity,
        phase_ratios.vertex,
        phase_ratios.center,
        rheology,
        dt,
    )
    return nothing
end

"""
    apply_free_surface_diagonal!(Dn, λmaxVn, ρgn, di_center, dt[, periodic])

Add the free-surface diagonal `-dt * min(∂n(ρg), 0)` to the normal DYREL preconditioner, and
it plus the absolute horizontal couplings of `fssa_residual` to its Gershgorin row bound, with
`dt = θΔt`. The normal direction is y in 2D and z in 3D; `periodic` flags the periodic
directions. Passing `dt = 0` is a no-op.
"""
function apply_free_surface_diagonal!(Dy::AbstractArray{<:Any, 2}, λmaxVy, ρgy, di_center, dt, periodic = (false, false))
    ni = size(Dy)
    @parallel (@idx ni) _apply_free_surface_diagonal_2D!(Dy, λmaxVy, ρgy, di_center, dt, periodic)
    exchange_seam_bounds!(Dy, λmaxVy)
    return nothing
end

@parallel_indices (i, j) function _apply_free_surface_diagonal_2D!(Dy, λmaxVy, ρgy, di_center, dt, periodic)
    @inbounds if i ≤ size(Dy, 1) && j ≤ size(Dy, 2)
        _dy = inv(@dy(di_center, j))
        j_N = min(j + 1, size(ρgy, 2))
        c_fs = free_surface_diagonal(ρgy[i, j], ρgy[i, j_N], _dy, dt)
        D_old = Dy[i, j]
        row_sum = λmaxVy[i, j] * D_old + c_fs + fssa_row_sum(dt, ρgy, nothing, di_center, periodic, (i, j))
        D_new = D_old + c_fs
        Dy[i, j] = D_new
        λmaxVy[i, j] = row_sum / D_new
    end
    return nothing
end

function apply_free_surface_diagonal!(Dz::AbstractArray{<:Any, 3}, λmaxVz, ρgz, di_center, dt, periodic = (false, false, false))
    ni = size(Dz)
    @parallel (@idx ni) _apply_free_surface_diagonal_3D!(Dz, λmaxVz, ρgz, di_center, dt, periodic)
    exchange_seam_bounds!(Dz, λmaxVz)
    return nothing
end

@parallel_indices (i, j, k) function _apply_free_surface_diagonal_3D!(Dz, λmaxVz, ρgz, di_center, dt, periodic)
    @inbounds if i ≤ size(Dz, 1) && j ≤ size(Dz, 2) && k ≤ size(Dz, 3)
        _dz = inv(@dz(di_center, k))
        k_T = min(k + 1, size(ρgz, 3))
        c_fs = free_surface_diagonal(ρgz[i, j, k], ρgz[i, j, k_T], _dz, dt)
        D_old = Dz[i, j, k]
        row_sum = λmaxVz[i, j, k] * D_old + c_fs + fssa_row_sum(dt, ρgz, nothing, di_center, periodic, (i, j, k))
        D_new = D_old + c_fs
        Dz[i, j, k] = D_new
        λmaxVz[i, j, k] = row_sum / D_new
    end
    return nothing
end

@parallel_indices (i, j) function _Gershgorin_Stokes2D_SchurComplement!(
        Dx, Dy, λmaxVx, λmaxVy, η, ηv, γ_eff, di_center, di_vertex, di_velocity,
        phase_vertex, phase_center, rheology, dt
    )

    phase = phase_vertex[i + 1, j + 1]
    GN = fn_ratio(get_shear_modulus, rheology, phase)
    phase = phase_vertex[i + 1, j]
    GS = fn_ratio(get_shear_modulus, rheology, phase)
    phase = phase_center[i, j]
    GW = fn_ratio(get_shear_modulus, rheology, phase)

    # viscosity coefficients at surrounding points
    ηN = ηv[i + 1, j + 1]
    ηS = ηv[i + 1, j]
    ηW = η[i, j]
    # # bulk viscosity coefficients at surrounding points
    γW = γ_eff[i, j]

    if i ≤ size(Dx, 1) && j ≤ size(Dx, 2)

        # Hoist common parameters
        dx = @dx(di_center, i)
        dy = @dy(di_vertex, j)
        _dx = inv(dx)
        _dy = inv(dy)
        _dxdy = _dx * _dy
        c43 = 4 / 3
        c23 = 2 / 3

        # `Dx` reaches `i = size(η, 1)` only when the x-direction is periodic; that row belongs to
        # the seam face, whose eastern cell is the first one. The vertex reads above are already
        # right there -- `ηv[size(η, 1) + 1, :]` is the seam vertex.
        iE = wrap_next(i, size(η, 1))
        phase = phase_center[iE, j]
        GE = fn_ratio(get_shear_modulus, rheology, phase)
        ηE = η[iE, j]
        γE = γ_eff[iE, j]
        # effective viscoelastic viscosity
        # Equivalent to `inv(inv(η) + inv(G * dt))`, while preserving the
        # `G == Inf` limit (`ηve == η`) without producing `Inf / Inf`.
        ηN = ηN / @muladd(1 + ηN * inv(GN * dt))
        ηS = ηS / @muladd(1 + ηS * inv(GS * dt))
        ηW = ηW / @muladd(1 + ηW * inv(GW * dt))
        ηE = ηE / @muladd(1 + ηE * inv(GE * dt))

        cN = ηN * _dy * inv(@dy(di_velocity[1], j + 1))
        cS = ηS * _dy * inv(@dy(di_velocity[1], j))
        cE = (γE + c43 * ηE) * _dx * inv(@dx(di_vertex, iE))
        cW = (γW + c43 * ηW) * _dx * inv(@dx(di_vertex, i))
        Dx_ij = Dx[i, j] = cN + cS + cE + cW

        # compute Gershgorin entries
        Cxx = abs(cN) + abs(cS) + abs(cE) + abs(cW) + abs(Dx_ij)

        Cxy = @muladd abs((γE - c23 * ηE + ηN) * _dxdy) +
            abs((γE - c23 * ηE + ηS) * _dxdy) +
            abs((γW + ηN - c23 * ηW) * _dxdy) +
            abs((γW + ηS - c23 * ηW) * _dxdy)

        # maximum eigenvalue estimate
        λmaxVx[i, j] = inv(Dx_ij) * (Cxx + Cxy)
    end

    # viscosity coefficients at surrounding points
    GS = GW # reuse cached value
    phase = phase_vertex[i, j + 1]
    GW = fn_ratio(get_shear_modulus, rheology, phase)
    GE = GN # reuse cached value

    # viscosity coefficients at surrounding points
    ηS = η[i, j]
    ηW = ηv[i, j + 1]
    ηE = ηv[i + 1, j + 1]
    # # bulk viscosity coefficients at surrounding points
    γS = γW # reuse cached value

    if i ≤ size(Dy, 1) && j ≤ size(Dy, 2)
        # Hoist common parameters
        dx = @dx(di_vertex, i)
        dy = @dy(di_center, j)
        _dx = inv(dx)
        _dy = inv(dy)
        _dxdy = _dx * _dy
        c43 = 4 / 3
        c23 = 2 / 3

        # Counterpart of `iE` in the x-block: the northern cell of the y seam face is the first.
        jN = wrap_next(j, size(η, 2))
        phase = phase_center[i, jN]
        GN = fn_ratio(get_shear_modulus, rheology, phase)

        ηN = η[i, jN]
        γN = γ_eff[i, jN]
        # effective viscoelastic viscosity
        ηN = ηN / @muladd(1 + ηN * inv(GN * dt))
        ηS = ηS / @muladd(1 + ηS * inv(GS * dt))
        ηW = ηW / @muladd(1 + ηW * inv(GW * dt))
        ηE = ηE / @muladd(1 + ηE * inv(GE * dt))

        cE = ηE * _dx * inv(@dx(di_velocity[2], i + 1))
        cW = ηW * _dx * inv(@dx(di_velocity[2], i))
        cN = (γN + c43 * ηN) * _dy * inv(@dy(di_vertex, jN))
        cS = (γS + c43 * ηS) * _dy * inv(@dy(di_vertex, j))
        Dy_ij = Dy[i, j] = cE + cW + cN + cS

        # compute Gershgorin entries
        Cyy = abs(cE) + abs(cW) + abs(cN) + abs(cS) + abs(Dy_ij)

        Cyx = @muladd abs((γN + ηE - c23 * ηN) * _dxdy) +
            abs((γN - c23 * ηN + ηW) * _dxdy) +
            abs((γS + ηE - c23 * ηS) * _dxdy) +
            abs((γS - c23 * ηS + ηW) * _dxdy)

        # maximum eigenvalue estimate
        λmaxVy[i, j] = inv(Dy_ij) * (Cyx + Cyy)
    end

    return nothing
end

function Gershgorin_Stokes3D_SchurComplement!(Dx, Dy, Dz, λmaxVx, λmaxVy, λmaxVz, η, ηv, γ_eff, phase_ratios, rheology, di, dt)
    ni = size(η)
    @parallel (@idx ni) _Gershgorin_Stokes3D_SchurComplement!(
        Dx,
        Dy,
        Dz,
        λmaxVx,
        λmaxVy,
        λmaxVz,
        η,
        γ_eff,
        di.center,
        di.vertex,
        di.velocity,
        phase_ratios.center,
        phase_ratios.yz,
        phase_ratios.xz,
        phase_ratios.xy,
        rheology,
        dt,
        nothing, 0, nothing, dt,
    )
    exchange_seam_bounds!(Dx, Dy, Dz, λmaxVx, λmaxVy, λmaxVz)
    return nothing
end

# The bound of a face next to a rank's local edge reads viscosities (and, with the free-surface
# stabilization, densities) beyond that edge, which the rank evaluates one-sided, while the
# neighbor computes the same face from the full stencil. Take such faces from the neighbor;
# otherwise the two copies of a shared face relax with different pseudo-time steps. Overlap-1
# directions carry no halo and are skipped. A single rank has no seam, and its arrays need not
# match the global grid it initialized.
function exchange_seam_bounds!(A...)
    if ImplicitGlobalGrid.grid_is_initialized() && ImplicitGlobalGrid.global_grid().nprocs > 1
        update_halo!(A...)
    end
    return nothing
end

@inline function Gershgorin_Stokes_SchurComplement!(
        ::Val{2}, Dx, Dy, λmaxVx, λmaxVy, η, ηv, γ_eff, phase_ratios, rheology, di, dt
    )
    return Gershgorin_Stokes2D_SchurComplement!(Dx, Dy, λmaxVx, λmaxVy, η, ηv, γ_eff, phase_ratios, rheology, di, dt)
end

@inline function Gershgorin_Stokes_SchurComplement!(
        ::Val{2}, Dx, Dy, Dz, λmaxVx, λmaxVy, λmaxVz, η, ηv, γ_eff, phase_ratios, rheology, di, dt
    )
    return Gershgorin_Stokes2D_SchurComplement!(Dx, Dy, λmaxVx, λmaxVy, η, ηv, γ_eff, phase_ratios, rheology, di, dt)
end

@inline function Gershgorin_Stokes_SchurComplement!(
        ::Val{3}, Dx, Dy, Dz, λmaxVx, λmaxVy, λmaxVz, η, ηv, γ_eff, phase_ratios, rheology, di, dt
    )
    return Gershgorin_Stokes3D_SchurComplement!(Dx, Dy, Dz, λmaxVx, λmaxVy, λmaxVz, η, ηv, γ_eff, phase_ratios, rheology, di, dt)
end

Base.@propagate_inbounds @inline function _ηve(ηij, rheology, phase, dt)
    Gij = fn_ratio(get_shear_modulus, rheology, phase)
    return ηij / @muladd(1 + ηij * inv(Gij * dt))
end

Base.@propagate_inbounds @inline _ηve_center(η, phase_center, air_phase, rheology, dt, i, j, k) =
    _ηve(η[i, j, k], rheology, viscosity_phase_ratio(air_phase, phase_center[i, j, k]), dt)

# `periodic` is threaded through so these averages use the same wrapped cell stencil as the stress
# kernel does; the Gershgorin bound only holds for the operator it is actually built from.
Base.@propagate_inbounds @inline function _ηve_yz(η, phase_yz, air_phase, rheology, dt, ni, periodic, i, j, k)
    Ic = clamped_indices(ni, periodic, i, j, k)
    return _ηve(harm_clamped_yz(η, Ic...), rheology, viscosity_phase_ratio(air_phase, phase_yz[i, j, k]), dt)
end

Base.@propagate_inbounds @inline function _ηve_xz(η, phase_xz, air_phase, rheology, dt, ni, periodic, i, j, k)
    Ic = clamped_indices(ni, periodic, i, j, k)
    return _ηve(harm_clamped_xz(η, Ic...), rheology, viscosity_phase_ratio(air_phase, phase_xz[i, j, k]), dt)
end

Base.@propagate_inbounds @inline function _ηve_xy(η, phase_xy, air_phase, rheology, dt, ni, periodic, i, j, k)
    Ic = clamped_indices(ni, periodic, i, j, k)
    return _ηve(harm_clamped_xy(η, Ic...), rheology, viscosity_phase_ratio(air_phase, phase_xy[i, j, k]), dt)
end

@parallel_indices (i, j, k) function _Gershgorin_Stokes3D_SchurComplement!(
        Dx, Dy, Dz, λmaxVx, λmaxVy, λmaxVz, η, γ_eff, di_center, di_vertex, di_velocity,
        phase_center, phase_yz, phase_xz, phase_xy, rheology, dt, ϕ, air_phase, ρgz, θdt
    )

    ni = size(η)
    # A direction is periodic exactly when its momentum block carries a row per cell rather than
    # one per interior face, so the shapes of `Dx`/`Dy`/`Dz` are the flags -- no extra argument.
    periodic = (size(Dx, 1) == ni[1], size(Dy, 2) == ni[2], size(Dz, 3) == ni[3])
    c23 = 2 / 3
    c43 = 4 / 3
    ηC = _weighted_ηve_center(ϕ, η, phase_center, air_phase, rheology, dt, i, j, k)
    γC = _weighted_penalty(γ_eff, ϕ, i, j, k)

    # DYREL D/λ arrays store active velocity updates; boundary values are enforced by flow_bcs! after the shifted update.
    if i ≤ size(Dx, 1) && j ≤ size(Dx, 2) && k ≤ size(Dx, 3)
        _dx = inv(@dx(di_center, i))
        _dy = inv(@dy(di_vertex, j))
        _dz = inv(@dz(di_vertex, k))
        _dxdy = _dx * _dy
        _dxdz = _dx * _dz

        # `Dx` reaches `i = ni[1]` only when the x-direction is periodic; that row belongs to the
        # seam face, whose eastern cell is the first one. The shear reads above are already right
        # there -- index `ni[1] + 1` is the seam plane of the `xy`/`xz` vertex arrays.
        iE = wrap_next(i, ni[1])
        ηW = ηC
        ηE = _weighted_ηve_center(ϕ, η, phase_center, air_phase, rheology, dt, iE, j, k)
        ηS = _weighted_ηve_xy(ϕ, η, phase_xy, air_phase, rheology, dt, ni, periodic, i + 1, j, k)
        ηN = _weighted_ηve_xy(ϕ, η, phase_xy, air_phase, rheology, dt, ni, periodic, i + 1, j + 1, k)
        ηB = _weighted_ηve_xz(ϕ, η, phase_xz, air_phase, rheology, dt, ni, periodic, i + 1, j, k)
        ηF = _weighted_ηve_xz(ϕ, η, phase_xz, air_phase, rheology, dt, ni, periodic, i + 1, j, k + 1)
        γW = γC
        γE = _weighted_penalty(γ_eff, ϕ, iE, j, k)
        γηW = γW + c43 * ηW
        γηE = γE + c43 * ηE
        γτW = γW - c23 * ηW
        γτE = γE - c23 * ηE

        # Each neighbor couples through its own spacing: the cell width for the normal stress,
        # the transverse spacing of the velocity grid for the shear stresses.
        Dx_ijk = Dx[i, j, k] = @muladd(
            γηW * _dx * inv(@dx(di_vertex, i)) + γηE * _dx * inv(@dx(di_vertex, iE)) +
                ηS * _dy * inv(@dy(di_velocity[1], j)) + ηN * _dy * inv(@dy(di_velocity[1], j + 1)) +
                ηB * _dz * inv(@dz(di_velocity[1], k)) + ηF * _dz * inv(@dz(di_velocity[1], k + 1))
        )

        # ηve and γ_eff are nonnegative, so only the mixed-component coefficients can change sign;
        # the neighbor coefficients themselves sum to `Dx_ijk`.
        Cx = @muladd(
            Dx_ijk +
                abs((γτE + ηN) * _dxdy) +
                abs((γτE + ηS) * _dxdy) +
                abs((γτW + ηN) * _dxdy) +
                abs((γτW + ηS) * _dxdy) +
                abs((γτE + ηB) * _dxdz) +
                abs((γτW + ηB) * _dxdz) +
                abs((γτE + ηF) * _dxdz) +
                abs((γτW + ηF) * _dxdz) +
                Dx_ijk
        )

        if ϕ === nothing
            λmaxVx[i, j, k] = Cx * inv(Dx_ijk)
        elseif valid_momentum3(ϕ, 1, i, j, k)
            set_variational_preconditioner3D!(Dx, λmaxVx, Dx_ijk, Cx, i, j, k)
        else
            Dx[i, j, k] = one(Dx_ijk)
            λmaxVx[i, j, k] = one(Dx_ijk)
        end
    end

    if i ≤ size(Dy, 1) && j ≤ size(Dy, 2) && k ≤ size(Dy, 3)
        _dx = inv(@dx(di_vertex, i))
        _dy = inv(@dy(di_center, j))
        _dz = inv(@dz(di_vertex, k))
        _dxdy = _dx * _dy
        _dydz = _dy * _dz

        # Counterpart of `iE` in the x-block: the northern cell of the y seam face is the first.
        jN = wrap_next(j, ni[2])
        ηW = _weighted_ηve_xy(ϕ, η, phase_xy, air_phase, rheology, dt, ni, periodic, i, j + 1, k)
        ηE = _weighted_ηve_xy(ϕ, η, phase_xy, air_phase, rheology, dt, ni, periodic, i + 1, j + 1, k)
        ηS = ηC
        ηN = _weighted_ηve_center(ϕ, η, phase_center, air_phase, rheology, dt, i, jN, k)
        ηB = _weighted_ηve_yz(ϕ, η, phase_yz, air_phase, rheology, dt, ni, periodic, i, j + 1, k)
        ηF = _weighted_ηve_yz(ϕ, η, phase_yz, air_phase, rheology, dt, ni, periodic, i, j + 1, k + 1)
        γS = γC
        γN = _weighted_penalty(γ_eff, ϕ, i, jN, k)
        γηS = γS + c43 * ηS
        γηN = γN + c43 * ηN
        γτS = γS - c23 * ηS
        γτN = γN - c23 * ηN

        Dy_ijk = Dy[i, j, k] = @muladd(
            ηW * _dx * inv(@dx(di_velocity[2], i)) + ηE * _dx * inv(@dx(di_velocity[2], i + 1)) +
                γηS * _dy * inv(@dy(di_vertex, j)) + γηN * _dy * inv(@dy(di_vertex, jN)) +
                ηB * _dz * inv(@dz(di_velocity[2], k)) + ηF * _dz * inv(@dz(di_velocity[2], k + 1))
        )

        Cy = @muladd(
            Dy_ijk +
                abs((γτN + ηE) * _dxdy) +
                abs((γτS + ηE) * _dxdy) +
                abs((γτN + ηW) * _dxdy) +
                abs((γτS + ηW) * _dxdy) +
                abs((γτN + ηB) * _dydz) +
                abs((γτS + ηB) * _dydz) +
                abs((γτN + ηF) * _dydz) +
                abs((γτS + ηF) * _dydz) +
                Dy_ijk
        )

        if ϕ === nothing
            λmaxVy[i, j, k] = Cy * inv(Dy_ijk)
        elseif valid_momentum3(ϕ, 2, i, j, k)
            set_variational_preconditioner3D!(Dy, λmaxVy, Dy_ijk, Cy, i, j, k)
        else
            Dy[i, j, k] = one(Dy_ijk)
            λmaxVy[i, j, k] = one(Dy_ijk)
        end
    end

    if i ≤ size(Dz, 1) && j ≤ size(Dz, 2) && k ≤ size(Dz, 3)
        _dx = inv(@dx(di_vertex, i))
        _dy = inv(@dy(di_vertex, j))
        _dz = inv(@dz(di_center, k))
        _dxdz = _dx * _dz
        _dydz = _dy * _dz

        # Counterpart of `iE` in the x-block: the front cell of the z seam face is the first.
        kF = wrap_next(k, ni[3])
        ηW = _weighted_ηve_xz(ϕ, η, phase_xz, air_phase, rheology, dt, ni, periodic, i, j, k + 1)
        ηE = _weighted_ηve_xz(ϕ, η, phase_xz, air_phase, rheology, dt, ni, periodic, i + 1, j, k + 1)
        ηS = _weighted_ηve_yz(ϕ, η, phase_yz, air_phase, rheology, dt, ni, periodic, i, j, k + 1)
        ηN = _weighted_ηve_yz(ϕ, η, phase_yz, air_phase, rheology, dt, ni, periodic, i, j + 1, k + 1)
        ηB = ηC
        ηF = _weighted_ηve_center(ϕ, η, phase_center, air_phase, rheology, dt, i, j, kF)
        γB = γC
        γF = _weighted_penalty(γ_eff, ϕ, i, j, kF)
        γηB = γB + c43 * ηB
        γηF = γF + c43 * ηF
        γτB = γB - c23 * ηB
        γτF = γF - c23 * ηF

        Dz_ijk = Dz[i, j, k] = @muladd(
            ηW * _dx * inv(@dx(di_velocity[3], i)) + ηE * _dx * inv(@dx(di_velocity[3], i + 1)) +
                ηS * _dy * inv(@dy(di_velocity[3], j)) + ηN * _dy * inv(@dy(di_velocity[3], j + 1)) +
                γηB * _dz * inv(@dz(di_vertex, k)) + γηF * _dz * inv(@dz(di_vertex, kF))
        )

        Cz = @muladd(
            Dz_ijk +
                abs((γτB + ηE) * _dxdz) +
                abs((γτB + ηW) * _dxdz) +
                abs((γτF + ηE) * _dxdz) +
                abs((γτF + ηW) * _dxdz) +
                abs((γτB + ηN) * _dydz) +
                abs((γτB + ηS) * _dydz) +
                abs((γτF + ηN) * _dydz) +
                abs((γτF + ηS) * _dydz) +
                Dz_ijk
        )

        if ϕ === nothing
            λmaxVz[i, j, k] = Cz * inv(Dz_ijk)
        elseif valid_momentum3(ϕ, 3, i, j, k)
            c_fs = ρgz === nothing ? zero(Dz_ijk) :
                -θdt * fssa_normal_gradient(ρgz, ϕ, _dz, (i, j, k))
            h_fs = ρgz === nothing ? zero(Dz_ijk) : fssa_row_sum(θdt, ρgz, ϕ, di_center, periodic, (i, j, k))
            set_variational_preconditioner3D!(Dz, λmaxVz, Dz_ijk + c_fs, Cz - Dz_ijk + abs(Dz_ijk + c_fs) + h_fs, i, j, k)
        else
            Dz[i, j, k] = one(Dz_ijk)
            λmaxVz[i, j, k] = one(Dz_ijk)
        end
    end

    return nothing
end

# Smallest launch range covering every array in `A`. The per-face arrays have different shapes --
# and a periodic direction makes one of them a row longer -- so the range has to be taken over all
# of them; each kernel guards its own component against the excess.
@inline covering_size(A::NTuple{N, AbstractArray{T, N}}) where {N, T} =
    ntuple(d -> maximum(Aᵢ -> size(Aᵢ, d), A), Val(N))

"""
    update_α_β!(βV, αV, dτV, cV)

Set `βV = 2dτV / (2 + cV dτV)` and `αV = (2 - cV dτV) / (2 + cV dτV)` from the
pseudo-time step `dτV` and the damping coefficient `cV`. Each argument is an
`N`-tuple holding one array per velocity component (`N = 2` or `3`).
"""
function update_α_β!(
        βV::NTuple{N, AbstractArray{T, N}},
        αV::NTuple{N, AbstractArray{T, N}},
        dτV::NTuple{N, AbstractArray{T, N}},
        cV::NTuple{N, AbstractArray{T, N}}
    ) where {N, T}
    ni = covering_size(βV)
    @parallel (@idx ni) _update_α_β!(βV, αV, dτV, cV)
    return nothing
end

@parallel_indices (I...) function _update_α_β!(
        βV::NTuple{N, AbstractArray{T, N}},
        αV::NTuple{N, AbstractArray{T, N}},
        dτV::NTuple{N, AbstractArray{T, N}},
        cV::NTuple{N, AbstractArray{T, N}}
    ) where {N, T}
    ntuple(Val(N)) do i
        @inline
        if all(I .≤ size(βV[i]))
            dτV_ij = dτV[i][I...]
            cV_ij = cV[i][I...]
            cdt = cV_ij * dτV_ij
            inv_den = inv(2 + cdt)
            βV[i][I...] = @muladd 2 * dτV_ij * inv_den
            αV[i][I...] = @muladd (2 - cdt) * inv_den
        end
    end
    return nothing
end

"""
    update_dτV_α_β!(dτV, βV, αV, cV, λmaxV, CFL_v)

Set the pseudo-time step `dτV = 2 CFL_v / √λmaxV` from the maximum eigenvalue
estimate `λmaxV`, then `βV` and `αV` as in `update_α_β!`. Array arguments are
`N`-tuples holding one array per velocity component (`N = 2` or `3`).
"""
function update_dτV_α_β!(
        dτV::NTuple{N, AbstractArray{T, N}},
        βV::NTuple{N, AbstractArray{T, N}},
        αV::NTuple{N, AbstractArray{T, N}},
        cV::NTuple{N, AbstractArray{T, N}},
        λmaxV::NTuple{N, AbstractArray{T, N}},
        CFL_v::Real
    ) where {N, T}
    ni = covering_size(βV)
    @parallel (@idx ni) _update_dτV_α_β!(dτV, βV, αV, cV, λmaxV, CFL_v)
    return nothing
end

@parallel_indices (I...) function _update_dτV_α_β!(
        dτV::NTuple{N, AbstractArray{T, N}},
        βV::NTuple{N, AbstractArray{T, N}},
        αV::NTuple{N, AbstractArray{T, N}},
        cV::NTuple{N, AbstractArray{T, N}},
        λmaxV::NTuple{N, AbstractArray{T, N}},
        CFL_v::Real
    ) where {N, T}
    ntuple(Val(N)) do i
        @inline
        if all(I .≤ size(βV[i]))
            dτV_ij = dτV[i][I...] = 2 / √(λmaxV[i][I...]) * CFL_v
            cV_ij = cV[i][I...]
            cdt = cV_ij * dτV_ij
            inv_den = inv(2 + cdt)
            βV[i][I...] = @muladd 2 * dτV_ij * inv_den
            αV[i][I...] = @muladd (2 - cdt) * inv_den
        end
    end
    return nothing
end

function update_α_β!(dyrel::JustRelax.DYREL)
    return update_α_β!(Val(ndims(dyrel.γ_eff)), dyrel)
end

function update_α_β!(::Val{2}, dyrel::JustRelax.DYREL)
    return update_α_β!(
        (dyrel.βVx, dyrel.βVy),
        (dyrel.αVx, dyrel.αVy),
        (dyrel.dτVx, dyrel.dτVy),
        (dyrel.cVx, dyrel.cVy)
    )
end

function update_α_β!(::Val{3}, dyrel::JustRelax.DYREL)
    return update_α_β!(
        (dyrel.βVx, dyrel.βVy, dyrel.βVz),
        (dyrel.αVx, dyrel.αVy, dyrel.αVz),
        (dyrel.dτVx, dyrel.dτVy, dyrel.dτVz),
        (dyrel.cVx, dyrel.cVy, dyrel.cVz)
    )
end

function update_dτV_α_β!(dyrel::JustRelax.DYREL)
    return update_dτV_α_β!(dyrel, dyrel.CFL)
end

function update_dτV_α_β!(dyrel::JustRelax.DYREL, CFL_v)
    return update_dτV_α_β!(Val(ndims(dyrel.γ_eff)), dyrel, CFL_v)
end

function update_dτV_α_β!(::Val{2}, dyrel::JustRelax.DYREL, CFL_v)
    return update_dτV_α_β!(
        (dyrel.dτVx, dyrel.dτVy),
        (dyrel.βVx, dyrel.βVy),
        (dyrel.αVx, dyrel.αVy),
        (dyrel.cVx, dyrel.cVy),
        (dyrel.λmaxVx, dyrel.λmaxVy),
        CFL_v
    )
end

function update_dτV_α_β!(::Val{3}, dyrel::JustRelax.DYREL, CFL_v)
    return update_dτV_α_β!(
        (dyrel.dτVx, dyrel.dτVy, dyrel.dτVz),
        (dyrel.βVx, dyrel.βVy, dyrel.βVz),
        (dyrel.αVx, dyrel.αVy, dyrel.αVz),
        (dyrel.cVx, dyrel.cVy, dyrel.cVz),
        (dyrel.λmaxVx, dyrel.λmaxVy, dyrel.λmaxVz),
        CFL_v
    )
end

# 2D wrapper for update_α_β! with individual arguments
function update_α_β!(βVx, βVy, αVx, αVy, dτVx, dτVy, cVx, cVy)
    return update_α_β!(
        (βVx, βVy),
        (αVx, αVy),
        (dτVx, dτVy),
        (cVx, cVy)
    )
end

# 3D wrapper for update_α_β! with individual arguments
function update_α_β!(βVx, βVy, βVz, αVx, αVy, αVz, dτVx, dτVy, dτVz, cVx, cVy, cVz)
    return update_α_β!(
        (βVx, βVy, βVz),
        (αVx, αVy, αVz),
        (dτVx, dτVy, dτVz),
        (cVx, cVy, cVz)
    )
end

# 2D wrapper for update_dτV_α_β! with individual arguments
function update_dτV_α_β!(dτVx, dτVy, βVx, βVy, αVx, αVy, cVx, cVy, λmaxVx, λmaxVy, CFL_v)
    return update_dτV_α_β!(
        (dτVx, dτVy),
        (βVx, βVy),
        (αVx, αVy),
        (cVx, cVy),
        (λmaxVx, λmaxVy),
        CFL_v
    )
end

# 3D wrapper for update_dτV_α_β! with individual arguments
function update_dτV_α_β!(dτVx, dτVy, dτVz, βVx, βVy, βVz, αVx, αVy, αVz, cVx, cVy, cVz, λmaxVx, λmaxVy, λmaxVz, CFL_v)
    return update_dτV_α_β!(
        (dτVx, dτVy, dτVz),
        (βVx, βVy, βVz),
        (αVx, αVy, αVz),
        (cVx, cVy, cVz),
        (λmaxVx, λmaxVy, λmaxVz),
        CFL_v
    )
end
