isNotDirichlet(m, inds::Vararg{Int, N}) where {N} = iszero(m[inds...])
isNotDirichlet(::Nothing, ::Vararg{Int, N}) where {N} = true

# Inverse distance between the cell centers on either side of face `i` of `n` cells, whose
# neighbor cells are `iL` and `iR`. A boundary face sees a ghost center mirrored across it
# (`iL == iR`); a periodic seam joins the two boundary cells (`iL = n`, `iR = 1`).
Base.@propagate_inbounds @inline function _face_inv_spacing(_dc, _dv, i, n, iL, iR)
    1 < i ≤ n && return JustRelax.getindex_dxi(_dc, i - 1)
    _dL, _dR = JustRelax.getindex_dxi(_dv, iL), JustRelax.getindex_dxi(_dv, iR)
    return ifelse(iL == iR, _dL, 2 / (inv(_dL) + inv(_dR)))
end

## 3D KERNELS

@parallel_indices (i, j, k) function compute_flux!(
        qTx::AbstractArray{_T, 3}, qTy, qTz, qTx2, qTy2, qTz2, T, K, θr_dτ, _di, bc_flux, periodic
    ) where {_T}
    I = (i, j, k)
    nx, ny, nz = size(θr_dτ)

    if all(I .≤ size(qTx))
        if i == 1 && !isa(bc_flux.left, Bool)
            qTx[I...] = qTx2[I...] = bc_flux.left
        elseif i == size(qTx, 1) && !isa(bc_flux.right, Bool)
            qTx[I...] = qTx2[I...] = bc_flux.right
        else
            iL = _clamped_index(i - 1, nx, periodic.left)
            iR = _clamped_index(i, nx, periodic.left)
            Kx = (K[iL, j, k] + K[iR, j, k]) * 0.5
            θx = (θr_dτ[iL, j, k] + θr_dτ[iR, j, k]) * 0.5
            _dx = _face_inv_spacing(_di.center[1], _di.vertex[1], i, nx, iL, iR)
            qx = qTx2[I...] = -Kx * (T[i + 1, j + 1, k + 1] - T[i, j + 1, k + 1]) * _dx
            qTx[I...] = (qTx[I...] * θx + qx) / (1.0 + θx)
        end
    end

    if all(I .≤ size(qTy))
        if j == 1 && !isa(bc_flux.front, Bool)
            qTy[I...] = qTy2[I...] = bc_flux.front
        elseif j == size(qTy, 2) && !isa(bc_flux.back, Bool)
            qTy[I...] = qTy2[I...] = bc_flux.back
        else
            jF = _clamped_index(j - 1, ny, periodic.front)
            jB = _clamped_index(j, ny, periodic.front)
            Ky = (K[i, jF, k] + K[i, jB, k]) * 0.5
            θy = (θr_dτ[i, jF, k] + θr_dτ[i, jB, k]) * 0.5
            _dy = _face_inv_spacing(_di.center[2], _di.vertex[2], j, ny, jF, jB)
            qy = qTy2[I...] = -Ky * (T[i + 1, j + 1, k + 1] - T[i + 1, j, k + 1]) * _dy
            qTy[I...] = (qTy[I...] * θy + qy) / (1.0 + θy)
        end
    end

    if all(I .≤ size(qTz))
        if k == 1 && !isa(bc_flux.bot, Bool)
            qTz[I...] = qTz2[I...] = bc_flux.bot
        elseif k == size(qTz, 3) && !isa(bc_flux.top, Bool)
            qTz[I...] = qTz2[I...] = bc_flux.top
        else
            kB = _clamped_index(k - 1, nz, periodic.bot)
            kT = _clamped_index(k, nz, periodic.bot)
            Kz = (K[i, j, kB] + K[i, j, kT]) * 0.5
            θz = (θr_dτ[i, j, kB] + θr_dτ[i, j, kT]) * 0.5
            _dz = _face_inv_spacing(_di.center[3], _di.vertex[3], k, nz, kB, kT)
            qz = qTz2[I...] = -Kz * (T[i + 1, j + 1, k + 1] - T[i + 1, j + 1, k]) * _dz
            qTz[I...] = (qTz[I...] * θz + qz) / (1.0 + θz)
        end
    end

    return nothing
end

@parallel_indices (i, j, k) function compute_flux!(
        qTx::AbstractArray{_T, 3},
        qTy,
        qTz,
        qTx2,
        qTy2,
        qTz2,
        T,
        rheology,
        phase_ratios_qx,
        phase_ratios_qy,
        phase_ratios_qz,
        θr_dτ,
        _di,
        args,
        bc_flux,
        periodic,
    ) where {_T}
    I = i, j, k

    @inline get_K(idx, args) = compute_phase(compute_conductivity, rheology, idx, args)
    nx, ny, nz = size(θr_dτ)

    if all(I .≤ size(qTx))
        if i == 1 && !isa(bc_flux.left, Bool)
            qTx[I...] = qTx2[I...] = bc_flux.left
        elseif i == size(qTx, 1) && !isa(bc_flux.right, Bool)
            qTx[I...] = qTx2[I...] = bc_flux.right
        else
            iL = _clamped_index(i - 1, nx, periodic.left)
            iR = _clamped_index(i, nx, periodic.left)
            T_ijk = (T[i, j + 1, k + 1] + T[i + 1, j + 1, k + 1]) * 0.5

            args_L = (; getindex_NamedTuple(args, size(θr_dτ), iL, j, k)..., T = T_ijk)
            args_R = (; getindex_NamedTuple(args, size(θr_dτ), iR, j, k)..., T = T_ijk)
            phase_L, phase_R = phase_at_face(phase_ratios_qx, nx, 1, (i, j, k), (iL, j, k), (iR, j, k))
            K = (get_K(phase_L, args_L) + get_K(phase_R, args_R)) * 0.5
            θx = (θr_dτ[iL, j, k] + θr_dτ[iR, j, k]) * 0.5

            _dx = _face_inv_spacing(_di.center[1], _di.vertex[1], i, nx, iL, iR)
            qx = qTx2[I...] = -K * (T[i + 1, j + 1, k + 1] - T[i, j + 1, k + 1]) * _dx
            qTx[I...] = (qTx[I...] * θx + qx) / (1.0 + θx)
        end
    end

    if all(I .≤ size(qTy))
        if j == 1 && !isa(bc_flux.front, Bool)
            qTy[I...] = qTy2[I...] = bc_flux.front
        elseif j == size(qTy, 2) && !isa(bc_flux.back, Bool)
            qTy[I...] = qTy2[I...] = bc_flux.back
        else
            jF = _clamped_index(j - 1, ny, periodic.front)
            jB = _clamped_index(j, ny, periodic.front)
            T_ijk = (T[i + 1, j, k + 1] + T[i + 1, j + 1, k + 1]) * 0.5

            args_F = (; getindex_NamedTuple(args, size(θr_dτ), i, jF, k)..., T = T_ijk)
            args_B = (; getindex_NamedTuple(args, size(θr_dτ), i, jB, k)..., T = T_ijk)
            phase_F, phase_B = phase_at_face(phase_ratios_qy, ny, 2, (i, j, k), (i, jF, k), (i, jB, k))
            K = (get_K(phase_F, args_F) + get_K(phase_B, args_B)) * 0.5
            θy = (θr_dτ[i, jF, k] + θr_dτ[i, jB, k]) * 0.5

            _dy = _face_inv_spacing(_di.center[2], _di.vertex[2], j, ny, jF, jB)
            qy = qTy2[I...] = -K * (T[i + 1, j + 1, k + 1] - T[i + 1, j, k + 1]) * _dy
            qTy[I...] = (qTy[I...] * θy + qy) / (1.0 + θy)
        end
    end

    if all(I .≤ size(qTz))
        if k == 1 && !isa(bc_flux.bot, Bool)
            qTz[I...] = qTz2[I...] = bc_flux.bot
        elseif k == size(qTz, 3) && !isa(bc_flux.top, Bool)
            qTz[I...] = qTz2[I...] = bc_flux.top
        else
            kB = _clamped_index(k - 1, nz, periodic.bot)
            kT = _clamped_index(k, nz, periodic.bot)
            T_ijk = (T[i + 1, j + 1, k] + T[i + 1, j + 1, k + 1]) * 0.5

            args_B = (; getindex_NamedTuple(args, size(θr_dτ), i, j, kB)..., T = T_ijk)
            args_T = (; getindex_NamedTuple(args, size(θr_dτ), i, j, kT)..., T = T_ijk)
            phase_B, phase_T = phase_at_face(phase_ratios_qz, nz, 3, (i, j, k), (i, j, kB), (i, j, kT))
            K = (get_K(phase_B, args_B) + get_K(phase_T, args_T)) * 0.5
            θz = (θr_dτ[i, j, kB] + θr_dτ[i, j, kT]) * 0.5

            _dz = _face_inv_spacing(_di.center[3], _di.vertex[3], k, nz, kB, kT)
            qz = qTz2[I...] = -K * (T[i + 1, j + 1, k + 1] - T[i + 1, j + 1, k]) * _dz
            qTz[I...] = (qTz[I...] * θz + qz) / (1.0 + θz)
        end
    end

    return nothing
end

@parallel_indices (i, j, k) function update_T!(
        T::AbstractArray{_T, 3},
        Told,
        qTx,
        qTy,
        qTz,
        H,
        shear_heating,
        ρCp,
        dτ_ρ,
        dirichlet,
        _dt,
        _di,
    ) where {_T}
    I = (i, j, k)
    _dx, _dy, _dz = @dxi(_di, I...)

    I1 = I .+ 1

    if isdirichlet(dirichlet, I1...)
        apply_dirichlet!(T, dirichlet, I1...)

    else
        T[I1...] =
            (
            dτ_ρ[I...] * (
                -(
                    (qTx[i + 1, j, k] - qTx[I...]) * _dx +
                        (qTy[i, j + 1, k] - qTy[I...]) * _dy +
                        (qTz[i, j, k + 1] - qTz[I...]) * _dz
                ) +
                    Told[I1...] * ρCp[I...] * _dt +
                    H[I...] +
                    shear_heating[I...]
            ) + T[I1...]
        ) / (one(_T) + dτ_ρ[I...] * ρCp[I...] * _dt)
    end

    return nothing
end

@parallel_indices (i, j, k) function update_T!(
        T::AbstractArray{_T, 3},
        Told,
        qTx,
        qTy,
        qTz,
        H,
        shear_heating,
        adiabatic,
        rheology,
        phase,
        dτ_ρ,
        dirichlet,
        _dt,
        _di,
        args,
    ) where {_T}
    _dx, _dy, _dz = @dxi(_di, i, j, k)

    I1 = i + 1, j + 1, k + 1

    if isdirichlet(dirichlet, I1...)
        apply_dirichlet!(T, dirichlet, I1...)

    else
        T_ijk = T[I1...]
        args_ijk = (; getindex_NamedTuple(args, size(dτ_ρ), i, j, k)..., T = T_ijk)
        phase_ijk = getindex_phase(phase, i, j, k)
        ρCp = compute_ρCp(rheology, phase_ijk, args_ijk)

        T[I1...] =
            (
            dτ_ρ[i, j, k] * (
                -(
                    (qTx[i + 1, j, k] - qTx[i, j, k]) * _dx +
                        (qTy[i, j + 1, k] - qTy[i, j, k]) * _dy +
                        (qTz[i, j, k + 1] - qTz[i, j, k]) * _dz
                ) +
                    Told[I1...] * ρCp * _dt +
                    compute_radioactive_heating(rheology, phase_ijk) +
                    H[i, j, k] +
                    shear_heating[i, j, k] +
                    adiabatic[i, j, k] * T_ijk
            ) + T_ijk
        ) / (one(_T) + dτ_ρ[i, j, k] * ρCp * _dt)
    end
    return nothing
end

@parallel_indices (i, j, k) function check_res!(
        ResT::AbstractArray{_T, 3},
        T,
        Told,
        qTx2,
        qTy2,
        qTz2,
        H,
        shear_heating,
        ρCp,
        dirichlet,
        _dt,
        _di,
    ) where {_T}
    _dx, _dy, _dz = @dxi(_di, i, j, k)

    I1 = i + 1, j + 1, k + 1

    ResT[i, j, k] = if isNotDirichlet(dirichlet.mask, I1...)
        -ρCp[i, j, k] * (T[I1...] - Told[I1...]) * _dt -
            (
            (qTx2[i + 1, j, k] - qTx2[i, j, k]) * _dx +
                (qTy2[i, j + 1, k] - qTy2[i, j, k]) * _dy +
                (qTz2[i, j, k + 1] - qTz2[i, j, k]) * _dz
        ) +
            H[i, j, k] +
            shear_heating[i, j, k]
    else
        zero(_T)
    end

    return nothing
end

@parallel_indices (i, j, k) function check_res!(
        ResT::AbstractArray{_T, 3},
        T,
        Told,
        qTx2,
        qTy2,
        qTz2,
        H,
        shear_heating,
        adiabatic,
        rheology,
        phase,
        dirichlet,
        _dt,
        _di,
        args,
        formulation,
    ) where {_T}
    _dx, _dy, _dz = @dxi(_di, i, j, k)

    I = i + 1, j + 1, k + 1
    T_ijk = T[I...]
    args_ijk = (; getindex_NamedTuple(args, size(ResT), i, j, k)..., T = T_ijk)
    phase_ijk = getindex_phase(phase, i, j, k)

    ResT[i, j, k] = if isNotDirichlet(dirichlet.mask, I...)
        -energy_change(formulation, rheology, phase_ijk, args_ijk, Told[I...]) * _dt -
            (
            (qTx2[i + 1, j, k] - qTx2[i, j, k]) * _dx +
                (qTy2[i, j + 1, k] - qTy2[i, j, k]) * _dy +
                (qTz2[i, j, k + 1] - qTz2[i, j, k]) * _dz
        ) +
            compute_radioactive_heating(rheology, phase_ijk) +
            H[i, j, k] +
            shear_heating[i, j, k] +
            adiabatic[i, j, k] * T_ijk
    else
        zero(_T)
    end
    return nothing
end

@parallel_indices (i, j, k) function update_T!(
        T::AbstractArray{_T, 3},
        qTx,
        qTy,
        qTz,
        H,
        shear_heating,
        adiabatic,
        rheology,
        phase,
        dτ_ρ,
        dirichlet,
        _dt,
        _di,
        ΔE,
        c,
        ::Val{true},
    ) where {_T}
    _dx, _dy, _dz = @dxi(_di, i, j, k)

    I1 = i + 1, j + 1, k + 1

    if isdirichlet(dirichlet, I1...)
        apply_dirichlet!(T, dirichlet, I1...)

    else
        T_ijk = T[I1...]
        phase_ijk = getindex_phase(phase, i, j, k)

        R = -ΔE[i, j, k] * _dt -
            (
            (qTx[i + 1, j, k] - qTx[i, j, k]) * _dx +
                (qTy[i, j + 1, k] - qTy[i, j, k]) * _dy +
                (qTz[i, j, k + 1] - qTz[i, j, k]) * _dz
        ) +
            compute_radioactive_heating(rheology, phase_ijk) +
            H[i, j, k] +
            shear_heating[i, j, k] +
            adiabatic[i, j, k] * T_ijk
        T[I1...] = T_ijk + dτ_ρ[i, j, k] * R / (one(_T) + dτ_ρ[i, j, k] * c[i, j, k] * _dt)
    end
    return nothing
end

## 2D KERNELS

@parallel_indices (i, j) function compute_flux!(
        qTx::AbstractArray{_T, 2}, qTy, qTx2, qTy2, T, K, θr_dτ, _di, bc_flux, periodic
    ) where {_T}
    nx, ny = size(θr_dτ)

    if all((i, j) .≤ size(qTx))
        if i == 1 && !isa(bc_flux.left, Bool)
            qTx[i, j] = qTx2[i, j] = bc_flux.left
        elseif i == size(qTx, 1) && !isa(bc_flux.right, Bool)
            qTx[i, j] = qTx2[i, j] = bc_flux.right
        else
            iL = _clamped_index(i - 1, nx, periodic.left)
            iR = _clamped_index(i, nx, periodic.left)
            _dx = _face_inv_spacing(_di.center[1], _di.vertex[1], i, nx, iL, iR)
            Kx = (K[iL, j] + K[iR, j]) * 0.5
            θx = (θr_dτ[iL, j] + θr_dτ[iR, j]) * 0.5
            qx = qTx2[i, j] = -Kx * (T[i + 1, j + 1] - T[i, j + 1]) * _dx
            qTx[i, j] = (qTx[i, j] * θx + qx) / (1.0 + θx)
        end
    end

    if all((i, j) .≤ size(qTy))
        if j == 1 && !isa(bc_flux.bot, Bool)
            qTy[i, j] = qTy2[i, j] = bc_flux.bot
        elseif j == size(qTy, 2) && !isa(bc_flux.top, Bool)
            qTy[i, j] = qTy2[i, j] = bc_flux.top
        else
            jB = _clamped_index(j - 1, ny, periodic.bot)
            jT = _clamped_index(j, ny, periodic.bot)
            _dy = _face_inv_spacing(_di.center[2], _di.vertex[2], j, ny, jB, jT)
            Ky = (K[i, jB] + K[i, jT]) * 0.5
            θy = (θr_dτ[i, jB] + θr_dτ[i, jT]) * 0.5
            qy = qTy2[i, j] = -Ky * (T[i + 1, j + 1] - T[i + 1, j]) * _dy
            qTy[i, j] = (qTy[i, j] * θy + qy) / (1.0 + θy)
        end
    end
    return nothing
end

@parallel_indices (i, j) function compute_flux!(
        qTx::AbstractArray{_T, 2},
        qTy,
        qTx2,
        qTy2,
        T,
        rheology,
        phase_ratios_qx,
        phase_ratios_qy,
        θr_dτ,
        _di,
        args,
        bc_flux,
        periodic,
    ) where {_T}

    nx, ny = size(θr_dτ)

    if all((i, j) .≤ size(qTx))
        if i == 1 && !isa(bc_flux.left, Bool)
            qTx[i, j] = qTx2[i, j] = bc_flux.left
        elseif i == size(qTx, 1) && !isa(bc_flux.right, Bool)
            qTx[i, j] = qTx2[i, j] = bc_flux.right
        else
            iL = _clamped_index(i - 1, nx, periodic.left)
            iR = _clamped_index(i, nx, periodic.left)
            T_ij = (T[i, j + 1] + T[i + 1, j + 1]) * 0.5

            phase_L, phase_R = phase_at_face(phase_ratios_qx, nx, 1, (i, j), (iL, j), (iR, j))
            args_ij = (; getindex_NamedTuple(args, size(θr_dτ), iL, j)..., T = T_ij)
            K1 = compute_phase(compute_conductivity, rheology, phase_L, args_ij)

            args_ij = (; getindex_NamedTuple(args, size(θr_dτ), iR, j)..., T = T_ij)
            K2 = compute_phase(compute_conductivity, rheology, phase_R, args_ij)
            K = (K1 + K2) * 0.5
            θx = (θr_dτ[iL, j] + θr_dτ[iR, j]) * 0.5

            _dx = _face_inv_spacing(_di.center[1], _di.vertex[1], i, nx, iL, iR)
            qx = qTx2[i, j] = -K * (T[i + 1, j + 1] - T[i, j + 1]) * _dx
            qTx[i, j] = (qTx[i, j] * θx + qx) / (1.0 + θx)
        end
    end

    if all((i, j) .≤ size(qTy))
        if j == 1 && !isa(bc_flux.bot, Bool)
            qTy[i, j] = qTy2[i, j] = bc_flux.bot
        elseif j == size(qTy, 2) && !isa(bc_flux.top, Bool)
            qTy[i, j] = qTy2[i, j] = bc_flux.top
        else
            jB = _clamped_index(j - 1, ny, periodic.bot)
            jT = _clamped_index(j, ny, periodic.bot)
            T_ij = (T[i + 1, j] + T[i + 1, j + 1]) * 0.5

            phase_B, phase_T = phase_at_face(phase_ratios_qy, ny, 2, (i, j), (i, jB), (i, jT))
            args_ij = (; getindex_NamedTuple(args, size(θr_dτ), i, jB)..., T = T_ij)
            K1 = compute_phase(compute_conductivity, rheology, phase_B, args_ij)

            args_ij = (; getindex_NamedTuple(args, size(θr_dτ), i, jT)..., T = T_ij)
            K2 = compute_phase(compute_conductivity, rheology, phase_T, args_ij)
            K = (K1 + K2) * 0.5
            θy = (θr_dτ[i, jB] + θr_dτ[i, jT]) * 0.5

            _dy = _face_inv_spacing(_di.center[2], _di.vertex[2], j, ny, jB, jT)
            qy = qTy2[i, j] = -K * (T[i + 1, j + 1] - T[i + 1, j]) * _dy
            qTy[i, j] = (qTy[i, j] * θy + qy) / (1.0 + θy)
        end
    end

    return nothing
end

@parallel_indices (i, j) function update_T!(
        T::AbstractArray{_T, 2},
        Told,
        qTx,
        qTy,
        H,
        shear_heating,
        ρCp,
        dτ_ρ,
        dirichlet,
        _dt,
        _di_vertex,
    ) where {_T}
    _dx, _dy = @dxi(_di_vertex, i, j)
    I1 = i + 1, j + 1

    if isdirichlet(dirichlet, I1...)
        apply_dirichlet!(T, dirichlet, I1...)

    else
        T[I1...] =
            (
            dτ_ρ[i, j] * (
                -((qTx[i + 1, j] - qTx[i, j]) * _dx + (qTy[i, j + 1] - qTy[i, j]) * _dy) +
                    Told[I1...] * ρCp[i, j] * _dt +
                    H[i, j] +
                    shear_heating[i, j]
            ) + T[I1...]
        ) / (one(_T) + dτ_ρ[i, j] * ρCp[i, j] * _dt)
    end

    return nothing
end

@parallel_indices (i, j) function update_T!(
        T::AbstractArray{_T, 2},
        Told,
        qTx,
        qTy,
        H,
        shear_heating,
        adiabatic,
        rheology,
        phase,
        dτ_ρ,
        dirichlet,
        _dt,
        _di_vertex,
        args::NamedTuple,
    ) where {_T}

    I1 = i + 1, j + 1

    if isdirichlet(dirichlet, I1...)
        apply_dirichlet!(T, dirichlet, I1...)

    else

        _dx = @dx(_di_vertex, i)
        _dy = @dy(_di_vertex, j)

        T_ij = T[i + 1, j + 1]
        args_ij = (; getindex_NamedTuple(args, size(dτ_ρ), i, j)..., T = T_ij)
        phase_ij = getindex_phase(phase, i, j)
        ρCp = compute_ρCp(rheology, phase_ij, args_ij)

        T[I1...] =
            (
            dτ_ρ[i, j] * (
                -((qTx[i + 1, j] - qTx[i, j]) * _dx + (qTy[i, j + 1] - qTy[i, j]) * _dy) +
                    Told[I1...] * ρCp * _dt +
                    compute_radioactive_heating(rheology, phase_ij) +
                    H[i, j] +
                    shear_heating[i, j] +
                    adiabatic[i, j] * T[I1...]
            ) + T[I1...]
        ) / (one(_T) + dτ_ρ[i, j] * ρCp * _dt)
    end

    return nothing
end

@parallel_indices (i, j) function check_res!(
        ResT::AbstractArray{_T, 2},
        T,
        Told,
        qTx2,
        qTy2,
        H,
        shear_heating,
        ρCp,
        dirichlet,
        _dt,
        _di_vertex,
    ) where {_T}
    _dx, _dy = @dxi(_di_vertex, i, j)

    I1 = i + 1, j + 1
    ResT[i, j] = if isNotDirichlet(dirichlet.mask, I1...)
        -ρCp[i, j] * (T[I1...] - Told[I1...]) * _dt -
            ((qTx2[i + 1, j] - qTx2[i, j]) * _dx + (qTy2[i, j + 1] - qTy2[i, j]) * _dy) +
            H[i, j] +
            shear_heating[i, j]
    else
        zero(_T)
    end

    return nothing
end

@parallel_indices (i, j) function check_res!(
        ResT::AbstractArray{_T, 2},
        T,
        Told,
        qTx2,
        qTy2,
        H,
        shear_heating,
        adiabatic,
        rheology,
        phase,
        dirichlet,
        _dt,
        _di_vertex,
        args,
        formulation,
    ) where {_T}
    _dx = @dx(_di_vertex, i)
    _dy = @dy(_di_vertex, j)

    T_ij = T[i + 1, j + 1]
    args_ij = (; getindex_NamedTuple(args, size(ResT), i, j)..., T = T_ij)
    phase_ij = getindex_phase(phase, i, j)

    I1 = i + 1, j + 1
    ResT[i, j] = if isNotDirichlet(dirichlet.mask, I1...)
        -energy_change(formulation, rheology, phase_ij, args_ij, Told[I1...]) * _dt -
            ((qTx2[i + 1, j] - qTx2[i, j]) * _dx + (qTy2[i, j + 1] - qTy2[i, j]) * _dy) +
            compute_radioactive_heating(rheology, phase_ij) +
            H[i, j] +
            shear_heating[i, j] +
            adiabatic[i, j] * T[I1...]
    else
        zero(_T)
    end

    return nothing
end

@parallel_indices (i, j) function update_T!(
        T::AbstractArray{_T, 2},
        qTx,
        qTy,
        H,
        shear_heating,
        adiabatic,
        rheology,
        phase,
        dτ_ρ,
        dirichlet,
        _dt,
        _di_vertex,
        ΔE,
        c,
        ::Val{true},
    ) where {_T}

    I1 = i + 1, j + 1

    if isdirichlet(dirichlet, I1...)
        apply_dirichlet!(T, dirichlet, I1...)

    else
        _dx = @dx(_di_vertex, i)
        _dy = @dy(_di_vertex, j)

        T_ij = T[I1...]
        phase_ij = getindex_phase(phase, i, j)

        R = -ΔE[i, j] * _dt -
            ((qTx[i + 1, j] - qTx[i, j]) * _dx + (qTy[i, j + 1] - qTy[i, j]) * _dy) +
            compute_radioactive_heating(rheology, phase_ij) +
            H[i, j] +
            shear_heating[i, j] +
            adiabatic[i, j] * T_ij
        T[I1...] = T_ij + dτ_ρ[i, j] * R / (one(_T) + dτ_ρ[i, j] * c[i, j] * _dt)
    end

    return nothing
end

@parallel_indices (I...) function update_ΔT!(ΔT, T, Told)
    ΔT[I...] = T[I...] - Told[I...]
    return nothing
end

@parallel_indices (I...) function update_ΔE!(ΔE, T, Told, rheology, phase, args)
    I1 = I .+ 1
    args_I = (; getindex_NamedTuple(args, size(ΔE), I...)..., T = T[I1...], Told = Told[I1...])
    ΔE[I...] = compute_phase(enthalpy_change, rheology, getindex_phase(phase, I...), args_I)
    return nothing
end

"""
    update_T(::Nothing, b_width, thermal, ρCp, pt_thermal, dirichlet, _dt, _di, ni)
    update_T(::Nothing, b_width, thermal, rheology, phase, pt_thermal, dirichlet, _dt, _di, ni, args)
    update_T(::Nothing, b_width, thermal, rheology, phase, pt_thermal, dirichlet, _dt, _di, ni, args, formulation)

Launch the pseudo-transient temperature update kernel over the active thermal
domain.

These wrappers select the appropriate kernel overload depending on whether the
solver works with precomputed `ρCp` fields or rheology-derived properties. In the
enthalpy formulation, the kernel reads `thermal.ΔE` and `thermal.capacity`, which
`update_pt_thermal_arrays!` wrote at the current iterate.
"""
function update_T(::Nothing, b_width, thermal, ρCp, pt_thermal, dirichlet, _dt, _di, ni)
    return @parallel (@idx ni...) update_T!(
        thermal.T,
        thermal.Told,
        @qT(thermal)...,
        thermal.H,
        thermal.shear_heating,
        ρCp,
        pt_thermal.dτ_ρ,
        dirichlet,
        _dt,
        _di,
    )
end

function update_T(
        ::Nothing, b_width, thermal, rheology, phase, pt_thermal, dirichlet, _dt, _di, ni, args,
        ::Val{false} = Val(false),
    )
    return @parallel (@idx ni...) update_T!(
        thermal.T,
        thermal.Told,
        @qT(thermal)...,
        thermal.H,
        thermal.shear_heating,
        thermal.adiabatic,
        rheology,
        phase,
        pt_thermal.dτ_ρ,
        dirichlet,
        _dt,
        _di,
        args,
    )
end

# The enthalpy update reads ΔE and the capacity written by `update_pt_thermal_arrays!`.
function update_T(
        ::Nothing, b_width, thermal, rheology, phase, pt_thermal, dirichlet, _dt, _di, ni, args,
        formulation::Val{true},
    )
    return @parallel (@idx ni...) update_T!(
        thermal.T,
        @qT(thermal)...,
        thermal.H,
        thermal.shear_heating,
        thermal.adiabatic,
        rheology,
        phase,
        pt_thermal.dτ_ρ,
        dirichlet,
        _dt,
        _di,
        thermal.ΔE,
        thermal.capacity,
        formulation,
    )
end

# u ∂P/∂x along dimension `d` at a cell center: the mean of the two face velocities times the
# three-point derivative of P, which is exact for a quadratic P on a nonuniform grid. `dc` holds
# the center-to-center spacings; its last entry is the spacing across a periodic seam. At the
# boundary of the local array the derivative wraps across the seam if `periodic`, and is
# one-sided, exact only for a linear P, otherwise.
@inline function advected_pressure(
        d::Int, V, P, dc, periodic::Bool, I::NTuple{N, Integer}
    ) where {N}
    e = ntuple(n -> Int(n == d), Val(N))
    # velocities have ghost layers in the transverse directions only
    Iv = I .+ 1 .- e
    u = (V[Iv...] + V[(Iv .+ e)...]) * 0.5
    i, n = I[d], size(P, d)
    Pc = P[I...]
    if !periodic
        i == 1 && return u * (P[(I .+ e)...] - Pc) / JustRelax.getindex_dxi(dc, 1)
        i == n && return u * (Pc - P[(I .- e)...]) / JustRelax.getindex_dxi(dc, n - 1)
    end
    iL, iR = i == 1 ? n : i - 1, i == n ? 1 : i + 1
    hL, hR = JustRelax.getindex_dxi(dc, iL), JustRelax.getindex_dxi(dc, i)
    ΔPL, ΔPR = Pc - P[Base.setindex(I, iL, d)...], P[Base.setindex(I, iR, d)...] - Pc
    return u * (hL^2 * ΔPR + hR^2 * ΔPL) / (hL * hR * (hL + hR))
end

@parallel_indices (I...) function adiabatic_heating(
        A, V::NTuple{N}, P, P0, rheology, phases, _dt, dci, periodic
    ) where {N}
    α = compute_α(rheology, getindex_phase(phases, I...))
    u∇P = sum(ntuple(d -> advected_pressure(d, V[d], P, dci[d], periodic[d], I), Val(N)))
    A[I...] = ((P[I...] - P0[I...]) * _dt + u∇P) * α
    return nothing
end

"""
    adiabatic_heating!(thermal, stokes, rheology, phases, _dt, dci, periodic)

Fill `thermal.adiabatic` with `α DP/Dt = α ((P - P0) / Δt + u·∇P)` at the cell centers.

The heat equation multiplies this field by `T`, giving the adiabatic heating `α T DP/Dt`.
`P0` must be the pressure of the previous time step in the same cell, as the Stokes solvers
leave it in `stokes.P0`; the advective part `u·∇P` is computed here, so a script must not
also advect `stokes.P`. `P` must be initialized, for example to the lithostatic pressure,
because a pressure that jumps from zero in the first step heats strongly.

# Arguments
- `thermal`: `ThermalArrays`; `thermal.adiabatic` is written, of size `ni`.
- `stokes`: `StokesArrays` with the pressures `P`, `P0` at the cell centers and the
  velocity on the staggered faces. With `nothing`, `thermal.adiabatic` is left unchanged.
- `rheology`: material parameters, from which the thermal expansivity `α` is computed.
- `phases`: phase ratios at the cell centers, or `nothing` for a single phase.
- `_dt`: inverse time step `1 / Δt`.
- `dci`: center-to-center spacings, one per dimension (`grid.di.center`); the last entry of a
  vector is the spacing across a periodic seam. The pressure gradient uses three-point
  differences, which are exact for a quadratic pressure.
- `periodic`: one `Bool` per dimension. At the boundary of the local array the gradient
  wraps across the seam in periodic directions, and is one-sided, exact only for a linear
  pressure, in the others.
"""
function adiabatic_heating!(thermal, stokes, rheology, phases, _dt, dci, periodic)
    idx = @idx size(stokes.P)
    return @parallel idx adiabatic_heating(
        thermal.adiabatic, @velocity(stokes), stokes.P, stokes.P0, rheology, phases, _dt, dci, periodic
    )
end

@inline adiabatic_heating!(thermal, ::Nothing, ::Vararg{Any, N}) where {N} = nothing
