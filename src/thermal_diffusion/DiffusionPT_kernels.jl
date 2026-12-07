isNotDirichlet(m, inds::Vararg{Int, N}) where {N} = iszero(m[inds...])
isNotDirichlet(::Nothing, ::Vararg{Int, N}) where {N} = true

## 3D KERNELS

@parallel_indices (I...) function compute_flux!(
        qTx::AbstractArray{_T, 3}, qTy, qTz, qTx2, qTy2, qTz2, T, K, θr_dτ, _di, bc_flux
    ) where {_T}
    i, j, k = I
    nx, ny, nz = size(θr_dτ)

    if all(I .≤ size(qTx))
        if i == 1 && !isa(bc_flux.left, Bool)
            qTx[I...] = qTx2[I...] = bc_flux.left
        elseif i == size(qTx, 1) && !isa(bc_flux.right, Bool)
            qTx[I...] = qTx2[I...] = bc_flux.right
        else
            iL = clamp(i - 1, 1, nx)
            iR = clamp(i, 1, nx)
            Kx = (K[iL, j, k] + K[iR, j, k]) * 0.5
            θx = (θr_dτ[iL, j, k] + θr_dτ[iR, j, k]) * 0.5
            _dx = @dx((i == 1 || i == nx + 1) ? _di.vertex : _di.center, clamp(i - 1, 1, nx))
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
            jF = clamp(j - 1, 1, ny)
            jB = clamp(j, 1, ny)
            Ky = (K[i, jF, k] + K[i, jB, k]) * 0.5
            θy = (θr_dτ[i, jF, k] + θr_dτ[i, jB, k]) * 0.5
            _dy = @dy((j == 1 || j == ny + 1) ? _di.vertex : _di.center, clamp(j - 1, 1, ny))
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
            kB = clamp(k - 1, 1, nz)
            kT = clamp(k, 1, nz)
            Kz = (K[i, j, kB] + K[i, j, kT]) * 0.5
            θz = (θr_dτ[i, j, kB] + θr_dτ[i, j, kT]) * 0.5
            _dz = @dz((k == 1 || k == nz + 1) ? _di.vertex : _di.center, clamp(k - 1, 1, nz))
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
    ) where {_T}
    I = i, j, k

    @inline get_K(idx, args) = compute_phase(compute_conductivity, rheology, idx, args)
    nx, ny, nz = size(θr_dτ)

    @inbounds if all(I .≤ size(qTx))
        if i == 1 && !isa(bc_flux.left, Bool)
            qTx[I...] = qTx2[I...] = bc_flux.left
        elseif i == size(qTx, 1) && !isa(bc_flux.right, Bool)
            qTx[I...] = qTx2[I...] = bc_flux.right
        else
            iL = clamp(i - 1, 1, nx)
            iR = clamp(i, 1, nx)
            T_ijk = (T[i, j + 1, k + 1] + T[i + 1, j + 1, k + 1]) * 0.5

            args_L = (; getindex_NamedTuple(args, iL, j, k)..., T = T_ijk)
            args_R = (; getindex_NamedTuple(args, iR, j, k)..., T = T_ijk)
            phase_L, phase_R = phase_at_face(phase_ratios_qx, nx, 1, (i, j, k), (iL, j, k), (iR, j, k))
            K = (get_K(phase_L, args_L) + get_K(phase_R, args_R)) * 0.5
            θx = (θr_dτ[iL, j, k] + θr_dτ[iR, j, k]) * 0.5

            _dx = @dx((i == 1 || i == nx + 1) ? _di.vertex : _di.center, clamp(i - 1, 1, nx))
            qx = qTx2[I...] = -K * (T[i + 1, j + 1, k + 1] - T[i, j + 1, k + 1]) * _dx
            qTx[I...] = (qTx[I...] * θx + qx) / (1.0 + θx)
        end
    end

    @inbounds if all(I .≤ size(qTy))
        if j == 1 && !isa(bc_flux.front, Bool)
            qTy[I...] = qTy2[I...] = bc_flux.front
        elseif j == size(qTy, 2) && !isa(bc_flux.back, Bool)
            qTy[I...] = qTy2[I...] = bc_flux.back
        else
            jF = clamp(j - 1, 1, ny)
            jB = clamp(j, 1, ny)
            T_ijk = (T[i + 1, j, k + 1] + T[i + 1, j + 1, k + 1]) * 0.5

            args_F = (; getindex_NamedTuple(args, i, jF, k)..., T = T_ijk)
            args_B = (; getindex_NamedTuple(args, i, jB, k)..., T = T_ijk)
            phase_F, phase_B = phase_at_face(phase_ratios_qy, ny, 2, (i, j, k), (i, jF, k), (i, jB, k))
            K = (get_K(phase_F, args_F) + get_K(phase_B, args_B)) * 0.5
            θy = (θr_dτ[i, jF, k] + θr_dτ[i, jB, k]) * 0.5

            _dy = @dy((j == 1 || j == ny + 1) ? _di.vertex : _di.center, clamp(j - 1, 1, ny))
            qy = qTy2[I...] = -K * (T[i + 1, j + 1, k + 1] - T[i + 1, j, k + 1]) * _dy
            qTy[I...] = (qTy[I...] * θy + qy) / (1.0 + θy)
        end
    end

    @inbounds if all(I .≤ size(qTz))
        if k == 1 && !isa(bc_flux.bot, Bool)
            qTz[I...] = qTz2[I...] = bc_flux.bot
        elseif k == size(qTz, 3) && !isa(bc_flux.top, Bool)
            qTz[I...] = qTz2[I...] = bc_flux.top
        else
            kB = clamp(k - 1, 1, nz)
            kT = clamp(k, 1, nz)
            T_ijk = (T[i + 1, j + 1, k] + T[i + 1, j + 1, k + 1]) * 0.5

            args_B = (; getindex_NamedTuple(args, i, j, kB)..., T = T_ijk)
            args_T = (; getindex_NamedTuple(args, i, j, kT)..., T = T_ijk)
            phase_B, phase_T = phase_at_face(phase_ratios_qz, nz, 3, (i, j, k), (i, j, kB), (i, j, kT))
            K = (get_K(phase_B, args_B) + get_K(phase_T, args_T)) * 0.5
            θz = (θr_dτ[i, j, kB] + θr_dτ[i, j, kT]) * 0.5

            _dz = @dz((k == 1 || k == nz + 1) ? _di.vertex : _di.center, clamp(k - 1, 1, nz))
            qz = qTz2[I...] = -K * (T[i + 1, j + 1, k + 1] - T[i + 1, j + 1, k]) * _dz
            qTz[I...] = (qTz[I...] * θz + qz) / (1.0 + θz)
        end
    end

    return nothing
end

@parallel_indices (I...) function update_T!(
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
    i, j, k = I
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
        args_ijk = (; getindex_NamedTuple(args, i, j, k)..., T = T_ijk)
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
    ) where {_T}
    _dx, _dy, _dz = @dxi(_di, i, j, k)

    I = i + 1, j + 1, k + 1
    T_ijk = T[I...]
    args_ijk = (; getindex_NamedTuple(args, i, j, k)..., T = T_ijk)
    phase_ijk = getindex_phase(phase, i, j, k)

    ResT[i, j, k] = if isNotDirichlet(dirichlet.mask, I...)
        -compute_ρCp(rheology, phase_ijk, args_ijk) * (T_ijk - Told[I...]) * _dt -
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
        ΔE,
        c,
        formulation::Val{true},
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
        formulation::Val{true},
    ) where {_T}
    _dx, _dy, _dz = @dxi(_di, i, j, k)

    I = i + 1, j + 1, k + 1
    T_ijk = T[I...]
    args_ijk = (; getindex_NamedTuple(args, size(ResT), i, j, k)..., T = T_ijk, Told = Told[I...])
    phase_ijk = getindex_phase(phase, i, j, k)

    ResT[i, j, k] = if isNotDirichlet(dirichlet.mask, I...)
        -compute_phase(enthalpy_change, rheology, phase_ijk, args_ijk) * _dt -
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

## 2D KERNELS

@parallel_indices (i, j) function compute_flux!(
        qTx::AbstractArray{_T, 2}, qTy, qTx2, qTy2, T, K, θr_dτ, _di, bc_flux
    ) where {_T}
    nx, ny = size(θr_dτ)

    @inbounds if all((i, j) .≤ size(qTx))
        if i == 1 && !isa(bc_flux.left, Bool)
            qTx[i, j] = qTx2[i, j] = bc_flux.left
        elseif i == size(qTx, 1) && !isa(bc_flux.right, Bool)
            qTx[i, j] = qTx2[i, j] = bc_flux.right
        else
            _dx = @dx((i == 1 || i == nx + 1) ? _di.vertex : _di.center, clamp(i - 1, 1, nx))
            iL = clamp(i - 1, 1, nx)
            iR = clamp(i, 1, nx)
            Kx = (K[iL, j] + K[iR, j]) * 0.5
            θx = (θr_dτ[iL, j] + θr_dτ[iR, j]) * 0.5
            qx = qTx2[i, j] = -Kx * (T[i + 1, j + 1] - T[i, j + 1]) * _dx
            qTx[i, j] = (qTx[i, j] * θx + qx) / (1.0 + θx)
        end
    end

    @inbounds if all((i, j) .≤ size(qTy))
        if j == 1 && !isa(bc_flux.bot, Bool)
            qTy[i, j] = qTy2[i, j] = bc_flux.bot
        elseif j == size(qTy, 2) && !isa(bc_flux.top, Bool)
            qTy[i, j] = qTy2[i, j] = bc_flux.top
        else
            _dy = @dy((j == 1 || j == ny + 1) ? _di.vertex : _di.center, clamp(j - 1, 1, ny))
            jB = clamp(j - 1, 1, ny)
            jT = clamp(j, 1, ny)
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
    ) where {_T}

    nx, ny = size(θr_dτ)

    if all((i, j) .≤ size(qTx))
        if i == 1 && !isa(bc_flux.left, Bool)
            qTx[i, j] = qTx2[i, j] = bc_flux.left
        elseif i == size(qTx, 1) && !isa(bc_flux.right, Bool)
            qTx[i, j] = qTx2[i, j] = bc_flux.right
        else
            iL = clamp(i - 1, 1, nx)
            iR = clamp(i, 1, nx)
            T_ij = (T[i, j + 1] + T[i + 1, j + 1]) * 0.5

            phase_L, phase_R = phase_at_face(phase_ratios_qx, nx, 1, (i, j), (iL, j), (iR, j))
            args_ij = (; getindex_NamedTuple(args, iL, j)..., T = T_ij)
            K1 = compute_phase(compute_conductivity, rheology, phase_L, args_ij)

            args_ij = (; getindex_NamedTuple(args, iR, j)..., T = T_ij)
            K2 = compute_phase(compute_conductivity, rheology, phase_R, args_ij)
            K = (K1 + K2) * 0.5
            θx = (θr_dτ[iL, j] + θr_dτ[iR, j]) * 0.5

            _dx = @dx((i == 1 || i == nx + 1) ? _di.vertex : _di.center, clamp(i - 1, 1, nx))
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
            jB = clamp(j - 1, 1, ny)
            jT = clamp(j, 1, ny)
            T_ij = (T[i + 1, j] + T[i + 1, j + 1]) * 0.5

            phase_B, phase_T = phase_at_face(phase_ratios_qy, ny, 2, (i, j), (i, jB), (i, jT))
            args_ij = (; getindex_NamedTuple(args, i, jB)..., T = T_ij)
            K1 = compute_phase(compute_conductivity, rheology, phase_B, args_ij)

            args_ij = (; getindex_NamedTuple(args, i, jT)..., T = T_ij)
            K2 = compute_phase(compute_conductivity, rheology, phase_T, args_ij)
            K = (K1 + K2) * 0.5
            θy = (θr_dτ[i, jB] + θr_dτ[i, jT]) * 0.5

            _dy = @dy((j == 1 || j == ny + 1) ? _di.vertex : _di.center, clamp(j - 1, 1, ny))
            qy = qTy2[i, j] = -K * (T[i + 1, j + 1] - T[i + 1, j]) * _dy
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
        rheology::NTuple{N, AbstractMaterialParamsStruct},
        phase_ratios_qx::CellArray{C1, C2, C3, C4},
        phase_ratios_qy::CellArray{C1, C2, C3, C4},
        θr_dτ,
        _di,
        args,
        bc_flux,
    ) where {_T, N, C1, C2, C3, C4}
    nx, ny = size(θr_dτ)

    @inline compute_K(phase, args) = fn_ratio(compute_conductivity, rheology, phase, args)

    @inbounds if all((i, j) .≤ size(qTx))
        if i == 1 && !isa(bc_flux.left, Bool)
            qTx[i, j] = qTx2[i, j] = bc_flux.left
        elseif i == size(qTx, 1) && !isa(bc_flux.right, Bool)
            qTx[i, j] = qTx2[i, j] = bc_flux.right
        else
            iL = clamp(i - 1, 1, nx)
            iR = clamp(i, 1, nx)
            T_ij = (T[i, j + 1] + T[i + 1, j + 1]) * 0.5

            phase_L, phase_R = phase_at_face(phase_ratios_qx, nx, 1, (i, j), (iL, j), (iR, j))
            args_ij = (; getindex_NamedTuple(args, iL, j)..., T = T_ij)
            K1 = compute_K(phase_L, args_ij)

            args_ij = (; getindex_NamedTuple(args, iR, j)..., T = T_ij)
            K2 = compute_K(phase_R, args_ij)
            K = (K1 + K2) * 0.5
            θx = (θr_dτ[iL, j] + θr_dτ[iR, j]) * 0.5

            _dx = @dx((i == 1 || i == nx + 1) ? _di.vertex : _di.center, clamp(i - 1, 1, nx))
            qx = qTx2[i, j] = -K * (T[i + 1, j + 1] - T[i, j + 1]) * _dx
            qTx[i, j] = (qTx[i, j] * θx + qx) / (1.0 + θx)
        end
    end

    @inbounds if all((i, j) .≤ size(qTy))
        if j == 1 && !isa(bc_flux.bot, Bool)
            qTy[i, j] = qTy2[i, j] = bc_flux.bot
        elseif j == size(qTy, 2) && !isa(bc_flux.top, Bool)
            qTy[i, j] = qTy2[i, j] = bc_flux.top
        else
            jB = clamp(j - 1, 1, ny)
            jT = clamp(j, 1, ny)
            T_ij = (T[i + 1, j] + T[i + 1, j + 1]) * 0.5

            phase_B, phase_T = phase_at_face(phase_ratios_qy, ny, 2, (i, j), (i, jB), (i, jT))
            args_ij = (; getindex_NamedTuple(args, i, jB)..., T = T_ij)
            K1 = compute_K(phase_B, args_ij)

            args_ij = (; getindex_NamedTuple(args, i, jT)..., T = T_ij)
            K2 = compute_K(phase_T, args_ij)
            K = (K1 + K2) * 0.5
            θy = (θr_dτ[i, jB] + θr_dτ[i, jT]) * 0.5

            _dy = @dy((j == 1 || j == ny + 1) ? _di.vertex : _di.center, clamp(j - 1, 1, ny))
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
        args_ij = (; getindex_NamedTuple(args, i, j)..., T = T_ij)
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
    ) where {_T}
    _dx = @dx(_di_vertex, i)
    _dy = @dy(_di_vertex, j)

    T_ij = T[i + 1, j + 1]
    args_ij = (; getindex_NamedTuple(args, i, j)..., T = T_ij)
    phase_ij = getindex_phase(phase, i, j)
    ρCp = compute_ρCp(rheology, phase_ij, args_ij)

    I1 = i + 1, j + 1
    ResT[i, j] = if isNotDirichlet(dirichlet.mask, I1...)
        -ρCp * (T[I1...] - Told[I1...]) * _dt -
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
        ΔE,
        c,
        formulation::Val{true},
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
        formulation::Val{true},
    ) where {_T}
    _dx = @dx(_di_vertex, i)
    _dy = @dy(_di_vertex, j)

    I1 = i + 1, j + 1
    T_ij = T[I1...]
    args_ij = (; getindex_NamedTuple(args, size(ResT), i, j)..., T = T_ij, Told = Told[I1...])
    phase_ij = getindex_phase(phase, i, j)

    ResT[i, j] = if isNotDirichlet(dirichlet.mask, I1...)
        -compute_phase(enthalpy_change, rheology, phase_ij, args_ij) * _dt -
            ((qTx2[i + 1, j] - qTx2[i, j]) * _dx + (qTy2[i, j + 1] - qTy2[i, j]) * _dy) +
            compute_radioactive_heating(rheology, phase_ij) +
            H[i, j] +
            shear_heating[i, j] +
            adiabatic[i, j] * T_ij
    else
        zero(_T)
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
        formulation = Val(false),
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
        formulation_kernel_args(formulation, thermal)...,
    )
end

"""
    thermal_residual!(thermal, rheology, phase, dirichlet, _dt, _di, ni, args, formulation)

Launch the residual kernel of the heat equation in the given formulation, writing
`thermal.ResT` from the unrelaxed fluxes `thermal.qTx2`, `thermal.qTy2` (and `thermal.qTz2`).
"""
function thermal_residual!(
        thermal, rheology, phase, dirichlet, _dt, _di, ni, args, formulation::F
    ) where {F}
    return @parallel (@idx ni...) check_res!(
        thermal.ResT,
        thermal.T,
        thermal.Told,
        @qT2(thermal)...,
        thermal.H,
        thermal.shear_heating,
        thermal.adiabatic,
        rheology,
        phase,
        dirichlet,
        _dt,
        _di,
        args,
        formulation_kernel_args(formulation)...,
    )
end

# The temperature kernels take no formulation argument; the enthalpy kernels dispatch on it.
@inline formulation_kernel_args(::Val{false}) = ()
@inline formulation_kernel_args(formulation::Val{true}) = (formulation,)
# The enthalpy update reads ΔE and the capacity written by `update_pt_thermal_arrays!`.
@inline formulation_kernel_args(::Val{false}, thermal) = ()
@inline formulation_kernel_args(formulation::Val{true}, thermal) = (thermal.ΔE, thermal.capacity, formulation)

# u ∂P/∂x along dimension `d` at a cell center: the mean of the two face velocities times the
# pressure difference of the neighboring cells, one-sided at the boundary of the local array.
@inline function advected_pressure(
        d::Int, V, P, xc, I::NTuple{N, Integer}
    ) where {N}
    e = ntuple(n -> Int(n == d), Val(N))
    # velocities have ghost layers in the transverse directions only
    Iv = I .+ 1 .- e
    u = (V[Iv...] + V[(Iv .+ e)...]) * 0.5
    lo, hi = max(I[d] - 1, 1), min(I[d] + 1, size(P, d))
    IL = ntuple(n -> n == d ? lo : I[n], Val(N))
    IR = ntuple(n -> n == d ? hi : I[n], Val(N))
    return u * (P[IR...] - P[IL...]) / (xc[hi] - xc[lo])
end

@parallel_indices (I...) function adiabatic_heating(
        A, V::NTuple{N}, P, P0, rheology, phases, _dt, xci
    ) where {N}
    α = compute_α(rheology, getindex_phase(phases, I...))
    u∇P = sum(ntuple(d -> advected_pressure(d, V[d], P, xci[d], I), Val(N)))
    A[I...] = ((P[I...] - P0[I...]) * _dt + u∇P) * α
    return nothing
end

"""
    adiabatic_heating!(thermal, stokes, rheology, phases, _dt, xci)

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
- `xci`: cell-center coordinates, one vector per dimension (`grid.xci`). The pressure
  gradient uses centered differences, one-sided at the boundary of the local array.
"""
function adiabatic_heating!(thermal, stokes, rheology, phases, _dt, xci)
    idx = @idx size(stokes.P)
    return @parallel idx adiabatic_heating(
        thermal.adiabatic, @velocity(stokes), stokes.P, stokes.P0, rheology, phases, _dt, xci
    )
end

@inline adiabatic_heating!(thermal, ::Nothing, ::Vararg{Any, N}) where {N} = nothing
