# 2D kernel
@parallel_indices (I...) function update_stresses_center_vertex!(
        pass::Val{S},         # :vertex or :center (`STRESS_PASSES_2D`)
        ε::NTuple{3, T},      # normal components @ centers; shear components @ vertices
        ε_pl::NTuple{3},      # whole Voigt tensor @ centers
        EII,                  # accumulated plastic strain rate @ centers
        ε_vol_pl::AbstractArray, # volumetric plastic strain @ centers
        τ::NTuple{3},         # whole Voigt tensor @ centers
        τshear_v::NTuple{1},  # shear tensor components @ vertices
        τ_o::NTuple{3},
        τshear_ov::NTuple{1}, # shear tensor components @ vertices
        Pr,
        Pr_c,
        Pf,
        η,
        λ,
        λv,
        τII,
        η_vep,
        relλ,
        dt,
        θ_dτ,
        rheology,
        phase_center,
        phase_vertex,
        ϕ::JustRelax.RockRatio,
        air_phase,
    ) where {S, T}
    τxyv = τshear_v[1]
    τxyv_old = τshear_ov[1]
    ni = size(Pr)
    Ic = clamped_indices(ni, I...)

    @inbounds if S === :vertex && isvalid_v(ϕ, I...)
        # interpolate to ith vertex
        Pv_ij = av_clamped(Pr, Ic...)
        Pfv_ij = sample_Pf(Pf, av_clamped, Pv_ij, Ic...)
        εxxv_ij = av_clamped(ε[1], Ic...)
        εyyv_ij = av_clamped(ε[2], Ic...)
        τxxv_ij = av_clamped(τ[1], Ic...)
        τyyv_ij = av_clamped(τ[2], Ic...)
        τxxv_old_ij = av_clamped(τ_o[1], Ic...)
        τyyv_old_ij = av_clamped(τ_o[2], Ic...)
        EIIv_ij = av_clamped(EII, Ic...)

        ## vertex
        phase = viscosity_phase_ratio(air_phase, phase_vertex[I...])
        is_pl, _, _, _, _, η_regv = plastic_params_phase(rheology, EIIv_ij, phase)
        _Gvdt = inv(fn_ratio(get_shear_modulus, rheology, phase) * dt)
        Kv = fn_ratio(get_bulk_modulus, rheology, phase)
        ηv_ij = harm_clamped(η, Ic...)
        dτ_rv = inv(θ_dτ + ηv_ij * _Gvdt + 1.0)

        # stress increments @ vertex
        dτxxv = compute_stress_increment(τxxv_ij, τxxv_old_ij, ηv_ij, εxxv_ij, _Gvdt, dτ_rv)
        dτyyv = compute_stress_increment(τyyv_ij, τyyv_old_ij, ηv_ij, εyyv_ij, _Gvdt, dτ_rv)
        dτxyv = compute_stress_increment(
            τxyv[I...], τxyv_old[I...], ηv_ij, ε[3][I...], _Gvdt, dτ_rv
        )
        τijv = τxxv_ij, τyyv_ij, τxyv[I...]
        dτijv = dτxxv, dτyyv, dτxyv

        # Solve the cap return map; retain the analytical DP correction.
        λv[I...], dQdτijv, dQdPv = plastic_correction(
            rheology, phase, τijv .+ dτijv, Pv_ij, EIIv_ij,
            ηv_ij * dτ_rv, Kv * dt, η_regv, λv[I...], relλ, is_pl; Pf = Pfv_ij,
        )

        if !iszero(λv[I...])
            εij_plv = λv[I...] * dQdτijv[3]
            τxyv[I...] += @muladd dτxyv - 2.0 * ηv_ij * εij_plv * dτ_rv
            ε_pl[3][I...] = εij_plv
        else
            # stress correction @ vertex
            τxyv[I...] += dτxyv
            ε_pl[3][I...] = 0.0
        end
    elseif S === :vertex
        τxyv[I...] = zero(eltype(T))
        ε_pl[3][I...] = zero(eltype(T))
    end

    ## center
    if S === :center && all(I .≤ ni)
        @inbounds if isvalid_c(ϕ, I...)
            # Material properties
            phase = viscosity_phase_ratio(air_phase, @inbounds phase_center[I...])
            _Gdt = inv(fn_ratio(get_shear_modulus, rheology, phase) * dt)
            EII_ij = @inbounds EII[I...]
            is_pl, _, _, _, _, η_reg = plastic_params_phase(rheology, EII_ij, phase)
            K = fn_ratio(get_bulk_modulus, rheology, phase)
            ηij = η[I...]
            dτ_r = inv(θ_dτ + ηij * _Gdt + 1.0)

            # cache strain rates for center calculations
            τij, τij_o, εij, εij_pl = cache_tensors(τ, τ_o, ε, ε_pl, I...)

            # stress increments @ center
            dτij = compute_stress_increment(τij, τij_o, ηij, εij, _Gdt, dτ_r)
            τII_ij = second_invariant(dτij .+ τij)

            # Solve the cap return map; retain the analytical DP correction.
            λ[I...], dQdτij, dQdP = plastic_correction(
                rheology, phase, τij .+ dτij, Pr[I...], EII_ij,
                ηij * dτ_r, K * dt, η_reg, λ[I...], relλ, is_pl; Pf = sample_Pf(Pf, getindex, Pr[I...], I...),
            )

            τII_ij = if !iszero(λ[I...])
                εij_pl = λ[I...] .* dQdτij
                dτij = @muladd @. dτij - 2.0 * ηij * εij_pl * dτ_r
                τij = dτij .+ τij

                # volumetric plastic strain rate (accumulated by accumulate_vol!)
                ε_vol_pl[I...] = -λ[I...] * dQdP

                Base.@nexprs 3 i -> begin
                    @inbounds τ[i][I...] = τij[i]
                end
                Base.@nexprs 2 i -> begin
                    @inbounds ε_pl[i][I...] = εij_pl[i]
                end
                τII_ij = second_invariant(τij)
            else
                # stress correction @ center
                ε_vol_pl[I...] = 0.0
                Base.@nexprs 3 i -> begin
                    τ[i][I...] = dτij[i] + τij[i]
                end
                Base.@nexprs 2 i -> begin
                    @inbounds ε_pl[i][I...] = 0.0
                end
                τII_ij
            end
            @inbounds τII[I...] = τII_ij
            @inbounds η_vep[I...] = effective_viscosity(τII_ij, second_invariant(εij), ηij)
            @inbounds Pr_c[I...] = Pr[I...] - (isinf(K * dt) ? 0.0 : K * dt * λ[I...] * dQdP)
        else
            Pr_c[I...] = zero(eltype(T))
            η_vep[I...] = zero(eltype(T))
            ε_vol_pl[I...] = zero(eltype(T))
            Base.@nexprs 3 i -> begin
                τ[i][I...] = zero(eltype(T))
            end
            # ε_pl[3] (xy) is vertex-located and shared with the vertex block above, which
            # indexes it at the same `I`; only the center components (xx, yy) belong here.
            Base.@nexprs 2 i -> begin
                ε_pl[i][I...] = zero(eltype(T))
            end
        end
    end

    return nothing
end

# 3D kernel
@parallel_indices (I...) function update_stresses_center_vertex!(
        pass::Val{S},         # :yz, :xz, :xy or :center (`STRESS_PASSES_3D`)
        ε::NTuple{6, T},      # normal components @ centers; shear components @ vertices
        ε_pl::NTuple{6},      # whole Voigt tensor @ centers
        EII,                  # accumulated plastic strain rate @ centers
        ε_vol_pl::AbstractArray, # volumetric plastic strain @ centers
        τ::NTuple{6},         # whole Voigt tensor @ centers
        τshear_v::NTuple{3},  # shear tensor components @ vertices
        τ_o::NTuple{6},
        τshear_ov::NTuple{3}, # shear tensor components @ vertices
        Pr,
        Pr_c,
        Pf,
        η,
        λ,
        λv::NTuple{3},
        τII,
        η_vep,
        relλ,
        dt,
        θ_dτ,
        rheology,
        phase_center,
        phase_xy,
        phase_yz,
        phase_xz,
        ϕ::JustRelax.RockRatio,
        air_phase,
    ) where {S, T}
    τyzv, τxzv, τxyv = τshear_v
    τyzv_old, τxzv_old, τxyv_old = τshear_ov

    ni = size(Pr)
    Ic = clamped_indices(ni, I...)

    ## yz
    if S === :yz && all(I .≤ size(ε[4])) && isvalid_yz(ϕ, I...)
        # interpolate to ith vertex
        ηv_ij = harm_clamped_yz(η, Ic...)
        Pv_ij = av_clamped_yz(Pr, Ic...)
        Pfv_ij = sample_Pf(Pf, av_clamped_yz, Pv_ij, Ic...)
        EIIv_ij = av_clamped_yz(EII, Ic...)
        εxxv_ij = av_clamped_yz(ε[1], Ic...)
        εyyv_ij = av_clamped_yz(ε[2], Ic...)
        εzzv_ij = av_clamped_yz(ε[3], Ic...)
        εyzv_ij = ε[4][I...]
        εxzv_ij = av_clamped_yz_y(ε[5], Ic...)
        εxyv_ij = av_clamped_yz_z(ε[6], Ic...)

        τxxv_ij = av_clamped_yz(τ[1], Ic...)
        τyyv_ij = av_clamped_yz(τ[2], Ic...)
        τzzv_ij = av_clamped_yz(τ[3], Ic...)
        τyzv_ij = τyzv[I...]
        τxzv_ij = av_clamped_yz_y(τxzv, Ic...)
        τxyv_ij = av_clamped_yz_z(τxyv, Ic...)

        τxxv_old_ij = av_clamped_yz(τ_o[1], Ic...)
        τyyv_old_ij = av_clamped_yz(τ_o[2], Ic...)
        τzzv_old_ij = av_clamped_yz(τ_o[3], Ic...)
        τyzv_old_ij = τyzv_old[I...]
        τxzv_old_ij = av_clamped_yz_y(τxzv_old, Ic...)
        τxyv_old_ij = av_clamped_yz_z(τxyv_old, Ic...)

        # vertex parameters
        phase = viscosity_phase_ratio(air_phase, @inbounds phase_yz[I...])
        is_pl, _, _, _, _, η_regv = plastic_params_phase(rheology, EIIv_ij, phase)
        _Gvdt = inv(fn_ratio(get_shear_modulus, rheology, phase) * dt)
        Kv = fn_ratio(get_bulk_modulus, rheology, phase)
        dτ_rv = inv(θ_dτ + ηv_ij * _Gvdt + 1.0)

        # stress increments @ vertex
        dτxxv = compute_stress_increment(τxxv_ij, τxxv_old_ij, ηv_ij, εxxv_ij, _Gvdt, dτ_rv)
        dτyyv = compute_stress_increment(τyyv_ij, τyyv_old_ij, ηv_ij, εyyv_ij, _Gvdt, dτ_rv)
        dτzzv = compute_stress_increment(τzzv_ij, τzzv_old_ij, ηv_ij, εzzv_ij, _Gvdt, dτ_rv)
        dτyzv = compute_stress_increment(τyzv_ij, τyzv_old_ij, ηv_ij, εyzv_ij, _Gvdt, dτ_rv)
        dτxzv = compute_stress_increment(τxzv_ij, τxzv_old_ij, ηv_ij, εxzv_ij, _Gvdt, dτ_rv)
        dτxyv = compute_stress_increment(τxyv_ij, τxyv_old_ij, ηv_ij, εxyv_ij, _Gvdt, dτ_rv)

        dτijv = dτxxv, dτyyv, dτzzv, dτyzv, dτxzv, dτxyv
        τijv = τxxv_ij, τyyv_ij, τzzv_ij, τyzv_ij, τxzv_ij, τxyv_ij
        # Unused, but deleting this line makes the 3D kernel about 1.5% slower on CPU; keep it.
        τIIv_ij = second_invariant(τijv .+ dτijv)

        # Solve the cap return map; retain the analytical DP correction.
        λv[1][I...], dQdτijv, dQdPv = plastic_correction(
            rheology, phase, τijv .+ dτijv, Pv_ij, EIIv_ij,
            ηv_ij * dτ_rv, Kv * dt, η_regv, λv[1][I...], relλ, is_pl; Pf = Pfv_ij,
        )

        if !iszero(λv[1][I...])
            ε_plyzv_ij = λv[1][I...] * dQdτijv[4]   # slot 4 = yz
            τyzv[I...] += @muladd dτyzv - 2.0 * ηv_ij * ε_plyzv_ij * dτ_rv
            ε_pl[4][I...] = ε_plyzv_ij
        else
            # stress correction @ vertex
            τyzv[I...] += dτyzv
            ε_pl[4][I...] = 0.0
        end
    elseif S === :yz
        if all(I .≤ size(τyzv))
            τyzv[I...] = zero(eltype(T))
            ε_pl[4][I...] = zero(eltype(T))
        end
    end

    ## xz
    if S === :xz && all(I .≤ size(ε[5])) && isvalid_xz(ϕ, I...)
        # interpolate to ith vertex
        ηv_ij = harm_clamped_xz(η, Ic...)
        EIIv_ij = av_clamped_xz(EII, Ic...)
        Pv_ij = av_clamped_xz(Pr, Ic...)
        Pfv_ij = sample_Pf(Pf, av_clamped_xz, Pv_ij, Ic...)
        εxxv_ij = av_clamped_xz(ε[1], Ic...)
        εyyv_ij = av_clamped_xz(ε[2], Ic...)
        εzzv_ij = av_clamped_xz(ε[3], Ic...)
        εyzv_ij = av_clamped_xz_x(ε[4], Ic...)
        εxzv_ij = ε[5][I...]
        εxyv_ij = av_clamped_xz_z(ε[6], Ic...)
        τxxv_ij = av_clamped_xz(τ[1], Ic...)
        τyyv_ij = av_clamped_xz(τ[2], Ic...)
        τzzv_ij = av_clamped_xz(τ[3], Ic...)
        τyzv_ij = av_clamped_xz_x(τyzv, Ic...)
        τxzv_ij = τxzv[I...]
        τxyv_ij = av_clamped_xz_z(τxyv, Ic...)
        τxxv_old_ij = av_clamped_xz(τ_o[1], Ic...)
        τyyv_old_ij = av_clamped_xz(τ_o[2], Ic...)
        τzzv_old_ij = av_clamped_xz(τ_o[3], Ic...)
        τyzv_old_ij = av_clamped_xz_x(τyzv_old, Ic...)
        τxzv_old_ij = τxzv_old[I...]
        τxyv_old_ij = av_clamped_xz_z(τxyv_old, Ic...)

        # vertex parameters
        phase = viscosity_phase_ratio(air_phase, @inbounds phase_xz[I...])
        is_pl, _, _, _, _, η_regv = plastic_params_phase(rheology, EIIv_ij, phase)
        _Gvdt = inv(fn_ratio(get_shear_modulus, rheology, phase) * dt)
        Kv = fn_ratio(get_bulk_modulus, rheology, phase)
        dτ_rv = inv(θ_dτ + ηv_ij * _Gvdt + 1.0)

        # stress increments @ vertex
        dτxxv = compute_stress_increment(τxxv_ij, τxxv_old_ij, ηv_ij, εxxv_ij, _Gvdt, dτ_rv)
        dτyyv = compute_stress_increment(τyyv_ij, τyyv_old_ij, ηv_ij, εyyv_ij, _Gvdt, dτ_rv)
        dτzzv = compute_stress_increment(τzzv_ij, τzzv_old_ij, ηv_ij, εzzv_ij, _Gvdt, dτ_rv)
        dτyzv = compute_stress_increment(τyzv_ij, τyzv_old_ij, ηv_ij, εyzv_ij, _Gvdt, dτ_rv)
        dτxzv = compute_stress_increment(τxzv_ij, τxzv_old_ij, ηv_ij, εxzv_ij, _Gvdt, dτ_rv)
        dτxyv = compute_stress_increment(τxyv_ij, τxyv_old_ij, ηv_ij, εxyv_ij, _Gvdt, dτ_rv)

        dτijv = dτxxv, dτyyv, dτzzv, dτyzv, dτxzv, dτxyv
        τijv = τxxv_ij, τyyv_ij, τzzv_ij, τyzv_ij, τxzv_ij, τxyv_ij
        # Unused, but deleting this line makes the 3D kernel about 1.5% slower on CPU; keep it.
        τIIv_ij = second_invariant(τijv .+ dτijv)

        # Solve the cap return map; retain the analytical DP correction.
        λv[2][I...], dQdτijv, dQdPv = plastic_correction(
            rheology, phase, τijv .+ dτijv, Pv_ij, EIIv_ij,
            ηv_ij * dτ_rv, Kv * dt, η_regv, λv[2][I...], relλ, is_pl; Pf = Pfv_ij,
        )

        if !iszero(λv[2][I...])
            ε_plxzv_ij = λv[2][I...] * dQdτijv[5]   # slot 5 = xz
            τxzv[I...] += @muladd dτxzv - 2.0 * ηv_ij * ε_plxzv_ij * dτ_rv
            ε_pl[5][I...] = ε_plxzv_ij
        else
            # stress correction @ vertex
            τxzv[I...] += dτxzv
            ε_pl[5][I...] = 0.0
        end
    elseif S === :xz
        if all(I .≤ size(τxzv))
            τxzv[I...] = zero(eltype(T))
            ε_pl[5][I...] = zero(eltype(T))
        end
    end

    ## xy
    if S === :xy && all(I .≤ size(ε[6])) && isvalid_xy(ϕ, I...)
        # interpolate to ith vertex
        ηv_ij = harm_clamped_xy(η, Ic...)
        EIIv_ij = av_clamped_xy(EII, Ic...)
        Pv_ij = av_clamped_xy(Pr, Ic...)
        Pfv_ij = sample_Pf(Pf, av_clamped_xy, Pv_ij, Ic...)
        εxxv_ij = av_clamped_xy(ε[1], Ic...)
        εyyv_ij = av_clamped_xy(ε[2], Ic...)
        εzzv_ij = av_clamped_xy(ε[3], Ic...)
        εyzv_ij = av_clamped_xy_x(ε[4], Ic...)
        εxzv_ij = av_clamped_xy_y(ε[5], Ic...)
        εxyv_ij = ε[6][I...]

        τxxv_ij = av_clamped_xy(τ[1], Ic...)
        τyyv_ij = av_clamped_xy(τ[2], Ic...)
        τzzv_ij = av_clamped_xy(τ[3], Ic...)
        τyzv_ij = av_clamped_xy_x(τyzv, Ic...)
        τxzv_ij = av_clamped_xy_y(τxzv, Ic...)
        τxyv_ij = τxyv[I...]

        τxxv_old_ij = av_clamped_xy(τ_o[1], Ic...)
        τyyv_old_ij = av_clamped_xy(τ_o[2], Ic...)
        τzzv_old_ij = av_clamped_xy(τ_o[3], Ic...)
        τyzv_old_ij = av_clamped_xy_x(τyzv_old, Ic...)
        τxzv_old_ij = av_clamped_xy_y(τxzv_old, Ic...)
        τxyv_old_ij = τxyv_old[I...]

        # vertex parameters
        phase = viscosity_phase_ratio(air_phase, @inbounds phase_xy[I...])
        is_pl, _, _, _, _, η_regv = plastic_params_phase(rheology, EIIv_ij, phase)
        _Gvdt = inv(fn_ratio(get_shear_modulus, rheology, phase) * dt)
        Kv = fn_ratio(get_bulk_modulus, rheology, phase)
        dτ_rv = inv(θ_dτ + ηv_ij * _Gvdt + 1.0)

        # stress increments @ vertex
        dτxxv = compute_stress_increment(τxxv_ij, τxxv_old_ij, ηv_ij, εxxv_ij, _Gvdt, dτ_rv)
        dτyyv = compute_stress_increment(τyyv_ij, τyyv_old_ij, ηv_ij, εyyv_ij, _Gvdt, dτ_rv)
        dτzzv = compute_stress_increment(τzzv_ij, τzzv_old_ij, ηv_ij, εzzv_ij, _Gvdt, dτ_rv)
        dτyzv = compute_stress_increment(τyzv_ij, τyzv_old_ij, ηv_ij, εyzv_ij, _Gvdt, dτ_rv)
        dτxzv = compute_stress_increment(τxzv_ij, τxzv_old_ij, ηv_ij, εxzv_ij, _Gvdt, dτ_rv)
        dτxyv = compute_stress_increment(τxyv_ij, τxyv_old_ij, ηv_ij, εxyv_ij, _Gvdt, dτ_rv)
        dτijv = dτxxv, dτyyv, dτzzv, dτyzv, dτxzv, dτxyv
        τijv = τxxv_ij, τyyv_ij, τzzv_ij, τyzv_ij, τxzv_ij, τxyv_ij
        # Unused, but deleting this line makes the 3D kernel about 1.5% slower on CPU; keep it.
        τIIv_ij = second_invariant(τijv .+ dτijv)

        # Solve the cap return map; retain the analytical DP correction.
        λv[3][I...], dQdτijv, dQdPv = plastic_correction(
            rheology, phase, τijv .+ dτijv, Pv_ij, EIIv_ij,
            ηv_ij * dτ_rv, Kv * dt, η_regv, λv[3][I...], relλ, is_pl; Pf = Pfv_ij,
        )

        if !iszero(λv[3][I...])
            ε_plxyv_ij = λv[3][I...] * dQdτijv[6]   # slot 6 = xy
            τxyv[I...] += @muladd dτxyv - 2.0 * ηv_ij * ε_plxyv_ij * dτ_rv
            ε_pl[6][I...] = ε_plxyv_ij
        else
            # stress correction @ vertex
            τxyv[I...] += dτxyv
            ε_pl[6][I...] = 0.0
        end
    elseif S === :xy
        if all(I .≤ size(τxyv))
            τxyv[I...] = zero(eltype(T))
            ε_pl[6][I...] = zero(eltype(T))
        end
    end

    ## center
    if S === :center && all(I .≤ ni) && isvalid_c(ϕ, I...)
        # Material properties
        phase = viscosity_phase_ratio(air_phase, @inbounds phase_center[I...])
        _Gdt = inv(fn_ratio(get_shear_modulus, rheology, phase) * dt)
        EII_ij = @inbounds EII[I...]
        is_pl, _, _, _, _, η_reg = plastic_params_phase(rheology, EII_ij, phase)
        K = fn_ratio(get_bulk_modulus, rheology, phase)
        ηij = η[I...]
        dτ_r = inv(θ_dτ + ηij * _Gdt + 1.0)

        # cache strain rates for center calculations
        τij, τij_o, εij, εij_pl = cache_tensors(τ, τ_o, ε, ε_pl, I...)

        # Unused, but deleting these lines makes the 3D kernel about 1.5% slower on CPU; keep them.
        εij_ve = @. εij + 0.5 * τij_o * _Gdt
        εII_ve = second_invariant(εij_ve)

        # stress increments @ center
        dτij = compute_stress_increment(τij, τij_o, ηij, εij, _Gdt, dτ_r)
        τII_ij = second_invariant(dτij .+ τij)

        # Solve the cap return map; retain the analytical DP correction.
        λ[I...], dQdτij, dQdP = plastic_correction(
            rheology, phase, τij .+ dτij, Pr[I...], EII_ij,
            ηij * dτ_r, K * dt, η_reg, λ[I...], relλ, is_pl; Pf = sample_Pf(Pf, getindex, Pr[I...], I...),
        )

        if !iszero(λ[I...])
            εij_pl = λ[I...] .* dQdτij
            dτij = @. dτij - 2.0 * ηij * εij_pl * dτ_r
            τij = dτij .+ τij

            # volumetric plastic strain rate (accumulated by accumulate_vol!)
            ε_vol_pl[I...] = -λ[I...] * dQdP

            Base.@nexprs 6 i -> begin
                @inbounds τ[i][I...] = τij[i]
            end
            Base.@nexprs 3 i -> begin
                @inbounds ε_pl[i][I...] = εij_pl[i]
            end
            τII[I...] = τII_ij = second_invariant(τij)
        else
            # stress correction @ center
            ε_vol_pl[I...] = 0.0
            Base.@nexprs 6 i -> begin
                @inbounds τ[i][I...] = dτij[i] .+ τij[i]
            end
            Base.@nexprs 3 i -> begin
                @inbounds ε_pl[i][I...] = 0.0
            end
            τII[I...] = τII_ij
        end
        η_vep[I...] = effective_viscosity(τII_ij, second_invariant(εij), ηij)
        # augmented pressure: -K dt λ dQdP  (≡ K dt λ sinψ for DP)
        Pr_c[I...] = Pr[I...] - (isinf(K * dt) ? 0.0 : K * dt * λ[I...] * dQdP)
    elseif S === :center
        if all(I .≤ ni)
            Pr_c[I...] = zero(eltype(T))
            η_vep[I...] = zero(eltype(T))
            ε_vol_pl[I...] = zero(eltype(T))
            Base.@nexprs 6 i -> begin
                τ[i][I...] = zero(eltype(T))
            end
            # ε_pl[4:6] (yz, xz, xy) are edge-located and shared with the yz/xz/xy blocks
            # above, which index them at the same `I`; only the center components (xx, yy,
            # zz) belong to this branch.
            Base.@nexprs 3 i -> begin
                ε_pl[i][I...] = zero(eltype(T))
            end
        end
    end

    return nothing
end

## 2D with strain increment
@parallel_indices (I...) function update_stresses_center_vertex!(
        pass::Val{S},         # :vertex or :center (`STRESS_PASSES_2D`)
        ε::NTuple{3, T},      # normal components @ centers; shear components @ vertices
        Δε::NTuple{3},
        ε_pl::NTuple{3},      # whole Voigt tensor @ centers
        EII,                  # accumulated plastic strain rate @ centers
        ε_vol_pl::AbstractArray, # volumetric plastic strain @ centers
        τ::NTuple{3},         # whole Voigt tensor @ centers
        τshear_v::NTuple{1},  # shear tensor components @ vertices
        τ_o::NTuple{3},
        τshear_ov::NTuple{1}, # shear tensor components @ vertices
        Pr,
        Pr_c,
        Pf,
        η,
        λ,
        λv,
        τII,
        η_vep,
        relλ,
        dt,
        θ_dτ,
        rheology,
        phase_center,
        phase_vertex,
        ϕ::JustRelax.RockRatio,
        air_phase,
    ) where {S, T}
    τxyv = τshear_v[1]
    τxyv_old = τshear_ov[1]
    ni = size(Pr)
    Ic = clamped_indices(ni, I...)

    if S === :vertex && isvalid_v(ϕ, I...)
        # interpolate to ith vertex
        Pv_ij = av_clamped(Pr, Ic...)
        Pfv_ij = sample_Pf(Pf, av_clamped, Pv_ij, Ic...)
        εxxv_ij = av_clamped(ε[1], Ic...)
        εyyv_ij = av_clamped(ε[2], Ic...)
        Δεxxv_ij = av_clamped(Δε[1], Ic...)
        Δεyyv_ij = av_clamped(Δε[2], Ic...)
        τxxv_ij = av_clamped(τ[1], Ic...)
        τyyv_ij = av_clamped(τ[2], Ic...)
        τxxv_old_ij = av_clamped(τ_o[1], Ic...)
        τyyv_old_ij = av_clamped(τ_o[2], Ic...)
        EIIv_ij = av_clamped(EII, Ic...)

        ## vertex
        phase = viscosity_phase_ratio(air_phase, @inbounds phase_vertex[I...])
        is_pl, _, _, _, _, η_regv = plastic_params_phase(rheology, EIIv_ij, phase)
        _Gv = inv(fn_ratio(get_shear_modulus, rheology, phase))
        Kv = fn_ratio(get_bulk_modulus, rheology, phase)
        ηv_ij = harm_clamped(η, Ic...)
        dτ_rv = inv(θ_dτ * dt + ηv_ij * _Gv + dt)

        # stress increments @ vertex
        dτxxv = compute_stress_increment(τxxv_ij, τxxv_old_ij, ηv_ij, Δεxxv_ij, _Gv, dτ_rv, dt)
        dτyyv = compute_stress_increment(τyyv_ij, τyyv_old_ij, ηv_ij, Δεyyv_ij, _Gv, dτ_rv, dt)
        dτxyv = compute_stress_increment(
            τxyv[I...], τxyv_old[I...], ηv_ij, Δε[3][I...], _Gv, dτ_rv, dt
        )
        τijv = τxxv_ij, τyyv_ij, τxyv[I...]
        dτijv = dτxxv, dτyyv, dτxyv

        # Solve the cap return map; retain the analytical DP correction.
        λv[I...], dQdτijv, dQdPv = plastic_correction(
            rheology, phase, τijv .+ dτijv, Pv_ij, EIIv_ij,
            ηv_ij * dτ_rv * dt, Kv * dt, η_regv, λv[I...], relλ, is_pl; Pf = Pfv_ij,
        )

        if !iszero(λv[I...])
            εij_pl = λv[I...] * dQdτijv[3]   # slot 3 = xy
            τxyv[I...] += @muladd dτxyv - 2.0 * ηv_ij * dt * εij_pl * dτ_rv
            ε_pl[3][I...] = εij_pl
        else
            # stress correction @ vertex
            τxyv[I...] += dτxyv
            ε_pl[3][I...] = 0.0
        end
    elseif S === :vertex
        τxyv[I...] = zero(eltype(T))
        ε_pl[3][I...] = zero(eltype(T))
    end

    ## center
    if S === :center && all(I .≤ ni)
        if isvalid_c(ϕ, I...)
            # Material properties
            phase = viscosity_phase_ratio(air_phase, @inbounds phase_center[I...])
            _G = inv(fn_ratio(get_shear_modulus, rheology, phase))
            EII_ij = @inbounds EII[I...]
            is_pl, _, _, _, _, η_reg = plastic_params_phase(rheology, EII_ij, phase)
            K = fn_ratio(get_bulk_modulus, rheology, phase)
            ηij = η[I...]
            dτ_r = 1.0 / (θ_dτ * dt + ηij * _G + dt)

            # cache strain rates for center calculations
            τij, τij_o, εij, εij_pl, Δεij = cache_tensors(τ, τ_o, ε, ε_pl, Δε, I...)

            # stress increments @ center
            dτij = compute_stress_increment(τij, τij_o, ηij, Δεij, _G, dτ_r, dt)
            τII_ij = second_invariant(dτij .+ τij)

            # Solve the cap return map; retain the analytical DP correction.
            λ[I...], dQdτij, dQdP = plastic_correction(
                rheology, phase, τij .+ dτij, Pr[I...], EII_ij,
                ηij * dτ_r * dt, K * dt, η_reg, λ[I...], relλ, is_pl; Pf = sample_Pf(Pf, getindex, Pr[I...], I...),
            )

            τII_ij = if !iszero(λ[I...])
                εij_pl = λ[I...] .* dQdτij
                # the strain-increment form carries dt, as the vertex kernel above and
                # the non-variational counterpart do; without it the correction does not
                # match the compliance the multiplier was solved with
                c_pl = 2.0 * ηij * dt * dτ_r
                dτij = @muladd @. dτij - c_pl * εij_pl
                τij = dτij .+ τij

                # volumetric plastic strain rate (accumulated by accumulate_vol!)
                ε_vol_pl[I...] = -λ[I...] * dQdP

                Base.@nexprs 3 i -> begin
                    @inbounds τ[i][I...] = τij[i]
                end
                Base.@nexprs 2 i -> begin
                    @inbounds ε_pl[i][I...] = εij_pl[i]
                end
                τII_ij = second_invariant(τij)
            else
                # stress correction @ center
                ε_vol_pl[I...] = 0.0
                Base.@nexprs 3 i -> begin
                    @inbounds τ[i][I...] = dτij[i] .+ τij[i]
                end
                Base.@nexprs 2 i -> begin
                    @inbounds ε_pl[i][I...] = 0.0
                end
                τII_ij
            end
            @inbounds τII[I...] = τII_ij
            @inbounds η_vep[I...] = effective_viscosity(τII_ij, second_invariant(εij), ηij)
            # augmented pressure: -K dt λ dQdP  (≡ K dt λ sinψ for DP)
            @inbounds Pr_c[I...] = Pr[I...] - (isinf(K * dt) ? 0.0 : K * dt * λ[I...] * dQdP)
        else
            Pr_c[I...] = zero(eltype(T))
            η_vep[I...] = zero(eltype(T))
            ε_vol_pl[I...] = zero(eltype(T))
            Base.@nexprs 3 i -> begin
                τ[i][I...] = zero(eltype(T))
            end
            # ε_pl[3] (xy) is vertex-located and zeroed by the vertex block above
            Base.@nexprs 2 i -> begin
                ε_pl[i][I...] = zero(eltype(T))
            end
        end
    end

    return nothing
end
