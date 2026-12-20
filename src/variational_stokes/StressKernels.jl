# 2D kernel: return mapping on the trial tensor, as the non-variational kernel; normal trial
# stresses, pressure and accumulated plastic strain at a vertex are means over its valid cells.
@parallel_indices (I...) function update_stresses_center_vertex!(
        pass::Val{S},         # :vertex or :center (`STRESS_PASSES_2D`)
        ε::NTuple{3, T},      # normal components @ centers; shear components @ vertices
        ε_pl::NTuple{3},      # whole Voigt tensor @ centers
        EII,                  # accumulated plastic strain rate @ centers
        ε_vol_pl::AbstractArray, # volumetric plastic strain @ centers
        τ::NTuple{3},         # whole Voigt tensor @ centers
        τ_v::NTuple{3},       # whole Voigt tensor @ vertices
        τ_trial,              # trial stress of the owned components (`trial_buffers`)
        Pr,
        Pr_c,
        Pf,
        η,
        ηv,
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
    ni = size(Pr)
    Ic = clamped_indices(ni, I...)

    @inbounds if S === :vertex && isvalid_v(ϕ, I...)
        # interpolate to ith vertex
        Pv_ij = av_valid(Pr, ϕ, Ic...)
        Pfv_ij = sample_Pf(Pf, av_valid, Pv_ij, ϕ, Ic...)
        EIIv_ij = av_valid(EII, ϕ, Ic...)
        # normal components: mean of the trial stress of the valid cells around the vertex
        Tij = av_valid(τ_trial.xx, ϕ, Ic...), av_valid(τ_trial.yy, ϕ, Ic...), τ_trial.xy[I...]

        ## vertex
        phase = viscosity_phase_ratio(air_phase, phase_vertex[I...])
        ηv_ij = ηv[I...]
        η_ve, ηv_Gdt = trial_viscosity(ηv_ij, rheology, phase, dt)
        dτ_rv = inv(θ_dτ + ηv_Gdt + 1.0)

        λv[I...], εij_plv, _, _ = plastic_return_APT(
            rheology, phase, Tij, Pv_ij, EIIv_ij, η_ve, dt, λv[I...], relλ; Pf = Pfv_ij,
        )
        τ_v[1][I...] = Tij[1] - 2 * η_ve * εij_plv[1]
        τ_v[2][I...] = Tij[2] - 2 * η_ve * εij_plv[2]
        τ_v[3][I...] += dτ_rv * ((1 + ηv_Gdt) * (Tij[3] - τ_v[3][I...]) - 2 * ηv_ij * εij_plv[3])
        ε_pl[3][I...] = εij_plv[3]
    elseif S === :vertex
        Base.@nexprs 3 i -> begin
            τ_v[i][I...] = zero(eltype(T))
        end
        ε_pl[3][I...] = zero(eltype(T))
    end

    ## center
    if S === :center && all(I .≤ ni)
        @inbounds if isvalid_c(ϕ, I...)
            # Material properties
            phase = viscosity_phase_ratio(air_phase, @inbounds phase_center[I...])
            EII_ij = @inbounds EII[I...]
            ηij = η[I...]
            η_ve, η_Gdt = trial_viscosity(ηij, rheology, phase, dt)
            dτ_r = inv(θ_dτ + η_Gdt + 1.0)

            τij = τ[1][I...], τ[2][I...], τ[3][I...]
            εij = ε[1][I...], ε[2][I...], sum(_gather(ε[3], I...)) / 4
            # shear: mean of the trial stress of the four vertices; masked ones carry zero
            Tij = τ_trial.xx[I...], τ_trial.yy[I...], sum(_gather(τ_trial.xy, I...)) / 4

            # stress increments @ center
            dτij = @. dτ_r * (1 + η_Gdt) * (Tij - τij)
            τII_ij = second_invariant(dτij .+ τij)

            λ[I...], εij_pl, ε_vol_pl_ij, ΔPψ = plastic_return_APT(
                rheology, phase, Tij, Pr[I...], EII_ij, η_ve, dt, λ[I...], relλ; Pf = sample_Pf(Pf, getindex, Pr[I...], I...),
            )
            τII_ij = if !iszero(λ[I...])
                dτij = @muladd @. dτij - 2.0 * ηij * εij_pl * dτ_r
                τij = dτij .+ τij

                # volumetric plastic strain rate (accumulated by accumulate_vol!)
                ε_vol_pl[I...] = ε_vol_pl_ij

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
            @inbounds Pr_c[I...] = Pr[I...] + ΔPψ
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

# 3D kernel: return mapping on the trial tensor, as the non-variational kernel; normal trial
# stresses, pressure and accumulated plastic strain on an edge are means over its valid cells.
@parallel_indices (I...) function update_stresses_center_vertex!(
        pass::Val{S},         # :yz, :xz, :xy or :center (`STRESS_PASSES_3D`)
        ε::NTuple{6, T},      # normal components @ centers; shear components @ edges
        ε_pl::NTuple{6},      # whole Voigt tensor @ centers
        EII,                  # accumulated plastic strain rate @ centers
        ε_vol_pl::AbstractArray, # volumetric plastic strain @ centers
        τ::NTuple{6},         # whole Voigt tensor @ centers
        τshear_v::NTuple{3},  # shear tensor components @ edges
        τ_trial,              # trial stress of the owned components (`trial_buffers`)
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

    ni = size(Pr)
    Ic = clamped_indices(ni, I...)

    ## yz
    if S === :yz && all(I .≤ size(τyzv)) && isvalid_yz(ϕ, I...)
        Tij = (
            av_valid_yz(τ_trial.xx, ϕ, Ic...), av_valid_yz(τ_trial.yy, ϕ, Ic...), av_valid_yz(τ_trial.zz, ϕ, Ic...),
            τ_trial.yz[I...], av_clamped_yz_y(τ_trial.xz, Ic...), av_clamped_yz_z(τ_trial.xy, Ic...),
        )
        Pv_ij = av_valid_yz(Pr, ϕ, Ic...)
        edge_stress_APT!(
            τyzv, ε_pl[4], λv[1], Tij, 4, harm_clamped_yz(η, Ic...), Pv_ij,
            sample_Pf(Pf, av_valid_yz, Pv_ij, ϕ, Ic...), av_valid_yz(EII, ϕ, Ic...),
            viscosity_phase_ratio(air_phase, @inbounds phase_yz[I...]), rheology, relλ, dt, θ_dτ, I...
        )
    elseif S === :yz
        if all(I .≤ size(τyzv))
            τyzv[I...] = zero(eltype(T))
            ε_pl[4][I...] = zero(eltype(T))
        end
    end

    ## xz
    if S === :xz && all(I .≤ size(τxzv)) && isvalid_xz(ϕ, I...)
        Tij = (
            av_valid_xz(τ_trial.xx, ϕ, Ic...), av_valid_xz(τ_trial.yy, ϕ, Ic...), av_valid_xz(τ_trial.zz, ϕ, Ic...),
            av_clamped_xz_x(τ_trial.yz, Ic...), τ_trial.xz[I...], av_clamped_xz_z(τ_trial.xy, Ic...),
        )
        Pv_ij = av_valid_xz(Pr, ϕ, Ic...)
        edge_stress_APT!(
            τxzv, ε_pl[5], λv[2], Tij, 5, harm_clamped_xz(η, Ic...), Pv_ij,
            sample_Pf(Pf, av_valid_xz, Pv_ij, ϕ, Ic...), av_valid_xz(EII, ϕ, Ic...),
            viscosity_phase_ratio(air_phase, @inbounds phase_xz[I...]), rheology, relλ, dt, θ_dτ, I...
        )
    elseif S === :xz
        if all(I .≤ size(τxzv))
            τxzv[I...] = zero(eltype(T))
            ε_pl[5][I...] = zero(eltype(T))
        end
    end

    ## xy
    if S === :xy && all(I .≤ size(τxyv)) && isvalid_xy(ϕ, I...)
        Tij = (
            av_valid_xy(τ_trial.xx, ϕ, Ic...), av_valid_xy(τ_trial.yy, ϕ, Ic...), av_valid_xy(τ_trial.zz, ϕ, Ic...),
            av_clamped_xy_x(τ_trial.yz, Ic...), av_clamped_xy_y(τ_trial.xz, Ic...), τ_trial.xy[I...],
        )
        Pv_ij = av_valid_xy(Pr, ϕ, Ic...)
        edge_stress_APT!(
            τxyv, ε_pl[6], λv[3], Tij, 6, harm_clamped_xy(η, Ic...), Pv_ij,
            sample_Pf(Pf, av_valid_xy, Pv_ij, ϕ, Ic...), av_valid_xy(EII, ϕ, Ic...),
            viscosity_phase_ratio(air_phase, @inbounds phase_xy[I...]), rheology, relλ, dt, θ_dτ, I...
        )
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
        EII_ij = @inbounds EII[I...]
        ηij = η[I...]
        η_ve, η_Gdt = trial_viscosity(ηij, rheology, phase, dt)
        dτ_r = inv(θ_dτ + η_Gdt + 1.0)

        τij = τ[1][I...], τ[2][I...], τ[3][I...], τ[4][I...], τ[5][I...], τ[6][I...]
        εij = ε[1][I...], ε[2][I...], ε[3][I...], _av_yz(ε[4], I...), _av_xz(ε[5], I...), _av_xy(ε[6], I...)
        # shear: mean of the trial stress of the four edges; masked ones carry zero
        Tij = (
            τ_trial.xx[I...], τ_trial.yy[I...], τ_trial.zz[I...],
            _av_yz(τ_trial.yz, I...), _av_xz(τ_trial.xz, I...), _av_xy(τ_trial.xy, I...),
        )

        # stress increments @ center
        dτij = @. dτ_r * (1 + η_Gdt) * (Tij - τij)
        τII_ij = second_invariant(dτij .+ τij)

        λ[I...], εij_pl, ε_vol_pl_ij, ΔPψ = plastic_return_APT(
            rheology, phase, Tij, Pr[I...], EII_ij, η_ve, dt, λ[I...], relλ; Pf = sample_Pf(Pf, getindex, Pr[I...], I...),
        )

        if !iszero(λ[I...])
            dτij = @. dτij - 2.0 * ηij * εij_pl * dτ_r
            τij = dτij .+ τij

            # volumetric plastic strain rate (accumulated by accumulate_vol!)
            ε_vol_pl[I...] = ε_vol_pl_ij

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
        # augmented pressure: Σ_p r_p (-K_p dt λ_p ∂Q_p/∂P)  (≡ K dt λ sinψ for one DP phase)
        Pr_c[I...] = Pr[I...] + ΔPψ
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
