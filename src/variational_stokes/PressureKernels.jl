## The active variational pressure dispatch below preserves the generic material
## formulas while applying the variational null-space rule.

"""
    compute_variational_P!(P, P0, RP, ∇V, Q, η, rheology, phase_ratios, ϕ,
                           dt, r, θ_dτ, args; air_phase = 0)

Update cell-centred pressure and pressure residuals in the reduced liquid
system. A cell is updated only when isvalid_c(ϕ, i, j) is true. Otherwise its
pressure degree of freedom is eliminated:

    P[i,j] = RP[i,j] = 0

ϕ.center supplies the liquid pressure weight and the phase ratios select the
compressible, thermal, or melt-dependent pressure law. `air_phase` is dropped
from those ratios: air lies outside the rock domain.
"""

@parallel_indices (I...) function mask_variational_pressure!(P, RP, ϕ::JustRelax.RockRatio)
    if !isvalid_c(ϕ, I...)
        @inbounds P[I...] = RP[I...] = zero(eltype(P))
    end
    return nothing
end

function compute_variational_P!(
        P,
        P0,
        RP,
        ∇V,
        Q,
        η,
        rheology::NTuple{N, MaterialParams},
        phase_ratios,
        ϕ::JustRelax.RockRatio,
        dt,
        r,
        θ_dτ,
        args::NamedTuple;
        air_phase::Integer = 0,
    ) where {N}
    ΔT = get(args, :ΔT, nothing)
    melt_fraction = get(args, :melt_fraction, nothing)
    check_ghosted_ΔT(ΔT, size(P))
    @parallel (@idx size(P)) compute_variational_P_kernel!(
        P,
        P0,
        RP,
        ∇V,
        Q,
        η,
        rheology,
        phase_ratios.center,
        air_phase,
        ϕ,
        dt,
        r,
        θ_dτ,
        ΔT,
        melt_fraction,
    )
    return nothing
end

@parallel_indices (I...) function compute_variational_P_kernel!(
        P,
        P0,
        RP,
        ∇V,
        Q,
        η,
        rheology::NTuple{N, MaterialParams},
        phase_ratio,
        air_phase,
        ϕ::JustRelax.RockRatio,
        dt,
        r,
        θ_dτ,
        ::Nothing,
        ::Nothing,
    ) where {N}
    if isvalid_c(ϕ, I...)
        phase_ratio_I = viscosity_phase_ratio(air_phase, @cell(phase_ratio[I...]))
        K = fn_ratio(get_bulk_modulus, rheology, phase_ratio_I)
        G = fn_ratio(get_shear_modulus, rheology, phase_ratio_I)
        @inbounds RP_I, P[I...] = _compute_P!(
            P[I...], P0[I...], ∇V[I...], Q[I...], η[I...], K, G, dt, r, θ_dτ
        )
        @inbounds RP[I...] = variational_continuity_residual(RP_I, ϕ.center[I...])
    else
        @inbounds RP[I...] = P[I...] = zero(eltype(P))
    end
    return nothing
end

@parallel_indices (I...) function compute_variational_P_kernel!(
        P,
        P0,
        RP,
        ∇V,
        Q,
        η,
        rheology::NTuple{N, MaterialParams},
        phase_ratio,
        air_phase,
        ϕ::JustRelax.RockRatio,
        dt,
        r,
        θ_dτ,
        ΔT,
        ::Nothing,
    ) where {N}
    if isvalid_c(ϕ, I...)
        phase_ratio_I = viscosity_phase_ratio(air_phase, phase_ratio[I...])
        K = fn_ratio(get_bulk_modulus, rheology, phase_ratio_I)
        G = fn_ratio(get_shear_modulus, rheology, phase_ratio_I)
        α = fn_ratio(get_thermal_expansion, rheology, phase_ratio_I)
        @inbounds RP_I, P[I...] = _compute_P!(
            P[I...], P0[I...], ∇V[I...], Q[I...], ΔT[(I .+ 1)...], α, η[I...], K, G, dt, r, θ_dτ
        )
        @inbounds RP[I...] = variational_continuity_residual(RP_I, ϕ.center[I...])
    else
        @inbounds RP[I...] = P[I...] = zero(eltype(P))
    end
    return nothing
end

@parallel_indices (I...) function compute_variational_P_kernel!(
        P,
        P0,
        RP,
        ∇V,
        Q,
        η,
        rheology::NTuple{N, MaterialParams},
        phase_ratio,
        air_phase,
        ϕ::JustRelax.RockRatio,
        dt,
        r,
        θ_dτ,
        ΔT,
        melt_fraction,
    ) where {N}
    if isvalid_c(ϕ, I...)
        phase_ratio_I = viscosity_phase_ratio(air_phase, phase_ratio[I...])
        K = fn_ratio(get_bulk_modulus, rheology, phase_ratio_I)
        G = fn_ratio(get_shear_modulus, rheology, phase_ratio_I)
        α = fn_ratio(
            get_thermal_expansion,
            rheology,
            phase_ratio_I,
            (; ϕ = melt_fraction[I...]),
        )
        @inbounds RP_I, P[I...] = _compute_P!(
            P[I...], P0[I...], ∇V[I...], Q[I...], ΔT[(I .+ 1)...], α, η[I...], K, G, dt, r, θ_dτ
        )
        @inbounds RP[I...] = variational_continuity_residual(RP_I, ϕ.center[I...])
    else
        @inbounds RP[I...] = P[I...] = zero(eltype(P))
    end
    return nothing
end
