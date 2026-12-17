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

"""
    compute_variational_P_displacement!(P, P0, RP, ∇U, Q, η, rheology, phase_ratios, ϕ,
                                        dt, r, θ_dτ, args; air_phase = 0)

Displacement form of [`compute_variational_P!`](@ref). `RP` is the continuity residual of the
displacement increment, `dt` times the one of the velocity form, so both have the same
solution.
"""
function compute_variational_P_displacement!(
        P, P0, RP, ∇U, Q, η, rheology::NTuple{N, MaterialParams}, phase_ratios,
        ϕ::JustRelax.RockRatio, dt, r, θ_dτ, args::NamedTuple; air_phase::Integer = 0,
    ) where {N}
    ΔT = get(args, :ΔT, nothing)
    melt_fraction = get(args, :melt_fraction, nothing)
    check_ghosted_ΔT(ΔT, size(P))
    @parallel (@idx size(P)) compute_variational_P_displacement_kernel!(
        P, P0, RP, ∇U, Q, η, rheology, phase_ratios.center, air_phase, ϕ, dt, r, θ_dτ, ΔT, melt_fraction
    )
    return nothing
end

@parallel_indices (I...) function compute_variational_P_displacement_kernel!(
        P, P0, RP, ∇U, Q, η, rheology, phase_ratio, air_phase, ϕ::JustRelax.RockRatio,
        dt, r, θ_dτ, ΔT, melt_fraction,
    )
    if isvalid_c(ϕ, I...)
        phase_ratio_I = viscosity_phase_ratio(air_phase, @cell(phase_ratio[I...]))
        K = fn_ratio(get_bulk_modulus, rheology, phase_ratio_I)
        source = Q[I...] + thermal_strain(ΔT, melt_fraction, rheology, phase_ratio_I, I...)
        RP_I, P[I...] = _compute_P_displacement!(P[I...], P0[I...], ∇U[I...], source, η[I...], K, dt, r, θ_dτ)
        RP[I...] = variational_continuity_residual(RP_I, ϕ.center[I...])
    else
        RP[I...] = P[I...] = zero(eltype(P))
    end
    return nothing
end

# `ΔT` has ghost nodes; `melt_fraction` does not.
@inline thermal_strain(::Nothing, melt_fraction, rheology, ratio, I::Vararg{Integer, N}) where {N} = false
Base.@propagate_inbounds @inline thermal_strain(ΔT, melt_fraction, rheology, ratio, I::Vararg{Integer, N}) where {N} =
    thermal_expansion(melt_fraction, rheology, ratio, I...) * ΔT[(I .+ 1)...]

@inline thermal_expansion(::Nothing, rheology, ratio, I::Vararg{Integer, N}) where {N} =
    fn_ratio(get_thermal_expansion, rheology, ratio)
Base.@propagate_inbounds @inline thermal_expansion(melt_fraction, rheology, ratio, I::Vararg{Integer, N}) where {N} =
    fn_ratio(get_thermal_expansion, rheology, ratio, (; ϕ = melt_fraction[I...]))

@inline function _compute_P_displacement!(P, P0, ∇U, source, η, K, dt, r, θ_dτ)
    _K = inv(K)
    RP = muladd(-(P - P0), _K, source - ∇U)
    ψ = inv(inv(r * η / (θ_dτ * dt)) + _K)
    P = (muladd(P0, _K, source - ∇U) * ψ + P) / (1 + _K * ψ)
    return RP, P
end
