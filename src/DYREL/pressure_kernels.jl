function compute_residual_P!(
        RP,
        P,
        P0,
        ∇V,
        Q, # volumetric source/sink term
        ηb,
        rheology::NTuple{N, MaterialParams},
        phase_ratio,
        dt,
        kwargs::NamedTuple,
    ) where {N}
    return compute_residual_P!(P, P0, RP, ∇V, Q, ηb, rheology, phase_ratio, dt; kwargs...)
end

function compute_residual_P!(
        P,
        P0,
        RP,
        ∇V,
        Q, # volumetric source/sink term
        ηb,
        rheology::NTuple{N, MaterialParams},
        phase_ratio,
        dt;
        ΔT = nothing,
        melt_fraction = nothing,
        kwargs...,
    ) where {N}
    ni = size(P)
    @parallel (@idx ni) compute_RP_kernel!(
        P, P0, RP, ∇V, Q, ηb, rheology, phase_ratio.center, dt, ΔT, melt_fraction
    )
    return nothing
end

@parallel_indices (I...) function compute_RP_kernel!(
        P,
        P0,
        RP,
        ∇V,
        Q, # volumetric source/sink term
        ηb,
        rheology::NTuple{N, MaterialParams},
        phase_ratio::C,
        dt,
        ::Nothing,
        ::Nothing,
    ) where {N, C <: JustRelax.CellArray}
    RP[I...] = _compute_RP!(P[I...], P0[I...], ∇V[I...], Q[I...], ηb[I...], dt)
    return nothing
end

@parallel_indices (I...) function compute_RP_kernel!(
        P,
        P0,
        RP,
        ∇V,
        Q, # volumetric source/sink term
        ηb,
        rheology::NTuple{N, MaterialParams},
        phase_ratio::C,
        dt,
        ::Nothing,
        melt_fraction,
    ) where {N, C <: JustRelax.CellArray}
    RP[I...] = _compute_RP!(P[I...], P0[I...], ∇V[I...], Q[I...], ηb[I...], dt)
    return nothing
end

@parallel_indices (I...) function compute_RP_kernel!(
        P,
        P0,
        RP,
        ∇V,
        Q, # volumetric source/sink term
        ηb,
        rheology::NTuple{N, MaterialParams},
        phase_ratio::C,
        dt,
        ΔT,
        ::Nothing,
    ) where {N, C <: JustRelax.CellArray}
    phase_ratio_I = phase_ratio[I...]
    α = fn_ratio(get_thermal_expansion, rheology, phase_ratio_I)
    RP[I...] = _compute_RP!(
        P[I...], P0[I...], ∇V[I...], Q[I...], ΔT[I .+ 1...], α, ηb[I...], dt
    )
    return nothing
end

@parallel_indices (I...) function compute_RP_kernel!(
        P,
        P0,
        RP,
        ∇V,
        Q, # volumetric source/sink term
        ηb,
        rheology::NTuple{N, MaterialParams},
        phase_ratio::C,
        dt,
        ΔT,
        melt_fraction,
    ) where {N, C <: JustRelax.CellArray}
    α = fn_ratio(get_thermal_expansion, rheology, @cell(phase_ratio[I...]), (; ϕ = melt_fraction[I...]))
    RP[I...] = _compute_RP!(
        P[I...], P0[I...], ∇V[I...], Q[I...], ΔT[I .+ 1...], α, ηb[I...], dt
    )
    return nothing
end

# Keep the compliance constant in the pullback: differentiating GPU division by
# ηb == Inf can produce NaNs even though the pressure derivative is exactly zero.
@inline _compute_RP!(P, P0, ∇V, Q, ηb, dt) = -∇V - (P - P0) * inv(ηb) + (Q / dt)
@inline _compute_RP!(P, P0, ∇V, Q, ΔT, α, ηb, dt) = -∇V - (P - P0) * inv(ηb) + α * (ΔT / dt) + (Q / dt)

# Bulk viscosity `Kb * dt` of a cell. The forward solver reads the field filled by
# `compute_bulk_viscosity_and_penalty!`; material sensitivities pass `ηb = nothing` so the bulk
# modulus is recomputed, with the same phase average (air excluded), from the differentiated
# rheology.
@inline bulk_viscosity(ηb, rheology, phase_ratio, air_phase, dt, I::Vararg{Int}) = @inbounds ηb[I...]
@inline bulk_viscosity(::Nothing, rheology, phase_ratio, air_phase, dt, I::Vararg{Int}) =
    fn_ratio(get_bulk_modulus, rheology, viscosity_phase_ratio(air_phase, @cell(phase_ratio[I...]))) * dt

# Per-cell pressure residual, dispatching on the presence of ΔT / melt_fraction exactly as
# `compute_RP_kernel!` does. Used to fold the RP computation into the strain-rate kernel while
# reusing `_compute_RP!` and keeping the thermal branch resolved at compile time (GPU-friendly).
@inline _RP_cell(P, P0, ∇V, Q, ηb, dt, rheology, phase_ratio, air_phase, ::Nothing, ::Nothing, I::Vararg{Int}) =
    _compute_RP!(P, P0, ∇V, Q, ηb, dt)
@inline _RP_cell(P, P0, ∇V, Q, ηb, dt, rheology, phase_ratio, air_phase, ::Nothing, melt_fraction, I::Vararg{Int}) =
    _compute_RP!(P, P0, ∇V, Q, ηb, dt)
@inline function _RP_cell(P, P0, ∇V, Q, ηb, dt, rheology, phase_ratio, air_phase, ΔT, ::Nothing, I::Vararg{Int})
    α = fn_ratio(get_thermal_expansion, rheology, viscosity_phase_ratio(air_phase, phase_ratio[I...]))
    return _compute_RP!(P, P0, ∇V, Q, ΔT[(I .+ 1)...], α, ηb, dt)
end
@inline function _RP_cell(P, P0, ∇V, Q, ηb, dt, rheology, phase_ratio, air_phase, ΔT, melt_fraction, I::Vararg{Int})
    α = fn_ratio(get_thermal_expansion, rheology, viscosity_phase_ratio(air_phase, @cell(phase_ratio[I...])), (; ϕ = melt_fraction[I...]))
    return _compute_RP!(P, P0, ∇V, Q, ΔT[(I .+ 1)...], α, ηb, dt)
end
