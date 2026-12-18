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

# Per-cell pressure residual, dispatching on the presence of ΔT / melt_fraction. Used to fold
# the RP computation into the strain-rate kernel while reusing `_compute_RP!` and keeping the
# thermal branch resolved at compile time (GPU-friendly).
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

# Pressure after the pending Powell-Hestenes update, `P + γ_eff * RP`, read by the tensile-cap return
# mapping of the DR iterations. `P` is fixed within a pass, so a cap evaluated at `P` would open at
# the elastic stiffness and relax only once per pass. Both pressures agree once `RP = 0`.
# Laws without a cap keep `P`: at the updated pressure, the velocity solve of a localized
# Drucker-Prager shear band can stall.
trial_pressure_buffer(P, rheology) =
    any(r -> has_tensile_cap(r.CompositeRheology[1].elements), rheology) ? similar(P) : P

function trial_pressure!(P_trial, stokes, γ_eff, bcs::AbstractFlowBoundaryConditions, dim::Val{N}) where {N}
    P_trial === stokes.P && return nothing
    @. P_trial = stokes.P + γ_eff * stokes.R.RP
    # the free-surface closure prescribes the top-cell pressure, where RP is not a residual
    if bcs.free_surface && on_top_rank(dim)
        selectdim(P_trial, N, size(P_trial, N)) .= selectdim(stokes.P, N, size(P_trial, N))
    end
    return nothing
end
