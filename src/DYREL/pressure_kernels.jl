@inline _compute_RP!(P, P0, ∇V, Q, ηb, dt) = -∇V - (P - P0) / ηb + (Q / dt)
@inline _compute_RP!(P, P0, ∇V, Q, ΔT, α, ηb, dt) = -∇V - (P - P0) / ηb + α * (ΔT / dt) + (Q / dt)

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

# Pressure read by the plastic return mapping of the DR iterations: `P`, which is fixed within a
# Powell-Hestenes pass. The pending update `P + γ_eff * RP` depends on the velocity; with it, the
# operator of a non-associated law is nonsymmetric and the accelerated velocity solve can stall.
# `trial_pressure!` fills a separate buffer with that update and does nothing for `P` itself.
trial_pressure_buffer(P, rheology) = P

function trial_pressure!(P_trial, stokes, γ_eff, bcs::AbstractFlowBoundaryConditions, dim::Val{N}) where {N}
    P_trial === stokes.P && return nothing
    @. P_trial = stokes.P + γ_eff * stokes.R.RP
    # the free-surface closure prescribes the top-cell pressure, where RP is not a residual
    if bcs.free_surface && on_top_rank(dim)
        selectdim(P_trial, N, size(P_trial, N)) .= selectdim(stokes.P, N, size(P_trial, N))
    end
    return nothing
end
