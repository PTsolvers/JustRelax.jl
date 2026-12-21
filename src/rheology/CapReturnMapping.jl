# Popov et al. (2025), Eq. 42: local coupled stress/pressure/Perzyna solve.
# Scalars and StaticArrays only: this routine also runs inside GPU kernels.
@inline has_tensile_cap(elements::Tuple) = any(v -> v isa DruckerPragerCap, elements)
@inline has_tensile_cap(rheology, phase::Integer) =
    has_tensile_cap(rheology[phase].CompositeRheology[1].elements)
@inline has_tensile_cap(rheology, ratio) =
    any(map((r, w) -> !iszero(w) && has_tensile_cap(r.CompositeRheology[1].elements), rheology, Tuple(ratio)))

@inline rheology_of(args::Tuple) = _rheology_of(args...)
@inline _rheology_of(rheology::NTuple{N, AbstractMaterialParamsStruct}, rest...) where {N} = rheology
@inline _rheology_of(rheology::AbstractMaterialParamsStruct, rest...) = (rheology,)
@inline _rheology_of(_, rest...) = _rheology_of(rest...)
@inline _rheology_of() = nothing

"""
    reject_incompressible_cap(rheology, solver)

Throw when a phase combines `DruckerPragerCap` with an infinite bulk modulus, naming the
`solver` that cannot integrate it.

Tensile cap flow is volumetric, so the local return map solves the pressure through the
elastic volumetric compliance `1/(K*dt)`. That compliance vanishes for an incompressible
phase (`ν = 0.5`, `Kb = Inf`), which leaves the corrected pressure undetermined. Without
this check the kernel reports a failed local solve and the run stops on a bare `NaN(s)`.
"""
function reject_incompressible_cap(rheology, solver)
    rheology === nothing && return nothing
    for r in rheology
        if has_tensile_cap(r.CompositeRheology[1].elements) && !isfinite(get_bulk_modulus(r))
            error(
                "$solver: phase $(r.Phase) combines `DruckerPragerCap` with an infinite bulk " *
                    "modulus (ν = 0.5). Tensile cap plasticity corrects the pressure through the " *
                    "elastic volumetric compliance and needs a finite `Kb`. Use a compressible " *
                    "elasticity for this phase, or a plasticity without a tensile cap."
            )
        end
    end
    return nothing
end

"""
    fluid_pressure(args)
    fluid_pressure(args, P)

Fluid pressure `args.Pf`, or `nothing` when `args` has no `Pf` entry (`Pf = 0`).

Plastic yield and flow are evaluated at the effective pressure `P - Pf`; momentum and
continuity use the total pressure `P`. The two-argument form also checks that `Pf` is a
cell-centered field of the same size as `P`.
"""
@inline fluid_pressure(args::NamedTuple{names}) where {names} = :Pf in names ? args.Pf : nothing
fluid_pressure(args, P) = check_fluid_pressure(fluid_pressure(args), P)

check_fluid_pressure(::Nothing, P) = nothing
function check_fluid_pressure(Pf, P)
    size(Pf) == size(P) ||
        throw(DimensionMismatch("fluid pressure `Pf` must be a cell-centered field of size $(size(P)), got $(size(Pf))"))
    return Pf
end

# Fluid pressure at the point where `P` was sampled as `f(P, I...)`; `nothing` means dry.
@inline sample_Pf(::Nothing, f, P, I...) = zero(P)
@inline sample_Pf(Pf, f, P, I...) = f(Pf, I...)

# GeoParams' invariant derivative returns Aτ = (∂Q/∂τII)/2. Using the scalar
# interface also avoids the GeoParams tensor wrappers dropping pressure kwargs
# (JuliaGeodynamics/GeoParams.jl#348).
# `Pf` is the fluid pressure: GeoParams evaluates yield and flow at `p - Pf`.
@inline function cap_invariants(v::AbstractPlasticity, s, p, EII, Pf)
    args = (; P = p, τII = s, EII, Pf, perturbation_C = one(EII))
    return SVector(
        GeoParams.compute_yieldfunction(v; args...),
        GeoParams.∂Q∂τII(v, s; args...),
        -GeoParams.∂Q∂P(v, p; args...),
    )
end

# Adapter for the older cell-centered stress path.
@inline function update_cap_stress!(τ, τII, τ_old, ε, ε_pl, η_vep, λ, rheology, phase, P, EII, η, dτ_r, _Gdt, Kdt, ηvp, I...; Pf = zero(P))
    τij, τold, εij = cache_tensors(τ, τ_old, ε, I...)
    dτij, _ = compute_stress_increment_and_trial(τij, τold, η, εij, _Gdt, dτ_r)
    trial = τij .+ dτij
    λ[I...], g, Qp = plastic_correction(rheology, phase, trial, P, EII, η * dτ_r, Kdt, ηvp, λ[I...], one(P), true; Pf)
    rate = λ[I...] .* g
    corrected = trial .- (2 * η * dτ_r) .* rate
    correct_stress!(τ, corrected, I...)
    update_plastic_strain_rate!(ε_pl, rate, I)
    τII[I...] = second_invariant(corrected)
    η_vep[I...] = effective_viscosity(τII[I...], second_invariant(εij), η)
    volume_rate = -λ[I...] * Qp
    return P + Kdt * volume_rate, volume_rate
end

@generated function cap_invariants(elements::Tuple, s, p, EII, Pf)
    N = length(elements.parameters)
    return quote
        Base.@inline
        Base.@nexprs $N i -> begin
            v = elements[i]
            isplastic(v) && return cap_invariants(v, s, p, EII, Pf)
        end
        # Match the existing phase-weighted yield/flow convention.
        return SVector(s, zero(s), zero(s))
    end
end

@inline cap_invariants(rheology, phase::Integer, s, p, EII, Pf) =
    cap_invariants(rheology[phase].CompositeRheology[1].elements, s, p, EII, Pf)

@inline function cap_invariants(rheology, ratio, s, p, EII, Pf)
    values = map(rheology, Tuple(ratio)) do r, w
        iszero(w) && return SVector(zero(s), zero(s), zero(s))
        return w * cap_invariants(r.CompositeRheology[1].elements, s, p, EII, Pf)
    end
    return reduce(+, values)
end

# Cap geometry depends on the material and `EII` only, so it is fixed during one return
# mapping; computing it once keeps it out of the Newton and ForwardDiff evaluations.
# GeoParams uses two variants: the yield function recomputes the friction angle only when it
# softens, its flow-potential derivatives whenever `EII ≠ 0`.
@inline function cap_geometry(v::DruckerPragerCap, EII, recompute_angles)
    sinϕ, cosϕ, sinΨ, ϕ, Ψ, C, pT = map(x -> x.val, (v.sinϕ, v.cosϕ, v.sinΨ, v.ϕ, v.Ψ, v.C, v.pT))
    ϕ = v.softening_ϕ(EII, ϕ)
    Ψ = v.softening_Ψ(EII, Ψ)
    # GeoParams ≥ 0.10.3 scales `pT` with the softened cohesion.
    C, pT = GeoParams.MaterialParameters.ConstitutiveRelationships._soften_cap_cohesion(v, EII, one(EII), C, pT)
    if recompute_angles
        sinϕ, cosϕ = sincosd(ϕ)
        sinΨ = sind(Ψ)
    end
    return GeoParams.compute_tensile_cap(sinϕ, cosϕ, sinΨ, C, pT)
end
@inline function cap_geometry(v::DruckerPragerCap, EII)
    yield = cap_geometry(v, EII, !(v.softening_ϕ isa NoSoftening) && !iszero(EII))
    flow = cap_geometry(v, EII, !iszero(EII))
    return (yield, flow)
end
@inline cap_geometry(v::AbstractPlasticity, EII) = nothing

@generated function cap_geometry(elements::Tuple, EII)
    N = length(elements.parameters)
    return quote
        Base.@inline
        Base.@nexprs $N i -> begin
            v = elements[i]
            isplastic(v) && return cap_geometry(v, EII)
        end
        return nothing
    end
end
@inline cap_geometry(rheology, phase::Integer, EII) = cap_geometry(rheology[phase].CompositeRheology[1].elements, EII)
@inline cap_geometry(rheology, ratio, EII) = map(r -> cap_geometry(r.CompositeRheology[1].elements, EII), rheology)

# Matches `compute_yieldfunction`, `∂Q∂τII` and `-∂Q∂P` of `DruckerPragerCap`.
@inline function cap_invariants(v::DruckerPragerCap, (yield, flow)::Tuple, s, p, EII, Pf)
    P = p - Pf
    F = GeoParams.MaterialParameters.ConstitutiveRelationships.compute_F(yield.k, yield.c, yield.py, yield.a, yield.Ry, yield.pd, yield.τd, s, P)
    Aτ, Ap = GeoParams.MaterialParameters.ConstitutiveRelationships._Aτ_Ap(flow, s, P)
    return SVector(F, Aτ, Ap)
end
@inline cap_invariants(v::AbstractPlasticity, ::Nothing, s, p, EII, Pf) = cap_invariants(v, s, p, EII, Pf)

@generated function cap_invariants_elements(elements::Tuple, geometry, s, p, EII, Pf)
    N = length(elements.parameters)
    return quote
        Base.@inline
        Base.@nexprs $N i -> begin
            v = elements[i]
            isplastic(v) && return cap_invariants(v, geometry, s, p, EII, Pf)
        end
        return SVector(s, zero(s), zero(s))
    end
end

@inline cap_invariants(rheology, phase::Integer, geometry, s, p, EII, Pf) =
    cap_invariants_elements(rheology[phase].CompositeRheology[1].elements, geometry, s, p, EII, Pf)

@inline function cap_invariants(rheology, ratio, geometry, s, p, EII, Pf)
    values = map(rheology, geometry, Tuple(ratio)) do r, g, w
        iszero(w) && return SVector(zero(s), zero(s), zero(s))
        return w * cap_invariants_elements(r.CompositeRheology[1].elements, g, s, p, EII, Pf)
    end
    return reduce(+, values)
end

@inline function cap_residual(x, rheology, phase, geometry, EII, trial, η, Kdt, ηvp, Pf)
    s, p, λ = x
    F, Aτ, Ap = cap_invariants(rheology, phase, geometry, s, p, EII, Pf)
    return SVector(s - trial[1] + 2 * η * λ * Aτ, p - trial[2] - Kdt * λ * Ap, F - ηvp * λ)
end

function cap_return_mapping(rheology, phase, geometry, s::T, p::T, EII, η, Kdt, ηvp; Pf = zero(T), maxiter = 40) where {T}
    F, _, _ = cap_invariants(rheology, phase, geometry, s, p, EII, Pf)
    x = SVector(s, p, zero(T))
    F <= 0 && return x, true
    # Dilatant cap flow needs a finite elastic volumetric compliance.
    isfinite(Kdt) && Kdt > 0 && η > 0 || return x, false
    scale = max(abs(s), abs(p), abs(F), eps(T))
    tolerance = 100 * eps(T)
    trial = SVector(s, p)
    residual = y -> cap_residual(y, rheology, phase, geometry, EII, trial, η, Kdt, ηvp, Pf) / scale
    r = residual(x)
    for _ in 1:maxiter
        maximum(abs, r) <= tolerance && return x, true
        J = ForwardDiff.jacobian(residual, x)
        step = J \ r
        all(isfinite, step) || return x, false
        α = one(T)
        accepted = false
        for _ in 1:24
            candidate = x - α * step
            if candidate[1] >= 0 && candidate[3] >= 0
                next_r = residual(candidate)
                if all(isfinite, next_r) && sum(abs2, next_r) <= (1 - T(1.0e-4) * α) * sum(abs2, r)
                    x, r = candidate, next_r
                    accepted = true
                    break
                end
            end
            α /= 2
        end
        accepted || return x, false
    end
    return x, maximum(abs, r) <= tolerance
end

# Shared by PT (η = viscosity*dτ_r) and DYREL (η = Maxwell viscosity).
# Keep the analytical, relaxed Drucker-Prager correction for non-cap materials.
# Yield and flow are evaluated at the effective pressure `P - Pf`; `P` itself stays total.
# A tensile cap is evaluated at `P_trial`, see `trial_pressure!`.
# With `cap_mode = Val(:trial)` a tensile-cap phase is only checked at the trial state: a
# yielding (or non-finite) trial returns `λ = NaN`, so the caller can redo that point with
# `Val(:full)`. A non-yielding trial gives exactly the `Val(:full)` result.
@inline function plastic_correction(rheology, phase, τtrial::NTuple{N, T}, P, EII, η, Kdt, ηvp, λold, relλ, is_pl; Pf = zero(P), cap_mode = Val(:full), P_trial = P) where {N, T}
    s = second_invariant(τtrial)
    if has_tensile_cap(rheology, phase) && cap_mode isa Val{:trial}
        F_trial, Aτ_trial, Ap_trial = cap_invariants(rheology, phase, cap_geometry(rheology, phase, EII), s, P_trial, EII, Pf)
        trial_direction = iszero(s) ? zero(T) : Aτ_trial / s
        g_trial = ntuple(i -> trial_direction * τtrial[i], Val(N))
        return F_trial <= 0 ? zero(T) : T(NaN), g_trial, -Ap_trial
    elseif has_tensile_cap(rheology, phase)
        geometry = cap_geometry(rheology, phase, EII)
        x, converged = cap_return_mapping(rheology, phase, geometry, s, P_trial, EII, η, Kdt, ηvp; Pf)
        _, Aτ, Ap = cap_invariants(rheology, phase, geometry, x[1], x[2], EII, Pf)
        direction = iszero(s) ? zero(T) : Aτ / s
        g = ntuple(i -> direction * τtrial[i], Val(N))
        # NaNs propagate through the stress/pressure residual to the existing
        # host-side convergence checks, rather than accepting a failed return map.
        # The converged multiplier is returned unrelaxed on purpose: relaxing it the way
        # the analytical branch does leaves the converged fields unchanged but costs PT
        # iterations (+15% at relλ = 0.2, +75% at 0.05 on the DPCap shear band).
        return converged ? x[3] : T(NaN), g, -Ap
    end
    F = compute_yieldfunction_phase(rheology, phase; P, τII = s, EII, Pf)
    # Elastic points skip the flow gradients: every caller scales them by λ = 0.
    (is_pl && !iszero(s) && F > 0) || return zero(T), ntuple(_ -> zero(T), Val(N)), zero(T)
    g, Qp, Fp = compute_plastic_gradients_phase(rheology, phase, τtrial; P, τII = s, EII, Pf)
    # Past the apex of the cone the yield stress `s - F` is negative, and the correction would
    # return the deviatoric stress through zero into reverse: a negative viscosity that pulls P
    # further into tension. Truncate the cone at its apex, where the yield stress is zero and
    # independent of pressure.
    beyond_apex = F > s
    F = min(F, s)
    volume = isinf(Kdt) || beyond_apex ? zero(T) : Kdt * Fp * Qp
    λ = (1 - relλ) * λold + relλ * F / (η + ηvp + volume)
    return λ, g, Qp
end

# Return of the trial stress `τij` by the plastic law of the single phase `rheology` (none:
# λ = 0) with bulk modulus `Kb`. Returns λ, the plastic strain rate λ ∂Q/∂τ, the volumetric
# plastic strain rate -λ ∂Q/∂P and the pressure correction -λ ∂Q/∂P Kb dt (zero for Kb = Inf).
# `λold`, `relλ` and the keywords as in `plastic_correction`. DYREL and APT return their trial
# stress once per phase through this function.
@inline function phase_plastic_return(rheology, τij::NTuple{N, T}, P, EII, η_ve, Kb, dt, λold, relλ; Pf = zero(P), cap_mode = Val(:full), P_trial = P) where {N, T}
    ispl, _, _, _, _, η_reg = plastic_params(rheology, EII)
    λ, dQdτ, dQdP = plastic_correction(
        (rheology,), 1, τij, P, EII, η_ve, Kb * dt, η_reg, λold, relλ, ispl; Pf, cap_mode, P_trial
    )
    εij_pl, ΔPψ = if iszero(λ)
        ntuple(_ -> zero(T), Val(N)), zero(T)
    else
        (@. λ * dQdτ), (iszero(dQdP) || isinf(Kb) ? zero(T) : -λ * dQdP * Kb * dt)
    end
    return λ, εij_pl, -λ * dQdP, ΔPψ
end

# APT return of the trial stress `τij` at a point with phase ratios `ratio`: the phase-ratio
# weighted sum of `phase_plastic_return` of every phase, as in DYREL. The stored multiplier
# `λold` relaxes with `relλ` toward the sum Λ = Σ r_p λ_p of the phases without a tensile cap
# (a cap phase returns its converged λ_p unrelaxed, see `plastic_correction`), and their plastic
# strain rate, volumetric strain rate and pressure correction scale with the relaxed share
# λ_relaxed / Λ, which is one at the fixed point. Returns (λ, ε_pl, ε_vol_pl, ΔPψ).
@generated function plastic_return_APT(rheology::NTuple{N, Any}, ratio, τij::NTuple{M, T}, P, EII, η_ve, dt, λold, relλ; Pf = zero(P)) where {N, M, T}
    return quote
        @inline
        z = zero(T)
        zt = Base.@ntuple $M _ -> z
        # c: phases with a tensile cap; a: the others
        λc, εc, vc, ΔPc = z, zt, z, z
        λa, εa, va, ΔPa = z, zt, z, z
        Base.@nexprs $N p -> begin
            r = ratio[p]
            if !iszero(r)
                λ_p, ε_p, v_p, ΔP_p = phase_plastic_return(
                    rheology[p], τij, P, EII, η_ve, get_bulk_modulus(rheology[p]), dt, z, one(T); Pf
                )
                if has_tensile_cap(rheology[p].CompositeRheology[1].elements)
                    λc, εc, vc, ΔPc = muladd(r, λ_p, λc), _muladd_ntuple(r, ε_p, εc), muladd(r, v_p, vc), muladd(r, ΔP_p, ΔPc)
                else
                    λa, εa, va, ΔPa = muladd(r, λ_p, λa), _muladd_ntuple(r, ε_p, εa), muladd(r, v_p, va), muladd(r, ΔP_p, ΔPa)
                end
            end
        end
        # a share driven negative by a growing cap multiplier would reverse the plastic flow
        λa_relaxed = iszero(λa) ? z : max((1 - relλ) * (λold - λc) + relλ * λa, z)
        s = iszero(λa) ? z : λa_relaxed / λa
        return λc + λa_relaxed, _muladd_ntuple(s, εa, εc), muladd(s, va, vc), muladd(s, ΔPa, ΔPc)
    end
end
