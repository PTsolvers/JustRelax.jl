# inner kernel to compute the plastic stress update within Pseudo-Transient stress continuation
function _compute_τ_nonlinear!(
        τ::NTuple{N1, T},
        τII,
        τ_old::NTuple{N1, T},
        ε::NTuple{N1, T},
        ε_pl::NTuple{N1, T},
        P,
        Pf,
        ηij,
        η_vep,
        λ,
        dτ_r,
        _Gdt,
        plastic_parameters,
        I::Vararg{Integer, N2},
    ) where {N1, N2, T}

    # cache tensors
    τij, τij_o, εij, εij_pl = cache_tensors(τ, τ_old, ε, ε_pl, I...)

    # Stress increment and trial stress
    dτij, τII_trial = compute_stress_increment_and_trial(τij, τij_o, ηij, εij, _Gdt, dτ_r)

    # get plastic parameters (if any...)
    (; is_pl, C, sinϕ, cosϕ, η_reg, volume) = plastic_parameters

    # yield stress (GeoParams could be used here...)
    τy = @inbounds max(C * cosϕ + (P[I...] - sample_Pf(Pf, getindex, P[I...], I...)) * sinϕ, 0)

    # check if yielding; if so, compute plastic strain rate (λdQdτ),
    # plastic stress increment (dτ_pl), and update the plastic
    # multiplier (λ)
    dτij, λdQdτ = if isyielding(is_pl, τII_trial, τy)
        # derivatives plastic stress correction
        dτ_pl, λ[I...], λdQdτ = compute_dτ_pl(
            τij, dτij, τy, τII_trial, ηij, λ[I...], η_reg, dτ_r, volume
        )
        dτ_pl, λdQdτ

    else
        # in this case the plastic strain rate is a tuples of zeros
        dτij, ntuple(_ -> zero(eltype(T)), Val(N1))
    end

    # fill plastic strain rate tensor
    update_plastic_strain_rate!(ε_pl, λdQdτ, I)
    # update and correct stress
    correct_stress!(τ, τij .+ dτij, I...)

    τII[I...] = τII_ij = second_invariant((τij .+ dτij)...)
    η_vep[I...] = effective_viscosity(τII_ij, second_invariant(εij...), ηij)

    return nothing
end

# fill plastic strain rate tensor
@generated function update_plastic_strain_rate!(ε_pl::NTuple{N, T}, λdQdτ, I) where {N, T}
    return quote
        Base.@inline
        Base.@nexprs $N i -> ε_pl[i][I...] = !isinf(λdQdτ[i]) * λdQdτ[i]
    end
end

# check if plasticity is active
@inline isyielding(is_pl, τII_trial, τy) = is_pl * (τII_trial > τy)

@inline compute_dτ_r(θ_dτ, ηij, _Gdt) = inv(θ_dτ + fma(ηij, _Gdt, 1.0))

function compute_stress_increment_and_trial(
        τij::NTuple{N, T}, τij_o::NTuple{N, T}, ηij, εij::NTuple{N, T}, _Gdt, dτ_r
    ) where {N, T}
    dτij = ntuple(Val(N)) do i
        Base.@inline
        return dτ_r *
            fma(2.0 * ηij, εij[i], fma(-((τij[i] - τij_o[i])) * ηij, _Gdt, -τij[i]))
    end
    return dτij, second_invariant((τij .+ dτij)...)
end

function compute_dτ_pl(
        τij::NTuple{N, T}, dτij, τy, τII_trial, ηij, λ0, η_reg, dτ_r, volume
    ) where {N, T}
    # yield function
    F = τII_trial - τy
    # Plastic multiplier
    ν = 0.5
    λ = ν * λ0 + (1 - ν) * (F > 0.0) * F * inv(ηij * dτ_r + η_reg + volume)
    λ_τII = λ * 0.5 * inv(τII_trial)

    λdQdτ = ntuple(Val(N)) do i
        Base.@inline
        # derivatives of the plastic potential
        return (τij[i] + dτij[i]) * λ_τII
    end

    dτ_pl = ntuple(Val(N)) do i
        Base.@inline
        # corrected stress
        return fma(-dτ_r * 2.0, ηij * λdQdτ[i], dτij[i])
    end
    return dτ_pl, λ, λdQdτ
end

# update the global arrays τ::NTuple{N, AbstractArray} with the local τij::NTuple{3, Float64} at indices I::Vararg{Integer, N}
@generated function correct_stress!(
        τ, τij::NTuple{N1}, I::Vararg{Integer, N2}
    ) where {N1, N2}
    return quote
        Base.@inline
        Base.@nexprs $N1 i -> τ[i][I...] = τij[i]
    end
end

@inline function correct_stress!(τxx, τyy, τxy, τij, i, j)
    return correct_stress!((τxx, τyy, τxy), τij, i, j)
end

@inline function correct_stress!(τxx, τyy, τzz, τyz, τxz, τxy, τij, i, j, k)
    return correct_stress!((τxx, τyy, τzz, τyz, τxz, τxy), τij, i, j, k)
end

@inline isplastic(x::AbstractPlasticity) = true
@inline isplastic(x) = false

@inline plastic_params(v) = plastic_params(v.CompositeRheology[1].elements, 0.0e0)
@inline plastic_params(v, EII) = plastic_params(v.CompositeRheology[1].elements, EII)

@generated function plastic_params(v::NTuple{N, Any}, EII) where {N}
    return quote
        Base.@inline
        Base.@nexprs $N i -> begin
            vᵢ = v[i]
            if isplastic(vᵢ)
                C = soften_cohesion(vᵢ, EII)
                sinϕ, cosϕ = soften_friction_angle(vᵢ, EII)
                return (true, C, sinϕ, cosϕ, vᵢ.sinΨ.val, vᵢ.η_vp.val)
            end
        end
        (false, 0.0, 0.0, 0.0, 0.0, 0.0)
    end
end

function plastic_params_phase(
        rheology::NTuple{N, AbstractMaterialParamsStruct}, EII, ratio, kwargs
    ) where {N}
    return plastic_params_phase(rheology, EII, ratio; kwargs...)
end

function plastic_params_phase(
        rheology::NTuple{N, AbstractMaterialParamsStruct},
        EII,
        ratio;
        perturbation_C = nothing,
        kwargs...,
    ) where {N}
    @inline perturbation(::Nothing) = 1.0
    @inline perturbation(x::Real) = x

    data = _plastic_params_phase(rheology, EII, ratio)
    # average over phases
    is_pl = false
    C = sinϕ = cosϕ = sinψ = η_reg = 0.0
    for n in 1:N
        data_n = data[n] .* ratio[n]
        data[n][1] && (is_pl = true)
        C += data_n[2] * perturbation(perturbation_C)
        sinϕ += data_n[3]
        cosϕ += data_n[4]
        sinψ += data_n[5]
        η_reg += data_n[6]
    end
    return is_pl, C, sinϕ, cosϕ, sinψ, η_reg
end

@generated function _plastic_params_phase(
        rheology::NTuple{N, AbstractMaterialParamsStruct}, EII, ratio
    ) where {N}
    return quote
        Base.@inline
        empty_args = false, 0.0, 0.0, 0.0, 0.0, 0.0
        Base.@nexprs $N i ->
        a_i = ratio[i] == 0 ? empty_args : plastic_params(rheology[i], EII)
        Base.@ncall $N tuple a
    end
end

@inline function cache_tensors(
        τ::NTuple{3, Any}, τ_old::NTuple{3, Any}, ε::NTuple{3, Any}, I::Vararg{Integer, 2}
    )
    Base.@propagate_inbounds @inline av_shear(A) = sum(_gather(A, I...)) / 4

    # unpack
    εxx, εyy, εxy = ε
    τxx, τyy, τxy = τ
    τxx_old, τyy_old, τxy_old = τ_old
    # index
    εij = @inbounds εxx[I...], εyy[I...], av_shear(εxy)
    τij = @inbounds τxx[I...], τyy[I...], τxy[I...]
    τij_o = @inbounds τxx_old[I...], τyy_old[I...], τxy_old[I...]

    return τij, τij_o, εij
end

@inline function cache_tensors(
        τ::NTuple{3, Any}, τ_old::NTuple{3, Any}, ε::NTuple{3, Any}, ε_pl::NTuple{3, Any}, I::Vararg{Integer, 2}
    )
    Base.@propagate_inbounds @inline av_shear(A) = sum(_gather(A, I...)) / 4

    # unpack
    εxx, εyy, εxy = ε
    εxx_pl, εyy_pl, εxy_pl = ε_pl
    τxx, τyy, τxy = τ
    τxx_old, τyy_old, τxy_old = τ_old
    # index
    εij = @inbounds εxx[I...], εyy[I...], av_shear(εxy)
    εij_pl = @inbounds εxx_pl[I...], εyy_pl[I...], av_shear(εxy_pl)
    τij = @inbounds τxx[I...], τyy[I...], τxy[I...]
    τij_o = @inbounds τxx_old[I...], τyy_old[I...], τxy_old[I...]

    return τij, τij_o, εij, εij_pl
end

@inline function cache_tensors(
        τ::NTuple{6, Any}, τ_old::NTuple{6, Any}, ε::NTuple{6, Any}, I::Vararg{Integer, 3}
    )
    Base.@propagate_inbounds @inline av_yz(A) = _av_yz(A, I...)
    Base.@propagate_inbounds @inline av_xz(A) = _av_xz(A, I...)
    Base.@propagate_inbounds @inline av_xy(A) = _av_xy(A, I...)

    # unpack
    εxx, εyy, εzz, εyz, εxz, εxy = ε
    τxx, τyy, τzz, τyz, τxz, τxy = τ
    τxx_old, τyy_old, τzz_old, τyz_old, τxz_old, τxy_old = τ_old

    # normal components of the strain rate and old-stress tensors
    ε_normal = @inbounds εxx[I...], εyy[I...], εzz[I...]
    # shear components of the strain rate and old-stress tensors
    ε_shear = @inbounds av_yz(εyz), av_xz(εxz), av_xy(εxy)
    # cache ij-th components of the tensors into a tuple in Voigt notation
    εij = (ε_normal..., ε_shear...)
    τij = @inbounds τxx[I...], τyy[I...], τzz[I...], τyz[I...], τxz[I...], τxy[I...]
    τij_o = @inbounds τxx_old[I...], τyy_old[I...], τzz_old[I...], τyz_old[I...], τxz_old[I...], τxy_old[I...]

    return τij, τij_o, εij
end

@inline function cache_tensors(
        τ::NTuple{6, Any}, τ_old::NTuple{6, Any}, ε::NTuple{6, Any}, ε_pl::NTuple{6, Any}, I::Vararg{Integer, 3}
    )
    Base.@propagate_inbounds @inline av_yz(A) = _av_yz(A, I...)
    Base.@propagate_inbounds @inline av_xz(A) = _av_xz(A, I...)
    Base.@propagate_inbounds @inline av_xy(A) = _av_xy(A, I...)

    # unpack
    εxx, εyy, εzz, εyz, εxz, εxy = ε
    εxx_pl, εyy_pl, εzz_pl, εyz_pl, εxz_pl, εxy_pl = ε_pl
    τxx, τyy, τzz, τyz, τxz, τxy = τ
    τxx_old, τyy_old, τzz_old, τyz_old, τxz_old, τxy_old = τ_old

    # normal components of the strain rate and old-stress tensors
    ε_normal = @inbounds εxx[I...], εyy[I...], εzz[I...]
    # shear components of the strain rate and old-stress tensors
    ε_shear = @inbounds av_yz(εyz), av_xz(εxz), av_xy(εxy)

    # normal components of the plastic strain rate
    ε_pl_normal = @inbounds εxx_pl[I...], εyy_pl[I...], εzz_pl[I...]
    # shear components of the plastic strain rate
    ε_pl_shear = @inbounds av_yz(εyz_pl), av_xz(εxz_pl), av_xy(εxy_pl)
    # cache ij-th components of the tensors into a tuple in Voigt notation
    εij = (ε_normal..., ε_shear...)
    εij_pl = (ε_pl_normal..., ε_pl_shear...)
    τij = @inbounds τxx[I...], τyy[I...], τzz[I...], τyz[I...], τxz[I...], τxy[I...]
    τij_o = @inbounds τxx_old[I...], τyy_old[I...], τzz_old[I...], τyz_old[I...], τxz_old[I...], τxy_old[I...]

    return τij, τij_o, εij, εij_pl
end

## softening kernels

@inline function soften_cohesion(
        v::DruckerPrager{T, U, U1, S1, NoSoftening}, ::T
    ) where {T, U, U1, S1}
    return v.C.val
end

@inline function soften_cohesion(
        v::DruckerPrager_regularised{T, U, U1, U2, S1, NoSoftening}, ::T
    ) where {T, U, U1, U2, S1}
    return v.C.val
end

@inline function soften_cohesion(
        v::DruckerPrager{T, U, U1, S1, S2}, EII::T
    ) where {T, U, U1, S1, S2}
    return v.softening_C(EII, v.C.val)
end

@inline function soften_cohesion(
        v::DruckerPrager_regularised{T, U, U1, U2, S1, S2}, EII::T
    ) where {T, U, U1, U2, S1, S2}
    return v.softening_C(EII, v.C.val)
end

@inline function soften_friction_angle(
        v::DruckerPrager{T, U, U1, NoSoftening, S2}, ::T
    ) where {T, U, U1, S2}
    return (v.sinϕ.val, v.cosϕ.val)
end

@inline function soften_friction_angle(
        v::DruckerPrager_regularised{T, U, U1, U2, NoSoftening, S2}, ::T
    ) where {T, U, U1, U2, S2}
    return (v.sinϕ.val, v.cosϕ.val)
end

@inline function soften_friction_angle(
        v::DruckerPrager{T, U, U1, S1, S2}, EII::T
    ) where {T, U, U1, S1, S2}
    ϕ = v.softening_ϕ(EII, v.ϕ.val)
    return sincosd(ϕ)
end

@inline function soften_friction_angle(
        v::DruckerPrager_regularised{T, U, U1, U2, S1, S2}, EII::T
    ) where {T, U, U1, U2, S1, S2}
    ϕ = v.softening_ϕ(EII, v.ϕ.val)
    return sincosd(ϕ)
end

@inline function soften_cohesion(
        v::DruckerPragerCap{T, U, U1, U2, S1, NoSoftening, S3}, ::T
    ) where {T, U, U1, U2, S1, S3}
    return v.C.val
end

@inline function soften_cohesion(
        v::DruckerPragerCap{T, U, U1, U2, S1, S2, S3}, EII::T
    ) where {T, U, U1, U2, S1, S2, S3}
    return v.softening_C(EII, v.C.val)
end

@inline function soften_friction_angle(
        v::DruckerPragerCap{T, U, U1, U2, NoSoftening, S2, S3}, ::T
    ) where {T, U, U1, U2, S2, S3}
    return (v.sinϕ.val, v.cosϕ.val)
end

@inline function soften_friction_angle(
        v::DruckerPragerCap{T, U, U1, U2, S1, S2, S3}, EII::T
    ) where {T, U, U1, U2, S1, S2, S3}
    ϕ = v.softening_ϕ(EII, v.ϕ.val)
    return sincosd(ϕ)
end


# Yield function F — via GeoParams

# F for a single plastic primitive
@inline _yieldfunction_primitive(v::AbstractPlasticity, args::NamedTuple) =
    GeoParams.compute_yieldfunction(v; args...)

# Search the elements tuple of one composite rheology for the plastic primitive.
@generated function _yieldfunction_elements(elements::Tuple, args::NamedTuple)
    N = length(elements.parameters)
    return quote
        Base.@inline
        Base.@nexprs $N i -> begin
            vᵢ = elements[i]
            isplastic(vᵢ) && return _yieldfunction_primitive(vᵢ, args)
        end
        # non-plastic phase: F = τII so weighted F is not artificially damped
        return args.τII
    end
end

# Phase-weighted F (skips zero-weight phases)
@generated function _yieldfunction_weighted(
        rheology::NTuple{N, AbstractMaterialParamsStruct}, args::NamedTuple, ratio,
    ) where {N}
    return quote
        Base.@inline
        v_phases = Base.@ntuple $N i -> begin
            r = ratio[i]
            iszero(r) ? zero(args.τII) :
                r * _yieldfunction_elements(rheology[i].CompositeRheology[1].elements, args)
        end
        return sum(v_phases)
    end
end

# Public API
"""
    compute_yieldfunction_phase(rheology, phase; P, τII, EII, …)
    compute_yieldfunction_phase(rheology, ratio; P, τII, EII, …)

Evaluate the plastic yield function `F` of the `CompositeRheology` for a single phase or
for a phase-weighted mixture at a given stress state.

`rheology` is the tuple of `MaterialParams` for all phases. The second positional argument
selects the phase:
- `phase::Integer` picks the rheology of a single phase.
- `ratio::NTuple{N}` / `ratio::SVector{N}` provides per-phase volume fractions; phases with
  zero weight are skipped and the remaining contributions are summed (linear blend of `F`).

Keyword arguments are forwarded to `GeoParams.compute_yieldfunction` of the plastic
primitive (typically `P`, `τII`, `EII`). For composite rheologies without a plastic
element, `F = τII` is returned so a weighted sum is not artificially driven to zero by
elastic-only phases.
"""
@inline compute_yieldfunction_phase(
    rheology::NTuple{N, AbstractMaterialParamsStruct}, args::NamedTuple, phase::Integer,
) where {N} = _yieldfunction_elements(rheology[phase].CompositeRheology[1].elements, args)

@inline compute_yieldfunction_phase(
    rheology::NTuple{N, AbstractMaterialParamsStruct}, args::NamedTuple, ratio::NTuple{N},
) where {N} = _yieldfunction_weighted(rheology, args, ratio)

@inline compute_yieldfunction_phase(
    rheology::NTuple{N, AbstractMaterialParamsStruct}, args::NamedTuple, ratio::SVector{N},
) where {N} = _yieldfunction_weighted(rheology, args, ratio)

@inline compute_yieldfunction_phase(rheology, phase::Integer; kwargs...) =
    compute_yieldfunction_phase(rheology, (; kwargs...), phase)
@inline compute_yieldfunction_phase(rheology, ratio::NTuple{N}; kwargs...) where {N} =
    compute_yieldfunction_phase(rheology, (; kwargs...), ratio)
@inline compute_yieldfunction_phase(rheology, ratio::SVector{N}; kwargs...) where {N} =
    compute_yieldfunction_phase(rheology, (; kwargs...), ratio)


# Plastic gradients (∂Q/∂τ, ∂Q/∂P, ∂F/∂P) — via GeoParams
#
# GeoParams' ∂Q∂τ returns the engineering-convention gradient (full τ/τII on
# shear slots). The stress kernels store the plastic strain rate as a tensor
# (ε_pl_xy = γ_pl_xy/2), so we halve the shear slots here once for all phases.
# ∂F/∂P is also returned so the volume term in the plastic multiplier
# denominator can be K·dt·dFdP·dQdP.

@inline _zero_plastic_grad(τij::NTuple{N, T}, P) where {N, T} =
    ntuple(_ -> zero(T), Val(N)), zero(P), zero(P)

# Plastic gradients for a single primitive: halves shear slots of ∂Q∂τ for tensor convention
@inline function _plastic_grad_primitive(v::AbstractPlasticity, τij::NTuple{N, T}, args::NamedTuple) where {N, T}
    g = GeoParams.∂Q∂τ(v, τij; args...)
    n_normal = N == 6 ? 3 : 2                                  # 3 normals in 3D, 2 in 2D
    dQdτ = ntuple(i -> i ≤ n_normal ? g[i] : 0.5 * g[i], Val(N))
    return dQdτ, GeoParams.∂Q∂P(v, args.P; args...), GeoParams.∂F∂P(v, args.P; args...)
end

# Drucker-Prager potentials give ∂Q/∂τij = τij / (2τII) in tensor convention. GeoParams'
# per-component functions recompute τII six times and are not inlined into GPU kernels, so
# reuse the τII of `τij` that the caller passes in `args`.
@inline function _plastic_grad_primitive(v::Union{DruckerPrager, DruckerPrager_regularised}, τij::NTuple{N, T}, args::NamedTuple) where {N, T}
    τII = haskey(args, :τII) ? args.τII : second_invariant(τij)
    inv_2τII = inv(2 * τII)
    dQdτ = ntuple(i -> τij[i] * inv_2τII, Val(N))
    return dQdτ, GeoParams.∂Q∂P(v, args.P; args...), GeoParams.∂F∂P(v, args.P; args...)
end

# Older GeoParams tensor wrappers drop state keywords. The scalar cap interface
# preserves pressure and returns Aτ, the physical tensor-flow coefficient.
@inline function _plastic_grad_primitive(v::DruckerPragerCap, τij::NTuple{N, T}, args::NamedTuple) where {N, T}
    s = second_invariant(τij)
    Aτ = GeoParams.∂Q∂τII(v, s; args...)
    factor = iszero(s) ? zero(T) : Aτ / s
    return ntuple(i -> factor * τij[i], Val(N)),
        GeoParams.∂Q∂P(v, args.P; args...), GeoParams.∂F∂P(v, args.P; args...)
end

@generated function _plastic_grad_elements(elements::Tuple, τij, args::NamedTuple)
    N = length(elements.parameters)
    return quote
        Base.@inline
        Base.@nexprs $N i -> begin
            vᵢ = elements[i]
            isplastic(vᵢ) && return _plastic_grad_primitive(vᵢ, τij, args)
        end
        return _zero_plastic_grad(τij, args.P)
    end
end

# Element-wise muladd of two tuples required to make it typestable for the function below
@inline _muladd_ntuple(r, a::NTuple{M, T}, b::NTuple{M, T}) where {M, T} =
    ntuple(j -> muladd(r, a[j], b[j]), Val(M))

@generated function _plastic_grad_weighted(
        rheology::NTuple{N, AbstractMaterialParamsStruct}, args::NamedTuple, ratio, τij::NTuple{M, T},
    ) where {N, M, T}
    return quote
        Base.@inline
        dQdτ = Base.@ntuple $M _ -> zero(T)
        dQdP = zero(args.P)
        dFdP = zero(args.P)
        Base.@nexprs $N i -> begin
            r = ratio[i]
            if !iszero(r)
                dQdτ_i, dQdP_i, dFdP_i = _plastic_grad_elements(rheology[i].CompositeRheology[1].elements, τij, args)
                dQdτ = _muladd_ntuple(r, dQdτ_i, dQdτ)
                dQdP = muladd(r, dQdP_i, dQdP)
                dFdP = muladd(r, dFdP_i, dFdP)
            end
        end
        return dQdτ, dQdP, dFdP
    end
end

"""
    compute_plastic_gradients_phase(rheology, phase, τij; P, τII, EII, …) -> (dQdτ, dQdP, dFdP)
    compute_plastic_gradients_phase(rheology, ratio, τij; P, τII, EII, …) -> (dQdτ, dQdP, dFdP)

Return the plastic flow gradients required by the return-mapping update:
- `dQdτ::NTuple` — gradient of the plastic potential `Q` with respect to the deviatoric
  stress tensor `τij`, in **tensor convention** (shear slots already halved, i.e.
  `ε_pl_xy = λ * dQdτ[xy]` directly without a factor of 1/2).
- `dQdP` — scalar gradient of `Q` with respect to pressure (drives volumetric plastic
  strain rate `ε_vol_pl = -λ · dQdP`).
- `dFdP` — scalar gradient of the yield function `F` with respect to pressure; combined
  with `dQdP` it enters the volume-closure term `K·dt·dFdP·dQdP` of the λ denominator.

`τij` is the deviatoric stress at which to evaluate the gradients (typically the trial
stress). The slot ordering matches `@stress(stokes)`:
- 2D: `(xx, yy, xy)`
- 3D: `(xx, yy, zz, yz, xz, xy)`

The second positional argument selects the phase the same way as
[`compute_yieldfunction_phase`](@ref) (single `phase::Integer` or per-phase `ratio`).
For composite rheologies without a plastic element, all three return values are zero.
"""
@inline compute_plastic_gradients_phase(
    rheology::NTuple{N, AbstractMaterialParamsStruct}, args::NamedTuple, phase::Integer, τij,
) where {N} = _plastic_grad_elements(rheology[phase].CompositeRheology[1].elements, τij, args)

@inline compute_plastic_gradients_phase(
    rheology::NTuple{N, AbstractMaterialParamsStruct}, args::NamedTuple, ratio::NTuple{N}, τij,
) where {N} = _plastic_grad_weighted(rheology, args, ratio, τij)

@inline compute_plastic_gradients_phase(
    rheology::NTuple{N, AbstractMaterialParamsStruct}, args::NamedTuple, ratio::SVector{N}, τij,
) where {N} = _plastic_grad_weighted(rheology, args, ratio, τij)

@inline compute_plastic_gradients_phase(rheology, phase::Integer, τij; kwargs...) =
    compute_plastic_gradients_phase(rheology, (; kwargs...), phase, τij)
@inline compute_plastic_gradients_phase(rheology, ratio::NTuple{N}, τij; kwargs...) where {N} =
    compute_plastic_gradients_phase(rheology, (; kwargs...), ratio, τij)
@inline compute_plastic_gradients_phase(rheology, ratio::SVector{N}, τij; kwargs...) where {N} =
    compute_plastic_gradients_phase(rheology, (; kwargs...), ratio, τij)
@inline effective_viscosity(τII, εII, η) = iszero(εII) ? η : τII * 0.5 * inv(εII)

## Trial stresses

# η_ve = η / (1 + η / (G dt)) and 1 / (G dt); G = Inf gives η_ve = η.
@inline function visco_elastic(η, G, dt)
    inv_Gdt = inv(G * dt)
    return η / @muladd(1 + η * inv_Gdt), inv_Gdt
end

# Trial stress 2 η_ve (ε + τ_o / (2 G dt)) of one component; halving 1 / (G dt) is exact.
@inline visco_elastic_trial(ε, τ_o, η_ve, inv_Gdt) = 2 * η_ve * (ε + τ_o * (inv_Gdt / 2))

# Visco-elastic trial stress of one stress component at a point with phase ratios `phase_ratio`:
# a single Maxwell element with viscosity `η` (harmonic phase mean, computed by the caller) and
# the arithmetic phase mean of the shear modulus, Ḡ = Σ_p r_p G_p.
@inline function trial_stress(ε, τ_o, η, rheology, phase_ratio, dt)
    η_ve, inv_Gdt = visco_elastic(η, fn_ratio(get_shear_modulus, rheology, phase_ratio), dt)
    return visco_elastic_trial(ε, τ_o, η_ve, inv_Gdt)
end

# η_ve of `trial_stress` and η / (Ḡ dt): a stress relaxing toward the trial stress with these
# has the fixed point T - 2 η_ve λ ∂Q/∂τ.
@inline function trial_viscosity(η, rheology, phase_ratio, dt)
    η_ve, inv_Gdt = visco_elastic(η, fn_ratio(get_shear_modulus, rheology, phase_ratio), dt)
    return η_ve, η * inv_Gdt
end

# The trial stress tensor with the entries of `given` that are not `nothing` substituted.
@inline with_trial(τij, ::Nothing) = τij
@inline with_trial(τij::NTuple{N, Any}, given::NTuple{N, Any}) where {N} = map(_with_trial, τij, given)
@inline _with_trial(τ, ::Nothing) = τ
@inline _with_trial(_, g) = g

# Mean of `A` over the cells `c1` to `c4` that are valid in `ϕ`; zero when none is.
Base.@propagate_inbounds @inline function _av_valid(A, ϕ, c1, c2, c3, c4)
    v1, v2, v3, v4 = isvalid_c(ϕ, c1...), isvalid_c(ϕ, c2...), isvalid_c(ϕ, c3...), isvalid_c(ϕ, c4...)
    z = zero(eltype(A))
    s = ifelse(v1, A[c1...], z) + ifelse(v2, A[c2...], z) + ifelse(v3, A[c3...], z) + ifelse(v4, A[c4...], z)
    n = v1 + v2 + v3 + v4
    return iszero(n) ? z : s / n
end

# Mean of the cells around a vertex (2D) or an edge (3D, `av_valid_yz`, `_xz`, `_xy`) over
# those that are valid in `ϕ`, from the stencil of `clamped_indices`.
Base.@propagate_inbounds @inline av_valid(A, ::Nothing, i0, j0, ic, jc) = av_clamped(A, i0, j0, ic, jc)
Base.@propagate_inbounds @inline av_valid(A, ϕ::JustRelax.RockRatio, i0, j0, ic, jc) =
    _av_valid(A, ϕ, (i0, j0), (ic, jc), (i0, jc), (ic, j0))

Base.@propagate_inbounds @inline av_valid_yz(A, ::Nothing, Ic::Vararg{Integer, 12}) = av_clamped_yz(A, Ic...)
Base.@propagate_inbounds @inline av_valid_yz(A, ϕ::JustRelax.RockRatio, i0, j0, k0, ic, jc, kc, ::Vararg{Integer, 6}) =
    _av_valid(A, ϕ, (ic, j0, k0), (ic, jc, k0), (ic, j0, kc), (ic, jc, kc))
Base.@propagate_inbounds @inline av_valid_xz(A, ::Nothing, Ic::Vararg{Integer, 12}) = av_clamped_xz(A, Ic...)
Base.@propagate_inbounds @inline av_valid_xz(A, ϕ::JustRelax.RockRatio, i0, j0, k0, ic, jc, kc, ::Vararg{Integer, 6}) =
    _av_valid(A, ϕ, (i0, jc, k0), (ic, jc, k0), (i0, jc, kc), (ic, jc, kc))
Base.@propagate_inbounds @inline av_valid_xy(A, ::Nothing, Ic::Vararg{Integer, 12}) = av_clamped_xy(A, Ic...)
Base.@propagate_inbounds @inline av_valid_xy(A, ϕ::JustRelax.RockRatio, i0, j0, k0, ic, jc, kc, ::Vararg{Integer, 6}) =
    _av_valid(A, ϕ, (i0, j0, kc), (ic, j0, kc), (i0, jc, kc), (ic, jc, kc))

"""
    trial_buffers(stokes)

Arrays for the trial stress of the components each location owns: the normal components at
the cell centers (2D `xx`, `yy`; 3D `xx`, `yy`, `zz`) and the shear components at the
vertices (2D `xy`) or on the edges (3D `yz`, `xz`, `xy`).
"""
trial_buffers(stokes) = _trial_buffers(stokes.τ, stokes.τ.zz)
# 2D: `τ.zz` is `nothing`
_trial_buffers(τ, ::Nothing) = (; xx = similar(τ.xx), yy = similar(τ.yy), xy = similar(τ.xy))
_trial_buffers(τ, zz) = (;
    xx = similar(τ.xx), yy = similar(τ.yy), zz = similar(zz), yz = similar(τ.yz), xz = similar(τ.xz), xy = similar(τ.xy),
)

"""
    compute_trial_stress!(τ_trial, stokes, η_shear, rheology, phase_ratios, dt, ϕ, air_phase)

Visco-elastic trial stress (see `trial_stress`) of the owned components (see `trial_buffers`):
the normal components at the cell centers with the viscosity `stokes.viscosity.η`, the shear
components with the viscosity of their location: in 2D the vertex viscosity `η_shear = ηv`,
in 3D the harmonic mean of the four cells around each edge from the reciprocal center
viscosity `η_shear = η_inv`. Each with the phase ratios of its location, `air_phase` dropped.
Points masked in `ϕ` (`nothing` keeps all) get zero.
"""
function compute_trial_stress!(τ_trial, stokes, ηv, rheology, phase_ratios, dt, ϕ, air_phase)
    @parallel (@idx size(phase_ratios.vertex)) compute_trial_stress!(
        τ_trial,
        (stokes.ε.xx, stokes.ε.yy, stokes.ε.xy),
        (stokes.τ_o.xx, stokes.τ_o.yy, stokes.τ_o.xy),
        stokes.viscosity.η, ηv, ϕ, air_phase, rheology, phase_ratios.center, phase_ratios.vertex, dt,
    )
    return nothing
end

@parallel_indices (I...) function compute_trial_stress!(
        τ_trial, ε, τ_o, η, ηv, ϕ, air_phase, rheology, phase_ratios_center, phase_ratios_vertex, dt
    )
    if all(I .≤ size(τ_trial.xx))
        τ_trial.xx[I...], τ_trial.yy[I...] = if valid_stress(ϕ, Val(:center), I...)
            ratio = viscosity_phase_ratio(air_phase, phase_ratios_center[I...])
            ηij = η[I...]
            trial_stress(ε[1][I...], τ_o[1][I...], ηij, rheology, ratio, dt), trial_stress(ε[2][I...], τ_o[2][I...], ηij, rheology, ratio, dt)
        else
            zero(eltype(η)), zero(eltype(η))
        end
    end
    τ_trial.xy[I...] = if valid_stress(ϕ, Val(:vertex), I...)
        ratio = viscosity_phase_ratio(air_phase, phase_ratios_vertex[I...])
        trial_stress(ε[3][I...], τ_o[3][I...], ηv[I...], rheology, ratio, dt)
    else
        zero(eltype(η))
    end
    return nothing
end

function compute_trial_stress!(
        τ_trial::NamedTuple{(:xx, :yy, :zz, :yz, :xz, :xy)}, stokes, η_inv, rheology, phase_ratios, dt, ϕ, air_phase
    )
    (; ε, τ_o) = stokes
    @parallel (@idx size(phase_ratios.vertex)) compute_trial_stress!(
        τ_trial,
        (ε.xx, ε.yy, ε.zz, ε.yz, ε.xz, ε.xy),
        (τ_o.xx, τ_o.yy, τ_o.zz, τ_o.yz, τ_o.xz, τ_o.xy),
        stokes.viscosity.η, η_inv, ϕ, air_phase, rheology,
        phase_ratios.center, (phase_ratios.yz, phase_ratios.xz, phase_ratios.xy), dt, periodic_dims(stokes),
    )
    return nothing
end

@parallel_indices (I...) function compute_trial_stress!(
        τ_trial, ε, τ_o, η, η_inv, ϕ, air_phase, rheology, phase_ratios_center, phase_ratios_edge, dt, periodic
    )
    ni = size(η)
    z = zero(eltype(η))
    if all(I .≤ ni)
        τ_trial.xx[I...], τ_trial.yy[I...], τ_trial.zz[I...] = if valid_stress(ϕ, Val(:center), I...)
            ratio = viscosity_phase_ratio(air_phase, phase_ratios_center[I...])
            ηij = η[I...]
            (
                trial_stress(ε[1][I...], τ_o[1][I...], ηij, rheology, ratio, dt),
                trial_stress(ε[2][I...], τ_o[2][I...], ηij, rheology, ratio, dt),
                trial_stress(ε[3][I...], τ_o[3][I...], ηij, rheology, ratio, dt),
            )
        else
            z, z, z
        end
    end
    # edges: harmonic mean of the four cells around them; the stencil wraps across a periodic seam
    Ic = clamped_indices(ni, periodic, I...)
    if all(I .≤ size(τ_trial.yz))
        τ_trial.yz[I...] = if valid_stress(ϕ, Val(:yz), I...)
            ratio = viscosity_phase_ratio(air_phase, phase_ratios_edge[1][I...])
            trial_stress(ε[4][I...], τ_o[4][I...], harm_inv_clamped_yz(η_inv, Ic...), rheology, ratio, dt)
        else
            z
        end
    end
    if all(I .≤ size(τ_trial.xz))
        τ_trial.xz[I...] = if valid_stress(ϕ, Val(:xz), I...)
            ratio = viscosity_phase_ratio(air_phase, phase_ratios_edge[2][I...])
            trial_stress(ε[5][I...], τ_o[5][I...], harm_inv_clamped_xz(η_inv, Ic...), rheology, ratio, dt)
        else
            z
        end
    end
    if all(I .≤ size(τ_trial.xy))
        τ_trial.xy[I...] = if valid_stress(ϕ, Val(:xy), I...)
            ratio = viscosity_phase_ratio(air_phase, phase_ratios_edge[3][I...])
            trial_stress(ε[6][I...], τ_o[6][I...], harm_inv_clamped_xy(η_inv, Ic...), rheology, ratio, dt)
        else
            z
        end
    end
    return nothing
end
