# Viscous
function compute_stress_increment(τij::Real, τij_o::Real, ηij, εij::Real, _Gdt, dτ_r)
    dτij = dτ_r * fma(2.0 * ηij, εij, fma(-(τij - τij_o) * ηij, _Gdt, -τij))
    return dτij
end

function compute_stress_increment(
        τij::NTuple{N}, τij_o::NTuple{N}, ηij, εij::NTuple{N}, _Gdt, dτ_r
    ) where {N}
    dτij = ntuple(Val(N)) do i
        Base.@_inline_meta
        return dτ_r *
            fma(2.0 * ηij, εij[i], fma(-((τij[i] - τij_o[i])) * ηij, _Gdt, -τij[i]))
    end
    return dτij
end

@parallel_indices (i, j) function compute_τ!(
        τxx::AbstractArray{T, 2}, τyy, τxy, εxx, εyy, εxy, η, θ_dτ
    ) where {T}
    @inline av(A) = _av_ai_clamped(A, i, j)

    _Gdt = 0

    if all((i, j) .≤ size(τxx))
        ηij = η[i, j]
        dτ_r = compute_dτ_r(θ_dτ, ηij, _Gdt)

        Δτxx = compute_stress_increment(τxx[i, j], 0.0e0, ηij, εxx[i, j], _Gdt, dτ_r)
        τxx[i, j] += Δτxx

        Δτyy = compute_stress_increment(τyy[i, j], 0.0e0, ηij, εyy[i, j], _Gdt, dτ_r)
        τyy[i, j] += Δτyy
    end

    if all((i, j) .≤ size(τxy))
        ηij = av(η)
        dτ_r = compute_dτ_r(θ_dτ, ηij, _Gdt)
        Δτxy = compute_stress_increment(τxy[i, j], 0.0e0, ηij, εxy[i, j], _Gdt, dτ_r)
        τxy[i, j] += Δτxy
    end
    return nothing
end

# Visco-elastic

@parallel_indices (i, j) function compute_τ!(
        τxx::AbstractArray{T, 2}, τyy, τxy, τxx_o, τyy_o, τxy_o, εxx, εyy, εxy, η, G, θ_dτ, dt
    ) where {T}
    @inline av(A) = _av_ai_clamped(A, i, j)

    if all((i, j) .≤ size(τxx))
        _Gdt = inv(G[i, j] * dt)
        ηij = η[i, j]
        dτ_r = compute_dτ_r(θ_dτ, ηij, _Gdt)

        Δτxx = compute_stress_increment(τxx[i, j], τxx_o[i, j], ηij, εxx[i, j], _Gdt, dτ_r)
        τxx[i, j] += Δτxx

        Δτyy = compute_stress_increment(τyy[i, j], τyy_o[i, j], ηij, εyy[i, j], _Gdt, dτ_r)
        τyy[i, j] += Δτyy
    end

    if all((i, j) .≤ size(τxy))
        ηij = av(η)
        _Gdt = inv(av(G) * dt)
        dτ_r = compute_dτ_r(θ_dτ, ηij, _Gdt)
        Δτxy = compute_stress_increment(
            τxy[i, j], τxy_o[i, j], ηij, εxy[i, j], _Gdt, dτ_r
        )
        τxy[i, j] += Δτxy
    end

    return nothing
end

@parallel_indices (i, j) function compute_τ!(
        τxx::AbstractArray{T, 2}, # centers
        τyy, # centers
        τxy, # centers
        τxx_o, # centers
        τyy_o, # centers
        τxy_o, # centers
        εxx, # centers
        εyy, # centers
        εxy, # vertices
        η, # centers
        θ_dτ,
        dt,
        phase_center,
        rheology,
    ) where {T}
    @inline av(A) = _av_a(A, i, j)

    # Normal components
    phase = phase_center[i, j]
    _Gdt = inv(fn_ratio(get_shear_modulus, rheology, phase) * dt)
    η_ij = η[i, j]

    multiplier = inv(θ_dτ + η_ij * _Gdt + 1.0)

    τxx[i, j] +=
        (-(τxx[i, j] - τxx_o[i, j]) * η_ij * _Gdt - τxx[i, j] + 2.0 * η_ij * εxx[i, j]) *
        multiplier
    τyy[i, j] +=
        (-(τyy[i, j] - τyy_o[i, j]) * η_ij * _Gdt - τyy[i, j] + 2.0 * η_ij * εyy[i, j]) *
        multiplier
    τxy[i, j] +=
        (-(τxy[i, j] - τxy_o[i, j]) * η_ij * _Gdt - τxy[i, j] + 2.0 * η_ij * av(εxy)) *
        multiplier

    return nothing
end

@parallel_indices (i, j) function compute_τ_vertex!(
        τxy::AbstractArray{T, 2}, εxy, η, θ_dτ
    ) where {T}
    @inline harm(A) = _harm_a(A, i, j)

    # Shear components
    if all((i, j) .< size(τxy) .- 1)
        I = i + 1, j + 1
        av_η_ij = harm(η)
        denominator = inv(θ_dτ + 1.0)

        τxy[I...] += (-τxy[I...] + 2.0 * av_η_ij * εxy[I...]) * denominator
    end

    return nothing
end

@parallel_indices (i, j, k) function compute_τ!(
        τxx::AbstractArray{T, 3},
        τyy,
        τzz,
        τyz,
        τxz,
        τxy,
        τxx_o,
        τyy_o,
        τzz_o,
        τyz_o,
        τxz_o,
        τxy_o,
        εxx,
        εyy,
        εzz,
        εyz,
        εxz,
        εxy,
        η,
        G,
        dt,
        θ_dτ,
    ) where {T}
    av_xy(A) = _av_xyi_clamped(A, i, j, k)
    av_xz(A) = _av_xzi_clamped(A, i, j, k)
    av_yz(A) = _av_yzi_clamped(A, i, j, k)
    get(x) = x[i, j, k]
    av_xy(::Nothing) = Inf
    av_xz(::Nothing) = Inf
    av_yz(::Nothing) = Inf
    get(::Nothing) = Inf

    @inbounds begin
        if all((i, j, k) .≤ size(τxx))
            _Gdt = inv(get(G) * dt)
            ηij = get(η)
            dτ_r = compute_dτ_r(θ_dτ, ηij, _Gdt)

            # Compute τ_xx
            Δτxx = compute_stress_increment(get(τxx), get(τxx_o), ηij, get(εxx), _Gdt, dτ_r)
            τxx[i, j, k] += Δτxx
            # Compute τ_yy
            Δτyy = compute_stress_increment(get(τyy), get(τyy_o), ηij, get(εyy), _Gdt, dτ_r)
            τyy[i, j, k] += Δτyy
            # Compute τ_zz
            Δτzz = compute_stress_increment(get(τzz), get(τzz_o), ηij, get(εzz), _Gdt, dτ_r)
            τzz[i, j, k] += Δτzz
        end
        # Compute τ_xy
        if all((i, j, k) .≤ size(τxy))
            ηij = av_xy(η)
            _Gdt = inv(av_xy(G) * dt)
            dτ_r = compute_dτ_r(θ_dτ, ηij, _Gdt)
            Δτxy = compute_stress_increment(
                τxy[i, j, k], τxy_o[i, j, k], ηij, εxy[i, j, k], _Gdt, dτ_r
            )
            τxy[i, j, k] += Δτxy
        end
        # Compute τ_xz
        if all((i, j, k) .≤ size(τxz))
            ηij = av_xz(η)
            _Gdt = inv(av_xz(G) * dt)
            dτ_r = compute_dτ_r(θ_dτ, ηij, _Gdt)
            Δτxz = compute_stress_increment(
                τxz[i, j, k], τxz_o[i, j, k], ηij, εxz[i, j, k], _Gdt, dτ_r
            )
            τxz[i, j, k] += Δτxz
        end
        # Compute τ_yz
        if all((i, j, k) .≤ size(τyz))
            ηij = av_yz(η)
            _Gdt = inv(av_yz(G) * dt)
            dτ_r = compute_dτ_r(θ_dτ, ηij, _Gdt)
            Δτyz = compute_stress_increment(
                τyz[i, j, k], τyz_o[i, j, k], ηij, εyz[i, j, k], _Gdt, dτ_r
            )
            τyz[i, j, k] += Δτyz
        end
    end
    return nothing
end

@parallel_indices (i, j, k) function compute_τ_vertex!(
        τyz, τxz, τxy, εyz, εxz, εxy, ηvep, θ_dτ
    )
    harm_xy(A) = _harm_xyi_clamped(A, i, j, k)
    harm_xz(A) = _harm_xzi_clamped(A, i, j, k)
    harm_yz(A) = _harm_yzi_clamped(A, i, j, k)
    get(x) = x[i, j, k]

    @inbounds begin
        # Compute τ_xy
        if all((i, j, k) .≤ size(τxy))
            η_ij = harm_xy(ηvep)
            denominator = inv(θ_dτ + 1.0)
            τxy[i, j, k] += (-get(τxy) + 2.0 * η_ij * get(εxy)) * denominator
        end

        # Compute τ_xz
        if all((i, j, k) .≤ size(τxz))
            η_ij = harm_xz(ηvep)
            denominator = inv(θ_dτ + 1.0)
            τxz[i, j, k] += (-get(τxz) + 2.0 * η_ij * get(εxz)) * denominator
        end
        # Compute τ_yz
        if all((i, j, k) .≤ size(τyz))
            η_ij = harm_yz(ηvep)
            denominator = inv(θ_dτ + 1.0)
            τyz[i, j, k] += (-get(τyz) + 2.0 * η_ij * get(εyz)) * denominator
        end
    end
    return nothing
end

# Single phase visco-elasto-plastic flow

@parallel_indices (I...) function compute_τ_nonlinear!(
        τ,     # @ centers
        τII,   # @ centers
        τ_old, # @ centers
        ε,     # @ vertices
        ε_pl,  # @ centers
        EII,   # accumulated plastic strain rate @ centers
        ε_vol_pl, # volumetric plastic strain rate @ centers
        P,
        Pf,
        θ,
        η,
        η_vep,
        λ,
        rheology,
        dt,
        θ_dτ,
        args,
    )

    # numerics
    ηij = η[I...]
    _Gdt = inv(get_shear_modulus(rheology[1]) * dt)
    dτ_r = compute_dτ_r(θ_dτ, ηij, _Gdt)

    # get plastic parameters (if any...)
    is_pl, C, sinϕ, cosϕ, sinψ, η_reg = plastic_params_phase(
        rheology, EII[I...], 1, getindex_NamedTuple(args, I...)
    )

    # plastic volumetric change K * dt * sinϕ * sinψ
    K = get_bulk_modulus(rheology[1])
    volume = isinf(K) ? 0.0 : K * dt * sinϕ * sinψ
    plastic_parameters = (; is_pl, C, sinϕ, cosϕ, η_reg, volume)

    if has_tensile_cap(rheology, 1)
        θ[I...], ε_vol_pl[I...] = update_cap_stress!(
            τ, τII, τ_old, ε, ε_pl, η_vep, λ, rheology, 1,
            P[I...], EII[I...], ηij, dτ_r, _Gdt, K * dt, η_reg, I...;
            Pf = sample_Pf(Pf, getindex, P[I...], I...),
        )
    else
        _compute_τ_nonlinear!(
            τ, τII, τ_old, ε, ε_pl, P, Pf, ηij, η_vep, λ, dτ_r, _Gdt, plastic_parameters, I...
        )
        # ε_vol_pl = -λ dQ/dP = λ sinψ, the rate the augmented pressure below is built from
        ε_vol_pl[I...] = λ[I...] * sinψ
        θ[I...] = P[I...] + (isinf(K) ? 0.0 : K * dt * ε_vol_pl[I...])
    end

    return nothing
end

# multi phase visco-elasto-plastic flow, where phases are defined in the cell center
@parallel_indices (I...) function compute_τ_nonlinear!(
        τ,      # @ centers
        τII,    # @ centers
        τ_old,  # @ centers
        ε,      # @ vertices
        ε_pl,   # @ centers
        EII,    # accumulated plastic strain rate @ centers
        ε_vol_pl::AbstractArray, # volumetric plastic strain @ centers
        EVol_pl,              # accumulated volumetric plastic strain invariant @ centers
        P,
        Pf,
        θ,
        η,
        η_vep,
        λ,
        phase_center,
        rheology,
        dt,
        θ_dτ,
        args,
    )
    # numerics
    ηij = @inbounds η[I...]
    phase = @inbounds phase_center[I...]
    _Gdt = inv(fn_ratio(get_shear_modulus, rheology, phase) * dt)
    dτ_r = compute_dτ_r(θ_dτ, ηij, _Gdt)

    # get plastic parameters (if any...)
    is_pl, C, sinϕ, cosϕ, sinψ, η_reg = plastic_params_phase(rheology, EII[I...], phase)

    # plastic volumetric change K * dt * sinϕ * sinψ
    K = fn_ratio(get_bulk_modulus, rheology, phase)
    volume = isinf(K) ? 0.0 : K * dt * sinϕ * sinψ
    plastic_parameters = (; is_pl, C, sinϕ, cosϕ, η_reg, volume)

    if has_tensile_cap(rheology, phase)
        θ[I...], ε_vol_pl[I...] = update_cap_stress!(
            τ, τII, τ_old, ε, ε_pl, η_vep, λ, rheology, phase,
            P[I...], EII[I...], ηij, dτ_r, _Gdt, K * dt, η_reg, I...;
            Pf = sample_Pf(Pf, getindex, P[I...], I...),
        )
    else
        _compute_τ_nonlinear!(
            τ, τII, τ_old, ε, ε_pl, P, Pf, ηij, η_vep, λ, dτ_r, _Gdt, plastic_parameters, I...
        )
        @inbounds θ[I...] = P[I...] + (isinf(K) ? 0.0 : K * dt * λ[I...] * sinψ)
    end

    return nothing
end

## Accumulate tensor
"""
    accumulate_tensor!(II, A::JustRelax.SymmetricTensor, dt)

Accumulate the second invariant of the symmetric tensor `A` over a time step:
`II[I] += dt * A_II[I]`.

The tensor components are gathered onto the cell centers where `II` lives, so `A` may hold
its shear components on the vertices. Used to integrate the deviatoric plastic strain
rate `ε_pl` into `EII_pl`; the volumetric counterpart is [`accumulate_vol!`](@ref).
"""
function accumulate_tensor!(II, A::JustRelax.SymmetricTensor, dt)
    return accumulate_tensor!(backend(A), II, A, dt)
end

function accumulate_tensor!(::ModuleTrait, II, A::JustRelax.SymmetricTensor, dt)
    _accumulate_tensor!(II, A, dt)
    return nothing
end

function _accumulate_tensor!(II, A::JustRelax.SymmetricTensor, dt)
    ni = size(II)
    @parallel (@idx ni) accumulate_tensor_kernel!(II, @tensor(A)..., dt)
    return nothing
end

@parallel_indices (I...) function accumulate_tensor_kernel!(
        II, xx, yy, xy, dt
    )

    # convenience closures
    @inline gather(A) = _gather(A, I...)

    @inbounds begin
        ε_pl = xx[I...], yy[I...], gather(xy)
        II[I...] += second_invariant_staggered(ε_pl...) * dt
    end

    return nothing
end

@parallel_indices (I...) function accumulate_tensor_kernel!(
        II, xx, yy, zz, yz, xz, xy, dt
    )
    # convenience closures
    @inline gather_yz(A) = _gather_yz(A, I...)
    @inline gather_xz(A) = _gather_xz(A, I...)
    @inline gather_xy(A) = _gather_xy(A, I...)

    @inbounds begin
        ε_pl = xx[I...], yy[I...], zz[I...], gather_yz(yz), gather_xz(xz), gather_xy(xy)
        II[I...] += second_invariant_staggered(ε_pl...) * dt
    end

    return nothing
end

"""
    accumulate_vol!(EVol_pl, ε_vol_pl, dt)

Accumulate the volumetric plastic strain over a time step:
`EVol_pl[I] += dt * ε_vol_pl[I]`.

`ε_vol_pl` is the volumetric plastic strain *rate* at cell centers
(`= λ · (-dQ/dP)`, set inside the stress kernel), and is the volumetric counterpart of the
deviatoric `ε_pl`. `EVol_pl` is the running invariant accumulated through time and is
distinct from `EII_pl` (which integrates the second invariant of the deviatoric plastic
strain rate via [`accumulate_tensor!`](@ref)).
"""
function accumulate_vol!(EVol_pl::AbstractArray, ε_vol_pl::AbstractArray, dt)
    return accumulate_vol!(backend(EVol_pl), EVol_pl, ε_vol_pl, dt)
end

function accumulate_vol!(::ModuleTrait, EVol_pl, ε_vol_pl, dt)
    _accumulate_vol!(EVol_pl, ε_vol_pl, dt)
    return nothing
end

function _accumulate_vol!(EVol_pl::AbstractArray, ε_vol_pl::AbstractArray, dt)
    ni = size(EVol_pl)
    @parallel (@idx ni) accumulate_vol_kernel!(EVol_pl, ε_vol_pl, dt)
    return nothing
end

@parallel_indices (I...) function accumulate_vol_kernel!(
        EVol_pl, ε_vol_pl, dt
    )
    @inbounds EVol_pl[I...] += dt * ε_vol_pl[I...]
    return nothing
end

"""
    tensor_invariant!(A::JustRelax.SymmetricTensor)

Compute the tensor invariant of the given symmetric tensor `A`.

# Arguments
- `A::JustRelax.SymmetricTensor`: The input symmetric tensor.
"""
function tensor_invariant!(A::JustRelax.SymmetricTensor)
    tensor_invariant!(backend(A), A)
    return nothing
end

function tensor_invariant!(::ModuleTrait, A::JustRelax.SymmetricTensor)
    return _tensor_invariant!(A)
end

function _tensor_invariant!(A::JustRelax.SymmetricTensor)
    ni = size(A.II)
    @parallel (@idx ni) tensor_invariant_kernel!(A.II, @tensor(A)...)
    return nothing
end

@parallel_indices (I...) function tensor_invariant_kernel!(II, xx, yy, xy)
    # convenience closure
    @inline gather(A) = _gather(A, I...)

    @inbounds begin
        τ = xx[I...], yy[I...], gather(xy)
        II[I...] = second_invariant_staggered(τ...)
    end

    return nothing
end

@parallel_indices (I...) function tensor_invariant_kernel!(II, xx, yy, zz, yz, xz, xy)

    # convenience closures
    @inline gather_yz(A) = _gather_yz(A, I...)
    @inline gather_xz(A) = _gather_xz(A, I...)
    @inline gather_xy(A) = _gather_xy(A, I...)

    @inbounds begin
        τ = xx[I...], yy[I...], zz[I...], gather_yz(yz), gather_xz(xz), gather_xy(xy)
        II[I...] = second_invariant_staggered(τ...)
    end

    return nothing
end

#####

"""
    clamped_indices(ni, [periodic,] I...)

Cell indices of the stencil around vertex `I` on a grid of `ni` cells, kept in range.

Outside a periodic direction an index that falls off the grid is clamped onto its in-range
neighbour, so a vertex-centred average degenerates to the one-sided average of the cells that
do exist. A direction listed in `periodic` has no edge: the cell on the far side of the seam is
a real neighbour, so the index wraps onto it and both copies of the seam plane see the same
stencil. Omitting `periodic` clamps every direction.

In 3D the raw `I` is appended: arrays with `n + 1` entries along a vertex direction must be
indexed with it, since clamping to the `n` cells would drop their last plane.
"""
# A branch, not `ifelse`: `mod1` is a 64-bit integer division, costly on GPUs, and the
# condition is uniform across a launch, so the branch does not diverge. On an RTX 3080 the 2D
# DYREL stress kernel at 2048² cells takes 4.6 ms with the branch and 5.9 ms with `ifelse`.
Base.@propagate_inbounds @inline _clamped_index(i, n, periodic::Bool) =
    periodic ? mod1(i, n) : clamp(i, 1, n)

Base.@propagate_inbounds @inline function clamped_indices(
        ni::NTuple{3, Integer}, periodic::NTuple{3, Bool}, i, j, k
    )
    nx, ny, nz = ni
    px, py, pz = periodic
    i0 = _clamped_index(i - 1, nx, px)
    ic = _clamped_index(i, nx, px)
    i1 = _clamped_index(i + 1, nx, px)
    j0 = _clamped_index(j - 1, ny, py)
    jc = _clamped_index(j, ny, py)
    j1 = _clamped_index(j + 1, ny, py)
    k0 = _clamped_index(k - 1, nz, pz)
    kc = _clamped_index(k, nz, pz)
    k1 = _clamped_index(k + 1, nz, pz)
    return i0, j0, k0, ic, jc, kc, i1, j1, k1, i, j, k
end

Base.@propagate_inbounds @inline clamped_indices(ni::NTuple{3, Integer}, i, j, k) =
    clamped_indices(ni, (false, false, false), i, j, k)

Base.@propagate_inbounds @inline function av_clamped_yz(A, i0, j0, k0, ic, jc, kc, ::Vararg{Integer, N}) where {N}
    return 0.25 * (A[ic, j0, k0] + A[ic, jc, k0] + A[ic, j0, kc] + A[ic, jc, kc])
end

Base.@propagate_inbounds @inline function av_clamped_xz(A, i0, j0, k0, ic, jc, kc, ::Vararg{Integer, N}) where {N}
    return 0.25 * (A[i0, jc, k0] + A[ic, jc, k0] + A[i0, jc, kc] + A[ic, jc, kc])
end

Base.@propagate_inbounds @inline function av_clamped_xy(A, i0, j0, k0, ic, jc, kc, ::Vararg{Integer, N}) where {N}
    return 0.25 * (A[i0, j0, kc] + A[ic, j0, kc] + A[i0, jc, kc] + A[ic, jc, kc])
end

Base.@propagate_inbounds @inline function harm_clamped_yz(A, i0, j0, k0, ic, jc, kc, ::Vararg{Integer, N}) where {N}
    return 4 / (1 / A[ic, j0, k0] + 1 / A[ic, jc, k0] + 1 / A[ic, j0, kc] + 1 / A[ic, jc, kc])
end

Base.@propagate_inbounds @inline function harm_clamped_xz(A, i0, j0, k0, ic, jc, kc, ::Vararg{Integer, N}) where {N}
    return 4 / (1 / A[i0, jc, k0] + 1 / A[ic, jc, k0] + 1 / A[i0, jc, kc] + 1 / A[ic, jc, kc])
end

Base.@propagate_inbounds @inline function harm_clamped_xy(A, i0, j0, k0, ic, jc, kc, ::Vararg{Integer, N}) where {N}
    return 4 / (1 / A[i0, j0, kc] + 1 / A[ic, j0, kc] + 1 / A[i0, jc, kc] + 1 / A[ic, jc, kc])
end

# The same harmonic means from stored reciprocals `A_inv = 1 ./ A`: one division instead of five,
# and bitwise equal to the above because the reciprocals and the summation order are the same.
Base.@propagate_inbounds @inline function harm_inv_clamped_yz(A_inv, i0, j0, k0, ic, jc, kc, ::Vararg{Integer, N}) where {N}
    return 4 / (A_inv[ic, j0, k0] + A_inv[ic, jc, k0] + A_inv[ic, j0, kc] + A_inv[ic, jc, kc])
end

Base.@propagate_inbounds @inline function harm_inv_clamped_xz(A_inv, i0, j0, k0, ic, jc, kc, ::Vararg{Integer, N}) where {N}
    return 4 / (A_inv[i0, jc, k0] + A_inv[ic, jc, k0] + A_inv[i0, jc, kc] + A_inv[ic, jc, kc])
end

Base.@propagate_inbounds @inline function harm_inv_clamped_xy(A_inv, i0, j0, k0, ic, jc, kc, ::Vararg{Integer, N}) where {N}
    return 4 / (A_inv[i0, j0, kc] + A_inv[ic, j0, kc] + A_inv[i0, jc, kc] + A_inv[ic, jc, kc])
end

# Averages of one shear component onto the edge of another. Along the directions in which
# both edges sit on vertices, or the averaged component sits on vertices, the raw indices
# `i, j, k` address all `n + 1` planes; only cell-centred directions are clamped.

# on yz (x-centre i, y-vertex j, z-vertex k)
Base.@propagate_inbounds @inline function av_clamped_yz_z(A, i0, j0, k0, ic, jc, kc, i1, j1, k1, i, j, k)
    # A on xy edges (x-vertex, y-vertex, z-centre)
    return 0.25 * (A[i, j, k0] + A[i + 1, j, k0] + A[i, j, kc] + A[i + 1, j, kc])
end

Base.@propagate_inbounds @inline function av_clamped_yz_y(A, i0, j0, k0, ic, jc, kc, i1, j1, k1, i, j, k)
    # A on xz edges (x-vertex, y-centre, z-vertex)
    return 0.25 * (A[i, j0, k] + A[i + 1, j0, k] + A[i, jc, k] + A[i + 1, jc, k])
end

# on xz (x-vertex i, y-centre j, z-vertex k)
Base.@propagate_inbounds @inline function av_clamped_xz_z(A, i0, j0, k0, ic, jc, kc, i1, j1, k1, i, j, k)
    # A on xy edges (x-vertex, y-vertex, z-centre)
    return 0.25 * (A[i, j, k0] + A[i, j + 1, k0] + A[i, j, kc] + A[i, j + 1, kc])
end

Base.@propagate_inbounds @inline function av_clamped_xz_x(A, i0, j0, k0, ic, jc, kc, i1, j1, k1, i, j, k)
    # A on yz edges (x-centre, y-vertex, z-vertex)
    return 0.25 * (A[i0, j, k] + A[ic, j, k] + A[ic, j + 1, k] + A[i0, j + 1, k])
end

# on xy (x-vertex i, y-vertex j, z-centre k)
Base.@propagate_inbounds @inline function av_clamped_xy_y(A, i0, j0, k0, ic, jc, kc, i1, j1, k1, i, j, k)
    # A on xz edges (x-vertex, y-centre, z-vertex)
    return 0.25 * (A[i, j0, k] + A[i, jc, k] + A[i, j0, k + 1] + A[i, jc, k + 1])
end

Base.@propagate_inbounds @inline function av_clamped_xy_x(A, i0, j0, k0, ic, jc, kc, i1, j1, k1, i, j, k)
    # A on yz edges (x-centre, y-vertex, z-vertex)
    return 0.25 * (A[i0, j, k] + A[ic, j, k] + A[i0, j, k + 1] + A[ic, j, k + 1])
end

# Passes of `update_stresses_center_vertex_ps!` and `update_stresses_center_vertex!`, one launch
# each. A pass reads only the trial stress and the stress of its own location.
const STRESS_PASSES_2D = (Val(:vertex), Val(:center))
const STRESS_PASSES_3D = (Val(:yz), Val(:xz), Val(:xy), Val(:center))

# Return mapping at an edge on its trial tensor `Tij`; the stored shear stress `τ`, the owned
# component `k` of `Tij`, relaxes in pseudo-time toward its result T - 2 η_ve Σ_p r_p λ_p ∂Q_p/∂τ.
Base.@propagate_inbounds @inline function edge_stress_APT!(
        τ, ε_pl, λ, Tij, k, η, P, Pf, EII, phase, rheology, relλ, dt, θ_dτ, I::Vararg{Integer, 3}
    )
    η_ve, η_Gdt = trial_viscosity(η, rheology, phase, dt)
    dτ_r = inv(θ_dτ + η_Gdt + 1.0)
    λ[I...], εij_pl, _, _ = plastic_return_APT(rheology, phase, Tij, P, EII, η_ve, dt, λ[I...], relλ; Pf)
    ε_pl_k = εij_pl[k]
    τ[I...] += dτ_r * ((1 + η_Gdt) * (Tij[k] - τ[I...]) - 2 * η * ε_pl_k)
    ε_pl[I...] = ε_pl_k
    return nothing
end

# 3D kernel: return mapping on the trial tensor of each location (see `compute_trial_stress!`),
# as the 2D kernel. An edge takes its normal components from the trial stress of the four cells
# around it and its other shear components from the four nearest edges of that component.
@parallel_indices (I...) function update_stresses_center_vertex_ps!(
        pass::Val{S},         # :yz, :xz, :xy or :center (`STRESS_PASSES_3D`)
        ε::NTuple{6},         # normal components @ centers; shear components @ edges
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
    ) where {S}
    ni = size(Pr)
    Ic = clamped_indices(ni, I...)

    ## yz
    @inbounds if S === :yz && all(I .≤ size(τshear_v[1]))
        Tij = (
            av_clamped_yz(τ_trial.xx, Ic...), av_clamped_yz(τ_trial.yy, Ic...), av_clamped_yz(τ_trial.zz, Ic...),
            τ_trial.yz[I...], av_clamped_yz_y(τ_trial.xz, Ic...), av_clamped_yz_z(τ_trial.xy, Ic...),
        )
        Pv_ij = av_clamped_yz(Pr, Ic...)
        edge_stress_APT!(
            τshear_v[1], ε_pl[4], λv[1], Tij, 4, harm_clamped_yz(η, Ic...), Pv_ij,
            sample_Pf(Pf, av_clamped_yz, Pv_ij, Ic...), av_clamped_yz(EII, Ic...), phase_yz[I...],
            rheology, relλ, dt, θ_dτ, I...
        )
    end

    ## xz
    @inbounds if S === :xz && all(I .≤ size(τshear_v[2]))
        Tij = (
            av_clamped_xz(τ_trial.xx, Ic...), av_clamped_xz(τ_trial.yy, Ic...), av_clamped_xz(τ_trial.zz, Ic...),
            av_clamped_xz_x(τ_trial.yz, Ic...), τ_trial.xz[I...], av_clamped_xz_z(τ_trial.xy, Ic...),
        )
        Pv_ij = av_clamped_xz(Pr, Ic...)
        edge_stress_APT!(
            τshear_v[2], ε_pl[5], λv[2], Tij, 5, harm_clamped_xz(η, Ic...), Pv_ij,
            sample_Pf(Pf, av_clamped_xz, Pv_ij, Ic...), av_clamped_xz(EII, Ic...), phase_xz[I...],
            rheology, relλ, dt, θ_dτ, I...
        )
    end

    ## xy
    @inbounds if S === :xy && all(I .≤ size(τshear_v[3]))
        Tij = (
            av_clamped_xy(τ_trial.xx, Ic...), av_clamped_xy(τ_trial.yy, Ic...), av_clamped_xy(τ_trial.zz, Ic...),
            av_clamped_xy_x(τ_trial.yz, Ic...), av_clamped_xy_y(τ_trial.xz, Ic...), τ_trial.xy[I...],
        )
        Pv_ij = av_clamped_xy(Pr, Ic...)
        edge_stress_APT!(
            τshear_v[3], ε_pl[6], λv[3], Tij, 6, harm_clamped_xy(η, Ic...), Pv_ij,
            sample_Pf(Pf, av_clamped_xy, Pv_ij, Ic...), av_clamped_xy(EII, Ic...), phase_xy[I...],
            rheology, relλ, dt, θ_dτ, I...
        )
    end

    ## center
    if S === :center && all(I .≤ ni)
        # Material properties
        phase = @inbounds phase_center[I...]
        EII_ij = @inbounds EII[I...]
        ηij = η[I...]
        η_ve, η_Gdt = trial_viscosity(ηij, rheology, phase, dt)
        dτ_r = inv(θ_dτ + η_Gdt + 1.0)

        τij = τ[1][I...], τ[2][I...], τ[3][I...], τ[4][I...], τ[5][I...], τ[6][I...]
        εij = ε[1][I...], ε[2][I...], ε[3][I...], _av_yz(ε[4], I...), _av_xz(ε[5], I...), _av_xy(ε[6], I...)
        # shear: mean of the trial stress of the four edges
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

        τII_ij = if !iszero(λ[I...])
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
    end

    return nothing
end

# 2D kernel: return mapping on the trial tensor of each location (see `compute_trial_stress!`).
# The stored stresses (center tensor, vertex shear) relax in pseudo-time toward its result
# T - 2 η_ve Σ_p r_p λ_p ∂Q_p/∂τ (see `plastic_return_APT`). The strain-increment solver passes
# ε = Δε/dt, so the same update applies.
@parallel_indices (I...) function update_stresses_center_vertex_ps!(
        pass::Val{S},         # :vertex or :center (`STRESS_PASSES_2D`)
        ε::NTuple{3},         # normal components @ centers; shear components @ vertices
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
    ) where {S}
    ni = size(Pr)
    Ic = clamped_indices(ni, I...)

    if S === :vertex
        # interpolate to ith vertex
        Pv_ij = av_clamped(Pr, Ic...)
        Pfv_ij = sample_Pf(Pf, av_clamped, Pv_ij, Ic...)
        EIIv_ij = av_clamped(EII, Ic...)
        # normal components: mean of the trial stress of the four cells around the vertex
        Tij = av_clamped(τ_trial.xx, Ic...), av_clamped(τ_trial.yy, Ic...), τ_trial.xy[I...]

        ## vertex
        phase = @inbounds phase_vertex[I...]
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
    end

    ## center
    if S === :center && all(I .≤ ni)
        # Material properties
        phase = @inbounds phase_center[I...]
        EII_ij = @inbounds EII[I...]
        ηij = η[I...]
        η_ve, η_Gdt = trial_viscosity(ηij, rheology, phase, dt)
        dτ_r = inv(θ_dτ + η_Gdt + 1.0)

        τij = τ[1][I...], τ[2][I...], τ[3][I...]
        εij = ε[1][I...], ε[2][I...], sum(_gather(ε[3], I...)) / 4
        # shear: mean of the trial stress of the four vertices
        Tij = τ_trial.xx[I...], τ_trial.yy[I...], sum(_gather(τ_trial.xy, I...)) / 4

        # stress increments @ center
        dτij = @. dτ_r * (1 + η_Gdt) * (Tij - τij)
        τII_ij = second_invariant(dτij .+ τij)

        λ[I...], εij_pl, ε_vol_pl_ij, ΔPψ = plastic_return_APT(
            rheology, phase, Tij, Pr[I...], EII_ij, η_ve, dt, λ[I...], relλ; Pf = sample_Pf(Pf, getindex, Pr[I...], I...),
        )

        τII_ij = @inbounds if !iszero(λ[I...])
            dτij = @muladd @. dτij - 2.0 * ηij * εij_pl * dτ_r
            τij = dτij .+ τij

            # volumetric plastic strain rate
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
                @inbounds τ[i][I...] = dτij[i] .+ τij[i]
            end
            Base.@nexprs 2 i -> begin
                @inbounds ε_pl[i][I...] = 0.0
            end
            τII_ij
        end
        @inbounds τII[I...] = τII_ij
        @inbounds η_vep[I...] = effective_viscosity(τII_ij, second_invariant(εij), ηij)
        @inbounds Pr_c[I...] = Pr[I...] + ΔPψ
    end

    return nothing
end

Base.@propagate_inbounds @inline function clamped_indices(
        ni::NTuple{2, Integer}, periodic::NTuple{2, Bool}, i, j
    )
    nx, ny = ni
    px, py = periodic
    i0 = _clamped_index(i - 1, nx, px)
    ic = _clamped_index(i, nx, px)
    j0 = _clamped_index(j - 1, ny, py)
    jc = _clamped_index(j, ny, py)
    return i0, j0, ic, jc
end

Base.@propagate_inbounds @inline clamped_indices(ni::NTuple{2, Integer}, i, j) =
    clamped_indices(ni, (false, false), i, j)

Base.@propagate_inbounds @inline function av_clamped(A, i0, j0, ic, jc)
    return 0.25 * (A[i0, j0] + A[ic, jc] + A[i0, jc] + A[ic, j0])
end

Base.@propagate_inbounds @inline function harm_clamped(A, i0, j0, ic, jc)
    return 4 / (1 / A[i0, j0] + 1 / A[ic, jc] + 1 / A[i0, jc] + 1 / A[ic, j0])
end
