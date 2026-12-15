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

function compute_stress_increment(τij::Real, τij_o::Real, ηij, Δεij::Real, _G, dτ_r, dt)
    dτij = dτ_r * fma(2.0 * ηij, Δεij, fma(-(τij - τij_o) * ηij, _G, -τij * dt))
    return dτij
end

function compute_stress_increment(
        τij::NTuple{N}, τij_o::NTuple{N}, ηij, Δεij::NTuple{N}, _G, dτ_r, dt
    ) where {N}
    dτij = ntuple(Val(N)) do i
        Base.@_inline_meta
        return dτ_r *
            fma(2.0 * ηij, Δεij[i], fma(-((τij[i] - τij_o[i])) * ηij, _G, -τij[i] * dt))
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
        ηij = av_wall(η, clamped_indices(size(η), i, j)...)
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
        ηij = av_wall(η, clamped_indices(size(η), i, j)...)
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
            ηij = av_wall_xy(η, clamped_indices(size(η), i, j, k)...)
            _Gdt = inv(av_xy(G) * dt)
            dτ_r = compute_dτ_r(θ_dτ, ηij, _Gdt)
            Δτxy = compute_stress_increment(
                τxy[i, j, k], τxy_o[i, j, k], ηij, εxy[i, j, k], _Gdt, dτ_r
            )
            τxy[i, j, k] += Δτxy
        end
        # Compute τ_xz
        if all((i, j, k) .≤ size(τxz))
            ηij = av_wall_xz(η, clamped_indices(size(η), i, j, k)...)
            _Gdt = inv(av_xz(G) * dt)
            dτ_r = compute_dτ_r(θ_dτ, ηij, _Gdt)
            Δτxz = compute_stress_increment(
                τxz[i, j, k], τxz_o[i, j, k], ηij, εxz[i, j, k], _Gdt, dτ_r
            )
            τxz[i, j, k] += Δτxz
        end
        # Compute τ_yz
        if all((i, j, k) .≤ size(τyz))
            ηij = av_wall_yz(η, clamped_indices(size(η), i, j, k)...)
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
    volume = isinf(K * dt) ? 0.0 : K * dt * sinϕ * sinψ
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
        θ[I...] = P[I...] + (isinf(K * dt) ? 0.0 : K * dt * ε_vol_pl[I...])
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
    volume = isinf(K * dt) ? 0.0 : K * dt * sinϕ * sinψ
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
        @inbounds θ[I...] = P[I...] + (isinf(K * dt) ? 0.0 : K * dt * λ[I...] * sinψ)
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

function accumulate_tensor!(::CPUBackendTrait, II, A::JustRelax.SymmetricTensor, dt)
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

function accumulate_vol!(::CPUBackendTrait, EVol_pl, ε_vol_pl, dt)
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

function tensor_invariant!(::CPUBackendTrait, A::JustRelax.SymmetricTensor)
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

# Harmonic means of the reciprocals `A_inv = 1 ./ A`, with `A` extrapolated log-linearly by half a
# cell onto the edges that lie on a wall, where the clamped indices of the two sides coincide.
# Clamping alone samples the viscosity half a cell inside the wall; where it varies along the wall
# normal, the pressure in the cells along the edges of the box then does not converge.
Base.@propagate_inbounds @inline harm_inv_clamped_yz(A_inv, i0, j0, k0, ic, jc, kc, ::Vararg{Integer, N}) where {N} =
    4 / wall_sum((j, k) -> A_inv[ic, j, k], j0, jc, k0, kc, size(A_inv, 2), size(A_inv, 3))

Base.@propagate_inbounds @inline harm_inv_clamped_xz(A_inv, i0, j0, k0, ic, jc, kc, ::Vararg{Integer, N}) where {N} =
    4 / wall_sum((i, k) -> A_inv[i, jc, k], i0, ic, k0, kc, size(A_inv, 1), size(A_inv, 3))

Base.@propagate_inbounds @inline harm_inv_clamped_xy(A_inv, i0, j0, k0, ic, jc, kc, ::Vararg{Integer, N}) where {N} =
    4 / wall_sum((i, j) -> A_inv[i, j, kc], i0, ic, j0, jc, size(A_inv, 1), size(A_inv, 2))

# Sum of `a` over the four cells around an edge, each extrapolated to the walls the edge lies on
@inline function wall_sum(a::F, p0, pc, q0, qc, np, nq) where {F}
    (p0 == pc || q0 == qc) || return a(p0, q0) + a(pc, q0) + a(p0, qc) + a(pc, qc)
    at(p, q) = a(p, q) * wall_factor(p -> a(p, q), p0, pc, np) * wall_factor(q -> a(p, q), q0, qc, nq)
    return at(p0, q0) + at(pc, q0) + at(p0, qc) + at(pc, qc)
end

# Factor that takes `a` from the center of the wall cell `c` to the wall. The slope is the smaller
# one of the two nearest cell pairs, and zero if their signs differ, so that a material jump next
# to the wall is not extrapolated.
@inline function wall_factor(a::F, c0, c, n) where {F}
    T = typeof(a(c))
    (c0 == c && n > 2) || return one(T)
    s = ifelse(c == 1, 1, -1)
    r1, r2 = a(c) / a(c + s), a(c + s) / a(c + 2s)
    (r1 - 1) * (r2 - 1) > 0 || return one(T)
    return sqrt(r1 > 1 ? min(r1, r2) : max(r1, r2))
end

# `1 ./ A` evaluated on access
struct Reciprocal{T}
    A::T
end
Base.@propagate_inbounds Base.getindex(R::Reciprocal, I::Vararg{Integer, N}) where {N} = 1 / R.A[I...]
Base.size(R::Reciprocal, d) = size(R.A, d)

# Harmonic means of `A`, extrapolated to the walls like `harm_inv_clamped_*`
Base.@propagate_inbounds @inline harm_clamped_yz(A, I::Vararg{Integer, N}) where {N} = harm_inv_clamped_yz(Reciprocal(A), I...)
Base.@propagate_inbounds @inline harm_clamped_xz(A, I::Vararg{Integer, N}) where {N} = harm_inv_clamped_xz(Reciprocal(A), I...)
Base.@propagate_inbounds @inline harm_clamped_xy(A, I::Vararg{Integer, N}) where {N} = harm_inv_clamped_xy(Reciprocal(A), I...)

# Arithmetic means of `A`, extrapolated to the walls in the same way
Base.@propagate_inbounds @inline av_wall_yz(A, i0, j0, k0, ic, jc, kc, ::Vararg{Integer, N}) where {N} =
    wall_sum((j, k) -> A[ic, j, k], j0, jc, k0, kc, size(A, 2), size(A, 3)) / 4
Base.@propagate_inbounds @inline av_wall_xz(A, i0, j0, k0, ic, jc, kc, ::Vararg{Integer, N}) where {N} =
    wall_sum((i, k) -> A[i, jc, k], i0, ic, k0, kc, size(A, 1), size(A, 3)) / 4
Base.@propagate_inbounds @inline av_wall_xy(A, i0, j0, k0, ic, jc, kc, ::Vararg{Integer, N}) where {N} =
    wall_sum((i, j) -> A[i, j, kc], i0, ic, j0, jc, size(A, 1), size(A, 2)) / 4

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

# Passes of `update_stresses_center_vertex_ps!` and `update_stresses_center_vertex!`, launched
# separately and in this order. A vertex pass reads cell-centered stresses (and, in 3D, the
# other shear components on neighboring edges) that other passes overwrite, so no launch
# reads an entry that another of its threads writes.
const STRESS_PASSES_2D = (Val(:vertex), Val(:center))
const STRESS_PASSES_3D = (Val(:yz), Val(:xz), Val(:xy), Val(:center))

# 3D kernel
@parallel_indices (I...) function update_stresses_center_vertex_ps!(
        pass::Val{S},         # :yz, :xz, :xy or :center (`STRESS_PASSES_3D`)
        ε::NTuple{6},         # normal components @ centers; shear components @ vertices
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
    ) where {S}
    τyzv, τxzv, τxyv = τshear_v
    τyzv_old, τxzv_old, τxyv_old = τshear_ov

    ni = size(Pr)
    Ic = clamped_indices(ni, I...)

    ## yz
    @inbounds if S === :yz && all(I .≤ size(ε[4]))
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

        ε_plyzv_ij = ε_pl[4][I...]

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
        phase = @inbounds phase_yz[I...]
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
    end

    ## xz
    @inbounds if S === :xz && all(I .≤ size(ε[5]))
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
        ε_plxzv_ij = ε_pl[5][I...]

        # vertex parameters
        phase = @inbounds phase_xz[I...]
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
    end

    ## xy
    if S === :xy && all(I .≤ size(ε[6]))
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
        ε_plxyv_ij = ε_pl[6][I...]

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
        phase = @inbounds phase_xy[I...]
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
    end

    ## center
    if S === :center && all(I .≤ ni)
        # Material properties
        phase = @inbounds phase_center[I...]
        _Gdt = inv(fn_ratio(get_shear_modulus, rheology, phase) * dt)
        EII_ij = @inbounds EII[I...]
        is_pl, _, _, _, _, η_reg = plastic_params_phase(rheology, EII_ij, phase)
        K = fn_ratio(get_bulk_modulus, rheology, phase)
        ηij = η[I...]
        dτ_r = inv(θ_dτ + ηij * _Gdt + 1.0)

        # cache strain rates for center calculations
        τij, τij_o, εij, εij_pl = cache_tensors(τ, τ_o, ε, ε_pl, I...)

        # visco-elastic strain rates @ center
        εij_ve = @. εij + 0.5 * τij_o * _Gdt
        εII_ve = second_invariant(εij_ve)
        # stress increments @ center
        dτij = @. (-(τij - τij_o) * ηij * _Gdt - τij + 2.0 * ηij * εij) * dτ_r
        τII_ij = second_invariant(dτij .+ τij)

        # Solve the cap return map; retain the analytical DP correction.
        λ[I...], dQdτij, dQdP = plastic_correction(
            rheology, phase, τij .+ dτij, Pr[I...], EII_ij,
            ηij * dτ_r, K * dt, η_reg, λ[I...], relλ, is_pl; Pf = sample_Pf(Pf, getindex, Pr[I...], I...),
        )

        τII_ij = if !iszero(λ[I...])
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
    end

    return nothing
end

# 2D kernel
@parallel_indices (I...) function update_stresses_center_vertex_ps!(
        pass::Val{S},         # :vertex or :center (`STRESS_PASSES_2D`)
        ε::NTuple{3},         # normal components @ centers; shear components @ vertices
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
    ) where {S}
    τxyv = τshear_v[1]
    τxyv_old = τshear_ov[1]
    εij_plv = ε_pl[3]
    ni = size(Pr)
    Ic = clamped_indices(ni, I...)

    if S === :vertex
        # interpolate to ith vertex
        Pv_ij = @inbounds av_clamped(Pr, Ic...)
        Pfv_ij = sample_Pf(Pf, av_clamped, Pv_ij, Ic...)
        εxxv_ij = @inbounds av_clamped(ε[1], Ic...)
        εyyv_ij = @inbounds av_clamped(ε[2], Ic...)
        τxxv_ij = @inbounds av_clamped(τ[1], Ic...)
        τyyv_ij = @inbounds av_clamped(τ[2], Ic...)
        τxxv_old_ij = @inbounds av_clamped(τ_o[1], Ic...)
        τyyv_old_ij = @inbounds av_clamped(τ_o[2], Ic...)
        EIIv_ij = @inbounds av_clamped(EII, Ic...)

        ## vertex
        phase = @inbounds phase_vertex[I...]
        is_pl, _, _, _, _, η_regv = plastic_params_phase(rheology, EIIv_ij, phase)
        _Gvdt = inv(fn_ratio(get_shear_modulus, rheology, phase) * dt)
        Kv = fn_ratio(get_bulk_modulus, rheology, phase)
        ηv_ij = @inbounds harm_clamped(η, Ic...)
        dτ_rv = inv(θ_dτ + ηv_ij * _Gvdt + 1.0)

        # stress increments @ vertex
        dτxxv = compute_stress_increment(τxxv_ij, τxxv_old_ij, ηv_ij, εxxv_ij, _Gvdt, dτ_rv)
        dτyyv = compute_stress_increment(τyyv_ij, τyyv_old_ij, ηv_ij, εyyv_ij, _Gvdt, dτ_rv)
        dτxyv = @inbounds compute_stress_increment(
            τxyv[I...], τxyv_old[I...], ηv_ij, ε[3][I...], _Gvdt, dτ_rv
        )
        τijv = τxxv_ij, τyyv_ij, τxyv[I...]
        dτijv = dτxxv, dτyyv, dτxyv
        τIIv_ij = second_invariant(dτijv .+ τijv)

        # Solve the cap return map; retain the analytical DP correction.
        λv[I...], dQdτijv, dQdPv = plastic_correction(
            rheology, phase, τijv .+ dτijv, Pv_ij, EIIv_ij,
            ηv_ij * dτ_rv, Kv * dt, η_regv, λv[I...], relλ, is_pl; Pf = Pfv_ij,
        )

        @inbounds if !iszero(λv[I...])
            εij_plv = λv[I...] * dQdτijv[3]
            τxyv[I...] += @muladd dτxyv - 2.0 * ηv_ij * εij_plv * dτ_rv
            ε_pl[3][I...] = εij_plv
        else
            # stress correction @ vertex
            τxyv[I...] += dτxyv
            ε_pl[3][I...] = 0.0
        end
    end

    ## center
    if S === :center && all(I .≤ ni)
        # Material properties
        phase = @inbounds phase_center[I...]
        _Gdt = inv(fn_ratio(get_shear_modulus, rheology, phase) * dt)
        EII_ij = @inbounds EII[I...]
        is_pl, _, _, _, _, η_reg = @inbounds plastic_params_phase(rheology, EII_ij, phase)
        K = fn_ratio(get_bulk_modulus, rheology, phase)
        ηij = η[I...]
        dτ_r = 1.0 / (θ_dτ + ηij * _Gdt + 1.0)

        # cache strain rates for center calculations
        τij, τij_o, εij, εij_pl = cache_tensors(τ, τ_o, ε, ε_pl, I...)

        # visco-elastic strain rates @ center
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

        τII_ij = @inbounds if !iszero(λ[I...])
            εij_pl = λ[I...] .* dQdτij
            dτij = @muladd @. dτij - 2.0 * ηij * εij_pl * dτ_r
            τij = dτij .+ τij

            # volumetric plastic strain rate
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
        @inbounds Pr_c[I...] = Pr[I...] - (isinf(K * dt) ? 0.0 : K * dt * λ[I...] * dQdP)
    end

    return nothing
end

## 2D kernel with strain increment Δε
@parallel_indices (I...) function update_stresses_center_vertex_ps!(
        pass::Val{S},         # :vertex or :center (`STRESS_PASSES_2D`)
        ε::NTuple{3},         # normal components @ centers; shear components @ vertices
        Δε::NTuple{3},         # normal components @ centers; shear components @ vertices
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
        phase_vertex
    ) where {S}
    τxyv = τshear_v[1]
    τxyv_old = τshear_ov[1]
    εij_plv = ε_pl[3]
    ni = size(Pr)
    Ic = clamped_indices(ni, I...)

    if S === :vertex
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
        phase = @inbounds phase_vertex[I...]
        is_pl, _, _, _, _, η_regv = plastic_params_phase(rheology, EIIv_ij, phase)
        _Gv = inv(fn_ratio(get_shear_modulus, rheology, phase))
        _Gvdt = inv(fn_ratio(get_shear_modulus, rheology, phase) * dt)
        Kv = fn_ratio(get_bulk_modulus, rheology, phase)
        ηv_ij = harm_clamped(η, Ic...)
        dτ_rv = inv(θ_dτ * dt + ηv_ij * _Gv + dt)
        dτ_rv2 = inv(θ_dτ + ηv_ij * _Gvdt + 1.0)
        # stress increments @ vertex
        dτxxv = compute_stress_increment(τxxv_ij, τxxv_old_ij, ηv_ij, Δεxxv_ij, _Gv, dτ_rv, dt)
        dτyyv = compute_stress_increment(τyyv_ij, τyyv_old_ij, ηv_ij, Δεyyv_ij, _Gv, dτ_rv, dt)
        dτxyv = compute_stress_increment(
            τxyv[I...], τxyv_old[I...], ηv_ij, Δε[3][I...], _Gv, dτ_rv, dt
        )

        τijv = τxxv_ij, τyyv_ij, τxyv[I...]
        dτijv = dτxxv, dτyyv, dτxyv
        τIIv_ij = second_invariant(dτijv .+ τijv)

        # Solve the cap return map; retain the analytical DP correction.
        λv[I...], dQdτijv, dQdPv = plastic_correction(
            rheology, phase, τijv .+ dτijv, Pv_ij, EIIv_ij,
            ηv_ij * dτ_rv * dt, Kv * dt, η_regv, λv[I...], relλ, is_pl; Pf = Pfv_ij,
        )

        @inbounds if !iszero(λv[I...])
            εij_plv = λv[I...] * dQdτijv[3]   # slot 3 = xy
            τxyv[I...] += @muladd dτxyv - 2.0 * ηv_ij * dt * εij_plv * dτ_rv
            ε_pl[3][I...] = εij_plv
        else
            # stress correction @ vertex
            τxyv[I...] += dτxyv
            ε_pl[3][I...] = 0.0
        end
    end

    ## center
    if S === :center && all(I .≤ ni)
        # Material properties
        phase = @inbounds phase_center[I...]
        _G = inv(fn_ratio(get_shear_modulus, rheology, phase))
        _Gdt = inv(fn_ratio(get_shear_modulus, rheology, phase) * dt)
        EII_ij = @inbounds EII[I...]
        is_pl, _, _, _, _, η_reg = @inbounds plastic_params_phase(rheology, EII_ij, phase)
        K = fn_ratio(get_bulk_modulus, rheology, phase)
        ηij = η[I...]
        dτ_r = 1.0 / (θ_dτ * dt + ηij * _G + dt)
        dτ_r2 = inv(θ_dτ + ηij * _Gdt + 1.0)
        # cache strain rates for center calculations
        τij, τij_o, εij, εij_pl, Δεij = cache_tensors(τ, τ_o, ε, ε_pl, Δε, I...)

        # visco-elastic strain rates @ center
        εij_ve = @. εij + 0.5 * τij_o * _Gdt
        εII_ve = second_invariant(εij_ve)
        # stress increments @ center
        dτij = compute_stress_increment(τij, τij_o, ηij, Δεij, _G, dτ_r, dt)
        τII_ij = second_invariant(dτij .+ τij)

        # Solve the cap return map; retain the analytical DP correction.
        λ[I...], dQdτij, dQdP = plastic_correction(
            rheology, phase, τij .+ dτij, Pr[I...], EII_ij,
            ηij * dτ_r * dt, K * dt, η_reg, λ[I...], relλ, is_pl; Pf = sample_Pf(Pf, getindex, Pr[I...], I...),
        )

        τII_ij = @inbounds if !iszero(λ[I...])
            εij_pl = λ[I...] .* dQdτij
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
        @inbounds Pr_c[I...] = Pr[I...] - (isinf(K * dt) ? 0.0 : K * dt * λ[I...] * dQdP)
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

# Harmonic and arithmetic means of `A`, extrapolated to the walls by `wall_sum`
Base.@propagate_inbounds @inline harm_clamped(A, i0, j0, ic, jc) =
    4 / wall_sum((i, j) -> 1 / A[i, j], i0, ic, j0, jc, size(A, 1), size(A, 2))

Base.@propagate_inbounds @inline av_wall(A, i0, j0, ic, jc) =
    wall_sum((i, j) -> A[i, j], i0, ic, j0, jc, size(A, 1), size(A, 2)) / 4
