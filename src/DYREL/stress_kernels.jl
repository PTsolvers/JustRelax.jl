compute_stress_DYREL!(stokes, rheology, phase_ratios, λ_relaxation, dt; Pf = nothing, η_inv = nothing, diagnostics = Val(true)) =
    compute_stress_DYREL!(Val(ndims(stokes.P)), stokes, rheology, phase_ratios, λ_relaxation, dt; Pf, η_inv, diagnostics)

compute_stress_viscosity_DYREL!(
    stokes, θc, γ_eff, rheology, phase_ratios, λ_relaxation, dt, viscosity_relaxation, args, viscosity_cutoff, linear_viscosity;
    η_inv = nothing, viscosity_update = Val(:strain_rate), diagnostics = Val(true),
) =
    compute_stress_viscosity_DYREL!(
    Val(ndims(stokes.P)), stokes, θc, γ_eff, rheology, phase_ratios, λ_relaxation, dt, viscosity_relaxation, args, viscosity_cutoff, linear_viscosity;
    η_inv, viscosity_update, diagnostics,
)

# Reciprocal center viscosity read by the harmonic means at vertices and edges. The solvers keep a
# buffer of it current across iterations; a standalone call computes it on the spot.
@inline inverse_viscosity(η, ::Nothing) = inv.(η)
@inline inverse_viscosity(η, η_inv) = η_inv

# `diagnostics = Val(false)` skips the stores of ε_pl, ε_vol_pl, τII and η_vep, which the DYREL
# iterations do not read, and with them the arithmetic only those outputs need.
@inline stores_diagnostics(::Val{D}) where {D} = D

@inline dyrel_vertex_λ(stokes, ::Val{2}) = stokes.λv
@inline dyrel_vertex_λ(stokes, ::Val{3}) = (stokes.λv_yz, stokes.λv_xz, stokes.λv_xy)
@inline reset_dyrel_vertex_λ!(λv) = λv .= 0.0
@inline reset_dyrel_vertex_λ!(λv::Tuple) = foreach(A -> A .= 0.0, λv)

function compute_stress_DYREL!(
        ::Val{2},
        stokes,
        rheology,
        phase_ratios,
        λ_relaxation,
        dt;
        Pf = nothing,
        η_inv = nothing,
    )

    ni = size(phase_ratios.vertex)
    @parallel (@idx ni) compute_stress_DYREL!(
        (stokes.τ.xx, stokes.τ.yy, stokes.τ.xy_c),          # centers
        (stokes.τ.xx_v, stokes.τ.yy_v, stokes.τ.xy),        # vertices
        (stokes.τ_o.xx, stokes.τ_o.yy, stokes.τ_o.xy_c),    # centers
        (stokes.τ_o.xx_v, stokes.τ_o.yy_v, stokes.τ_o.xy),  # vertices
        stokes.τ.II,
        (stokes.ε.xx, stokes.ε.yy, stokes.ε.xy),            # staggered grid
        (stokes.ε_pl.xx, stokes.ε_pl.yy, stokes.ε_pl.xy),   # centers
        stokes.EII_pl,                                      # accumulated plastic strain rate @ centers
        stokes.ε_vol_pl,                                    # volumetric plastic strain rate @ centers
        stokes.P,
        check_fluid_pressure(Pf, stokes.P),
        stokes.λ,
        stokes.λv,
        stokes.viscosity.η,
        stokes.viscosity.ηv,
        stokes.viscosity.η_vep,
        stokes.ΔPψ,
        rheology, phase_ratios.center, phase_ratios.vertex, λ_relaxation, dt,
        periodic_dims(stokes),
    )
    return nothing
end

@parallel_indices (I...) function compute_stress_DYREL!(
        τ,
        τ_v,
        τ_o,
        τ_ov,
        τII,
        ε,
        ε_pl,
        EII_pl,
        ε_vol_pl,
        P,
        Pf,
        λ,
        λv,
        η,
        ηv,
        η_vep,
        ΔPψ,
        rheology, phase_ratios_center, phase_ratios_vertex, λ_relaxation, dt,
        periodic,
    )

    Base.@propagate_inbounds @inline av(A) = sum(JustRelax2D._gather(A, I...)) / 4

    ni = size(phase_ratios_center)

    ## VERTEX CALCULATION
    @inbounds begin
        # The cell stencil of a vertex wraps across a periodic seam instead of degenerating onto
        # the cells on one side of it, so both copies of the seam plane see the same material.
        Ic = clamped_indices(ni, periodic, I...)
        τij_o = τ_ov[1][I...], τ_ov[2][I...], τ_ov[3][I...]
        εij = av_clamped(ε[1], Ic...), av_clamped(ε[2], Ic...), ε[3][I...]
        λvij = λv[I...]
        ηij = ηv[I...]
        Pij = av_clamped(P, Ic...)
        Pfij = sample_Pf(Pf, av_clamped, Pij, Ic...)
        EIIv = av_clamped(EII_pl, Ic...)
        ratio = phase_ratios_vertex[I...]
        # compute local stress
        τxx_I, τyy_I, τxy_I, εxx_pl, εyy_pl, εxy_pl, _, λ_I, = compute_local_stress(εij, τij_o, ηij, Pij, λvij, λ_relaxation, rheology, ratio, dt, EIIv, Pfij)

        # update arrays
        τ_v[1][I...], τ_v[2][I...], τ_v[3][I...] = τxx_I, τyy_I, τxy_I
        ε_pl[3][I...] = εxy_pl
        λv[I...] = λ_I

        ## CENTER CALCULATION
        if all(I .≤ ni)
            τij_o = τ_o[1][I...], τ_o[2][I...], τ_o[3][I...]
            εij = ε[1][I...], ε[2][I...], av(ε[3])
            λij = λ[I...]
            ηij = η[I...]
            Pij = P[I...]
            Pfij = sample_Pf(Pf, getindex, Pij, I...)
            EII = EII_pl[I...]
            ratio = phase_ratios_center[I...]

            # compute local stress
            τxx_I, τyy_I, τxy_I, εxx_pl, εyy_pl, εxy_pl, τII_I, λ_I, ΔPψ_I, ηvep_I, ε_vol_pl_I =
                compute_local_stress(εij, τij_o, ηij, Pij, λij, λ_relaxation, rheology, ratio, dt, EII, Pfij)
            # update arrays
            τ[1][I...], τ[2][I...], τ[3][I...] = τxx_I, τyy_I, τxy_I
            ε_pl[1][I...], ε_pl[2][I...] = εxx_pl, εyy_pl
            ε_vol_pl[I...] = ε_vol_pl_I
            τII[I...] = τII_I
            η_vep[I...] = ηvep_I
            λ[I...] = λ_I
            ΔPψ[I...] = ΔPψ_I
        end
    end

    return nothing
end

## FUSED STRESS + τII-VISCOSITY UPDATE
# Same as `compute_stress_DYREL!` but, unless `linear_viscosity`, also refreshes the creep
# viscosities η (center) / ηv (vertex) from the freshly-computed stress. In 2D the update reuses
# the in-register τ: every point reads only its own viscosity, so this is race-free and needs no
# halo. In 3D the edge points average the neighboring center viscosities through `η_inv`, which
# the kernel does not write; it is refreshed from the new η once the kernel has finished.
function compute_stress_viscosity_DYREL!(
        ::Val{2},
        stokes, θc, γ_eff, rheology, phase_ratios, λ_relaxation, dt, viscosity_relaxation, args, viscosity_cutoff, linear_viscosity;
        η_inv = nothing, viscosity_update = Val(:strain_rate), diagnostics = Val(true),
    )
    ni = size(phase_ratios.vertex)
    @parallel_async (@idx ni) compute_stress_viscosity_DYREL!(
        (stokes.τ.xx, stokes.τ.yy, stokes.τ.xy_c),          # centers
        (stokes.τ.xx_v, stokes.τ.yy_v, stokes.τ.xy),        # vertices
        (stokes.τ_o.xx, stokes.τ_o.yy, stokes.τ_o.xy_c),    # centers
        (stokes.τ_o.xx_v, stokes.τ_o.yy_v, stokes.τ_o.xy),  # vertices
        stokes.τ.II,
        (stokes.ε.xx, stokes.ε.yy, stokes.ε.xy),            # staggered grid
        (stokes.ε_pl.xx, stokes.ε_pl.yy, stokes.ε_pl.xy),   # centers
        stokes.EII_pl,                                      # accumulated plastic strain rate @ centers
        stokes.ε_vol_pl,                                    # volumetric plastic strain rate @ centers
        stokes.P,
        fluid_pressure(args, stokes.P),
        stokes.λ,
        stokes.λv,
        stokes.viscosity.η,
        stokes.viscosity.ηv,
        stokes.viscosity.η_vep,
        stokes.ΔPψ,
        θc, stokes.R.RP, γ_eff,                             # small pressure correction θc = γ_eff·RP + ΔPψ
        rheology, phase_ratios.center, phase_ratios.vertex, λ_relaxation, dt,
        viscosity_relaxation, args, viscosity_cutoff, linear_viscosity, viscosity_update,
        periodic_dims(stokes), diagnostics,
    )
    return nothing
end

# Local εII-based creep viscosity. The elements of each phase's `CompositeRheology` act in
# series: they carry the same τII and their strain rates add up to the effective strain rate
# εII_eff = II(ε + τ_old/(2G·dt)). Elasticity and linear creep laws contribute c·τII with a
# constant compliance c = 1/(2G·dt) + Σ 1/(2η); the nonlinear creep laws are partitioned by
# `partition_nonlinear`. The creep viscosity is τII over twice the total creep strain rate;
# `compute_local_stress` adds the elastic part. A point whose iterations do not converge gets
# η = NaN, which the solver reports.
@inline function _update_εII_viscosity(εij, τij_o, dt, ratio, rheology, args_ij, η_old, ν, cutoff)
    ηi = compute_phase_viscosity(rheology, ratio, (εij, τij_o, dt), partitioned_creep_viscosity, args_ij)
    ηi = continuation_log(ηi, η_old, ν)
    return clamp(ηi, cutoff...)
end

@inline function partitioned_creep_viscosity(composite, (εij, τij_o, dt), args)
    elements = composite.elements
    c_el = sum(el -> inv_2Gdt(el, dt), elements)
    c_lin = sum(linear_compliance, elements)
    εII = second_invariant((εij .+ c_el .* τij_o)...)
    nonlinear = nonlinear_creep_laws(elements...)
    # only linear creep laws: the viscosity does not depend on the strain rate
    isempty(nonlinear) && return inv(2 * c_lin)
    # No strain rate and no old stress: the limit of vanishing stress, where each nonlinear law
    # takes its closed-form viscosity at a tiny strain rate (at which power laws do not yet
    # underflow) and the laws combine harmonically with the linear ones.
    if iszero(εII)
        ε_tiny = sqrt(floatmin(εII))
        return inv(sum(law -> inv(compute_viscosity_εII(law, ε_tiny, args)), nonlinear) + 2 * c_lin)
    end
    # a single creep law takes the whole strain rate
    if length(nonlinear) == 1 && iszero(c_el + c_lin)
        return compute_viscosity_εII(only(nonlinear), εII, args)
    end
    τII, εII_nonlinear = partition_nonlinear(nonlinear, c_el + c_lin, εII, args)
    return τII / (2 * (εII_nonlinear + c_lin * τII))
end

@inline inv_2Gdt(el::ConstantElasticity, dt) = inv(2 * el.G.val * dt)
@inline inv_2Gdt(el, dt) = zero(dt)
@inline linear_compliance(el::LinearViscous) = inv(2 * el.η.val)
@inline linear_compliance(el) = 0.0

nonlinear_creep_laws() = ()
@inline nonlinear_creep_laws(el, rest...) = (nonlinear_creep_law(el)..., nonlinear_creep_laws(rest...)...)
@inline nonlinear_creep_law(el::GeoParams.AbstractCreepLaw) = (el,)
@inline nonlinear_creep_law(::LinearViscous) = ()
@inline nonlinear_creep_law(el) = ()

# Newton iterations for the N nonlinear creep laws in series with a compliance c. The unknowns
#     y = (ln εII_1, …, ln εII_N, ln τII)
# solve the residuals, all O(1) in this form,
#     R_i     = ln τII - ln τII_i(εII_i),             i = 1…N
#     R_{N+1} = ln(c·τII + Σ εII_i) - ln εII,
# where τII_i(εII_i) is the stress of law i at its own strain rate. Returns τII and Σ εII_i, or
# NaNs if the iterations do not converge.
@inline function partition_nonlinear(laws::NTuple{N, Any}, c, εII, args) where {N}
    # Starting point: the harmonic split, with each law at its viscosity for the full strain
    # rate, ηi = τII_i(εII)/(2εII).
    ηs = map(law -> compute_τII(law, εII; args...) / (2 * εII), laws)
    τ0 = 2 * εII / (sum(inv, ηs) + 2 * c)
    y0 = SVector{N + 1}((map(ηi -> log(τ0 / (2 * ηi)), ηs)..., log(τ0)))
    return partition_newton(laws, c, εII, args, y0)
end

@inline function partition_newton(laws::NTuple{N, Any}, c, εII, args, y::SVector{M}) where {N, M}
    for _ in 1:100
        Δ = partition_newton_step(laws, c, εII, args, y)
        # cap the step: a full step from a poor guess can leave the range where the laws are
        # well scaled
        y = y - clamp.(Δ, -10, 10)
        maximum(abs, Δ) < 1.0e-12 && return exp(y[M]), sum(exp, y[SOneTo(N)])
    end
    return oftype(εII, NaN), oftype(εII, NaN)
end

@inline function partition_newton_step(laws::NTuple{N, Any}, c, εII, args, y::SVector{M}) where {N, M}
    ε = ntuple(i -> exp(y[i]), Val(N))
    lnτ = y[M]
    τII = exp(lnτ)
    τ_laws = map((law, εi) -> compute_τII(law, εi; args...), laws, ε)
    # d ln τII_i / d ln εII_i
    slopes = map((law, εi, τi) -> dτII_dεII(law, εi; args...) * εi / τi, laws, ε, τ_laws)
    S = c * τII + sum(ε)
    R = SVector{M}((map(τi -> lnτ - log(τi), τ_laws)..., log(S / εII)))
    J = SMatrix{M, M}(
        ntuple(Val(M * M)) do k
            i, j = (k - 1) % M + 1, (k - 1) ÷ M + 1 # column-major
            if i ≤ N
                j == i ? -slopes[i] : (j == M ? one(τII) : zero(τII))
            else
                j ≤ N ? ε[j] / S : c * τII / S
            end
        end
    )
    return J \ R
end

@inline _update_viscosity(::Val{:stress}, τij, εdata, args...) = _update_τII_viscosity(τij..., args...)
@inline _update_viscosity(::Val{:strain_rate}, τij, εdata, args...) = _update_εII_viscosity(εdata..., args...)

# local τII-based creep viscosity, mirroring compute_viscosity_kernel! (τII path, air_phase = 0)
@inline function _update_τII_viscosity(τxx, τyy, τxy, ratio, rheology, args_ij, η_old, ν, cutoff)
    AII_0 = allzero(τxx, τyy, τxy) * eps()
    τII = second_invariant(τxx + AII_0, τyy - AII_0, τxy)
    ηi = compute_phase_viscosity(rheology, ratio, τII, compute_viscosity_τII, args_ij)
    ηi = continuation_log(ηi, η_old, ν)
    return clamp(ηi, cutoff...)
end

@inline function _update_τII_viscosity(τxx, τyy, τzz, τyz, τxz, τxy, ratio, rheology, args_ij, η_old, ν, cutoff)
    AII_0 = allzero(τxx, τyy, τzz, τyz, τxz, τxy) * eps()
    τII = second_invariant(τxx + AII_0, τyy - AII_0, τzz, τyz, τxz, τxy)
    ηi = compute_phase_viscosity(rheology, ratio, τII, compute_viscosity_τII, args_ij)
    ηi = continuation_log(ηi, η_old, ν)
    return clamp(ηi, cutoff...)
end

@parallel_indices (I...) function compute_stress_viscosity_DYREL!(
        τ,
        τ_v,
        τ_o,
        τ_ov,
        τII,
        ε,
        ε_pl,
        EII_pl,
        ε_vol_pl,
        P,
        Pf,
        λ,
        λv,
        η,
        ηv,
        η_vep,
        ΔPψ,
        θc, RP, γ_eff,
        rheology, phase_ratios_center, phase_ratios_vertex, λ_relaxation, dt,
        ν, visc_args, cutoff, linear_viscosity, viscosity_update,
        periodic, diagnostics,
    )

    Base.@propagate_inbounds @inline av(A) = sum(JustRelax2D._gather(A, I...)) / 4

    ni = size(phase_ratios_center)

    ## VERTEX CALCULATION
    @inbounds begin
        # The cell stencil of a vertex wraps across a periodic seam instead of degenerating onto
        # the cells on one side of it, so both copies of the seam plane see the same material.
        Ic = clamped_indices(ni, periodic, I...)
        τij_o = τ_ov[1][I...], τ_ov[2][I...], τ_ov[3][I...]
        εij = av_clamped(ε[1], Ic...), av_clamped(ε[2], Ic...), ε[3][I...]
        λvij = λv[I...]
        ηij = ηv[I...]
        Pij = av_clamped(P, Ic...)
        Pfij = sample_Pf(Pf, av_clamped, Pij, Ic...)
        EIIv = av_clamped(EII_pl, Ic...)
        ratio = phase_ratios_vertex[I...]
        # compute local stress
        τxx_I, τyy_I, τxy_I, εxx_pl, εyy_pl, εxy_pl, _, λ_I, = compute_local_stress(εij, τij_o, ηij, Pij, λvij, λ_relaxation, rheology, ratio, dt, EIIv, Pfij)

        # update arrays
        τ_v[1][I...], τ_v[2][I...], τ_v[3][I...] = τxx_I, τyy_I, τxy_I
        stores_diagnostics(diagnostics) && (ε_pl[3][I...] = εxy_pl)
        λv[I...] = λ_I

        # fused τII-viscosity update at the vertex (reuses in-register stress)
        if !linear_viscosity
            ηv[I...] = _update_viscosity(viscosity_update, (τxx_I, τyy_I, τxy_I), (εij, τij_o, dt), ratio, rheology, local_viscosity_args_vertex(visc_args, I...), ηij, ν, cutoff)
        end

        ## CENTER CALCULATION
        if all(I .≤ ni)
            τij_o = τ_o[1][I...], τ_o[2][I...], τ_o[3][I...]
            εij = ε[1][I...], ε[2][I...], av(ε[3])
            λij = λ[I...]
            ηij = η[I...]
            Pij = P[I...]
            Pfij = sample_Pf(Pf, getindex, Pij, I...)
            EII = EII_pl[I...]
            ratio = phase_ratios_center[I...]

            # compute local stress
            τxx_I, τyy_I, τxy_I, εxx_pl, εyy_pl, εxy_pl, τII_I, λ_I, ΔPψ_I, ηvep_I, ε_vol_pl_I =
                compute_local_stress(εij, τij_o, ηij, Pij, λij, λ_relaxation, rheology, ratio, dt, EII, Pfij)
            # update arrays
            τ[1][I...], τ[2][I...], τ[3][I...] = τxx_I, τyy_I, τxy_I
            if stores_diagnostics(diagnostics)
                ε_pl[1][I...], ε_pl[2][I...] = εxx_pl, εyy_pl
                ε_vol_pl[I...] = ε_vol_pl_I
                τII[I...] = τII_I
                η_vep[I...] = ηvep_I
            end
            λ[I...] = λ_I
            ΔPψ[I...] = ΔPψ_I

            # small pressure correction θc = P_num + ΔPψ = γ_eff·RP + ΔPψ (ΔPψ_I in-register). Both
            # terms are small corrections of similar magnitude, so summing them is precision-safe;
            # the large hydrostatic P is kept separate in the momentum kernel. Collapses the momentum
            # stencil from three pressure reads (P, P_num, ΔPψ) to two (P, θc).
            θc[I...] = γ_eff[I...] * RP[I...] + ΔPψ_I

            # fused τII-viscosity update at the center (reuses in-register stress)
            if !linear_viscosity
                η[I...] = _update_viscosity(viscosity_update, (τxx_I, τyy_I, τxy_I), (εij, τij_o, dt), ratio, rheology, local_viscosity_args(visc_args, I...), ηij, ν, cutoff)
            end
        end
    end

    return nothing
end

# 3D Kernel
function compute_stress_DYREL!(
        ::Val{3},
        stokes,
        rheology,
        phase_ratios,
        λ_relaxation,
        dt;
        Pf = nothing,
        ϕ = nothing,
        stress_buffers = nothing,
        η_inv = nothing,
        diagnostics = Val(true),
    )

    ni = size(phase_ratios.vertex)
    η_inv = inverse_viscosity(stokes.viscosity.η, η_inv)
    # The tensile-cap return mapping is register-heavy; compiled into the main pass it slows
    # every point down. A trial pass flags the yielding points, and a second pass with the
    # full return mapping updates only those.
    if any(r -> has_tensile_cap(r.CompositeRheology[1].elements), rheology)
        buffers = isnothing(stress_buffers) ? stress_pass_buffers(stokes, phase_ratios) : stress_buffers
        _compute_stress_DYREL3D!(Val(:trial), buffers.flags, stokes, η_inv, rheology, phase_ratios, λ_relaxation, dt, Pf, ϕ, diagnostics)
        # The yielding points are sparse and scattered; compacting them into dense lists keeps
        # whole warps busy with the return mapping instead of a few lanes per warp.
        compact_stress_points!(buffers)
        points = CartesianIndices(ni)
        for (k, location) in enumerate((Val((:center,)), Val((:yz,)), Val((:xz,)), Val((:xy,))))
            n = Int(buffers.offsets_host[k, end])
            iszero(n) && continue
            list = (view(buffers.list, 1:n, k), points, nothing, nothing)
            _compute_stress_DYREL3D!(Val(:list), list, stokes, η_inv, rheology, phase_ratios, λ_relaxation, dt, Pf, ϕ, diagnostics, location, (n, 1, 1))
        end
    else
        _compute_stress_DYREL3D!(Val(:full), ntuple(_ -> nothing, Val(4)), stokes, η_inv, rheology, phase_ratios, λ_relaxation, dt, Pf, ϕ, diagnostics)
    end
    return nothing
end

const STRESS_PASS_CHUNK = 64

# Buffers of the two-pass 3D stress update, per location (center, yz, xz, xy): the trial-pass
# flags, the flagged points' linear indices compacted into the columns of `list`, and
# `offsets[k, c]`, the number of location-`k` points flagged before chunk `c` of
# `STRESS_PASS_CHUNK` linear indices. The prefix sum over chunks runs on the host copy
# `offsets_host`, whose last column holds the per-location totals.
function stress_pass_buffers(stokes, phase_ratios)
    ni = size(phase_ratios.vertex)
    n = prod(ni)
    flags = ntuple(_ -> fill!(similar(stokes.P, Bool, ni), false), Val(4))
    offsets = similar(stokes.P, Int32, 4, cld(n, STRESS_PASS_CHUNK) + 1)
    list = similar(stokes.P, Int32, n, 4)
    return (; flags, offsets, offsets_host = zeros(Int32, size(offsets)), list)
end

function compact_stress_points!(buffers)
    (; flags, offsets, offsets_host, list) = buffers
    nchunks = size(offsets, 2) - 1
    @parallel (1:nchunks) count_stress_points!(offsets, flags)
    copyto!(offsets_host, offsets)
    offsets_host[:, 1] .= 0
    cumsum!(offsets_host, offsets_host; dims = 2)
    copyto!(offsets, offsets_host)
    @parallel (1:nchunks) scatter_stress_points!(list, offsets, flags)
    return nothing
end

@inline stress_chunk(c, n) = ((c - 1) * STRESS_PASS_CHUNK + 1):min(c * STRESS_PASS_CHUNK, n)

@parallel_indices (c) function count_stress_points!(offsets, flags)
    chunk = stress_chunk(c, length(flags[1]))
    Base.Cartesian.@nexprs 4 k -> begin
        m = zero(eltype(offsets))
        for l in chunk
            m += flags[k][l]
        end
        offsets[k, c + 1] = m
    end
    return nothing
end

@parallel_indices (c) function scatter_stress_points!(list, offsets, flags)
    chunk = stress_chunk(c, length(flags[1]))
    Base.Cartesian.@nexprs 4 k -> begin
        m = offsets[k, c]
        for l in chunk
            if flags[k][l]
                m += one(m)
                list[m, k] = l
            end
        end
    end
    return nothing
end

function _compute_stress_DYREL3D!(mode, flags, stokes, η_inv, rheology, phase_ratios, λ_relaxation, dt, Pf, ϕ, diagnostics, locations = Val((:center, :yz, :xz, :xy)), ni = size(phase_ratios.vertex))
    nthreads = ni[2] == 1 ? (128, 1, 1) : (32, 4, 1)
    @parallel_async (@idx ni) cld.(ni, nthreads) nthreads compute_stress_DYREL!(
        (stokes.τ.xx, stokes.τ.yy, stokes.τ.zz, stokes.τ.yz_c, stokes.τ.xz_c, stokes.τ.xy_c),  # centers
        (stokes.τ.yz, stokes.τ.xz, stokes.τ.xy), # shear stresses
        (stokes.τ_o.xx, stokes.τ_o.yy, stokes.τ_o.zz, stokes.τ_o.yz_c, stokes.τ_o.xz_c, stokes.τ_o.xy_c),    # centers
        (stokes.τ_o.yz, stokes.τ_o.xz, stokes.τ_o.xy),  # shear stresses
        stokes.τ.II,
        (stokes.ε.xx, stokes.ε.yy, stokes.ε.zz),
        (stokes.ε.yz, stokes.ε.xz, stokes.ε.xy),
        (stokes.ε_pl.xx, stokes.ε_pl.yy, stokes.ε_pl.zz),
        (stokes.ε_pl.yz, stokes.ε_pl.xz, stokes.ε_pl.xy),
        stokes.EII_pl,                                      # accumulated plastic strain rate @ centers
        stokes.ε_vol_pl,                                    # volumetric plastic strain rate @ centers
        stokes.P,
        check_fluid_pressure(Pf, stokes.P),
        stokes.λ,
        dyrel_vertex_λ(stokes, Val(3)),
        stokes.viscosity.η,
        η_inv,
        stokes.viscosity.η_vep,
        stokes.ΔPψ,
        phase_ratios.center,
        phase_ratios.yz,
        phase_ratios.xz,
        phase_ratios.xy,
        rheology,
        λ_relaxation,
        dt,
        periodic_dims(stokes),
        ϕ,
        mode,
        flags,
        locations,
        diagnostics,
    )
    return nothing
end

# `mode`: `Val(:full)` updates every point; `Val(:trial)` updates the points whose trial
# state does not reach a tensile cap and flags the others; `Val(:list)` updates a list of
# points with the full return mapping.
@inline stress_cap_mode(::Val{:trial}) = Val(:trial)
@inline stress_cap_mode(mode) = Val(:full)
@inline function keep_stress!(::Val{:trial}, flag, λ, I...)
    yielding = isnan(λ)
    flag[I...] = yielding
    return !yielding
end
@inline keep_stress!(mode, flag, λ, I...) = true
@inline updates_location(::Val{L}, location::Symbol) where {L} = location in L
# `Val(:list)` launches one thread per entry of `flags[1]`, a list of linear indices into the
# `CartesianIndices` `flags[2]`.
@inline stress_point(::Val{:list}, flags, I) = Tuple(flags[2][flags[1][I[1]]])
@inline stress_point(mode, flags, I) = I

@parallel_indices (J...) function compute_stress_DYREL!(
        τ_c,
        τ_shear,
        τ_o_c,
        τ_o_shear,
        τII,
        εii,
        εij,
        εii_pl,
        εij_pl,
        EII_pl,
        ε_vol_pl,
        P,
        Pf,
        λ,
        λv,
        η,
        η_inv,
        η_vep,
        ΔPψ,
        phase_ratios_center,
        phase_yz,
        phase_xz,
        phase_xy,
        rheology,
        λ_relaxation,
        dt,
        periodic,
        ϕ,
        mode,
        flags,
        locations,
        diagnostics,
    )

    I = stress_point(mode, flags, J)
    ni = size(P)
    # The cell stencil of a vertex wraps across a periodic seam instead of degenerating onto the
    # cells on one side of it, so both copies of the seam plane interpolate the same material.
    Ic = clamped_indices(ni, periodic, I...)
    Base.@propagate_inbounds @inline av_yz(A) = _av_yz(A, I...)
    Base.@propagate_inbounds @inline av_xz(A) = _av_xz(A, I...)
    Base.@propagate_inbounds @inline av_xy(A) = _av_xy(A, I...)

    @inbounds begin
        ## yz
        if updates_location(locations, :yz) && all(I .≤ size(εij[1]))
            # interpolate to ith vertex
            ηij = harm_inv_clamped_yz(η_inv, Ic...)
            Pij = av_clamped_yz(P, Ic...)
            Pfij = sample_Pf(Pf, av_clamped_yz, Pij, Ic...)
            EIIv_ij = av_clamped_yz(EII_pl, Ic...)
            εxxv_ij = av_clamped_yz(εii[1], Ic...)
            εyyv_ij = av_clamped_yz(εii[2], Ic...)
            εzzv_ij = av_clamped_yz(εii[3], Ic...)
            εyzv_ij = εij[1][I...]
            εxzv_ij = av_clamped_yz_y(εij[2], Ic...)
            εxyv_ij = av_clamped_yz_z(εij[3], Ic...)
            ε = (εxxv_ij, εyyv_ij, εzzv_ij, εyzv_ij, εxzv_ij, εxyv_ij)

            τxxv_old_ij = av_clamped_yz(τ_o_c[1], Ic...)
            τyyv_old_ij = av_clamped_yz(τ_o_c[2], Ic...)
            τzzv_old_ij = av_clamped_yz(τ_o_c[3], Ic...)
            τyzv_old_ij = τ_o_shear[1][I...]
            τxzv_old_ij = av_clamped_yz_y(τ_o_shear[2], Ic...)
            τxyv_old_ij = av_clamped_yz_z(τ_o_shear[3], Ic...)
            τij_o = (τxxv_old_ij, τyyv_old_ij, τzzv_old_ij, τyzv_old_ij, τxzv_old_ij, τxyv_old_ij)

            λvij = λv[1][I...]
            ratio = @inbounds phase_yz[I...]

            # compute local stress
            _, _, _, τyz_I, _, _, _, _, _, εyz_pl, _, _, _, λ_I, = valid_stress(ϕ, Val(:yz), I...) ? compute_local_stress(ε, τij_o, ηij, Pij, λvij, λ_relaxation, rheology, ratio, dt, EIIv_ij, Pfij, stress_cap_mode(mode)) : empty_stress_solution(ε)

            # update arrays
            if keep_stress!(mode, flags[2], λ_I, I...)
                τ_shear[1][I...] = τyz_I
                stores_diagnostics(diagnostics) && (εij_pl[1][I...] = εyz_pl)
                λv[1][I...] = λ_I
            end
        end

        ## xz
        if updates_location(locations, :xz) && all(I .≤ size(εij[2]))
            ηij = harm_inv_clamped_xz(η_inv, Ic...)
            Pij = av_clamped_xz(P, Ic...)
            Pfij = sample_Pf(Pf, av_clamped_xz, Pij, Ic...)
            EIIv_ij = av_clamped_xz(EII_pl, Ic...)
            εxxv_ij = av_clamped_xz(εii[1], Ic...)
            εyyv_ij = av_clamped_xz(εii[2], Ic...)
            εzzv_ij = av_clamped_xz(εii[3], Ic...)
            εyzv_ij = av_clamped_xz_x(εij[1], Ic...)
            εxzv_ij = εij[2][I...]
            εxyv_ij = av_clamped_xz_z(εij[3], Ic...)
            ε = (εxxv_ij, εyyv_ij, εzzv_ij, εyzv_ij, εxzv_ij, εxyv_ij)

            τxxv_old_ij = av_clamped_xz(τ_o_c[1], Ic...)
            τyyv_old_ij = av_clamped_xz(τ_o_c[2], Ic...)
            τzzv_old_ij = av_clamped_xz(τ_o_c[3], Ic...)
            τyzv_old_ij = av_clamped_xz_x(τ_o_shear[1], Ic...)
            τxzv_old_ij = τ_o_shear[2][I...]
            τxyv_old_ij = av_clamped_xz_z(τ_o_shear[3], Ic...)
            τij_o = (τxxv_old_ij, τyyv_old_ij, τzzv_old_ij, τyzv_old_ij, τxzv_old_ij, τxyv_old_ij)

            λvij = λv[2][I...]
            ratio = @inbounds phase_xz[I...]

            _, _, _, _, τxz_I, _, _, _, _, _, εxz_pl, _, _, λ_I, = valid_stress(ϕ, Val(:xz), I...) ? compute_local_stress(ε, τij_o, ηij, Pij, λvij, λ_relaxation, rheology, ratio, dt, EIIv_ij, Pfij, stress_cap_mode(mode)) : empty_stress_solution(ε)

            if keep_stress!(mode, flags[3], λ_I, I...)
                τ_shear[2][I...] = τxz_I
                stores_diagnostics(diagnostics) && (εij_pl[2][I...] = εxz_pl)
                λv[2][I...] = λ_I
            end
        end

        ## xy
        if updates_location(locations, :xy) && all(I .≤ size(εij[3]))
            ηij = harm_inv_clamped_xy(η_inv, Ic...)
            Pij = av_clamped_xy(P, Ic...)
            Pfij = sample_Pf(Pf, av_clamped_xy, Pij, Ic...)
            EIIv_ij = av_clamped_xy(EII_pl, Ic...)
            εxxv_ij = av_clamped_xy(εii[1], Ic...)
            εyyv_ij = av_clamped_xy(εii[2], Ic...)
            εzzv_ij = av_clamped_xy(εii[3], Ic...)
            εyzv_ij = av_clamped_xy_x(εij[1], Ic...)
            εxzv_ij = av_clamped_xy_y(εij[2], Ic...)
            εxyv_ij = εij[3][I...]
            ε = (εxxv_ij, εyyv_ij, εzzv_ij, εyzv_ij, εxzv_ij, εxyv_ij)

            τxxv_old_ij = av_clamped_xy(τ_o_c[1], Ic...)
            τyyv_old_ij = av_clamped_xy(τ_o_c[2], Ic...)
            τzzv_old_ij = av_clamped_xy(τ_o_c[3], Ic...)
            τyzv_old_ij = av_clamped_xy_x(τ_o_shear[1], Ic...)
            τxzv_old_ij = av_clamped_xy_y(τ_o_shear[2], Ic...)
            τxyv_old_ij = τ_o_shear[3][I...]
            τij_o = (τxxv_old_ij, τyyv_old_ij, τzzv_old_ij, τyzv_old_ij, τxzv_old_ij, τxyv_old_ij)

            λvij = λv[3][I...]
            ratio = @inbounds phase_xy[I...]

            _, _, _, _, _, τxy_I, _, _, _, _, _, εxy_pl, _, λ_I, = valid_stress(ϕ, Val(:xy), I...) ? compute_local_stress(ε, τij_o, ηij, Pij, λvij, λ_relaxation, rheology, ratio, dt, EIIv_ij, Pfij, stress_cap_mode(mode)) : empty_stress_solution(ε)

            if keep_stress!(mode, flags[4], λ_I, I...)
                τ_shear[3][I...] = τxy_I
                stores_diagnostics(diagnostics) && (εij_pl[3][I...] = εxy_pl)
                λv[3][I...] = λ_I
            end
        end

        ## center
        if updates_location(locations, :center) && all(I .≤ ni)
            ε = (
                εii[1][I...],
                εii[2][I...],
                εii[3][I...],
                av_yz(εij[1]),
                av_xz(εij[2]),
                av_xy(εij[3]),
            )
            τij_o = (
                τ_o_c[1][I...],
                τ_o_c[2][I...],
                τ_o_c[3][I...],
                τ_o_c[4][I...],
                τ_o_c[5][I...],
                τ_o_c[6][I...],
            )
            λij = λ[I...]
            ηij = η[I...]
            Pij = P[I...]
            Pfij = sample_Pf(Pf, getindex, Pij, I...)
            EII = EII_pl[I...]
            ratio = @inbounds phase_ratios_center[I...]

            τxx_I, τyy_I, τzz_I, τyz_I, τxz_I, τxy_I, εxx_pl, εyy_pl, εzz_pl, _, _, _, τII_I, λ_I, ΔPψ_I, ηvep_I, ε_vol_pl_I =
                valid_stress(ϕ, Val(:center), I...) ? compute_local_stress(ε, τij_o, ηij, Pij, λij, λ_relaxation, rheology, ratio, dt, EII, Pfij, stress_cap_mode(mode)) : empty_stress_solution(ε)

            if keep_stress!(mode, flags[1], λ_I, I...)
                τ_c[1][I...], τ_c[2][I...], τ_c[3][I...] = τxx_I, τyy_I, τzz_I
                τ_c[4][I...], τ_c[5][I...], τ_c[6][I...] = τyz_I, τxz_I, τxy_I
                if stores_diagnostics(diagnostics)
                    εii_pl[1][I...], εii_pl[2][I...], εii_pl[3][I...] = εxx_pl, εyy_pl, εzz_pl
                    ε_vol_pl[I...] = ε_vol_pl_I
                    τII[I...] = τII_I
                    η_vep[I...] = ηvep_I
                end
                λ[I...] = λ_I
                ΔPψ[I...] = ΔPψ_I
            end
        end
    end

    return nothing
end

function compute_stress_viscosity_DYREL!(
        ::Val{3},
        stokes,
        θc,
        γ_eff,
        rheology,
        phase_ratios,
        λ_relaxation,
        dt,
        viscosity_relaxation,
        args,
        viscosity_cutoff,
        linear_viscosity;
        η_inv = nothing,
        viscosity_update = Val(:strain_rate),
        diagnostics = Val(true),
    )

    ni = size(phase_ratios.vertex)
    η_inv = inverse_viscosity(stokes.viscosity.η, η_inv)
    # small blocks: with plasticity the kernel needs ~140 registers, so 256-thread blocks fit
    # only one per multiprocessor
    nthreads = ni[2] == 1 ? (128, 1, 1) : (32, 4, 1)
    @parallel_async (@idx ni) cld.(ni, nthreads) nthreads compute_stress_viscosity_DYREL!(
        (stokes.τ.xx, stokes.τ.yy, stokes.τ.zz, stokes.τ.yz_c, stokes.τ.xz_c, stokes.τ.xy_c),  # centers
        (stokes.τ.yz, stokes.τ.xz, stokes.τ.xy), # shear stresses
        (stokes.τ_o.xx, stokes.τ_o.yy, stokes.τ_o.zz, stokes.τ_o.yz_c, stokes.τ_o.xz_c, stokes.τ_o.xy_c),    # centers
        (stokes.τ_o.yz, stokes.τ_o.xz, stokes.τ_o.xy),  # shear stresses
        stokes.τ.II,
        (stokes.ε.xx, stokes.ε.yy, stokes.ε.zz),
        (stokes.ε.yz, stokes.ε.xz, stokes.ε.xy),
        (stokes.ε_pl.xx, stokes.ε_pl.yy, stokes.ε_pl.zz),
        (stokes.ε_pl.yz, stokes.ε_pl.xz, stokes.ε_pl.xy),
        stokes.EII_pl,                                      # accumulated plastic strain rate @ centers
        stokes.ε_vol_pl,                                    # volumetric plastic strain rate @ centers
        stokes.P,
        fluid_pressure(args, stokes.P),
        stokes.λ,
        dyrel_vertex_λ(stokes, Val(3)),
        stokes.viscosity.η,
        η_inv,
        stokes.viscosity.η_vep,
        stokes.ΔPψ,
        θc,
        stokes.R.RP,
        γ_eff,
        phase_ratios.center,
        phase_ratios.yz,
        phase_ratios.xz,
        phase_ratios.xy,
        rheology,
        λ_relaxation,
        dt,
        viscosity_relaxation,
        args,
        viscosity_cutoff,
        linear_viscosity,
        viscosity_update,
        periodic_dims(stokes),
        diagnostics,
    )
    linear_viscosity || (@. η_inv = inv(stokes.viscosity.η))
    return nothing
end

@parallel_indices (I...) function compute_stress_viscosity_DYREL!(
        τ_c,
        τ_shear,
        τ_o_c,
        τ_o_shear,
        τII,
        εii,
        εij,
        εii_pl,
        εij_pl,
        EII_pl,
        ε_vol_pl,
        P,
        Pf,
        λ,
        λv,
        η,
        η_inv,
        η_vep,
        ΔPψ,
        θc,
        RP,
        γ_eff,
        phase_ratios_center,
        phase_yz,
        phase_xz,
        phase_xy,
        rheology,
        λ_relaxation,
        dt,
        ν,
        visc_args,
        cutoff,
        linear_viscosity,
        viscosity_update,
        periodic,
        diagnostics,
    )

    ni = size(P)
    # The cell stencil of a vertex wraps across a periodic seam instead of degenerating onto the
    # cells on one side of it, so both copies of the seam plane interpolate the same material.
    Ic = clamped_indices(ni, periodic, I...)
    Base.@propagate_inbounds @inline av_yz(A) = _av_yz(A, I...)
    Base.@propagate_inbounds @inline av_xz(A) = _av_xz(A, I...)
    Base.@propagate_inbounds @inline av_xy(A) = _av_xy(A, I...)

    @inbounds begin
        ## yz
        if all(I .≤ size(εij[1]))
            ηij = harm_inv_clamped_yz(η_inv, Ic...)
            Pij = av_clamped_yz(P, Ic...)
            Pfij = sample_Pf(Pf, av_clamped_yz, Pij, Ic...)
            EIIv_ij = av_clamped_yz(EII_pl, Ic...)
            εxxv_ij = av_clamped_yz(εii[1], Ic...)
            εyyv_ij = av_clamped_yz(εii[2], Ic...)
            εzzv_ij = av_clamped_yz(εii[3], Ic...)
            εyzv_ij = εij[1][I...]
            εxzv_ij = av_clamped_yz_y(εij[2], Ic...)
            εxyv_ij = av_clamped_yz_z(εij[3], Ic...)
            ε = (εxxv_ij, εyyv_ij, εzzv_ij, εyzv_ij, εxzv_ij, εxyv_ij)

            τxxv_old_ij = av_clamped_yz(τ_o_c[1], Ic...)
            τyyv_old_ij = av_clamped_yz(τ_o_c[2], Ic...)
            τzzv_old_ij = av_clamped_yz(τ_o_c[3], Ic...)
            τyzv_old_ij = τ_o_shear[1][I...]
            τxzv_old_ij = av_clamped_yz_y(τ_o_shear[2], Ic...)
            τxyv_old_ij = av_clamped_yz_z(τ_o_shear[3], Ic...)
            τij_o = (τxxv_old_ij, τyyv_old_ij, τzzv_old_ij, τyzv_old_ij, τxzv_old_ij, τxyv_old_ij)

            λvij = λv[1][I...]
            ratio = @inbounds phase_yz[I...]

            _, _, _, τyz_I, _, _, _, _, _, εyz_pl, _, _, _, λ_I, = compute_local_stress(ε, τij_o, ηij, Pij, λvij, λ_relaxation, rheology, ratio, dt, EIIv_ij, Pfij)

            τ_shear[1][I...] = τyz_I
            stores_diagnostics(diagnostics) && (εij_pl[1][I...] = εyz_pl)
            λv[1][I...] = λ_I
        end

        ## xz
        if all(I .≤ size(εij[2]))
            ηij = harm_inv_clamped_xz(η_inv, Ic...)
            Pij = av_clamped_xz(P, Ic...)
            Pfij = sample_Pf(Pf, av_clamped_xz, Pij, Ic...)
            EIIv_ij = av_clamped_xz(EII_pl, Ic...)
            εxxv_ij = av_clamped_xz(εii[1], Ic...)
            εyyv_ij = av_clamped_xz(εii[2], Ic...)
            εzzv_ij = av_clamped_xz(εii[3], Ic...)
            εyzv_ij = av_clamped_xz_x(εij[1], Ic...)
            εxzv_ij = εij[2][I...]
            εxyv_ij = av_clamped_xz_z(εij[3], Ic...)
            ε = (εxxv_ij, εyyv_ij, εzzv_ij, εyzv_ij, εxzv_ij, εxyv_ij)

            τxxv_old_ij = av_clamped_xz(τ_o_c[1], Ic...)
            τyyv_old_ij = av_clamped_xz(τ_o_c[2], Ic...)
            τzzv_old_ij = av_clamped_xz(τ_o_c[3], Ic...)
            τyzv_old_ij = av_clamped_xz_x(τ_o_shear[1], Ic...)
            τxzv_old_ij = τ_o_shear[2][I...]
            τxyv_old_ij = av_clamped_xz_z(τ_o_shear[3], Ic...)
            τij_o = (τxxv_old_ij, τyyv_old_ij, τzzv_old_ij, τyzv_old_ij, τxzv_old_ij, τxyv_old_ij)

            λvij = λv[2][I...]
            ratio = @inbounds phase_xz[I...]

            _, _, _, _, τxz_I, _, _, _, _, _, εxz_pl, _, _, λ_I, = compute_local_stress(ε, τij_o, ηij, Pij, λvij, λ_relaxation, rheology, ratio, dt, EIIv_ij, Pfij)

            τ_shear[2][I...] = τxz_I
            stores_diagnostics(diagnostics) && (εij_pl[2][I...] = εxz_pl)
            λv[2][I...] = λ_I
        end

        ## xy
        if all(I .≤ size(εij[3]))
            ηij = harm_inv_clamped_xy(η_inv, Ic...)
            Pij = av_clamped_xy(P, Ic...)
            Pfij = sample_Pf(Pf, av_clamped_xy, Pij, Ic...)
            EIIv_ij = av_clamped_xy(EII_pl, Ic...)
            εxxv_ij = av_clamped_xy(εii[1], Ic...)
            εyyv_ij = av_clamped_xy(εii[2], Ic...)
            εzzv_ij = av_clamped_xy(εii[3], Ic...)
            εyzv_ij = av_clamped_xy_x(εij[1], Ic...)
            εxzv_ij = av_clamped_xy_y(εij[2], Ic...)
            εxyv_ij = εij[3][I...]
            ε = (εxxv_ij, εyyv_ij, εzzv_ij, εyzv_ij, εxzv_ij, εxyv_ij)

            τxxv_old_ij = av_clamped_xy(τ_o_c[1], Ic...)
            τyyv_old_ij = av_clamped_xy(τ_o_c[2], Ic...)
            τzzv_old_ij = av_clamped_xy(τ_o_c[3], Ic...)
            τyzv_old_ij = av_clamped_xy_x(τ_o_shear[1], Ic...)
            τxzv_old_ij = av_clamped_xy_y(τ_o_shear[2], Ic...)
            τxyv_old_ij = τ_o_shear[3][I...]
            τij_o = (τxxv_old_ij, τyyv_old_ij, τzzv_old_ij, τyzv_old_ij, τxzv_old_ij, τxyv_old_ij)

            λvij = λv[3][I...]
            ratio = @inbounds phase_xy[I...]

            _, _, _, _, _, τxy_I, _, _, _, _, _, εxy_pl, _, λ_I, = compute_local_stress(ε, τij_o, ηij, Pij, λvij, λ_relaxation, rheology, ratio, dt, EIIv_ij, Pfij)

            τ_shear[3][I...] = τxy_I
            stores_diagnostics(diagnostics) && (εij_pl[3][I...] = εxy_pl)
            λv[3][I...] = λ_I
        end

        ## center
        if all(I .≤ ni)
            ε = (
                εii[1][I...],
                εii[2][I...],
                εii[3][I...],
                av_yz(εij[1]),
                av_xz(εij[2]),
                av_xy(εij[3]),
            )
            τij_o = (
                τ_o_c[1][I...],
                τ_o_c[2][I...],
                τ_o_c[3][I...],
                τ_o_c[4][I...],
                τ_o_c[5][I...],
                τ_o_c[6][I...],
            )
            λij = λ[I...]
            ηij = η[I...]
            Pij = P[I...]
            Pfij = sample_Pf(Pf, getindex, Pij, I...)
            EII = EII_pl[I...]
            ratio = @inbounds phase_ratios_center[I...]

            τxx_I, τyy_I, τzz_I, τyz_I, τxz_I, τxy_I, εxx_pl, εyy_pl, εzz_pl, _, _, _, τII_I, λ_I, ΔPψ_I, ηvep_I, ε_vol_pl_I =
                compute_local_stress(ε, τij_o, ηij, Pij, λij, λ_relaxation, rheology, ratio, dt, EII, Pfij)

            τ_c[1][I...], τ_c[2][I...], τ_c[3][I...] = τxx_I, τyy_I, τzz_I
            τ_c[4][I...], τ_c[5][I...], τ_c[6][I...] = τyz_I, τxz_I, τxy_I
            if stores_diagnostics(diagnostics)
                εii_pl[1][I...], εii_pl[2][I...], εii_pl[3][I...] = εxx_pl, εyy_pl, εzz_pl
                ε_vol_pl[I...] = ε_vol_pl_I
                τII[I...] = τII_I
                η_vep[I...] = ηvep_I
            end
            λ[I...] = λ_I
            ΔPψ[I...] = ΔPψ_I

            θc[I...] = γ_eff[I...] * RP[I...] + ΔPψ_I

            # the edges above read η_inv, never η, so the center can overwrite η in place
            if !linear_viscosity
                η[I...] = _update_viscosity(
                    viscosity_update, (τxx_I, τyy_I, τzz_I, τyz_I, τxz_I, τxy_I), (ε, τij_o, dt),
                    ratio, rheology, local_viscosity_args(visc_args, I...), ηij, ν, cutoff
                )
            end
        end
    end

    return nothing
end

@inline compute_local_stress(εij, τij_o, η, P, λ, λ_relaxation, rheology, phase_ratio, dt, EII) =
    compute_local_stress(εij, τij_o, η, P, λ, λ_relaxation, rheology, phase_ratio, dt, EII, zero(P))

@inline compute_local_stress(εij, τij_o, η, P, λ, λ_relaxation, rheology, phase_ratio, dt, EII, Pf) =
    compute_local_stress(εij, τij_o, η, P, λ, λ_relaxation, rheology, phase_ratio, dt, EII, Pf, Val(:full))

# `Pf` is the fluid pressure entering the yield function and flow potential. `cap_mode` is
# `Val(:full)`, or `Val(:trial)` to skip the tensile-cap return mapping (see `plastic_correction`).
@generated function compute_local_stress(εij, τij_o, η, P, λ, λ_relaxation, rheology, phase_ratio::SVector{N}, dt, EII, Pf, cap_mode) where {N}
    return quote
        @inline
        # iterate over phases
        v_phases = Base.@ntuple $N phase -> begin
            # get phase ratio
            ratio_I = phase_ratio[phase]
            v = if iszero(ratio_I) # this phase does not contribute
                empty_stress_solution(εij)

            else
                # get rheological properties for this phase
                G = get_shear_modulus(rheology[phase])
                Kb = get_bulk_modulus(rheology[phase])
                ratio_I .* _compute_local_stress(
                    εij, τij_o, η, P, G, Kb, λ, λ_relaxation, rheology[phase], dt, EII, Pf, cap_mode
                )
            end
        end
        # sum contributions from all phases; unrolled, because `reduce` passes the tuples to a
        # non-inlined fold through GPU local memory
        v = v_phases[1]
        Base.@nexprs $(N - 1) phase -> v = v .+ v_phases[phase + 1]
        return v # this returns (τ_ij...), (εij_pl...), τII, λ, ΔPψ, ηvep
    end
end

@inline function _compute_local_stress(εij, τij_o, η, P, G, Kb, λ, λ_relaxation, rheology, dt, EII, Pf = zero(P), cap_mode = Val(:full))
    # Only is_pl and η_reg are still needed locally; F + gradients come from GeoParams.
    # EII=0 here matches the existing DYREL pattern (no EII-softening in the inner loop).
    ispl, _, _, _, _, η_reg = plastic_params(rheology, EII)

    # viscoelastic viscosity
    # Stable for both finite and infinite shear modulus: G == Inf gives η_ve == η.
    inv_Gdt = inv(G * dt)
    η_ve = η / @muladd(1 + η * inv_Gdt)
    # effective strain rate; halving is exact, so this equals inv(2 * G * dt) without a division
    inv_2Gdt = inv_Gdt / 2
    εij_eff = @. εij + τij_o * inv_2Gdt

    # early return if there is no deformation
    all(iszero, εij_eff) && !has_tensile_cap(rheology.CompositeRheology[1].elements) &&
        return (zero_tuple(εij)..., zero_tuple(εij)..., 0.0, 0.0, 0.0, η, 0.0)

    # trial stress
    τij = @. 2 * η_ve * εij_eff
    τII = second_invariant(τij)

    λ, dQdτ, dQdP = plastic_correction(
        (rheology,), 1, τij, P, EII, η_ve, Kb * dt, η_reg, λ, λ_relaxation, ispl; Pf, cap_mode
    )
    ε_vol_pl = -λ * dQdP

    # Update stress and plastic strain rate
    τij, τII, εij_pl, ΔPψ = if !iszero(λ)
        εij_pl = @. λ * dQdτ
        τij = @. τij - 2.0 * η_ve * εij_pl
        τII = second_invariant(τij)
        # Pressure correction from volumetric flow
        ΔPψ = iszero(dQdP) ? 0.0 : -λ * dQdP * Kb * dt
        τij, τII, εij_pl, ΔPψ
    else
        εij_pl = zero_tuple(εij)
        ΔPψ = 0.0
        τij, τII, εij_pl, ΔPψ
    end

    # Effective viscoelastic-plastic viscosity
    η_vep = effective_viscosity(τII, second_invariant(εij), η)

    return τij..., εij_pl..., τII, λ, ΔPψ, η_vep, ε_vol_pl
end

# this returns zero for: τxx, τyy, τxy, εxx_pl, εyy_pl, εxy_pl, τII, λ, ΔPψ, ηvep, ε_vol_pl
@inline empty_stress_solution(::NTuple{3, T}) where {T} = zero_tuple(T, Val(11))
# 3D placeholder: τxx, τyy, τzz, τyz, τxz, τxy, εxx_pl..εxy_pl, τII, λ, ΔPψ, ηvep, ε_vol_pl
@inline empty_stress_solution(::NTuple{6, T}) where {T} = zero_tuple(T, Val(17))

@inline zero_tuple(::Type{T}, ::Val{N}) where {T, N} = ntuple(_ -> zero(T), Val(N))
@inline zero_tuple(::NTuple{N, T}) where {T, N} = zero_tuple(T, Val(N))


## VARIATIONAL STOKES STRESS KERNELS

function compute_stress_DYREL!(stokes, rheology, phase_ratios, ϕ::JustRelax.RockRatio, λ_relaxation, dt; Pf = nothing, stress_buffers = nothing, η_inv = nothing, diagnostics = Val(true))
    if ndims(stokes.P) == 3
        return compute_stress_DYREL!(Val(3), stokes, rheology, phase_ratios, λ_relaxation, dt; Pf, ϕ, stress_buffers, η_inv, diagnostics)
    end

    ni = size(phase_ratios.vertex)
    @parallel_async (@idx ni) compute_stress_DYREL!(
        (stokes.τ.xx, stokes.τ.yy, stokes.τ.xy_c),          # centers
        (stokes.τ.xx_v, stokes.τ.yy_v, stokes.τ.xy),        # vertices
        (stokes.τ_o.xx, stokes.τ_o.yy, stokes.τ_o.xy_c),    # centers
        (stokes.τ_o.xx_v, stokes.τ_o.yy_v, stokes.τ_o.xy),  # vertices
        stokes.τ.II,
        (stokes.ε.xx, stokes.ε.yy, stokes.ε.xy),            # staggered grid
        (stokes.ε_pl.xx, stokes.ε_pl.yy, stokes.ε_pl.xy), # centers
        stokes.EII_pl,                                      # accumulated plastic strain rate @ centers
        stokes.ε_vol_pl,                                    # volumetric plastic strain rate @ centers
        stokes.P,
        check_fluid_pressure(Pf, stokes.P),
        stokes.λ,
        stokes.λv,
        stokes.viscosity.η,
        inverse_viscosity(stokes.viscosity.η, η_inv),
        stokes.viscosity.η_vep,
        stokes.ΔPψ,
        ϕ::JustRelax.RockRatio,
        rheology, phase_ratios.center, phase_ratios.vertex, λ_relaxation, dt,
        periodic_dims(stokes), diagnostics,
    )
    return nothing
end

@parallel_indices (I...) function compute_stress_DYREL!(
        τ,
        τ_v,
        τ_o,
        τ_ov,
        τII,
        ε,
        ε_pl,
        EII_pl,
        ε_vol_pl,
        P,
        Pf,
        λ,
        λv,
        η,
        η_inv,
        η_vep,
        ΔPψ,
        ϕ::JustRelax.RockRatio,
        rheology, phase_ratios_center, phase_ratios_vertex, λ_relaxation, dt,
        periodic, diagnostics,
    )

    Base.@propagate_inbounds @inline av(A) = sum(JustRelax2D._gather(A, I...)) / 4

    ni = size(phase_ratios_center)

    @inbounds begin
        ## VERTEX CALCULATION
        @inbounds if isvalid_v(ϕ, I...)
            # The cell stencil of a vertex wraps across a periodic seam instead of degenerating
            # onto the cells on one side of it, so both copies of the seam plane see the same
            # material.
            Ic = clamped_indices(ni, periodic, I...)
            τij_o = τ_ov[1][I...], τ_ov[2][I...], τ_ov[3][I...]
            εij = av_clamped(ε[1], Ic...), av_clamped(ε[2], Ic...), ε[3][I...]
            λvij = λv[I...]
            ηij = harm_inv_clamped(η_inv, Ic...)
            Pij = av_clamped(P, Ic...)
            Pfij = sample_Pf(Pf, av_clamped, Pij, Ic...)
            EIIvij = av_clamped(EII_pl, Ic...)
            ratio = phase_ratios_vertex[I...]

            # compute local stress
            τxx_I, τyy_I, τxy_I, εxx_pl, εyy_pl, εxy_pl, _, λ_I, _, _, _ = compute_local_stress(εij, τij_o, ηij, Pij, λvij, λ_relaxation, rheology, ratio, dt, EIIvij, Pfij)

            # update arrays
            τ_v[1][I...], τ_v[2][I...], τ_v[3][I...] = τxx_I, τyy_I, τxy_I
            stores_diagnostics(diagnostics) && (ε_pl[3][I...] = εxy_pl)
            λv[I...] = λ_I

        else
            τ_v[1][I...], τ_v[2][I...], τ_v[3][I...] = 0.0e0, 0.0e0, 0.0e0
            λv[I...] = 0.0e0

        end

        ## CENTER CALCULATION
        if all(I .≤ ni)
            @inbounds if isvalid_c(ϕ, I...)
                τij_o = τ_o[1][I...], τ_o[2][I...], τ_o[3][I...]
                εij = ε[1][I...], ε[2][I...], av(ε[3])
                λij = λ[I...]
                ηij = η[I...]
                Pij = P[I...]
                Pfij = sample_Pf(Pf, getindex, Pij, I...)
                EIIij = EII_pl[I...]
                ratio = phase_ratios_center[I...]

                # compute local stress
                τxx_I, τyy_I, τxy_I, εxx_pl, εyy_pl, εxy_pl, τII_I, λ_I, ΔPψ_I, ηvep_I, ε_vol_pl_I =
                    compute_local_stress(εij, τij_o, ηij, Pij, λij, λ_relaxation, rheology, ratio, dt, EIIij, Pfij)
                # update arrays
                τ[1][I...], τ[2][I...], τ[3][I...] = τxx_I, τyy_I, τxy_I
                if stores_diagnostics(diagnostics)
                    ε_pl[1][I...], ε_pl[2][I...] = εxx_pl, εyy_pl
                    ε_vol_pl[I...] = ε_vol_pl_I
                    τII[I...] = τII_I
                    η_vep[I...] = ηvep_I
                end
                λ[I...] = λ_I
                ΔPψ[I...] = ΔPψ_I

            else
                τ[1][I...], τ[2][I...], τ[3][I...] = 0.0e0, 0.0e0, 0.0e0
                ε_pl[1][I...], ε_pl[2][I...], ε_pl[3][I...] = 0.0e0, 0.0e0, 0.0e0
                ε_vol_pl[I...] = 0.0e0
                τII[I...] = 0.0e0
                η_vep[I...] = 0.0e0
                λ[I...] = 0.0e0
                ΔPψ[I...] = 0.0e0

            end
        end
    end

    return nothing
end
