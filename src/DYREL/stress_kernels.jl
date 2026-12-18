compute_stress_DYREL!(stokes, rheology, phase_ratios, λ_relaxation, dt; P_trial = stokes.P, Pf = nothing, ϕ = nothing, stress_buffers = nothing, η_inv = nothing, diagnostics = Val(true), air_phase::Integer = 0) =
    compute_stress_DYREL!(Val(ndims(stokes.P)), stokes, rheology, phase_ratios, λ_relaxation, dt; P_trial, Pf, ϕ, stress_buffers, η_inv, diagnostics, air_phase)

compute_stress_DYREL!(stokes, rheology, phase_ratios, ϕ::JustRelax.RockRatio, λ_relaxation, dt; kwargs...) =
    compute_stress_DYREL!(stokes, rheology, phase_ratios, λ_relaxation, dt; ϕ, kwargs...)

compute_stress_viscosity_DYREL!(
    stokes, θc, γ_eff, rheology, phase_ratios, λ_relaxation, dt, viscosity_relaxation, args, viscosity_cutoff, linear_viscosity;
    P_trial = stokes.P, η_inv = nothing, diagnostics = Val(true),
) =
    compute_stress_viscosity_DYREL!(
    Val(ndims(stokes.P)), stokes, θc, γ_eff, rheology, phase_ratios, λ_relaxation, dt, viscosity_relaxation, args, viscosity_cutoff, linear_viscosity;
    P_trial, η_inv, diagnostics,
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

# Stress points outside the rock (`ϕ::RockRatio`) get the zero solution; `ϕ = nothing` keeps all.
@inline valid_stress(::Nothing, location, I...) = true
@inline valid_stress(ϕ::JustRelax.RockRatio, ::Val{:center}, I...) = isvalid_c(ϕ, I...)
@inline valid_stress(ϕ::JustRelax.RockRatio, ::Val{:vertex}, I...) = isvalid_v(ϕ, I...)
@inline valid_stress(ϕ::JustRelax.RockRatio, ::Val{:yz}, I...) = isvalid_yz(ϕ, I...)
@inline valid_stress(ϕ::JustRelax.RockRatio, ::Val{:xz}, I...) = isvalid_xz(ϕ, I...)
@inline valid_stress(ϕ::JustRelax.RockRatio, ::Val{:xy}, I...) = isvalid_xy(ϕ, I...)

## τII-VISCOSITY AND θc UPDATE IN THE STRESS PASS
# `viscosity_update = nothing` updates the stress only. Otherwise it holds the arrays and
# parameters to also refresh the creep viscosities from the in-register stress and to assemble
# the small pressure correction θc = γ_eff·RP + ΔPψ in the same pass. Every point reads only its own
# viscosity (3D edges read `η_inv`, refreshed from η after the kernel), so this is race-free.
# θc keeps the large hydrostatic P out of the sum, which is precision-safe because both terms are
# small corrections of similar magnitude; the momentum kernel then reads P and θc only.
@inline update_vertex_viscosity!(::Nothing, τ, ratio, rheology, η_old, periodic, I...) = nothing
Base.@propagate_inbounds @inline function update_vertex_viscosity!(f, τ, ratio, rheology, η_old, periodic, I...)
    f.linear_viscosity ||
        (f.ηv[I...] = _update_τII_viscosity(τ..., ratio, rheology, local_viscosity_args_vertex(f.args, periodic, I...), η_old, f.ν, f.cutoff))
    return nothing
end

@inline update_center_θc_and_viscosity!(::Nothing, η, τ, ratio, rheology, η_old, ΔPψ, I...) = nothing
Base.@propagate_inbounds @inline function update_center_θc_and_viscosity!(f, η, τ, ratio, rheology, η_old, ΔPψ, I...)
    f.θc[I...] = f.γ_eff[I...] * f.RP[I...] + ΔPψ
    f.linear_viscosity ||
        (η[I...] = _update_τII_viscosity(τ..., ratio, rheology, local_viscosity_args(f.args, I...), η_old, f.ν, f.cutoff))
    return nothing
end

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

# 2D Kernel
function compute_stress_DYREL!(
        ::Val{2}, stokes, rheology, phase_ratios, λ_relaxation, dt;
        P_trial = stokes.P, Pf = nothing, ϕ = nothing, stress_buffers = nothing, η_inv = nothing, diagnostics = Val(true),
        air_phase::Integer = 0,
    )
    _compute_stress_DYREL2D!(
        stokes, P_trial, check_fluid_pressure(Pf, stokes.P), stokes.viscosity.ηv, ϕ, air_phase, nothing,
        rheology, phase_ratios, λ_relaxation, dt, diagnostics,
    )
    return nothing
end

function compute_stress_viscosity_DYREL!(
        ::Val{2},
        stokes, θc, γ_eff, rheology, phase_ratios, λ_relaxation, dt, viscosity_relaxation, args, viscosity_cutoff, linear_viscosity;
        P_trial = stokes.P, η_inv = nothing, diagnostics = Val(true),
    )
    (; ηv) = stokes.viscosity
    viscosity_update = (; θc, RP = stokes.R.RP, γ_eff, ηv, ν = viscosity_relaxation, args, cutoff = viscosity_cutoff, linear_viscosity)
    _compute_stress_DYREL2D!(
        stokes, P_trial, fluid_pressure(args, stokes.P), ηv, nothing, 0, viscosity_update, rheology, phase_ratios, λ_relaxation, dt, diagnostics,
    )
    return nothing
end

function _compute_stress_DYREL2D!(stokes, P_trial, Pf, ηv, ϕ, air_phase, viscosity_update, rheology, phase_ratios, λ_relaxation, dt, diagnostics)
    ni = size(phase_ratios.vertex)
    @parallel_async (@idx ni) compute_stress_DYREL!(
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
        P_trial,
        Pf,
        stokes.λ,
        stokes.λv,
        stokes.viscosity.η,
        ηv,                                                 # rheology evaluated at the vertices
        stokes.viscosity.η_vep,
        stokes.ΔPψ,
        ϕ, air_phase, viscosity_update,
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
        P_trial,
        Pf,
        λ,
        λv,
        η,
        ηv,
        η_vep,
        ΔPψ,
        ϕ, air_phase, viscosity_update,
        rheology, phase_ratios_center, phase_ratios_vertex, λ_relaxation, dt,
        periodic, diagnostics,
    )
    compute_stress_DYREL_point!(
        τ, τ_v, τ_o, τ_ov, τII, ε, ε_pl, EII_pl, ε_vol_pl, P, P_trial, Pf, λ, λv, η, ηv, η_vep, ΔPψ,
        ϕ, air_phase, viscosity_update, rheology, phase_ratios_center, phase_ratios_vertex,
        λ_relaxation, dt, periodic, diagnostics, I...,
    )
    return nothing
end

# Local stress update at a vertex or center `I`. The adjoint passes its linearization at the
# converged state in place of the rheology (`LocalTangent`).
@inline local_stress(rheology, location, I, εij, τij_o, η, P, λ, λ_relaxation, ratio, dt, EII, Pf, P_trial) =
    compute_local_stress(εij, τij_o, η, P, λ, λ_relaxation, rheology, ratio, dt, EII, Pf, Val(:full), P_trial)

# Pointwise form of the 2D kernel, shared by the forward solver and the Enzyme pullbacks of the
# adjoint, which differentiate one point at a time.
@inline function compute_stress_DYREL_point!(
        τ, τ_v, τ_o, τ_ov, τII, ε, ε_pl, EII_pl, ε_vol_pl, P, P_trial, Pf, λ, λv, η, ηv, η_vep, ΔPψ,
        ϕ, air_phase, viscosity_update, rheology, phase_ratios_center, phase_ratios_vertex,
        λ_relaxation, dt, periodic, diagnostics, I::Vararg{Integer, 2},
    )
    compute_stress_DYREL_vertex!(
        τ, τ_v, τ_o, τ_ov, τII, ε, ε_pl, EII_pl, ε_vol_pl, P, P_trial, Pf, λ, λv, η, ηv, η_vep, ΔPψ,
        ϕ, air_phase, viscosity_update, rheology, phase_ratios_center, phase_ratios_vertex,
        λ_relaxation, dt, periodic, diagnostics, I...,
    )
    all(I .≤ size(phase_ratios_center)) && compute_stress_DYREL_center!(
        τ, τ_v, τ_o, τ_ov, τII, ε, ε_pl, EII_pl, ε_vol_pl, P, P_trial, Pf, λ, λv, η, ηv, η_vep, ΔPψ,
        ϕ, air_phase, viscosity_update, rheology, phase_ratios_center, phase_ratios_vertex,
        λ_relaxation, dt, periodic, diagnostics, I...,
    )
    return nothing
end

@inline function compute_stress_DYREL_vertex!(
        τ, τ_v, τ_o, τ_ov, τII, ε, ε_pl, EII_pl, ε_vol_pl, P, P_trial, Pf, λ, λv, η, ηv, η_vep, ΔPψ,
        ϕ, air_phase, viscosity_update, rheology, phase_ratios_center, phase_ratios_vertex,
        λ_relaxation, dt, periodic, diagnostics, I::Vararg{Integer, 2},
    )
    # The cell stencil of a vertex wraps across a periodic seam instead of degenerating onto the
    # cells on one side of it, so both copies of the seam plane see the same material.
    @inbounds begin
        # Masked points skip the stencil loads and get the zero solution.
        τxx_I, τyy_I, τxy_I, εxx_pl, εyy_pl, εxy_pl, _, λ_I, = if valid_stress(ϕ, Val(:vertex), I...)
            Ic = clamped_indices(size(phase_ratios_center), periodic, I...)
            τij_o = τ_ov[1][I...], τ_ov[2][I...], τ_ov[3][I...]
            εij = av_clamped(ε[1], Ic...), av_clamped(ε[2], Ic...), ε[3][I...]
            λvij = λv[I...]
            # the vertex viscosity is evaluated at the vertex, not averaged from the cells
            ηij = ηv[I...]
            Pij = av_clamped(P, Ic...)
            P_trial_ij = av_clamped(P_trial, Ic...)
            Pfij = sample_Pf(Pf, av_clamped, Pij, Ic...)
            EIIv = av_clamped(EII_pl, Ic...)
            # Air lies outside the rock domain: drop it from the mix, as the viscosity does.
            ratio = viscosity_phase_ratio(air_phase, phase_ratios_vertex[I...])
            sol = local_stress(rheology, Val(:vertex), I, εij, τij_o, ηij, Pij, λvij, λ_relaxation, ratio, dt, EIIv, Pfij, P_trial_ij)
            update_vertex_viscosity!(viscosity_update, (sol[1], sol[2], sol[3]), ratio, rheology, ηij, periodic, I...)
            sol
        else
            empty_stress_solution(eltype(P), Val(2))
        end

        # update arrays
        τ_v[1][I...], τ_v[2][I...], τ_v[3][I...] = τxx_I, τyy_I, τxy_I
        stores_diagnostics(diagnostics) && (ε_pl[3][I...] = εxy_pl)
        λv[I...] = λ_I
    end
    return nothing
end

@inline function compute_stress_DYREL_center!(
        τ, τ_v, τ_o, τ_ov, τII, ε, ε_pl, EII_pl, ε_vol_pl, P, P_trial, Pf, λ, λv, η, ηv, η_vep, ΔPψ,
        ϕ, air_phase, viscosity_update, rheology, phase_ratios_center, phase_ratios_vertex,
        λ_relaxation, dt, periodic, diagnostics, I::Vararg{Integer, 2},
    )
    Base.@propagate_inbounds @inline av(A) = sum(JustRelax2D._gather(A, I...)) / 4
    @inbounds begin
        τxx_I, τyy_I, τxy_I, εxx_pl, εyy_pl, εxy_pl, τII_I, λ_I, ΔPψ_I, ηvep_I, ε_vol_pl_I = if valid_stress(ϕ, Val(:center), I...)
            τij_o = τ_o[1][I...], τ_o[2][I...], τ_o[3][I...]
            εij = ε[1][I...], ε[2][I...], av(ε[3])
            λij = λ[I...]
            ηij = η[I...]
            Pij = P[I...]
            P_trial_ij = P_trial[I...]
            Pfij = sample_Pf(Pf, getindex, Pij, I...)
            EII = EII_pl[I...]
            ratio = viscosity_phase_ratio(air_phase, phase_ratios_center[I...])
            sol = local_stress(rheology, Val(:center), I, εij, τij_o, ηij, Pij, λij, λ_relaxation, ratio, dt, EII, Pfij, P_trial_ij)
            update_center_θc_and_viscosity!(viscosity_update, η, (sol[1], sol[2], sol[3]), ratio, rheology, ηij, sol[9], I...)
            sol
        else
            empty_stress_solution(eltype(P), Val(2))
        end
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
        P_trial = stokes.P,
        Pf = nothing,
        ϕ = nothing,
        stress_buffers = nothing,
        η_inv = nothing,
        diagnostics = Val(true),
        air_phase::Integer = 0,
    )

    ni = size(phase_ratios.vertex)
    η_inv = inverse_viscosity(stokes.viscosity.η, η_inv)
    # The tensile-cap return mapping is register-heavy; compiled into the main pass it slows
    # every point down. A trial pass flags the yielding points, and a second pass with the
    # full return mapping updates only those.
    if any(r -> has_tensile_cap(r.CompositeRheology[1].elements), rheology)
        buffers = isnothing(stress_buffers) ? stress_pass_buffers(stokes, phase_ratios) : stress_buffers
        _compute_stress_DYREL3D!(Val(:trial), buffers.flags, stokes, P_trial, η_inv, rheology, phase_ratios, λ_relaxation, dt, Pf, ϕ, air_phase, nothing, diagnostics)
        # The yielding points are sparse and scattered; compacting them into dense lists keeps
        # whole warps busy with the return mapping instead of a few lanes per warp.
        compact_stress_points!(buffers)
        points = CartesianIndices(ni)
        for (k, location) in enumerate((Val((:center,)), Val((:yz,)), Val((:xz,)), Val((:xy,))))
            n = Int(buffers.offsets_host[k, end])
            iszero(n) && continue
            list = (view(buffers.list, 1:n, k), points, nothing, nothing)
            _compute_stress_DYREL3D!(Val(:list), list, stokes, P_trial, η_inv, rheology, phase_ratios, λ_relaxation, dt, Pf, ϕ, air_phase, nothing, diagnostics, location, (n, 1, 1))
        end
    else
        _compute_stress_DYREL3D!(Val(:full), ntuple(_ -> nothing, Val(4)), stokes, P_trial, η_inv, rheology, phase_ratios, λ_relaxation, dt, Pf, ϕ, air_phase, nothing, diagnostics)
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

function _compute_stress_DYREL3D!(mode, flags, stokes, P_trial, η_inv, rheology, phase_ratios, λ_relaxation, dt, Pf, ϕ, air_phase, viscosity_update, diagnostics, locations = Val((:center, :yz, :xz, :xy)), ni = size(phase_ratios.vertex))
    # small blocks: with plasticity the kernel needs ~140 registers, so 256-thread blocks fit
    # only one per multiprocessor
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
        P_trial,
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
        air_phase,
        viscosity_update,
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
        P_trial,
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
        air_phase,
        viscosity_update,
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
        # Masked points skip the stencil loads and get the zero solution.
        ## yz
        if updates_location(locations, :yz) && all(I .≤ size(εij[1]))
            _, _, _, τyz_I, _, _, _, _, _, εyz_pl, _, _, _, λ_I, = if valid_stress(ϕ, Val(:yz), I...)
                # interpolate to ith vertex
                ηij = harm_inv_clamped_yz(η_inv, Ic...)
                Pij = av_clamped_yz(P, Ic...)
                P_trial_ij = av_clamped_yz(P_trial, Ic...)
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
                ratio = viscosity_phase_ratio(air_phase, @inbounds phase_yz[I...])
                compute_local_stress(ε, τij_o, ηij, Pij, λvij, λ_relaxation, rheology, ratio, dt, EIIv_ij, Pfij, stress_cap_mode(mode), P_trial_ij)
            else
                empty_stress_solution(eltype(P), Val(3))
            end

            # update arrays
            if keep_stress!(mode, flags[2], λ_I, I...)
                τ_shear[1][I...] = τyz_I
                stores_diagnostics(diagnostics) && (εij_pl[1][I...] = εyz_pl)
                λv[1][I...] = λ_I
            end
        end

        ## xz
        if updates_location(locations, :xz) && all(I .≤ size(εij[2]))
            _, _, _, _, τxz_I, _, _, _, _, _, εxz_pl, _, _, λ_I, = if valid_stress(ϕ, Val(:xz), I...)
                ηij = harm_inv_clamped_xz(η_inv, Ic...)
                Pij = av_clamped_xz(P, Ic...)
                P_trial_ij = av_clamped_xz(P_trial, Ic...)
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
                ratio = viscosity_phase_ratio(air_phase, @inbounds phase_xz[I...])
                compute_local_stress(ε, τij_o, ηij, Pij, λvij, λ_relaxation, rheology, ratio, dt, EIIv_ij, Pfij, stress_cap_mode(mode), P_trial_ij)
            else
                empty_stress_solution(eltype(P), Val(3))
            end

            if keep_stress!(mode, flags[3], λ_I, I...)
                τ_shear[2][I...] = τxz_I
                stores_diagnostics(diagnostics) && (εij_pl[2][I...] = εxz_pl)
                λv[2][I...] = λ_I
            end
        end

        ## xy
        if updates_location(locations, :xy) && all(I .≤ size(εij[3]))
            _, _, _, _, _, τxy_I, _, _, _, _, _, εxy_pl, _, λ_I, = if valid_stress(ϕ, Val(:xy), I...)
                ηij = harm_inv_clamped_xy(η_inv, Ic...)
                Pij = av_clamped_xy(P, Ic...)
                P_trial_ij = av_clamped_xy(P_trial, Ic...)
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
                ratio = viscosity_phase_ratio(air_phase, @inbounds phase_xy[I...])
                compute_local_stress(ε, τij_o, ηij, Pij, λvij, λ_relaxation, rheology, ratio, dt, EIIv_ij, Pfij, stress_cap_mode(mode), P_trial_ij)
            else
                empty_stress_solution(eltype(P), Val(3))
            end

            if keep_stress!(mode, flags[4], λ_I, I...)
                τ_shear[3][I...] = τxy_I
                stores_diagnostics(diagnostics) && (εij_pl[3][I...] = εxy_pl)
                λv[3][I...] = λ_I
            end
        end

        ## center
        if updates_location(locations, :center) && all(I .≤ ni)
            ηij = η[I...]
            ratio = viscosity_phase_ratio(air_phase, @inbounds phase_ratios_center[I...])
            τxx_I, τyy_I, τzz_I, τyz_I, τxz_I, τxy_I, εxx_pl, εyy_pl, εzz_pl, _, _, _, τII_I, λ_I, ΔPψ_I, ηvep_I, ε_vol_pl_I = if valid_stress(ϕ, Val(:center), I...)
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
                Pij = P[I...]
                P_trial_ij = P_trial[I...]
                Pfij = sample_Pf(Pf, getindex, Pij, I...)
                EII = EII_pl[I...]
                compute_local_stress(ε, τij_o, ηij, Pij, λij, λ_relaxation, rheology, ratio, dt, EII, Pfij, stress_cap_mode(mode), P_trial_ij)
            else
                empty_stress_solution(eltype(P), Val(3))
            end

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
                # the edges read η_inv, never η, so the center can overwrite η in place
                update_center_θc_and_viscosity!(viscosity_update, η, (τxx_I, τyy_I, τzz_I, τyz_I, τxz_I, τxy_I), ratio, rheology, ηij, ΔPψ_I, I...)
            end
        end
    end

    return nothing
end

function compute_stress_viscosity_DYREL!(
        ::Val{3},
        stokes, θc, γ_eff, rheology, phase_ratios, λ_relaxation, dt, viscosity_relaxation, args, viscosity_cutoff, linear_viscosity;
        P_trial = stokes.P, η_inv = nothing, diagnostics = Val(true),
    )
    η_inv = inverse_viscosity(stokes.viscosity.η, η_inv)
    viscosity_update = (; θc, RP = stokes.R.RP, γ_eff, ν = viscosity_relaxation, args, cutoff = viscosity_cutoff, linear_viscosity)
    # one pass with the full return mapping at every point, tensile cap included
    _compute_stress_DYREL3D!(
        Val(:full), ntuple(_ -> nothing, Val(4)), stokes, P_trial, η_inv, rheology, phase_ratios, λ_relaxation, dt,
        fluid_pressure(args, stokes.P), nothing, 0, viscosity_update, diagnostics,
    )
    linear_viscosity || (@. η_inv = inv(stokes.viscosity.η))
    return nothing
end

@inline compute_local_stress(εij, τij_o, η, P, λ, λ_relaxation, rheology, phase_ratio, dt, EII) =
    compute_local_stress(εij, τij_o, η, P, λ, λ_relaxation, rheology, phase_ratio, dt, EII, zero(P))

@inline compute_local_stress(εij, τij_o, η, P, λ, λ_relaxation, rheology, phase_ratio, dt, EII, Pf) =
    compute_local_stress(εij, τij_o, η, P, λ, λ_relaxation, rheology, phase_ratio, dt, EII, Pf, Val(:full), P)

# `Pf` is the fluid pressure entering the yield function and flow potential. `cap_mode` is
# `Val(:full)`, or `Val(:trial)` to skip the tensile-cap return mapping (see `plastic_correction`).
# `P_trial` is the pressure after the pending Powell-Hestenes update (see `trial_pressure!`).
@generated function compute_local_stress(εij, τij_o, η, P, λ, λ_relaxation, rheology, phase_ratio::SVector{N}, dt, EII, Pf, cap_mode, P_trial) where {N}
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
                    εij, τij_o, η, P, G, Kb, λ, λ_relaxation, rheology[phase], dt, EII, Pf, cap_mode, P_trial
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

@inline function _compute_local_stress(εij, τij_o, η, P, G, Kb, λ, λ_relaxation, rheology, dt, EII, Pf = zero(P), cap_mode = Val(:full), P_trial = P)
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
    reduce(&, map(iszero, εij_eff)) && !has_tensile_cap(rheology.CompositeRheology[1].elements) &&
        return (zero_tuple(εij)..., zero_tuple(εij)..., 0.0, 0.0, 0.0, η, 0.0)

    # trial stress
    τij = @. 2 * η_ve * εij_eff
    τII = second_invariant(τij)

    λ, dQdτ, dQdP = plastic_correction(
        (rheology,), 1, τij, P, EII, η_ve, Kb * dt, η_reg, λ, λ_relaxation, ispl; Pf, cap_mode, P_trial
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
@inline empty_stress_solution(::Type{T}, ::Val{2}) where {T} = zero_tuple(T, Val(11))
# 3D placeholder: τxx, τyy, τzz, τyz, τxz, τxy, εxx_pl..εxy_pl, τII, λ, ΔPψ, ηvep, ε_vol_pl
@inline empty_stress_solution(::Type{T}, ::Val{3}) where {T} = zero_tuple(T, Val(17))
@inline empty_stress_solution(::NTuple{3, T}) where {T} = empty_stress_solution(T, Val(2))
@inline empty_stress_solution(::NTuple{6, T}) where {T} = empty_stress_solution(T, Val(3))

@inline zero_tuple(::Type{T}, ::Val{N}) where {T, N} = ntuple(_ -> zero(T), Val(N))
@inline zero_tuple(::NTuple{N, T}) where {T, N} = zero_tuple(T, Val(N))
