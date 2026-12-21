push!(LOAD_PATH, "..")
@static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    using AMDGPU
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    import CUDA
end

using Test
using GeoParams
using JustRelax, JustRelax.JustRelax2D
using ParallelStencil

const backend = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    @init_parallel_stencil(AMDGPU, Float64, 2)
    JustRelax.AMDGPUBackend
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    @init_parallel_stencil(CUDA, Float64, 2)
    JustRelax.CUDABackend
else
    @init_parallel_stencil(Threads, Float64, 2)
    JustRelax.CPUBackend
end

using JustPIC
const backend_JP = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    AMDGPU.ROCBackend
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    CUDA.CUDABackend
else
    JustPIC.CPU
end

const JR2K = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    Base.get_extension(JustRelax, :JustRelaxAMDGPUExt).JustRelax2D
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    Base.get_extension(JustRelax, :JustRelaxCUDAExt).JustRelax2D
else
    JustRelax.JustRelax2D
end

@parallel_indices (i, j) function set_weak_fraction!(phases, w)
    @index phases[1, i, j] = 1 - w[i]
    @index phases[2, i, j] = w[i]
    return nothing
end

device(A) = PTArray(backend)(A)

# One APT stress update, iterated at fixed strain rate until the stored stresses change by less
# than `tol` relative (`tol = 0` runs all `iters`); the variational kernel when `ϕ` is a
# `RockRatio`. Returns λ and λv; stores the pressure correction in `stokes.ΔPψ`.
function apt_stress_update!(stokes, rheology, phase_ratios, dt, ϕ, θ_dτ; relλ = 1.0, iters = 10_000, tol = 1.0e-12)
    ni = size(stokes.P)
    τ_trial = JR2K.trial_buffers(stokes)
    JR2K.compute_trial_stress!(τ_trial, stokes, stokes.viscosity.ηv, rheology, phase_ratios, dt, ϕ, 0)
    λ, λv, Pc = @zeros(ni...), @zeros(ni .+ 1...), @zeros(ni...)
    (; τ) = stokes
    stored = (τ.xx, τ.yy, τ.xy_c, τ.xy)
    change = Inf
    for _ in 1:iters
        old = map(Array, stored)
        foreach(JR2K.STRESS_PASSES_2D) do pass
            args = (
                pass, @strain(stokes), @plastic_strain(stokes), stokes.EII_pl, stokes.ε_vol_pl,
                @tensor_center(τ), @tensor_vertex(τ), τ_trial, stokes.P, Pc, nothing,
                stokes.viscosity.η, stokes.viscosity.ηv, λ, λv, τ.II, stokes.viscosity.η_vep,
                relλ, dt, θ_dτ, rheology, phase_ratios.center, phase_ratios.vertex,
            )
            if isnothing(ϕ)
                @parallel (@idx ni .+ 1) JR2K.update_stresses_center_vertex_ps!(args...)
            else
                @parallel (@idx ni .+ 1) JR2K.update_stresses_center_vertex!(args..., ϕ, 0)
            end
        end
        change = maximum(zip(old, stored)) do (a, b)
            b = Array(b)
            maximum(abs, a .- b) / max(maximum(abs, b), floatmin())
        end
        change < tol && break
    end
    iszero(tol) || @test change < tol
    stokes.ΔPψ .= Pc .- stokes.P
    return Array(λ), Array(λv)
end

# Each location owns some stress components and forms their visco-elastic trial stress with
# its own viscosity and phase-mean shear modulus Ḡ = Σ r_p G_p; every other component of its tensor is the mean of the
# trial stress of the owners: centers own xx, yy, vertices own xy.
@testset "Trial stress across a viscosity contrast, $(solver) 2D" for solver in ("DYREL", "APT θ_dτ = 0", "APT θ_dτ = 4")
    yr = 3600 * 24 * 365.25
    ηs, Gs, ηw, Gw = 1.0e23, 30.0e9, 1.0e17, 1.0e9
    ε0 = 1.0e-13
    C = 0.5e6
    ni = (8, 6)
    nx, ny = ni
    # cells i < K are stiff, cells i ≥ K weak; vertex column K is half and half
    K = 5
    wc = [i < K ? 0.0 : 1.0 for i in 1:nx]
    wv = [i < K ? 0.0 : i == K ? 0.5 : 1.0 for i in 1:(nx + 1)]
    harm(a, b) = 2 / (1 / a + 1 / b)
    ηc = [w == 1 ? ηw : ηs for w in wc]
    ηvv = [w == 0 ? ηs : w == 1 ? ηw : harm(ηs, ηw) for w in wv]
    rheology = ntuple(2) do p
        el = ConstantElasticity(; G = p == 1 ? Gs : Gw, Kb = 1.0e11)
        SetMaterialParams(;
            Phase = p,
            CompositeRheology = CompositeRheology((LinearViscous(; η = p == 1 ? ηs : ηw), el, DruckerPrager_regularised(; C, ϕ = 0.0, η_vp = 0.0, Ψ = 0.0))),
            Elasticity = el,
        )
    end
    phase_ratios = PhaseRatios(backend_JP, 2, ni)
    @parallel (@idx ni) set_weak_fraction!(phase_ratios.center, device(wc))
    @parallel (@idx ni .+ 1) set_weak_fraction!(phase_ratios.vertex, device(wv))

    # strain rate at the weak owners only, zero old stress
    trial(ε, η, w, dt) = 2 * η / (1 + η / (((1 - w) * Gs + w * Gw) * dt)) * ε
    Tc(c, i, dt) = trial(wc[i] * (c == 1 ? ε0 : -ε0), ηc[i], wc[i], dt)
    Tv(i, dt) = trial(wv[i] > 0 ? ε0 : 0.0, ηvv[i], wv[i], dt)

    function stress_update(dt, ϕ)
        stokes = StokesArrays(backend, ni)
        stokes.viscosity.η .= device([ηc[i] for i in 1:nx, j in 1:ny])
        stokes.viscosity.ηv .= device([ηvv[i] for i in 1:(nx + 1), j in 1:(ny + 1)])
        stokes.ε.xx .= device([wc[i] * ε0 for i in 1:nx, j in 1:ny])
        stokes.ε.yy .= device([-wc[i] * ε0 for i in 1:nx, j in 1:ny])
        stokes.ε.xy .= device([wv[i] > 0 ? ε0 : 0.0 for i in 1:(nx + 1), j in 1:(ny + 1)])
        if solver == "DYREL"
            JR2K.compute_stress_DYREL!(stokes, rheology, phase_ratios, 1.0, dt; ϕ)
        else
            λ, λv = apt_stress_update!(stokes, rheology, phase_ratios, dt, ϕ, solver == "APT θ_dτ = 0" ? 0.0 : 4.0)
            copyto!(stokes.λ, λ)
            copyto!(stokes.λv, λv)
        end
        return stokes
    end

    # without a mask, and with the top row of cells masked
    function rock_ratio(masked)
        masked || return nothing, (_...) -> true, (_...) -> true
        fields = ones(nx, ny), ones(nx + 1, ny + 1), ones(nx + 1, ny), ones(nx, ny + 1)
        fields[1][:, ny] .= 0
        fields[2][:, ny + 1] .= 0
        fields[3][:, ny] .= 0
        fields[4][:, ny + 1] .= 0
        ϕ = RockRatio(backend, ni)
        foreach((A, f) -> A .= device(f), (ϕ.center, ϕ.vertex, ϕ.Vx, ϕ.Vy), fields)
        d = zeros(1, 1)
        ϕh = JustRelax.RockRatio(fields..., d, d, d, d)
        return ϕ, (i, j) -> JustRelax.JustRelax2D.isvalid_c(ϕh, i, j), (i, j) -> JustRelax.JustRelax2D.isvalid_v(ϕh, i, j)
    end

    @testset "masked = $masked" for masked in (false, true)
        ϕ, valid_c, valid_v = rock_ratio(masked)
        τII_near = map((35, 140)) do dt_yr
            dt = dt_yr * yr
            stokes = stress_update(dt, ϕ)
            τ = map(Array, (; stokes.τ.xx, stokes.τ.yy, stokes.τ.xy_c, stokes.τ.xx_v, stokes.τ.yy_v, stokes.τ.xy))
            # masked owners carry zero trial stress
            Tcm(c, i, j) = valid_c(i, j) ? Tc(c, i, dt) : 0.0
            Tvm(i, j) = valid_v(i, j) ? Tv(i, dt) : 0.0
            scale = maximum(abs, (Tc(1, nx, dt), Tv(nx + 1, dt)))
            same(a, b) = isapprox(a, b; rtol = 1.0e-10, atol = 1.0e-10 * scale)

            # centers: shear is the mean of the four vertex trial stresses
            for j in 1:ny, i in 1:nx
                valid_c(i, j) || continue
                @test same(τ.xx[i, j], Tc(1, i, dt))
                @test same(τ.yy[i, j], Tc(2, i, dt))
                @test same(τ.xy_c[i, j], (Tvm(i, j) + Tvm(i + 1, j) + Tvm(i, j + 1) + Tvm(i + 1, j + 1)) / 4)
            end
            # vertices: normal components are the mean over the valid cells around them
            for j in 1:(ny + 1), i in 1:(nx + 1)
                valid_v(i, j) || continue
                # a clamped stencil counts an edge cell twice
                cells = [(clamp(ic, 1, nx), clamp(jc, 1, ny)) for ic in (i - 1, i), jc in (j - 1, j)]
                v = filter(c -> valid_c(c...), cells)
                exp_xx = isempty(v) ? 0.0 : sum(c -> Tcm(1, c...), v) / length(v)
                exp_yy = isempty(v) ? 0.0 : sum(c -> Tcm(2, c...), v) / length(v)
                @test same(τ.xx_v[i, j], exp_xx)
                @test same(τ.yy_v[i, j], exp_yy)
                @test same(τ.xy[i, j], Tv(i, dt))
            end
            @test iszero(Array(stokes.λ))
            @test iszero(Array(stokes.λv))
            # largest invariant at the stiff cells and the interface vertices next to the contrast
            j = 1:(ny - 1)
            maximum(
                (
                    maximum(JR2K.second_invariant.(τ.xx[K - 1, j], τ.yy[K - 1, j], τ.xy_c[K - 1, j])),
                    maximum(JR2K.second_invariant.(τ.xx_v[K, j], τ.yy_v[K, j], τ.xy[K, j])),
                )
            )
        end
        # elastic loading of a stiff cell by weak neighbors would grow with dt
        @test abs(τII_near[2] / τII_near[1] - 1) < 0.2
    end
end

@testset "Uniform yielding in simple shear, $(solver) 2D" for solver in ("DYREL", "APT", "variational APT")
    ni = (6, 6)
    el = ConstantElasticity(; G = 1.0, Kb = 10.0)
    # one material, in both phase slots
    rheology = ntuple(
        p -> SetMaterialParams(;
            Phase = p,
            CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0), el, DruckerPrager_regularised(; C = 0.8, ϕ = 0.0, η_vp = 0.0, Ψ = 0.0))),
            Elasticity = el,
        ),
        2,
    )
    phase_ratios = PhaseRatios(backend_JP, 2, ni)
    @parallel (@idx ni) set_weak_fraction!(phase_ratios.center, device(zeros(ni[1])))
    @parallel (@idx ni .+ 1) set_weak_fraction!(phase_ratios.vertex, device(zeros(ni[1] + 1)))
    stokes = StokesArrays(backend, ni)
    stokes.viscosity.η .= 1.0
    stokes.viscosity.ηv .= 1.0
    # trial τII = 2 η_ve ε̇xy = 1, 25 % above the yield stress
    stokes.ε.xy .= 1.0
    λ, λv = if solver == "DYREL"
        JR2K.compute_stress_DYREL!(stokes, rheology, phase_ratios, 1.0, 1.0)
        Array(stokes.λ), Array(stokes.λv)
    else
        ϕ = solver == "APT" ? nothing : RockRatio(backend, ni)
        isnothing(ϕ) || foreach(A -> A .= 1, (ϕ.center, ϕ.vertex, ϕ.Vx, ϕ.Vy))
        apt_stress_update!(stokes, rheology, phase_ratios, 1.0, ϕ, 1.0; relλ = 0.5, iters = 80, tol = 0.0)
    end
    @test all(>(0), λ)
    @test maximum(abs, λ .- λv[1]) ≤ 1.0e-8 * λv[1]
    @test maximum(abs, λv .- λv[1]) ≤ 1.0e-8 * λv[1]
end


# Simple shear yielding where two phases with different shear moduli share every point. Every
# location forms one trial with the phase-mean shear modulus Ḡ = Σ r_p G_p:
# η_ve = η / (1 + η / (Ḡ dt)), T = 2 η_ve ε̇xy; the readers of ε̇xy take the mean T of its
# owners. A pure-shear trial returns along its own direction: for a Drucker–Prager law with
# φ = 0, λ(C) = max(T - C, 0) / (η_ve + η_vp) and τ = T - η_ve λ(C). Both solvers return T once
# per phase, with that phase's cohesion C_p, and weight the results by r_p; `C_p = nothing` is a
# phase without plasticity (λ_p = 0).
function mixed_phase_yielding(η_vp; C = (0.6, 0.6))
    G, r = (1.0, 0.25), (0.5, 0.5)
    η, dt, εxy = 1.0, 1.0, 2.0
    rheology = ntuple(2) do p
        el = ConstantElasticity(; G = G[p], Kb = 10.0)
        laws = isnothing(C[p]) ? (LinearViscous(; η), el) :
            (LinearViscous(; η), el, DruckerPrager_regularised(; C = C[p], ϕ = 0.0, η_vp, Ψ = 0.0))
        SetMaterialParams(; Phase = p, CompositeRheology = CompositeRheology(laws), Elasticity = el)
    end
    # Ḡ = 5/8, η / (Ḡ dt) = 8/5, η_ve = 5/13, T = 20/13
    ηve = η / (1 + η / (sum(r .* G) * dt))
    T = 2 * ηve * εxy
    λ(C) = isnothing(C) ? 0.0 : max(T - C, 0) / (ηve + η_vp)
    expected = (; τ = sum(r .* (T .- ηve .* λ.(C))), λ = sum(r .* λ.(C)))
    return (; rheology, r, η, dt, εxy, ηve, T, expected)
end

# Phase 2 does not yield (T = 20/13 < C_2 = 9/5) or has no plastic law: only phase 1 returns,
# λ = r_1 (T - C_1) / (η_ve + η_vp).
const MIXED_COHESIONS = ((0.6, 0.6), (0.6, 1.8), (0.6, nothing))

@testset "Mixed-phase yielding: closed forms" begin
    for η_vp in (0.0, 0.5)
        (; ηve, T, expected) = mixed_phase_yielding(η_vp)
        @test ηve ≈ 5 / 13
        @test T ≈ 20 / 13
        # λ = (T - C) / (η_ve + η_vp): 61/25 for η_vp = 0, 122/115 for η_vp = 1/2;
        # τ = T - η_ve λ: 3/5 (= C) and 26/23
        @test expected.λ ≈ (iszero(η_vp) ? 61 / 25 : 122 / 115)
        @test expected.τ ≈ (iszero(η_vp) ? 3 / 5 : 26 / 23)
        # half of that λ: 61/50 and 61/115; τ = T - η_ve λ: 139/130 and 399/299
        for C in MIXED_COHESIONS[2:3]
            (; expected) = mixed_phase_yielding(η_vp; C)
            @test expected.λ ≈ (iszero(η_vp) ? 61 / 50 : 61 / 115)
            @test expected.τ ≈ (iszero(η_vp) ? 139 / 130 : 399 / 299)
        end
    end
end

# APT relaxes λ with `relλ`; the fixed point is the same.
const MIXED_SOLVERS = (("DYREL", 1.0), ("APT", 1.0), ("APT", 0.5), ("variational APT", 1.0), ("variational APT", 0.5))

@testset "Mixed-phase yielding, $(solver) 2D, η_vp = $(η_vp), C = $(C), relλ = $(relλ)" for (solver, relλ) in MIXED_SOLVERS, η_vp in (0.0, 0.5), C in MIXED_COHESIONS
    (; rheology, r, η, dt, εxy, expected) = mixed_phase_yielding(η_vp; C)
    ni = (6, 6)
    phase_ratios = PhaseRatios(backend_JP, 2, ni)
    @parallel (@idx ni) set_weak_fraction!(phase_ratios.center, device(fill(r[2], ni[1])))
    @parallel (@idx ni .+ 1) set_weak_fraction!(phase_ratios.vertex, device(fill(r[2], ni[1] + 1)))
    stokes = StokesArrays(backend, ni)
    stokes.viscosity.η .= η
    stokes.viscosity.ηv .= η
    stokes.ε.xy .= εxy
    # vertices own ε̇xy, centers read it; both end in the same state
    if solver == "DYREL"
        JR2K.compute_stress_DYREL!(stokes, rheology, phase_ratios, 1.0, dt)
    else
        ϕ = solver == "APT" ? nothing : RockRatio(backend, ni)
        isnothing(ϕ) || foreach(A -> A .= 1, (ϕ.center, ϕ.vertex, ϕ.Vx, ϕ.Vy))
        λ, λv = apt_stress_update!(stokes, rheology, phase_ratios, dt, ϕ, 1.0; relλ)
        copyto!(stokes.λ, λ)
        copyto!(stokes.λv, λv)
    end
    ref = expected
    @test all(≈(ref.τ; rtol = 1.0e-8), Array(stokes.τ.xy))
    @test all(≈(ref.λ; rtol = 1.0e-8), Array(stokes.λv))
    @test all(≈(ref.τ; rtol = 1.0e-8), Array(stokes.τ.xy_c))
    @test all(≈(ref.λ; rtol = 1.0e-8), Array(stokes.λ))
    # ε̇pl_xy = λ ∂Q/∂τxy = λ / 2 at the vertices
    @test all(≈(ref.λ / 2; rtol = 1.0e-8), Array(stokes.ε_pl.xy))
    if solver == "DYREL"
        @test maximum(abs, Array(stokes.λ) .- Array(stokes.λv)[1]) ≤ 1.0e-14 * ref.λ
        @test maximum(abs, Array(stokes.τ.xy_c) .- Array(stokes.τ.xy)[1]) ≤ 1.0e-14 * abs(ref.τ)
    end
end

# Dilatant (ψ > 0), compressible yielding at the mixed points of the previous case, with a
# different bulk modulus per phase: with P = 0, F = T - C cos φ and λ_p = F / (η_ve + η_vp + K_p dt sin φ sin ψ).
# Both solvers weight λ_p, the volumetric plastic strain rate λ_p sin ψ and the pressure
# correction K_p dt λ_p sin ψ by r_p. Owners and readers agree.
function mixed_phase_dilation(K)
    G, r = (1.0, 0.25), (0.5, 0.5)
    η, dt, εxy, C, φ, ψ, η_vp = 1.0, 1.0, 2.0, 0.6, 30.0, 10.0, 0.5
    rheology = ntuple(2) do p
        el = ConstantElasticity(; G = G[p], Kb = K[p])
        SetMaterialParams(;
            Phase = p,
            CompositeRheology = CompositeRheology((LinearViscous(; η), el, DruckerPrager_regularised(; C, ϕ = φ, η_vp, Ψ = ψ))),
            Elasticity = el,
        )
    end
    ηve = η / (1 + η / (sum(r .* G) * dt))
    F = 2 * ηve * εxy - C * cosd(φ)
    λ(K) = F / (ηve + η_vp + K * dt * sind(φ) * sind(ψ))
    expected = (;
        λ = sum(r .* λ.(K)), ε_vol = sum(r .* λ.(K)) * sind(ψ), ΔPψ = sum(r .* λ.(K) .* K) * dt * sind(ψ),
    )
    return (; rheology, r, η, dt, εxy, expected)
end

@testset "Mixed-phase dilatant yielding, $(solver) 2D" for solver in ("DYREL", "APT")
    (; rheology, r, η, dt, εxy, expected) = mixed_phase_dilation((10.0, 2.5))
    ni = (6, 6)
    phase_ratios = PhaseRatios(backend_JP, 2, ni)
    @parallel (@idx ni) set_weak_fraction!(phase_ratios.center, device(fill(r[2], ni[1])))
    @parallel (@idx ni .+ 1) set_weak_fraction!(phase_ratios.vertex, device(fill(r[2], ni[1] + 1)))
    stokes = StokesArrays(backend, ni)
    stokes.viscosity.η .= η
    stokes.viscosity.ηv .= η
    stokes.ε.xy .= εxy
    if solver == "DYREL"
        JR2K.compute_stress_DYREL!(stokes, rheology, phase_ratios, 1.0, dt)
    else
        λ, λv = apt_stress_update!(stokes, rheology, phase_ratios, dt, nothing, 1.0)
        copyto!(stokes.λ, λ)
        copyto!(stokes.λv, λv)
    end
    ref = expected.λ
    λ, λv = Array(stokes.λ), Array(stokes.λv)
    @test all(≈(ref; rtol = 1.0e-8), λ)
    @test maximum(abs, λ .- λv[1]) ≤ 1.0e-12 * ref
    @test maximum(abs, λv .- λv[1]) ≤ 1.0e-12 * ref
    @test all(≈(expected.ε_vol; rtol = 1.0e-8), Array(stokes.ε_vol_pl))
    @test all(≈(expected.ΔPψ; rtol = 1.0e-8), Array(stokes.ΔPψ))
end

# A tensile-cap phase mixed with a Drucker–Prager phase of another cohesion, in tension:
# both solvers return the one trial per phase, the cap phase through its coupled return map.
function mixed_phase_cap()
    G, r = (1.0, 0.25), (0.5, 0.5)
    η, dt, εxy, P = 1.0, 1.0, 2.0, -0.3
    plastic = (
        DruckerPragerCap(; C = 0.6, ϕ = 30.0, η_vp = 0.1, Ψ = 5.0, pT = -0.4),
        DruckerPrager_regularised(; C = 0.9, ϕ = 30.0, η_vp = 0.1, Ψ = 0.0),
    )
    rheology = ntuple(2) do p
        el = ConstantElasticity(; G = G[p], Kb = (10.0, 2.5)[p])
        SetMaterialParams(; Phase = p, CompositeRheology = CompositeRheology((LinearViscous(; η), el, plastic[p])), Elasticity = el)
    end
    return (; rheology, r, η, dt, εxy, P)
end

@testset "Mixed cap and Drucker–Prager yielding, APT == DYREL, $(solver) 2D, relλ = $(relλ)" for solver in ("APT", "variational APT"), relλ in (1.0, 0.5)
    (; rheology, r, η, dt, εxy, P) = mixed_phase_cap()
    ni = (6, 6)
    phase_ratios = PhaseRatios(backend_JP, 2, ni)
    @parallel (@idx ni) set_weak_fraction!(phase_ratios.center, device(fill(r[2], ni[1])))
    @parallel (@idx ni .+ 1) set_weak_fraction!(phase_ratios.vertex, device(fill(r[2], ni[1] + 1)))
    results = map(("DYREL", solver)) do s
        stokes = StokesArrays(backend, ni)
        stokes.viscosity.η .= η
        stokes.viscosity.ηv .= η
        stokes.ε.xy .= εxy
        stokes.P .= P
        if s == "DYREL"
            JR2K.compute_stress_DYREL!(stokes, rheology, phase_ratios, 1.0, dt)
        else
            ϕ = s == "APT" ? nothing : RockRatio(backend, ni)
            isnothing(ϕ) || foreach(A -> A .= 1, (ϕ.center, ϕ.vertex, ϕ.Vx, ϕ.Vy))
            λ, λv = apt_stress_update!(stokes, rheology, phase_ratios, dt, ϕ, 1.0; relλ)
            copyto!(stokes.λ, λ)
            copyto!(stokes.λv, λv)
        end
        map(Array, (; stokes.λ, stokes.λv, τxy = stokes.τ.xy, stokes.τ.xy_c, ε_pl_xy = stokes.ε_pl.xy, stokes.ε_vol_pl, stokes.ΔPψ))
    end
    dyrel, apt = results
    @test all(>(0), dyrel.λ)
    for k in keys(dyrel)
        @test apt[k] ≈ dyrel[k] rtol = 1.0e-8
    end
end

# The converged plastic state of APT does not depend on the pseudo-time parameters: a visco-
# elasto-plastic shear band whose weak, low-cohesion inclusion yields, solved with two sets of
# (Re, CFL).
@testset "Pseudo-time independence, $(solver) 2D" for solver in ("APT", "APT strain increment", "variational APT")
    ni = nx, ny = 16, 16
    li = 1.0, 1.0
    igg = IGG(init_global_grid(nx, ny, 1; init_MPI = !JustRelax.MPI.Initialized(), quiet = true)...)
    try
        grid = Geometry(ni, li; origin = (0.0, 0.0))
        (; xci, xvi) = grid
        η0, G0, εbg = 1.0, 1.0, 1.0
        dt = η0 / G0 / 4.0
        rheology = ntuple(2) do phase
            el = ConstantElasticity(; G = phase == 1 ? G0 : G0 / 2, Kb = 4)
            pl = DruckerPrager_regularised(; C = (phase == 1 ? 0.3 : 0.15) / cosd(30), ϕ = 30, η_vp = 8.0e-3, Ψ = 0)
            SetMaterialParams(;
                Phase = phase, Density = ConstantDensity(; ρ = 0.0), Gravity = ConstantGravity(; g = 0.0),
                CompositeRheology = CompositeRheology((LinearViscous(; η = η0), el, pl)), Elasticity = el,
            )
        end
        inside(x, y) = (x - 0.5)^2 + (y - 0.5)^2 ≤ 0.1^2
        phase_ratios = PhaseRatios(backend_JP, 2, ni)
        @parallel (@idx ni) set_weak_fraction!(phase_ratios.center, device([Float64(inside(x, y)) for x in xci[1], y in xci[2]]))
        @parallel (@idx ni .+ 1) set_weak_fraction!(phase_ratios.vertex, device([Float64(inside(x, y)) for x in xvi[1], y in xvi[2]]))
        flow_bcs = VelocityBoundaryConditions(; free_slip = (left = true, right = true, top = true, bot = true))
        ϕ = RockRatio(backend, ni)
        update_rock_ratio!(ϕ, phase_ratios, 0)

        function solve_band(Re, CFL)
            stokes = StokesArrays(backend, ni)
            pt_stokes = PTStokesCoeffs(li, grid.di.center; ϵ_rel = 1.0e-8, ϵ_abs = 1.0e-14, Re, CFL)
            ρg = @zeros(ni...), @zeros(ni...)
            args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt)
            compute_viscosity!(stokes, phase_ratios, args, rheology, (-Inf, Inf))
            stokes.V.Vx .= device([x * εbg for x in xvi[1], _ in 1:(ny + 2)])
            stokes.V.Vy .= device([-y * εbg for _ in 1:(nx + 2), y in xvi[2]])
            flow_bcs!(stokes, flow_bcs)
            kwargs = (; verbose = false, iterMax = 2.0e5, nout = 200, viscosity_cutoff = (-Inf, Inf), strain_increment = solver == "APT strain increment")
            out = redirect_stdout(devnull) do
                if solver == "variational APT"
                    solve_VariationalStokes!(stokes, pt_stokes, grid, flow_bcs, ρg, phase_ratios, ϕ, rheology, args, dt, igg; kwargs)
                else
                    solve!(stokes, pt_stokes, grid, flow_bcs, ρg, phase_ratios, rheology, args, dt, igg; kwargs)
                end
            end
            @test out.iter < 2.0e5
            return map(Array, (; stokes.λ, stokes.λv, stokes.τ.xy))
        end
        a = solve_band(3π, 0.9 / √2.1)
        b = solve_band(1.5π, 0.6 / √2.1)
        @test maximum(a.λ) > 0 # the inclusion yields
        for k in keys(a)
            @test maximum(abs, a[k] .- b[k]) ≤ 1.0e-5 * maximum(abs, a[k])
        end
    finally
        finalize_global_grid(; finalize_MPI = false)
    end
end

# A rock column at rest under a flat free surface carries no deviatoric stress: a vertex next
# to the surface takes its normal stresses and pressure from the rock cells around it only.
@testset "Rock column under a free surface, variational DYREL 2D" begin
    ni = (4, 8)
    nx, ny = ni
    # surface at height h on unit cells; each control volume gets its fraction below it
    h = 5.25
    below(bot, top) = clamp((h - bot) / (top - bot), 0, 1)
    ϕ = RockRatio(backend, ni)
    ϕ.center .= device([below(j - 1, j) for i in 1:nx, j in 1:ny])
    ϕ.Vx .= device([below(j - 1, j) for i in 1:(nx + 1), j in 1:ny])
    ϕ.Vy .= device([below(j - 1.5, j - 0.5) for i in 1:nx, j in 1:(ny + 1)])
    ϕ.vertex .= device([below(j - 1.5, j - 0.5) for i in 1:(nx + 1), j in 1:(ny + 1)])
    el = ConstantElasticity(; G = 1.0, Kb = Inf)
    # one material, in both phase slots
    rheology = ntuple(
        p -> SetMaterialParams(;
            Phase = p, Density = ConstantDensity(; ρ = 1.0), Gravity = ConstantGravity(; g = 1.0),
            CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0), el, DruckerPrager_regularised(; C = 1.0e-3, ϕ = 30.0, η_vp = 0.0, Ψ = 0.0))),
            Elasticity = el,
        ),
        2,
    )
    phase_ratios = PhaseRatios(backend_JP, 2, ni)
    @parallel (@idx ni) set_weak_fraction!(phase_ratios.center, device(zeros(nx)))
    @parallel (@idx ni .+ 1) set_weak_fraction!(phase_ratios.vertex, device(zeros(nx + 1)))
    igg = IGG(init_global_grid(ni..., 1; init_MPI = !JustRelax.MPI.Initialized(), quiet = true)...)
    try
        grid = Geometry(ni, Float64.(ni))
        stokes = StokesArrays(backend, ni)
        dt = 1.0
        args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt)
        flow_bcs = VelocityBoundaryConditions(; free_slip = (left = true, right = true, top = true, bot = true))
        flow_bcs!(stokes, flow_bcs)
        dyrel = DYREL(backend, stokes, rheology, phase_ratios, ϕ, grid.di, dt; ϵ = 1.0e-10)
        out = solve_VariationalDYREL!(
            stokes, (@zeros(ni...), @zeros(ni...)), dyrel, flow_bcs, phase_ratios, ϕ, rheology, args, grid, dt, igg;
            air_phase = 0, verbose_PH = false, verbose_DR = false, iterMax = 50_000, total_iterMax = 100_000, nout = 50,
        )
        @test out.converged
        ϕh = JustRelax.RockRatio(map(Array, (ϕ.center, ϕ.vertex, ϕ.Vx, ϕ.Vy))..., zeros(1, 1), zeros(1, 1), zeros(1, 1), zeros(1, 1))
        τ = map(Array, (; stokes.τ.xx, stokes.τ.yy, stokes.τ.xy_c, stokes.τ.xx_v, stokes.τ.yy_v, stokes.τ.xy))
        τII_c = [JR2K.second_invariant(τ.xx[I], τ.yy[I], τ.xy_c[I]) for I in CartesianIndices(τ.xx) if JR2K.isvalid_c(ϕh, Tuple(I)...)]
        τII_v = [JR2K.second_invariant(τ.xx_v[I], τ.yy_v[I], τ.xy[I]) for I in CartesianIndices(τ.xy) if JR2K.isvalid_v(ϕh, Tuple(I)...)]
        # relative to the lithostatic pressure at the base
        @test maximum(τII_c) < 1.0e-6 * h
        @test maximum(τII_v) < 1.0e-6 * h
        @test iszero(Array(stokes.λ))
        @test iszero(Array(stokes.λv))
    finally
        finalize_global_grid(; finalize_MPI = false)
    end
end

module TrialStress3D

    @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
        using AMDGPU
    elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
        import CUDA
    end

    using Test
    using GeoParams
    using JustRelax, JustRelax.JustRelax3D
    using ParallelStencil

    const backend = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
        @init_parallel_stencil(AMDGPU, Float64, 3)
        JustRelax.AMDGPUBackend
    elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
        @init_parallel_stencil(CUDA, Float64, 3)
        JustRelax.CUDABackend
    else
        @init_parallel_stencil(Threads, Float64, 3)
        JustRelax.CPUBackend
    end

    using JustPIC
    const backend_JP = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
        AMDGPU.ROCBackend
    elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
        CUDA.CUDABackend
    else
        JustPIC.CPU
    end

    const JR3K = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
        Base.get_extension(JustRelax, :JustRelaxAMDGPUExt).JustRelax3D
    elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
        Base.get_extension(JustRelax, :JustRelaxCUDAExt).JustRelax3D
    else
        JustRelax.JustRelax3D
    end

    @parallel_indices (i, j, k) function set_weak_fraction!(phases, w)
        @index phases[1, i, j, k] = 1 - w[i]
        @index phases[2, i, j, k] = w[i]
        return nothing
    end

    device(A) = PTArray(backend)(A)

    @parallel_indices (I...) function set_fraction!(phases, w)
        @index phases[1, I...] = 1 - w[I...]
        @index phases[2, I...] = w[I...]
        return nothing
    end

    # One APT stress update, iterated at fixed strain rate until the stored stresses change by
    # less than `tol` relative (`tol = 0` runs all `iters`); the variational kernel when `ϕ` is a
    # `RockRatio`. Stores λ, λv and the pressure correction `ΔPψ` in `stokes`.
    function apt_stress_update!(stokes, rheology, phase_ratios, dt, ϕ, θ_dτ; relλ = 1.0, iters = 10_000, tol = 1.0e-12)
        ni = size(stokes.P)
        τ_trial = JR3K.trial_buffers(stokes)
        JR3K.compute_trial_stress!(τ_trial, stokes, inv.(stokes.viscosity.η), rheology, phase_ratios, dt, ϕ, 0)
        λv = (stokes.λv_yz, stokes.λv_xz, stokes.λv_xy)
        Pc = @zeros(ni...)
        (; τ) = stokes
        stored = (@tensor_center(τ)..., τ.yz, τ.xz, τ.xy)
        change = Inf
        for _ in 1:iters
            old = map(Array, stored)
            foreach(JR3K.STRESS_PASSES_3D) do pass
                args = (
                    pass, @strain(stokes), @plastic_strain(stokes), stokes.EII_pl, stokes.ε_vol_pl,
                    @tensor_center(τ), (τ.yz, τ.xz, τ.xy), τ_trial, stokes.P, Pc, nothing,
                    stokes.viscosity.η, stokes.λ, λv, τ.II, stokes.viscosity.η_vep, relλ, dt, θ_dτ,
                    rheology, phase_ratios.center, phase_ratios.xy, phase_ratios.yz, phase_ratios.xz,
                )
                if isnothing(ϕ)
                    @parallel (@idx ni .+ 1) JR3K.update_stresses_center_vertex_ps!(args...)
                else
                    @parallel (@idx ni .+ 1) JR3K.update_stresses_center_vertex!(args..., ϕ, 0)
                end
            end
            change = maximum(zip(old, stored)) do (a, b)
                b = Array(b)
                maximum(abs, a .- b) / max(maximum(abs, b), floatmin())
            end
            change < tol && break
        end
        iszero(tol) || @test change < tol
        stokes.ΔPψ .= Pc .- stokes.P
        return nothing
    end

    # Centers own xx, yy, zz; the edges own yz, xz, xy. An edge takes the normal components from
    # the cells around it and the other shear components from the four nearest edges of each.
    @testset "Trial stress across a viscosity contrast, $(solver) 3D" for solver in ("DYREL", "APT θ_dτ = 0", "APT θ_dτ = 4")
        yr = 3600 * 24 * 365.25
        ηs, Gs, ηw, Gw = 1.0e23, 30.0e9, 1.0e17, 1.0e9
        ε0 = 1.0e-13
        C = 0.5e6
        ni = (8, 4, 5)
        nx, ny, nz = ni
        # cells i < K are stiff, cells i ≥ K weak; the edges on the vertex plane K are half and half
        K = 5
        wc = [i < K ? 0.0 : 1.0 for i in 1:nx]
        wv = [i < K ? 0.0 : i == K ? 0.5 : 1.0 for i in 1:(nx + 1)]
        harm(a, b) = 2 / (1 / a + 1 / b)
        ηc = [w == 1 ? ηw : ηs for w in wc]
        # viscosity of the edges on the vertex plane i: harmonic mean of the cells on either side
        ηe(i) = harm(ηc[clamp(i - 1, 1, nx)], ηc[clamp(i, 1, nx)])
        rheology = ntuple(2) do p
            el = ConstantElasticity(; G = p == 1 ? Gs : Gw, Kb = 1.0e11)
            SetMaterialParams(;
                Phase = p,
                CompositeRheology = CompositeRheology((LinearViscous(; η = p == 1 ? ηs : ηw), el, DruckerPrager_regularised(; C, ϕ = 0.0, η_vp = 0.0, Ψ = 0.0))),
                Elasticity = el,
            )
        end
        phase_ratios = PhaseRatios(backend_JP, 2, ni)
        for (A, w) in ((phase_ratios.center, wc), (phase_ratios.yz, wc), (phase_ratios.vertex, wv), (phase_ratios.xz, wv), (phase_ratios.xy, wv))
            @parallel (@idx size(A)) set_weak_fraction!(A, device(w))
        end

        # strain rate at the weak owners only, zero old stress
        trial(ε, η, w, dt) = 2 * η / (1 + η / (((1 - w) * Gs + w * Gw) * dt)) * ε
        Tc(c, i, dt) = trial(wc[i] * (c == 1 ? ε0 : c == 2 ? -ε0 : 0.0), ηc[i], wc[i], dt)
        Tyz(i, dt) = trial(wc[i] > 0 ? ε0 : 0.0, ηc[i], wc[i], dt)
        Tv(i, dt) = trial(wv[i] > 0 ? ε0 : 0.0, ηe(i), wv[i], dt)

        function stress_update(dt, ϕ)
            stokes = StokesArrays(backend, ni)
            stokes.viscosity.η .= device([ηc[i] for i in 1:nx, j in 1:ny, k in 1:nz])
            stokes.ε.xx .= device([wc[i] * ε0 for i in 1:nx, j in 1:ny, k in 1:nz])
            stokes.ε.yy .= device([-wc[i] * ε0 for i in 1:nx, j in 1:ny, k in 1:nz])
            stokes.ε.yz .= device([wc[i] > 0 ? ε0 : 0.0 for i in 1:nx, j in 1:(ny + 1), k in 1:(nz + 1)])
            stokes.ε.xz .= device([wv[i] > 0 ? ε0 : 0.0 for i in 1:(nx + 1), j in 1:ny, k in 1:(nz + 1)])
            stokes.ε.xy .= device([wv[i] > 0 ? ε0 : 0.0 for i in 1:(nx + 1), j in 1:(ny + 1), k in 1:nz])
            if solver == "DYREL"
                JR3K.compute_stress_DYREL!(stokes, rheology, phase_ratios, 1.0, dt; ϕ)
            else
                apt_stress_update!(stokes, rheology, phase_ratios, dt, ϕ, solver == "APT θ_dτ = 0" ? 0.0 : 4.0)
            end
            return stokes
        end

        # without a mask, and with the top layer of cells masked
        function rock_ratio(masked)
            valid = (_...) -> true
            masked || return nothing, valid, valid, valid, valid, valid
            ϕ = RockRatio(backend, ni)
            fields = map(f -> ones(size(getfield(ϕ, f))), fieldnames(typeof(ϕ)))
            center, vertex, Vx, Vy, Vz, yz, xz, xy = fields
            foreach(A -> A[:, :, nz] .= 0, (center, Vx, Vy, xy))
            foreach(A -> A[:, :, nz + 1] .= 0, (vertex, Vz, yz, xz))
            foreach((f, A) -> getfield(ϕ, f) .= device(A), fieldnames(typeof(ϕ)), fields)
            ϕh = JustRelax.RockRatio(fields...)
            return ϕ, (I...) -> JR3K.isvalid_c(ϕh, I...), (I...) -> JR3K.isvalid_yz(ϕh, I...),
                (I...) -> JR3K.isvalid_xz(ϕh, I...), (I...) -> JR3K.isvalid_xy(ϕh, I...)
        end

        @testset "masked = $masked" for masked in (false, true)
            ϕ, valid_c, valid_yz, valid_xz, valid_xy = rock_ratio(masked)
            τII_near = map((35, 140)) do dt_yr
                dt = dt_yr * yr
                stokes = stress_update(dt, ϕ)
                τ = map(Array, (; stokes.τ.xx, stokes.τ.yy, stokes.τ.zz, stokes.τ.yz_c, stokes.τ.xz_c, stokes.τ.xy_c, stokes.τ.yz, stokes.τ.xz, stokes.τ.xy, stokes.τ.II))
                # masked owners carry zero trial stress
                Tyzm(i, j, k) = valid_yz(i, j, k) ? Tyz(i, dt) : 0.0
                Txzm(i, j, k) = valid_xz(i, j, k) ? Tv(i, dt) : 0.0
                Txym(i, j, k) = valid_xy(i, j, k) ? Tv(i, dt) : 0.0
                scale = maximum(abs, (Tc(1, nx, dt), Tv(nx + 1, dt)))
                same(a, b) = isapprox(a, b; rtol = 1.0e-10, atol = 1.0e-10 * scale)

                # centers: each shear component is the mean of the trial stresses of its four edges
                for k in 1:nz, j in 1:ny, i in 1:nx
                    valid_c(i, j, k) || continue
                    @test same(τ.xx[i, j, k], Tc(1, i, dt))
                    @test same(τ.yy[i, j, k], Tc(2, i, dt))
                    @test same(τ.zz[i, j, k], 0.0)
                    @test same(τ.yz_c[i, j, k], (Tyzm(i, j, k) + Tyzm(i, j + 1, k) + Tyzm(i, j, k + 1) + Tyzm(i, j + 1, k + 1)) / 4)
                    @test same(τ.xz_c[i, j, k], (Txzm(i, j, k) + Txzm(i + 1, j, k) + Txzm(i, j, k + 1) + Txzm(i + 1, j, k + 1)) / 4)
                    @test same(τ.xy_c[i, j, k], (Txym(i, j, k) + Txym(i + 1, j, k) + Txym(i, j + 1, k) + Txym(i + 1, j + 1, k)) / 4)
                end
                # edges: the owned component is the trial stress; the others enter only the return
                # mapping, which does not yield (λv == 0 below)
                for I in CartesianIndices(τ.yz)
                    valid_yz(Tuple(I)...) && @test same(τ.yz[I], Tyz(I[1], dt))
                end
                for I in CartesianIndices(τ.xz)
                    valid_xz(Tuple(I)...) && @test same(τ.xz[I], Tv(I[1], dt))
                end
                for I in CartesianIndices(τ.xy)
                    valid_xy(Tuple(I)...) && @test same(τ.xy[I], Tv(I[1], dt))
                end
                @test iszero(Array(stokes.λ))
                # a stiff yz edge next to weak xz and xy edges included
                @test iszero(Array(stokes.λv_yz))
                @test iszero(Array(stokes.λv_xz))
                @test iszero(Array(stokes.λv_xy))
                # largest invariant at the stiff cells next to the contrast
                maximum(τ.II[K - 1, :, 1:(nz - 1)])
            end
            # elastic loading of a stiff cell by weak neighbors would grow with dt
            @test abs(τII_near[2] / τII_near[1] - 1) < 0.2
        end
    end

    @testset "Uniform yielding in simple shear, $(solver) 3D" for solver in ("DYREL", "APT", "variational APT")
        ni = (5, 4, 4)
        el = ConstantElasticity(; G = 1.0, Kb = 10.0)
        # one material, in both phase slots
        rheology = ntuple(
            p -> SetMaterialParams(;
                Phase = p,
                CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0), el, DruckerPrager_regularised(; C = 0.8, ϕ = 0.0, η_vp = 0.0, Ψ = 0.0))),
                Elasticity = el,
            ),
            2,
        )
        phase_ratios = PhaseRatios(backend_JP, 2, ni)
        for A in (phase_ratios.center, phase_ratios.vertex, phase_ratios.yz, phase_ratios.xz, phase_ratios.xy)
            @parallel (@idx size(A)) set_weak_fraction!(A, device(zeros(size(A, 1))))
        end
        stokes = StokesArrays(backend, ni)
        stokes.viscosity.η .= 1.0
        # trial τII = 2 η_ve √(ε̇xy² + ε̇yz²) ≈ 1.12, 40 % above the yield stress; every edge takes
        # the component it does not own from the edges of the other family
        stokes.ε.xy .= 1.0
        stokes.ε.yz .= 0.5
        if solver == "DYREL"
            JR3K.compute_stress_DYREL!(stokes, rheology, phase_ratios, 1.0, 1.0)
        else
            ϕ = solver == "APT" ? nothing : RockRatio(backend, ni)
            isnothing(ϕ) || foreach(f -> getfield(ϕ, f) .= 1, fieldnames(typeof(ϕ)))
            apt_stress_update!(stokes, rheology, phase_ratios, 1.0, ϕ, 1.0; relλ = 0.5, iters = 80, tol = 0.0)
        end
        λ = Array(stokes.λ)
        λ0 = λ[1]
        @test λ0 > 0
        for A in (λ, Array(stokes.λv_yz), Array(stokes.λv_xz), Array(stokes.λv_xy))
            @test maximum(abs, A .- λ0) ≤ 1.0e-8 * λ0
        end
    end

    # `mixed_phase_yielding` in 3D: the xy edges own ε̇xy; centers and the yz and
    # xz edges read it.
    function mixed_phase_stokes(r, η, εxy)
        ni = (5, 4, 4)
        phase_ratios = PhaseRatios(backend_JP, 2, ni)
        for A in (phase_ratios.center, phase_ratios.vertex, phase_ratios.yz, phase_ratios.xz, phase_ratios.xy)
            @parallel (@idx size(A)) set_weak_fraction!(A, device(fill(r[2], size(A, 1))))
        end
        stokes = StokesArrays(backend, ni)
        stokes.viscosity.η .= η
        stokes.ε.xy .= εxy
        return stokes, phase_ratios
    end

    @testset "Mixed-phase yielding, $(solver) 3D, η_vp = $(η_vp), C = $(C), relλ = $(relλ)" for (solver, relλ) in parentmodule(@__MODULE__).MIXED_SOLVERS, η_vp in (0.0, 0.5), C in parentmodule(@__MODULE__).MIXED_COHESIONS
        (; rheology, r, η, dt, εxy, expected) = parentmodule(@__MODULE__).mixed_phase_yielding(η_vp; C)
        stokes, phase_ratios = mixed_phase_stokes(r, η, εxy)
        ni = size(stokes.P)
        if solver == "DYREL"
            JR3K.compute_stress_DYREL!(stokes, rheology, phase_ratios, 1.0, dt)
        else
            ϕ = solver == "APT" ? nothing : RockRatio(backend, ni)
            isnothing(ϕ) || foreach(f -> getfield(ϕ, f) .= 1, fieldnames(typeof(ϕ)))
            apt_stress_update!(stokes, rheology, phase_ratios, dt, ϕ, 1.0; relλ)
        end
        ref = expected
        @test all(≈(ref.τ; rtol = 1.0e-8), Array(stokes.τ.xy))
        @test all(≈(ref.τ; rtol = 1.0e-8), Array(stokes.τ.xy_c))
        @test all(≈(ref.λ / 2; rtol = 1.0e-8), Array(stokes.ε_pl.xy))
        for λ in (stokes.λ, stokes.λv_yz, stokes.λv_xz, stokes.λv_xy)
            @test all(≈(ref.λ; rtol = 1.0e-8), Array(λ))
        end
        if solver == "DYREL"
            λ0 = Array(stokes.λ)[1]
            for λ in (stokes.λ, stokes.λv_yz, stokes.λv_xz, stokes.λv_xy)
                @test maximum(abs, Array(λ) .- λ0) ≤ 1.0e-14 * λ0
            end
        end
    end

    @testset "Mixed-phase dilatant yielding, $(solver) 3D" for solver in ("DYREL", "APT")
        (; rheology, r, η, dt, εxy, expected) = parentmodule(@__MODULE__).mixed_phase_dilation((10.0, 2.5))
        stokes, phase_ratios = mixed_phase_stokes(r, η, εxy)
        if solver == "DYREL"
            JR3K.compute_stress_DYREL!(stokes, rheology, phase_ratios, 1.0, dt)
        else
            apt_stress_update!(stokes, rheology, phase_ratios, dt, nothing, 1.0)
        end
        ref = expected.λ
        λ0 = Array(stokes.λ)[1]
        @test λ0 ≈ ref rtol = 1.0e-8
        for λ in (stokes.λ, stokes.λv_yz, stokes.λv_xz, stokes.λv_xy)
            @test maximum(abs, Array(λ) .- λ0) ≤ 1.0e-12 * λ0
        end
        @test all(≈(expected.ε_vol; rtol = 1.0e-8), Array(stokes.ε_vol_pl))
        @test all(≈(expected.ΔPψ; rtol = 1.0e-8), Array(stokes.ΔPψ))
    end

    @testset "Mixed cap and Drucker–Prager yielding, APT == DYREL, 3D, relλ = $(relλ)" for relλ in (1.0, 0.5)
        (; rheology, r, η, dt, εxy, P) = parentmodule(@__MODULE__).mixed_phase_cap()
        dyrel, apt = map(("DYREL", "APT")) do s
            stokes, phase_ratios = mixed_phase_stokes(r, η, εxy)
            stokes.P .= P
            if s == "DYREL"
                JR3K.compute_stress_DYREL!(stokes, rheology, phase_ratios, 1.0, dt)
            else
                apt_stress_update!(stokes, rheology, phase_ratios, dt, nothing, 1.0; relλ)
            end
            map(Array, (; stokes.λ, stokes.λv_yz, stokes.λv_xz, stokes.λv_xy, τxy = stokes.τ.xy, stokes.τ.xy_c, ε_pl_xy = stokes.ε_pl.xy, stokes.ε_vol_pl, stokes.ΔPψ))
        end
        @test all(>(0), dyrel.λ)
        for k in keys(dyrel)
            @test apt[k] ≈ dyrel[k] rtol = 1.0e-8
        end
    end

    # The converged plastic state of APT does not depend on the pseudo-time parameters: a visco-
    # elasto-plastic shear band whose weak, low-cohesion inclusion yields, solved with two sets of
    # (Re, CFL).
    @testset "Pseudo-time independence, $(solver) 3D" for solver in ("APT", "variational APT")
        ni = nx, ny, nz = 8, 8, 8
        li = 1.0, 1.0, 1.0
        igg = IGG(init_global_grid(nx, ny, nz; init_MPI = !JustRelax.MPI.Initialized(), quiet = true)...)
        try
            grid = Geometry(ni, li; origin = (0.0, 0.0, 0.0))
            (; xci, xvi) = grid
            η0, G0, εbg = 1.0, 1.0, 1.0
            dt = η0 / G0 / 4.0
            rheology = ntuple(2) do phase
                el = ConstantElasticity(; G = phase == 1 ? G0 : G0 / 2, Kb = 4)
                pl = DruckerPrager_regularised(; C = (phase == 1 ? 0.3 : 0.15) / cosd(30), ϕ = 30, η_vp = 8.0e-3, Ψ = 0)
                SetMaterialParams(;
                    Phase = phase, Density = ConstantDensity(; ρ = 0.0), Gravity = ConstantGravity(; g = 0.0),
                    CompositeRheology = CompositeRheology((LinearViscous(; η = η0), el, pl)), Elasticity = el,
                )
            end
            inside(x, y, z) = Float64((x - 0.5)^2 + (y - 0.5)^2 + (z - 0.5)^2 ≤ 0.2^2)
            phase_ratios = PhaseRatios(backend_JP, 2, ni)
            for (A, xs) in (
                    (phase_ratios.center, xci), (phase_ratios.vertex, xvi), (phase_ratios.yz, (xci[1], xvi[2], xvi[3])),
                    (phase_ratios.xz, (xvi[1], xci[2], xvi[3])), (phase_ratios.xy, (xvi[1], xvi[2], xci[3])),
                )
                @parallel (@idx size(A)) set_fraction!(A, device([inside(x, y, z) for x in xs[1], y in xs[2], z in xs[3]]))
            end
            free_slip = (left = true, right = true, front = true, back = true, top = true, bot = true)
            flow_bcs = VelocityBoundaryConditions(; free_slip, no_slip = map(!, free_slip))
            ϕ = RockRatio(backend, ni)
            update_rock_ratio!(ϕ, phase_ratios, 0)

            function solve_band(Re, CFL)
                stokes = StokesArrays(backend, ni)
                pt_stokes = PTStokesCoeffs(li, grid.di.center; ϵ_rel = 1.0e-8, ϵ_abs = 1.0e-14, Re, CFL)
                ρg = ntuple(_ -> @zeros(ni...), 3)
                args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt)
                compute_viscosity!(stokes, phase_ratios, args, rheology, (-Inf, Inf))
                stokes.V.Vx .= device([x * εbg for x in xvi[1], _ in 1:(ny + 2), _ in 1:(nz + 2)])
                stokes.V.Vz .= device([-z * εbg for _ in 1:(nx + 2), _ in 1:(ny + 2), z in xvi[3]])
                flow_bcs!(stokes, flow_bcs)
                kwargs = (; verbose = false, iterMax = 2.0e5, nout = 200, viscosity_cutoff = (-Inf, Inf))
                out = redirect_stdout(devnull) do
                    if solver == "variational APT"
                        solve_VariationalStokes!(stokes, pt_stokes, grid, flow_bcs, ρg, phase_ratios, ϕ, rheology, args, dt, igg; kwargs)
                    else
                        solve!(stokes, pt_stokes, grid, flow_bcs, ρg, phase_ratios, rheology, args, dt, igg; kwargs)
                    end
                end
                @test out.iter < 2.0e5
                return map(Array, (; stokes.λ, stokes.λv_yz, stokes.λv_xz, stokes.λv_xy, stokes.τ.yz, stokes.τ.xz, stokes.τ.xy))
            end
            a = solve_band(3π, 0.9 / √3.1)
            b = solve_band(1.5π, 0.6 / √3.1)
            @test maximum(a.λ) > 0 # the inclusion yields
            for k in keys(a)
                @test maximum(abs, a[k] .- b[k]) ≤ 1.0e-5 * maximum(abs, a[k])
            end
        finally
            finalize_global_grid(; finalize_MPI = false)
        end
    end

    # A rock column at rest under a flat free surface carries no deviatoric stress: an edge next to
    # the surface takes its normal stresses and pressure from the rock cells around it only.
    @testset "Rock column under a free surface, variational DYREL 3D" begin
        ni = (4, 4, 8)
        nx, ny, nz = ni
        h = 5.25
        below(bot, top) = clamp((h - bot) / (top - bot), 0, 1)
        # fraction below the surface of a control volume centered (`c`) or on a vertex (`v`) in z
        frac_c = [below(k - 1, k) for k in 1:nz]
        frac_v = [below(k - 1.5, k - 0.5) for k in 1:(nz + 1)]
        ϕ = RockRatio(backend, ni)
        for (f, fr) in ((:center, frac_c), (:Vx, frac_c), (:Vy, frac_c), (:xy, frac_c), (:vertex, frac_v), (:Vz, frac_v), (:yz, frac_v), (:xz, frac_v))
            A = getfield(ϕ, f)
            A .= device([fr[k] for _ in 1:size(A, 1), _ in 1:size(A, 2), k in 1:size(A, 3)])
        end
        el = ConstantElasticity(; G = 1.0, Kb = Inf)
        # one material, in both phase slots
        rheology = ntuple(
            p -> SetMaterialParams(;
                Phase = p, Density = ConstantDensity(; ρ = 1.0), Gravity = ConstantGravity(; g = 1.0),
                CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0), el, DruckerPrager_regularised(; C = 1.0e-3, ϕ = 30.0, η_vp = 0.0, Ψ = 0.0))),
                Elasticity = el,
            ),
            2,
        )
        phase_ratios = PhaseRatios(backend_JP, 2, ni)
        for A in (phase_ratios.center, phase_ratios.vertex, phase_ratios.yz, phase_ratios.xz, phase_ratios.xy)
            @parallel (@idx size(A)) set_weak_fraction!(A, device(zeros(size(A, 1))))
        end
        igg = IGG(init_global_grid(ni...; init_MPI = !JustRelax.MPI.Initialized(), quiet = true)...)
        try
            grid = Geometry(ni, Float64.(ni))
            stokes = StokesArrays(backend, ni)
            dt = 1.0
            args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt)
            free_slip = (left = true, right = true, front = true, back = true, top = true, bot = true)
            flow_bcs = VelocityBoundaryConditions(; free_slip, no_slip = map(!, free_slip))
            flow_bcs!(stokes, flow_bcs)
            dyrel = DYREL(backend, stokes, rheology, phase_ratios, ϕ, grid.di, dt; ϵ = 1.0e-10)
            out = solve_VariationalDYREL!(
                stokes, ntuple(_ -> @zeros(ni...), 3), dyrel, flow_bcs, phase_ratios, ϕ, rheology, args, grid, dt, igg;
                air_phase = 0, verbose_PH = false, verbose_DR = false, iterMax = 50_000, total_iterMax = 100_000, nout = 50,
            )
            @test out.converged
            ϕh = JustRelax.RockRatio(map(f -> Array(getfield(ϕ, f)), fieldnames(typeof(ϕ)))...)
            τII = Array(stokes.τ.II)
            @test maximum(I -> JR3K.isvalid_c(ϕh, Tuple(I)...) ? τII[I] : 0.0, CartesianIndices(τII)) < 1.0e-6 * h
            for (A, valid) in ((stokes.τ.yz, JR3K.isvalid_yz), (stokes.τ.xz, JR3K.isvalid_xz), (stokes.τ.xy, JR3K.isvalid_xy))
                Ah = Array(A)
                @test maximum(I -> valid(ϕh, Tuple(I)...) ? abs(Ah[I]) : 0.0, CartesianIndices(Ah)) < 1.0e-6 * h
            end
            @test iszero(Array(stokes.λ))
            @test all(A -> iszero(Array(A)), (stokes.λv_yz, stokes.λv_xz, stokes.λv_xy))
        finally
            finalize_global_grid(; finalize_MPI = false)
        end
    end

end # module TrialStress3D
