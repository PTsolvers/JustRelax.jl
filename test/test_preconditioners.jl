push!(LOAD_PATH, "..")
@static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    using AMDGPU
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    import CUDA
end

using Test, Suppressor
using GeoParams
using JustRelax, JustRelax.JustRelax2D
using ParallelStencil
using Random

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
import JustPIC.GridGeometryUtils as GGU
const backend_JP = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    AMDGPU.ROCBackend
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    CUDA.CUDABackend
else
    JustPIC.CPU
end

# module that compiles the kernels for the selected backend
const JR2D = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    Base.get_extension(JustRelax, :JustRelaxAMDGPUExt).JustRelax2D
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    Base.get_extension(JustRelax, :JustRelaxCUDAExt).JustRelax2D
else
    JustRelax.JustRelax2D
end

const device = PTArray(backend)
const all_sides = (left = true, right = true, top = true, bot = true)
const no_side = (left = false, right = false, top = false, bot = false)
include("helpers_free_surface.jl")
include("helpers_preconditioners.jl")

# phase 2 inside `circle`, phase 1 elsewhere
function init_phases!(phase_ratios, xci, xvi, circle)
    ni = size(phase_ratios.center)
    @parallel_indices (i, j) function init_phases!(phases, xc, yc, circle)
        inside = GGU.inside(GGU.Point(xc[i], yc[j]), circle)
        @index phases[1, i, j] = inside ? 0.0 : 1.0
        @index phases[2, i, j] = inside ? 1.0 : 0.0
        return nothing
    end
    @parallel (@idx ni) init_phases!(phase_ratios.center, xci..., circle)
    @parallel (@idx ni .+ 1) init_phases!(phase_ratios.vertex, xvi..., circle)
    return nothing
end

phase(i, η, el...; ρ = ConstantDensity(; ρ = 0.0), g = 0.0) = SetMaterialParams(;
    Phase = i, Density = ρ, Gravity = ConstantGravity(; g),
    CompositeRheology = CompositeRheology((η, el...)),
)

# ------------------------------------------------------------------------------------ #
# Preconditioner of a single operator with random viscosity
# ------------------------------------------------------------------------------------ #
stretched(n) = (x = cumsum([0; 1 .+ 3 .* rand(n)]); x ./ x[end])

# State the solver hands to the hooks, for random cell and vertex viscosities in [1, contrast]. With
# `surface`, a curved free surface cuts the cells and air lies above it.
function operator_context(n, preconditioner; flow_bcs, contrast = 1.0e4, stretch = false, global_penalty = true, surface = false)
    ni = (n, n)
    dt = 1.0
    xv, yv = stretch ? (stretched(n), stretched(n)) : (refined_vertices(n, 1), refined_vertices(n, 1))
    grid = stretch ? Geometry(device, xv, yv; distributed = false) : Geometry(ni, (1.0, 1.0))
    stokes = StokesArrays(backend, ni)
    if surface
        ϕ, phase_ratios = surface_rock_ratio(ni, xv, yv, 0.75), surface_phases(grid, ni, 0.75)
        rheology = surface_rheology(LinearViscous(; η = 1.0), LinearViscous(; η = 1.0))
    else
        ϕ, phase_ratios = nothing, PhaseRatios(backend_JP, 2, ni)
        init_phases!(phase_ratios, grid.xci, grid.xvi, GGU.Circle((0.5, 0.5), 0.2))
        rheology = ntuple(i -> phase(i, LinearViscous(; η = 1.0), ConstantElasticity(; G = (10.0, 1.0e3)[i], Kb = Inf)), Val(2))
    end
    stokes.viscosity.η .= device(contrast .^ rand(n, n))
    stokes.viscosity.ηv .= device(contrast .^ rand(n + 1, n + 1))
    fractions = surface ? (ϕ,) : ()
    dyrel = DYREL(backend, stokes, rheology, phase_ratios, fractions..., grid.di, dt; preconditioner, global_penalty)
    dirichlet = JustRelax.velocity_dirichlet(flow_bcs)
    residuals = (stokes.R.Rx, stokes.R.Ry)
    weightR = map(JR2D.owned_cells, residuals)
    ctx = (;
        stokes, momentum_pressure = stokes.P, ϕ, air_phase = surface ? AIR : 0,
        viscosities = (stokes.viscosity.η, stokes.viscosity.ηv),
        dyrel, fields = JR2D.dyrel_fields(dyrel, Val(2)), residuals, θc = dyrel.P_num,
        ρg = (@zeros(ni...), @zeros(ni...)), flow_bcs, grid, rheology, phase_ratios, dt, dirichlet,
        free_surface = false, linear_viscosity = false,
        η_bound = (copy(stokes.viscosity.η), copy(stokes.viscosity.ηv)),
        weightR, nR = map(sum, weightR), trim = (A, d) -> A, lx = 1.0, nout = 10, dim = Val(2), timer = nothing,
        nblocks = JR2D.thread_blocks(ni)[1], nthreads = JR2D.thread_blocks(ni)[2],
    )
    return ctx
end

# velocity-shaped random vectors, zero on the outermost entries
function random_velocity(n)
    return map(((n + 1, n + 2), (n + 2, n + 1))) do s
        A = zeros(s)
        A[2:(end - 1), 2:(end - 1)] .= rand(s[1] - 2, s[2] - 2) .- 0.5
        device(A)
    end
end

# control volumes of the velocity nodes, shaped like the velocity, and zero in eliminated rows
function control_volumes(grid, n, ϕ)
    width(w, m) = w isa Number ? fill(w, m) : Array(w)[1:m]
    (; center, vertex) = grid.di
    Sx, Sy = zeros(n + 1, n + 2), zeros(n + 2, n + 1)
    Sx[2:(end - 1), 2:(end - 1)] .= width(center[1], n - 1) .* width(vertex[2], n)'
    Sy[2:(end - 1), 2:(end - 1)] .= width(vertex[1], n) .* width(center[2], n - 1)'
    if !isnothing(ϕ)
        Sx[2:(end - 1), 2:(end - 1)] .*= Array(ϕ.Vx)[2:(end - 1), :] .> 0
        Sy[2:(end - 1), 2:(end - 1)] .*= Array(ϕ.Vy)[:, 2:(end - 1)] .> 0
    end
    return device(Sx), device(Sy)
end

volume_dot(S, a, b) = sum(map((s, x, y) -> sum(Array(s) .* Array(x) .* Array(y)), S, a, b))

mask(s...) = (m = zeros(s...); m[5:7, 5:8] .= 1; device(m))

function test_operators()
    n = 12
    free_slip = VelocityBoundaryConditions(; free_slip = all_sides)
    no_slip = VelocityBoundaryConditions(; free_slip = no_side, no_slip = all_sides)
    prescribed = VelocityBoundaryConditions(;
        free_slip = all_sides,
        dirichlet = (; Vx = (; constant = 0.0, mask = mask(n + 1, n + 2)), Vy = (; constant = 0.0, mask = mask(n + 2, n + 1))),
    )
    @testset "$name, stretched = $stretch, global_penalty = $global_penalty, surface = $surface" for (name, flow_bcs) in
            (("free slip", free_slip), ("no slip", no_slip), ("prescribed", prescribed)),
            stretch in (false, true), global_penalty in (false, true), surface in (false, true)

        ctx = operator_context(n, FSAI(); flow_bcs, stretch, global_penalty, surface)
        state = ctx.dyrel.preconditioner
        @test JR2D.build!(state, ctx) == 4
        S = control_volumes(ctx.grid, n, ctx.ϕ)
        for _ in 1:3
            x, y = random_velocity(n), random_velocity(n)
            Mx, My = map(zero, x), map(zero, y)
            apply!(Mx, state, x, ctx.grid.di)
            apply!(My, state, y, ctx.grid.di)
            # eliminated rows stay eliminated
            @test all(map((s, z) -> all(iszero, Array(z)[iszero.(Array(s))]), S, Mx))
            xMy = volume_dot(S, x, My)
            # the terms of the sum cancel, so round-off is measured against the size of the vectors
            size_xy = sqrt(volume_dot(S, x, Mx) * volume_dot(S, y, My))
            @test volume_dot(S, x, Mx) > 0
            @test abs(xMy - volume_dot(S, Mx, y)) ≤ 1.0e-12 * size_xy
        end
        λ = lanczos_λmax(frozen_operator(ctx), state, random_velocity(n), S, ctx.grid.di; steps = 40)
        # the upper bound is proven in verification/JustRelax/FSAIBound.lean; the lower one holds
        # because rows away from the walls and cut cells give G S A Gᵀ a unit diagonal
        @test 1 ≤ λ ≤ 4
    end
    return nothing
end

# ------------------------------------------------------------------------------------ #
# Full solves, with the setups of test_SolBenchmarks_DYREL.jl and test_shearband2D_DYREL.jl
# ------------------------------------------------------------------------------------ #
@inline passthrough_εII(::CustomRheology, TauII; η_target = 1.0, kwargs...) = TauII / η_target * 0.5
@inline passthrough_τII(::CustomRheology, EpsII; η_target = 1.0, kwargs...) = 2.0 * η_target * EpsII
struct PassthroughDensity <: AbstractDensity{Float64} end
@inline GeoParams.compute_density(::PassthroughDensity, args) = args.ρ_target

function solve_steps(igg, grid, rheology, phase_ratios, args, V0, dt; steps = 1, ϵ, preconditioner, kwargs, dyrel_kwargs = (;))
    ni = size(phase_ratios.center)
    stokes = StokesArrays(backend, ni)
    ρg = @zeros(ni...), @zeros(ni...)
    flow_bcs = VelocityBoundaryConditions(; free_slip = all_sides)
    stokes.V.Vx .= device(V0[1])
    stokes.V.Vy .= device(V0[2])
    args = (; args..., T = @zeros(ni .+ 2...), P = stokes.P, dt)
    compute_ρg!(ρg[2], phase_ratios, rheology, args)
    compute_viscosity!(stokes, phase_ratios, args, rheology, (-Inf, Inf))
    flow_bcs!(stokes, flow_bcs)
    dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, dt; ϵ, preconditioner, dyrel_kwargs...)
    iter, converged = 0, true
    for _ in 1:steps
        out = solve_DYREL!(
            stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, dt, igg;
            verbose_PH = false, verbose_DR = false, linear_viscosity = true, kwargs...,
        )
        iter += out.iter
        converged &= out.converged
    end
    return stokes, iter, converged
end

function solcx(igg, n; preconditioner)
    ni = (n, n)
    grid = Geometry(ni, (1.0, 1.0); origin = (0.0, 0.0))
    xc, yc = map(Array, map(collect, grid.xci))
    creep = CustomRheology(passthrough_εII, passthrough_τII, NamedTuple())
    rheology = (phase(1, creep; ρ = PassthroughDensity(), g = 1.0),)
    phase_ratios = PhaseRatios(backend_JP, 1, ni)
    @parallel_indices (i, j) function one_phase!(p)
        @index p[1, i, j] = 1.0
        return nothing
    end
    @parallel (@idx ni) one_phase!(phase_ratios.center)
    @parallel (@idx ni .+ 1) one_phase!(phase_ratios.vertex)
    args = (;
        η_target = device([x ≤ 0.5 ? 1.0 : 1.0e6 for x in xc, _ in yc]),
        ρ_target = device([sin(π * y) * cos(π * x) for x in xc, y in yc]),
    )
    return solve_steps(
        igg, grid, rheology, phase_ratios, args, (zeros(n + 1, n + 2), zeros(n + 2, n + 1)), 1.0;
        ϵ = 1.0e-6, preconditioner, dyrel_kwargs = (; global_penalty = false),
        kwargs = (; iterMax = 5.0e3 * n, total_iterMax = 5.0e3 * n, nout = 100, rel_drop = 0.1),
    )
end

function solvi(igg, n; preconditioner, dyrel_kwargs = (;))
    ni = (n, n)
    grid = Geometry(ni, (2.0, 2.0); origin = (0.0, 0.0))
    xv, yv = map(Array, map(collect, grid.xvi))
    rheology = (phase(1, LinearViscous(; η = 1.0)), phase(2, LinearViscous(; η = 1.0e-3)))
    phase_ratios = PhaseRatios(backend_JP, 2, ni)
    init_phases!(phase_ratios, grid.xci, grid.xvi, GGU.Circle((1.0, 1.0), 0.2))
    V0 = [-x for x in xv, _ in 1:(n + 2)], [y for _ in 1:(n + 2), y in yv]
    return solve_steps(
        igg, grid, rheology, phase_ratios, (;), V0, 1.0; ϵ = 1.0e-8, preconditioner, dyrel_kwargs,
        kwargs = (; iterMax = 100.0e3, total_iterMax = 200.0e3, nout = 100),
    )
end

function shear_band(igg, n; preconditioner)
    ni = (n, n)
    grid = Geometry(ni, (1.0, 1.0); origin = (0.0, 0.0))
    xv, yv = map(Array, map(collect, grid.xvi))
    plastic = DruckerPrager_regularised(; C = 1.6 / cosd(30), ϕ = 30, η_vp = 1.0e-2, Ψ = 0)
    rheology = ntuple(Val(2)) do i
        el = ConstantElasticity(; G = (1.0, 0.5)[i], Kb = 5.0)
        SetMaterialParams(;
            Phase = i, Density = ConstantDensity(; ρ = 0.0), Gravity = ConstantGravity(; g = 0.0),
            CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0), el, plastic)), Elasticity = el,
        )
    end
    phase_ratios = PhaseRatios(backend_JP, 2, ni)
    init_phases!(phase_ratios, grid.xci, grid.xvi, GGU.Circle((0.5, 0.5), 0.1))
    V0 = [x for x in xv, _ in 1:(n + 2)], [-y for _ in 1:(n + 2), y in yv]
    foreach(V -> V[2:(end - 1), 2:(end - 1)] .= 0.0, V0)
    return solve_steps(
        igg, grid, rheology, phase_ratios, (;), V0, 0.25; steps = 10, ϵ = 1.0e-6, preconditioner,
        kwargs = (; iterMax = 50.0e3, nout = 50, rel_drop = 0.5, viscosity_relaxation = 1, anderson_PH = 5),
    )
end

@testset "DYREL preconditioners" begin
    Random.seed!(1)
    n = 32
    igg = IGG(init_global_grid(n, n, 1; init_MPI = !JustRelax.MPI.Initialized(), quiet = true)...)
    free_slip = VelocityBoundaryConditions(; free_slip = all_sides)

    @testset "constructors" begin
        @test DYREL(backend, (8, 6)).preconditioner === Jacobi()
        @test DYREL(backend, 8, 6; preconditioner = Jacobi()).preconditioner === Jacobi()
        @test DYREL(backend, (8, 8, 8)).preconditioner === Jacobi()
        dyrel = DYREL(backend, 8, 6; preconditioner = FSAI())
        state = dyrel.preconditioner
        @test state isa JustRelax.FSAIState{typeof(dyrel.Dx), Float64}
        for A in (state.g, state.gW, state.gS, state.W, state.R)
            @test map(size, A) == ((9, 8), (10, 7))
        end
        @test map(size, state.η_build) == ((8, 6), (9, 7))
    end

    @testset "rejections" begin
        @test_throws ArgumentError("the `FSAI` preconditioner supports 2D grids only") DYREL(backend, (8, 8, 8); preconditioner = FSAI())
        @test_throws ArgumentError("the `FSAI` preconditioner does not support periodic boundaries") DYREL(backend, (8, 8), (true, false); preconditioner = FSAI())

        m = 8
        ctx = operator_context(m, FSAI(); flow_bcs = free_slip)
        (; stokes, dyrel, rheology, phase_ratios, grid, dt, ρg) = ctx
        args = (; T = @zeros(m + 2, m + 2), P = stokes.P, dt)
        solve(bcs, igg; kwargs...) = solve_DYREL!(stokes, ρg, dyrel, bcs, phase_ratios, rheology, args, grid, dt, igg; kwargs...)
        open_top = VelocityBoundaryConditions(; free_slip = (left = true, right = true, top = true, bot = true), free_surface = true)
        # a rejected call leaves the fields untouched
        stokes.P .= device(rand(m, m))
        fields() = map(Array, (stokes.P, stokes.P0, stokes.viscosity.η, stokes.viscosity.ηv, stokes.V.Vx, stokes.V.Vy, stokes.R.Rx, ρg[2], dyrel.γ_eff, dyrel.Dx))
        before = fields()
        for (bcs, kwargs) in ((free_slip, (; free_surface = true)), (open_top, (;)))
            @test_throws ArgumentError("`solve_DYREL!` with the `FSAI` preconditioner does not support a free surface; use `solve_VariationalDYREL!`") solve(bcs, igg; kwargs...)
            @test fields() == before
        end
    end

    @testset "hooks are type stable" begin
        for preconditioner in (Jacobi(), FSAI()), surface in (false, true)
            ctx = operator_context(12, preconditioner; flow_bcs = free_slip, surface)
            pc = ctx.dyrel.preconditioner
            @test (@inferred JR2D.setup!(pc, ctx)) === nothing
            @test (@inferred JR2D.inner_step!(pc, ctx, 10)) === nothing
            @test (@inferred JR2D.check!(pc, ctx, 1.0)) isa NTuple{2, Float64}
        end
    end

    @testset "accelerated iteration" begin
        ctx = operator_context(12, FSAI(); flow_bcs = free_slip)
        state = ctx.dyrel.preconditioner
        (; iteration) = state
        JR2D.setup!(state, ctx)
        @test iteration.λmax == 4
        @test iteration.dτ² ≈ ctx.dyrel.CFL^2
        ctx.ρg[2] .= device(rand(12, 12))
        JR2D.inner_step!(state, ctx, 1)
        @test iteration.k == 1
        # The momentum restarts once the residual norm exceeds twice its smallest value since the last
        # restart. The residual of these calls is constant, and the momentum points along it.
        JR2D.inner_step!(state, ctx, 10)
        R² = iteration.R²
        @test isfinite(R²)
        for (growth, k) in ((1.9, 6), (2.1, 1))
            iteration.k, iteration.R² = 5, R² / growth^2
            JR2D.inner_step!(state, ctx, 10)
            @test iteration.k == k
        end
        η_build = Array(state.η_build[1])
        # a check rebuilds the factor once the viscosity changed by more than 10 %, either way
        ctx.stokes.viscosity.η .*= 0.95
        JR2D.check!(state, ctx, 1.0)
        @test Array(state.η_build[1]) == η_build
        ctx.stokes.viscosity.η .*= 0.9
        JR2D.check!(state, ctx, 1.0)
        @test Array(state.η_build[1]) == Array(ctx.stokes.viscosity.η)
    end

    @testset "growth of the momentum error" begin
        @test (@inferred JR2D.lowest_error(2.0, Inf, 10)) == 2.0
        @test JR2D.lowest_error(1.0, 2.0, 20) == 1.0
        @test JR2D.lowest_error(999.0, 1.0, 30) == 1.0
        @test_throws "at iteration 40 the momentum error is 1001.0, more than 1000.0 times its smallest value 1.0" JR2D.lowest_error(1001.0, 1.0, 40)

        # a pseudo-time step above the stability limit
        dyrel_kwargs = (; CFL = 3.0)
        power_law = surface_rheology(PowerlawViscous(; η0 = 1.0, n = 1 / 3, ε0 = 1.0), PowerlawViscous(; η0 = 0.1, n = 1 / 3, ε0 = 1.0))
        surface(preconditioner; kwargs...) = solve_surface(igg, (n, n), refined_vertices(n, 1), refined_vertices(n, 1); rheology = power_law, preconditioner, ϵ = 1.0e-6, linear_viscosity = false, viscosity_relaxation = 0.1, kwargs...)
        @testset "diverging solve, $(nameof(typeof(preconditioner)))" for preconditioner in (Jacobi(), FSAI())
            @test_throws "DYREL velocity solve diverges: at iteration" solvi(igg, n; preconditioner, dyrel_kwargs)
            @test_throws "DYREL velocity solve diverges: at iteration" surface(preconditioner; dyrel_kwargs)
        end

        # Without the stabilization only a change of the viscosity rebuilds the factor
        healthy = @suppress surface(FSAI(); free_surface = false, steps = 1)
        @test healthy.converged
        @test maximum(abs, log.(Array(healthy.dyrel.preconditioner.η_build[1]) ./ healthy.η0)) > log(1.1)
    end

    @testset "FSAI factor" test_operators()

    @testset "rows without a pivot" begin
        ctx = operator_context(12, FSAI(); flow_bcs = free_slip, surface = true)
        (; ϕ) = ctx
        state = ctx.dyrel.preconditioner
        # a face with rock between cells and vertices without any has no matrix entries: no update
        foreach(A -> A .= 0, (ϕ.center, ϕ.vertex, ϕ.Vx, ϕ.Vy))
        ϕ.center[2:8, 2:6] .= 1
        ϕ.vertex[2:9, 2:7] .= 1
        ϕ.Vx[2:9, 2:6] .= 1
        ϕ.Vy[2:8, 2:7] .= 1
        ϕ.Vx[5:5, 11:11] .= 0.1
        JR2D.setup!(state, ctx)
        @test all(A -> all(isfinite, Array(A)), (state.g..., state.gW..., state.gS...))
        @test iszero(Array(state.g[1])[5, 12])
        @test Array(state.g[1])[5, 5] > 0
        # nothing holds an isolated cut cell in place
        ϕ.center[5:5, 10:10] .= 0.1
        ϕ.Vx[5:6, 10:10] .= 0.1
        ϕ.Vy[5:5, 10:11] .= 0.1
        @test_throws "has a pivot that is not positive" JR2D.setup!(state, ctx)
    end

    # The bounds are 1.2 times the CPU iteration counts. Jacobi takes 3000, 2800 and 19650.
    @testset "FSAI solves" begin
        stokes, iter, converged = @suppress solcx(igg, n; preconditioner = FSAI())
        @test converged
        @test iter ≤ 1.2 * 2600
        @test maximum(abs, Array(stokes.V.Vx)) ≈ 0.001393866775260037 rtol = 1.0e-3
        @test maximum(abs, Array(stokes.V.Vy)) ≈ 0.003158124613995957 rtol = 1.0e-3
        @test maximum(abs, Array(stokes.P)) ≈ 0.2570106654136802 rtol = 1.0e-3

        stokes, iter, converged = @suppress solvi(igg, n; preconditioner = FSAI())
        @test converged
        @test iter ≤ 1.2 * 1700
        @test maximum(abs, Array(stokes.P)) ≈ 2.517811125543723 rtol = 1.0e-6

        stokes, iter, converged = @suppress shear_band(igg, n; preconditioner = FSAI())
        @test converged
        @test iter ≤ 1.2 * 14200
        tensor_invariant!(stokes.τ)
        τII = Array(stokes.τ.II)
        @test minimum(τII) ≈ 1.5439872631289675 atol = 1.0e-3
        @test maximum(τII) ≈ 1.639686985915161 atol = 1.0e-3
    end

    linear = surface_rheology(LinearViscous(; η = 1.0), LinearViscous(; η = 1.0e2))
    power_law = surface_rheology(PowerlawViscous(; η0 = 1.0, n = 1 / 3, ε0 = 1.0), PowerlawViscous(; η0 = 0.1, n = 1 / 3, ε0 = 1.0))
    @testset "FSAI below a free surface, $name, refinement $ratio" for ratio in ((1, 1), (1, 8), (8, 1)), (name, kwargs) in (
                ("linear", (; rheology = linear, linear_viscosity = true)),
                ("power law", (; rheology = power_law, linear_viscosity = false, viscosity_relaxation = 0.1)),
            )
        xv, yv = refined_vertices.(n, ratio)
        jacobi, fsai = map(pc -> solve_surface(igg, (n, n), xv, yv; preconditioner = pc, ϵ = 1.0e-6, kwargs...), (Jacobi(), FSAI()))
        @test jacobi.converged && fsai.converged
        @test sum(fsai.iters) < sum(jacobi.iters)
        for k in (:Vx, :Vy, :P)
            @test fsai[k] ≈ jacobi[k] rtol = 1.0e-3
        end
    end

    finalize_global_grid(; finalize_MPI = false)
end
