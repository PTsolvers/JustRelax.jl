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
include("helpers_free_surface.jl")
include("helpers_dyrel_penalty.jl")

interior(V) = V[2:(end - 1), 2:(end - 1)]

@testset "DYREL penalty modes" begin
    Random.seed!(1)
    n = 32
    ni = (n, n)
    igg = IGG(init_global_grid(n, n, 1; init_MPI = !JustRelax.MPI.Initialized(), quiet = true)...)

    @testset "constructors" begin
        @test DYREL(backend, (8, 6)).penalty === BoundedPenalty()
        @test DYREL(backend, 8, 6; global_penalty = true).penalty === GlobalPenalty()
        @test DYREL(backend, 8, 6; global_penalty = false).penalty === LocalPenalty()
        @test DYREL(backend, 8, 6; penalty = LocalPenalty(), global_penalty = false).penalty === LocalPenalty()
        for penalty in (GlobalPenalty(), LocalPenalty(), BoundedPenalty())
            @test isbits(penalty)
            @test (@inferred JR2D.DYREL((8, 6); penalty)).penalty === penalty
        end
        for (penalty, global_penalty) in ((GlobalPenalty(), false), (LocalPenalty(), true), (BoundedPenalty(), true), (BoundedPenalty(), false))
            @test_throws ArgumentError DYREL(backend, 8, 6; penalty, global_penalty)
        end
    end

    # Random viscosities, mostly small so that the bounds of `BoundedPenalty` are active, and one infinite. `γ_eff` is the harmonic mean of `γfact * η_γ` and `Kb * dt`.
    γfact, Kb, dt = 7.0, 100.0, 0.5
    expected(η_γ) = @. γfact * η_γ * Kb * dt / (γfact * η_γ + Kb * dt)
    η, ηv = 10.0 .^ (6 .* rand(n, n) .^ 3 .- 3), 10.0 .^ (6 .* rand(n + 1, n + 1) .^ 3 .- 3)
    η[5, 7] = Inf
    xv = refined_vertices(n, 1)
    grid = Geometry(ni, (1.0, 1.0))
    phase_ratios = surface_phases(grid, ni, 0.75)
    rheology = surface_rheology(LinearViscous(; η = 1.0), LinearViscous(; η = 1.0))
    function penalty_field(η, ηv, fractions...; kwargs...)
        stokes = StokesArrays(backend, ni)
        stokes.viscosity.η .= device(η)
        stokes.viscosity.ηv .= device(ηv)
        dyrel = DYREL(backend, ni; γfact, kwargs...)
        air_phase = isempty(fractions) ? () : (AIR,)
        JR2D.compute_bulk_viscosity_and_penalty!(dyrel, stokes, rheology, phase_ratios, fractions..., γfact, dt, air_phase...)
        return Array(dyrel.γ_eff)
    end

    @testset "penalty field" begin
        η_mean = sum(η[isfinite.(η)]) / (n^2 - 1)
        everywhere(A) = trues(size(A))
        @test penalty_field(η, ηv; penalty = GlobalPenalty()) ≈ expected(fill(η_mean, ni)) rtol = 1.0e-13
        @test penalty_field(η, ηv; penalty = LocalPenalty()) ≈ expected(ifelse.(isinf.(η), η_mean, η)) rtol = 1.0e-13
        γ = penalty_field(η, ηv; penalty = BoundedPenalty())
        @test γ ≈ expected(bounded_penalty_viscosity(η, ηv, everywhere(η), everywhere(ηv))) rtol = 1.0e-13
        @test 0.1 < count(<(0.99 * expected(η_mean)), γ) / n^2
        @test γ[5, 7] ≈ expected(η_mean) rtol = 1.0e-13
        # the three modes agree for a uniform viscosity
        uniform = map(penalty -> penalty_field(fill(3.0, ni), fill(3.0, ni .+ 1); penalty), (GlobalPenalty(), LocalPenalty(), BoundedPenalty()))
        @test uniform[1] ≈ uniform[3] rtol = 1.0e-13
        @test uniform[2] ≈ uniform[3] rtol = 1.0e-13
        @test penalty_field(η, ηv; global_penalty = true) == penalty_field(η, ηv; penalty = GlobalPenalty())
        @test penalty_field(η, ηv; global_penalty = false) == penalty_field(η, ηv; penalty = LocalPenalty())
    end

    @testset "penalty field below a free surface" begin
        ϕ = surface_rock_ratio(ni, xv, xv, 0.75)
        center, vertex, ϕx, ϕy = map(Array, (ϕ.center, ϕ.vertex, ϕ.Vx, ϕ.Vy))
        rock = @. (center > 0) & (ϕx[1:(end - 1), :] > 0) & (ϕx[2:end, :] > 0) & (ϕy[:, 1:(end - 1)] > 0) & (ϕy[:, 2:end] > 0)
        rock_v = vertex .> 0
        @test 0 < count(rock) < n^2
        @test any(@. rock & (center < 1))
        # void viscosities would dominate the largest viscosity and both means
        ηr, ηvr = copy(η), copy(ηv)
        ηr[.!rock] .= rand(count(!, rock)) .* 1.0e12
        ηvr[.!rock_v] .= 1.0e12
        γ = penalty_field(ηr, ηvr, ϕ; penalty = BoundedPenalty())
        @test all(iszero, γ[.!rock])
        @test (γ .* center)[rock] ≈ expected(bounded_penalty_viscosity(ηr, ηvr, rock, rock_v))[rock] rtol = 1.0e-13
    end

    # The pressure of these incompressible models is defined up to a constant
    shifted(P) = P .- sum(P) / length(P)
    # In iterations, global, local and bounded take 3620, 30540 and 2320 for the inclusion and 3560, 800 and 1420
    # for the jump with Jacobi on the CPU
    @testset "solves, $name, $(nameof(typeof(preconditioner))), refinement $ratio" for (name, inside, η2, ratio) in (
                ("weak inclusion", weak_inclusion, 1.0e-3, 1), ("weak inclusion", weak_inclusion, 1.0e-3, 4), ("viscosity jump", right_half, 1.0e3, 1),
            ), preconditioner in (Jacobi(), FSAI())
        creep = LinearViscous(; η = 1.0), LinearViscous(; η = η2)
        xvi = ratio == 1 ? nothing : (refined_vertices(n, ratio), refined_vertices(n, ratio))
        solve(penalty) = solve_two_phases(igg, ni, inside, creep; preconditioner, xvi, dyrel_kwargs = (; penalty), linear_viscosity = true)
        glob, loc, bounded = map(solve, (GlobalPenalty(), LocalPenalty(), BoundedPenalty()))
        @test glob.converged && bounded.converged
        @test sum(bounded.iters) < min(sum(glob.iters), 2 * sum(loc.iters))
        for k in (:Vx, :Vy)
            @test interior(bounded[k]) ≈ interior(glob[k]) rtol = 1.0e-3
        end
        @test shifted(bounded.P) ≈ shifted(glob.P) rtol = 1.0e-3
    end

    @testset "solve below a free surface" begin
        rheology = surface_rheology(LinearViscous(; η = 1.0), LinearViscous(; η = 1.0e2))
        glob, bounded = map((GlobalPenalty(), BoundedPenalty())) do penalty
            solve_surface(igg, ni, xv, xv; rheology, preconditioner = Jacobi(), ϵ = 1.0e-6, linear_viscosity = true, dyrel_kwargs = (; penalty))
        end
        @test glob.converged && bounded.converged
        for k in (:Vx, :Vy, :P)
            @test bounded[k] ≈ glob[k] rtol = 1.0e-3
        end
    end

    finalize_global_grid(; finalize_MPI = false)
end
