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

const comm_world = JustRelax.MPI.COMM_WORLD

# Runs `f(igg, ni)` on the `dims` decomposition of a grid of `n` × `n` cells, `ni` being the local
# size. With `comm = MPI.COMM_SELF` each rank solves the whole problem. Reductions still run over
# all ranks, but every global quantity of the solver is a ratio of two sums or a maximum, so for a
# power of two identical copies they equal those of a run on one rank.
function on_grid(f, n, dims; comm = comm_world)
    ni = map(d -> (n - 2) ÷ d + 2, dims)
    igg = IGG(init_global_grid(ni..., 1; dimx = dims[1], dimy = dims[2], dimz = 1, comm, init_MPI = false, select_device = false, quiet = true)...)
    result = f(igg, ni)
    finalize_global_grid(; finalize_MPI = false)
    return result
end

# part of the global host array `A` that a rank with `size(A)` minus the shared cells holds
function local_part(A, igg, ni, n)
    offset = ntuple(d -> igg.coords[d] * (ni[d] - 2), 2)
    return A[ntuple(d -> (1:(size(A, d) - n + ni[d])) .+ offset[d], 2)...]
end

max_mpi(x) = JustRelax.MPI.Allreduce(x, JustRelax.MPI.MAX, comm_world)

# Tests that `solve(igg, ni, part)` returns the same fields and iterations on every decomposition as on
# one rank, and returns the result of one rank. `part` picks the entries of a rank out of a global array.
function check_rank_independence(solve, n, decompositions)
    reference = on_grid((igg, ni) -> solve(igg, ni, identity), n, (1, 1); comm = JustRelax.MPI.COMM_SELF)
    @test reference.converged
    for dims in decompositions
        out, expected = on_grid(n, dims) do igg, ni
            part(A) = local_part(A, igg, ni, n)
            (solve(igg, ni, part), map(part, (; reference.Vx, reference.Vy, reference.P, reference.γ_eff)))
        end
        @test out.converged
        @test out.iters == reference.iters
        for k in keys(expected)
            error = max_mpi(maximum(abs, out[k] - expected[k])) / maximum(abs, reference[k])
            @test error ≤ 1.0e-10
        end
    end
    return reference
end

JustRelax.MPI.Initialized() || JustRelax.MPI.Init()

# `γ_eff` of a rank for the global host viscosities `η` and `ηv`, with the free surface if `surface`
function penalty_field(igg, ni, n, η, ηv; surface)
    grid = Geometry(ni, (1.0, 1.0))
    xv = refined_vertices(n, 1)
    stokes = StokesArrays(backend, ni)
    stokes.viscosity.η .= device(local_part(η, igg, ni, n))
    # vertex viscosities at rank interfaces that only the neighbor computes correctly, as after `compute_viscosity!`
    ηv_local = local_part(ηv, igg, ni, n)
    for d in 1:2
        igg.coords[d] > 0 && (selectdim(ηv_local, d, 1) .*= 1.0e3)
        igg.coords[d] < igg.dims[d] - 1 && (selectdim(ηv_local, d, ni[d] + 1) .*= 1.0e3)
    end
    stokes.viscosity.ηv .= device(ηv_local)
    phase_ratios = surface_phases(grid, ni, 0.75)
    rheology = surface_rheology(LinearViscous(; η = 1.0), LinearViscous(; η = 1.0))
    dyrel = DYREL(backend, ni; penalty = BoundedPenalty())
    ϕ = surface ? (surface_rock_ratio(ni, xv, xv, 0.75; part = A -> local_part(A, igg, ni, n)),) : ()
    air_phase = surface ? (AIR,) : ()
    JR2D.compute_bulk_viscosity_and_penalty!(dyrel, stokes, rheology, phase_ratios, ϕ..., 20.0, 1.0, air_phase...)
    return Array(dyrel.γ_eff)
end

@testset "BoundedPenalty on several ranks" begin
    nprocs = JustRelax.MPI.Comm_size(comm_world)
    @test ispow2(nprocs)
    decompositions = unique([(nprocs, 1), (1, nprocs), (nprocs == 4 ? [(2, 2)] : [])...])
    n = 34

    @testset "penalty field, surface = $surface" for surface in (false, true)
        rng = MersenneTwister(1)
        # few stiff cells raise the arithmetic mean, so that the vertex viscosities set the penalty of most cells
        η, ηv = 1 .+ rand(rng, n, n), 1 .+ rand(rng, n + 1, n + 1)
        η[rand(rng, n, n) .< 0.05] .= 1.0e6
        reference = on_grid((igg, ni) -> penalty_field(igg, ni, n, η, ηv; surface), n, (1, 1); comm = JustRelax.MPI.COMM_SELF)
        for dims in decompositions
            γ, expected = on_grid(n, dims) do igg, ni
                (penalty_field(igg, ni, n, η, ηv; surface), local_part(reference, igg, ni, n))
            end
            @test max_mpi(maximum(abs, γ - expected)) ≤ 1.0e-12 * maximum(reference)
        end
    end

    linear = LinearViscous(; η = 1.0), LinearViscous(; η = 1.0e-3)
    power_law = PowerlawViscous(; η0 = 1.0, n = 1 / 3, ε0 = 1.0), PowerlawViscous(; η0 = 0.1, n = 1 / 3, ε0 = 1.0)
    @testset "same solution, $name, $(nameof(typeof(preconditioner)))" for (name, creep, kwargs) in (
                ("linear", linear, (; linear_viscosity = true)),
                ("power law", power_law, (; dt = 0.25, elasticity = (ConstantElasticity(; G = 1.0, Kb = 100.0),), steps = 2, linear_viscosity = false, viscosity_relaxation = 0.1)),
            ), preconditioner in (Jacobi(), FSAI())
        check_rank_independence(n, decompositions) do igg, ni, part
            solve_two_phases(igg, ni, weak_inclusion, creep; preconditioner, dyrel_kwargs = (; penalty = BoundedPenalty()), kwargs...)
        end
    end
end
