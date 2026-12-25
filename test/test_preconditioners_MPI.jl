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
include("helpers_free_surface.jl")
include("helpers_preconditioners.jl")

const comm_world = JustRelax.MPI.COMM_WORLD

@parallel_indices (i, j) function init_inclusion!(phases, xc, yc, center)
    inside = (xc[i] - center[1])^2 + (yc[j] - center[2])^2 ≤ 0.2^2
    @index phases[1, i, j] = inside ? 0.0 : 1.0
    @index phases[2, i, j] = inside ? 1.0 : 0.0
    return nothing
end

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

inclusion_material(phase, creep, elasticity; ρ = 0.0) = SetMaterialParams(;
    Phase = phase, Density = ConstantDensity(; ρ), Gravity = ConstantGravity(; g = 1.0),
    CompositeRheology = CompositeRheology((creep, elasticity)), Elasticity = elasticity,
)

function inclusion_phases(grid, ni; center = (0.5, 0.5))
    phase_ratios = PhaseRatios(backend_JP, 2, ni)
    @parallel (@idx ni) init_inclusion!(phase_ratios.center, grid.xci..., center)
    @parallel (@idx ni .+ 1) init_inclusion!(phase_ratios.vertex, grid.xvi..., center)
    return phase_ratios
end

# z = M r, the largest eigenvalue of M A, and its bound in the solver, for the global host arrays in `data`
function apply_preconditioner(igg, ni, n, data; preconditioner, stretch, no_slip, steps = 20)
    part(A) = device(local_part(A, igg, ni, n))
    grid = stretch ? Geometry(device, data.xv, data.yv) : Geometry(ni, (1.0, 1.0))
    phase_ratios = inclusion_phases(grid, ni)
    rheology = ntuple(i -> inclusion_material(i, LinearViscous(; η = 1.0), ConstantElasticity(; G = (10.0, 1.0e3)[i], Kb = Inf)), Val(2))
    stokes = StokesArrays(backend, ni)
    stokes.viscosity.η .= part(data.η)
    # values at rank interfaces that only the neighbor computes correctly, as after `compute_viscosity!`
    ηv = local_part(data.ηv, igg, ni, n)
    for d in 1:2
        igg.coords[d] > 0 && (selectdim(ηv, d, 1) .*= 2)
        igg.coords[d] < igg.dims[d] - 1 && (selectdim(ηv, d, ni[d] + 1) .*= 2)
    end
    stokes.viscosity.ηv .= device(ηv)
    dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, 1.0; preconditioner)
    flow_bcs = VelocityBoundaryConditions(; free_slip = map(_ -> !no_slip, all_sides), no_slip = map(_ -> no_slip, all_sides))
    ctx = (;
        stokes, ϕ = nothing, air_phase = 0, ρg = nothing, free_surface = false, dim = Val(2),
        dyrel, fields = JR2D.dyrel_fields(dyrel, Val(2)), flow_bcs, grid, rheology, phase_ratios, dt = 1.0,
        dirichlet = JustRelax.velocity_dirichlet(flow_bcs), timer = nothing,
    )
    state = dyrel.preconditioner
    JR2D.setup!(state, ctx)
    r = map(part, data.r)
    z = map(zero, r)
    apply!(z, state, r, grid.di)
    S = map(zero, r)
    scale_by_volume!(S, map(A -> fill!(similar(A), 1), (stokes.R.Rx, stokes.R.Ry)), grid.di)
    foreach(s -> s .*= JR2D.owned_cells(s), S)
    λmax = lanczos_λmax(frozen_operator(ctx), state, r, S, grid.di; steps)
    # the halo of `z` is not part of the result
    return map(A -> Array(A)[2:(end - 1), 2:(end - 1)], z), λmax, state.iteration.λmax
end

# pure shear of an inclusion, which the walls stop if `no_slip`, and its sinking if it is dense
function solve_inclusion(igg, ni; rheology, dt, steps, ϵ, ratio = (1, 1), preconditioner = FSAI(), center = (0.5, 0.5), no_slip = false, dirichlet = (;), kwargs...)
    grid = ratio == (1, 1) ? Geometry(ni, (1.0, 1.0)) : Geometry(device, refined_vertices.((nx_g(), ny_g()), ratio)...)
    phase_ratios = inclusion_phases(grid, ni; center)
    stokes = StokesArrays(backend, ni)
    ρg = @zeros(ni...), @zeros(ni...)
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt)
    flow_bcs = VelocityBoundaryConditions(; free_slip = map(_ -> !no_slip, all_sides), no_slip = map(_ -> no_slip, all_sides), dirichlet)
    xv, yv = map(Array ∘ collect, grid.xvi)
    stokes.V.Vx .= device([x - 0.5 for x in xv, _ in 1:(ni[2] + 2)])
    stokes.V.Vy .= device([0.5 - y for _ in 1:(ni[1] + 2), y in yv])
    # a velocity gradient for the first viscosity of a power law
    stokes.ε.xx .= 1.0
    stokes.ε.yy .= -1.0
    compute_viscosity!(stokes, phase_ratios, args, rheology, (1.0e-3, 1.0e3))
    flow_bcs!(stokes, flow_bcs)
    update_halo!(stokes.V.Vx, stokes.V.Vy)
    dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, dt; ϵ, preconditioner)
    iters, converged = Int[], true
    for _ in 1:steps
        out = solve_DYREL!(
            stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, dt, igg;
            verbose_PH = false, verbose_DR = false, viscosity_cutoff = (1.0e-3, 1.0e3), nout = 20, rel_drop = 0.1, kwargs...,
        )
        push!(iters, out.iter)
        converged &= out.converged
    end
    return (; iters, converged, Vx = Array(stokes.V.Vx), Vy = Array(stokes.V.Vy), P = Array(stokes.P), η = Array(stokes.viscosity.η))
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
            (solve(igg, ni, part), map(part, (; reference.Vx, reference.Vy, reference.P, reference.η)))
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

# Number of grids that `BPX` has on every decomposition of `n` × `n` cells, one rank included. The
# iterations agree only for the same number.
function nlevels(decompositions, n)
    count(dims; kwargs...) = on_grid((_, ni) -> 1 + length(DYREL(backend, ni; preconditioner = BPX()).preconditioner.levels), n, dims; kwargs...)
    return min(count((1, 1); comm = JustRelax.MPI.COMM_SELF), minimum(count, decompositions))
end

JustRelax.MPI.Initialized() || JustRelax.MPI.Init()

@testset "FSAI and BPX on several ranks" begin
    nprocs = JustRelax.MPI.Comm_size(comm_world)
    @test ispow2(nprocs)
    decompositions = unique([(nprocs, 1), (1, nprocs), (nprocs == 4 ? [(2, 2)] : [])...])
    n = 34
    # Four grids on every decomposition, a merged cell included: 34 cells suffice for two ranks along an axis,
    # 66 for four.
    n_bpx = 2 + 16 * max(2, nprocs)
    bpx = BPX(; nlevels = nlevels(decompositions, n_bpx))
    @test bpx.nlevels == 4

    @testset "coarse grids of BPX" begin
        levels(ni; kwargs...) = map(l -> size(l.normal) .- 2, DYREL(backend, ni; preconditioner = BPX(; kwargs...)).preconditioner.levels)
        state = DYREL(backend, (18, 18); preconditioner = BPX()).preconditioner
        for dims in decompositions
            divided = dims .> 1
            # local cell counts for a divided and an undivided axis
            sizes(a, b) = ifelse.(divided, a, b)
            # 2, then 1 global cells of the coarse grids beyond the domain, and a merged cell on the third grid
            on_grid(34, dims) do igg, ni
                @test levels(ni) == (nprocs == 4 && maximum(dims) == 4 ? (sizes(6, 17),) : (sizes(10, 17), sizes(6, 8), sizes(4, 4)))
                @test levels(ni; nlevels = 2) == levels(ni)[1:1]
                @test levels(ni; nlevels = 1) == ()
                nprocs > 1 && @test_throws DimensionMismatch levels(ni .+ 2)
                validate() = JR2D.validate(state, StokesArrays(backend, ni), VelocityBoundaryConditions(; free_slip = all_sides))
                if nprocs > 1
                    @test_throws "call `DYREL` after `init_global_grid`" validate()
                    for periodic in ((true, false), (false, true))
                        @test_throws ArgumentError("the `BPX` preconditioner supports periodic boundaries on one MPI rank only") DYREL(backend, ni, periodic; preconditioner = BPX())
                    end
                else
                    @test isnothing(validate())
                end
            end
            # an odd local size on the divided axes
            nprocs > 1 && on_grid(2 + 15 * maximum(dims), dims) do igg, ni
                @test_throws "finds no coarser grid" levels(ni)
            end
        end
    end

    @testset "same operator, $preconditioner, stretch = $stretch, no_slip = $no_slip" for (preconditioner, n) in ((FSAI(), n), (bpx, n_bpx)), (stretch, no_slip) in ((false, false), (true, true))
        rng = MersenneTwister(1)
        vertices() = (x = cumsum([0; 1 .+ 3 .* rand(rng, n)]); x ./ x[end])
        data = (;
            xv = vertices(), yv = vertices(), η = 1.0e4 .^ rand(rng, n, n), ηv = 1.0e4 .^ rand(rng, n + 1, n + 1),
            r = (rand(rng, n + 1, n + 2) .- 0.5, rand(rng, n + 2, n + 1) .- 0.5),
        )
        z0, λ0, bound0 = on_grid((igg, ni) -> apply_preconditioner(igg, ni, n, data; preconditioner, stretch, no_slip), n, (1, 1); comm = JustRelax.MPI.COMM_SELF)
        @test 1 ≤ λ0 ≤ 1.01 * bound0
        for dims in decompositions
            z, λ, bound, z_ref = on_grid(n, dims) do igg, ni
                z, λ, bound = apply_preconditioner(igg, ni, n, data; preconditioner, stretch, no_slip)
                (z, λ, bound, map(A -> local_part(A, igg, ni, n), z0))
            end
            for d in 1:2
                @test max_mpi(maximum(abs, z[d] - z_ref[d])) ≤ 1.0e-12 * maximum(abs, z0[d])
            end
            @test λ ≈ λ0 rtol = 1.0e-8
            @test bound ≈ bound0 rtol = 1.0e-12
        end
    end

    elastic(G) = ConstantElasticity(; G, Kb = 100.0)
    linear = (inclusion_material(1, LinearViscous(; η = 1.0), elastic(1.0)), inclusion_material(2, LinearViscous(; η = 1.0e-2), elastic(1.0)))
    power_law = (inclusion_material(1, PowerlawViscous(; η0 = 1.0, n = 1 / 3, ε0 = 1.0), elastic(1.0)), inclusion_material(2, PowerlawViscous(; η0 = 0.1, n = 1 / 3, ε0 = 1.0), elastic(1.0)))
    # with `ratio`, the largest cell is that many times wider than the smallest along x and y
    @testset "same solution, $name" for (name, kwargs) in (
            ("linear", (; rheology = linear, dt = 1.0, steps = 1, ϵ = 1.0e-6, linear_viscosity = true)),
            ("power law", (; rheology = power_law, dt = 0.25, steps = 2, ϵ = 1.0e-6, linear_viscosity = false, viscosity_relaxation = 0.1)),
            ("refined along x", (; ratio = (8, 1), rheology = linear, dt = 1.0, steps = 1, ϵ = 1.0e-6, linear_viscosity = true)),
            ("refined along y", (; ratio = (1, 8), rheology = linear, dt = 1.0, steps = 1, ϵ = 1.0e-6, linear_viscosity = true)),
        )
        reference = check_rank_independence((igg, ni, part) -> solve_inclusion(igg, ni; kwargs...), n, decompositions)
        jacobi = on_grid((igg, ni) -> solve_inclusion(igg, ni; preconditioner = Jacobi(), kwargs...), n, (1, 1); comm = JustRelax.MPI.COMM_SELF)
        @test sum(reference.iters) < sum(jacobi.iters)
    end

    # The inclusion lies off the center, so that no mode of the solution is absent by symmetry.
    # It is dense, which drives a flow between no-slip walls too. The stiff elasticity leaves the viscosity
    # contrast to the operator.
    viscous(η...) = ntuple(i -> inclusion_material(i, LinearViscous(; η = η[i]), ConstantElasticity(; G = 1.0e6, Kb = 1.0e2); ρ = i - 1.0), Val(2))
    @testset "same solution with BPX, $name, refinement $ratio, no_slip = $no_slip" for (name, rheology) in (("stiff", viscous(1.0, 1.0e3)), ("weak", viscous(1.0, 1.0e-3))),
            (ratio, no_slip) in (((1, 1), false), ((1, 1), true), ((8, 1), false), ((1, 8), true))
        check_rank_independence(n_bpx, decompositions) do igg, ni, part
            solve_inclusion(igg, ni; preconditioner = bpx, center = (0.41, 0.56), ratio, no_slip, rheology, dt = 1.0, steps = 1, ϵ = 1.0e-6, linear_viscosity = true)
        end
    end
    @testset "same solution with BPX, power law" begin
        check_rank_independence(n_bpx, decompositions) do igg, ni, part
            solve_inclusion(igg, ni; preconditioner = bpx, center = (0.41, 0.56), rheology = power_law, dt = 0.25, steps = 2, ϵ = 1.0e-6, linear_viscosity = false, viscosity_relaxation = 0.1)
        end
    end

    @testset "same solution with BPX, prescribed velocity across the rank boundaries" begin
        x, y = range(0, 1, n_bpx + 1), range(-0.5, n_bpx + 0.5, n_bpx + 2) ./ n_bpx
        mask = [0.35 < x < 0.65 && 0.4 < y < 0.6 ? 1.0 : 0.0 for x in x, y in y]
        check_rank_independence(n_bpx, decompositions) do igg, ni, part
            dirichlet = (; Vx = (; constant = 0.1, mask = device(part(mask))))
            solve_inclusion(igg, ni; preconditioner = bpx, center = (0.41, 0.56), rheology = viscous(1.0, 1.0e3), dirichlet, dt = 1.0, steps = 1, ϵ = 1.0e-6, linear_viscosity = true)
        end
    end

    linear = surface_rheology(LinearViscous(; η = 1.0), LinearViscous(; η = 1.0e2))
    power_law = surface_rheology(PowerlawViscous(; η0 = 1.0, n = 1 / 3, ε0 = 1.0), PowerlawViscous(; η0 = 0.1, n = 1 / 3, ε0 = 1.0))
    # With the mean height 0.5 the surface crosses the rank boundary at mid-height
    @testset "same solution below a free surface, $preconditioner, $name, refinement $ratio, stabilized = $free_surface, H = $H" for (preconditioner, n) in ((FSAI(), n), (bpx, n_bpx)),
            (free_surface, H, ratio) in (
                (false, 0.75, (1, 1)), (false, 0.75, (1, 8)), (true, 0.75, (1, 1)), (true, 0.75, (1, 8)), (true, 0.5, (1, 1)),
            ), (name, kwargs) in (
                ("linear", (; rheology = linear, linear_viscosity = true)),
                ("power law", (; rheology = power_law, linear_viscosity = false, viscosity_relaxation = 0.1)),
            )
        xv, yv = refined_vertices.(n, ratio)
        check_rank_independence(n, decompositions) do igg, ni, part
            solve_surface(igg, ni, xv, yv; preconditioner, ϵ = 1.0e-6, part, free_surface, H, kwargs...)
        end
    end
end
