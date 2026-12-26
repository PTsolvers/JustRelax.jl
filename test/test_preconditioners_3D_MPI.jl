push!(LOAD_PATH, "..")
@static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    using AMDGPU
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    import CUDA
end

using Test
using GeoParams
using JustRelax, JustRelax.JustRelax3D
using ParallelStencil
using Random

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

# module that compiles the kernels for the selected backend
const JR3D = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    Base.get_extension(JustRelax, :JustRelaxAMDGPUExt).JustRelax3D
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    Base.get_extension(JustRelax, :JustRelaxCUDAExt).JustRelax3D
else
    JustRelax.JustRelax3D
end

const device = PTArray(backend)
const comm_world = JustRelax.MPI.COMM_WORLD
const walls = (left = true, right = true, front = true, back = true, bot = true, top = true)

# phase 2 in the sphere of radius 0.2 at (0.4, 0.55, 0.45), phase 1 elsewhere
@parallel_indices (i, j, k) function init_inclusion!(phases, xc, yc, zc)
    inside = (xc[i] - 0.4)^2 + (yc[j] - 0.55)^2 + (zc[k] - 0.45)^2 ≤ 0.2^2
    @index phases[1, i, j, k] = inside ? 0.0 : 1.0
    @index phases[2, i, j, k] = inside ? 1.0 : 0.0
    return nothing
end

function inclusion_phases(grid, ni)
    phase_ratios = PhaseRatios(backend_JP, 2, ni)
    @parallel (@idx ni) init_inclusion!(phase_ratios.center, grid.xci...)
    @parallel (@idx ni .+ 1) init_inclusion!(phase_ratios.vertex, grid.xvi...)
    for (ratios, x) in ((phase_ratios.yz, (grid.xci[1], grid.xvi[2], grid.xvi[3])), (phase_ratios.xz, (grid.xvi[1], grid.xci[2], grid.xvi[3])), (phase_ratios.xy, (grid.xvi[1], grid.xvi[2], grid.xci[3])))
        @parallel (@idx size(ratios)) init_inclusion!(ratios, x...)
    end
    return phase_ratios
end

material(phase, η, ρ) = SetMaterialParams(;
    Phase = phase, Density = ConstantDensity(; ρ), Gravity = ConstantGravity(; g = 1.0),
    CompositeRheology = CompositeRheology((LinearViscous(; η), ConstantElasticity(; G = 1.0, Kb = 100.0))),
    Elasticity = ConstantElasticity(; G = 1.0, Kb = 100.0),
)

# Runs `f(igg, ni)` on the `dims` decomposition of a grid of `n` cells per axis, `ni` being the local size.
# With `comm = MPI.COMM_SELF` each rank solves the whole problem.
function on_grid(f, n, dims; comm = comm_world)
    ni = (n .- 2) .÷ dims .+ 2
    igg = IGG(init_global_grid(ni...; dimx = dims[1], dimy = dims[2], dimz = dims[3], comm, init_MPI = false, select_device = false, quiet = true)...)
    result = f(igg, ni)
    finalize_global_grid(; finalize_MPI = false)
    return result
end

# part of the global host array `A` that a rank with `size(A)` minus the shared cells holds
function local_part(A, igg, ni, n)
    offset = igg.coords .* (ni .- 2)
    shared = size(A) .- n .+ ni
    return A[ntuple(d -> (1:shared[d]) .+ offset[d], 3)...]
end

# a stiff, dense inclusion in pure shear; with `variational`, below an embedded surface with the
# free-surface stabilization
function solve_inclusion(igg, ni, n; variational, preconditioner = FSAI())
    grid = Geometry(ni, (1.0, 1.0, 1.0))
    phase_ratios = inclusion_phases(grid, ni)
    rheology = (material(1, 1.0, 1.0), material(2, 1.0e2, 2.0))
    stokes = StokesArrays(backend, ni)
    dt = 1.0
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt)
    stokes.V.Vx .= device([x - 0.5 for x in Array(grid.xvi[1]), _ in 1:(ni[2] + 2), _ in 1:(ni[3] + 2)])
    stokes.V.Vy .= device([0.5 - y for _ in 1:(ni[1] + 2), y in Array(grid.xvi[2]), _ in 1:(ni[3] + 2)])
    flow_bcs = VelocityBoundaryConditions(; free_slip = walls, no_slip = map(!, walls))
    flow_bcs!(stokes, flow_bcs)
    ρg = ntuple(_ -> @zeros(ni...), Val(3))
    kwargs = (; nout = 20, rel_drop = 0.1, linear_viscosity = true, verbose_PH = false, verbose_DR = false)
    out = if variational
        ϕ = RockRatio(backend, ni)
        # rock up to global layer 11, a quarter in layer 12 and air above, on every location
        for f in fieldnames(typeof(ϕ))
            A = getfield(ϕ, f)
            global_size = size(A) .+ (n - ni[1], n - ni[2], n - ni[3])
            fractions = [k < 12 ? 1.0 : k == 12 ? 0.25 : 0.0 for _ in 1:global_size[1], _ in 1:global_size[2], k in 1:global_size[3]]
            A .= device(local_part(fractions, igg, ni, n))
        end
        dyrel = DYREL(backend, stokes, rheology, phase_ratios, ϕ, grid.di, dt; ϵ = 1.0e-6, preconditioner)
        solve_VariationalDYREL!(stokes, ρg, dyrel, flow_bcs, phase_ratios, ϕ, rheology, args, grid, dt, igg; free_surface = true, kwargs...)
    else
        dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, dt; ϵ = 1.0e-6, preconditioner)
        solve_DYREL!(stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, dt, igg; kwargs...)
    end
    return (; out.iter, out.converged, Vx = Array(stokes.V.Vx), Vy = Array(stokes.V.Vy), Vz = Array(stokes.V.Vz), P = Array(stokes.P))
end

# Part of the control volumes of a box below a curved surface that crosses the rank boundaries in every direction
function surface_fractions(n)
    faces(n) = range(0, 1, n + 1)
    centers(n) = range(0.5, n - 0.5, n) ./ n
    height(x, y) = 0.5 + 0.1 * cospi(2x) * cospi(y)
    return map((; center = (), vertex = (1, 2, 3), Vx = (1,), Vy = (2,), Vz = (3,), yz = (2, 3), xz = (1, 3), xy = (1, 2))) do staggered
        x, y, z = ntuple(d -> d in staggered ? faces(n[d]) : centers(n[d]), Val(3))
        [clamp((height(x, y) - z) * n[3] + 0.5, 0, 1) for x in x, y in y, z in z]
    end
end

# z = M r, the inverse diagonals of the coarse grids and the bound of the largest eigenvalue, for the global host
# arrays in `data`
function apply_bpx(igg, ni, n, data; preconditioner, surface)
    part(A) = device(local_part(A, igg, ni, n))
    grid = Geometry(ni, (1.0, 1.0, 1.0))
    phase_ratios = inclusion_phases(grid, ni)
    rheology = (material(1, 1.0, 1.0), material(2, 1.0, 2.0))
    stokes = StokesArrays(backend, ni)
    stokes.viscosity.η .= part(data.η)
    dt = 0.1
    if surface
        ϕ = RockRatio(backend, ni)
        foreach(name -> getfield(ϕ, name) .= part(data.ϕ[name]), keys(data.ϕ))
        dyrel = DYREL(backend, stokes, rheology, phase_ratios, ϕ, grid.di, dt; preconditioner)
    else
        ϕ = nothing
        dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, dt; preconditioner)
    end
    flow_bcs = VelocityBoundaryConditions(; free_slip = walls, no_slip = map(!, walls))
    # the vertical gradient of the masked buoyancy reads a cell of the neighbor, as in the solver
    ρg = JR3D.surface_buoyancy((nothing, nothing, part(data.ρg)))
    surface && JR3D.update_surface_buoyancy!(ρg, ϕ, true)
    ctx = (;
        stokes, ϕ, air_phase = 0, ρg, free_surface = surface, dim = Val(3),
        dyrel, fields = JR3D.dyrel_fields(dyrel, Val(3)), flow_bcs, grid, rheology, phase_ratios, dt,
        dirichlet = JustRelax.velocity_dirichlet(flow_bcs),
    )
    state = dyrel.preconditioner
    JR3D.rebuild!(state, ctx)
    # the solvers leave no residual in rows without an unknown
    foreach((R, r, d) -> R .= part(r) .* .!iszero.(d), state.R, data.r, state.d)
    z = map(zero, state.R)
    JR3D.apply_preconditioner!(z, state)
    # the halo of `z` is not part of the result
    return map(A -> Array(A)[2:(end - 1), 2:(end - 1), 2:(end - 1)], z), map(level -> map(Array, level.d), state.levels), state.iteration.λmax
end

# Largest difference between the array `a` of a coarse grid with `N` local cells and the global one `a_g`. The last
# rank can hold cells beyond the domain.
function level_error(a, a_g, igg, N)
    offset = Tuple(igg.coords) .* (N .- 2)
    held = ntuple(d -> 1:min(size(a, d), size(a_g, d) - offset[d]), 3)
    return maximum(abs, a[held...] - a_g[map((r, o) -> r .+ o, held, offset)...])
end

# Number of grids that `BPX` has on every decomposition of `n` cells, one rank included
function nlevels(decompositions, n)
    count(dims; kwargs...) = on_grid((_, ni) -> 1 + length(DYREL(backend, ni; preconditioner = BPX()).preconditioner.levels), n, dims; kwargs...)
    return min(count((1, 1, 1); comm = JustRelax.MPI.COMM_SELF), minimum(count, decompositions))
end

max_mpi(x) = JustRelax.MPI.Allreduce(x, JustRelax.MPI.MAX, comm_world)

JustRelax.MPI.Initialized() || JustRelax.MPI.Init()

@testset "FSAI and BPX 3D on several ranks" begin
    nprocs = JustRelax.MPI.Comm_size(comm_world)
    @test ispow2(nprocs)
    on_root = JustRelax.MPI.Comm_rank(comm_world) == 0
    decompositions = unique([(nprocs, 1, 1), (1, nprocs, 1), (1, 1, nprocs), (nprocs == 4 ? [(2, 2, 1)] : [])..., (nprocs == 8 ? [(2, 2, 2)] : [])...])

    # A divided axis has an odd number of cells on the second grid; the undivided ones have it on the first.
    # Four local cells remain on the coarsest grid of a divided axis.
    @testset "same BPX operator, $dims, undivided axes with $m cells, surface = $surface" for dims in decompositions, m in (32, 33), surface in (false, true)
        n = ifelse.(dims .> 1, 2 .+ 16 .* dims, m)
        preconditioner = BPX(; nlevels = nlevels([dims], n))
        @test preconditioner.nlevels == 4
        rng = MersenneTwister(1)
        x = map(n -> range(0.5, n - 0.5, n) ./ n, n)
        data = (;
            # an inclusion around the center, where the rank boundaries meet, in a rough background
            η = [(hypot(x - 0.52, y - 0.49, z - 0.51) < 0.25 ? 1.0e3 : 1.0) * 10^rand(rng) for x in x[1], y in x[2], z in x[3]],
            ρg = [1 + 0.1 * sinpi(x) * cospi(y) for x in x[1], y in x[2], _ in x[3]],
            ϕ = surface_fractions(n),
            r = ntuple(c -> rand(rng, ntuple(d -> n[d] + 1 + (c != d), 3)...) .- 0.5, 3),
        )
        z0, d0, λ0 = on_grid((igg, ni) -> apply_bpx(igg, ni, n, data; preconditioner, surface), n, (1, 1, 1); comm = JustRelax.MPI.COMM_SELF)
        error_z, error_d, λ = on_grid(n, dims) do igg, ni
            z, d, λ = apply_bpx(igg, ni, n, data; preconditioner, surface)
            z_ref = map(A -> local_part(A, igg, ni, n), z0)
            # an undivided axis is halved without the overlap
            errors = map(eachindex(d)) do l
                N = ifelse.(dims .> 1, (ni .- 2) .÷ 2^l .+ 2, n .÷ 2^l)
                maximum(map((a, a_g) -> level_error(a, a_g, igg, N) / maximum(a_g), d[l], d0[l]))
            end
            maximum(map((a, b, c) -> maximum(abs, a - b) / maximum(abs, c), z, z_ref, z0)), maximum(errors), λ
        end
        @test max_mpi(error_z) ≤ 1.0e-12
        @test max_mpi(error_d) ≤ 1.0e-12
        @test λ ≈ λ0 rtol = 1.0e-12
        on_root && @info "BPX on $dims ranks" n surface error_z error_d (λ - λ0) / λ0
    end

    @testset "unsupported grids of BPX" begin
        on_grid(18, (nprocs, 1, 1)) do igg, ni
            periodic = (false, true, false)
            if nprocs > 1
                @test_throws ArgumentError("the `BPX` preconditioner supports periodic boundaries on one MPI rank only") DYREL(backend, ni, periodic; preconditioner = BPX())
            else
                @test DYREL(backend, ni, periodic; preconditioner = BPX()).preconditioner.periodic == periodic
            end
        end
    end

    @testset "same solution with $name, variational = $variational" for (name, n) in (("FSAI", 18), ("BPX", 34)), variational in (false, true)
        # eight ranks along one axis leave no coarse grid of 34 cells
        layouts = name == "BPX" && nprocs == 8 ? [(2, 2, 2)] : decompositions
        preconditioner = name == "BPX" ? BPX(; nlevels = nlevels(layouts, n)) : FSAI()
        reference = on_grid((igg, ni) -> solve_inclusion(igg, ni, n; variational, preconditioner), n, (1, 1, 1); comm = JustRelax.MPI.COMM_SELF)
        @test reference.converged
        for dims in layouts
            out, expected = on_grid(n, dims) do igg, ni
                part(A) = local_part(A, igg, ni, n)
                (solve_inclusion(igg, ni, n; variational, preconditioner), map(part, (; reference.Vx, reference.Vy, reference.Vz, reference.P)))
            end
            @test out.converged
            @test out.iter == reference.iter
            # every entry, the ghost and halo planes included
            for k in keys(expected)
                @test max_mpi(maximum(abs, out[k] - expected[k])) ≤ 1.0e-10 * maximum(abs, reference[k])
            end
            on_root && @info "$name on $dims ranks, variational = $variational" preconditioner out.iter reference.iter
        end
        if name == "FSAI"
            jacobi = on_grid((igg, ni) -> solve_inclusion(igg, ni, n; variational, preconditioner = Jacobi()), n, (1, 1, 1); comm = JustRelax.MPI.COMM_SELF)
            @test jacobi.converged
            on_root && @info "iterations, variational = $variational" jacobi.iter reference.iter
        end
    end
end
