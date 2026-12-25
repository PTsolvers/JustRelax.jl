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

# Runs `f(igg, ni)` on the `dims` decomposition of a grid of `n`³ cells, `ni` being the local size.
# With `comm = MPI.COMM_SELF` each rank solves the whole problem.
function on_grid(f, n, dims; comm = comm_world)
    ni = map(d -> (n - 2) ÷ d + 2, dims)
    igg = IGG(init_global_grid(ni...; dimx = dims[1], dimy = dims[2], dimz = dims[3], comm, init_MPI = false, select_device = false, quiet = true)...)
    result = f(igg, ni)
    finalize_global_grid(; finalize_MPI = false)
    return result
end

# part of the global host array `A` that a rank with `size(A)` minus the shared cells holds
function local_part(A, igg, ni, n)
    offset = ntuple(d -> igg.coords[d] * (ni[d] - 2), 3)
    return A[ntuple(d -> (1:(size(A, d) - n + ni[d])) .+ offset[d], 3)...]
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

max_mpi(x) = JustRelax.MPI.Allreduce(x, JustRelax.MPI.MAX, comm_world)

JustRelax.MPI.Initialized() || JustRelax.MPI.Init()

@testset "FSAI 3D on several ranks" begin
    nprocs = JustRelax.MPI.Comm_size(comm_world)
    @test ispow2(nprocs)
    decompositions = unique([(nprocs, 1, 1), (1, nprocs, 1), (1, 1, nprocs), (nprocs == 4 ? [(2, 2, 1)] : [])...])
    n = 18
    @testset "same solution, variational = $variational" for variational in (false, true)
        reference = on_grid((igg, ni) -> solve_inclusion(igg, ni, n; variational), n, (1, 1, 1); comm = JustRelax.MPI.COMM_SELF)
        @test reference.converged
        for dims in decompositions
            out, expected = on_grid(n, dims) do igg, ni
                part(A) = local_part(A, igg, ni, n)
                (solve_inclusion(igg, ni, n; variational), map(part, (; reference.Vx, reference.Vy, reference.Vz, reference.P)))
            end
            @test out.converged
            @test out.iter == reference.iter
            # The boundary conditions set the velocity ghost values from the interior; on the edges of the
            # domain the result depends on the order of the halo exchange and the boundary conditions
            inner(k, A) = k === :P ? A : view(A, 2:(size(A, 1) - 1), 2:(size(A, 2) - 1), 2:(size(A, 3) - 1))
            for k in keys(expected)
                @test max_mpi(maximum(abs, inner(k, out[k]) - inner(k, expected[k]))) ≤ 1.0e-10 * maximum(abs, reference[k])
            end
        end
        jacobi = on_grid((igg, ni) -> solve_inclusion(igg, ni, n; variational, preconditioner = Jacobi()), n, (1, 1, 1); comm = JustRelax.MPI.COMM_SELF)
        @test jacobi.converged
        JustRelax.MPI.Comm_rank(comm_world) == 0 && @info "iterations, variational = $variational" jacobi.iter reference.iter
    end
end
