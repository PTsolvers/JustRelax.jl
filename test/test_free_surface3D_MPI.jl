# The free-surface stabilization and the velocity extension into the air read cells and faces next
# to a rank boundary. The fields of a decomposed run must equal those of one rank, in every copy
# of a face or cell that a rank holds.

push!(LOAD_PATH, "..")

@static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    using AMDGPU
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    import CUDA
end

using Test, Suppressor
using GeoParams
using JustRelax, JustRelax.JustRelax3D
using ParallelStencil
import JustRelax: MPI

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
    JustRelax3D
end

const N = 14 # global cells per direction

# Rock fraction of a control volume of height `h` below a sloping surface of height `H` at x = y = 0.5
rock_fraction(x, y, z, h, H) = clamp((H + 0.0837 * (x - 0.5) + 0.0613 * (y - 0.5) - z) / h + 0.5, 0.0, 1.0)

@parallel_indices (I...) function fill_phases!(A, f)
    @index A[1, I...] = 1 - f[I...]
    @index A[2, I...] = f[I...]
    return nothing
end

# Run `f(igg, grid, ϕ, ni)` on the process grid `dims` of `comm`. Returns its fields on the host
# and the global index of the first local cell minus one.
function on_grid(f, dims, comm, H)
    ni = (N - 2) .÷ dims .+ 2
    igg = IGG(init_global_grid(ni...; dimx = dims[1], dimy = dims[2], dimz = dims[3], comm, init_MPI = false, select_device = false, quiet = true)...)
    try
        grid = Geometry(ni, (1.0, 1.0, 1.0))
        (xc, yc, zc), (xv, yv, zv) = grid.xci, grid.xvi
        ϕ = RockRatio(backend, ni)
        for (A, xs, ys, zs) in (
                (ϕ.center, xc, yc, zc), (ϕ.vertex, xv, yv, zv), (ϕ.Vx, xv, yc, zc), (ϕ.Vy, xc, yv, zc),
                (ϕ.Vz, xc, yc, zv), (ϕ.xy, xv, yv, zc), (ϕ.xz, xv, yc, zv), (ϕ.yz, xc, yv, zv),
            )
            A .= PTArray(backend)([rock_fraction(x, y, z, 1 / N, H) for x in xs, y in ys, z in zs])
        end
        return f(igg, grid, ϕ, ni), igg.coords .* (ni .- 2)
    finally
        finalize_global_grid(; finalize_MPI = false)
    end
end

# Largest difference, relative to the field maximum, between the local fields of the decomposed
# run and the one-rank run.
function rank_mismatch(f, dims, H)
    reference, = on_grid(f, (1, 1, 1), MPI.COMM_SELF, H)
    fields, offset = on_grid(f, dims, MPI.COMM_WORLD, H)
    return map(fields, reference) do A, B
        ref = B[ntuple(d -> offset[d] .+ axes(A, d), 3)...]
        MPI.Allreduce(maximum(abs, A .- ref), max, MPI.COMM_WORLD) / maximum(abs, B)
    end
end

# velocity without the ghost layers, whose corners no stencil reads
function faces(stokes)
    interior(A, d) = Array(A)[ntuple(k -> k == d ? (1:size(A, k)) : (2:(size(A, k) - 1)), 3)...]
    return ntuple(d -> interior(@velocity(stokes)[d], d), 3)
end

const free_slip_bcs = VelocityBoundaryConditions(; free_slip = (left = true, right = true, front = true, back = true, top = true, bot = true), no_slip = (left = false, right = false, front = false, back = false, top = false, bot = false), periodic = (left = false, right = false, front = false, back = false, top = false, bot = false))

function extended_velocity(igg, grid, ϕ, ni)
    stokes = StokesArrays(backend, ni)
    for (d, (V, ϕV)) in enumerate(zip(@velocity(stokes), (ϕ.Vx, ϕ.Vy, ϕ.Vz)))
        xs = ntuple(k -> k == d ? grid.xvi[k] : grid.xci[k], 3)
        host = zeros(size(V))
        host[ntuple(k -> k == d ? (1:size(V, k)) : (2:(size(V, k) - 1)), 3)...] .=
            (Array(ϕV) .> 0) .* [d + x * y - z for x in xs[1], y in xs[2], z in xs[3]]
        V .= PTArray(backend)(host)
    end
    flow_bcs!(stokes, free_slip_bcs)
    update_halo!(@velocity(stokes)...)
    JR3K.extend_velocity_into_air!(stokes, ϕ, free_slip_bcs)
    return faces(stokes)
end

# A fixed number of iterations of `solver`, so that both runs stop at the same state
function solved_fields(solver, free_surface, niter)
    return function (igg, grid, ϕ, ni)
        phases = PhaseRatios(backend_JP, 2, ni)
        for f in (:center, :vertex, :xy, :xz, :yz)
            A = getfield(ϕ, f)
            @parallel (@idx size(A)) fill_phases!(getfield(phases, f), A)
        end
        material(Phase, ρ, η) = SetMaterialParams(;
            Phase, Density = ConstantDensity(; ρ), Gravity = ConstantGravity(; g = 1.0),
            CompositeRheology = CompositeRheology((LinearViscous(; η),)),
        )
        rheology = material(1, 0.0, 1.0e-2), material(2, 1.0, 1.0)
        stokes, dt = StokesArrays(backend, ni), 10.0
        ρg = ntuple(_ -> @zeros(ni...), Val(3))
        args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt)
        dr = (; free_surface, iterMax_PH = 2, iterMax_DR = niter ÷ 2 - 1, nout = 10, verbose_PH = false, verbose_DR = false)
        if solver == :solve_DYREL!
            compute_ρg!(ρg, phases, rheology, args)
            compute_viscosity!(stokes, phases, args, rheology, (-Inf, Inf))
            dyrel = DYREL(backend, stokes, rheology, phases, grid.di, dt)
            solve_DYREL!(stokes, ρg, dyrel, free_slip_bcs, phases, rheology, args, grid, dt, igg; kwargs = dr)
        else
            dyrel = DYREL(backend, stokes, rheology, phases, ϕ, grid.di, dt)
            solve_VariationalDYREL!(stokes, ρg, dyrel, free_slip_bcs, phases, ϕ, rheology, args, grid, dt, igg; air_phase = 1, dr...)
        end
        return faces(stokes)..., Array(stokes.P)
    end
end

MPI.Initialized() || MPI.Init()
const nprocs = MPI.Comm_size(MPI.COMM_WORLD)

const process_grids = [(p, q, nprocs ÷ (p * q)) for p in 1:nprocs for q in 1:nprocs if nprocs % (p * q) == 0]

@testset "3D free surface" begin
    @testset "$dims ranks" for dims in process_grids
        # the surface crosses rank boundaries along x, y and z
        @testset "velocity extension into the air, H = $H" for H in (0.5, 0.7031)
            @test maximum(rank_mismatch(extended_velocity, dims, H)) < 1.0e-12
        end
        @testset "$solver" for solver in (:solve_DYREL!, :solve_VariationalDYREL!)
            @test maximum(@suppress rank_mismatch(solved_fields(solver, true, 20), dims, 0.5)) < 1.0e-10
        end
    end
end
