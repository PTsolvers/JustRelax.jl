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
using JustRelax, JustRelax.JustRelax2D
using ParallelStencil
import JustRelax: MPI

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
    JustRelax2D
end

const N = 34 # global cells per direction

# Rock fraction of a control volume of height `h` below a sloping surface of height `H` at x = 0.5
rock_fraction(x, y, h, H) = clamp((H + 0.2137 * (x - 0.5) - y) / h + 0.5, 0.0, 1.0)

@parallel_indices (I...) function fill_phases!(A, f)
    @index A[1, I...] = 1 - f[I...]
    @index A[2, I...] = f[I...]
    return nothing
end

# Run `f(igg, grid, ϕ, ni)` on the process grid `dims` of `comm`. Returns its fields on the host
# and the global index of the first local cell minus one.
function on_grid(f, dims, comm, H)
    ni = (N - 2) .÷ dims .+ 2
    igg = IGG(init_global_grid(ni..., 1; dimx = dims[1], dimy = dims[2], dimz = 1, comm, init_MPI = false, select_device = false, quiet = true)...)
    try
        grid = Geometry(ni, (1.0, 1.0))
        (xc, yc), (xv, yv) = grid.xci, grid.xvi
        ϕ = RockRatio(backend, ni)
        for (A, xs, ys) in ((ϕ.center, xc, yc), (ϕ.vertex, xv, yv), (ϕ.Vx, xv, yc), (ϕ.Vy, xc, yv))
            A .= PTArray(backend)([rock_fraction(x, y, 1 / N, H) for x in xs, y in ys])
        end
        return f(igg, grid, ϕ, ni), igg.coords[1:2] .* (ni .- 2)
    finally
        finalize_global_grid(; finalize_MPI = false)
    end
end

# Largest difference, relative to the field maximum, between the local fields of the decomposed
# run and the one-rank run.
function rank_mismatch(f, dims, H)
    reference, = on_grid(f, (1, 1), MPI.COMM_SELF, H)
    fields, offset = on_grid(f, dims, MPI.COMM_WORLD, H)
    return map(fields, reference) do A, B
        ref = B[offset[1] .+ axes(A, 1), offset[2] .+ axes(A, 2)]
        MPI.Allreduce(maximum(abs, A .- ref), max, MPI.COMM_WORLD) / maximum(abs, B)
    end
end

# velocity without the ghost layers, whose corners no stencil reads
faces(stokes) = Array(stokes.V.Vx)[:, 2:(end - 1)], Array(stokes.V.Vy)[2:(end - 1), :]

const free_slip_bcs = VelocityBoundaryConditions(; free_slip = (left = true, right = true, top = true, bot = true))

function extended_velocity(igg, grid, ϕ, ni)
    (xc, yc), (xv, yv) = grid.xci, grid.xvi
    stokes = StokesArrays(backend, ni)
    Vx, Vy = zeros(size(stokes.V.Vx)), zeros(size(stokes.V.Vy))
    Vx[:, 2:(end - 1)] .= (Array(ϕ.Vx) .> 0) .* [1 + x * y for x in xv, y in yc]
    Vy[2:(end - 1), :] .= (Array(ϕ.Vy) .> 0) .* [1 + x - y for x in xc, y in yv]
    stokes.V.Vx .= PTArray(backend)(Vx)
    stokes.V.Vy .= PTArray(backend)(Vy)
    flow_bcs!(stokes, free_slip_bcs)
    update_halo!(@velocity(stokes)...)
    JR2K.extend_velocity_into_air!(stokes, ϕ, free_slip_bcs)
    return faces(stokes)
end

# A fixed number of iterations of `solver`, so that both runs stop at the same state. Four PH
# passes, so that the free-surface runs also apply the secant correction of the mean pressure.
function solved_fields(solver, free_surface, niter)
    return function (igg, grid, ϕ, ni)
        phases = PhaseRatios(backend_JP, 2, ni)
        @parallel (@idx ni) fill_phases!(phases.center, ϕ.center)
        @parallel (@idx ni .+ 1) fill_phases!(phases.vertex, ϕ.vertex)
        material(Phase, ρ, η) = SetMaterialParams(;
            Phase, Density = ConstantDensity(; ρ), Gravity = ConstantGravity(; g = 1.0),
            CompositeRheology = CompositeRheology((LinearViscous(; η),)),
        )
        rheology = material(1, 0.0, 1.0e-2), material(2, 1.0, 1.0)
        stokes, dt = StokesArrays(backend, ni), 10.0
        ρg = @zeros(ni...), @zeros(ni...)
        args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt)
        dr = (; free_surface, iterMax_PH = 4, iterMax_DR = niter ÷ 4 - 1, nout = 10, verbose_PH = false, verbose_DR = false)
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

@testset "2D free surface" begin
    @testset "$dims ranks" for dims in [(p, nprocs ÷ p) for p in 1:nprocs if nprocs % p == 0]
        # the surface crosses rank boundaries along x and y
        @testset "velocity extension into the air, H = $H" for H in (0.27, 0.5, 0.7031)
            @test maximum(rank_mismatch(extended_velocity, dims, H)) < 1.0e-12
        end
        @testset "$solver, free_surface = $free_surface, H = $H" for solver in (:solve_DYREL!, :solve_VariationalDYREL!), (free_surface, H) in ((false, 0.5), (true, 0.5), (true, 0.7031))
            @test maximum(@suppress rank_mismatch(solved_fields(solver, free_surface, 80), dims, H)) < 1.0e-10
        end
    end
end
