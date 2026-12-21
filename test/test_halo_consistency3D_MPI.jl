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
import JustRelax: ImplicitGlobalGrid, MPI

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

# Largest difference between the entries this rank shares with its lower neighbor along each
# split dimension and that neighbor's copies of them; zero when every overlap entry agrees.
function overlap_mismatch(A_device)
    A = Array(A_device)
    gg = ImplicitGlobalGrid.global_grid()
    mismatch = 0.0
    for d in 1:ndims(A)
        gg.dims[d] > 1 || continue
        nshared = gg.overlaps[d] + size(A, d) - gg.nxyz[d]
        lower, upper = gg.neighbors[1, d], gg.neighbors[2, d]
        n = size(A, d)
        sendbuf = collect(selectdim(A, d, (n - nshared + 1):n))
        recvbuf = similar(sendbuf)
        MPI.Sendrecv!(sendbuf, recvbuf, gg.comm; dest = upper, source = lower)
        if lower != MPI.PROC_NULL
            mine = selectdim(A, d, 1:nshared)
            mismatch = max(mismatch, maximum(abs.(mine .- recvbuf)))
        end
    end
    return MPI.Allreduce(mismatch, max, gg.comm)
end

# Largest overlap mismatch of the velocities, without the domain edges where the ghost layers of
# two walls meet: no stencil reads them, and the ranks fill them in different orders.
function velocity_overlap_mismatch(stokes)
    ni = size(stokes.P)
    neighbors = ImplicitGlobalGrid.global_grid().neighbors
    is_wall(d, i, n) = (i == 1 && neighbors[1, d] == MPI.PROC_NULL) || (i == n && neighbors[2, d] == MPI.PROC_NULL)
    return maximum((stokes.V.Vx, stokes.V.Vy, stokes.V.Vz)) do V
        A = Array(V)
        for I in CartesianIndices(A)
            nghost = count(d -> size(A, d) == ni[d] + 2 && is_wall(d, I[d], size(A, d)), 1:3)
            nghost ≥ 2 && (A[I] = 0)
        end
        overlap_mismatch(A)
    end
end

# Viscous flow from `solve!` with bulk and shear moduli, under a viscosity that varies across the
# seams between ranks, so a one-sided edge average of it at a rank edge differs.
function linear_stokes_overlap_mismatch(ni)
    li = 1.0, 1.0, 1.0
    grid = Geometry(ni, li; origin = (0.0, 0.0, 0.0))
    xc, yc, zc = Array.(grid.xci)
    stokes = StokesArrays(backend, ni)
    stokes.viscosity.η .= PTArray(backend)([exp(x + 2y + 3z) for x in xc, y in yc, z in zc])
    ρg = @zeros(ni...), @zeros(ni...), PTArray(backend)([cospi(2x) * cospi(2y) for x in xc, y in yc, _ in zc])
    G = @fill(Inf, ni...)
    K = @fill(Inf, ni...)
    pt_stokes = PTStokesCoeffs(li, grid.di.center)
    free_slip = (left = true, right = true, front = true, back = true, top = true, bot = true)
    flow_bcs = VelocityBoundaryConditions(; free_slip, no_slip = map(_ -> false, free_slip))
    solve!(
        stokes, pt_stokes, grid, flow_bcs, ρg, K, G, 1.0, igg;
        kwargs = (; iterMax = 100, nout = 50, verbose = false, allow_unconverged = true),
    )
    return (
        τ = maximum(overlap_mismatch, (stokes.τ.yz, stokes.τ.xz, stokes.τ.xy)),
        V = velocity_overlap_mismatch(stokes),
    )
end

@parallel_indices (i, j, k) function set_phase!(phases, x, y, z, f)
    p = f(x[i], y[j], z[k])
    for q in 1:3
        @index phases[q, i, j, k] = q == p ? 1.0 : 0.0
    end
    return nothing
end

function set_phases!(phase_ratios, grid, f)
    c, v = grid.xci, grid.xvi
    for (A, x) in (
            (phase_ratios.center, c), (phase_ratios.vertex, v),
            (phase_ratios.Vx, (v[1], c[2], c[3])), (phase_ratios.Vy, (c[1], v[2], c[3])), (phase_ratios.Vz, (c[1], c[2], v[3])),
            (phase_ratios.yz, (c[1], v[2], v[3])), (phase_ratios.xz, (v[1], c[2], v[3])), (phase_ratios.xy, (v[1], v[2], c[3])),
        )
        @parallel (@idx size(A)) set_phase!(A, x..., f)
    end
    return nothing
end

# A dense sphere sinking in a viscous host, below an air layer (phase 3) when `air`, from 400
# DYREL iterations. The sphere straddles the seams between ranks, so every bound and every
# free-surface term that a rank evaluates one-sided at its edge differs from the neighbor's.
function dyrel_overlap_mismatch(ni; air, free_surface = false)
    grid = Geometry(ni, (1.0, 1.0, 1.0); origin = (0.0, 0.0, 0.0))
    stokes = StokesArrays(backend, ni)
    ρg = @zeros(ni...), @zeros(ni...), @zeros(ni...)
    free_slip = (left = true, right = true, front = true, back = true, top = true, bot = true)
    flow_bcs = VelocityBoundaryConditions(; free_slip, no_slip = map(_ -> false, free_slip))
    phase(x, y, z) = (air && z > 0.83) ? 3 : ((x - 0.5)^2 + (y - 0.45)^2 + (z - 0.45)^2 ≤ 0.15^2 ? 2 : 1)
    rheology = ntuple(3) do p
        el = ConstantElasticity(; G = 1.0, Kb = 1.0e6)
        SetMaterialParams(;
            Phase = p,
            Density = ConstantDensity(; ρ = (1.0, 2.0, 0.0)[p]),
            Gravity = ConstantGravity(; g = 1.0),
            Elasticity = el,
            CompositeRheology = CompositeRheology((LinearViscous(; η = (1.0, 10.0, 1.0e-2)[p]), el)),
        )
    end
    phase_ratios = PhaseRatios(backend_JP, 3, ni)
    set_phases!(phase_ratios, grid, phase)
    dt = 1.0
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt)
    compute_ρg!(ρg[3], phase_ratios, rheology, args)
    compute_viscosity!(stokes, phase_ratios, args, rheology, (-Inf, Inf))
    kwargs = (;
        verbose_PH = false, verbose_DR = false, iterMax = 400, total_iterMax = 400,
        nout = 100, linear_viscosity = true, allow_unconverged = true,
    )
    if air
        ϕ = RockRatio(backend, ni)
        update_rock_ratio!(ϕ, phase_ratios, 3)
        dyrel = DYREL(backend, stokes, rheology, phase_ratios, ϕ, grid.di, dt; ϵ = 1.0e-8)
        solve_VariationalDYREL!(
            stokes, ρg, dyrel, flow_bcs, phase_ratios, ϕ, rheology, args, grid, dt, igg;
            kwargs..., air_phase = 3, free_surface,
        )
    else
        dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, dt; ϵ = 1.0e-8)
        solve_DYREL!(stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, dt, igg; kwargs..., free_surface)
    end
    return (
        D = maximum(overlap_mismatch, (dyrel.Dx, dyrel.Dy, dyrel.Dz, dyrel.λmaxVx, dyrel.λmaxVy, dyrel.λmaxVz)),
        V = velocity_overlap_mismatch(stokes),
        Vmax = maximum(abs, Array(stokes.V.Vz)),
    )
end

const ni = 8, 8, 8
const igg = IGG(
    init_global_grid(
        ni...; init_MPI = JustRelax.MPI.Initialized() ? false : true, select_device = false
    )...,
)

@testset "Overlap copies agree across ranks, 3D" begin
    mismatch = @suppress linear_stokes_overlap_mismatch(ni)
    @test mismatch.τ < 1.0e-12
    @test mismatch.V < 1.0e-12
    for air in (false, true), free_surface in (false, true)
        dyrel = @suppress dyrel_overlap_mismatch(ni; air, free_surface)
        @test isfinite(dyrel.Vmax) && dyrel.Vmax > 0
        @test dyrel.D < 1.0e-12
        @test dyrel.V < 1.0e-12 * dyrel.Vmax
    end
end

finalize_global_grid(; finalize_MPI = false)
