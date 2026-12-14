push!(LOAD_PATH, "..")

@static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    using AMDGPU
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    import CUDA
end

using Test, Suppressor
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
        V = maximum(overlap_mismatch, (stokes.V.Vx, stokes.V.Vy, stokes.V.Vz)),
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
end

finalize_global_grid(; finalize_MPI = false)
