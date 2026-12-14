push!(LOAD_PATH, "..")

@static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    using AMDGPU
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    import CUDA
end

using Test, Suppressor, LinearAlgebra
using JustRelax, JustRelax.JustRelax3D
using ParallelStencil

const backend = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    @init_parallel_stencil(AMDGPU, Float64, 3)
    AMDGPUBackend
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    @init_parallel_stencil(CUDA, Float64, 3)
    CUDABackend
else
    @init_parallel_stencil(Threads, Float64, 3)
    CPUBackend
end

include("../miniapps/benchmarks/stokes3D/solvi/SolVi3D.jl")

# L1 errors against the exact solution for a stiff sphere; solVi3D throws if it does not converge
function solvi3D_error(n; finalize_MPI = false)
    # model specific parameters
    Δη = 1.0e3 # viscosity ratio between inclusion and matrix
    rc = 0.4 # radius of the inclusion
    εbg = 1.0e0 # background strain rate
    lx = ly = lz = 2.0e0 # domain size

    # run model
    geometry, stokes, _ = solVi3D(;
        Δη, nx = n, ny = n, nz = n, lx, ly, lz, rc, εbg,
        init_MPI = !JustRelax.MPI.Initialized(),
        finalize_MPI,
    )

    return Li_error(geometry, stokes, Δη, εbg, rc; order = 1)
end

@testset "solvi3D" begin
    @suppress begin
        err16 = solvi3D_error(16)
        err32 = solvi3D_error(32; finalize_MPI = true)

        # the x and y directions are equivalent
        @test err32.vx ≈ err32.vy rtol = 1.0e-6
        # velocity and pressure converge toward the exact solution
        @test err32.vx < 0.08
        @test err16.vx / err32.vx > 1.5
        @test err16.vz / err32.vz > 1.5
        @test err16.p / err32.p > 1.2
    end
end
