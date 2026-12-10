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

const TA = PTArray(backend)

# Internal kernels must come from the module initialized for the selected backend.
const JR2K = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    Base.get_extension(JustRelax, :JustRelaxAMDGPUExt).JustRelax2D
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    Base.get_extension(JustRelax, :JustRelaxCUDAExt).JustRelax2D
else
    JustRelax.JustRelax2D
end

include("helpers_powerlaw_inclusion.jl")

@testset "DYREL converges the nonlinear viscosity" begin
    init_mpi = JustRelax.MPI.Initialized() ? false : true
    igg = IGG(init_global_grid(16, 16, 1; init_MPI = init_mpi)...)
    @testset "$(variational ? "variational" : "standard") solver" for variational in (false, true)
        η, h = @suppress powerlaw_inclusion(igg; variational)
        @test maximum(abs.(h .- η) ./ η) < 1.0e-6
    end
    # With n > 1 the viscosity rises during the solve and outgrows the Gershgorin bound on the
    # pseudo-time step unless that bound is refreshed.
    @testset "$(variational ? "variational" : "standard") solver, rising viscosity" for variational in (false, true)
        η, h = @suppress powerlaw_inclusion(igg; variational, n = 3.0)
        @test maximum(abs.(h .- η) ./ η) < 1.0e-6
    end
    finalize_global_grid(; finalize_MPI = false)
end
