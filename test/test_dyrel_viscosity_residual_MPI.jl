@static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    using AMDGPU
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    import CUDA
end

using Test, MPI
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

# The viscosity residual counts each overlap cell on its owner only; a residual over all held
# cells includes overlap entries that do not settle, and the plain solver then never converges.
ni = (9, 16) # global 16 × 16 with an overlap of 2
igg = IGG(init_global_grid(ni..., 1; dimx = 2, dimy = 1, dimz = 1, init_MPI = !MPI.Initialized())...)

@testset "DYREL viscosity residual on 2 ranks" begin
    @test MPI.Comm_size(MPI.COMM_WORLD) == 2
    η, _, info = powerlaw_inclusion(igg; variational = false, ni)
    @test info.converged
    # single-rank value of the sum of log η
    @test JR2K.sum_mpi((w, e) -> w ? log(e) : 0.0, JR2K.owned_cells(η), η) ≈ 200.7370692692662 rtol = 1.0e-6
end

finalize_global_grid()
