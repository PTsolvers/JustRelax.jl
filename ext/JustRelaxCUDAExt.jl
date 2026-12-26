module JustRelaxCUDAExt

using CUDA
using JustRelax: JustRelax
import JustRelax: PTArray, backend, CUDABackendTrait, CUDABackend

PTArray(::Type{CUDABackend}) = CuArray

@inline backend(::CuArray) = CUDABackendTrait()
@inline backend(::Type{<:CuArray}) = CUDABackendTrait()

# `CUDABackend` names JustRelax's backend tag, which the public constructors dispatch on.
# CUDA.jl exports a KernelAbstractions backend under the same name; the explicit imports
# in the modules below shadow it. JustPIC types carry that other one as their backend
# parameter, `ParticleBackend`.

module JustRelax2D

    using CUDA
    using ParallelStencil, ParallelStencil.FiniteDifferences2D
    using JustRelax: JustRelax
    import JustRelax: CUDABackend, CUDABackendTrait
    include("../src/module_imports.jl")

    const JR = JustRelax.JustRelax2D
    const ModuleBackend = CUDABackend
    const ModuleTrait = CUDABackendTrait
    const DeviceArray = CuArray
    const ParticleBackend = CUDA.CUDABackend

    __init__() = @init_parallel_stencil(CUDA, Float64, 2)

    include("../src/common.jl")
    include("../src/stokes/Stokes2D.jl")
    include("../src/variational_stokes/Stokes2D.jl")
    include("../src/DYREL/solver.jl")
    include("../src/DYREL/solver_VS.jl")
    include("../src/ext/forwarding.jl")

end

module JustRelax3D

    using CUDA
    using ParallelStencil, ParallelStencil.FiniteDifferences3D
    using JustRelax: JustRelax
    import JustRelax: CUDABackend, CUDABackendTrait
    include("../src/module_imports.jl")

    const JR = JustRelax.JustRelax3D
    const ModuleBackend = CUDABackend
    const ModuleTrait = CUDABackendTrait
    const DeviceArray = CuArray
    const ParticleBackend = CUDA.CUDABackend

    __init__() = @init_parallel_stencil(CUDA, Float64, 3)

    include("../src/common.jl")
    include("../src/DYREL/variational3D.jl")
    include("../src/preconditioner/fsai3D.jl")
    include("../src/preconditioner/bpx3D.jl")
    include("../src/stokes/Stokes3D.jl")
    include("../src/variational_stokes/Stokes3D.jl")
    include("../src/DYREL/solver.jl")
    include("../src/DYREL/solver_VS.jl")
    include("../src/ext/forwarding.jl")

end

end
