module JustRelaxAMDGPUExt

using AMDGPU
using JustRelax: JustRelax
import JustRelax: PTArray, backend, AMDGPUBackendTrait, AMDGPUBackend

PTArray(::Type{AMDGPUBackend}) = ROCArray

@inline backend(::ROCArray) = AMDGPUBackendTrait()
@inline backend(::Type{<:ROCArray}) = AMDGPUBackendTrait()

module JustRelax2D

    using AMDGPU
    using ParallelStencil, ParallelStencil.FiniteDifferences2D
    using JustRelax: JustRelax
    import JustRelax: AMDGPUBackend, AMDGPUBackendTrait
    include("../src/module_imports.jl")

    const JR = JustRelax.JustRelax2D
    const ModuleBackend = AMDGPUBackend
    const ModuleTrait = AMDGPUBackendTrait
    const DeviceArray = ROCArray
    const ParticleBackend = AMDGPU.ROCBackend

    __init__() = @init_parallel_stencil(AMDGPU, Float64, 2)

    include("../src/common.jl")
    include("../src/stokes/Stokes2D.jl")
    include("../src/variational_stokes/Stokes2D.jl")
    include("../src/DYREL/solver.jl")
    include("../src/DYREL/solver_VS.jl")
    include("../src/ext/forwarding.jl")

end

module JustRelax3D

    using AMDGPU
    using ParallelStencil, ParallelStencil.FiniteDifferences3D
    using JustRelax: JustRelax
    import JustRelax: AMDGPUBackend, AMDGPUBackendTrait
    include("../src/module_imports.jl")

    const JR = JustRelax.JustRelax3D
    const ModuleBackend = AMDGPUBackend
    const ModuleTrait = AMDGPUBackendTrait
    const DeviceArray = ROCArray
    const ParticleBackend = AMDGPU.ROCBackend

    __init__() = @init_parallel_stencil(AMDGPU, Float64, 3)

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
