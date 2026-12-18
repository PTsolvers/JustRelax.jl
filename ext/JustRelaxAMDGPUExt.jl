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

    include("../src/DYREL/adjoint/adjoint.jl")

    # Pass the pointer of a device array with a shadow to Enzyme (see `PointCall`).
    @inline annotate(x::AMDGPU.ROCDeviceArray, dx::AMDGPU.ROCDeviceArray) =
        Enzyme.DuplicatedNoNeed(pointer(x), pointer(dx))
    @inline pointer_dims(x::AMDGPU.ROCDeviceArray, ::AMDGPU.ROCDeviceArray) = size(x)
    @inline rebuild(ptr::Core.LLVMPtr{T, A}, dims::Dims{N}) where {T, A, N} =
        AMDGPU.ROCDeviceArray{T, N, A}(dims, ptr)

    # Adjoint buffers must be allocated by this module's ParallelStencil backend.
    JR.AdjointStokesArrays(::Type{ModuleBackend}, ni::Vararg{Integer, N}) where {N} =
        AdjointStokesArrays(tuple(ni...))
    JR.AdjointStokesArrays(::Type{ModuleBackend}, ni::NTuple{N, Integer}) where {N} =
        AdjointStokesArrays(ni)
    JR.AdjointStokesArrays(
        ::Type{ModuleBackend}, ni::NTuple{N, Integer}, bcs::AbstractFlowBoundaryConditions
    ) where {N} = AdjointStokesArrays(ni, periodic_dims(bcs))
    JR.AdjointStokesArrays(
        ::Type{ModuleBackend}, ni::NTuple{N, Integer}, periodic::NTuple{N, Bool}
    ) where {N} = AdjointStokesArrays(ni, periodic)
    JR.material_controls(
        ::Type{ModuleBackend}, ni::NTuple{N, Integer}, names::NTuple{M, Symbol}; nphases = nothing,
    ) where {N, M} = _material_controls(ni, names; nphases)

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
    include("../src/stokes/Stokes3D.jl")
    include("../src/variational_stokes/Stokes3D.jl")
    include("../src/DYREL/solver.jl")
    include("../src/DYREL/solver_VS.jl")
    include("../src/ext/forwarding.jl")

end

end
