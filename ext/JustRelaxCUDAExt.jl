module JustRelaxCUDAExt

using CUDA
using JustRelax: JustRelax
import JustRelax: PTArray, backend, CUDABackendTrait, CUDABackend

PTArray(::Type{CUDABackend}) = CuArray

@inline backend(::CuArray) = CUDABackendTrait()
@inline backend(::Type{<:CuArray}) = CUDABackendTrait()

# shortcut: since CUDA 6.6, throw paths break GPU compilation of Enzyme-differentiated kernels
# (Enzyme.jl#4154), and `Int(n)` in GeoParams.fastpow can throw. Remove once Enzyme is fixed.
import GeoParams
CUDA.@device_override @inline GeoParams.fastpow(x::Number, n::AbstractFloat) =
    isinteger(n) ? x^unsafe_trunc(Int, n) : (x > 0 ? exp(log(x) * n) : x^n)
# Same for CellArraysIndexing's per-access storage-layout check (throws DimensionMismatch);
# the layout is validated when the CellArray is constructed.
import CellArrays, CellArraysIndexing
CUDA.@device_override @inline CellArraysIndexing._check_cell_storage(::CellArrays.CellArray, index) =
    nothing
# Same for `sincosd`'s DomainError on infinite angles. Separate sin and cos: CUDA's device
# `sincos` writes through pointers that Enzyme cannot differentiate.
CUDA.@device_override @inline function JustRelax.kernel_sincosd(x)
    r = deg2rad(x)
    return sin(r), cos(r)
end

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

    function __init__()
        @init_parallel_stencil(CUDA, Float64, 2)
        # Enzyme accumulates shadows atomically on GPU targets. In a function it does not inline,
        # the shadow of a by-reference argument is the caller's stack memory, where PTX has no
        # atomics (CUDA error 717), so Enzyme has to inline everything before differentiating.
        Enzyme.API.inlineall!(true)
        return nothing
    end

    include("../src/common.jl")
    include("../src/stokes/Stokes2D.jl")
    include("../src/variational_stokes/Stokes2D.jl")
    include("../src/DYREL/solver.jl")
    include("../src/DYREL/solver_VS.jl")
    include("../src/ext/forwarding.jl")

    include("../src/DYREL/adjoint/adjoint.jl")

    # Pass the pointer of a device array with a shadow to Enzyme (see `PointCall`).
    @inline annotate(x::CUDA.CuDeviceArray, dx::CUDA.CuDeviceArray) =
        Enzyme.DuplicatedNoNeed(pointer(x), pointer(dx))
    @inline pointer_dims(x::CUDA.CuDeviceArray, ::CUDA.CuDeviceArray) = size(x)
    @inline rebuild(ptr::Core.LLVMPtr{T, A}, dims::Dims{N}) where {T, A, N} =
        CUDA.CuDeviceArray{T, N, A}(ptr, dims)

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
    include("../src/stokes/Stokes3D.jl")
    include("../src/variational_stokes/Stokes3D.jl")
    include("../src/DYREL/solver.jl")
    include("../src/DYREL/solver_VS.jl")
    include("../src/ext/forwarding.jl")

end

end
