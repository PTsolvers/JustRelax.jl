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

    using JustRelax: JustRelax
    using CUDA
    using JustPIC
    using CellArraysIndexing: @index
    using StaticArrays
    using CellArrays
    using ParallelStencil, ParallelStencil.FiniteDifferences2D
    using ImplicitGlobalGrid
    using GeoParams, LinearAlgebra, Printf
    using Statistics
    using MPI

    import JustRelax:
        IGG,
        BackendTrait,
        CPUBackendTrait,
        CUDABackendTrait,
        backend,
        CPUBackend,
        CUDABackend,
        Geometry
    import JustRelax:
        AbstractBoundaryConditions,
        TemperatureBoundaryConditions,
        AbstractFlowBoundaryConditions,
        DisplacementBoundaryConditions,
        VelocityBoundaryConditions,
        apply_dirichlet,
        apply_dirichlet!,
        isdirichlet,
        periodic_dims,
        flow_bcs_of,
        check_periodic_bcs,
        check_velocity_dirichlet,
        velocity_dirichlet,
        reject_periodic_bcs

    import JustRelax: normal_stress, shear_stress, shear_vorticity, grid_stress, unwrap
    import JustRelax: @dxi, @dx, @dy, @dz
    import JustRelax: @timed_section, solve_begin!, solve_end!, reject_timer

    import JustPIC: numphases, nphases, PhaseRatios, update_phase_ratios!, cell_index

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

    using JustRelax: JustRelax
    using CUDA
    using JustPIC
    using CellArraysIndexing: @index
    using StaticArrays
    using CellArrays
    using ParallelStencil, ParallelStencil.FiniteDifferences3D
    using ImplicitGlobalGrid
    using GeoParams, LinearAlgebra, Printf
    using Statistics
    using MPI

    import JustRelax:
        IGG,
        BackendTrait,
        CPUBackendTrait,
        CUDABackendTrait,
        backend,
        CPUBackend,
        CUDABackend,
        Geometry
    import JustRelax:
        AbstractBoundaryConditions,
        TemperatureBoundaryConditions,
        AbstractFlowBoundaryConditions,
        DisplacementBoundaryConditions,
        VelocityBoundaryConditions,
        apply_dirichlet,
        apply_dirichlet!,
        isdirichlet,
        periodic_dims,
        flow_bcs_of,
        check_periodic_bcs,
        check_velocity_dirichlet,
        velocity_dirichlet,
        reject_periodic_bcs

    import JustRelax: normal_stress, shear_stress, shear_vorticity, grid_stress, unwrap
    import JustRelax: @dxi, @dx, @dy, @dz
    import JustRelax: @timed_section, solve_begin!, solve_end!, reject_timer

    import JustPIC: numphases, nphases, PhaseRatios, update_phase_ratios!, cell_index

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
