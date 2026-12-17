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
using MPI
using Statistics

import JustRelax.JustRelax2D as JR2D

# `CUDABackend` names JustRelax's backend tag, which the public constructors dispatch on.
# CUDA.jl exports a KernelAbstractions backend under the same name; the explicit import
# below shadows it. JustPIC types carry that other one as their backend parameter, so
# their signatures spell it `CUDA.CUDABackend`.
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

function __init__()
    @init_parallel_stencil(CUDA, Float64, 2)
    # Enzyme accumulates shadows atomically on GPU targets. In a function it does not inline,
    # the shadow of a by-reference argument is the caller's stack memory, where PTX has no
    # atomics (CUDA error 717), so Enzyme has to inline everything before differentiating.
    Enzyme.API.inlineall!(true)
    return nothing
end

include("../../common.jl")
include("../../stokes/Stokes2D.jl")
include("../../variational_stokes/Stokes2D.jl")
include("../../DYREL/solver.jl")
include("../../DYREL/solver_VS.jl")

# The forward and adjoint DYREL implementations are separate so Enzyme only has
# to differentiate pointwise stencil operations.  Load the adjoint path here as
# well as in the CPU module; backend-specific allocation methods live below.
include("../../DYREL/adjoint/adjoint_solver_utils.jl")
include("../../DYREL/adjoint/adjoint_linear_solver.jl")
include("../../DYREL/adjoint/Enzyme_pointwise.jl")
include("../../DYREL/adjoint/Enzyme_kernels.jl")
include("../../DYREL/adjoint/Enzyme_boundary_kernel.jl")
include("../../DYREL/adjoint/Enzyme_gradients_kernels.jl")
include("../../DYREL/adjoint/sensitivity_utils.jl")
include("../../DYREL/adjoint/sensitivities_adjoint.jl")
include("../../DYREL/adjoint/objective_function.jl")
include("../../DYREL/adjoint/solver_adjoint.jl")

# Pass the pointer of a device array with a shadow to Enzyme (see `PointCall`).
@inline annotate(x::CUDA.CuDeviceArray, dx::CUDA.CuDeviceArray) =
    Enzyme.DuplicatedNoNeed(pointer(x), pointer(dx))
@inline pointer_dims(x::CUDA.CuDeviceArray, ::CUDA.CuDeviceArray) = size(x)
@inline rebuild(ptr::Core.LLVMPtr{T, A}, dims::Dims{N}) where {T, A, N} =
    CUDA.CuDeviceArray{T, N, A}(ptr, dims)

function JR2D.apply_free_surface_diagonal!(Dy::CuArray, λmaxVy::CuArray, ρgy::CuArray, di_center, dt, periodic = (false, false))
    return apply_free_surface_diagonal!(Dy, λmaxVy, ρgy, di_center, dt, periodic)
end

# Types
# Adjoint buffers must be allocated by this module's ParallelStencil backend.
function JR2D.AdjointStokesArrays(::Type{CUDABackend}, ni::Vararg{Integer, N}) where {N}
    return AdjointStokesArrays(tuple(ni...))
end

function JR2D.AdjointStokesArrays(::Type{CUDABackend}, ni::NTuple{N, Integer}) where {N}
    return AdjointStokesArrays(ni)
end

function JR2D.AdjointStokesArrays(
        ::Type{CUDABackend}, ni::NTuple{N, Integer}, bcs::AbstractFlowBoundaryConditions
    ) where {N}
    return AdjointStokesArrays(ni, periodic_dims(bcs))
end

function JR2D.AdjointStokesArrays(
        ::Type{CUDABackend}, ni::NTuple{N, Integer}, periodic::NTuple{N, Bool}
    ) where {N}
    return AdjointStokesArrays(ni, periodic)
end

function JR2D.material_controls(
        ::Type{CUDABackend}, ni::NTuple{N, Integer}, names::NTuple{M, Symbol};
        nphases = nothing,
    ) where {N, M}
    return _material_controls(ni, names; nphases)
end

function JR2D.StokesArrays(::Type{CUDABackend}, ni::NTuple{N, Integer}) where {N}
    return StokesArrays(ni)
end

function JR2D.StokesArrays(
        ::Type{CUDABackend}, ni::NTuple{N, Integer}, bcs::JustRelax.AbstractFlowBoundaryConditions
    ) where {N}
    return StokesArrays(ni, bcs)
end

function JR2D.DYREL(::Type{CUDABackend}, ni::NTuple{N, Integer}, periodic::NTuple{N, Bool} = ntuple(_ -> false, Val(N)); ϵ = 1.0e-6, ϵ_vel = 1.0e-6, CFL = 0.99, c_fact = 0.5, γfact = 20.0, global_penalty = true) where {N}
    return DYREL(ni, periodic; ϵ = ϵ, ϵ_vel = ϵ_vel, CFL = CFL, c_fact = c_fact, γfact = γfact, global_penalty = global_penalty)
end

function JR2D.DYREL(::Type{CUDABackend}, nx::Integer, ny::Integer; ϵ = 1.0e-6, ϵ_vel = 1.0e-6, CFL = 0.99, c_fact = 0.5, γfact = 20.0, global_penalty = true)
    return DYREL((nx, ny); ϵ = ϵ, ϵ_vel = ϵ_vel, CFL = CFL, c_fact = c_fact, γfact = γfact, global_penalty = global_penalty)
end

function JR2D.DYREL(::Type{CUDABackend}, stokes::JustRelax.StokesArrays, rheology, phase_ratios, di, dt; ϵ = 1.0e-6, ϵ_vel = 1.0e-6, CFL = 0.99, c_fact = 0.5, γfact = 20.0, global_penalty = true)
    return DYREL(stokes, rheology, phase_ratios, di, dt; ϵ = ϵ, ϵ_vel = ϵ_vel, CFL = CFL, c_fact = c_fact, γfact = γfact, global_penalty = global_penalty)
end

function JR2D.DYREL(::Type{CUDABackend}, stokes::JustRelax.StokesArrays, rheology, phase_ratios, ϕ::JustRelax.RockRatio, di, dt; ϵ = 1.0e-6, ϵ_vel = 1.0e-6, CFL = 0.99, c_fact = 0.5, γfact = 20.0, global_penalty = true)
    return DYREL(stokes, rheology, phase_ratios, ϕ, di, dt; ϵ = ϵ, ϵ_vel = ϵ_vel, CFL = CFL, c_fact = c_fact, γfact = γfact, global_penalty = global_penalty)
end

function JR2D.update_α_β!(βVx::CuArray, βVy, αVx, αVy, dτVx, dτVy, cVx, cVy)
    return update_α_β!(βVx, βVy, αVx, αVy, dτVx, dτVy, cVx, cVy)
end

function JR2D.update_α_β!(dyrel::JustRelax.DYREL{<:CuArray})
    return update_α_β!(dyrel)
end

function JR2D.update_dτV_α_β!(dτVx::CuArray, dτVy, βVx, βVy, αVx, αVy, cVx, cVy, λmaxVx, λmaxVy, CFL_v)
    return update_dτV_α_β!(dτVx, dτVy, βVx, βVy, αVx, αVy, cVx, cVy, λmaxVx, λmaxVy, CFL_v)
end

function JR2D.update_dτV_α_β!(dyrel::JustRelax.DYREL{<:CuArray})
    return update_dτV_α_β!(dyrel)
end

function JR2D.ThermalArrays(::Type{CUDABackend}, ni::NTuple{N, Number}) where {N}
    return ThermalArrays(ni...)
end

function JR2D.ThermalArrays(::Type{CUDABackend}, ni::Vararg{Number, N}) where {N}
    return ThermalArrays(ni...)
end

function JR2D.WENO5(::Type{CUDABackend}, method::Val{T}, ni::NTuple{N, Integer}) where {N, T}
    return WENO5(method, tuple(ni...))
end

function JR2D.RockRatio(::Type{CUDABackend}, ni::NTuple{N, Integer}) where {N}
    return RockRatio(ni...)
end

function JR2D.RockRatio(::Type{CUDABackend}, ni::Vararg{Integer, N}) where {N}
    return RockRatio(ni...)
end

function JR2D.PTThermalCoeffs(
        ::Type{CUDABackend}, K, ρCp, dt, di::NTuple, li::NTuple; ϵ = 1.0e-8, CFL = 0.9 / √3
    )
    return PTThermalCoeffs(K, ρCp, dt, di, li; ϵ = ϵ, CFL = CFL)
end

function JR2D.PTThermalCoeffs(
        ::Type{CUDABackend},
        rheology,
        phase_ratios,
        args,
        dt,
        ni,
        di::NTuple{nDim, T},
        li::NTuple{nDim, Any};
        ϵ = 1.0e-8,
        CFL = 0.9 / √3,
    ) where {nDim, T}
    return PTThermalCoeffs(rheology, phase_ratios, args, dt, ni, di, li; ϵ = ϵ, CFL = CFL)
end

function JR2D.PTThermalCoeffs(
        ::Type{CUDABackend},
        rheology::MaterialParams,
        args,
        dt,
        ni,
        di::NTuple,
        li::NTuple;
        ϵ = 1.0e-8,
        CFL = 0.9 / √3,
    )
    return PTThermalCoeffs(rheology, args, dt, ni, di, li; ϵ = ϵ, CFL = CFL)
end

function JR2D.update_thermal_coeffs!(
        pt_thermal::JustRelax.PTThermalCoeffs{T, <:CuArray}, rheology, phase_ratios, args, dt
    ) where {T}
    ni = size(pt_thermal.dτ_ρ)
    @parallel (@idx ni) compute_pt_thermal_arrays!(
        pt_thermal.θr_dτ,
        pt_thermal.dτ_ρ,
        rheology,
        phase_ratios.center,
        args,
        pt_thermal.max_lxyz,
        pt_thermal.Vpdτ,
        inv(dt),
    )
    return nothing
end

function JR2D.update_thermal_coeffs!(
        pt_thermal::JustRelax.PTThermalCoeffs{T, <:CuArray}, rheology, args, dt
    ) where {T}
    ni = size(pt_thermal.dτ_ρ)
    @parallel (@idx ni) compute_pt_thermal_arrays!(
        pt_thermal.θr_dτ,
        pt_thermal.dτ_ρ,
        rheology,
        args,
        pt_thermal.max_lxyz,
        pt_thermal.Vpdτ,
        inv(dt),
    )
    return nothing
end

function JR2D.update_thermal_coeffs!(
        pt_thermal::JustRelax.PTThermalCoeffs{T, <:CuArray}, rheology, ::Nothing, args, dt
    ) where {T}
    ni = size(pt_thermal.dτ_ρ)
    @parallel (@idx ni) compute_pt_thermal_arrays!(
        pt_thermal.θr_dτ,
        pt_thermal.dτ_ρ,
        rheology,
        args,
        pt_thermal.max_lxyz,
        pt_thermal.Vpdτ,
        inv(dt),
    )
    return nothing
end

function JR2D.PrincipalStress(backend::Type{CUDABackend}, ni::NTuple{N, Integer}) where {N}
    return PrincipalStress(ni)
end

function JR2D.compute_principal_stresses(backend::Type{CUDABackend}, stokes::JustRelax.StokesArrays)
    ni = size(stokes.P)
    σ = JR2D.PrincipalStress(backend, ni)
    compute_principal_stresses!(stokes, σ)
    return σ
end

function JR2D.compute_principal_stresses!(stokes, σ::JustRelax.PrincipalStress{<:CuArray})
    ni = size(stokes.P)
    @parallel (@idx ni) principal_stresses_eigen!(σ, @stress_center(stokes)...)
    return nothing
end

# Boundary conditions
function JR2D.flow_bcs!(
        ::CUDABackendTrait, stokes::JustRelax.StokesArrays, bcs::VelocityBoundaryConditions
    )
    return _flow_bcs!(bcs, @velocity(stokes))
end

function flow_bcs!(
        ::CUDABackendTrait, stokes::JustRelax.StokesArrays, bcs::VelocityBoundaryConditions
    )
    return _flow_bcs!(bcs, @velocity(stokes))
end

function JR2D.flow_bcs!(
        ::CUDABackendTrait, stokes::JustRelax.StokesArrays, bcs::DisplacementBoundaryConditions
    )
    return _flow_bcs!(bcs, @displacement(stokes))
end

function flow_bcs!(
        ::CUDABackendTrait, stokes::JustRelax.StokesArrays, bcs::DisplacementBoundaryConditions
    )
    return _flow_bcs!(bcs, @displacement(stokes))
end

function JR2D.thermal_bcs!(::CUDABackendTrait, thermal::JustRelax.ThermalArrays, bcs)
    return thermal_bcs!(thermal.T, bcs)
end

function thermal_bcs!(::CUDABackendTrait, thermal::JustRelax.ThermalArrays, bcs)
    return thermal_bcs!(thermal.T, bcs)
end

function JR2D.pureshear_bc!(
        ::CUDABackendTrait, stokes::JustRelax.StokesArrays, xci, xvi, εbg
    )
    return _pureshear_bc!(stokes, xci, xvi, εbg)
end

function pureshear_bc!(::CUDABackendTrait, stokes::JustRelax.StokesArrays, xci, xvi, εbg)
    return _pureshear_bc!(stokes, xci, xvi, εbg)
end

function JR2D.simpleshear_bc!(
        ::CUDABackendTrait, stokes::JustRelax.StokesArrays, xci, xvi, γbg
    )
    return _simpleshear_bc!(stokes, xci, xvi, γbg)
end

function simpleshear_bc!(::CUDABackendTrait, stokes::JustRelax.StokesArrays, xci, xvi, γbg)
    return _simpleshear_bc!(stokes, xci, xvi, γbg)
end

# Rheology

## viscosity

function JR2D.compute_viscosity!(::CUDABackendTrait, stokes, ν, args, rheology, cutoff, fn_viscosity::F) where {F}
    return _compute_viscosity!(stokes, ν, args, rheology, cutoff, fn_viscosity)
end

function JR2D.compute_viscosity!(
        ::CUDABackendTrait, stokes, ν, phase_ratios, args, rheology, cutoff, fn_viscosity::F
    ) where {F}
    return _compute_viscosity!(stokes, ν, phase_ratios, args, rheology, cutoff, fn_viscosity)
end

function JR2D.compute_viscosity!(
        ::CUDABackendTrait, stokes, ν, phase_ratios, args, rheology, air_phase, cutoff, fn_viscosity::F
    ) where {F}
    return _compute_viscosity!(stokes, ν, phase_ratios, args, rheology, air_phase, cutoff, fn_viscosity)
end

function JR2D.compute_viscosity!(
        ::CUDABackendTrait, stokes, ν, phase_ratios, ϕ::JustRelax.RockRatio, args, rheology, air_phase, cutoff, fn_viscosity::F
    ) where {F}
    return _compute_viscosity!(stokes, ν, phase_ratios, ϕ, args, rheology, air_phase, cutoff, fn_viscosity)
end

function compute_viscosity!(::CUDABackendTrait, stokes, ν, args, rheology, cutoff, fn_viscosity::F) where {F}
    return _compute_viscosity!(stokes, ν, args, rheology, cutoff, fn_viscosity)
end

function compute_viscosity!(
        ::CUDABackendTrait, stokes, ν, phase_ratios, args, rheology, air_phase, cutoff, fn_viscosity::F
    ) where {F}
    return _compute_viscosity!(stokes, ν, phase_ratios, args, rheology, air_phase, cutoff, fn_viscosity)
end

function compute_viscosity!(
        ::CUDABackendTrait, stokes, ν, phase_ratios, ϕ::JustRelax.RockRatio, args, rheology, air_phase, cutoff, fn_viscosity::F
    ) where {F}
    return _compute_viscosity!(stokes, ν, phase_ratios, ϕ, args, rheology, air_phase, cutoff, fn_viscosity)
end

## Stress
function JR2D.tensor_invariant!(::CUDABackendTrait, A::JustRelax.SymmetricTensor)
    return _tensor_invariant!(A)
end

function JR2D.accumulate_tensor!(::CUDABackendTrait, II, A::JustRelax.SymmetricTensor, dt)
    return _accumulate_tensor!(II, A, dt)
end

function accumulate_tensor!(::CUDABackendTrait, II, A::JustRelax.SymmetricTensor, dt)
    return _accumulate_tensor!(II, A, dt)
end

function JR2D.accumulate_vol!(::CUDABackendTrait, EVol_pl, ε_vol_pl, dt)
    return _accumulate_vol!(EVol_pl, ε_vol_pl, dt)
end

function accumulate_vol!(::CUDABackendTrait, EVol_pl, ε_vol_pl, dt)
    return _accumulate_vol!(EVol_pl, ε_vol_pl, dt)
end

## Buoyancy forces
function JR2D.compute_ρg!(ρg::Union{CuArray, NTuple{N, CuArray}}, rheology, args) where {N}
    return compute_ρg!(ρg, rheology, args)
end

function JR2D.compute_ρg!(
        ρg::Union{CuArray, NTuple{N, CuArray}},
        phase_ratios::JustPIC.PhaseRatios,
        rheology,
        args;
        air_phase::Integer = 0,
    ) where {N}
    return compute_ρg!(ρg, phase_ratios, rheology, args; air_phase)
end

## Melt fraction
function JR2D.compute_melt_fraction!(ϕ::CuArray, rheology, args)
    return compute_melt_fraction!(ϕ, rheology, args)
end

function JR2D.compute_melt_fraction!(
        ϕ::CuArray, phase_ratios::JustPIC.PhaseRatios, rheology, args
    )
    return compute_melt_fraction!(ϕ, phase_ratios, rheology, args)
end

function JR2D.compute_melt_fraction!(
        ϕ::CuArray, dϕdT, phase_ratios::JustPIC.PhaseRatios, rheology, args
    )
    return compute_melt_fraction!(ϕ, dϕdT, phase_ratios, rheology, args)
end

function JR2D.compute_melt_fraction_derivative!(dϕdT::CuArray, rheology, args)
    return compute_melt_fraction_derivative!(dϕdT, rheology, args)
end

function JR2D.compute_melt_fraction_derivative!(
        dϕdT::CuArray, phase_ratios::JustPIC.PhaseRatios, rheology, args
    )
    return compute_melt_fraction_derivative!(dϕdT, phase_ratios, rheology, args)
end

## Solubility
function JR2D.compute_dissolved_volatiles!(
        mH2O::CuArray, mCO2, phase_ratios::JustPIC.PhaseRatios, rheology, args
    )
    return compute_dissolved_volatiles!(mH2O, mCO2, phase_ratios, rheology, args)
end

function JR2D.shear2center!(::CUDABackendTrait, A::JustRelax.SymmetricTensor)
    _shear2center!(A)
    return nothing
end

function shear2center!(::CUDABackendTrait, A::JustRelax.SymmetricTensor)
    _shear2center!(A)
    return nothing
end

function JR2D.vertex2center!(
        center::T,
        vertex::T;
        ghost_x::Bool = false,
        ghost_y::Bool = false,
        ghost_z::Bool = false,
        periodic_x::Bool = false,
        periodic_y::Bool = false,
        periodic_z::Bool = false,
    ) where {T <: CuArray}
    return vertex2center!(center, vertex; ghost_x, ghost_y, ghost_z, periodic_x, periodic_y, periodic_z)
end

function JR2D.center2vertex!(vertex::T, center::T) where {T <: CuArray}
    return center2vertex!(vertex, center)
end

function JR2D.center2vertex!(
        vertex_yz::T, vertex_xz::T, vertex_xy::T, center_yz::T, center_xz::T, center_xy::T
    ) where {T <: CuArray}
    center2vertex!(vertex_yz, vertex_xz, vertex_xy, center_yz, center_xz, center_xy)
    return nothing
end

function JR2D.velocity2center!(Vx_c::T, Vy_c::T, Vx::T, Vy::T) where {T <: CuArray}
    velocity2center!(Vx_c, Vy_c, Vx, Vy)
    return nothing
end

function JR2D.velocity2vertex!(Vx_v::CuArray, Vy_v::CuArray, Vx::CuArray, Vy::CuArray)
    velocity2vertex!(Vx_v, Vy_v, Vx, Vy)
    return nothing
end

function JR2D.velocity2displacement!(::CUDABackendTrait, stokes::JustRelax.StokesArrays, dt)
    return _velocity2displacement!(stokes, dt)
end

function velocity2displacement!(::CUDABackendTrait, stokes::JustRelax.StokesArrays, dt)
    return _velocity2displacement!(stokes, dt)
end

function JR2D.displacement2velocity!(::CUDABackendTrait, stokes::JustRelax.StokesArrays, dt)
    return _displacement2velocity!(stokes, dt)
end

function displacement2velocity!(::CUDABackendTrait, stokes::JustRelax.StokesArrays, dt)
    return _displacement2velocity!(stokes, dt)
end

# Solvers
function JR2D.solve!(::CUDABackendTrait, stokes, args...; kwargs)
    return _solve!(stokes, args...; kwargs...)
end

function JR2D.solve_VariationalStokes!(::CUDABackendTrait, stokes, args...; kwargs)
    return _solve_VS!(stokes, args...; kwargs...)
end

function JR2D.solve_DYREL!(::CUDABackendTrait, stokes, args...; kwargs)
    return _solve_DYREL!(stokes, args...; kwargs...)
end

function JR2D.solve_VariationalDYREL!(::CUDABackendTrait, stokes, args...; kwargs)
    return _solve_VariationalDYREL!(stokes, args...; kwargs...)
end

function JR2D.heatdiffusion_PT!(::CUDABackendTrait, thermal, args...; kwargs)
    return _heatdiffusion_PT!(thermal, args...; kwargs...)
end

# Utils
function JR2D.compute_dt(::CUDABackendTrait, S::JustRelax.StokesArrays, args...)
    return _compute_dt(S, args...)
end

# Subgrid diffusion

function JR2D.subgrid_characteristic_time!(
        subgrid_arrays,
        particles::Particles{CUDA.CUDABackend},
        dt₀,
        phases::JustPIC.PhaseRatios,
        rheology,
        thermal::JustRelax.ThermalArrays,
        stokes::JustRelax.StokesArrays;
        args = (;),
        enthalpy::Bool = false,
    )
    ni = size(stokes.P)
    size(dt₀) == ni .+ 2 || throw(DimensionMismatch("dt₀ must have size $(ni .+ 2), got $(size(dt₀))"))
    check_subgrid_args(args, ni)
    @parallel (@idx ni) subgrid_characteristic_time!(
        dt₀, phases.center, rheology, thermal.T, stokes.P, args,
        particle_cell_spacing(particles), Val(enthalpy),
    )
    return nothing
end

function JR2D.subgrid_characteristic_time!(
        subgrid_arrays,
        particles::Particles{CUDA.CUDABackend},
        dt₀,
        phases::AbstractArray{Int, N},
        rheology,
        thermal::JustRelax.ThermalArrays,
        stokes::JustRelax.StokesArrays;
        args = (;),
        enthalpy::Bool = false,
    ) where {N}
    ni = size(stokes.P)
    size(dt₀) == ni .+ 2 || throw(DimensionMismatch("dt₀ must have size $(ni .+ 2), got $(size(dt₀))"))
    check_subgrid_args(args, ni)
    @parallel (@idx ni) subgrid_characteristic_time!(
        dt₀, phases, rheology, thermal.T, stokes.P, args,
        particle_cell_spacing(particles), Val(enthalpy),
    )
    return nothing
end

function JR2D.subgrid_characteristic_time!(
        subgrid_arrays,
        particles,
        dt₀::CuArray,
        phases::AbstractArray{Int, N},
        rheology,
        thermal::JustRelax.ThermalArrays,
        stokes::JustRelax.StokesArrays,
        di;
        args = (;),
        enthalpy::Bool = false,
    ) where {N}
    return subgrid_characteristic_time!(
        subgrid_arrays, particles, dt₀, phases, rheology, thermal, stokes, di; args, enthalpy
    )
end

# shear heating

function JR2D.compute_shear_heating!(::CUDABackendTrait, thermal, stokes, rheology, dt)
    ni = size(thermal.shear_heating)
    @parallel (@idx ni) compute_shear_heating_kernel!(
        thermal.shear_heating,
        @tensor_center(stokes.τ),
        @tensor_center(stokes.τ_o),
        @strain(stokes),
        rheology,
        dt,
    )
    return nothing
end

function JR2D.compute_shear_heating!(
        ::CUDABackendTrait, thermal, stokes, phase_ratios::JustPIC.PhaseRatios, rheology, dt
    )
    ni = size(thermal.shear_heating)
    @parallel (@idx ni) compute_shear_heating_kernel!(
        thermal.shear_heating,
        @tensor_center(stokes.τ),
        @tensor_center(stokes.τ_o),
        @strain(stokes),
        phase_ratios.center,
        rheology,
        dt,
    )
    return nothing
end

# WENO-5 advection
function JR2D.WENO_advection!(u::CuArray, Vxi::NTuple, weno, di, dt)
    return WENO_advection!(u, Vxi, weno, di, dt)
end

# stress rotation on particles

function JR2D.rotate_stress_particles!(
        τ::NTuple, ω::NTuple, particles::Particles{CUDA.CUDABackend}, dt; method = nothing
    )
    warn_rotation_method(method)
    @parallel (@idx size(particles.index)) rotate_stress_particles_GeoParams!(
        τ..., ω..., particles.index, dt
    )

    return nothing
end

# rock ratios

function JR2D.update_rock_ratio!(
        ϕ::JustRelax.RockRatio{CuArray{T, nD, D}, 2}, phase_ratios, air_phase
    ) where {T, nD, D}
    update_rock_ratio!(ϕ, phase_ratios, air_phase)
    return nothing
end

function JR2D.stress2grid!(
        stokes, τ_particles::JustRelax.StressParticles{CUDA.CUDABackend}, particles
    )
    stress2grid!(stokes, τ_particles, particles)
    return nothing
end

function JR2D.rotate_stress!(
        τ_particles::JustRelax.StressParticles{CUDA.CUDABackend}, stokes, particles, dt
    )
    rotate_stress!(τ_particles, stokes, particles, dt)
    return nothing
end

# marker chain
function JR2D.update_phases_given_markerchain!(
        phase,
        chain::MarkerChain{CUDA.CUDABackend},
        particles::Particles{CUDA.CUDABackend},
        origin,
        di,
        air_phase,
    )
    return update_phases_given_markerchain!(phase, chain, particles, origin, di, air_phase, ())
end

function JR2D.update_phases_given_markerchain!(
        phase,
        chain::MarkerChain{CUDA.CUDABackend},
        particles::Particles{CUDA.CUDABackend},
        origin,
        di,
        air_phase,
        args::NTuple{N, Any},
    ) where {N}
    return update_phases_given_markerchain!(phase, chain, particles, origin, di, air_phase, args)
end

# Phase ratios with arrays

function JR2D.update_phase_ratios_2D!(
        phase_ratios::JustPIC.PhaseRatios{CUDA.CUDABackend, T},
        phase_arrays::NTuple{N, CuArray{U, 2}},
        xci,
        xvi
    ) where {T <: AbstractMatrix, N, U}
    phase_ratios_center_from_arrays!(phase_ratios, phase_arrays)
    phase_ratios_vertex_from_arrays!(phase_ratios, phase_arrays, xvi, xci)
    # velocity nodes
    phase_ratios_face_from_arrays!(phase_ratios.Vx, phase_arrays, xci, :x)
    phase_ratios_face_from_arrays!(phase_ratios.Vy, phase_arrays, xci, :y)
    return nothing
end

end
