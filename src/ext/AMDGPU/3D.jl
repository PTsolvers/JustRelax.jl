module JustRelax3D

using JustRelax: JustRelax
using AMDGPU
using JustPIC
using CellArraysIndexing: @index
using StaticArrays
using CellArrays
using ParallelStencil, ParallelStencil.FiniteDifferences3D
using ImplicitGlobalGrid
using GeoParams, LinearAlgebra, Printf
using Statistics
using MPI

import JustRelax.JustRelax3D as JR3D

import JustRelax:
    IGG,
    BackendTrait,
    CPUBackendTrait,
    AMDGPUBackendTrait,
    backend,
    CPUBackend,
    AMDGPUBackend,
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
    reject_periodic_bcs

import JustRelax: normal_stress, shear_stress, shear_vorticity, grid_stress, unwrap
import JustRelax: @dxi, @dx, @dy, @dz

import JustPIC: numphases, nphases, PhaseRatios, update_phase_ratios!, cell_index

__init__() = @init_parallel_stencil(AMDGPU, Float64, 3)

include("../../common.jl")
include("../../DYREL/variational3D.jl")
include("../../stokes/Stokes3D.jl")
include("../../variational_stokes/Stokes3D.jl")
include("../../DYREL/solver.jl")
include("../../DYREL/solver_VS.jl")

# Types
function JR3D.StokesArrays(::Type{AMDGPUBackend}, ni::NTuple{N, Integer}) where {N}
    return StokesArrays(ni)
end

function JR3D.StokesArrays(
        ::Type{AMDGPUBackend}, ni::NTuple{N, Integer}, bcs::JustRelax.AbstractFlowBoundaryConditions
    ) where {N}
    return StokesArrays(ni, bcs)
end

function JR3D.DYREL(::Type{AMDGPUBackend}, ni::NTuple{N, Integer}, periodic::NTuple{N, Bool} = ntuple(_ -> false, Val(N)); ϵ = 1.0e-6, ϵ_vel = 1.0e-6, CFL = 0.99, c_fact = 0.5, γfact = 20.0, global_penalty = true) where {N}
    return DYREL(ni, periodic; ϵ = ϵ, ϵ_vel = ϵ_vel, CFL = CFL, c_fact = c_fact, γfact = γfact, global_penalty = global_penalty)
end

function JR3D.DYREL(::Type{AMDGPUBackend}, nx::Integer, ny::Integer, nz::Integer; ϵ = 1.0e-6, ϵ_vel = 1.0e-6, CFL = 0.99, c_fact = 0.5, γfact = 20.0, global_penalty = true)
    return DYREL((nx, ny, nz); ϵ = ϵ, ϵ_vel = ϵ_vel, CFL = CFL, c_fact = c_fact, γfact = γfact, global_penalty = global_penalty)
end

function JR3D.DYREL(::Type{AMDGPUBackend}, stokes::JustRelax.StokesArrays, rheology, phase_ratios, di, dt; ϵ = 1.0e-6, ϵ_vel = 1.0e-6, CFL = 0.99, c_fact = 0.5, γfact = 20.0, global_penalty = true)
    return DYREL(stokes, rheology, phase_ratios, di, dt; ϵ = ϵ, ϵ_vel = ϵ_vel, CFL = CFL, c_fact = c_fact, γfact = γfact, global_penalty = global_penalty)
end

function JR3D.update_α_β!(βVx::ROCArray, βVy, βVz, αVx, αVy, αVz, dτVx, dτVy, dτVz, cVx, cVy, cVz)
    return update_α_β!(βVx, βVy, βVz, αVx, αVy, αVz, dτVx, dτVy, dτVz, cVx, cVy, cVz)
end

function JR3D.update_α_β!(dyrel::JustRelax.DYREL{<:ROCArray})
    return update_α_β!(dyrel)
end

function JR3D.update_dτV_α_β!(dτVx::ROCArray, dτVy, dτVz, βVx, βVy, βVz, αVx, αVy, αVz, cVx, cVy, cVz, λmaxVx, λmaxVy, λmaxVz, CFL_v)
    return update_dτV_α_β!(dτVx, dτVy, dτVz, βVx, βVy, βVz, αVx, αVy, αVz, cVx, cVy, cVz, λmaxVx, λmaxVy, λmaxVz, CFL_v)
end

function JR3D.update_dτV_α_β!(dyrel::JustRelax.DYREL{<:ROCArray})
    return update_dτV_α_β!(dyrel)
end

function JR3D.apply_free_surface_diagonal!(Dz::ROCArray, λmaxVz::ROCArray, ρgz::ROCArray, di_center, dt)
    return apply_free_surface_diagonal!(Dz, λmaxVz, ρgz, di_center, dt)
end

function JR3D.ThermalArrays(::Type{AMDGPUBackend}, ni::NTuple{N, Number}) where {N}
    return ThermalArrays(ni...)
end

function JR3D.ThermalArrays(::Type{AMDGPUBackend}, ni::Vararg{Number, N}) where {N}
    return ThermalArrays(ni...)
end

function JR3D.WENO5(
        ::Type{AMDGPUBackend}, method::Val{T}, ni::NTuple{N, Integer}
    ) where {N, T}
    return WENO5(method, tuple(ni...))
end

function JR3D.RockRatio(::Type{AMDGPUBackend}, ni::NTuple{N, Integer}) where {N}
    return RockRatio(ni...)
end

function JR3D.RockRatio(::Type{AMDGPUBackend}, ni::Vararg{Integer, N}) where {N}
    return RockRatio(ni...)
end

function JR3D.PTThermalCoeffs(
        ::Type{AMDGPUBackend}, K, ρCp, dt, di::NTuple, li::NTuple; ϵ = 1.0e-8, CFL = 0.9 / √3
    )
    return PTThermalCoeffs(K, ρCp, dt, di, li; ϵ = ϵ, CFL = CFL)
end

function JR3D.PTThermalCoeffs(
        ::Type{AMDGPUBackend},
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

function JR3D.PTThermalCoeffs(
        ::Type{AMDGPUBackend},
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

function JR3D.update_pt_thermal_arrays!(
        pt_thermal::JustRelax.PTThermalCoeffs{T, <:ROCArray},
        phase_ratios::JustPIC.PhaseRatios,
        rheology,
        args,
        _dt,
    ) where {T}
    update_pt_thermal_arrays!(pt_thermal, phase_ratios, rheology, args, _dt)
    return nothing
end

function JR3D.update_pt_thermal_arrays!(
        pt_thermal::JustRelax.PTThermalCoeffs{T, <:ROCArray}, phase_ratios, rheology, args, _dt
    ) where {T}
    update_pt_thermal_arrays!(pt_thermal, phase_ratios, rheology, args, _dt)
    return nothing
end

function JR3D.update_thermal_coeffs!(
        pt_thermal::JustRelax.PTThermalCoeffs{T, <:ROCArray}, rheology, phase_ratios, args, dt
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

function JR3D.update_thermal_coeffs!(
        pt_thermal::JustRelax.PTThermalCoeffs{T, <:ROCArray}, rheology, args, dt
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

function JR3D.update_thermal_coeffs!(
        pt_thermal::JustRelax.PTThermalCoeffs{T, <:ROCArray}, rheology, ::Nothing, args, dt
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

function JR3D.PrincipalStress(backend::Type{AMDGPUBackend}, ni::NTuple{N, Integer}) where {N}
    return PrincipalStress(ni)
end

function JR3D.compute_principal_stresses(backend::Type{AMDGPUBackend}, stokes::JustRelax.StokesArrays)
    ni = size(stokes.P)
    σ = JR3D.PrincipalStress(backend, ni)
    compute_principal_stresses!(stokes, σ)
    return σ
end

function JR3D.compute_principal_stresses!(stokes, σ::JustRelax.PrincipalStress{<:ROCArray})
    ni = size(stokes.P)
    @parallel (@idx ni) principal_stresses_eigen!(σ, @stress_center(stokes)...)
    return nothing
end

# Boundary conditions
function JR3D.flow_bcs!(
        ::AMDGPUBackendTrait, stokes::JustRelax.StokesArrays, bcs::VelocityBoundaryConditions
    )
    return _flow_bcs!(bcs, @velocity(stokes))
end

function flow_bcs!(
        ::AMDGPUBackendTrait, stokes::JustRelax.StokesArrays, bcs::VelocityBoundaryConditions
    )
    return _flow_bcs!(bcs, @velocity(stokes))
end

function JR3D.flow_bcs!(
        ::AMDGPUBackendTrait,
        stokes::JustRelax.StokesArrays,
        bcs::DisplacementBoundaryConditions,
    )
    return _flow_bcs!(bcs, @displacement(stokes))
end

function flow_bcs!(
        ::AMDGPUBackendTrait,
        stokes::JustRelax.StokesArrays,
        bcs::DisplacementBoundaryConditions,
    )
    return _flow_bcs!(bcs, @displacement(stokes))
end

function JR3D.thermal_bcs!(::AMDGPUBackendTrait, thermal::JustRelax.ThermalArrays, bcs)
    return thermal_bcs!(thermal.T, bcs)
end

function thermal_bcs!(::AMDGPUBackendTrait, thermal::JustRelax.ThermalArrays, bcs)
    return thermal_bcs!(thermal.T, bcs)
end

function JR3D.pureshear_bc!(
        ::AMDGPUBackendTrait, stokes::JustRelax.StokesArrays, xci, xvi, εbg
    )
    return _pureshear_bc!(stokes, xci, xvi, εbg)
end

function pureshear_bc!(::AMDGPUBackendTrait, stokes::JustRelax.StokesArrays, xci, xvi, εbg)
    return _pureshear_bc!(stokes, xci, xvi, εbg)
end

function JR3D.simpleshear_bc!(
        ::AMDGPUBackendTrait, stokes::JustRelax.StokesArrays, xci, xvi, γbg
    )
    return _simpleshear_bc!(stokes, xci, xvi, γbg)
end

function simpleshear_bc!(::AMDGPUBackendTrait, stokes::JustRelax.StokesArrays, xci, xvi, γbg)
    return _simpleshear_bc!(stokes, xci, xvi, γbg)
end

# Rheology

## viscosity

function JR3D.compute_viscosity!(::AMDGPUBackendTrait, stokes, ν, args, rheology, cutoff, fn_viscosity::F) where {F}
    return _compute_viscosity!(stokes, ν, args, rheology, cutoff, fn_viscosity)
end

function JR3D.compute_viscosity!(
        ::AMDGPUBackendTrait, stokes, ν, phase_ratios, args, rheology, cutoff, fn_viscosity::F
    ) where {F}
    return _compute_viscosity!(stokes, ν, phase_ratios, args, rheology, cutoff, fn_viscosity)
end

function JR3D.compute_viscosity!(
        ::AMDGPUBackendTrait, stokes, ν, phase_ratios, args, rheology, air_phase, cutoff, fn_viscosity::F
    ) where {F}
    return _compute_viscosity!(stokes, ν, phase_ratios, args, rheology, air_phase, cutoff, fn_viscosity)
end

function compute_viscosity!(::AMDGPUBackendTrait, stokes, ν, args, rheology, cutoff, fn_viscosity::F) where {F}
    return _compute_viscosity!(stokes, ν, args, rheology, cutoff, fn_viscosity)
end

function compute_viscosity!(
        ::AMDGPUBackendTrait, stokes, ν, phase_ratios, args, rheology, air_phase, cutoff, fn_viscosity::F
    ) where {F}
    return _compute_viscosity!(stokes, ν, phase_ratios, args, rheology, air_phase, cutoff, fn_viscosity)
end

## Stress
function JR3D.tensor_invariant!(::AMDGPUBackendTrait, A::JustRelax.SymmetricTensor)
    return _tensor_invariant!(A)
end

function JR3D.accumulate_tensor!(::AMDGPUBackendTrait, II, A::JustRelax.SymmetricTensor, dt)
    return _accumulate_tensor!(II, A, dt)
end

function accumulate_tensor!(::AMDGPUBackendTrait, II, A::JustRelax.SymmetricTensor, dt)
    return _accumulate_tensor!(II, A, dt)
end

function JR3D.accumulate_vol!(::AMDGPUBackendTrait, EVol_pl, ε_vol_pl, dt)
    return _accumulate_vol!(EVol_pl, ε_vol_pl, dt)
end

function accumulate_vol!(::AMDGPUBackendTrait, EVol_pl, ε_vol_pl, dt)
    return _accumulate_vol!(EVol_pl, ε_vol_pl, dt)
end

function JR3D.regularize_strain!(::AMDGPUBackendTrait, A, ℓ, grid, igg; kwargs...)
    return _regularize_strain!(A, ℓ, grid, igg; kwargs...)
end

function regularize_strain!(::AMDGPUBackendTrait, A, ℓ, grid, igg; kwargs...)
    return _regularize_strain!(A, ℓ, grid, igg; kwargs...)
end

function JR3D.patch_unsupported_air_ratios!(phase_ratios::JustPIC.PhaseRatios{ROCBackend}, air_phase)
    return patch_unsupported_air_ratios!(phase_ratios, air_phase)
end
## Buoyancy forces
function JR3D.compute_ρg!(ρg::Union{ROCArray, NTuple{N, ROCArray}}, rheology, args) where {N}
    return compute_ρg!(ρg, rheology, args)
end

function JR3D.compute_ρg!(
        ρg::Union{ROCArray, NTuple{N, ROCArray}},
        phase_ratios::JustPIC.PhaseRatios,
        rheology,
        args;
        air_phase::Integer = 0,
    ) where {N}
    return compute_ρg!(ρg, phase_ratios, rheology, args; air_phase)
end

function JR3D.compute_ρg!(
        ρg::Union{ROCArray, NTuple{N, ROCArray}}, phase_ratios, rheology, args;
        air_phase::Integer = 0,
    ) where {N}
    return compute_ρg!(ρg, phase_ratios, rheology, args; air_phase)
end

## Melt fraction
function JR3D.compute_melt_fraction!(ϕ::ROCArray, rheology, args)
    return compute_melt_fraction!(ϕ, rheology, args)
end

function JR3D.compute_melt_fraction!(
        ϕ::ROCArray, phase_ratios::JustPIC.PhaseRatios, rheology, args
    )
    return compute_melt_fraction!(ϕ, phase_ratios, rheology, args)
end

function JR3D.compute_melt_fraction!(
        ϕ::ROCArray, dϕdT, phase_ratios::JustPIC.PhaseRatios, rheology, args
    )
    return compute_melt_fraction!(ϕ, dϕdT, phase_ratios, rheology, args)
end

function JR3D.compute_melt_fraction_derivative!(dϕdT::ROCArray, rheology, args)
    return compute_melt_fraction_derivative!(dϕdT, rheology, args)
end

function JR3D.compute_melt_fraction_derivative!(
        dϕdT::ROCArray, phase_ratios::JustPIC.PhaseRatios, rheology, args
    )
    return compute_melt_fraction_derivative!(dϕdT, phase_ratios, rheology, args)
end

## Solubility
function JR3D.compute_dissolved_volatiles!(
        mH2O::ROCArray, mCO2, phase_ratios::JustPIC.PhaseRatios, rheology, args
    )
    return compute_dissolved_volatiles!(mH2O, mCO2, phase_ratios, rheology, args)
end

function JR3D.shear2center!(::AMDGPUBackendTrait, A::JustRelax.SymmetricTensor)
    _shear2center!(A)
    return nothing
end

function shear2center!(::AMDGPUBackendTrait, A::JustRelax.SymmetricTensor)
    _shear2center!(A)
    return nothing
end

function JR3D.vertex2center!(
        center::T,
        vertex::T;
        ghost_x::Bool = false,
        ghost_y::Bool = false,
        ghost_z::Bool = false,
        periodic_x::Bool = false,
        periodic_y::Bool = false,
        periodic_z::Bool = false,
    ) where {T <: ROCArray}
    return vertex2center!(center, vertex; ghost_x, ghost_y, ghost_z, periodic_x, periodic_y, periodic_z)
end

function JR3D.center2vertex!(vertex::T, center::T) where {T <: ROCArray}
    return center2vertex!(vertex, center)
end

function JR3D.center2vertex!(
        vertex_yz::T, vertex_xz::T, vertex_xy::T, center_yz::T, center_xz::T, center_xy::T
    ) where {T <: ROCArray}
    return center2vertex!(vertex_yz, vertex_xz, vertex_xy, center_yz, center_xz, center_xy)
end

function JR3D.velocity2vertex!(
        Vx_v::ROCArray, Vy_v::ROCArray, Vz_v::ROCArray, Vx::ROCArray, Vy::ROCArray, Vz::ROCArray
    )
    velocity2vertex!(Vx_v, Vy_v, Vz_v, Vx, Vy, Vz)
    return nothing
end

function JR3D.velocity2center!(
        Vx_c::T, Vy_c::T, Vz_c::T, Vx::T, Vy::T, Vz::T
    ) where {T <: ROCArray}
    return velocity2center!(Vx_c, Vy_c, Vz_c, Vx, Vy, Vz)
end

function JR3D.velocity2displacement!(
        ::AMDGPUBackendTrait, stokes::JustRelax.StokesArrays, dt
    )
    return _velocity2displacement!(stokes, dt)
end

function velocity2displacement!(::AMDGPUBackendTrait, stokes::JustRelax.StokesArrays, dt)
    return _velocity2displacement!(stokes, dt)
end

function JR3D.displacement2velocity!(
        ::AMDGPUBackendTrait, stokes::JustRelax.StokesArrays, dt
    )
    return _displacement2velocity!(stokes, dt)
end

function displacement2velocity!(::AMDGPUBackendTrait, stokes::JustRelax.StokesArrays, dt)
    return _displacement2velocity!(stokes, dt)
end

# Solvers
function JR3D.solve!(::AMDGPUBackendTrait, stokes, args...; kwargs)
    return _solve!(stokes, args...; kwargs...)
end

function JR3D.solve_VariationalStokes!(::AMDGPUBackendTrait, stokes, args...; kwargs)
    return _solve_VS!(stokes, args...; kwargs...)
end

function JR3D.compute_viscosity!(::AMDGPUBackendTrait, stokes, ν, phases, ϕ::JustRelax.RockRatio, args, rheology, air_phase, cutoff, fn::F) where {F}
    return _compute_viscosity!(stokes, ν, phases, ϕ, args, rheology, air_phase, cutoff, fn)
end

function compute_viscosity!(::AMDGPUBackendTrait, stokes, ν, phases, ϕ::JustRelax.RockRatio, args, rheology, air_phase, cutoff, fn::F) where {F}
    return _compute_viscosity!(stokes, ν, phases, ϕ, args, rheology, air_phase, cutoff, fn)
end

function JR3D.solve_VariationalDYREL!(::AMDGPUBackendTrait, stokes, args...; kwargs)
    return _solve_VariationalDYREL!(stokes, args...; kwargs...)
end

function JR3D.DYREL(::Type{AMDGPUBackend}, stokes::JustRelax.StokesArrays, rheology, phase_ratios, ϕ::JustRelax.RockRatio, di, dt; kwargs...)
    return DYREL(stokes, rheology, phase_ratios, ϕ, di, dt; kwargs...)
end

function JR3D.solve_DYREL!(::AMDGPUBackendTrait, stokes, args...; kwargs)
    return _solve_DYREL!(stokes, args...; kwargs...)
end

function JR3D.heatdiffusion_PT!(::AMDGPUBackendTrait, thermal, args...; kwargs)
    return _heatdiffusion_PT!(thermal, args...; kwargs...)
end

# Utils
function JR3D.compute_dt(::AMDGPUBackendTrait, S::JustRelax.StokesArrays, args...)
    return _compute_dt(S, args...)
end

function JR3D.subgrid_characteristic_time!(
        subgrid_arrays,
        particles::Particles{ROCBackend},
        dt₀,
        phases::JustPIC.PhaseRatios,
        rheology,
        thermal::JustRelax.ThermalArrays,
        stokes::JustRelax.StokesArrays;
        args = (;),
    )
    ni = size(stokes.P)
    size(dt₀) == ni .+ 2 || throw(DimensionMismatch("dt₀ must have size $(ni .+ 2), got $(size(dt₀))"))
    check_subgrid_args(args, ni)
    @parallel (@idx ni) subgrid_characteristic_time!(
        dt₀, phases.center, rheology, thermal.T, stokes.P, args, particle_cell_spacing(particles)
    )
    fill_ghost_cells!(dt₀)
    return nothing
end

function JR3D.subgrid_characteristic_time!(
        subgrid_arrays,
        particles::Particles{ROCBackend},
        dt₀,
        phases::AbstractArray{Int, N},
        rheology,
        thermal::JustRelax.ThermalArrays,
        stokes::JustRelax.StokesArrays;
        args = (;),
    ) where {N}
    ni = size(stokes.P)
    size(dt₀) == ni .+ 2 || throw(DimensionMismatch("dt₀ must have size $(ni .+ 2), got $(size(dt₀))"))
    check_subgrid_args(args, ni)
    @parallel (@idx ni) subgrid_characteristic_time!(
        dt₀, phases, rheology, thermal.T, stokes.P, args, particle_cell_spacing(particles)
    )
    fill_ghost_cells!(dt₀)
    return nothing
end

# shear heating

function JR3D.compute_shear_heating!(::AMDGPUBackendTrait, thermal, stokes, rheology, dt)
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

function JR3D.compute_shear_heating!(
        ::AMDGPUBackendTrait, thermal, stokes, phase_ratios::JustPIC.PhaseRatios, rheology, dt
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

function JR3D.compute_shear_heating!(
        ::AMDGPUBackendTrait, thermal, stokes, phase_ratios, rheology, dt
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

function JR3D.WENO_advection!(u::ROCArray, Vxi::NTuple, weno, di, dt)
    return WENO_advection!(u, Vxi, weno, di, dt)
end

function JR3D.rotate_stress_particles!(
        τ::NTuple,
        ω::NTuple,
        particles::Particles{ROCBackend},
        dt;
        method = nothing,
    )
    warn_rotation_method(method)
    @parallel (@idx size(particles.index)) rotate_stress_particles_GeoParams!(
        τ..., ω..., particles.index, dt
    )

    return nothing
end

# rock ratios

function JR3D.update_rock_ratio!(
        ϕ::JustRelax.RockRatio{ROCArray{T, nD, D}, 3}, phase_ratios, air_phase
    ) where {T, nD, D}
    update_rock_ratio!(ϕ, phase_ratios, air_phase)
    return nothing
end

function JR3D.stress2grid!(
        stokes,
        τ_particles::JustRelax.StressParticles{ROCBackend},
        particles,
    )
    stress2grid!(stokes, τ_particles, particles)
    return nothing
end

function JR3D.rotate_stress!(
        τ_particles::JustRelax.StressParticles{ROCBackend},
        stokes,
        particles,
        dt,
    )
    rotate_stress!(τ_particles, stokes, particles, dt)
    return nothing
end

# marker surface
function JR3D.update_phases_given_markersurface!(
        phase,
        surf::MarkerSurface{ROCBackend},
        particles::Particles{ROCBackend},
        air_phase,
    )
    return update_phases_given_markersurface!(phase, surf, particles, air_phase, ())
end

function JR3D.update_phases_given_markersurface!(
        phase,
        surf::MarkerSurface{ROCBackend},
        particles::Particles{ROCBackend},
        air_phase,
        args::NTuple{N, Any},
    ) where {N}
    return update_phases_given_markersurface!(phase, surf, particles, air_phase, args)
end

# Phase ratios with arrays
function JR3D.update_phase_ratios_3D!(
        phase_ratios::JustPIC.PhaseRatios{ROCBackend, T},
        phase_arrays::NTuple{N, ROCArray{U, 3}},
        xci,
        xvi
    ) where {T <: AbstractArray, N, U}

    phase_ratios_center_from_arrays!(phase_ratios, phase_arrays)
    phase_ratios_vertex_from_arrays!(phase_ratios, phase_arrays, xvi, xci)

    # velocity nodes
    phase_ratios_face_from_arrays!(phase_ratios.Vx, phase_arrays, xci, :x)
    phase_ratios_face_from_arrays!(phase_ratios.Vy, phase_arrays, xci, :y)
    phase_ratios_face_from_arrays!(phase_ratios.Vz, phase_arrays, xci, :z)

    # shear stress nodes
    phase_ratios_midpoint_from_arrays!(phase_ratios.xy, phase_arrays, xci, :xy)
    phase_ratios_midpoint_from_arrays!(phase_ratios.yz, phase_arrays, xci, :yz)
    phase_ratios_midpoint_from_arrays!(phase_ratios.xz, phase_arrays, xci, :xz)
    return nothing
end

end
