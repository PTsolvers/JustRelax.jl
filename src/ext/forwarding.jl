# Extends the public functions of `JR` (the CPU `JustRelax2D`/`JustRelax3D` module) with methods
# for this module's backend, each calling the method of the same name defined in this module.
# The including module defines `JR`, `ModuleBackend`, `ModuleTrait`, `DeviceArray` (its array
# type) and `ParticleBackend` (the backend parameter of JustPIC types on its device).

# Entry points that take the backend trait first
for f in (
        :flow_bcs!, :thermal_bcs!, :pureshear_bc!, :simpleshear_bc!, :compute_viscosity!,
        :tensor_invariant!, :accumulate_vol!, :shear2center!,
        :velocity2displacement!, :displacement2velocity!, :compute_shear_heating!, :compute_dt,
        :solve!, :solve_VariationalStokes!, :solve_DYREL!, :solve_VariationalDYREL!,
        :heatdiffusion_PT!,
    )
    @eval JR.$f(trait::ModuleTrait, args::Vararg{Any, N}; kwargs...) where {N} =
        $f(trait, args...; kwargs...)
end

# Constructors that take the backend tag first
for f in (:StokesArrays, :DYREL, :ThermalArrays, :WENO5, :RockRatio, :PrincipalStress)
    @eval JR.$f(::Type{ModuleBackend}, args::Vararg{Any, N}; kwargs...) where {N} =
        $f(ModuleBackend, args...; kwargs...)
end

# The methods below keep explicit signatures: a vararg method would be ambiguous with the
# generic methods of `JR`.

# Boundary conditions applied to bare arrays
JR.flow_bcs!(bcs::JustRelax.AbstractFlowBoundaryConditions, Vx::DeviceArray, V::Vararg{DeviceArray, N}) where {N} =
    flow_bcs!(bcs, Vx, V...)
JR.thermal_bcs!(T::DeviceArray, bcs::JustRelax.TemperatureBoundaryConditions) = thermal_bcs!(T, bcs)

JR.accumulate_tensor!(trait::ModuleTrait, II, A::JustRelax.SymmetricTensor, dt) =
    accumulate_tensor!(trait, II, A, dt)

JR.PTThermalCoeffs(::Type{ModuleBackend}, K, ρCp, dt, di::NTuple, li::NTuple; kwargs...) =
    PTThermalCoeffs(ModuleBackend, K, ρCp, dt, di, li; kwargs...)
JR.PTThermalCoeffs(
    ::Type{ModuleBackend}, rheology, phase_ratios, args, dt, ni, di::NTuple{nDim, T}, li::NTuple{nDim, Any};
    kwargs...
) where {nDim, T} = PTThermalCoeffs(ModuleBackend, rheology, phase_ratios, args, dt, ni, di, li; kwargs...)
JR.PTThermalCoeffs(::Type{ModuleBackend}, rheology::MaterialParams, args, dt, ni, di::NTuple, li::NTuple; kwargs...) =
    PTThermalCoeffs(ModuleBackend, rheology, args, dt, ni, di, li; kwargs...)

JR.compute_principal_stresses(::Type{ModuleBackend}, stokes::JustRelax.StokesArrays) =
    compute_principal_stresses(ModuleBackend, stokes)
JR.compute_principal_stresses!(stokes, σ::JustRelax.PrincipalStress{<:DeviceArray}) =
    compute_principal_stresses!(stokes, σ)

const DevicePTThermalCoeffs = JustRelax.PTThermalCoeffs{T, <:DeviceArray} where {T}
JR.update_thermal_coeffs!(pt_thermal::DevicePTThermalCoeffs, rheology, phase_ratios, args, dt) =
    update_thermal_coeffs!(pt_thermal, rheology, phase_ratios, args, dt)
JR.update_thermal_coeffs!(pt_thermal::DevicePTThermalCoeffs, rheology, args, dt) =
    update_thermal_coeffs!(pt_thermal, rheology, args, dt)
JR.update_thermal_coeffs!(pt_thermal::DevicePTThermalCoeffs, rheology, ::Nothing, args, dt) =
    update_thermal_coeffs!(pt_thermal, rheology, nothing, args, dt)
JR.update_pt_thermal_arrays!(pt_thermal::DevicePTThermalCoeffs, phase_ratios::JustPIC.PhaseRatios, rheology, args, _dt) =
    update_pt_thermal_arrays!(pt_thermal, phase_ratios, rheology, args, _dt)
JR.update_pt_thermal_arrays!(pt_thermal::DevicePTThermalCoeffs, phase_ratios, rheology, args, _dt) =
    update_pt_thermal_arrays!(pt_thermal, phase_ratios, rheology, args, _dt)

# DYREL
JR.apply_free_surface_diagonal!(D::DeviceArray, λmax::DeviceArray, ρg::DeviceArray, di_center, dt) =
    apply_free_surface_diagonal!(D, λmax, ρg, di_center, dt)
JR.apply_free_surface_diagonal!(D::DeviceArray, λmax::DeviceArray, ρg::DeviceArray, di_center, dt, periodic) =
    apply_free_surface_diagonal!(D, λmax, ρg, di_center, dt, periodic)
JR.update_α_β!(dyrel::JustRelax.DYREL{<:DeviceArray}) = update_α_β!(dyrel)
JR.update_α_β!(βVx::DeviceArray, βVy, αVx, αVy, dτVx, dτVy, cVx, cVy) =
    update_α_β!(βVx, βVy, αVx, αVy, dτVx, dτVy, cVx, cVy)
JR.update_α_β!(βVx::DeviceArray, βVy, βVz, αVx, αVy, αVz, dτVx, dτVy, dτVz, cVx, cVy, cVz) =
    update_α_β!(βVx, βVy, βVz, αVx, αVy, αVz, dτVx, dτVy, dτVz, cVx, cVy, cVz)
JR.update_dτV_α_β!(dyrel::JustRelax.DYREL{<:DeviceArray}) = update_dτV_α_β!(dyrel)
JR.update_dτV_α_β!(dτVx::DeviceArray, dτVy, βVx, βVy, αVx, αVy, cVx, cVy, λmaxVx, λmaxVy, CFL_v) =
    update_dτV_α_β!(dτVx, dτVy, βVx, βVy, αVx, αVy, cVx, cVy, λmaxVx, λmaxVy, CFL_v)
JR.update_dτV_α_β!(
    dτVx::DeviceArray, dτVy, dτVz, βVx, βVy, βVz, αVx, αVy, αVz, cVx, cVy, cVz, λmaxVx, λmaxVy, λmaxVz, CFL_v
) = update_dτV_α_β!(dτVx, dτVy, dτVz, βVx, βVy, βVz, αVx, αVy, αVz, cVx, cVy, cVz, λmaxVx, λmaxVy, λmaxVz, CFL_v)

# Buoyancy, melting and solubility
JR.compute_ρg!(ρg::Union{DeviceArray, NTuple{N, DeviceArray}}, rheology, args) where {N} =
    compute_ρg!(ρg, rheology, args)
JR.compute_ρg!(
    ρg::Union{DeviceArray, NTuple{N, DeviceArray}}, phase_ratios::JustPIC.PhaseRatios, rheology, args; kwargs...
) where {N} = compute_ρg!(ρg, phase_ratios, rheology, args; kwargs...)
JR.compute_melt_fraction!(ϕ::DeviceArray, rheology, args) = compute_melt_fraction!(ϕ, rheology, args)
JR.compute_melt_fraction!(ϕ::DeviceArray, phase_ratios::JustPIC.PhaseRatios, rheology, args) =
    compute_melt_fraction!(ϕ, phase_ratios, rheology, args)
JR.compute_melt_fraction!(ϕ::DeviceArray, dϕdT, phase_ratios::JustPIC.PhaseRatios, rheology, args) =
    compute_melt_fraction!(ϕ, dϕdT, phase_ratios, rheology, args)
JR.compute_melt_fraction_derivative!(dϕdT::DeviceArray, rheology, args) =
    compute_melt_fraction_derivative!(dϕdT, rheology, args)
JR.compute_melt_fraction_derivative!(dϕdT::DeviceArray, phase_ratios::JustPIC.PhaseRatios, rheology, args) =
    compute_melt_fraction_derivative!(dϕdT, phase_ratios, rheology, args)
JR.compute_dissolved_volatiles!(mH2O::DeviceArray, mCO2, phase_ratios::JustPIC.PhaseRatios, rheology, args) =
    compute_dissolved_volatiles!(mH2O, mCO2, phase_ratios, rheology, args)

# Interpolations
JR.vertex2center!(center::T, vertex::T; kwargs...) where {T <: DeviceArray} =
    vertex2center!(center, vertex; kwargs...)
JR.center2vertex!(vertex::T, center::T) where {T <: DeviceArray} = center2vertex!(vertex, center)
JR.center2vertex!(vertex_yz::T, vertex_xz::T, vertex_xy::T, center_yz::T, center_xz::T, center_xy::T) where {T <: DeviceArray} =
    center2vertex!(vertex_yz, vertex_xz, vertex_xy, center_yz, center_xz, center_xy)
JR.velocity2center!(Vx_c::T, Vy_c::T, Vx::T, Vy::T) where {T <: DeviceArray} =
    velocity2center!(Vx_c, Vy_c, Vx, Vy)
JR.velocity2center!(Vx_c::T, Vy_c::T, Vz_c::T, Vx::T, Vy::T, Vz::T) where {T <: DeviceArray} =
    velocity2center!(Vx_c, Vy_c, Vz_c, Vx, Vy, Vz)
JR.velocity2vertex!(Vx_v::DeviceArray, Vy_v::DeviceArray, Vx::DeviceArray, Vy::DeviceArray) =
    velocity2vertex!(Vx_v, Vy_v, Vx, Vy)
JR.velocity2vertex!(
    Vx_v::DeviceArray, Vy_v::DeviceArray, Vz_v::DeviceArray, Vx::DeviceArray, Vy::DeviceArray, Vz::DeviceArray
) = velocity2vertex!(Vx_v, Vy_v, Vz_v, Vx, Vy, Vz)

# Advection, particles and phases
JR.WENO_advection!(u::DeviceArray, Vxi::NTuple, weno, di, dt) = WENO_advection!(u, Vxi, weno, di, dt)

JR.subgrid_characteristic_time!(
    subgrid_arrays, particles::Particles{ParticleBackend}, dt₀, phases::JustPIC.PhaseRatios, rheology,
    thermal::JustRelax.ThermalArrays, stokes::JustRelax.StokesArrays; kwargs...
) = subgrid_characteristic_time!(subgrid_arrays, particles, dt₀, phases, rheology, thermal, stokes; kwargs...)
JR.subgrid_characteristic_time!(
    subgrid_arrays, particles::Particles{ParticleBackend}, dt₀, phases::AbstractArray{Int, N}, rheology,
    thermal::JustRelax.ThermalArrays, stokes::JustRelax.StokesArrays; kwargs...
) where {N} = subgrid_characteristic_time!(
    subgrid_arrays, particles, dt₀, phases, rheology, thermal, stokes, particle_cell_spacing(particles); kwargs...
)
JR.subgrid_characteristic_time!(
    subgrid_arrays, particles, dt₀::DeviceArray, phases::AbstractArray{Int, N}, rheology,
    thermal::JustRelax.ThermalArrays, stokes::JustRelax.StokesArrays, di; kwargs...
) where {N} = subgrid_characteristic_time!(subgrid_arrays, particles, dt₀, phases, rheology, thermal, stokes, di; kwargs...)

JR.rotate_stress_particles!(τ::NTuple, ω::NTuple, particles::Particles{ParticleBackend}, dt; kwargs...) =
    rotate_stress_particles!(τ, ω, particles, dt; kwargs...)
JR.rotate_stress!(τ_particles::JustRelax.StressParticles{ParticleBackend}, stokes, particles, dt) =
    rotate_stress!(τ_particles, stokes, particles, dt)
JR.stress2grid!(stokes, τ_particles::JustRelax.StressParticles{ParticleBackend}, particles) =
    stress2grid!(stokes, τ_particles, particles)
JR.stress2grid!(stokes, τ_particles::JustRelax.StressParticles{ParticleBackend}, particles, ϕ) =
    stress2grid!(stokes, τ_particles, particles, ϕ)

JR.update_rock_ratio!(ϕ::JustRelax.RockRatio{DeviceArray{T, nD, D}, 2}, phase_ratios, air_phase) where {T, nD, D} =
    update_rock_ratio!(ϕ, phase_ratios, air_phase)
JR.update_rock_ratio!(ϕ::JustRelax.RockRatio{DeviceArray{T, nD, D}, 3}, phase_ratios, air_phase) where {T, nD, D} =
    update_rock_ratio!(ϕ, phase_ratios, air_phase)

JR.update_phases_given_markerchain!(
    phase, chain::MarkerChain{ParticleBackend}, particles::Particles{ParticleBackend}, origin, di, air_phase
) = update_phases_given_markerchain!(phase, chain, particles, origin, di, air_phase)
JR.update_phases_given_markerchain!(
    phase, chain::MarkerChain{ParticleBackend}, particles::Particles{ParticleBackend}, origin, di, air_phase,
    args::NTuple{N, Any}
) where {N} = update_phases_given_markerchain!(phase, chain, particles, origin, di, air_phase, args)
JR.update_phases_given_markersurface!(
    phase, surf::MarkerSurface{ParticleBackend}, particles::Particles{ParticleBackend}, air_phase
) = update_phases_given_markersurface!(phase, surf, particles, air_phase)
JR.update_phases_given_markersurface!(
    phase, surf::MarkerSurface{ParticleBackend}, particles::Particles{ParticleBackend}, air_phase, args::NTuple{N, Any}
) where {N} = update_phases_given_markersurface!(phase, surf, particles, air_phase, args)

JR.update_phase_ratios_2D!(
    phase_ratios::JustPIC.PhaseRatios{ParticleBackend, T}, phase_arrays::NTuple{N, DeviceArray{U, 2}}, xci, xvi
) where {T <: AbstractMatrix, N, U} = update_phase_ratios_2D!(phase_ratios, phase_arrays, xci, xvi)
JR.update_phase_ratios_3D!(
    phase_ratios::JustPIC.PhaseRatios{ParticleBackend, T}, phase_arrays::NTuple{N, DeviceArray{U, 3}}, xci, xvi
) where {T <: AbstractArray, N, U} = update_phase_ratios_3D!(phase_ratios, phase_arrays, xci, xvi)
