using Adapt, MuladdMacro
import ForwardDiff

include("types/constructors/stokes.jl")
export StokesArrays, PTStokesCoeffs

include("types/constructors/heat_diffusion.jl")
export ThermalArrays, PTThermalCoeffs

include("types/constructors/weno.jl")
export WENO5

include("Utils.jl")
export @allocate,
    @add,
    @idx,
    @copy,
    @velocity,
    @displacement,
    @strain,
    @plastic_strain,
    @stress,
    @tensor,
    @shear,
    @normal,
    @stress_center,
    @strain_center,
    @strain_increment,
    @tensor_center,
    @tensor_vertex,
    @shear_center,
    @qT,
    @qT2,
    @residuals,
    compute_dt,
    compute_lithostatic_pressure!,
    multi_copy!,
    take

include("types/displacement.jl")
export velocity2displacement!, displacement2velocity!

include("mask/constructors.jl")

include("boundaryconditions/BoundaryConditions.jl")
export AbstractBoundaryConditions,
    TemperatureBoundaryConditions,
    AbstractFlowBoundaryConditions,
    DisplacementBoundaryConditions,
    VelocityBoundaryConditions,
    flow_bcs!,
    thermal_bcs!,
    pureshear_bc!,
    simpleshear_bc!

include("MiniKernels.jl")

include("phases/phases.jl")
export fn_ratio

include("phases/PhaseRatios.jl")
export update_phase_ratios_2D!, update_phase_ratios_3D!

include("rheology/BuoyancyForces.jl")
export compute_ρg!

include("rheology/Viscosity.jl")
include("rheology/Viscosity_VS.jl")
export compute_viscosity!, compute_viscosity_εII!, compute_viscosity_τII!

include("rheology/Melting.jl")
export compute_melt_fraction!, compute_melt_fraction_derivative!

include("rheology/Solubility.jl")
export compute_dissolved_volatiles!

include("particles/subgrid_diffusion.jl")
export subgrid_characteristic_time!

include("Interpolations.jl")
export vertex2center!,
    center2vertex!, velocity2vertex!, velocity2center!, shear2center!

include("advection/weno5.jl")
export WENO_advection!

include("phases/topography_correction.jl")
export update_phases_given_markerchain!, update_phases_given_markersurface!

# Stokes

include("rheology/GeoParams.jl")

include("rheology/StressUpdate.jl")
include("rheology/CapReturnMapping.jl")
export compute_yieldfunction_phase, compute_plastic_gradients_phase

include("stokes/StressKernels.jl")
export tensor_invariant!, accumulate_tensor!, accumulate_vol!

include("stokes/PrincipalStresses.jl")
export compute_principal_stresses, compute_principal_stresses!, PrincipalStress

include("stokes/PressureKernels.jl")
export rotate_stress_particles!

include("stokes/VelocityKernels.jl")

# variational Stokes
include("variational_stokes/mask.jl")
export RockRatio, update_rock_ratio!

include("variational_stokes/PressureKernels.jl")

include("variational_stokes/MiniKernels.jl")

include("variational_stokes/SurfacePressure.jl")

include("variational_stokes/StressKernels.jl")

include("variational_stokes/VelocityKernels.jl")

include("stress_rotation/constructors.jl")
export StressParticles

include("stress_rotation/stress_rotation_particles.jl")
export rotate_stress!, stress2grid!

## DYREL solver

include("DYREL/constructors.jl")
include("DYREL/pressure_kernels.jl")
include("DYREL/stress_kernels.jl")
include("DYREL/velocity_kernels.jl")
include("DYREL/velocity_kernels_VS.jl")
include("DYREL/Gershgorin.jl")
include("DYREL/Gershgorin_VS.jl")

# thermal diffusion

include("thermal_diffusion/DiffusionPT.jl")
export PTThermalCoeffs, heatdiffusion_PT!, compute_shear_heating!

# Solver entry points forward their keywords to the backend-trait methods as a
# single `kwargs` NamedTuple. Callers may pass the options either as plain
# keywords or pre-bundled as `kwargs = (; ...)`; both normalize to the same
# NamedTuple here.
function flatten_solver_kwargs(kwargs)
    options = (; kwargs...)
    haskey(options, :kwargs) || return options
    bundle = options.kwargs
    bundle isa NamedTuple ||
        throw(ArgumentError("`kwargs` must be a NamedTuple, got $(typeof(bundle))"))
    return merge(bundle, Base.structdiff(options, (; kwargs = bundle)))
end

# Called after a solver leaves its iteration loop: if the solver did not meet its tolerance,
# warns when `allow_unconverged = true` and throws otherwise. `converged` and `errors` must be
# global (MPI-reduced) values, so that every rank takes the same branch.
function check_convergence(
        converged::Bool, allow_unconverged::Bool, solver, iter, errors::NamedTuple, tolerances::NamedTuple, igg
    )
    converged && return nothing
    fmt(nt) = join(("$k = $(@sprintf("%1.3e", v))" for (k, v) in pairs(nt)), ", ")
    msg = "$solver did not converge in $(Int(iter)) iterations: $(fmt(errors)) " *
        "(tolerances: $(fmt(tolerances)))."
    allow_unconverged || error(msg)
    igg.me == 0 && @warn "$msg Continuing with the unconverged solution; pass `allow_unconverged = false` to throw an error instead."
    return nothing
end
