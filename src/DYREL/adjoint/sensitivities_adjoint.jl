"""
    compute_sensitivities!(
        stokes, stokes_ad, ρg, phase_ratios, ϕ::RockRatio, rheology, _di, ni, λ_relaxation, dt,
        igg, gradients, args; viscosity_cutoff = (-Inf, Inf), free_surface = false, air_phase = 0,
        constitutive_scratch = nothing, observation = nothing,
    )

Accumulate the sensitivities of the objective functional with respect to the material
parameters, given a converged adjoint state of [`solve_VariationalDYREL_adjoint!`](@ref) in
`stokes_ad.λV` and `stokes_ad.λP`.

Fills

  - `stokes_ad.ρ` -- sensitivity with respect to density,
  - `stokes_ad.viscosity.η` and `stokes_ad.viscosity.ηv` -- sensitivities with respect to the
    center viscosity, read by the center stresses, and the vertex viscosity, read by the vertex
    stresses,
  - each `gradients` entry -- the accumulated phase-wise derivative with respect to every
    use of the requested parameter name. Center arrays include the transpose-interpolated
    vertex contribution; vertex arrays retain that contribution separately for diagnostics.

`gradients` comes from [`material_controls`](@ref) and is keyed directly by parameter name.
Each name is resolved in every supported material-function path before the sensitivity
kernels launch. Masked stress points are skipped. The viscosity and density parameter paths
use the same `air_phase` correction as the forward viscosity and buoyancy updates, and the
continuity-residual paths (bulk modulus and thermal expansion) carry the rock fraction of the
continuity residual.

The adjoint working arrays (`P`, `θ`, the stress tensor and the viscosity fields) are zeroed
on entry, so this has to be called *after* the adjoint iterations have converged and not in
between them. For a `:τII` or `:P` objective, pass the resolved `observation` (from
`observation_mask`): the stress invariant and the plastic pressure correction also depend on the
material directly, and that term is added here.
"""
function compute_sensitivities!(
        stokes,
        stokes_ad,
        ρg,
        phase_ratios,
        ϕ::JustRelax.RockRatio,
        rheology,
        _di,
        ni,
        λ_relaxation,
        dt,
        igg,
        gradients,
        args;
        viscosity_cutoff = (-Inf, Inf),
        free_surface = false,
        air_phase::Integer = 0,
        constitutive_scratch = nothing,
        observation = nothing,
    )
    periodic = periodic_dims(stokes)
    prepare_sensitivities!(stokes_ad, rheology, ni, gradients, igg)
    # τII and ΔPψ depend on the material directly, not only through the solution; the seed of P
    # itself is not read here
    !isnothing(observation) && observation.field in (:τII, :P) && seed_observation!(observation, 1.0)

    # 1. Pull the masked momentum residual back to stress, pressure, plastic pressure
    #    correction, and buoyancy.
    enzyme_compute_PH_residual_V!(
        stokes, stokes_ad, ρg, ϕ, _di, ni; free_surface_dt = dt * free_surface
    )

    # 2. Retain the direct seed for linear rheology, or form the implicit nonlinear seed.
    viscosity_seed, vertex_viscosity_seed = prepare_viscosity_parameter_seed!(
        constitutive_scratch, stokes, stokes_ad, rheology, phase_ratios, ϕ,
        λ_relaxation, dt, args, viscosity_cutoff; air_phase,
    )

    # 3. Pull the corrected stress seeds back to strain rate, pressure, center and vertex
    #    viscosity, and the material parameters used directly by the variational stress kernel.
    compute_stress_sensitivities!(
        stokes, stokes_ad, phase_ratios, ϕ, rheology, λ_relaxation, dt, gradients, args;
        air_phase,
    )

    # 4. Pull the saved center and vertex viscosity seeds back to the material parameters of
    #    the viscosity law.
    compute_viscosity_parameter_gradients!(
        stokes, stokes_ad, phase_ratios, rheology, args, viscosity_cutoff, gradients;
        air_phase, viscosity_seed, vertex_viscosity_seed,
    )

    # 5. Differentiate buoyancy and the continuity residual, form the density derivative, and
    #    fold vertex material gradients into the center fields.
    finish_density_sensitivities!(
        stokes, stokes_ad, ρg, phase_ratios, rheology, args, dt, gradients, periodic,
        _di; air_phase, ϕ,
    )

    return stokes_ad
end

# The center and vertex viscosity seeds: the direct stress-kernel seeds for linear viscosity,
# the implicit seeds for nonlinear viscosity.
function prepare_viscosity_parameter_seed!(
        constitutive_scratch, stokes, stokes_ad, rheology, phase_ratios,
        ϕ::JustRelax.RockRatio, λ_relaxation, dt, args, viscosity_cutoff;
        air_phase::Integer = 0,
    )
    isnothing(constitutive_scratch) && return stokes_ad.viscosity.η, stokes_ad.viscosity.ηv
    enzyme_prepare_variational_implicit_viscosity_τII!(
        constitutive_scratch, stokes, stokes_ad, rheology, phase_ratios, ϕ,
        λ_relaxation, dt, args, viscosity_cutoff; air_phase,
    )
    return constitutive_scratch.η, constitutive_scratch.ηv
end

# Pull the converged stress seeds in `adjoint.τ` (and the plastic pressure correction seed
# `adjoint.θ`) back through the stress kernel, point by point with the rheology active. This
# fills `adjoint.viscosity.η` and `adjoint.viscosity.ηv` and adds the stress-path
# material-parameter derivatives to `gradients`.
function compute_stress_sensitivities!(
        stokes, adjoint, phases, ϕ::JustRelax.RockRatio, rheology, λ_relaxation, dt,
        gradients, args; air_phase::Integer = 0,
    )
    names = keys(gradients)
    parameters = map(material -> _resolve_parameter_paths(material, names, _stress_parameter_paths), rheology)
    stress_args = stress_point_args(
        stokes, rheology, phases, ϕ, λ_relaxation, dt, args;
        τ = (adjoint.τ.xx, adjoint.τ.yy, adjoint.τ.xy_c),
        τ_v = (adjoint.τ.xx_v, adjoint.τ.yy_v, adjoint.τ.xy), τII = adjoint.τ.II,
        ε = (adjoint.ε.xx, adjoint.ε.yy, adjoint.ε.xy), P = adjoint.P,
        η = adjoint.viscosity.η, ηv = adjoint.viscosity.ηv, ΔPψ = adjoint.θ,
        rheology_bar = Enzyme.Active, air_phase,
    )
    # The reverse runs the stress update and stores the outputs it holds constant: with a
    # relaxed λ that moves the forward state, restored below.
    out_center, out_vertex = stress_outputs(stokes)
    outputs = filter(!isnothing, (out_center..., out_vertex...))
    saved = map(copy, outputs)
    differentiate_pointwise_material_kernel!(
        ConvergedStress(compute_stress_DYREL_vertex!), size(phases.vertex),
        map(entry -> entry.vertex, gradients), parameters, stress_args,
    )
    differentiate_pointwise_material_kernel!(
        ConvergedStress(compute_stress_DYREL_center!), size(phases.center),
        map(entry -> entry.center, gradients), parameters, stress_args,
    )
    foreach(copyto!, outputs, saved)
    return nothing
end
