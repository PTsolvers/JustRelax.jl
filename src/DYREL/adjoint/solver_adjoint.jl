"""
    solve_VariationalDYREL_adjoint!(
        stokes, stokes_ad, ρg, dyrel, flow_bcs, phase_ratios, ϕ, rheology, args, grid, dt, igg;
        maskV, maskP, air_phase, kwargs...,
    )

Adjoint entry point called by `solve_VariationalDYREL!(...; adjoint=true)` after the forward
iterations converge and before history-dependent state is updated. It works on the reduced
(rock) space of the variational solver: `ϕ`, the velocity masks `maskV` and the pressure mask
`maskP` are those of the converged forward solve and stay frozen. Adjoint velocities and
pressures of eliminated rows and cells are held at zero, like their forward counterparts.

Nonlinear viscosity is differentiated as the converged stress-based constitutive relation
`η = viscosity_τII(stress(η))`; viscosity relaxation is not differentiated.

Every adjoint solve starts from `stokes_ad.λV = 0`, `stokes_ad.λP = 0`, and keeps its own DYREL
iteration state in `stokes_ad`; the forward DYREL state is not modified.

`kwargs` are the forward solve's iteration controls merged with `adjoint_kwargs` of
`solve_VariationalDYREL!` (`adjoint_solver_options`): any of `ϵ`, `total_iterMax`, `nout`,
`verbose_PH`, `pressure_relaxation`, `penalty_factor`, `precond_sweeps` and `restart`. Options not given are those of the forward solve; `ϵ` defaults to the `ϵ` of `dyrel`.

- The full adjoint system is solved with restarted flexible GMRES, restarted every `restart`
  Krylov steps (default `30`; `verbose_PH` logs each cycle) and preconditioned by one pressure
  pass of `precond_sweeps` inner sweeps (default `300`) with a Schur-scaled pressure step. A
  cycle that does not halve the error doubles the pass length, up to 16 times `precond_sweeps`.
- The adjoint penalty is rebuilt from the local converged viscosity, scaled by `penalty_factor`
  (default `20.0`).
- Each pressure pass iterates on its velocity system with damped dynamic relaxation, the
  iteration of the forward solver. It is scaled by the diagonal of the adjoint operator, probed
  once per solve by about 50 reverse sweeps, and takes its step from λmax of the scaled operator,
  estimated by 20 power-iteration sweeps.

Returns `(; stokes_ad, sweeps, time, time_sensitivities, err0, err, ϵ, converged)`: the
adjoint operator applications (`sweeps`), the wall time of the solve and of the sensitivity
pass in seconds, the starting and final error, and the tolerance. A solve that does not
converge throws instead.
"""
function solve_VariationalDYREL_adjoint!(
        stokes,
        stokes_ad,
        ρg,
        dyrel,
        flow_bcs,
        phase_ratios,
        ϕ::JustRelax.RockRatio,
        rheology,
        args,
        grid::Geometry{N},
        dt,
        igg;
        maskV,
        maskP,
        air_phase::Integer = 0,
        pressure_relaxation,
        free_surface,
        total_iterMax,
        nout,
        verbose_PH,
        observation,
        gradients = (;),
        viscosity_cutoff = (-Inf, Inf),
        linear_viscosity = false,
        ϵ = nothing,
        penalty_factor = 20.0,
        precond_sweeps = 300,
        restart = 30,
    ) where {N}
    t0 = time_ns()
    # FGMRES preconditions the pressure step by the Schur scaling, so it wants a small penalty
    factor = adjoint_penalty_factor(penalty_factor)
    dim = Val(N)
    ni = size(stokes.P)
    lx = grid.max_li
    periodic = periodic_dims(stokes)

    size(stokes_ad.R.Rx) == size(stokes.R.Rx) &&
        size(stokes_ad.R.Ry) == size(stokes.R.Ry) || throw(
        ArgumentError("stokes and stokes_ad must use the same periodic boundary allocation")
    )
    get(args, :P, nothing) === stokes.P ||
        throw(ArgumentError("the adjoint solve requires args.P === stokes.P"))
    isnothing(observation) &&
        throw(ArgumentError("an observation region is required for the adjoint solve"))

    igg.me == 0 && @printf("\n######## Running adjoint Stokes solver (variational DYREL) ########\n")

    ## 1. Setup

    # the adjoint iterates with its own DYREL state; the forward one is left untouched
    dyrel_ad = adjoint_dyrel!(stokes_ad, dyrel)
    configure_adjoint_penalty!(dyrel_ad, stokes, ϕ, factor)
    stokes_ad.viscosity.η .= 0
    stokes_ad.viscosity.ηv .= 0
    mask = observation_mask(stokes_ad, grid, observation)
    check_observation_mask(mask, maskV, maskP)

    ## 2. Adjoint residual

    residual! = AdjointOperator(
        stokes, stokes_ad, ρg, dyrel_ad, flow_bcs, phase_ratios, ϕ, rheology, args, grid, dt;
        maskP, air_phase, free_surface, observation = mask, viscosity_cutoff, linear_viscosity,
    )
    (; rV, λ_relaxation, constitutive_scratch) = residual!.fields
    # the unknowns λV live on the momentum rows, the interior of the velocity arrays
    λV = (stokes_ad.λV.Vx, stokes_ad.λV.Vy)
    λVi = map(momentum_rows, λV, rV)

    ## 3. Convergence measures

    # the rows of the forward residual norms, so that ϵ means the same thing
    maskRi = map(A -> norm_rows(A, periodic), maskV)
    rVi = map(A -> norm_rows(A, periodic), rV)
    nV = map(A -> max(sum_mpi(A), 1), maskRi)
    nP = max(sum_mpi(maskP), 1)
    momentum_norms() = ntuple(d -> masked_norm_mpi(maskRi[d], rVi[d]) / √(nV[d]), dim)

    # Every solve starts from λ = 0: the previous time step's λ did not shorten the solve (and
    # lengthened it on fine grids).
    foreach(A -> fill!(A, 0), (λV..., stokes_ad.λP))
    initialize_adjoint_iteration!(stokes_ad, ni)
    seed_observation!(mask)

    # Scale-free measures, so that ϵ does not depend on the units of the problem. The momentum
    # residual is measured against its largest component at λ = 0, the objective's velocity seed.
    # A pressure objective seeds only the continuity adjoint, so its reference is the momentum
    # residual after the first λP update. A reference that is still zero is replaced by the first
    # nonzero residual.
    momentum_reference = Ref(maximum(momentum_norms()))
    if mask.field === :P
        momentum_reference[] = maximum(
            pressure_objective_reference!(stokes_ad, dyrel_ad, pressure_relaxation) do
                initialize_adjoint_iteration!(stokes_ad, ni)
                seed_observation!(mask)
                sweep!(residual!)
                momentum_norms()
            end
        )
    end
    function momentum_error(norms = momentum_norms())
        e = maximum(norms)
        iszero(momentum_reference[]) && (momentum_reference[] = e)
        return iszero(momentum_reference[]) ? zero(e) : e / momentum_reference[]
    end
    # The continuity adjoint is essentially the divergence of λV, so, like the forward
    # `RP·lx/Vspan`, it is measured against the λV scale over the domain length. It has no
    # reference of its own: for a velocity objective it is zero at λ = 0. Before the first
    # velocity update λV = 0 gives no scale, and the check is skipped.
    function continuity_error()
        λV_scale = maximum(map(masked_value_scale, maskV, λVi))
        iszero(λV_scale) && return zero(λV_scale)
        return masked_norm_mpi(maskP, stokes_ad.P) / √(nP) * lx / λV_scale
    end

    ## 4. Inner velocity solver

    # the diagonal of the adjoint operator, probed by reverse sweeps with the frozen tangent,
    # scales the relaxation, whose step comes from λmax of the scaled operator
    inner = AdjointDR(stokes_ad, dyrel_ad, maskV, maskRi, periodic, ϕ, ni)
    D, probe_sweeps = probed_diagonal(residual!, λV, rV, stokes_ad.λP, periodic)
    probe_sweeps += probed_step!(inner, residual!, D, λV, rV, stokes_ad.λP)
    inner_problem = (; residual!, λVi, R = rV, D, nout)

    ## 5. FGMRES iteration

    # The full convergence measure at the current λ; leaves the seeded residual of λ in place.
    # The first call, at the starting λ, gives the initial error of the solve statistics.
    err0 = Ref(NaN)
    function outer_error!(itPH, iter)
        residual!(; schur = false)
        norms = momentum_norms()
        errV = momentum_error(norms)
        errP = continuity_error()
        err = max(errV, errP)
        if verbose_PH && igg.me == 0
            errV_msg = join(
                ntuple(d -> @sprintf("R%d=%1.3e %1.3e", d, norms[d], norms[d] / momentum_reference[]), dim),
                ", ",
            )
            @printf("itPH = %02d iter = %06d iter/nx = %03d, err = %1.3e - norm[%s, Rp=%1.3e] \n", itPH, iter, iter / ni[1], err, errV_msg, errP)
        end
        isnan(err) && error("NaN detected in outer loop")
        err > 1.0e10 && error("Kaboom! Error > 1e10 in outer loop")
        isnan(err0[]) && (err0[] = err)
        return err
    end

    ϵ = something(ϵ, dyrel_ad.ϵ)
    # weights that turn the squared residual into the squared convergence measure
    error_weights = () -> (
        map(n -> inv(n * momentum_reference[]^2), nV)...,
        (lx / maximum(map(masked_value_scale, maskV, λVi)))^2 / nP,
    )
    err, iter, converged = adjoint_fgmres!(
        outer_error!, error_weights, inner, inner_problem, stokes_ad.P, stokes_ad.λP, dyrel_ad,
        maskP, stokes.viscosity.η_vep, pressure_relaxation, ϵ, precond_sweeps, total_iterMax;
        restart, verbose = verbose_PH && igg.me == 0,
    )
    # do not calculate or return sensitivities from an unconverged adjoint state
    converged || error(
        "Variational DYREL adjoint did not converge " *
            "(err=$err, ϵ=$ϵ, iterations=$iter, total_iterMax=$total_iterMax)"
    )

    # the last outer check is a host-side norm, so the device is idle here
    t1 = time_ns()

    ## 6. Sensitivities

    compute_sensitivities!(
        stokes, stokes_ad, ρg, phase_ratios, ϕ, rheology, grid._di, ni, λ_relaxation, dt, igg,
        gradients, args; viscosity_cutoff, free_surface, air_phase, constitutive_scratch,
        observation = mask,
    )
    # copying one element to the host waits for the device on every backend
    Array(view(stokes_ad.λP, 1:1))

    return (;
        stokes_ad, sweeps = iter + probe_sweeps, time = (t1 - t0) / 1.0e9,
        time_sensitivities = (time_ns() - t1) / 1.0e9, err0 = err0[], err, ϵ, converged,
    )
end

"""
    AdjointOperator(
        stokes, stokes_ad, ρg, dyrel, flow_bcs, phase_ratios, ϕ, rheology, args, grid, dt;
        maskP, air_phase, free_surface, observation, viscosity_cutoff, linear_viscosity,
    )

The adjoint operator at the frozen forward state, holding what one reverse sweep needs. The
local stress update, the buoyancy and, for nonlinear viscosity, the viscosity are differentiated
here, once per adjoint solve. `dyrel` is the adjoint's own DYREL state and `observation` the
mask of the objective (`observation_mask`), or `nothing` if the residual is never seeded.

    op(λV, λP; seed = true, schur = true)

leaves the adjoint residuals r_V (in `stokes_ad.V`, its momentum rows in `op.fields.rV`) and
r_P (in `stokes_ad.P`) at `(λV, λP)`, by default the adjoint unknowns. `seed` adds the objective
as −∂J/∂y, or the right-hand side of a pressure pass when one is set (`set_rhs!`); `schur` adds
the penalty term A_pvᵀ γ r_P to r_V, the residual the pressure passes iterate on.
"""
struct AdjointOperator{F, B}
    fields::F                     # forward and adjoint state, frozen tangents, masks
    rhs::B                        # right-hand side of a pressure pass: momentum rows, pressure
    has_rhs::Base.RefValue{Bool}
end

function AdjointOperator(
        stokes, stokes_ad, ρg, dyrel, flow_bcs, phase_ratios, ϕ::JustRelax.RockRatio, rheology,
        args, grid, dt;
        maskP, air_phase, free_surface, observation, viscosity_cutoff, linear_viscosity,
    )
    # Differentiate the unrelaxed plastic multiplier: at convergence λ equals its trial value,
    # and holding the relaxed history constant would scale the plastic tangent by the relaxation.
    λ_relaxation = one(eltype(stokes.P))
    ni = size(stokes.P)
    constitutive_scratch = linear_viscosity ? nothing : implicit_viscosity_scratch(stokes, ϕ)
    isnothing(constitutive_scratch) || check_viscosity_feedback!(
        constitutive_scratch, stokes, rheology, phase_ratios, ϕ, λ_relaxation, dt, args,
        viscosity_cutoff; air_phase,
    )
    stress_law = local_tangent(stokes, rheology, phase_ratios, ϕ, λ_relaxation, dt, args; air_phase)
    ρg_tangent = buoyancy_pressure_tangent(ρg, phase_ratios, rheology, args, ni; air_phase)
    rV = map(momentum_rows, (stokes_ad.V.Vx, stokes_ad.V.Vy), (stokes.R.Rx, stokes.R.Ry))
    fields = (;
        stokes, stokes_ad, ρg, dyrel, flow_bcs, phase_ratios, ϕ, rheology, args,
        _di = grid._di, ni, dt, λ_relaxation, free_surface, air_phase, maskP,
        constitutive_scratch, viscosity_cutoff, ρg_tangent, stress_law, observation, rV,
    )
    return AdjointOperator(fields, (map(similar, rV)..., similar(stokes_ad.P)), Ref(false))
end

# The momentum rows of a velocity array: its interior, of the size of the residual `R`.
momentum_rows(A, R) = @view A[2:(size(R, 1) + 1), 2:(size(R, 2) + 1)]

set_rhs!(op::AdjointOperator, v) = (foreach(copyto!, op.rhs, v); op.has_rhs[] = true; nothing)
clear_rhs!(op::AdjointOperator) = (op.has_rhs[] = false; nothing)

function sweep!(op::AdjointOperator)
    (;
        stokes, stokes_ad, ρg, dyrel, flow_bcs, phase_ratios, ϕ, rheology, args, _di, ni, dt,
        λ_relaxation, free_surface, air_phase, maskP, constitutive_scratch, viscosity_cutoff,
        ρg_tangent, stress_law,
    ) = op.fields
    return variational_adjoint_residual!(
        stokes, stokes_ad, ρg, dyrel, flow_bcs, phase_ratios, ϕ, rheology, args, _di, ni, dt,
        λ_relaxation, free_surface, air_phase, maskP, constitutive_scratch, viscosity_cutoff;
        ρg_tangent, stress_law,
    )
end

function (op::AdjointOperator)(
        λV = (op.fields.stokes_ad.λV.Vx, op.fields.stokes_ad.λV.Vy),
        λP = op.fields.stokes_ad.λP; seed = true, schur = true,
    )
    (; stokes_ad, dyrel, ϕ, _di, ni, observation, rV) = op.fields
    reset_adjoint_residuals!(stokes_ad, ni, λV, λP)
    seed && !op.has_rhs[] && seed_observation!(observation)
    sweep!(op)
    seed && op.has_rhs[] && foreach((r, b) -> r .+= b, (rV..., stokes_ad.P), op.rhs)
    schur && @parallel (@idx ni) adjoint_schur_correction!(
        stokes_ad.V.Vx, stokes_ad.V.Vy, stokes_ad.P, dyrel.γ_eff, dyrel.Dx, dyrel.Dy,
        ϕ, _di.center,
    )
    return nothing
end

# The reduced, boundary-trimmed momentum rows of the residual norms, as in the forward solver. A
# periodic axis has no boundary row to trim.
norm_rows(A, periodic) =
    @views A[ntuple(k -> periodic[k] ? (1:size(A, k)) : (2:(size(A, k) - 1)), ndims(A))...]

# One reverse sweep through the masked forward kernels, in the reverse order of the forward
# update: momentum residual, the converged stress/viscosity relation, strain rate and
# continuity residual, boundary conditions.
# Seeds are set by the caller. The adjoint pressure residual of eliminated cells is dropped.
function variational_adjoint_residual!(
        stokes, stokes_ad, ρg, dyrel, flow_bcs, phase_ratios, ϕ, rheology, args, _di, ni, dt,
        λ_relaxation, free_surface, air_phase, maskP, constitutive_scratch,
        viscosity_cutoff;
        ρg_tangent = buoyancy_pressure_tangent(ρg, phase_ratios, rheology, args, ni; air_phase),
        stress_law = rheology,
    )
    enzyme_compute_PH_residual_V!(
        stokes, stokes_ad, ρg, ϕ, _di, ni, rheology, phase_ratios, args;
        free_surface_dt = dt * free_surface, air_phase, ρg_tangent,
    )
    enzyme_compute_stress_DYREL!(
        stokes, stokes_ad, rheology, phase_ratios, ϕ, λ_relaxation, dt, args,
        viscosity_cutoff, constitutive_scratch; air_phase, stress_law,
    )
    enzyme_compute_∇V_strain_rate_RP!(stokes, stokes_ad, dyrel, rheology, phase_ratios, ϕ, _di, ni, dt, args; air_phase)
    enzyme_flow_bcs!(stokes, stokes_ad, flow_bcs)
    # Keep the pressure adjoint zero in cells eliminated from the variational system.
    stokes_ad.P .*= maskP
    return nothing
end
