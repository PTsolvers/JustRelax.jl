## VISCO-ELASTIC STOKES SOLVER
"""
    solve_DYREL!(
        stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, dt, igg;
        kwargs...,
    )

Solve the Stokes system with the self-tuned dynamic relaxation (DYREL) method.

# Arguments (in the following order)
- `stokes`: `JustRelax.StokesArrays` containing the simulation fields.
- `ρg`: buoyancy forces arrays.
- `dyrel`: DYREL-specific parameters and fields.
- `flow_bcs`: `AbstractFlowBoundaryConditions` defining velocity boundary conditions. In 2D,
  `VelocityBoundaryConditions(; dirichlet)` may also prescribe velocities inside the domain.
- `phase_ratios`: `JustPIC.PhaseRatios` for material phase tracking.
- `rheology`: Material properties and rheological laws.
- `args`: Tuple of additional arguments needed to update viscosity, stress, and buoyancy forces.
- `grid`: `Geometry` object carrying grid spacing and staggered-grid coordinates. A legacy
  2D spacing tuple or named tuple is also accepted and converted to a uniform `Geometry`.
- `dt`: Time step.
- `igg`: `IGG` object for global grid information (MPI).

# Keyword Arguments
- `viscosity_cutoff`: Limits for viscosity `(min, max)`. Default: `(-Inf, Inf)`.
- `viscosity_relaxation`: Relaxation factor for viscosity updates. Default: `1.0e-2`.
- `λ_relaxation_DR`: Relaxation factor for dynamic relaxation. Default: `1`.
- `λ_relaxation_PH`: Relaxation factor for Powell-Hestenes iterations. Default: `1`.
- `pressure_relaxation`: Relaxation factor for the Powell-Hestenes pressure update. Default: `1`.
- `anderson_PH`: Depth `m` of the Anderson acceleration of the Powell-Hestenes pressure update, which
  mixes the last `m` passes instead of taking the plain step `P += pressure_relaxation * γ_eff * RP`;
  `0` takes the plain step. Plastic models with a pressure-dependent yield function typically need
  fewer passes with `m = 3`. Default: `0`.
- `iterMax_PH`: Maximum number of Powell-Hestenes passes. Default: `1.0e3`.
- `iterMax_DR`: Maximum number of iterations for each dynamic-relaxation solve. Default: `50.0e3`.
- `iterMax`: Compatibility alias for `iterMax_DR`; used when `iterMax_DR` is not given.
- `total_iterMax`: Maximum number of total dynamic-relaxation iterations, checked after each
  Powell-Hestenes pass, so a solve can exceed it by up to `iterMax_DR`. Default: `50.0e3`.
- `nout`: Output frequency for residuals. Default: `100`.
- `rel_drop`: Drop of the momentum error that ends each inner velocity solve; the inner tolerance is `max(rel_drop · errV, ϵ)`. Default: `1.0e-2`.
- `verbose_PH`: Print Powell-Hestenes iteration info. Default: `true`.
- `verbose_DR`: Print Dynamic Relaxation iteration info. Default: `true`.
- `linear_viscosity`: Whether to use linear viscosity. Default: `false`.
- `free_surface`: Factor θ of the density-gradient free-surface stabilization: `false` (off), `true` (θ = 1, first order and monotone), or a real in [1/2, 1]; θ = 1/2 is second order but alternates in sign when `dt` exceeds twice the surface relaxation time. Default: `false`.
- `update_material`: Recompute viscosity and buoyancy from `rheology`. Set to `false` when
  those fields are prescribed by the caller. Default: `true`.

Options may be passed either as plain keywords or bundled as a single
`kwargs = (; ...)` NamedTuple.
"""
function solve_DYREL!(stokes::JustRelax.StokesArrays, args...; kwargs...)
    reject_incompressible_cap(rheology_of(args), "`solve_DYREL!`")
    return solve_DYREL!(backend(stokes), stokes, args...; kwargs = flatten_solver_kwargs(kwargs))
end

# entry point for extensions
solve_DYREL!(::ModuleTrait, stokes, args...; kwargs) = _solve_DYREL!(stokes, args...; kwargs...)

"""
    solve_VariationalDYREL!(stokes, ρg, dyrel, flow_bcs, phase_ratios, ϕ,
        rheology, args, grid, dt, igg; kwargs...)

Solve the 2D or 3D variational Stokes problem with DYREL relaxation and the
`RockRatio` volume weights. This is a separate entry point from
`solve_DYREL!`; the latter remains the standard, unweighted DYREL solver.

Center fractions weight pressure and normal stress, vertex fractions weight
shear stress, and face fractions weight momentum rows. Rows whose volume
fraction vanishes are eliminated rather than solved with air properties.

# Arguments (in the following order)
- `stokes`: `JustRelax.StokesArrays` containing the simulation fields.
- `ρg`: buoyancy forces arrays.
- `dyrel`: DYREL-specific parameters and fields, built with the same `ϕ`.
- `flow_bcs`: `AbstractFlowBoundaryConditions` defining velocity boundary conditions. In 2D,
  `VelocityBoundaryConditions(; dirichlet)` may also prescribe velocities inside the domain.
- `phase_ratios`: `JustPIC.PhaseRatios` for material phase tracking.
- `ϕ`: `JustRelax.RockRatio` carrying the cell, vertex and face volume fractions.
- `rheology`: Material properties and rheological laws.
- `args`: Tuple of additional arguments needed to update viscosity, stress, and buoyancy forces.
- `grid`: `Geometry{2}` or `Geometry{3}` carrying grid spacing and staggered-grid coordinates.
  Legacy spacing tuples are also accepted. The 3D variational solver requires uniform,
  nonperiodic grids.
- `dt`: Time step.
- `igg`: `IGG` object for global grid information (MPI).

# Keyword Arguments
- `air_phase`: Phase index excluded from material averages; `0` disables the correction. Default: `0`.
- `viscosity_cutoff`: Limits for viscosity `(min, max)`. Default: `(-Inf, Inf)`.
- `viscosity_relaxation`: Relaxation factor for viscosity updates. Default: `1.0e-2`.
- `λ_relaxation_DR`: Relaxation factor for dynamic relaxation. Default: `1`.
- `λ_relaxation_PH`: Relaxation factor for Powell-Hestenes iterations. Default: `1`.
- `pressure_relaxation`: Relaxation factor for the Powell-Hestenes pressure update. Default: `1`.
- `anderson_PH`: Depth `m` of the Anderson acceleration of the Powell-Hestenes pressure update
  (local update and volumetric-mode relaxation together); `0` takes the plain update. Plastic models
  with a pressure-dependent yield function typically need fewer passes with `m = 3`. Default: `0`.
- `iterMax_PH`: Maximum number of Powell-Hestenes passes. Default: `1.0e3`.
- `iterMax_DR`: Maximum number of iterations for each dynamic-relaxation solve. Default: `50.0e3`.
- `iterMax`: Alias for `iterMax_DR`; used when `iterMax_DR` is not given.
- `total_iterMax`: Maximum number of total dynamic-relaxation iterations, checked after each
  Powell-Hestenes pass, so a solve can exceed it by up to `iterMax_DR`. Default: `50.0e3`.
- `nout`: Output frequency for residuals. Default: `100`.
- `rel_drop`: Drop of the momentum error that ends each inner velocity solve; the inner tolerance is `max(rel_drop · errV, ϵ)`. Default: `1.0e-2`.
- `verbose_PH`: Print Powell-Hestenes iteration info. Default: `true`.
- `verbose_DR`: Print Dynamic Relaxation iteration info. Default: `true`.
- `linear_viscosity`: Whether to use linear viscosity. Default: `false`.
- `free_surface`: Factor θ of the density-gradient free-surface stabilization: `false` (off), `true` (θ = 1, first order and monotone), or a real in [1/2, 1]; θ = 1/2 is second order but alternates in sign when `dt` exceeds twice the surface relaxation time. Default: `false`.
- `surface_pressure`: Prescribed compressive pressure on the embedded rock–air interface;
  `nothing` (default), a real scalar, or a cell-centered field shaped like `stokes.P`.
  Extend fields smoothly through the interface stencil. Requires `flow_bcs.free_surface = false`.

Options may be passed either as plain keywords or bundled as a single
`kwargs = (; ...)` NamedTuple.
"""
function solve_VariationalDYREL!(stokes::JustRelax.StokesArrays, args...; kwargs...)
    reject_incompressible_cap(rheology_of(args), "`solve_VariationalDYREL!`")
    return solve_VariationalDYREL!(
        backend(stokes), stokes, args...; kwargs = flatten_solver_kwargs(kwargs)
    )
end

solve_VariationalDYREL!(::ModuleTrait, stokes, args...; kwargs) =
    _solve_VariationalDYREL!(stokes, args...; kwargs...)

function _solve_DYREL!(
        stokes::JustRelax.StokesArrays,
        ρg,
        dyrel,
        flow_bcs::AbstractFlowBoundaryConditions,
        phase_ratios::JustPIC.PhaseRatios,
        rheology,
        args,
        grid::Geometry{N},
        dt,
        igg::IGG;
        viscosity_cutoff = (-Inf, Inf),
        viscosity_relaxation = 1.0e-2,
        λ_relaxation_DR = 1,
        λ_relaxation_PH = 1,
        pressure_relaxation = 1,
        anderson_PH = 0,
        iterMax = nothing,
        iterMax_PH = 1.0e3,
        iterMax_DR = isnothing(iterMax) ? 50.0e3 : iterMax,
        total_iterMax = 50.0e3,
        nout = 100,
        rel_drop = 1.0e-2,
        verbose_PH = true,
        verbose_DR = true,
        linear_viscosity = false,
        free_surface = false,
        update_material = true,
        timer = nothing,
        kwargs...,
    ) where {N}

    check_free_surface(free_surface)
    validate(dyrel.preconditioner, stokes, flow_bcs, free_surface)
    solve_section = solve_begin!(timer, "solve_DYREL!", () -> @synchronize, stokes)

    check_periodic_bcs(stokes, flow_bcs, igg, grid.di)
    check_velocity_dirichlet(flow_bcs, @velocity(stokes))
    dirichlet = velocity_dirichlet(flow_bcs)
    if any(JustRelax.has_dirichlet, dirichlet)
        foreach(JustRelax.apply_interior_dirichlet!, @velocity(stokes), @residuals(stokes.R), dirichlet)
        # copy prescribed seam values to their periodic partners before the first residual
        _flow_bcs!(flow_bcs, @velocity(stokes))
        update_halo!(@velocity(stokes)...)
    end

    @copy stokes.P0 stokes.P

    dim = Val(N)
    _di = grid._di
    ni = size(stokes.P)

    residuals = @residuals(stokes.R)
    fields = dyrel_fields(dyrel, dim)
    # the residual norms (viscosity included) and the Rayleigh quotient count each overlap entry on
    # its owner only, and no prescribed velocity; the velocity scale includes prescribed velocities
    weightV = map(owned_cells, residuals)
    weightR = map(JustRelax.exclude_dirichlet, weightV, residuals, values(dirichlet))
    weightP = owned_cells(stokes.R.RP)
    weightη = owned_cells.((stokes.viscosity.η, stokes.viscosity.ηv))
    nR = ntuple(d -> free_count_mpi(weightV[d], weightR[d], ("Rx", "Ry", "Rz")[d]), dim)
    weightRP = without_free_surface_row(weightP, flow_bcs, dim)
    nP = masked_count_mpi(weightRP, "RP")
    Vi = velocity_unknowns(@velocity(stokes), residuals, dim)
    lx, lx_dx = residual_lengths(grid)

    # each call starts without pseudo-transient momentum or damping from an earlier call
    foreach(A -> fill!(A, zero(eltype(A))), (fields.dVdτ..., fields.dV..., fields.R0..., fields.cV...))

    for Aij in @tensor_center(stokes.ε_pl)
        Aij .= 0.0
    end

    # reset plastic multiplier at the beginning of the time step
    stokes.λ .= 0.0
    reset_dyrel_vertex_λ!(dyrel_vertex_λ(stokes, dim))

    converged = false
    err_min = Inf
    errV0 = ntuple(_ -> 1.0, dim)
    errPt0 = 1.0
    iter = 0
    ϵ = dyrel.ϵ
    err = 2 * ϵ
    err_evo_tot = Float64[]
    err_evo_V = Float64[]
    err_evo_P = Float64[]
    err_evo_it = Float64[]
    # small pressure correction θc = P_num + ΔPψ = γ_eff·RP + ΔPψ, assembled by the stress kernel and
    # read (alongside the separately-differenced P) by the momentum kernel. Reuses the dyrel.P_num
    # scratch — P_num is no longer materialized separately.
    θc = dyrel.P_num
    P_trial = trial_pressure_buffer(stokes.P, rheology)
    anderson = iszero(anderson_PH) ? nothing : anderson_history(stokes.P, anderson_PH)
    itAA, err_PH_prev = 0, Inf
    pressure_mean = pressure_mean_secant(free_surface, stokes.P)

    # recompute all the DYREL variables
    if update_material
        @timed_section timer "material update" begin
            compute_viscosity!(stokes, phase_ratios, args, rheology, viscosity_cutoff)
            compute_ρg!(ρg, phase_ratios, rheology, args)
        end
    end
    @timed_section timer "pseudo-time-step update" begin
        DYREL!(dyrel, stokes, rheology, phase_ratios, grid.di, dt; CFL = dyrel.CFL)
        if !iszero(free_surface)
            apply_free_surface_diagonal!(fields.D[N], fields.λmaxV[N], ρg[end], grid.di.center, dt * free_surface, periodic_dims(stokes))
            update_dτV_α_β!(dyrel)
        end
    end
    # A box-top free surface makes the domain open, and a uniform pressure shift then pushes on it
    mode_compliance = flow_bcs.free_surface ? zero(eltype(dyrel.ηb)) : volumetric_compliance_total(dyrel.ηb, weightP)
    # reciprocal viscosity for the 3D edge harmonic means; the stress kernel keeps it current
    η_inv = inv.(stokes.viscosity.η)
    τ_trial = trial_buffers(stokes)

    # viscosity before each outer update, for the viscosity residual
    η_previous = linear_viscosity ? nothing : (similar(stokes.viscosity.η), similar(stokes.viscosity.ηv))
    # viscosities the current pseudo-time steps were computed from
    viscosities = (stokes.viscosity.η, stokes.viscosity.ηv)
    η_bound = linear_viscosity ? nothing : reference_viscosity(dyrel.preconditioner, viscosities)
    # floor reference of the residual scales: the largest stress of this solve
    σ_ref = zero(ϵ)

    # solver state read by the preconditioner
    (; preconditioner) = dyrel
    ctx = (;
        stokes, momentum_pressure = stokes.P, ϕ = nothing, air_phase = 0, viscosities, dyrel, fields, residuals, θc, ρg, flow_bcs, grid, rheology, phase_ratios, dt, dirichlet,
        free_surface, linear_viscosity, η_bound, weightR, nR, trim = (A, d) -> A, lx, nout, dim, timer,
    )
    setup!(preconditioner, ctx)

    # Powell-Hestenes iterations
    # One pass more than iterMax_PH: when a limit ends the solve, the extra pass only measures the
    # residual of the final fields and stops before its velocity solve, so `err` and `converged`
    # describe the returned fields, as they do for a converged solve.
    final_check = false
    for itPH in 1:(Int(iterMax_PH) + 1)
        final_check = itPH > iterMax_PH || iter > total_iterMax
        @timed_section timer "PH iteration" begin
            update_material && @timed_section timer "material update" update_ρg!(ρg, phase_ratios, rheology, args)

            # compute divergence, deviatoric strain rate and pressure residual in one pass
            @timed_section timer "strain rate and pressure residual" compute_∇V_strain_rate_RP!(stokes, dyrel, rheology, phase_ratios, _di, ni, dt, true; args...)

            @timed_section timer "stress" begin
                # compute deviatoric stress, refresh τII viscosity, and assemble θc = γ_eff·RP + ΔPψ in one pass
                linear_viscosity || foreach(copyto!, η_previous, (stokes.viscosity.η, stokes.viscosity.ηv))
                compute_stress_viscosity_DYREL!(dim, τ_trial, stokes, θc, dyrel.γ_eff, rheology, phase_ratios, λ_relaxation_PH, dt, viscosity_relaxation, args, viscosity_cutoff, linear_viscosity; η_inv)
                errη = linear_viscosity ? zero(ϵ) : max(
                        viscosity_residual(stokes.viscosity.η, η_previous[1], viscosity_relaxation, weightη[1]),
                        viscosity_residual(stokes.viscosity.ηv, η_previous[2], viscosity_relaxation, weightη[2]),
                    )
            end
            @timed_section timer "halo exchange" update_stress_halo!(stokes, dim, linear_viscosity)
            @timed_section timer "boundary conditions" free_surface_pressure_bcs!(stokes, flow_bcs, ρg, grid.di, dt * free_surface, dim, θc)

            @timed_section timer "PH residual" begin
                @parallel (@idx ni) compute_PH_residual_V!(
                    residuals...,
                    @velocity(stokes)...,
                    stokes.P,
                    stokes.ΔPψ,
                    @stress(stokes)...,
                    ρg...,
                    _di.center,
                    _di.vertex,
                    dt * free_surface,
                    dirichlet,
                )
            end

            # pressure residual stokes.R.RP already computed in compute_∇V_strain_rate_RP! above

            @timed_section timer "convergence check" begin
                # Residual check: momentum against the deviatoric stress scale, continuity against the
                # velocity scale, both over the domain length, so that ϵ does not depend on the units.
                σ_scale, Vspan, σ_ref = residual_scales(stokes, Vi, weightP, weightV, lx, lx_dx, ϵ, σ_ref)
                errV = ntuple(d -> masked_rms_mpi(weightR[d], residuals[d], nR[d]) * lx / σ_scale, dim)
                RP_rms = masked_rms_mpi(weightRP, stokes.R.RP, nP)
                errPt = RP_rms * lx / Vspan
                err = maximum((errV..., errPt, errη))
                itAA, err_PH_prev = anderson_restart(itAA, err, err_PH_prev)
                if itPH ≤ 2
                    errV0 = map(x -> x + eps(), errV)
                    errPt0 = errPt + eps()
                end

                if verbose_PH && igg.me == 0
                    errV_msg = join(
                        ntuple(d -> @sprintf("R%d=%1.3e %1.3e", d, errV[d], errV[d] / errV0[d]), dim),
                        ", ",
                    )
                    @printf("itPH = %02d iter = %06d iter/nx = %03d, err = %1.3e - norm[%s, Rp=%1.3e %1.3e, η=%1.3e] \n", itPH, iter, iter / ni[1], err, errV_msg, errPt, errPt / errPt0, errη)
                end
                isnan(err) && error("NaN detected in outer loop")
                err > 1.0e10 && itPH > 1 && error("Kaboom! Error > 1e10 in outer loop")
                # at least one pass with a pressure update: a warm start can satisfy the test
                # before the pressure has seen the new time step
                converged = err < ϵ && itPH > 1
            end

            if !(converged || final_check)
                # Set tolerance of velocity solve proportional to residual
                if err > err_min * 1.05
                    rel_drop = max(rel_drop * 0.1, 1.0e-3)
                end
                err_min = min(err_min, err)

                # `err_vel = Inf` makes the loop reach its first residual check.
                ϵ_vel = dyrel_inner_tolerance(errV, rel_drop, ϵ)
                err_vel = err_low = Inf
                itPT = 0
                while (err_vel > ϵ_vel && itPT ≤ iterMax_DR)
                    @timed_section timer "DR iteration" begin
                        itPT += 1
                        iter += 1

                        # compute divergence, deviatoric strain rate and pressure residual in one pass
                        @timed_section timer "strain rate and pressure residual" compute_∇V_strain_rate_RP!(stokes, dyrel, rheology, phase_ratios, _di, ni, dt, true; args...)

                        @timed_section timer "stress" begin
                            # Deviatoric stress, τII viscosity refresh, and θc = γ_eff·RP + ΔPψ assembly in one pass.
                            # `err_vel` changes only on residual checks, so the loop can only end on one of those or on
                            # its last iteration; the diagnostics are stored there.
                            # Two calls with a literal `Val` keep the keyword call statically dispatched.
                            trial_pressure!(P_trial, stokes, dyrel.γ_eff, flow_bcs, dim)
                            if iszero(iter % nout) || itPT > iterMax_DR
                                compute_stress_viscosity_DYREL!(dim, τ_trial, stokes, θc, dyrel.γ_eff, rheology, phase_ratios, λ_relaxation_DR, dt, viscosity_relaxation, args, viscosity_cutoff, linear_viscosity; P_trial, η_inv, diagnostics = Val(true))
                            else
                                compute_stress_viscosity_DYREL!(dim, τ_trial, stokes, θc, dyrel.γ_eff, rheology, phase_ratios, λ_relaxation_DR, dt, viscosity_relaxation, args, viscosity_cutoff, linear_viscosity; P_trial, η_inv, diagnostics = Val(false))
                            end
                        end
                        @timed_section timer "halo exchange" update_stress_halo!(stokes, dim, linear_viscosity)
                        @timed_section timer "boundary conditions" free_surface_pressure_bcs!(stokes, flow_bcs, ρg, grid.di, dt * free_surface, dim, θc)
                        inner_step!(preconditioner, ctx, iter)
                        @timed_section timer "boundary conditions" begin
                            _flow_bcs!(flow_bcs, @velocity(stokes), true)
                            free_surface_bcs!(stokes, flow_bcs, grid.di, dim)
                        end
                        # whole overlap: the free-surface stabilization is one-sided in the outermost cells of a rank
                        @timed_section timer "halo exchange" update_overlap_halo_synced!(@velocity(stokes)...)

                        # Residual check, scaled like the outer check with the σ_scale of that check held
                        # fixed within the pass
                        if iszero(iter % nout)
                            errV = check!(preconditioner, ctx, σ_scale)
                            err_vel = maximum(errV)
                            isnan(err_vel) && error("NaN detected in inner loop")
                            err_low = lowest_error(err_vel, err_low, iter)

                            push!(err_evo_tot, err_vel)
                            push!(err_evo_V, err_vel)
                            push!(err_evo_P, errPt)
                            push!(err_evo_it, iter)

                            if verbose_DR && igg.me == 0
                                @printf("it = %d, iter = %d, err = %1.3e \n", itPT, iter, err_vel)
                            end
                        end
                    end
                end
                if itPT > iterMax_DR && igg.me == 0
                    @warn "DYREL velocity solve exhausted iterMax_DR before reaching ϵ_vel" itPH iter itPT iterMax_DR err_vel ϵ_vel maxlog = 10
                end

                @timed_section timer "pressure update" begin
                    # update pressure
                    compute_∇V_strain_rate_RP!(stokes, dyrel, rheology, phase_ratios, _di, ni, dt, false; args...)
                    means = pressure_means(pressure_mean, stokes.P, stokes.R.RP, weightRP, one(eltype(stokes.P)))
                    isnothing(anderson) || copyto!(anderson.f, stokes.P)
                    @. stokes.P += pressure_relaxation * dyrel.γ_eff * stokes.R.RP
                    # In a closed domain the momentum equations see only ∇P, so the update above relaxes
                    # the uniform pressure mode only at the rate 1 - γ_eff/ηb; remove it from the refreshed RP.
                    if !iszero(mode_compliance)
                        compute_∇V_strain_rate_RP!(stokes, dyrel, rheology, phase_ratios, _di, ni, dt, false; args...)
                        relax_volumetric_mode!(stokes.P, stokes.R.RP, dyrel.ηb, true, pressure_relaxation, mode_compliance; weight = weightP)
                    end
                    # Anderson mixes the whole update of the pass, volumetric mode included
                    if !isnothing(anderson)
                        @. anderson.f = stokes.P - anderson.f
                        @. stokes.P -= anderson.f
                        anderson_pressure_update!(stokes.P, anderson, itAA)
                    end
                    correct_pressure_mean!(pressure_mean, means, stokes.P, weightRP, one(eltype(stokes.P)), true, lx / Vspan, ϵ)
                end
            end
        end
        (converged || final_check) && break
    end
    if !converged && igg.me == 0
        @warn "DYREL returned without meeting ϵ — the velocity/pressure fields are not converged" err ϵ iter total_iterMax
    end

    # absorb plastic pressure correction into P (mirrors APT: stokes.P .= θ = P + ΔPψ)
    @. stokes.P += stokes.ΔPψ

    # refresh the ∇V diagnostic from the converged velocity field (it is not stored inside the
    # DYREL/PH loop — see compute_∇V_strain_rate_RP!)
    @parallel (@idx ni) compute_∇V!(stokes.∇V, @velocity(stokes), _di.vertex)

    compute_vorticity!(stokes, _di, ni, dim)

    update_shear_halo!(stokes.ε, stokes.ε_pl, stokes.Δε)
    # the outermost vertices or edges of a rank hold multipliers from one-sided stencils
    update_halo_synced!(dyrel_vertex_λ_tuple(stokes, dim)...)

    shear2center!(stokes.ε)
    shear2center!(stokes.ε_pl)
    shear2center!(stokes.Δε)

    accumulate_tensor!(stokes.EII_pl, stokes.ε_pl, dt)
    accumulate_vol!(stokes.EVol_pl, stokes.ε_vol_pl, dt)

    @parallel (@idx ni .+ 1) multi_copy!(@tensor(stokes.τ_o), @tensor(stokes.τ))
    @parallel (@idx ni) multi_copy!(@tensor_center(stokes.τ_o), @tensor_center(stokes.τ))
    # center shear old stress: mean of the old stress at the vertices or edges that own it
    shear2center!(stokes.τ_o)

    solve_end!(timer, solve_section, () -> @synchronize, converged, iter)

    return (; iter, err_evo_it, err_evo_V, err_evo_P, err_evo_tot, err, converged)

end

function _solve_DYREL!(
        stokes::JustRelax.StokesArrays,
        ρg,
        dyrel,
        flow_bcs::AbstractFlowBoundaryConditions,
        phase_ratios::JustPIC.PhaseRatios,
        rheology,
        args,
        di::Union{NTuple{2, <:Real}, NTuple{3, <:Real}, NamedTuple},
        dt,
        igg::IGG;
        kwargs...,
    )
    grid = JustRelax.legacy_uniform_grid(size(stokes.P), di)
    return _solve_DYREL!(stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, dt, igg; kwargs...)
end

# Dimension-agnostic helpers for DYREL

# History of the type-II Anderson acceleration of the Powell-Hestenes fixed-point iteration
# P ← P + f, f = pressure_relaxation·γ_eff·RP: the plain update `f`, the previous pressure and
# update, ring buffers of depth `m` with their differences ΔX = ΔP and ΔF = Δf, and the host
# Gram matrix G = ΔFᵀΔF and right-hand side b = ΔFᵀf. The inner products run over the cells in
# `weight`: the cells this rank owns, restricted to the `active` cells when a mask is given, so
# every rank computes the same θ as a serial run would.
function anderson_history(P, m::Integer, active = nothing)
    m > 0 || throw(ArgumentError("anderson_PH must be ≥ 0 (got $m)"))
    T = eltype(P)
    weight = owned_cells(P)
    isnothing(active) || (weight .&= active)
    return (;
        f = similar(P), P_prev = similar(P), f_prev = similar(P),
        ΔX = [similar(P) for _ in 1:m], ΔF = [similar(P) for _ in 1:m],
        G = zeros(T, m, m), b = zeros(T, m), weight,
    )
end

# Passes since the last Anderson restart. The history restarts whenever the PH error grows: it
# then spans a non-contracting phase (e.g. inexact early inner solves) and would extrapolate
# the wrong way, so the next step falls back to the plain update.
anderson_restart(k, err, err_prev) = (err > err_prev ? 1 : k + 1), err

# P ← P + f − (ΔX + ΔF)·θ with θ = argmin ‖f − ΔF·θ‖₂. The step vanishes with f, so the
# fixed point RP = 0 is that of the plain update. `k` counts the passes since the last
# restart; k = 1 takes the plain step and starts a new history.
function anderson_pressure_update!(P, history, k)
    (; f, P_prev, f_prev, ΔX, ΔF, G, b, weight) = history
    m = length(ΔX)
    n = min(k - 1, m)
    if k > 1
        slot = (k - 2) % m + 1
        @. ΔX[slot] = P - P_prev
        @. ΔF[slot] = f - f_prev
        for j in 1:n
            G[slot, j] = G[j, slot] = dot_mpi(ΔF[slot], ΔF[j], weight)
        end
    end
    copyto!(P_prev, P)
    copyto!(f_prev, f)
    P .+= f
    iszero(n) && return nothing
    for i in 1:n
        b[i] = dot_mpi(ΔF[i], f, weight)
    end
    # the history columns turn nearly collinear near convergence; pinv drops the
    # directions the update differences cannot resolve
    θ = pinv(@view(G[1:n, 1:n]); rtol = sqrt(eps(eltype(G)))) * @view(b[1:n])
    all(isfinite, θ) || error("Anderson PH: non-finite mixing coefficients θ = $θ")
    for i in 1:n
        @. P -= θ[i] * (ΔX[i] + ΔF[i])
    end
    return nothing
end

@inline function dyrel_fields(dyrel::JustRelax.DYREL, ::Val{2})
    return (
        D = (dyrel.Dx, dyrel.Dy),
        λmaxV = (dyrel.λmaxVx, dyrel.λmaxVy),
        dVdτ = (dyrel.dVxdτ, dyrel.dVydτ),
        dτV = (dyrel.dτVx, dyrel.dτVy),
        dV = (dyrel.dVx, dyrel.dVy),
        βV = (dyrel.βVx, dyrel.βVy),
        cV = (dyrel.cVx, dyrel.cVy),
        αV = (dyrel.αVx, dyrel.αVy),
        R0 = (dyrel.Rx0, dyrel.Ry0),
    )
end

@inline function dyrel_fields(dyrel::JustRelax.DYREL, ::Val{3})
    return (
        D = (dyrel.Dx, dyrel.Dy, dyrel.Dz),
        λmaxV = (dyrel.λmaxVx, dyrel.λmaxVy, dyrel.λmaxVz),
        dVdτ = (dyrel.dVxdτ, dyrel.dVydτ, dyrel.dVzdτ),
        dτV = (dyrel.dτVx, dyrel.dτVy, dyrel.dτVz),
        dV = (dyrel.dVx, dyrel.dVy, dyrel.dVz),
        βV = (dyrel.βVx, dyrel.βVy, dyrel.βVz),
        cV = (dyrel.cVx, dyrel.cVy, dyrel.cVz),
        αV = (dyrel.αVx, dyrel.αVy, dyrel.αVz),
        R0 = (dyrel.Rx0, dyrel.Ry0, dyrel.Rz0),
    )
end

@inline dyrel_fields(::JustRelax.DYREL, ::Val{N}) where {N} = error("Unsupported dimension $N")

function update_stress_halo!(stokes::JustRelax.StokesArrays, ::Val{2}, linear_viscosity)
    if linear_viscosity
        update_halo_synced!(stokes.τ.xx_v, stokes.τ.yy_v, stokes.τ.xy)
    else
        update_halo_synced!(stokes.τ.xx_v, stokes.τ.yy_v, stokes.τ.xy, stokes.viscosity.ηv)
    end
    return nothing
end

function update_stress_halo!(stokes::JustRelax.StokesArrays, ::Val{3}, _linear_viscosity)
    # The 3D momentum kernels use center viscosity directly; only edge shear stresses need halos.
    update_halo_synced!(stokes.τ.yz, stokes.τ.xz, stokes.τ.xy)
    return nothing
end

# The DYREL iterations launch their kernels with `@parallel_async`. ImplicitGlobalGrid exchanges
# halos on its own streams, so the kernels must finish first. A rank without neighbors, or a
# run without a global grid, has nothing to exchange and skips both.
update_halo_synced!(A...) = exchange_synced!(update_halo!, A...)
update_overlap_halo_synced!(A...) = exchange_synced!(update_overlap_halo!, A...)

function exchange_synced!(exchange!::F, A...) where {F}
    ImplicitGlobalGrid.grid_is_initialized() || return nothing
    any(!=(MPI.PROC_NULL), ImplicitGlobalGrid.global_grid().neighbors) || return nothing
    @synchronize
    exchange!(A...)
    return nothing
end

# Tolerance of an inner velocity solve: a drop of `rel_drop` in the momentum error, which is the
# residual the inner solve measures. The floor `ϵ` keeps an identically zero momentum residual
# (boundary-driven flow) from setting a zero tolerance and running to `iterMax_DR`.
dyrel_inner_tolerance(errV, rel_drop, ϵ) = max(maximum(errV) * rel_drop, ϵ)

# Secant correction of the mean pressure under the free-surface stabilization. The stabilization
# resists a uniform uplift of the free surface with a stiffness proportional to θΔt and the density
# jump, so the constant pressure mode, which drives that uplift, changes the divergence little and
# the plain update relaxes it slowly. Each pass, a secant on the last two pairs of weighted means
# (P̄, R̄) of the pressure and of its residual shifts the pressure uniformly toward R̄ = 0. The state
# is `nothing` without the stabilization, which leaves every other solve untouched.
function pressure_mean_secant(free_surface, P)
    return iszero(free_surface) ? nothing : (P̄ = Ref(convert(eltype(P), NaN)), R̄ = Ref(convert(eltype(P), NaN)))
end

# Means over the cells in `weight`, each weighted by `fraction` (the rock fraction, or one): the
# pressure P̄, the residual R̄, and the share |R̄| / rms(RP) the constant mode takes of the residual.
pressure_means(::Nothing, P, RP, weight, fraction) = nothing
function pressure_means(::NamedTuple, P, RP, weight, fraction)
    T = eltype(P)
    W = sum_mpi((w, f) -> w ? T(f) : zero(T), weight, fraction)
    P̄ = sum_mpi((w, f, p) -> w ? f * p : zero(T), weight, fraction, P) / W
    R̄ = sum_mpi((w, f, r) -> w ? f * r : zero(T), weight, fraction, RP) / W
    R² = sum_mpi((w, f, r) -> w ? f * abs2(r) : zero(T), weight, fraction, RP) / W
    return (; P̄, R̄, share = iszero(R²) ? zero(T) : abs(R̄) / sqrt(R²), W)
end

# Shift of the pressure in `mask` after the pass update. `means` are those measured before the
# update; `scale` turns R̄ into the units of the PH error, so |R̄|·scale < ϵ needs no correction.
correct_pressure_mean!(::Nothing, means, P, weight, fraction, mask, scale, ϵ) = nothing
function correct_pressure_mean!(secant::NamedTuple, means, P, weight, fraction, mask, scale, ϵ)
    T = eltype(P)
    (; P̄, R̄, share, W) = means
    P̄_prev, R̄_prev = secant.P̄[], secant.R̄[]
    secant.P̄[], secant.R̄[] = P̄, R̄
    isnan(R̄_prev) && return nothing
    abs(R̄) * scale < ϵ / 10 && return nothing
    # Shift only while the constant mode carries most of the residual (|R̄| ≥ 0.7 rms(RP)). With a
    # smaller share, typical of compressible-elastic states, the mean is not the slow mode, and
    # shifting it perturbs the pass without shortening the solve.
    share < 0.7 && return nothing
    ΔR̄, ΔP̄ = R̄ - R̄_prev, P̄ - P̄_prev
    (iszero(ΔP̄) || abs(ΔR̄) ≤ sqrt(eps(T)) * abs(R̄)) && return nothing
    P̄_now = sum_mpi((w, f, p) -> w ? f * p : zero(T), weight, fraction, P) / W
    δ = P̄ - R̄ * ΔP̄ / ΔR̄ - P̄_now
    # A secant across a nearly flat R̄ extrapolates far; the shift stays within 10 mean-pressure steps.
    bound = 10 * max(abs(ΔP̄), abs(P̄_now - P̄))
    δ = clamp(δ, -bound, bound)
    @. P += ifelse(mask, δ, zero(T))
    return nothing
end

@inline volumetric_compliance(ηb) = ηb > 0 ? inv(ηb) : zero(ηb)

# Total compliance of the valid pressure rows. Zero for an incompressible rheology, where the
# uniform volumetric mode carries no pressure correction and `relax_volumetric_mode!` is a no-op.
function volumetric_compliance_total(ηb, mask)
    return sum_mpi((ηbᵢ, valid) -> valid ? volumetric_compliance(ηbᵢ) : zero(ηbᵢ), ηb, mask)
end

# The uniform volumetric correction assumes a uniform pressure shift exerts no force, which holds
# only in a closed domain. A traction-free rock–void interface is pushed by the shift, so there
# the mode couples to the velocities and the correction δ = ΣRP / compliance drives the pressure
# without bound.
function volumetric_mode_closed(ϕ::JustRelax.RockRatio)
    return iszero(sum_mpi(x -> x < 1, ϕ.center))
end

# Variational counterpart: a uniform shift of the retained pressures moves each residual by
# `ϕ.center / ηb`, because the continuity residual is weighted by the rock fraction.
function volumetric_compliance_total(ηb, ϕ::JustRelax.RockRatio, mask)
    return sum_mpi(
        (ηbᵢ, ϕᵢ, valid) -> valid ? ϕᵢ * volumetric_compliance(ηbᵢ) : zero(ηbᵢ),
        ηb, ϕ.center, mask,
    )
end

# `weight` selects the cells summed for the correction, e.g. `mask` restricted to the owned cells;
# the correction is applied to every cell of `mask`, overlaps included.
function relax_volumetric_mode!(P, RP, ηb, mask, relaxation = 1, compliance = volumetric_compliance_total(ηb, mask); weight = mask)
    iszero(compliance) && return nothing
    δ = sum_mpi((RPᵢ, w) -> w ? RPᵢ : zero(RPᵢ), RP, weight) / compliance
    @. P += ifelse(mask, relaxation * δ, zero(δ))
    return nothing
end

@inline rayleigh_quotient(numerator, denominator) = iszero(denominator) ? zero(denominator) : abs(numerator) / denominator

# Rayleigh quotient ΔVᵀAΔV / ΔVᵀDΔV of the preconditioned operator D⁻¹A, with `residuals` already
# divided by `D`. D⁻¹A is symmetric only in the inner product weighted by `D` and, on a nonuniform
# grid, the control volumes (see `rayleigh_weight!`): without the weight, the quotient can lie
# outside its spectrum.
function masked_λminV(dV::NTuple{N}, D::NTuple{N}, residuals::NTuple{N}, residuals0::NTuple{N}, masks::NTuple{N}) where {N}
    numerator = sum(ntuple(d -> sum_mpi((m, dv, Dᵢ, r, r0) -> m ? dv * Dᵢ * (r - r0) : zero(dv), masks[d], dV[d], D[d], residuals[d], residuals0[d]), Val(N)))
    denominator = sum(ntuple(d -> sum_mpi((m, dv, Dᵢ) -> m ? Dᵢ * abs2(dv) : zero(dv), masks[d], dV[d], D[d]), Val(N)))
    return rayleigh_quotient(numerator, denominator)
end

# Weight of the Rayleigh quotient of D⁻¹A: `D` times the control volumes, written to `B`. On a uniform
# grid the control volume cancels in the quotient, and the weight is `D` itself.
rayleigh_weight!(B, D, di) = rayleigh_weight!(B, D, di.center, di.vertex)
rayleigh_weight!(B, D, ::NTuple{N, Number}, ::NTuple{N, Number}) where {N} = D
function rayleigh_weight!(B, D, di_center::NTuple{N, AbstractVector}, di_vertex::NTuple{N, AbstractVector}) where {N}
    ntuple(Val(N)) do d
        # a momentum row lies on a face: between cell centers along `d`, between vertices across it
        widths = ntuple(k -> k == d ? di_center[k] : di_vertex[k], Val(N))
        @parallel (@idx size(D[d])) scale_by_widths!(B[d], D[d], widths)
    end
    return B
end

@parallel_indices (I...) function scale_by_widths!(B, A, widths::NTuple{N}) where {N}
    B[I...] = A[I...] * prod(ntuple(k -> widths[k][I[k]], Val(N)))
    return nothing
end

# Viscosity residual of a nonlinear rheology: the RMS of |log(h(τ) / η)| over the points `mask`
# selects, recovered from the relaxed update log η_new = log η + ν log(h(τ) / η). The momentum and
# continuity residuals use the stress of the previous viscosity, so they alone can be small while η
# is still far from the viscosity its stress implies. `mask` must select each overlap entry on one
# rank only, as `owned_cells` does, or the value depends on the number of ranks.
function viscosity_residual(η_new, η_old, ν, mask)
    sum_sq = sum_mpi((m, a, b) -> m ? abs2(log(a / b)) : zero(a), mask, η_new, η_old)
    return sqrt(sum_sq / max(sum_mpi(m -> m ? 1.0 : 0.0, mask), 1)) / ν
end

# The Gershgorin bound that sets the pseudo-time steps scales with the viscosity. A nonlinear
# viscosity updated between two refreshes of the bound can outgrow it, and the damped iteration
# then diverges. The bound is refreshed early once any viscosity exceeds `VISCOSITY_DRIFT_FACTOR`
# times the value it was computed from; a falling viscosity only makes the bound conservative.
const VISCOSITY_DRIFT_FACTOR = 1.5
viscosity_outgrew_bound(η, η_bound) = maximum_mpi((a, b) -> a / b, η, η_bound) > VISCOSITY_DRIFT_FACTOR
viscosity_outgrew_bound(η::Tuple, η_bound::Tuple) = any(map(viscosity_outgrew_bound, η, η_bound))

# Growth of the momentum error above its smallest value in one velocity solve that marks divergence.
# The error of a stable solve is not monotone, and a viscosity update can raise it, so the limit
# leaves room for both.
const RESIDUAL_GROWTH_LIMIT = 1.0e3

# Smallest momentum error of the velocity solve up to iteration `iter`, given the error `err` of this
# check and the smallest one `err_low` of the earlier checks, `Inf` at the first
function lowest_error(err, err_low, iter)
    err > RESIDUAL_GROWTH_LIMIT * err_low && error("DYREL velocity solve diverges: at iteration $iter the momentum error is $err, more than $RESIDUAL_GROWTH_LIMIT times its smallest value $err_low in this velocity solve. The pseudo-time step is too large for the momentum operator, or the free-surface stabilization makes the operator indefinite; use a smaller `CFL`, with a free surface a smaller time step, or another preconditioner")
    return min(err, err_low)
end
