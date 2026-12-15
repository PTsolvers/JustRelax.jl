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
- `flow_bcs`: `AbstractFlowBoundaryConditions` defining velocity boundary conditions.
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
- `total_iterMax`: Maximum number of total dynamic-relaxation iterations. Default: `50.0e3`.
- `nout`: Frequency for residual checks and DYREL parameter updates. Default: `100`.
- `rel_drop`: Relative residual drop tolerance. Default: `1.0e-2`.
- `verbose_PH`: Print Powell-Hestenes iteration info. Default: `true`.
- `verbose_DR`: Print Dynamic Relaxation iteration info. Default: `true`.
- `linear_viscosity`: Whether to use linear viscosity. Default: `false`.
- `free_surface`: Include the density-gradient free-surface stabilization term. Default: `false`.
- `η_multiplier`: Optional cell-wise viscosity scaling, given as a named tuple
  `(; center, vertex)` of arrays matching `stokes.viscosity.η` and `.ηv`. Applied right after
  the rheology-driven `compute_viscosity!` and before the DYREL coefficients are built, so
  the preconditioner stays consistent with the scaled viscosity. Pair it with
  `linear_viscosity = true`, otherwise the in-loop τII viscosity refresh overwrites it.
  Default: `nothing`.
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
solve_DYREL!(::CPUBackendTrait, stokes, args...; kwargs) = _solve_DYREL!(stokes, args...; kwargs...)

"""
    solve_VariationalDYREL!(stokes, ρg, dyrel, flow_bcs, phase_ratios, ϕ,
        rheology, args, grid, dt, igg; kwargs...)
    solve_VariationalDYREL!(stokes, stokes_ad, ρg, dyrel, flow_bcs, phase_ratios, ϕ,
        rheology, args, grid, dt, igg; adjoint = true, observation, kwargs...)

Solve the 2D or 3D variational Stokes problem with DYREL relaxation and the
`RockRatio` volume weights. This is a separate entry point from
`solve_DYREL!`; the latter remains the standard, unweighted DYREL solver.

Center fractions weight pressure and normal stress, vertex fractions weight
shear stress, and face fractions weight momentum rows. Rows whose volume
fraction vanishes are eliminated rather than solved with air properties.

# Arguments (in the following order)
- `stokes`: `JustRelax.StokesArrays` containing the simulation fields.
- `stokes_ad`: `JustRelax.AdjointStokesArrays` for the adjoint solve; only needed with
  `adjoint = true`.
- `ρg`: buoyancy forces arrays.
- `dyrel`: DYREL-specific parameters and fields, built with the same `ϕ`.
- `flow_bcs`: `AbstractFlowBoundaryConditions` defining velocity boundary conditions.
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
- `total_iterMax`: Maximum number of total dynamic-relaxation iterations. Default: `50.0e3`.
- `nout`: Frequency for residual checks and DYREL parameter updates. Default: `100`.
- `rel_drop`: Relative residual drop tolerance. Default: `1.0e-2`.
- `verbose_PH`: Print Powell-Hestenes iteration info. Default: `true`.
- `verbose_DR`: Print Dynamic Relaxation iteration info. Default: `true`.
- `linear_viscosity`: Whether to use linear viscosity. Default: `false`.
- `free_surface`: Include the density-gradient free-surface stabilization term. Default: `false`.
- `adjoint`: Run `solve_VariationalDYREL_adjoint!` after convergence and before updating
  history-dependent state. `ϕ` and the validity masks are frozen for the adjoint. Single MPI
  rank only; an unconverged forward or adjoint solve throws an error instead of returning
  sensitivities. Every adjoint solve starts from `stokes_ad.λV = 0`, `stokes_ad.λP = 0`.
  Default: `false`.
  The adjoint keeps its own DYREL iteration state in `stokes_ad`: it rebuilds the
  preconditioner from its own penalty at the current state, and carries its damping over from one
  adjoint solve to the next; the forward DYREL state is not modified.
- `adjoint_kwargs`: Iteration controls of the adjoint solve that differ from the forward's, as
  a NamedTuple with any of `ϵ`, `rel_drop`, `iterMax_PH`, `iterMax_DR` (or `iterMax`),
  `total_iterMax`, `nout`, `verbose_PH`, `verbose_DR`, `pressure_relaxation`,
  `penalty_scaling`, `penalty_factor`, `inner_solver`, `deflation`, `outer_solver`,
  `precond_sweeps`, `restart` and `diagonal`, e.g.
  `adjoint_kwargs = (; ϵ = 1.0e-6, total_iterMax = 100_000, verbose_PH = false)`. Options not
  given are those of the forward solve, except `rel_drop` (default `0.1`). `ϵ` defaults to
  the `ϵ` of `dyrel`. Default: `(;)`.
  The default `outer_solver = :fgmres` solves the full adjoint system with restarted flexible
  GMRES (restarted every `restart` Krylov steps, default `30`; `verbose_PH` logs each cycle),
  preconditioned by one pressure pass of `precond_sweeps` inner sweeps (default `300`)
  with a Schur-scaled pressure step. A restart cycle that does not halve the error doubles the
  pass length, up to 16 times `precond_sweeps`; `outer_solver = :ph` uses the Powell–Hestenes loop.
  The default `penalty_scaling = :local` rebuilds the adjoint penalty and preconditioner from
  the local converged viscosity, with `penalty_factor = 20.0` for `:fgmres` and `320.0` for
  `:ph` unless specified; `penalty_scaling = :global` inherits the forward penalty unchanged
  and takes no `penalty_factor`. The default `inner_solver = :bicgstab` solves the adjoint
  velocity system of each pressure pass with BiCGStab, which needs no damping or eigenvalue
  estimates and tolerates a non-symmetric Jacobian; `inner_solver = :dr` uses damped dynamic
  relaxation. BiCGStab is scaled by the diagonal of the adjoint operator itself, probed once per
  solve by about 50 reverse sweeps (`diagonal = :probed`, the default with `:bicgstab`), or by
  the forward Gershgorin bound (`diagonal = :gershgorin`, the default with `:dr`, which needs
  it). `deflation = k` (`:ph` only) lets BiCGStab deflate the last `k` solution
  increments of the pressure passes, which helps when a few modes converge very slowly, e.g.
  a stiff body enclosed by a weak layer. Default: `0`, no deflation.
- `observation`: Objective `J` of the adjoint solve, required with `adjoint = true`: a box
  `(; field, center, half_width)` with `J = Σ field` over the nodes inside it, or a weighted
  field `(; field, weights)` with `J = Σ weights · field` and `weights` of the size of the
  observed field (see `observation_mask`). `field` is `:Vx`, `:Vy`, `:P` or `:τII`, the second
  invariant of the deviatoric stress at cell centers. Default: `nothing`.
- `gradients`: Optional phase-resolved buffers from `material_controls`, filled by the adjoint
  solve with derivatives with respect to the requested density, stress-law, and viscosity-law
  parameters. Linear and nonlinear viscosity are supported. Default: `(;)`.
- `η_multiplier`: Optional cell-wise viscosity scaling `(; center, vertex)`, applied right after
  the rheology-driven viscosity update, for gradient tests. Pair it with `linear_viscosity = true`.
  Default: `nothing`.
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

solve_VariationalDYREL!(::CPUBackendTrait, stokes, args...; kwargs) =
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
        η_multiplier = nothing,
        kwargs...,
    ) where {N}

    check_periodic_bcs(stokes, flow_bcs, igg, grid.di)

    @copy stokes.P0 stokes.P

    dim = Val(N)
    v_dofs = velocity_dofs(dim, periodic_dims(stokes))
    p_dof = pressure_dof(dim)
    _di = grid._di
    ni = size(stokes.P)

    igg.me == 0 && @printf("\n######## Running forward Stokes solver (DYREL) ########\n")

    residuals = @residuals(stokes.R)
    fields = dyrel_fields(dyrel, dim)
    # the residual norms and the Rayleigh quotient count each overlap entry on its owner only
    weightR = map(owned_cells, residuals)
    weightP = owned_cells(stokes.R.RP)

    residuals0 = fields.R0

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
    errV00 = ntuple(_ -> 1.0, dim)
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
    anderson = iszero(anderson_PH) ? nothing : anderson_history(stokes.P, anderson_PH)
    itAA, err_PH_prev = 0, Inf

    # recompute all the DYREL variables
    if update_material
        compute_viscosity!(stokes, phase_ratios, args, rheology, viscosity_cutoff)
        # impose a cell-wise viscosity scaling the per-phase rheology cannot express. This has to
    # happen before `DYREL!`, so that the Gershgorin bounds and the preconditioner are built
    # from the viscosity the solve actually uses.
    if !isnothing(η_multiplier)
        stokes.viscosity.η .*= η_multiplier.center
        stokes.viscosity.ηv .*= η_multiplier.vertex
    end
    compute_ρg!(ρg[end], phase_ratios, rheology, args)
    end
    DYREL!(dyrel, stokes, rheology, phase_ratios, grid.di, dt; CFL = dyrel.CFL)
    if free_surface
        apply_free_surface_diagonal!(fields.D[N], fields.λmaxV[N], ρg[end], grid.di.center, dt)
        update_dτV_α_β!(dyrel)
    end
    # reciprocal viscosity for the 3D edge harmonic means; the stress kernel keeps it current
    η_inv = inv.(stokes.viscosity.η)

    # viscosity before each outer update, for the viscosity residual
    η_previous = linear_viscosity ? nothing : (similar(stokes.viscosity.η), similar(stokes.viscosity.ηv))
    # viscosities the current Gershgorin bound was computed from
    η_bound = linear_viscosity ? nothing : (copy(stokes.viscosity.η), copy(stokes.viscosity.ηv))

    # Powell-Hestenes iterations
    for itPH in 1:Int(iterMax_PH)
        update_material && update_ρg!(ρg, phase_ratios, rheology, args)

        # compute divergence, deviatoric strain rate and pressure residual in one pass
        compute_∇V_strain_rate_RP!(stokes, dyrel, rheology, phase_ratios, _di, ni, dt, true; args...)

        # compute deviatoric stress, refresh τII viscosity, and assemble θc = γ_eff·RP + ΔPψ in one pass
        linear_viscosity || foreach(copyto!, η_previous, (stokes.viscosity.η, stokes.viscosity.ηv))
        compute_stress_viscosity_DYREL!(stokes, θc, dyrel.γ_eff, rheology, phase_ratios, λ_relaxation_PH, dt, viscosity_relaxation, args, viscosity_cutoff, linear_viscosity; η_inv)
        errη = linear_viscosity ? zero(ϵ) : max(
                viscosity_residual(stokes.viscosity.η, η_previous[1], viscosity_relaxation),
                viscosity_residual(stokes.viscosity.ηv, η_previous[2], viscosity_relaxation),
            )
        update_stress_halo!(stokes, dim, linear_viscosity)
        free_surface_stress_bcs!(stokes, flow_bcs, dim)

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
        )

        # pressure residual stokes.R.RP already computed in compute_∇V_strain_rate_RP! above

        # Residual check
        errV = ntuple(d -> masked_norm_mpi(weightR[d], residuals[d]) / √(v_dofs[d]), dim)
        errPt = masked_norm_mpi(weightP, stokes.R.RP) / √(p_dof)
        isone(itPH) && (errV0 = map(x -> x + eps(), errV))
        itPH ≤ 2 && (errPt0 = errPt + eps())
        errV_rel = ntuple(d -> min(errV[d] / errV0[d], errV[d]), dim)
        err = maximum((errV_rel..., min(errPt / errPt0, errPt), errη))
        itAA, err_PH_prev = anderson_restart(itAA, err, err_PH_prev)

        if verbose_PH && igg.me == 0
            errV_msg = join(
                ntuple(d -> @sprintf("R%d=%1.3e %1.3e", d, errV[d], errV[d] / errV0[d]), dim),
                ", ",
            )
            @printf("itPH = %02d iter = %06d iter/nx = %03d, err = %1.3e - norm[%s, Rp=%1.3e %1.3e, η=%1.3e] \n", itPH, iter, iter / ni[1], err, errV_msg, errPt, errPt / errPt0, errη)
        end
        isnan(err) && error("NaN detected in outer loop")
        err > 1.0e10 && error("Kaboom! Error > 1e10 in outer loop")
        if err < ϵ
            converged = true
            break
        end

        # Set tolerance of velocity solve proportional to residual
        if err > err_min * 1.05
            rel_drop = max(rel_drop * 0.1, 1.0e-3)
        end
        err_min = min(err_min, err)

        ϵ_vel = err * rel_drop
        itPT = 0
        while (err > ϵ_vel && itPT ≤ iterMax_DR)
            itPT += 1
            iter += 1

            # Pseudo-old dudes (only needed by compute_λminV! on residual-check iterations)
            iszero(iter % nout) && foreach(copyto!, residuals0, residuals)

            # compute divergence, deviatoric strain rate and pressure residual in one pass
            compute_∇V_strain_rate_RP!(stokes, dyrel, rheology, phase_ratios, _di, ni, dt, true; args...)

            # Deviatoric stress, τII viscosity refresh, and θc = γ_eff·RP + ΔPψ assembly in one pass.
            # `err` changes only on residual checks, so the loop can only end on one of those or on
            # its last iteration; the diagnostics (and η_vep for the free surface) are stored there.
            # Two calls with a literal `Val` keep the keyword call statically dispatched.
            if iszero(iter % nout) || itPT > iterMax_DR || flow_bcs.free_surface
                compute_stress_viscosity_DYREL!(stokes, θc, dyrel.γ_eff, rheology, phase_ratios, λ_relaxation_DR, dt, viscosity_relaxation, args, viscosity_cutoff, linear_viscosity; η_inv, diagnostics = Val(true))
            else
                compute_stress_viscosity_DYREL!(stokes, θc, dyrel.γ_eff, rheology, phase_ratios, λ_relaxation_DR, dt, viscosity_relaxation, args, viscosity_cutoff, linear_viscosity; η_inv, diagnostics = Val(false))
            end
            update_stress_halo!(stokes, dim, linear_viscosity)
            free_surface_stress_bcs!(stokes, flow_bcs, dim)
            if !linear_viscosity && viscosity_outgrew_bound((stokes.viscosity.η, stokes.viscosity.ηv), η_bound)
                Gershgorin_Stokes_SchurComplement!(dim, fields.D..., fields.λmaxV..., stokes.viscosity.η, stokes.viscosity.ηv, dyrel.γ_eff, phase_ratios, rheology, grid.di, dt)
                free_surface && apply_free_surface_diagonal!(fields.D[N], fields.λmaxV[N], ρg[end], grid.di.center, dt)
                update_dτV_α_β!(dyrel)
                foreach(copyto!, η_bound, (stokes.viscosity.η, stokes.viscosity.ηv))
            end

            # Velocity residuals + damped pseudo-transient velocity update (fused; the small pressure
            # correction θc = γ_eff·RP + ΔPψ was assembled by the stress kernel above; P stays separate)
            @parallel_async (@idx ni) compute_DR_residual_update_V!(
                residuals...,
                @velocity(stokes)...,
                fields.dVdτ...,
                stokes.P,
                θc,
                @stress(stokes)...,
                ρg...,
                fields.D...,
                fields.αV...,
                fields.βV...,
                fields.dτV...,
                _di.center,
                _di.vertex,
                dt * free_surface,
            )
            _flow_bcs!(flow_bcs, @velocity(stokes), true)
            free_surface_bcs!(
                stokes, flow_bcs, stokes.viscosity.η_vep, grid.di.velocity..., dim
            )
            update_halo_synced!(@velocity(stokes)...)

            # Residual check
            if iszero(iter % nout)

                errV = ntuple(d -> masked_norm_mpi(weightR[d], fields.D[d], residuals[d]) / √(v_dofs[d]), dim)

                if iter == nout
                    errV_scale = maximum(errV) + eps()
                    errV00 = ntuple(_ -> errV_scale, dim)
                end

                errV_ratio = ntuple(d -> errV[d] / errV00[d], dim)
                err = maximum(errV_ratio)
                isnan(err) && error("NaN detected in inner loop")

                push!(err_evo_tot, err)
                push!(err_evo_V, maximum(errV_ratio))
                push!(err_evo_P, errPt / errPt0)
                push!(err_evo_it, iter)

                if verbose_DR && igg.me == 0
                    @printf("it = %d, iter = %d, err = %1.3e \n", itPT, iter, err)
                end
                λminV = compute_λminV!(fields, residuals, residuals0, weightR, ni)
                @parallel (@idx ni) update_cV!(fields.cV, 2 * √(λminV) * dyrel.c_fact)

                # Optimal pseudo-time steps - can be replaced by AD
                Gershgorin_Stokes_SchurComplement!(dim, fields.D..., fields.λmaxV..., stokes.viscosity.η, stokes.viscosity.ηv, dyrel.γ_eff, phase_ratios, rheology, grid.di, dt)
                free_surface && apply_free_surface_diagonal!(fields.D[N], fields.λmaxV[N], ρg[end], grid.di.center, dt)
                linear_viscosity || foreach(copyto!, η_bound, (stokes.viscosity.η, stokes.viscosity.ηv))

                # Select dτ
                update_dτV_α_β!(dyrel)
            end
        end

        # update pressure
        compute_∇V_strain_rate_RP!(stokes, dyrel, rheology, phase_ratios, _di, ni, dt, false; args...)
        if isnothing(anderson)
            @. stokes.P += pressure_relaxation * dyrel.γ_eff * stokes.R.RP
        else
            @. anderson.f = pressure_relaxation * dyrel.γ_eff * stokes.R.RP
            anderson_pressure_update!(stokes.P, anderson, itAA)
        end

        iter > total_iterMax && break
    end

    # absorb plastic pressure correction into P (mirrors APT: stokes.P .= θ = P + ΔPψ)
    @. stokes.P += stokes.ΔPψ

    # refresh the ∇V diagnostic from the converged velocity field (it is not stored inside the
    # DYREL/PH loop — see compute_∇V_strain_rate_RP!)
    @parallel (@idx ni) compute_∇V!(stokes.∇V, @velocity(stokes), _di.vertex)

    compute_vorticity!(stokes, _di, ni, dim)

    update_shear_halo!(stokes.ε, stokes.ε_pl, stokes.Δε)

    shear2center!(stokes.ε)
    shear2center!(stokes.ε_pl)
    shear2center!(stokes.Δε)

    accumulate_tensor!(stokes.EII_pl, stokes.ε_pl, dt)
    accumulate_vol!(stokes.EVol_pl, stokes.ε_vol_pl, dt)

    @parallel (@idx ni .+ 1) multi_copy!(@tensor(stokes.τ_o), @tensor(stokes.τ))
    @parallel (@idx ni) multi_copy!(@tensor_center(stokes.τ_o), @tensor_center(stokes.τ))
    copy_stress_vertices!(stokes, dim)

    return (; iter, err_evo_it, err_evo_V, err_evo_P, err_evo_tot, converged)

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

# The adjoint differentiates the 2D kernels point by point, and its reverse pass adds into
# neighbouring cells, which would need a summing halo exchange across ranks.
function check_adjoint_support(::Val{N}, igg) where {N}
    N == 2 || throw(ArgumentError("the adjoint DYREL solver is implemented in 2D only"))
    nprocs = hasproperty(igg, :nprocs) ? igg.nprocs : 1
    nprocs == 1 || throw(
        ArgumentError("the adjoint DYREL solver does not support MPI yet (nprocs = $nprocs)")
    )
    return nothing
end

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
# halos on its own streams, so the kernels must finish first. A rank without neighbors has
# nothing to exchange and skips both.
function update_halo_synced!(A...)
    any(!=(MPI.PROC_NULL), ImplicitGlobalGrid.global_grid().neighbors) || return nothing
    @synchronize
    update_halo!(A...)
    return nothing
end

# Substitutes a unit scale for a field that is identically zero up to accumulated roundoff, so the
# relative residual norms it normalizes stay finite: the pressure field of a boundary-driven shear
# problem and the velocity field of a hydrostatic one are both of this kind.
#
# The threshold is absolute while the span is dimensional, so a problem nondimensionalized such
# that its true span falls below `sqrt(eps)` has its error deflated instead. Replacing it needs an
# absolute residual scale to fall back on, and no single one covers every problem: the buoyancy
# norm is exactly zero for boundary-driven flow, the pressure span for pure shear. `errPt` has such
# a fallback (see `_solve_VariationalDYREL!`); `errV` does not.
@inline nonzero_span(s) = abs(s) ≤ sqrt(eps(typeof(s))) ? one(s) : s

# Velocity scale of the continuity check `errPt = RP·lx/V`: the velocity magnitude, floored at a
# small fraction of the velocity the pressure span could drive through the stiffest material,
# `Vref = Pspan·lx/η_max`. A field at rest carries round-off noise only, `RP ≈ c·eps·Vref/lx` with
# c ≲ 1, where `errPt` would otherwise compare noise with noise and never converge. Flooring at
# `10·eps/ϵ·Vref` makes that noise read as `≈ 0.1·c·ϵ`, for any tolerance. A moving field is far
# above the floor (2e-9·Vref at ϵ = 1e-6), and even one below it has its relative continuity
# error off by only `floor/V`. The floor does not depend on `dt`, which in a viscous solve can be
# an arbitrary placeholder.
@inline function continuity_velocity_scale(Vscale, Pspan, lx, η_max, ϵ)
    floor_fraction = min(one(Vscale), 10 * eps(typeof(Vscale)) / ϵ)
    V = max(Vscale, floor_fraction * Pspan * lx / η_max)
    return iszero(V) || !isfinite(V) ? one(V) : V
end

# Force density the momentum residuals are measured against: the force that drives the flow, i.e.
# the buoyancy anomaly or, for boundary-driven flow, the deviatoric stress over the domain length.
# The pressure gradient `Pspan/lx` is no such scale in a gravity-driven model: it is dominated by
# the hydrostatic pressure, which balances the mean body force and drives nothing, so a residual
# small against it can leave the driving force barely balanced. A field at rest has a residual of
# hydrostatic round-off, `≈ eps·P/dx`; the floor makes that read as `≈ 0.1ϵ`.
@inline function momentum_force_scale(ρg_anomaly, ρg_rms, τII_max, Pspan, lx, dx_min, ϵ)
    floor_fraction = min(one(ϵ), 10 * eps(typeof(ϵ)) / ϵ * lx / dx_min)
    F = max(ρg_anomaly, τII_max / lx, floor_fraction * max(Pspan / lx, ρg_rms))
    return iszero(F) || !isfinite(F) ? one(F) : F
end

# RMS deviation of the body force from its mean, and its RMS, over the selected cells. A uniform
# body force is balanced by a pressure gradient alone; only its deviation drives flow.
function body_force_scales(ρg, mask = nothing)
    n = max(masked_sum(_ -> 1.0, first(ρg), mask), 1)
    anomaly = total = 0.0
    for f in ρg
        mean = masked_sum(identity, f, mask) / n
        total += masked_sum(abs2, f, mask) / n
        anomaly += masked_sum(x -> abs2(x - mean), f, mask) / n
    end
    return sqrt(anomaly), sqrt(total)
end

masked_sum(f, A, ::Nothing) = sum_mpi(f, A)
masked_sum(f, A, mask) = sum_mpi((m, a) -> m ? f(a) : zero(f(a)), mask, A)
@inline volumetric_compliance(ηb) = ηb > 0 ? inv(ηb) : zero(ηb)

@inline function masked_extrema(mask, A)
    lo = mapreduce((m, a) -> m ? a : typemax(a), min, mask, A)
    hi = mapreduce((m, a) -> m ? a : typemin(a), max, mask, A)
    if MPI.Initialized()
        lo = MPI.Allreduce(lo, MPI.MIN, MPI.COMM_WORLD)
        hi = MPI.Allreduce(hi, MPI.MAX, MPI.COMM_WORLD)
    end
    return lo, hi
end

@inline function masked_value_span(mask, A)
    lo, hi = masked_extrema(mask, A)
    return hi > lo ? hi - lo : zero(eltype(A))
end

@inline function masked_value_scale(mask, A)
    lo, hi = masked_extrema(mask, A)
    return hi > lo ? max(hi - lo, abs(hi), abs(lo)) : zero(eltype(A))
end

# Total compliance of the valid pressure rows. Zero for an incompressible rheology, where the
# uniform volumetric mode carries no pressure correction and `relax_volumetric_mode!` is a no-op.
function volumetric_compliance_total(ηb, mask)
    return sum_mpi((ηbᵢ, valid) -> valid ? volumetric_compliance(ηbᵢ) : zero(ηbᵢ), ηb, mask)
end

# The uniform volumetric correction assumes a uniform pressure shift exerts no force, which holds
# only in a closed domain. A traction-free surface, at the box top or at an embedded rock–void
# interface, is pushed by the shift, so there the mode couples to the velocities and the
# correction δ = ΣRP / compliance drives the pressure without bound.
function volumetric_mode_closed(ϕ::JustRelax.RockRatio, flow_bcs)
    flow_bcs.free_surface && return false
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

function masked_λminV(dV::NTuple{N}, residuals::NTuple{N}, residuals0::NTuple{N}, masks::NTuple{N}) where {N}
    numerator = sum(ntuple(d -> sum_mpi((m, dv, r, r0) -> m ? dv * (r - r0) : zero(dv), masks[d], dV[d], residuals[d], residuals0[d]), Val(N)))
    denominator = sum(ntuple(d -> sum_mpi((m, dv) -> m ? abs2(dv) : zero(abs2(dv)), masks[d], dV[d]), Val(N)))
    return rayleigh_quotient(numerator, denominator)
end

@inline pressure_dof(N) = prod(global_grid_size(N))

# Viscosity residual of a nonlinear rheology: the RMS of |log(h(τ) / η)| over the selected points,
# recovered from the relaxed update log η_new = log η + ν log(h(τ) / η). The momentum and continuity
# residuals use the stress of the previous viscosity, so they alone can be small while η is
# still far from the viscosity its stress implies.
function viscosity_residual(η_new, η_old, ν)
    sum_sq = sum_mpi((a, b) -> abs2(log(a / b)), η_new, η_old)
    return sqrt(sum_sq / sum_mpi(_ -> 1.0, η_old)) / ν
end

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

# Number of momentum unknowns per direction, used to turn the residual norms into per-degree-of-
# freedom quantities. `global_grid_size` counts vertices, so a direction of `n` cells contributes
# its `n - 1` interior faces, or all `n` of them when it is periodic and the two boundary faces
# collapse onto a single unknown.
function velocity_dofs(::Val{N}, periodic::NTuple{N, Bool}) where {N}
    global_size = global_grid_size(Val(N))
    return ntuple(Val(N)) do d
        @inline
        prod(i -> i == d ? global_size[i] - 2 + periodic[d] : global_size[i] - 1, 1:N)
    end
end

function compute_λminV!(fields, residuals, residuals0, weights, ni)
    @parallel (@idx ni) compute_dV!(fields.dV, fields.dVdτ, fields.βV, fields.dτV)
    return masked_λminV(fields.dV, residuals, residuals0, weights)
end

function copy_stress_vertices!(stokes::JustRelax.StokesArrays, ::Val{2})
    stokes.τ_o.xx_v .= stokes.τ.xx_v
    return stokes.τ_o.yy_v .= stokes.τ.yy_v
end

function copy_stress_vertices!(stokes::JustRelax.StokesArrays, ::Val{3})
    stokes.τ_o.xx_v .= stokes.τ.xx_v
    stokes.τ_o.yy_v .= stokes.τ.yy_v
    return stokes.τ_o.zz_v .= stokes.τ.zz_v
end
