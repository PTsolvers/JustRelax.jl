## VARIATIONAL VISCO-ELASTIC STOKES SOLVER (DYREL)
#
# Variational counterpart of `_solve_DYREL!` (src/DYREL/solver.jl), taking `ϕ::JustRelax.RockRatio`
# after `phase_ratios`; public entry point `solve_VariationalDYREL!`. One method covers 2D and 3D.

function _solve_VariationalDYREL!(
        stokes::JustRelax.StokesArrays,
        stokes_ad::Union{Nothing, JustRelax.AdjointStokesArrays},
        ρg,
        dyrel,
        flow_bcs::AbstractFlowBoundaryConditions,
        phase_ratios::JustPIC.PhaseRatios,
        ϕ::JustRelax.RockRatio,
        rheology,
        args,
        grid::Geometry{N},
        dt,
        igg::IGG;
        air_phase::Integer = 0,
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
        adjoint = false,
        observation = nothing,
        gradients = (;),
        adjoint_kwargs = (;),
        η_multiplier = nothing,
        surface_pressure = nothing,
        kwargs...,
    ) where {N}

    adjoint && isnothing(stokes_ad) &&
        throw(ArgumentError("adjoint = true requires AdjointStokesArrays as the second argument"))
    adjoint && check_adjoint_support(Val(N), igg)

    check_periodic_bcs(stokes, flow_bcs, igg, grid.di)

    N == 3 && reject_periodic_bcs(flow_bcs, "`solve_VariationalDYREL!` in 3D")

    t0 = time_ns()
    dim = Val(N)
    _di = grid._di
    lx = grid.max_li
    dx_min = minimum(minimum_mpi, grid.di.vertex)
    ni = size(stokes.P)
    momentum_pressure = prepare_surface_pressure(stokes.P, surface_pressure, ϕ, flow_bcs)
    periodic = periodic_dims(stokes)
    nthreads = N == 3 ? (32, 4, 1) : (32, 8, 1)
    nblocks = (cld(ni[1], nthreads[1]), cld(ni[2], nthreads[2]), N == 3 ? ni[3] : 1)

    residuals = @residuals(stokes.R)
    fields = dyrel_fields(dyrel, dim)

    # Masks: only count residuals over the valid (rock) part of the domain. `similar` keeps the
    # element type a `Bool`, not a `Bit`: the kernels below write single entries from concurrent
    # threads, and `BitArray` `setindex!` is a non-atomic read-modify-write of a whole 64-bit
    # chunk, so neighbouring columns would race.
    # Shaped like the momentum residual, so a periodic direction carries the seam row here too.
    maskV = ntuple(d -> similar(ϕ.center, Bool, momentum_rows(ni, periodic, d)), dim)
    maskP = similar(ϕ.center, Bool)
    @parallel (@idx ni) update_valid_c_mask!(maskP, ϕ)
    @parallel (@idx ni) update_valid_v_masks!(maskV..., ϕ)
    # velocity interiors, which is what maskV is shaped like; views alias the parent, so these
    # stay current for the whole solve. Momentum row `i` of direction `d` drives `V[d][i + 1]`
    # along `d`, so that axis runs to `1 + size(maskV[d], d)` -- one further when `d` is periodic
    # and the seam face is an unknown. The transverse axes are always the ghosted interior.
    Vi = ntuple(
        d -> @views(
            @velocity(stokes)[d][
                ntuple(k -> k == d ? (2:(1 + size(maskV[d], k))) : (2:(size(@velocity(stokes)[d], k) - 1)), dim)...,
            ]
        ), dim
    )
    # Momentum-residual norms run over the interior only, so that a boundary-condition row cannot
    # set the residual scale; the continuity residual is not trimmed. Trimming mask, residual and
    # preconditioner diagonal identically keeps them index-aligned. A periodic axis has no
    # boundary row to exclude -- every row of it, the seam included, is a genuine unknown -- so it
    # is left whole. At a rank seam a transverse edge row is a cell whose other copy the neighbor
    # keeps, but an edge row along direction `d` is a face both ranks hold: only the rank below
    # keeps it, or no rank would count it.
    on_last_rank = ntuple(k -> igg.coords[k] == igg.dims[k] - 1, dim)
    norm_trim(A, d) = @views A[ntuple(k -> periodic[k] ? (1:size(A, k)) : (2:(size(A, k) - (k != d || on_last_rank[k]))), dim)...]
    maskRi = ntuple(d -> norm_trim(maskV[d], d), dim)
    Ri = ntuple(d -> norm_trim(residuals[d], d), dim)
    R0i = ntuple(d -> norm_trim(fields.R0[d], d), dim)
    dVi = ntuple(d -> norm_trim(fields.dV[d], d), dim)
    Di = ntuple(d -> norm_trim(fields.D[d], d), dim)
    # Divisors that turn the masked L2 norms into RMS values: the number of entries actually
    # summed. The global grid DOF count would instead scale the residual by the rock fraction,
    # which — unlike the boundary trim — does not tend to 1 as the resolution grows, so ϵ would
    # mean something different for every sticky-air thickness. ϕ is fixed for a solve, so are these.
    nV = ntuple(d -> max(sum_mpi(maskRi[d]), 1), dim)
    # the continuity norm counts each overlap cell on its owner only
    maskPi = maskP .& owned_cells(maskP)
    nP = max(sum_mpi(maskPi), 1)

    # The marker chain can change the reduced space between calls. Project primary unknowns out
    # of eliminated rows and discard all dynamic-relaxation history: dV/dτ, residual history and
    # modal damping coefficients belong to the old operator and are not valid after a topology
    # change. Resetting every call is cheap, deterministic, and equivalent when the mask is fixed.
    @parallel (@idx ni) project_reduced_state!(
        stokes.P, stokes.P0, stokes.ΔPψ, stokes.λ, @velocity(stokes)..., ϕ, maskV...
    )
    foreach(A -> fill!(A, zero(eltype(A))), (fields.dVdτ..., fields.dV..., fields.R0..., fields.cV...))
    flow_bcs!(stokes, flow_bcs)
    update_halo!(@velocity(stokes)...)

    @copy stokes.P0 stokes.P
    residuals0 = fields.R0

    for Aij in @tensor_center(stokes.ε_pl)
        Aij .= 0.0
    end

    # reset plastic multiplier at the beginning of the time step
    stokes.λ .= 0.0
    foreach(A -> fill!(A, 0.0), dyrel_vertex_λ_tuple(stokes, dim))

    err_min = Inf
    iter = 0
    ϵ = dyrel.ϵ
    err = 2 * ϵ
    converged = false

    errV0 = ntuple(_ -> 1.0, dim)
    errPt0 = 1.0
    err_evo_tot = Float64[]
    err_evo_V = Float64[]
    err_evo_P = Float64[]
    err_evo_it = Float64[]
    # small pressure correction θc = γ_eff·RP + ΔPψ, assembled each iteration and read (alongside
    # the separately-differenced P) by the momentum kernel. Reuses the dyrel.P_num scratch.
    θc = dyrel.P_num
    stress_buffers = N == 3 ? stress_pass_buffers(stokes, phase_ratios) : nothing
    anderson = iszero(anderson_PH) ? nothing : anderson_history(stokes.P, anderson_PH, maskP)
    itAA, err_PH_prev = 0, Inf
    volumetric_mode = volumetric_mode_closed(ϕ, flow_bcs)

    # recompute all the DYREL variables
    compute_viscosity!(stokes, phase_ratios, ϕ, args, rheology, viscosity_cutoff; air_phase = air_phase)
    # impose a cell-wise viscosity scaling the per-phase rheology cannot express, before `DYREL!`
    # so the Gershgorin bounds and the preconditioner see the viscosity the solve actually uses
    if !isnothing(η_multiplier)
        stokes.viscosity.η .*= η_multiplier.center
        stokes.viscosity.ηv .*= η_multiplier.vertex
    end
    # `ρg` has one field per spatial component for directional gravity.  Recompute the
    # complete tuple here; using only `ρg[end]` discards the horizontal component and
    # fails when GeoParams returns a vector buoyancy.
    compute_ρg!(ρg, phase_ratios, rheology, args; air_phase)
    DYREL!(dyrel, stokes, rheology, phase_ratios, ϕ, grid.di, dt, iszero(free_surface) ? nothing : ρg[end])
    # reciprocal viscosity for the harmonic means of the stress kernel, refreshed with η
    η_inv = inv.(stokes.viscosity.η)

    # viscosity before each outer update, for the viscosity residual
    η_previous = linear_viscosity ? nothing : similar(stokes.viscosity.η)
    # viscosity the current Gershgorin bound was computed from
    η_bound = linear_viscosity ? nothing : copy(stokes.viscosity.η)

    err0 = NaN
    # Powell-Hestenes iterations
    for itPH in 1:Int(iterMax_PH)
        update_ρg!(ρg, phase_ratios, rheology, args; air_phase)

        # compute divergence, deviatoric strain rate and pressure residual in one pass (masked)
        compute_∇V_strain_rate_RP!(stokes, dyrel, rheology, phase_ratios, ϕ, _di, ni, dt, true; args...)

        # deviatoric stress, then a separate τII-viscosity refresh. The stress kernel derives the
        # vertex viscosity as harm_clamped(η) — the same convention as the APT variational stress
        # kernel; a stored ηv would disagree at the free-surface interface and under-move it.
        compute_stress_DYREL!(stokes, rheology, phase_ratios, ϕ, λ_relaxation_PH, dt; Pf = fluid_pressure(args, stokes.P), stress_buffers, η_inv)
        errη = zero(ϵ)
        if !linear_viscosity
            copyto!(η_previous, stokes.viscosity.η)
            update_viscosity_τII!(stokes, phase_ratios, ϕ, args, rheology, viscosity_cutoff; relaxation = viscosity_relaxation, air_phase)
            # only the rock viscosity is part of the solution
            errη = viscosity_residual(stokes.viscosity.η, η_previous, viscosity_relaxation, maskP)
        end
        N == 3 && update_variational_stress_halo!(stokes, dim, linear_viscosity)
        linear_viscosity || (@. η_inv = inv(stokes.viscosity.η))

        # compute velocity residuals (pressure residual stokes.R.RP already computed above;
        # free-surface stabilization via dt * free_surface)
        @parallel (@idx ni) nblocks nthreads compute_PH_residual_V!(
            residuals...,
            @velocity(stokes)...,
            momentum_pressure,
            stokes.ΔPψ,
            @stress(stokes)...,
            ρg...,
            ϕ,
            _di.center,
            _di.vertex,
            dt * free_surface,
        )

        # Residual check, normalized as in the non-variational solver, but with the spans taken
        # over the masked (rock) cells only: void cells carry no meaningful V or P and would
        # otherwise set the scale. maskV[d] is shaped like the residuals, i.e. the interior of
        # the velocity arrays.
        Pspan = nonzero_span(masked_value_span(maskP, stokes.P))
        # not `nonzero_span`: its absolute threshold (√eps) is far above a dimensional velocity
        # (~1e-9 m/s), which it would replace by 1 and so deflate `errPt` by the velocity itself
        Vscale = maximum(map(masked_value_scale, maskV, Vi))
        η_max = maximum_mpi(ifelse.(maskP, stokes.viscosity.η, zero(eltype(stokes.viscosity.η))))
        Vspan = continuity_velocity_scale(Vscale, Pspan, lx, η_max, ϵ)
        τII_max = maximum_mpi(ifelse.(maskP, stokes.τ.II, zero(eltype(stokes.τ.II))))
        Fscale = momentum_force_scale(
            body_force_scales(ρg, maskP)..., τII_max, Pspan, lx, dx_min, ϵ
        )
        errV = ntuple(d -> masked_norm_mpi(maskRi[d], Ri[d]) / Fscale / √(nV[d]), dim)
        RP_rms = masked_norm_mpi(maskPi, stokes.R.RP) / √(nP)
        errPt = RP_rms * lx / Vspan
        err = maximum((errV..., errPt, errη))
        isone(itPH) && (err0 = err)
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
        if err < ϵ && itPH > 1
            converged = true
            break
        end

        # Set tolerance of velocity solve proportional to residual
        if err > err_min * 1.05
            rel_drop = max(rel_drop * 0.1, 1.0e-3)
        end
        err_min = min(err_min, err)

        # Target a drop of `errV`, the residual the loop below measures — `err` mixes in `errPt`,
        # which is normalized by a different span. Both guards are load-bearing: an identically
        # zero momentum residual (boundary-driven flow) would otherwise set `ϵ_vel = 0` and burn
        # `iterMax_DR`, and `Inf` makes the loop always reach its first residual check.
        ϵ_vel = max(maximum(errV) * rel_drop, ϵ)
        err_vel = Inf
        itPT = 0
        # Initialize dτ for the FSSA-stabilized operator (mirrors solver.jl). The in-loop
        # dτ refresh only fires every `nout` iterations; without this the first window of
        # velocity updates would drive the free-surface-stabilization residual term against
        # a dτ tuned for the plain viscous operator and diverge.
        if !iszero(free_surface)
            Gershgorin_variational!(dim, dyrel, stokes, phase_ratios, ϕ, rheology, grid.di, dt, ρg[end])
            update_dτV_α_β!(dyrel)
            linear_viscosity || copyto!(η_bound, stokes.viscosity.η)
        end
        while (err_vel > ϵ_vel && itPT ≤ iterMax_DR)
            itPT += 1
            iter += 1

            # Pseudo-old dudes (only needed by compute_λminV! on residual-check iterations)
            iszero(iter % nout) && foreach(copyto!, residuals0, residuals)

            # compute divergence, deviatoric strain rate and pressure residual in one pass (masked)
            compute_∇V_strain_rate_RP!(stokes, dyrel, rheology, phase_ratios, ϕ, _di, ni, dt, true; args...)

            # deviatoric stress (vertex viscosity via harm_clamped(η)) + separate τII-viscosity
            # refresh, then assemble the small pressure correction θc = γ_eff·RP + ΔPψ. `err_vel`
            # changes only on residual checks, so the loop can only end on one of those or on its
            # last iteration; the diagnostics are stored there. Two calls with a literal `Val` keep
            # the keyword call statically dispatched.
            Pf = fluid_pressure(args, stokes.P)
            if iszero(iter % nout) || itPT > iterMax_DR
                compute_stress_DYREL!(stokes, rheology, phase_ratios, ϕ, λ_relaxation_DR, dt; Pf, stress_buffers, η_inv, diagnostics = Val(true))
            else
                compute_stress_DYREL!(stokes, rheology, phase_ratios, ϕ, λ_relaxation_DR, dt; Pf, stress_buffers, η_inv, diagnostics = Val(false))
            end
            if !linear_viscosity
                update_viscosity_τII!(stokes, phase_ratios, ϕ, args, rheology, viscosity_cutoff; relaxation = viscosity_relaxation, air_phase)
            end
            # exchange vertex-stress halos (+ vertex viscosity, refreshed above) before the momentum
            # kernel reads them, matching the non-variational solver
            update_variational_stress_halo!(stokes, dim, linear_viscosity)
            linear_viscosity || (@. η_inv = inv(stokes.viscosity.η))
            if !linear_viscosity && viscosity_outgrew_bound(stokes.viscosity.η, η_bound)
                Gershgorin_variational!(dim, dyrel, stokes, phase_ratios, ϕ, rheology, grid.di, dt, iszero(free_surface) ? nothing : ρg[end])
                update_dτV_α_β!(dyrel)
                copyto!(η_bound, stokes.viscosity.η)
            end
            @. θc = dyrel.γ_eff * stokes.R.RP + stokes.ΔPψ
            N == 3 && update_halo_synced!(θc)

            # Velocity residual + damped pseudo-transient velocity update (fused, masked). The face
            # fraction enters only through `variational_face_mass` inside `D`; the damping
            # recurrence itself carries no ϕ factor.
            @parallel_async (@idx ni) nblocks nthreads compute_DR_residual_update_V!(
                residuals...,
                @velocity(stokes)...,
                fields.dVdτ...,
                momentum_pressure,
                θc,
                @stress(stokes)...,
                ρg...,
                fields.D...,
                fields.αV...,
                fields.βV...,
                fields.dτV...,
                ϕ,
                _di.center,
                _di.vertex,
                dt * free_surface,
            )
            _flow_bcs!(flow_bcs, @velocity(stokes), true)
            update_halo_synced!(@velocity(stokes)...)

            # Residual check
            if iszero(iter % nout)

                # D·(stored residual) is the raw momentum residual; normalize it exactly
                # like the outer check so ϵ_vel = err_vel·rel_drop compares like with like.
                errV = ntuple(d -> masked_norm_mpi(maskRi[d], Di[d], Ri[d]) / Fscale / √(nV[d]), dim)
                err_vel = maximum(errV)
                isnan(err_vel) && error("NaN detected in inner loop")

                push!(err_evo_tot, err_vel)
                push!(err_evo_V, err_vel)
                push!(err_evo_P, errPt)
                push!(err_evo_it, iter)

                if verbose_DR && igg.me == 0
                    @printf("it = %d, iter = %d, err = %1.3e \n", itPT, iter, err_vel)
                end
                # Estimate the smallest eigenvalue on exactly the same reduced, boundary-trimmed
                # velocity space used by the residual norm. Eliminated cut-cell rows otherwise
                # contaminate the Rayleigh quotient even though they are not part of the solve.
                @parallel (@idx ni) compute_dV!(fields.dV, fields.dVdτ, fields.βV, fields.dτV)
                λminV = masked_λminV(dVi, Ri, R0i, maskRi)
                @parallel (@idx ni) update_cV!(fields.cV, 2 * √(λminV) * dyrel.c_fact)

                # Optimal pseudo-time steps - can be replaced by AD
                Gershgorin_variational!(dim, dyrel, stokes, phase_ratios, ϕ, rheology, grid.di, dt, iszero(free_surface) ? nothing : ρg[end])
                linear_viscosity || copyto!(η_bound, stokes.viscosity.η)

                # Select dτ
                update_dτV_α_β!(dyrel)
            end
        end
        if itPT > iterMax_DR && igg.me == 0
            @warn "DYREL velocity solve exhausted iterMax_DR before reaching ϵ_vel" itPH iter itPT iterMax_DR err_vel ϵ_vel maxlog = 10
        end

        # update pressure — refresh RP from the final velocity first (do_strain_rate = false leaves
        # the strain-rate arrays untouched), otherwise the pressure correction lags one velocity update
        compute_∇V_strain_rate_RP!(stokes, dyrel, rheology, phase_ratios, ϕ, _di, ni, dt, false; args...)
        isnothing(anderson) || copyto!(anderson.f, stokes.P)
        @. stokes.P += pressure_relaxation * dyrel.γ_eff * stokes.R.RP
        # The uniform volumetric mode is fitted to what the local update above left behind, so RP
        # has to be refreshed in between; reusing the pre-update residual corrects the mean twice.
        # Both the refresh and the relaxation are skipped where the mode carries no correction.
        compliance = volumetric_mode ? volumetric_compliance_total(dyrel.ηb, ϕ, maskPi) : zero(eltype(dyrel.ηb))
        if !iszero(compliance)
            compute_∇V_strain_rate_RP!(stokes, dyrel, rheology, phase_ratios, ϕ, _di, ni, dt, false; args...)
            relax_volumetric_mode!(stokes.P, stokes.R.RP, dyrel.ηb, maskP, pressure_relaxation, compliance; weight = maskPi)
        end
        # Anderson mixes the whole update of the pass, volumetric mode included
        if !isnothing(anderson)
            @. anderson.f = stokes.P - anderson.f
            @. stokes.P -= anderson.f
            anderson_pressure_update!(stokes.P, anderson, itAA)
        end
        N == 3 && update_halo_synced!(stokes.P)

        iter > total_iterMax && break
    end
    if !converged && igg.me == 0
        @warn "DYREL returned without meeting ϵ — the velocity/pressure fields are not converged" err ϵ iter total_iterMax
    end
    # forward wall time; @parallel launches and the residual norms synchronize, so the device is idle here
    time = (time_ns() - t0) / 1.0e9

    # The adjoint linearizes around the converged state, so it runs before the plastic pressure
    # correction is absorbed into P and before τ_o is overwritten. ϕ and the masks stay frozen.
    adjoint && !converged && error(
        "the adjoint needs a converged forward state, but the variational DYREL solve did not meet ϵ " *
            "(err=$err, ϵ=$ϵ, iterations=$iter, total_iterMax=$total_iterMax)"
    )
    adjoint_out = if adjoint
        solve_VariationalDYREL_adjoint!(
            stokes,
            stokes_ad,
            ρg,
            dyrel,
            flow_bcs,
            phase_ratios,
            ϕ,
            rheology,
            args,
            grid,
            dt,
            igg;
            maskV,
            maskP,
            air_phase,
            free_surface,
            observation,
            gradients,
            viscosity_cutoff,
            linear_viscosity,
            adjoint_solver_options(
                (;
                    pressure_relaxation, iterMax_PH, iterMax_DR, total_iterMax, nout,
                    rel_drop = 0.1, verbose_PH, verbose_DR,
                ),
                adjoint_kwargs,
            )...,
        )
    end

    # absorb plastic pressure correction into P (mirrors APT: stokes.P .= θ = P + ΔPψ)
    @. stokes.P += stokes.ΔPψ

    extend_velocity_into_air!(stokes, ϕ, flow_bcs)

    # refresh the ∇V diagnostic from the converged velocity field (masked); it is no longer stored
    # inside the fused DYREL/PH loop (see compute_∇V_strain_rate_RP!)
    @parallel (@idx ni) compute_∇V!(stokes.∇V, @velocity(stokes), ϕ, _di.vertex)

    compute_vorticity!(stokes, _di, ni, dim)

    # the last Powell-Hestenes pass leaves the outermost vertex stresses one-sided
    update_variational_stress_halo!(stokes, dim, linear_viscosity)
    update_shear_halo!(stokes.ε, stokes.ε_pl, stokes.Δε)

    shear2center!(stokes.ε)
    shear2center!(stokes.ε_pl)
    shear2center!(stokes.Δε)

    accumulate_tensor!(stokes.EII_pl, stokes.ε_pl, dt)
    accumulate_vol!(stokes.EVol_pl, stokes.ε_vol_pl, dt)

    @parallel (@idx ni .+ 1) multi_copy!(@tensor(stokes.τ_o), @tensor(stokes.τ))
    @parallel (@idx ni) multi_copy!(@tensor_center(stokes.τ_o), @tensor_center(stokes.τ))
    copy_stress_vertices!(stokes, dim)

    out = (; err_evo_it, err_evo_V, err_evo_P, err_evo_tot, err, iter, converged, time, err0)
    return adjoint ? (; out..., adjoint = adjoint_out) : out

end

# forward-only entry point: no adjoint arrays
function _solve_VariationalDYREL!(
        stokes::JustRelax.StokesArrays,
        ρg,
        dyrel,
        flow_bcs::AbstractFlowBoundaryConditions,
        phase_ratios::JustPIC.PhaseRatios,
        ϕ::JustRelax.RockRatio,
        rheology,
        args,
        grid::Geometry,
        dt,
        igg::IGG;
        kwargs...,
    )
    return _solve_VariationalDYREL!(stokes, nothing, ρg, dyrel, flow_bcs, phase_ratios, ϕ, rheology, args, grid, dt, igg; kwargs...)
end

# legacy uniform-grid wrapper (di as a spacing tuple / named tuple)
function _solve_VariationalDYREL!(
        stokes::JustRelax.StokesArrays,
        ρg,
        dyrel,
        flow_bcs::AbstractFlowBoundaryConditions,
        phase_ratios::JustPIC.PhaseRatios,
        ϕ::JustRelax.RockRatio,
        rheology,
        args,
        di::Union{Tuple{Vararg{Real}}, NamedTuple},
        dt,
        igg::IGG;
        kwargs...,
    )
    grid = JustRelax.legacy_uniform_grid(size(stokes.P), di)
    return _solve_VariationalDYREL!(stokes, ρg, dyrel, flow_bcs, phase_ratios, ϕ, rheology, args, grid, dt, igg; kwargs...)
end

@inline dyrel_vertex_λ_tuple(stokes, ::Val{2}) = (stokes.λv,)
@inline dyrel_vertex_λ_tuple(stokes, ::Val{3}) = dyrel_vertex_λ(stokes, Val(3))

function update_variational_stress_halo!(stokes, ::Val{2}, linear_viscosity)
    update_halo_synced!(stokes.τ.xx_v, stokes.τ.yy_v, stokes.τ.xy)
    linear_viscosity || update_halo_synced!(stokes.viscosity.ηv)
    return nothing
end
function update_variational_stress_halo!(stokes, ::Val{3}, linear_viscosity)
    update_halo_synced!(@stress(stokes)..., stokes.ΔPψ)
    linear_viscosity || update_halo_synced!(stokes.viscosity.η)
    return nothing
end
