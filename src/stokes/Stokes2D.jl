"""
    solve!(stokes::StokesArrays, pt_stokes, grid, flow_bcs, ρg, phase_ratios, rheology, args, dt, igg; kwargs...)

Solve the 2D viscoelastoplastic Stokes equations to pseudo-transient convergence, updating
`stokes` (velocity, pressure, stress, viscosity) in place for one physical time step `dt`.
This is the general, multi-phase call form used by most models; dispatch on the type of
the sixth argument also accepts, for simpler/benchmark setups:
- a single-phase `rheology::GeoParams.MaterialParams` in place of `phase_ratios`/`rheology`
  (drop the `phase_ratios` argument), or
- constant `K, G` (bulk and shear modulus) fields in place of `phase_ratios`/`rheology`/`args`,
  for linear (visco)elastic problems with no material rheology.
`grid` may also be replaced by the grid spacing `di` alone (a `NTuple`/`NamedTuple`).

# Arguments
- `stokes`: solver state allocated with `StokesArrays`.
- `pt_stokes`: pseudo-transient coefficients, e.g. from `PTStokesCoeffs`.
- `grid`: the model `Geometry`.
- `flow_bcs`: velocity/displacement boundary conditions.
- `ρg`: buoyancy forcing `(ρgx, ρgy)`.
- `phase_ratios`: per-cell/per-node phase fractions (a `JustPIC.PhaseRatios`).
- `rheology`: one `GeoParams.MaterialParams` per phase.
- `args`: auxiliary fields (e.g. temperature `T`, pressure `P`) used by the constitutive updates.
- `dt`: physical time step.
- `igg`: the distributed-grid context (`IGG`).

# Keyword arguments
- `iterMax = 50e3` (`10e3` for the `K, G` and single-`MaterialParams` forms), `iterMin = 100`:
  min/max pseudo-transient iterations.
- `nout = 500`: check convergence every `nout` iterations.
- `viscosity_cutoff = (-Inf, Inf)`: clamp bounds for the effective viscosity.
- `viscosity_relaxation = 1e-2`: relaxation factor for nonlinear viscosity updates.
- `λ_relaxation = 1`: relaxation factor for the plastic multiplier; `1` means no relaxation.
- `strain_increment = false`: accumulate strain increments instead of overwriting.
- `free_surface = false`: factor θ of the free-surface stabilization: `false` (off), `true` (θ = 1, first order and monotone), or a real in [1/2, 1]; θ = 1/2 is second order but alternates in sign when `dt` exceeds twice the surface relaxation time.
- `b_width = (4, 4, 0)`: halo width used when overlapping communication and computation.
- `verbose = true`: print convergence progress.
- `allow_unconverged = true`: warn when the iterations stop at `iterMax` without converging; `false` throws an error instead.

The returned `NamedTuple` includes `converged`.

Dispatches on the CPU/CUDA/AMDGPU backend selected by `stokes`.
"""
function solve!(stokes::JustRelax.StokesArrays, args...; kwargs)
    reject_periodic_bcs(flow_bcs_of(args), "the 2D `solve!` pseudo-transient solver")
    reject_incompressible_cap(rheology_of(args), "the 2D `solve!` pseudo-transient solver")
    return solve!(backend(stokes), stokes, args...; kwargs)
end

solve!(::CPUBackendTrait, stokes, args...; kwargs) = _solve!(stokes, args...; kwargs...)

# visco-elastic solver
function _solve!(
        stokes::JustRelax.StokesArrays,
        pt_stokes,
        grid::Geometry{2},
        flow_bcs::AbstractFlowBoundaryConditions,
        ρg,
        K,
        G,
        dt,
        igg::IGG;
        iterMax = 10.0e3,
        nout = 500,
        b_width = (4, 4, 0),
        verbose = true,
        timer = nothing,
        allow_unconverged = true,
        kwargs...,
    )

    reject_timer(timer, "the 2D `solve!` method with bulk and shear moduli `K, G`")
    _di = grid._di
    reject_free_surface_bcs(flow_bcs, "solve!")
    (; ϵ_rel, ϵ_abs, r, θ_dτ) = pt_stokes
    (; η) = stokes.viscosity
    ni = size(stokes.P)
    @copy stokes.P0 stokes.P

    # ~preconditioner
    ητ = deepcopy(η)
    compute_maxloc!(ητ, η; window = (1, 1))
    update_halo!(ητ)

    # the residual norms count each overlap entry on its owner only
    weightRx, weightRy = map(R -> owned_cells(R, (1, 1)), @residuals(stokes.R))
    weightRP = owned_cells(stokes.R.RP)
    nRx, nRy, nRP = map(masked_count_mpi, (weightRx, weightRy, weightRP), ("Rx", "Ry", "RP"))
    Vi = velocity_unknowns(@velocity(stokes), @residuals(stokes.R), 2)
    lx, lx_dx = residual_lengths(grid)
    err_it1 = 1.0
    rel_err = 1.0
    scales1 = (1.0, 1.0, 0.0)
    err = 1.0
    iter = 0
    err_evo1 = Float64[]
    err_evo2 = Float64[]
    norm_Rx = Float64[]
    norm_Ry = Float64[]
    norm_∇V = Float64[]

    displacement2velocity!(stokes, dt, flow_bcs)

    while iter < 2 || ((rel_err > ϵ_rel && err > ϵ_abs) && iter ≤ iterMax)
        @parallel (@idx ni) compute_∇V!(stokes.∇V, @velocity(stokes), _di.vertex)

        @parallel compute_P!(
            stokes.P, stokes.P0, stokes.R.RP, stokes.∇V, stokes.Q, ητ, K, G, dt, r, θ_dτ
        )

        @parallel (@idx ni .+ 1) compute_strain_rate!(
            @strain(stokes)...,
            stokes.∇V,
            @velocity(stokes)...,
            _di.vertex,
            _di.velocity[1],
            _di.velocity[2],
        )

        @parallel (@idx ni .+ 1) compute_τ!(
            @stress(stokes)...,
            @tensor(stokes.τ_o)...,
            @strain(stokes)...,
            η,
            G,
            θ_dτ,
            dt,
        )
        update_halo!(stokes.τ.xy)

        @hide_communication b_width begin
            @parallel compute_V!(
                @velocity(stokes)...,
                stokes.P,
                @stress(stokes)...,
                pt_stokes.ηdτ,
                ρg...,
                ητ,
                _di.center,
                _di.vertex,
            )
            velocity2displacement!(stokes, dt)
            flow_bcs!(stokes, flow_bcs)
            update_halo!(@velocity(stokes)...)
        end

        iter += 1
        if iter % nout == 0 && iter > 1
            @parallel (@idx ni) compute_Res!(
                stokes.R.Rx, stokes.R.Ry, stokes.P, @stress(stokes)..., ρg..., _di.center, _di.vertex
            )

            errs = (
                masked_rms_mpi(weightRx, stokes.R.Rx, nRx),
                masked_rms_mpi(weightRy, stokes.R.Ry, nRy),
                masked_rms_mpi(weightRP, stokes.R.RP, nRP),
            )

            push!(norm_Rx, errs[1])
            push!(norm_Ry, errs[2])
            push!(norm_∇V, errs[3])
            # this solver does not update τII during its iterations
            _tensor_invariant!(stokes.τ)
            scales = residual_scales(stokes, Vi, weightRP, (weightRx, weightRy), lx, lx_dx, ϵ_rel, last(scales1))
            isempty(err_evo1) && (scales1 = scales)
            err = stokes_error(errs, lx, scales)
            push!(err_evo1, err)
            push!(err_evo2, iter)
            # the relative test keeps the scales of the first check, so it measures the drop of the residuals alone
            length(err_evo1) == 1 && (err_it1 = err)
            rel_err = stokes_error(errs, lx, scales1) / err_it1

            if igg.me == 0 && ((verbose && rel_err > ϵ_rel && err > ϵ_abs) || iter == iterMax)
                @printf(
                    "Total steps = %d, abs_err = %1.3e , rel_err = %1.3e [norm_Rx=%1.3e, norm_Ry=%1.3e, norm_∇V=%1.3e] \n",
                    iter,
                    err,
                    rel_err,
                    norm_Rx[end],
                    norm_Ry[end],
                    norm_∇V[end]
                )
            end
            isnan(err) && error("NaN(s)")
        end

        if igg.me == 0 && (rel_err < ϵ_rel || (err < ϵ_abs))
            println("Pseudo-transient iterations converged in $iter iterations")
        end
    end

    @parallel (@idx ni .+ 1) multi_copy!(@tensor(stokes.τ_o), @tensor(stokes.τ))
    @parallel (@idx ni) multi_copy!(@tensor_center(stokes.τ_o), @tensor_center(stokes.τ))

    converged = rel_err ≤ ϵ_rel || err ≤ ϵ_abs
    check_convergence(converged, allow_unconverged, "solve!", iter, (; err, rel_err), (; ϵ_abs, ϵ_rel), igg)

    return (; iter, err_evo1, err_evo2, norm_Rx, norm_Ry, norm_∇V, converged)
end

function _solve!(
        stokes::JustRelax.StokesArrays,
        pt_stokes,
        di::Union{NTuple{2, <:Real}, NamedTuple},
        flow_bcs::AbstractFlowBoundaryConditions,
        ρg,
        K,
        G,
        dt,
        igg::IGG;
        kwargs...,
    )
    grid = JustRelax.legacy_uniform_grid(size(stokes.P), di)
    return _solve!(stokes, pt_stokes, grid, flow_bcs, ρg, K, G, dt, igg; kwargs...)
end

# GeoParams: general (visco-elasto-plastic) solver

function _solve!(
        stokes::JustRelax.StokesArrays,
        pt_stokes,
        grid::Geometry{2},
        flow_bcs::AbstractFlowBoundaryConditions,
        ρg,
        rheology::MaterialParams,
        args,
        dt,
        igg::IGG;
        viscosity_cutoff = (-Inf, Inf),
        viscosity_relaxation = 1.0e-2,
        iterMax = 10.0e3,
        nout = 500,
        b_width = (4, 4, 0),
        verbose = true,
        free_surface = false,
        timer = nothing,
        allow_unconverged = true,
        kwargs...,
    )

    reject_timer(timer, "the 2D `solve!` method without phase ratios")
    check_free_surface(free_surface)
    di = grid.di
    _di = grid._di
    (; ϵ_rel, ϵ_abs, r, θ_dτ) = pt_stokes
    (; η, η_vep) = stokes.viscosity
    ni = size(stokes.P)
    @copy stokes.P0 stokes.P

    # ~preconditioner
    ητ = deepcopy(η)
    compute_maxloc!(ητ, η; window = (1, 1))
    update_halo!(ητ)

    Kb = get_Kb(rheology)
    G = get_G(rheology)

    # the residual norms count each overlap entry on its owner only
    weightRx, weightRy = map(R -> owned_cells(R, (1, 1)), @residuals(stokes.R))
    weightRP = owned_cells(stokes.R.RP)
    weightRP_norm = without_free_surface_row(weightRP, flow_bcs, Val(2))
    nRx, nRy, nRP = map(masked_count_mpi, (weightRx, weightRy, weightRP_norm), ("Rx", "Ry", "RP"))
    Vi = velocity_unknowns(@velocity(stokes), @residuals(stokes.R), 2)
    lx, lx_dx = residual_lengths(grid)
    err_it1 = 1.0
    rel_err = 1.0
    scales1 = (1.0, 1.0, 0.0)
    err = 1.0
    iter = 0
    err_evo1 = Float64[]
    err_evo2 = Float64[]
    norm_Rx = Float64[]
    norm_Ry = Float64[]
    norm_∇V = Float64[]

    for Aij in @tensor_center(stokes.ε_pl)
        Aij .= 0.0
    end

    λ = @zeros(ni...)
    θ = @zeros(ni...)

    compute_ρg!(ρg, rheology, args)
    compute_viscosity!(stokes, args, rheology, viscosity_cutoff)

    displacement2velocity!(stokes, dt, flow_bcs)

    while iter < 2 || ((rel_err > ϵ_rel && err > ϵ_abs) && iter ≤ iterMax)
        compute_maxloc!(ητ, η; window = (1, 1))
        update_halo!(ητ)

        @parallel (@idx ni) compute_∇V!(stokes.∇V, @velocity(stokes), _di.vertex)
        @parallel compute_P!(
            stokes.P, stokes.P0, stokes.R.RP, stokes.∇V, stokes.Q, η, Kb, G, dt, r, θ_dτ
        )

        update_ρg!(ρg, rheology, args)

        @parallel (@idx ni .+ 1) compute_strain_rate!(
            @strain(stokes)...,
            stokes.∇V,
            @velocity(stokes)...,
            _di.vertex,
            _di.velocity[1],
            _di.velocity[2],
        )

        compute_viscosity_τII!(
            stokes, args, rheology, viscosity_cutoff; relaxation = viscosity_relaxation
        )

        compute_maxloc!(ητ, η; window = (1, 1))
        update_halo!(ητ)

        @parallel (@idx ni) compute_τ_nonlinear!(
            @tensor_center(stokes.τ),
            stokes.τ.II,
            @tensor(stokes.τ_o),
            @strain(stokes),
            @plastic_strain(stokes),
            stokes.EII_pl,
            stokes.ε_vol_pl,
            stokes.P,
            fluid_pressure(args, stokes.P),
            θ,
            η,
            η_vep,
            λ,
            tupleize(rheology),
            dt,
            θ_dτ,
            args,
        )
        center2vertex!(stokes.τ.xy, stokes.τ.xy_c)
        @parallel (@idx maximum(size(stokes.τ.xy))) free_slip_shear_stress!(stokes.τ.xy, flow_bcs.free_slip)
        update_halo!(stokes.τ.xy)
        free_surface_pressure_bcs!(stokes, flow_bcs, ρg, di, dt * free_surface, Val(2))

        @hide_communication b_width begin
            @parallel compute_V!(
                @velocity(stokes)...,
                stokes.P,
                @stress(stokes)...,
                pt_stokes.ηdτ,
                ρg...,
                ητ,
                _di.center,
                _di.vertex,
                dt * free_surface,
            )
            velocity2displacement!(stokes, dt)
            flow_bcs!(stokes, flow_bcs)
            free_surface_bcs!(stokes, flow_bcs, di, Val(2))
            update_velocity_halo!(stokes, dt * free_surface)
        end

        iter += 1
        if iter % nout == 0 && iter > 1
            @parallel (@idx ni) compute_Res!(
                stokes.R.Rx,
                stokes.R.Ry,
                @velocity(stokes)...,
                stokes.P,
                @stress(stokes)...,
                ρg...,
                _di.center,
                _di.vertex,
                dt * free_surface,
            )

            errs = (
                masked_rms_mpi(weightRx, stokes.R.Rx, nRx),
                masked_rms_mpi(weightRy, stokes.R.Ry, nRy),
                masked_rms_mpi(weightRP_norm, stokes.R.RP, nRP),
            )

            push!(norm_Rx, errs[1])
            push!(norm_Ry, errs[2])
            push!(norm_∇V, errs[3])
            scales = residual_scales(stokes, Vi, weightRP, (weightRx, weightRy), lx, lx_dx, ϵ_rel, last(scales1))
            isempty(err_evo1) && (scales1 = scales)
            err = stokes_error(errs, lx, scales)
            push!(err_evo1, err)
            push!(err_evo2, iter)
            # the relative test keeps the scales of the first check, so it measures the drop of the residuals alone
            length(err_evo1) == 1 && (err_it1 = err)
            rel_err = stokes_error(errs, lx, scales1) / err_it1

            if igg.me == 0 && ((verbose && rel_err > ϵ_rel && err > ϵ_abs) || iter == iterMax)
                @printf(
                    "Total steps = %d, abs_err = %1.3e , rel_err = %1.3e [norm_Rx=%1.3e, norm_Ry=%1.3e, norm_∇V=%1.3e] \n",
                    iter,
                    err,
                    rel_err,
                    norm_Rx[end],
                    norm_Ry[end],
                    norm_∇V[end]
                )
            end
            isnan(err) && error("NaN(s)")
        end

        if igg.me == 0 && (rel_err < ϵ_rel || (err < ϵ_abs))
            println("Pseudo-transient iterations converged in $iter iterations")
        end
    end

    stokes.P .= θ # θ = P + plastic_overpressure

    @parallel (@idx ni .+ 1) compute_vorticity!(
        stokes.ω.xy, @velocity(stokes)..., _di.velocity[1], _di.velocity[2]
    )

    update_shear_halo!(stokes.ε, stokes.ε_pl, stokes.Δε)

    shear2center!(stokes.ε)
    shear2center!(stokes.ε_pl)
    shear2center!(stokes.Δε)
    accumulate_tensor!(stokes.EII_pl, stokes.ε_pl, dt)
    stokes.λ .= λ
    accumulate_vol!(stokes.EVol_pl, stokes.ε_vol_pl, dt)

    @parallel (@idx ni .+ 1) multi_copy!(@tensor(stokes.τ_o), @tensor(stokes.τ))
    @parallel (@idx ni) multi_copy!(@tensor_center(stokes.τ_o), @tensor_center(stokes.τ))

    converged = rel_err ≤ ϵ_rel || err ≤ ϵ_abs
    check_convergence(converged, allow_unconverged, "solve!", iter, (; err, rel_err), (; ϵ_abs, ϵ_rel), igg)

    return (; iter, err_evo1, err_evo2, norm_Rx, norm_Ry, norm_∇V, converged)
end

function _solve!(
        stokes::JustRelax.StokesArrays,
        pt_stokes,
        di::Union{NTuple{2, <:Real}, NamedTuple},
        flow_bcs::AbstractFlowBoundaryConditions,
        ρg,
        rheology::MaterialParams,
        args,
        dt,
        igg::IGG;
        kwargs...,
    )
    grid = JustRelax.legacy_uniform_grid(size(stokes.P), di)
    return _solve!(stokes, pt_stokes, grid, flow_bcs, ρg, rheology, args, dt, igg; kwargs...)
end

## With phase ratios

function _solve!(
        stokes::JustRelax.StokesArrays,
        pt_stokes,
        grid::Geometry{2},
        flow_bcs::AbstractFlowBoundaryConditions,
        ρg,
        phase_ratios::JustPIC.PhaseRatios,
        rheology,
        args,
        dt,
        igg::IGG;
        strain_increment = false,
        viscosity_cutoff = (-Inf, Inf),
        viscosity_relaxation = 1.0e-2,
        λ_relaxation = 1,
        iterMax = 50.0e3,
        iterMin = 1.0e2,
        free_surface = false,
        nout = 500,
        b_width = (4, 4, 0),
        verbose = true,
        timer = nothing,
        allow_unconverged = true,
        kwargs...,
    )

    check_free_surface(free_surface)
    solve_section = solve_begin!(timer, "solve!", () -> @synchronize, stokes)

    di = grid.di
    _di = grid._di
    _dt = inv(dt)
    (; ϵ_rel, ϵ_abs, r, θ_dτ, ηdτ) = pt_stokes
    (; η, η_vep) = stokes.viscosity
    ni = size(stokes.P)

    # ~preconditioner
    @copy stokes.P0 stokes.P

    ητ = deepcopy(η)
    compute_maxloc!(ητ, η; window = (1, 1))
    update_halo!(ητ)

    # the residual norms count each overlap entry on its owner only
    weightRx, weightRy = map(R -> owned_cells(R, (1, 1)), @residuals(stokes.R))
    weightRP = owned_cells(stokes.R.RP)
    weightRP_norm = without_free_surface_row(weightRP, flow_bcs, Val(2))
    nRx, nRy, nRP = map(masked_count_mpi, (weightRx, weightRy, weightRP_norm), ("Rx", "Ry", "RP"))
    Vi = velocity_unknowns(@velocity(stokes), @residuals(stokes.R), 2)
    lx, lx_dx = residual_lengths(grid)
    err_it1 = 1.0
    rel_err = 1.0
    scales1 = (1.0, 1.0, 0.0)
    err = 1.0
    iter = 0
    err_evo1 = Float64[]
    err_evo2 = Float64[]
    norm_Rx = Float64[]
    norm_Ry = Float64[]
    norm_∇V = Float64[]
    sizehint!(norm_Rx, Int(iterMax))
    sizehint!(norm_Ry, Int(iterMax))
    sizehint!(norm_∇V, Int(iterMax))
    sizehint!(err_evo1, Int(iterMax))
    sizehint!(err_evo2, Int(iterMax))

    θ = deepcopy(stokes.P)
    λ = @zeros(ni...)
    λv = @zeros(ni .+ 1...)

    for Aij in @tensor_center(stokes.ε_pl)
        Aij .= 0.0
    end

    @timed_section timer "material update" compute_ρg!(ρg, phase_ratios, rheology, args)
    displacement2velocity!(stokes, dt, flow_bcs)

    while iter ≤ iterMax
        iterMin < iter && (rel_err < ϵ_rel || err < ϵ_abs) && break

        @timed_section timer "PT iteration" begin
            @timed_section timer "pseudo-time-step update" begin
                compute_maxloc!(ητ, η; window = (1, 1))
                update_halo!(ητ)
            end

            @timed_section timer "pressure update" begin
                @parallel (@idx ni) compute_∇V!(stokes.∇V, @velocity(stokes), _di.vertex)

                if strain_increment
                    @parallel (@idx ni) compute_∇V!(stokes.∇U, @displacement(stokes), _di.vertex)
                end

                compute_P!(
                    θ,
                    stokes.P0,
                    stokes.R.RP,
                    stokes.∇V,
                    stokes.Q,
                    ητ,
                    rheology,
                    phase_ratios,
                    dt,
                    r,
                    θ_dτ,
                    args,
                )
            end

            @timed_section timer "material update" update_ρg!(ρg, phase_ratios, rheology, args)

            @timed_section timer "strain rate" begin
                if strain_increment
                    @parallel (@idx ni .+ 1) compute_strain_rate!(
                        @strain_increment(stokes)...,
                        stokes.∇U,
                        @displacement(stokes)...,
                        _di.vertex,
                        _di.velocity[1],
                        _di.velocity[2],
                    )

                    @parallel (@idx ni .+ 1) compute_strain_rate_from_increment!(
                        @strain(stokes)..., @strain_increment(stokes)..., _dt
                    )
                else
                    @parallel (@idx ni .+ 1) compute_strain_rate!(
                        @strain(stokes)...,
                        stokes.∇V,
                        @velocity(stokes)...,
                        _di.vertex,
                        _di.velocity[1],
                        _di.velocity[2],
                    )
                end
            end

            @timed_section timer "stress" begin
                if strain_increment
                    foreach(STRESS_PASSES_2D) do pass
                        @parallel (@idx ni .+ 1) update_stresses_center_vertex_ps!(
                            pass,
                            @strain(stokes),
                            @strain_increment(stokes),
                            @plastic_strain(stokes),
                            stokes.EII_pl,
                            stokes.ε_vol_pl,
                            @tensor_center(stokes.τ),
                            (stokes.τ.xy,),
                            @tensor_center(stokes.τ_o),
                            (stokes.τ_o.xy,),
                            θ,
                            stokes.P,
                            fluid_pressure(args, stokes.P),
                            stokes.viscosity.η,
                            λ,
                            λv,
                            stokes.τ.II,
                            stokes.viscosity.η_vep,
                            λ_relaxation,
                            dt,
                            θ_dτ,
                            rheology,
                            phase_ratios.center,
                            phase_ratios.vertex
                        )
                    end
                else
                    foreach(STRESS_PASSES_2D) do pass
                        @parallel (@idx ni .+ 1) update_stresses_center_vertex_ps!(
                            pass,
                            @strain(stokes),
                            @plastic_strain(stokes),
                            stokes.EII_pl,
                            stokes.ε_vol_pl,
                            @tensor_center(stokes.τ),
                            (stokes.τ.xy,),
                            @tensor_center(stokes.τ_o),
                            (stokes.τ_o.xy,),
                            θ,
                            stokes.P,
                            fluid_pressure(args, stokes.P),
                            stokes.viscosity.η,
                            λ,
                            λv,
                            stokes.τ.II,
                            stokes.viscosity.η_vep,
                            λ_relaxation,
                            dt,
                            θ_dτ,
                            rheology,
                            phase_ratios.center,
                            phase_ratios.vertex,
                        )
                    end
                end
            end
            @timed_section timer "halo exchange" update_halo!(stokes.τ.xy)
            @timed_section timer "boundary conditions" free_surface_pressure_bcs!(stokes, flow_bcs, ρg, di, dt * free_surface, Val(2))

            @timed_section timer "material update" begin
                update_viscosity_τII!(
                    stokes,
                    phase_ratios,
                    args,
                    rheology,
                    viscosity_cutoff;
                    relaxation = viscosity_relaxation,
                )
            end

            @timed_section timer "velocity update" begin
                @hide_communication b_width begin
                    @parallel compute_V!(
                        @velocity(stokes)...,
                        stokes.P,
                        @stress(stokes)...,
                        ηdτ,
                        ρg...,
                        ητ,
                        _di.center,
                        _di.vertex,
                        dt * free_surface,
                    )
                    velocity2displacement!(stokes, dt)
                    flow_bcs!(stokes, flow_bcs)
                    free_surface_bcs!(stokes, flow_bcs, di, Val(2))
                    update_velocity_halo!(stokes, dt * free_surface)
                end
            end

            iter += 1

            if iter % nout == 0 && iter > 1
                @timed_section timer "convergence check" begin
                    @parallel (@idx ni) compute_Res!(
                        stokes.R.Rx,
                        stokes.R.Ry,
                        @velocity(stokes)...,
                        stokes.P,
                        @stress(stokes)...,
                        ρg...,
                        _di.center,
                        _di.vertex,
                        dt * free_surface,
                    )

                    errs = (
                        masked_rms_mpi(weightRx, stokes.R.Rx, nRx),
                        masked_rms_mpi(weightRy, stokes.R.Ry, nRy),
                        masked_rms_mpi(weightRP_norm, stokes.R.RP, nRP),
                    )

                    push!(norm_Rx, errs[1])
                    push!(norm_Ry, errs[2])
                    push!(norm_∇V, errs[3])
                    scales = residual_scales(stokes, Vi, weightRP, (weightRx, weightRy), lx, lx_dx, ϵ_rel, last(scales1))
                    isempty(err_evo1) && (scales1 = scales)
                    err = stokes_error(errs, lx, scales)
                    push!(err_evo1, err)
                    push!(err_evo2, iter)
                    # the relative test keeps the scales of the first check, so it measures the drop of the residuals alone
                    length(err_evo1) == 1 && (err_it1 = err)
                    rel_err = stokes_error(errs, lx, scales1) / err_it1

                    if igg.me == 0 && ((verbose && rel_err > ϵ_rel && err > ϵ_abs) || iter == iterMax)
                        @printf(
                            "Total steps = %d, abs_err = %1.3e , rel_err = %1.3e [norm_Rx=%1.3e, norm_Ry=%1.3e, norm_∇V=%1.3e] \n",
                            iter,
                            err,
                            rel_err,
                            norm_Rx[end],
                            norm_Ry[end],
                            norm_∇V[end]
                        )
                    end
                    isnan(err) && error("NaN(s)")
                end
            end

            if igg.me == 0 && (rel_err < ϵ_rel || (err < ϵ_abs))
                println("Pseudo-transient iterations converged in $iter iterations")
            end
        end
    end

    @parallel (@idx ni .+ 1) compute_vorticity!(
        stokes.ω.xy, @velocity(stokes)..., _di.velocity...
    )

    update_shear_halo!(stokes.ε, stokes.ε_pl, stokes.Δε)

    shear2center!(stokes.ε)
    shear2center!(stokes.ε_pl)
    shear2center!(stokes.Δε)

    accumulate_tensor!(stokes.EII_pl, stokes.ε_pl, dt)
    stokes.λ .= λ
    stokes.λv .= λv
    accumulate_vol!(stokes.EVol_pl, stokes.ε_vol_pl, dt)

    @parallel (@idx ni .+ 1) multi_copy!(@tensor(stokes.τ_o), @tensor(stokes.τ))
    @parallel (@idx ni) multi_copy!(@tensor_center(stokes.τ_o), @tensor_center(stokes.τ))

    converged = rel_err < ϵ_rel || err < ϵ_abs
    solve_end!(timer, solve_section, () -> @synchronize, converged, iter)
    check_convergence(converged, allow_unconverged, "solve!", iter, (; err, rel_err), (; ϵ_abs, ϵ_rel), igg)

    return (; iter, err_evo1, err_evo2, norm_Rx, norm_Ry, norm_∇V, converged)
end

function _solve!(
        stokes::JustRelax.StokesArrays,
        pt_stokes,
        di::Union{NTuple{2, <:Real}, NamedTuple},
        flow_bcs::AbstractFlowBoundaryConditions,
        ρg,
        phase_ratios::JustPIC.PhaseRatios,
        rheology,
        args,
        dt,
        igg::IGG;
        kwargs...,
    )
    grid = JustRelax.legacy_uniform_grid(size(stokes.P), di)
    return _solve!(stokes, pt_stokes, grid, flow_bcs, ρg, phase_ratios, rheology, args, dt, igg; kwargs...)
end
