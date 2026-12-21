"""
    solve_VariationalStokes!(stokes::JustRelax.StokesArrays, args...; kwargs...)

Solve the 2D volume-fraction variational Stokes problem with matrix-free
pseudo-transient iterations.

ϕ carries liquid weights at pressure cells, stress vertices, and staggered
velocity faces. A pressure degree of freedom is retained only when its cell and
all four surrounding velocity faces are connected to liquid:

                 Vy[i, j+1]
                       o
                       |
        Vx[i, j]  o--- p[i,j] ---o  Vx[i+1, j]
                       |
                       o
                 Vy[i, j]

       inactive face => pressure row and disconnected velocity row eliminated

Zero-weight rows are written as zero instead of being solved with air material
properties. Positive sliver fractions remain active; their velocity diagonal
uses the bounded face mass max(ϕ_face, 0.1).

The free_surface keyword enables the density-gradient correction in the
vertical momentum row. In this solver it is included implicitly in the local
face diagonal, so the physical timestep does not create an explicit feedback
instability.

# Arguments (in the following order)
- `stokes`: `JustRelax.StokesArrays` containing the simulation fields.
- `pt_stokes`: Pseudo-transient coefficients, from `PTStokesCoeffs`.
- `grid`: `Geometry{2}` object carrying grid spacing and staggered-grid coordinates. A legacy
  2D spacing tuple or named tuple is also accepted and converted to a uniform `Geometry`.
- `flow_bcs`: `AbstractFlowBoundaryConditions` defining velocity boundary conditions.
- `ρg`: buoyancy forces arrays.
- `phase_ratios`: `JustPIC.PhaseRatios` for material phase tracking.
- `ϕ`: `JustRelax.RockRatio` carrying the cell, vertex and face volume fractions.
- `rheology`: Material properties and rheological laws.
- `args`: Tuple of additional arguments needed to update viscosity, stress, and buoyancy forces.
- `dt`: Time step.
- `igg`: `IGG` object for global grid information (MPI).

# Keyword Arguments
- `air_phase`: Phase index excluded from material averages; `0` disables the correction. Default: `0`.
- `viscosity_cutoff`: Limits for viscosity `(min, max)`. Default: `(-Inf, Inf)`.
- `viscosity_relaxation`: Relaxation factor for viscosity updates. Default: `1.0e-2`.
- `λ_relaxation`: Relaxation factor for the plastic multiplier; `1` means no relaxation. Default: `1`.
- `strain_increment`: Solve for displacement increments alongside velocity. Default: `false`.
- `iterMax`: Maximum number of pseudo-transient iterations. Default: `50.0e3`.
- `iterMin`: Minimum number of pseudo-transient iterations. Default: `1.0e2`.
- `nout`: Output frequency for residuals. Default: `500`.
- `verbose`: Print iteration info. Default: `true`.
- `free_surface`: Factor θ of the density-gradient free-surface stabilization: `false` (off), `true` (θ = 1, first order and monotone), or a real in [1/2, 1]; θ = 1/2 is second order but alternates in sign when `dt` exceeds twice the surface relaxation time. Default: `false`.
- `surface_pressure`: Prescribed compressive pressure on the embedded rock–air interface;
  `nothing` (default), a real scalar, or a cell-centered field shaped like `stokes.P`.
  Extend fields smoothly through the interface stencil. Requires `flow_bcs.free_surface = false`.
- `b_width`: Halo width used to overlap communication with computation. Default: `(4, 4, 0)`.

Options may be passed either as plain keywords or bundled as a single
`kwargs = (; ...)` NamedTuple.
"""
function solve_VariationalStokes!(stokes::JustRelax.StokesArrays, args...; kwargs...)
    reject_periodic_bcs(flow_bcs_of(args), "`solve_VariationalStokes!`")
    reject_incompressible_cap(rheology_of(args), "`solve_VariationalStokes!`")
    return solve_VariationalStokes!(
        backend(stokes), stokes, args...; kwargs = flatten_solver_kwargs(kwargs)
    )
end

solve_VariationalStokes!(::ModuleTrait, stokes, args...; kwargs) = _solve_VS!(stokes, args...; kwargs...)

function _solve_VS!(
        stokes::JustRelax.StokesArrays,
        pt_stokes,
        grid::Geometry{2},
        flow_bcs::AbstractFlowBoundaryConditions,
        ρg,
        phase_ratios::JustPIC.PhaseRatios,
        ϕ::JustRelax.RockRatio,
        rheology,
        args,
        dt,
        igg::IGG;
        strain_increment = false,
        air_phase::Integer = 0,
        viscosity_cutoff = (-Inf, Inf),
        viscosity_relaxation = 1.0e-2,
        λ_relaxation = 1,
        iterMax = 50.0e3,
        iterMin = 1.0e2,
        nout = 500,
        b_width = (4, 4, 0),
        verbose = true,
        free_surface = false,
        surface_pressure = nothing,
        timer = nothing,
        kwargs...,
    )

    reject_timer(timer, "`solve_VariationalStokes!`")
    di = grid.di
    _di = grid._di
    _dt = inv.(dt)
    (; ϵ_rel, ϵ_abs, r, θ_dτ, ηdτ) = pt_stokes
    (; η, η_vep) = stokes.viscosity
    ni = size(stokes.P)
    reject_free_surface_bcs(flow_bcs, "solve_VariationalStokes!")
    check_free_surface(free_surface)
    momentum_pressure = prepare_surface_pressure(stokes.P, surface_pressure, ϕ)

    # ~preconditioner
    ητ = deepcopy(η)
    compute_maxloc!(ητ, η; window = (1, 1))
    update_halo!(ητ)

    # the residual norms count each overlap entry on its owner only; ϕ is fixed during the solve
    weightRx = owned_cells(stokes.R.Rx) .& (@views(ϕ.Vx[2:(end - 1), :]) .> 0)
    weightRy = owned_cells(stokes.R.Ry) .& (@views(ϕ.Vy[:, 2:(end - 1)]) .> 0)
    weightRP = owned_cells(stokes.R.RP) .& (ϕ.center .> 0)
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
    sizehint!(norm_Rx, Int(iterMax))
    sizehint!(norm_Ry, Int(iterMax))
    sizehint!(norm_∇V, Int(iterMax))
    sizehint!(err_evo1, Int(iterMax))
    sizehint!(err_evo2, Int(iterMax))

    @copy stokes.P0 stokes.P
    θ = deepcopy(stokes.P)
    λ = @zeros(ni...)
    λv = @zeros(ni .+ 1...)

    for Aij in @tensor_center(stokes.ε_pl)
        Aij .= 0.0
    end

    compute_ρg!(ρg, phase_ratios, rheology, args; air_phase)
    compute_viscosity!(stokes, phase_ratios, args, rheology, viscosity_cutoff; air_phase)
    displacement2velocity!(stokes, dt, flow_bcs)

    while iter ≤ iterMax
        iterMin < iter && (rel_err < ϵ_rel || err < ϵ_abs) && break

        compute_maxloc!(ητ, η; window = (1, 1))
        update_halo!(ητ)

        @parallel (@idx ni) compute_∇V!(stokes.∇V, @velocity(stokes), ϕ, _di.vertex)

        if strain_increment
            @parallel (@idx ni) compute_∇V!(stokes.∇U, @displacement(stokes), ϕ, _di.vertex)
        end

        compute_variational_P!(
            θ,
            stokes.P0,
            stokes.R.RP,
            stokes.∇V,
            stokes.Q,
            ητ,
            rheology,
            phase_ratios,
            ϕ,
            dt,
            r,
            θ_dτ,
            args;
            air_phase,
        )

        update_ρg!(ρg, phase_ratios, rheology, args; air_phase)

        if strain_increment
            @parallel (@idx ni .+ 1) compute_strain_rate!(
                @strain_increment(stokes)...,
                stokes.∇U,
                @displacement(stokes)...,
                ϕ,
                _di.vertex,
                _di.velocity[1],
                _di.velocity[2],
            )

            @parallel (@idx ni .+ 1) compute_strain_rate_from_increment!(
                @strain(stokes)..., @strain_increment(stokes)..., ϕ, _dt
            )
        else
            @parallel (@idx ni .+ 1) compute_strain_rate!(
                @strain(stokes)...,
                stokes.∇V,
                @velocity(stokes)...,
                ϕ,
                _di.vertex,
                _di.velocity[1],
                _di.velocity[2],
            )
        end

        update_viscosity_τII!(
            stokes,
            phase_ratios,
            args,
            rheology,
            viscosity_cutoff;
            air_phase,
            relaxation = viscosity_relaxation,
        )

        if strain_increment
            foreach(STRESS_PASSES_2D) do pass
                @parallel (@idx ni .+ 1) update_stresses_center_vertex!(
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
                    phase_ratios.vertex,
                    ϕ,
                    air_phase,
                )
            end
        else
            foreach(STRESS_PASSES_2D) do pass
                @parallel (@idx ni .+ 1) update_stresses_center_vertex!(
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
                    ϕ,
                    air_phase,
                )
            end
        end

        update_halo!(stokes.τ.xy)

        @parallel (@idx ni .+ 1) compute_V!(
            @velocity(stokes)...,
            stokes.R.Rx,
            stokes.R.Ry,
            momentum_pressure,
            @stress(stokes)...,
            ηdτ,
            ρg...,
            ητ,
            ϕ,
            _di.center,
            _di.vertex,
            dt * free_surface,
        )
        velocity2displacement!(stokes, dt)
        flow_bcs!(stokes, flow_bcs)
        update_halo!(@velocity(stokes)...)

        iter += 1

        if iter % nout == 0 && iter > 1

            errs = (
                masked_rms_mpi(weightRx, stokes.R.Rx, nRx),
                masked_rms_mpi(weightRy, stokes.R.Ry, nRy),
                masked_rms_mpi(weightRP, stokes.R.RP, nRP),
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

    extend_velocity_into_air!(stokes, ϕ, flow_bcs)

    @parallel (@idx ni .+ 1) compute_vorticity!(
        stokes.ω.xy, @velocity(stokes)..., _di.velocity[1], _di.velocity[2]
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

    return (; iter, err_evo1, err_evo2, norm_Rx, norm_Ry, norm_∇V)
end

function _solve_VS!(
        stokes::JustRelax.StokesArrays,
        pt_stokes,
        di::Union{NTuple{2, <:Real}, NamedTuple},
        flow_bcs::AbstractFlowBoundaryConditions,
        ρg,
        phase_ratios::JustPIC.PhaseRatios,
        ϕ::JustRelax.RockRatio,
        rheology,
        args,
        dt,
        igg::IGG;
        kwargs...,
    )
    grid = JustRelax.legacy_uniform_grid(size(stokes.P), di)
    return _solve_VS!(stokes, pt_stokes, grid, flow_bcs, ρg, phase_ratios, ϕ, rheology, args, dt, igg; kwargs...)
end

"""
    solve_VariationalStokes_displacement!(stokes::JustRelax.StokesArrays, args...; kwargs...)

Displacement-based counterpart of [`solve_VariationalStokes!`](@ref): strain, stress, and
continuity are evaluated from the displacement increment `stokes.U` of the time step, and
`stokes.V = stokes.U / dt`. Both solvers converge to the same solution. Takes the same
arguments, except that `flow_bcs` must be `DisplacementBoundaryConditions`, there is no
`strain_increment` keyword, and `λ_relaxation` defaults to `0.2`.
"""
function solve_VariationalStokes_displacement!(stokes::JustRelax.StokesArrays, args...; kwargs...)
    reject_periodic_bcs(flow_bcs_of(args), "`solve_VariationalStokes_displacement!`")
    reject_incompressible_cap(rheology_of(args), "`solve_VariationalStokes_displacement!`")
    return solve_VariationalStokes_displacement!(
        backend(stokes), stokes, args...; kwargs = flatten_solver_kwargs(kwargs)
    )
end

solve_VariationalStokes_displacement!(::ModuleTrait, stokes, args...; kwargs) =
    _solve_VS_displacement!(stokes, args...; kwargs...)

require_displacement_bcs(::DisplacementBoundaryConditions) = nothing
require_displacement_bcs(::AbstractFlowBoundaryConditions) = throw(
    ArgumentError("`solve_VariationalStokes_displacement!` requires `DisplacementBoundaryConditions`; use `solve_VariationalStokes!` with `VelocityBoundaryConditions`")
)

function _solve_VS_displacement!(
        stokes::JustRelax.StokesArrays,
        pt_stokes,
        grid::Geometry{2},
        flow_bcs::AbstractFlowBoundaryConditions,
        ρg,
        phase_ratios::JustPIC.PhaseRatios,
        ϕ::JustRelax.RockRatio,
        rheology,
        args,
        dt,
        igg::IGG;
        air_phase::Integer = 0,
        viscosity_cutoff = (-Inf, Inf),
        viscosity_relaxation = 1.0e-2,
        λ_relaxation = 0.2,
        iterMax = 50.0e3,
        iterMin = 1.0e2,
        nout = 500,
        b_width = (4, 4, 0),
        verbose = true,
        free_surface = false,
        surface_pressure = nothing,
        timer = nothing,
        kwargs...,
    )

    reject_timer(timer, "`solve_VariationalStokes_displacement!`")
    di = grid.di
    _di = grid._di
    _dt = inv.(dt)
    (; ϵ_rel, ϵ_abs, r, θ_dτ, ηdτ) = pt_stokes
    (; η, η_vep) = stokes.viscosity
    ni = size(stokes.P)
    require_displacement_bcs(flow_bcs)
    reject_free_surface_bcs(flow_bcs, "solve_VariationalStokes_displacement!")
    check_free_surface(free_surface)
    momentum_pressure = prepare_surface_pressure(stokes.P, surface_pressure, ϕ)

    # ~preconditioner
    ητ = deepcopy(η)
    compute_maxloc!(ητ, η; window = (1, 1))
    update_halo!(ητ)

    # the residual norms count each overlap entry on its owner only; ϕ is fixed during the solve
    weightRx = owned_cells(stokes.R.Rx) .& (@views(ϕ.Vx[2:(end - 1), :]) .> 0)
    weightRy = owned_cells(stokes.R.Ry) .& (@views(ϕ.Vy[:, 2:(end - 1)]) .> 0)
    weightRP = owned_cells(stokes.R.RP) .& (ϕ.center .> 0)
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
    norm_∇U = Float64[]
    sizehint!(norm_Rx, Int(iterMax))
    sizehint!(norm_Ry, Int(iterMax))
    sizehint!(norm_∇U, Int(iterMax))
    sizehint!(err_evo1, Int(iterMax))
    sizehint!(err_evo2, Int(iterMax))

    @copy stokes.P0 stokes.P
    θ = deepcopy(stokes.P)
    λ = @zeros(ni...)
    λv = @zeros(ni .+ 1...)

    for Aij in @tensor_center(stokes.ε_pl)
        Aij .= 0.0
    end

    compute_ρg!(ρg, phase_ratios, rheology, args; air_phase)
    compute_viscosity!(stokes, phase_ratios, args, rheology, viscosity_cutoff; air_phase)
    displacement2velocity!(stokes, dt, flow_bcs)

    while iter ≤ iterMax
        iterMin < iter && (rel_err < ϵ_rel || err < ϵ_abs) && break

        compute_maxloc!(ητ, η; window = (1, 1))
        update_halo!(ητ)

        @parallel (@idx ni) compute_∇V!(stokes.∇V, @velocity(stokes), ϕ, _di.vertex)

        @parallel (@idx ni) compute_∇V!(stokes.∇U, @displacement(stokes), ϕ, _di.vertex)

        compute_variational_P_displacement!(
            θ,
            stokes.P0,
            stokes.R.RP,
            stokes.∇U,
            stokes.Q,
            ητ,
            rheology,
            phase_ratios,
            ϕ,
            dt,
            r,
            θ_dτ,
            args;
            air_phase,
        )

        update_ρg!(ρg, phase_ratios, rheology, args; air_phase)

        @parallel (@idx ni .+ 1) compute_strain_rate!(
            @strain_increment(stokes)...,
            stokes.∇U,
            @displacement(stokes)...,
            ϕ,
            _di.vertex,
            _di.velocity[1],
            _di.velocity[2],
        )

        @parallel (@idx ni .+ 1) compute_strain_rate_from_increment!(
            @strain(stokes)..., @strain_increment(stokes)..., ϕ, _dt
        )

        update_viscosity_τII!(
            stokes,
            phase_ratios,
            args,
            rheology,
            viscosity_cutoff;
            air_phase,
            relaxation = viscosity_relaxation,
        )

        foreach(STRESS_PASSES_2D) do pass
            @parallel (@idx ni .+ 1) update_stresses_center_vertex!(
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
                phase_ratios.vertex,
                ϕ,
                air_phase,
            )
        end

        update_halo!(stokes.τ.xy)

        @parallel (@idx ni .+ 1) compute_V!(
            @velocity(stokes)...,
            stokes.R.Rx,
            stokes.R.Ry,
            momentum_pressure,
            @stress(stokes)...,
            ηdτ,
            ρg...,
            ητ,
            ϕ,
            _di.center,
            _di.vertex,
            dt * free_surface,
        )
        velocity2displacement!(stokes, dt)
        flow_bcs!(stokes, flow_bcs)
        update_halo!(@velocity(stokes)..., @displacement(stokes)...)

        iter += 1

        if iter % nout == 0 && iter > 1

            errs = (
                masked_rms_mpi(weightRx, stokes.R.Rx, nRx),
                masked_rms_mpi(weightRy, stokes.R.Ry, nRy),
                masked_rms_mpi(weightRP, stokes.R.RP, nRP),
            )

            push!(norm_Rx, errs[1])
            push!(norm_Ry, errs[2])
            push!(norm_∇U, errs[3])
            # RP is a strain; the error measures the velocity divergence
            errs_V = (errs[1], errs[2], errs[3] * _dt)
            scales = residual_scales(stokes, Vi, weightRP, (weightRx, weightRy), lx, lx_dx, ϵ_rel, last(scales1))
            isempty(err_evo1) && (scales1 = scales)
            err = stokes_error(errs_V, lx, scales)
            push!(err_evo1, err)
            push!(err_evo2, iter)
            # the relative test keeps the scales of the first check, so it measures the drop of the residuals alone
            length(err_evo1) == 1 && (err_it1 = err)
            rel_err = stokes_error(errs_V, lx, scales1) / err_it1

            if igg.me == 0 && ((verbose && rel_err > ϵ_rel && err > ϵ_abs) || iter == iterMax)
                @printf(
                    "Total steps = %d, abs_err = %1.3e , rel_err = %1.3e [norm_Rx=%1.3e, norm_Ry=%1.3e, norm_∇U=%1.3e] \n",
                    iter,
                    err,
                    rel_err,
                    norm_Rx[end],
                    norm_Ry[end],
                    norm_∇U[end]
                )
            end
            isnan(err) && error("NaN(s)")
        end

        if igg.me == 0 && (rel_err < ϵ_rel || (err < ϵ_abs))
            println("Pseudo-transient iterations converged in $iter iterations")
        end
    end

    extend_velocity_into_air!(stokes, ϕ, flow_bcs)

    @parallel (@idx ni .+ 1) compute_vorticity!(
        stokes.ω.xy, @velocity(stokes)..., _di.velocity[1], _di.velocity[2]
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

    return (; iter, err_evo1, err_evo2, norm_Rx, norm_Ry, norm_∇U)
end

function _solve_VS_displacement!(
        stokes::JustRelax.StokesArrays,
        pt_stokes,
        di::Union{NTuple{2, <:Real}, NamedTuple},
        flow_bcs::AbstractFlowBoundaryConditions,
        ρg,
        phase_ratios::JustPIC.PhaseRatios,
        ϕ::JustRelax.RockRatio,
        rheology,
        args,
        dt,
        igg::IGG;
        kwargs...,
    )
    grid = JustRelax.legacy_uniform_grid(size(stokes.P), di)
    return _solve_VS_displacement!(stokes, pt_stokes, grid, flow_bcs, ρg, phase_ratios, ϕ, rheology, args, dt, igg; kwargs...)
end
