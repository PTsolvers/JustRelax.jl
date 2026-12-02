## 2D VISCO-ELASTIC STOKES SOLVER

# backend trait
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
- `λ_relaxation`: Relaxation factor for the plastic multiplier. Default: `0.2`.
- `strain_increment`: Solve for displacement increments alongside velocity. Default: `false`.
- `iterMax`: Maximum number of pseudo-transient iterations. Default: `50.0e3`.
- `iterMin`: Minimum number of pseudo-transient iterations. Default: `1.0e2`.
- `nout`: Output frequency for residuals. Default: `500`.
- `verbose`: Print iteration info. Default: `true`.
- `free_surface`: Include the density-gradient free-surface stabilization term. Default: `false`.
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

# entry point for extensions
"""
    solve_VariationalStokes!(backend::BackendTrait, stokes::JustRelax.StokesArrays, args...; kwargs)

Stokes solver entry point for variational Stokes solvers. This function dispatches to the appropriate implementation based on the backend provided in the function call.
"""
function solve_VariationalStokes!(::CPUBackendTrait, stokes, args...; kwargs)
    return _solve_VS!(stokes, args...; kwargs...)
end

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
        λ_relaxation = 0.2,
        iterMax = 50.0e3,
        iterMin = 1.0e2,
        nout = 500,
        b_width = (4, 4, 0),
        verbose = true,
        free_surface = false,
        surface_pressure = nothing,
        kwargs...,
    )

    # unpack

    di = grid.di
    _di = grid._di
    _dt = inv.(dt)
    (; ϵ_rel, ϵ_abs, r, θ_dτ, ηdτ) = pt_stokes
    (; η, η_vep) = stokes.viscosity
    ni = size(stokes.P)
    momentum_pressure = prepare_surface_pressure(stokes.P, surface_pressure, ϕ, flow_bcs)

    nRx = √((nx_g() - 2) * (ny_g() - 1))
    nRy = √((nx_g() - 1) * (ny_g() - 2))
    nRP = √(nx_g() * ny_g())

    # ~preconditioner
    ητ = deepcopy(η)
    # @hide_communication b_width begin # communication/computation overlap
    compute_maxloc!(ητ, η; window = (1, 1))
    update_halo!(ητ)
    # end

    # errors
    # the residual norms count each overlap entry on its owner only; ϕ is fixed during the solve
    weightRx = owned_cells(stokes.R.Rx) .& (@views(ϕ.Vx[2:(end - 1), :]) .> 0)
    weightRy = owned_cells(stokes.R.Ry) .& (@views(ϕ.Vy[:, 2:(end - 1)]) .> 0)
    weightRP = owned_cells(stokes.R.RP) .& (ϕ.center .> 0)
    err_it1 = 1.0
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

    # solver loop
    @copy stokes.P0 stokes.P
    wtime0 = 0.0
    relλ = λ_relaxation
    θ = deepcopy(stokes.P)
    λ = @zeros(ni...)
    λv = @zeros(ni .+ 1...)
    Vx_on_Vy = @zeros(size(stokes.V.Vy))
    η0 = deepcopy(η)
    do_visc = true

    for Aij in @tensor_center(stokes.ε_pl)
        Aij .= 0.0
    end

    # compute buoyancy forces and viscosity
    compute_ρg!(ρg[end], phase_ratios, rheology, args; air_phase)
    compute_viscosity!(stokes, phase_ratios, args, rheology, viscosity_cutoff; air_phase = air_phase)
    displacement2velocity!(stokes, dt, flow_bcs)

    while iter ≤ iterMax
        iterMin < iter && ((err / err_it1) < ϵ_rel || err < ϵ_abs) && break

        wtime0 += @elapsed begin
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
                args,
            )

            update_ρg!(ρg[2], phase_ratios, rheology, args; air_phase)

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
                air_phase = air_phase,
                relaxation = viscosity_relaxation,
            )

            if strain_increment
                @parallel (@idx ni .+ 1) update_stresses_center_vertex!(
                    @strain(stokes),
                    @strain_increment(stokes),
                    @plastic_strain(stokes),
                    stokes.EII_pl,
                    stokes.ε_vol_pl,
                    stokes.EVol_pl,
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
                    relλ,
                    dt,
                    θ_dτ,
                    rheology,
                    phase_ratios.center,
                    phase_ratios.vertex,
                    ϕ,
                )
            else
                @parallel (@idx ni .+ 1) update_stresses_center_vertex!(
                    @strain(stokes),
                    @plastic_strain(stokes),
                    stokes.EII_pl,
                    stokes.ε_vol_pl,
                    stokes.EVol_pl,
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
                    relλ,
                    dt,
                    θ_dτ,
                    rheology,
                    phase_ratios.center,
                    phase_ratios.vertex,
                    ϕ,
                )
            end

            update_halo!(stokes.τ.xy)
            free_surface_stress_bcs!(stokes, flow_bcs, Val(2))

            # @hide_communication b_width begin # communication/computation overlap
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
            # apply boundary conditions
            velocity2displacement!(stokes, dt)
            flow_bcs!(stokes, flow_bcs)
            free_surface_bcs!(stokes, flow_bcs, η_vep, di.velocity..., Val(2))
            update_halo!(@velocity(stokes)...)
            # end
        end

        iter += 1

        if iter % nout == 0 && iter > 1

            errs = (
                masked_norm_mpi(weightRx, stokes.R.Rx) / nRx,
                masked_norm_mpi(weightRy, stokes.R.Ry) / nRy,
                masked_norm_mpi(weightRP, stokes.R.RP) / nRP,
            )

            push!(norm_Rx, errs[1])
            push!(norm_Ry, errs[2])
            push!(norm_∇V, errs[3])
            err = maximum_mpi(errs)
            push!(err_evo1, err)
            push!(err_evo2, iter)
            err_it1 = maximum_mpi([norm_Rx[1], norm_Ry[1], norm_∇V[1]])
            rel_err = err / err_it1

            if igg.me == 0 #&& ((verbose && err > ϵ_rel) || iter == iterMax)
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

        if igg.me == 0 && ((err / err_it1) < ϵ_rel || (err < ϵ_abs))
            println("Pseudo-transient iterations converged in $iter iterations")
        end
    end

    # compute vorticity
    @parallel (@idx ni .+ 1) compute_vorticity!(
        stokes.ω.xy, @velocity(stokes)..., _di.velocity[1], _di.velocity[2]
    )

    extend_velocity_into_air!(stokes, ϕ, flow_bcs)

    update_shear_halo!(stokes.ε, stokes.ε_pl, stokes.Δε)

    # Interpolate shear components to cell center arrays
    shear2center!(stokes.ε)
    shear2center!(stokes.ε_pl)
    shear2center!(stokes.Δε)

    # accumulate plastic strain tensor
    accumulate_tensor!(stokes.EII_pl, stokes.ε_pl, dt)
    stokes.λ .= λ
    stokes.λv .= λv
    accumulate_vol!(stokes.EVol_pl, stokes.ε_vol_pl, dt)

    @parallel (@idx ni .+ 1) multi_copy!(@tensor(stokes.τ_o), @tensor(stokes.τ))
    @parallel (@idx ni) multi_copy!(@tensor_center(stokes.τ_o), @tensor_center(stokes.τ))

    return (
        iter = iter,
        err_evo1 = err_evo1,
        err_evo2 = err_evo2,
        norm_Rx = norm_Rx,
        norm_Ry = norm_Ry,
        norm_∇V = norm_∇V,
    )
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
