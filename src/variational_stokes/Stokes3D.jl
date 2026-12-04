## 3D VISCO-ELASTIC STOKES SOLVER

# backend trait
"""
    solve_VariationalStokes!(stokes::JustRelax.StokesArrays, args...; kwargs...)

Solve the 3D volume-fraction variational Stokes problem with matrix-free
pseudo-transient iterations.

`ϕ` carries liquid weights at pressure cells, stress vertices and staggered
velocity faces; zero-weight rows are written as zero instead of being solved
with air material properties. See the 2D method for the pressure/velocity
connectivity rule the weights encode.

# Arguments (in the following order)
- `stokes`: `JustRelax.StokesArrays` containing the simulation fields.
- `pt_stokes`: Pseudo-transient coefficients, from `PTStokesCoeffs`.
- `grid`: `Geometry{3}` object carrying grid spacing and staggered-grid coordinates. A legacy
  3D spacing tuple or named tuple is also accepted and converted to a uniform `Geometry`.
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
- `iterMax`: Maximum number of pseudo-transient iterations. Default: `10.0e3`.
- `nout`: Output frequency for residuals. Default: `500`.
- `verbose`: Print iteration info. Default: `true`.
- `b_width`: Halo width used to overlap communication with computation. Default: `(4, 4, 4)`.
- `free_surface`: Include the density-gradient free-surface stabilization term. Default: `false`.
- `surface_pressure`: Prescribed compressive pressure on the embedded rock–air interface;
  `nothing` (default), a real scalar, or a cell-centered field shaped like `stokes.P`.
  Extend fields smoothly through the interface stencil. Requires `flow_bcs.free_surface = false`.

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
function solve_VariationalStokes!(::CPUBackendTrait, stokes, args...; kwargs)
    return _solve_VS!(stokes, args...; kwargs...)
end

# GeoParams and multiple phases
function _solve_VS!(
        stokes::JustRelax.StokesArrays,
        pt_stokes,
        grid::Geometry{3},
        flow_bcs::AbstractFlowBoundaryConditions,
        ρg,
        phase_ratios::JustPIC.PhaseRatios,
        ϕ::JustRelax.RockRatio,
        rheology::NTuple{N, AbstractMaterialParamsStruct},
        args,
        dt,
        igg::IGG;
        air_phase::Integer = 0,
        iterMax = 10.0e3,
        nout = 500,
        b_width = (4, 4, 4),
        verbose = true,
        viscosity_relaxation = 1.0e-2,
        viscosity_cutoff = (-Inf, Inf),
        free_surface = false,
        surface_pressure = nothing,
        kwargs...,
    ) where {N}

    ## UNPACK

    # solver related
    ϵ_rel = pt_stokes.ϵ_rel
    ϵ_abs = pt_stokes.ϵ_abs
    # geometry
    di = grid.di
    _di = grid._di
    di = di isa NamedTuple ? di.center : di
    require_uniform_spacing(grid, "`solve_VariationalStokes!`")
    _di = _di isa NamedTuple ? _di.center : _di
    ni = size(stokes.P)
    momentum_pressure = prepare_surface_pressure(stokes.P, surface_pressure, ϕ, flow_bcs)
    (; η, η_vep) = stokes.viscosity

    # errors
    # the residual norms count each overlap entry on its owner only
    weightRx, weightRy, weightRz = map(R -> owned_cells(R, (1, 1, 1)), @residuals(stokes.R))
    weightRP = owned_cells(stokes.R.RP)
    err_it1 = 1.0
    err = Inf
    iter = 0
    cont = 0
    err_evo1 = Float64[]
    err_evo2 = Int64[]
    norm_Rx = Float64[]
    norm_Ry = Float64[]
    norm_Rz = Float64[]
    norm_∇V = Float64[]

    @copy stokes.P0 stokes.P
    θ = deepcopy(stokes.P)
    λ = @zeros(ni...)
    λv_yz = @zeros(size(stokes.τ.yz)...)
    λv_xz = @zeros(size(stokes.τ.xz)...)
    λv_xy = @zeros(size(stokes.τ.xy)...)

    # solver loop
    wtime0 = 0.0
    ητ = deepcopy(η)
    # compute_V! uses enough registers that CUDA caps its blocks at 256 threads, while
    # ParallelStencil's default launch can exceed that (e.g. 17×16 threads for a 17-wide range).
    nthreads_V = (32, 4, 1)
    nblocks_V = cld.(ni .+ 1, nthreads_V)

    # compute buoyancy forces and viscosity
    compute_ρg!(ρg, phase_ratios, rheology, args; air_phase)
    compute_viscosity!(stokes, phase_ratios, args, rheology, viscosity_cutoff; air_phase)

    # convert displacement to velocity
    displacement2velocity!(stokes, dt, flow_bcs)

    while iter < 2 || (((err / err_it1) > ϵ_rel && err > ϵ_abs) && iter ≤ iterMax)
        wtime0 += @elapsed begin
            # ~preconditioner
            compute_maxloc!(ητ, η)
            update_halo!(ητ)

            @parallel (@idx ni) compute_∇V!(stokes.∇V, @velocity(stokes), ϕ, _di)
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
                pt_stokes.r,
                pt_stokes.θ_dτ,
                args,
            )

            @parallel (@idx ni .+ 1) compute_strain_rate!(
                stokes.∇V, @strain(stokes)..., @velocity(stokes)..., ϕ, _di, _di, _di, _di
            )

            # Update buoyancy
            update_ρg!(ρg, phase_ratios, rheology, args; air_phase)

            # Update viscosity
            update_viscosity_τII!(
                stokes,
                phase_ratios,
                args,
                rheology,
                viscosity_cutoff;
                air_phase = air_phase,
                relaxation = viscosity_relaxation,
            )

            # Fixed 256-thread blocks avoid heuristic rounding above the GPU kernel limit.
            @parallel (@idx ni .+ 1) cld.(ni .+ 1, (32, 8, 1)) (32, 8, 1) update_stresses_center_vertex!(
                @strain(stokes),
                @plastic_strain(stokes),
                stokes.EII_pl,
                stokes.ε_vol_pl,
                stokes.EVol_pl,
                @tensor_center(stokes.τ),
                (stokes.τ.yz, stokes.τ.xz, stokes.τ.xy),
                @tensor_center(stokes.τ_o),
                (stokes.τ_o.yz, stokes.τ_o.xz, stokes.τ_o.xy),
                θ,
                stokes.P,
                fluid_pressure(args, stokes.P),
                stokes.viscosity.η,
                λ,
                (λv_yz, λv_xz, λv_xy),
                stokes.τ.II,
                stokes.viscosity.η_vep,
                0.2,
                dt,
                pt_stokes.θ_dτ,
                rheology,
                phase_ratios.center,
                phase_ratios.vertex,
                phase_ratios.xy,
                phase_ratios.yz,
                phase_ratios.xz,
                ϕ,
            )
            update_halo!(stokes.τ.yz)
            update_halo!(stokes.τ.xz)
            update_halo!(stokes.τ.xy)
            free_surface_stress_bcs!(stokes, flow_bcs, Val(3))

            @parallel (@idx ni .+ 1) nblocks_V nthreads_V compute_V!(
                @velocity(stokes)...,
                @residuals(stokes.R)...,
                momentum_pressure,
                ρg...,
                @stress(stokes)...,
                ητ,
                pt_stokes.ηdτ,
                ϕ,
                _di,
                dt * free_surface,
            )
            # apply boundary conditions
            velocity2displacement!(stokes, dt)
            flow_bcs!(stokes, flow_bcs)
            free_surface_bcs!(stokes, flow_bcs, η_vep, grid.di.velocity..., Val(3))
            update_halo!(@velocity(stokes)...)
        end

        iter += 1
        if iter % nout == 0 && iter > 1
            cont += 1
            for (norm_Ri, Ri, weightRi) in zip((norm_Rx, norm_Ry, norm_Rz), @residuals(stokes.R), (weightRx, weightRy, weightRz))
                push!(
                    norm_Ri,
                    masked_norm_mpi(weightRi, Ri) / √((nx_g() - 1) * (ny_g() - 1) * (nz_g() - 1)),
                )
            end
            push!(norm_∇V, masked_norm_mpi(weightRP, stokes.R.RP) / (nx_g() * ny_g() * nz_g()))
            err = max(norm_Rx[cont], norm_Ry[cont], norm_Rz[cont], norm_∇V[cont])
            push!(err_evo1, err)
            push!(err_evo2, iter)
            err_it1 = max(norm_Rx[1], norm_Ry[1], norm_Rz[1], norm_∇V[1])
            rel_err = err / err_it1

            if igg.me == 0 && ((verbose && (err / err_it1) > ϵ_rel && err > ϵ_abs) || iter == iterMax)
                @printf(
                    "iter = %d, abs_err = %1.3e, rel_err = %1.3e [norm_Rx=%1.3e, norm_Ry=%1.3e, norm_Rz=%1.3e, norm_∇V=%1.3e] \n",
                    iter,
                    err,
                    rel_err,
                    norm_Rx[cont],
                    norm_Ry[cont],
                    norm_Rz[cont],
                    norm_∇V[cont]
                )
            end
            isnan(err) && error("NaN(s)")
        end

        if igg.me == 0 && ((err / err_it1) < ϵ_rel || (err < ϵ_abs))
            println("Pseudo-transient iterations converged in $iter iterations")
        end
    end

    av_time = wtime0 / (iter - 1) # average time per iteration

    extend_velocity_into_air!(stokes, ϕ, flow_bcs)

    # compute vorticity
    @parallel (@idx ni .+ 1) compute_vorticity!(
        stokes.ω.yz, stokes.ω.xz, stokes.ω.xy, @velocity(stokes)..., grid._di.velocity...
    )

    update_shear_halo!(stokes.ε, stokes.ε_pl, stokes.Δε)

    # Interpolate shear components to cell center arrays
    shear2center!(stokes.ε)
    shear2center!(stokes.ε_pl)
    shear2center!(stokes.Δε)

    # accumulate plastic strain tensor
    accumulate_tensor!(stokes.EII_pl, stokes.ε_pl, dt)
    stokes.λ .= λ
    stokes.λv_yz .= λv_yz
    stokes.λv_xz .= λv_xz
    stokes.λv_xy .= λv_xy
    accumulate_vol!(stokes.EVol_pl, stokes.ε_vol_pl, dt)

    @parallel (@idx ni .+ 1) multi_copy!(@tensor(stokes.τ_o), @tensor(stokes.τ))
    @parallel (@idx ni) multi_copy!(@tensor_center(stokes.τ_o), @tensor_center(stokes.τ))

    return (
        iter = iter,
        err_evo1 = err_evo1,
        err_evo2 = err_evo2,
        norm_Rx = norm_Rx,
        norm_Ry = norm_Ry,
        norm_Rz = norm_Rz,
        norm_∇V = norm_∇V,
        time = wtime0,
        av_time = av_time,
    )
end

function _solve_VS!(
        stokes::JustRelax.StokesArrays,
        pt_stokes,
        di::Union{NTuple{3, <:Real}, NamedTuple},
        flow_bcs::AbstractFlowBoundaryConditions,
        ρg,
        phase_ratios::JustPIC.PhaseRatios,
        ϕ::JustRelax.RockRatio,
        rheology::NTuple{N, AbstractMaterialParamsStruct},
        args,
        dt,
        igg::IGG;
        kwargs...,
    ) where {N}
    grid = JustRelax.legacy_uniform_grid(size(stokes.P), di)
    return _solve_VS!(stokes, pt_stokes, grid, flow_bcs, ρg, phase_ratios, ϕ, rheology, args, dt, igg; kwargs...)
end
