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
- `λ_relaxation`: Relaxation factor for the plastic multiplier; `1` means no relaxation. Default: `1`.
- `iterMax`: Maximum number of pseudo-transient iterations. Default: `10.0e3`.
- `nout`: Output frequency for residuals. Default: `500`.
- `verbose`: Print iteration info. Default: `true`.
- `b_width`: Halo width used to overlap communication with computation. Default: `(4, 4, 4)`.
- `free_surface`: Factor θ of the density-gradient free-surface stabilization: `false` (off), `true` (θ = 1, first order and monotone), or a real in [1/2, 1]; θ = 1/2 is second order but alternates in sign when `dt` exceeds twice the surface relaxation time. Default: `false`.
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

function solve_VariationalStokes!(::ModuleTrait, stokes, args...; kwargs)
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
        λ_relaxation = 1,
        viscosity_cutoff = (-Inf, Inf),
        free_surface = false,
        surface_pressure = nothing,
        timer = nothing,
        kwargs...,
    ) where {N}

    reject_timer(timer, "`solve_VariationalStokes!`")
    (; ϵ_rel, ϵ_abs) = pt_stokes
    require_uniform_spacing(grid, "`solve_VariationalStokes!`")
    _di = grid._di.center
    ni = size(stokes.P)
    reject_free_surface_bcs(flow_bcs, "solve_VariationalStokes!")
    check_free_surface(free_surface)
    prune_orphan_faces!(ϕ)
    momentum_pressure = prepare_surface_pressure(stokes.P, surface_pressure, ϕ)
    (; η, η_vep) = stokes.viscosity

    # the residual norms count each overlap entry on its owner only, and rock only; ϕ is fixed
    # during the solve
    weightRx = owned_cells(stokes.R.Rx, (1, 1, 1)) .& (@views(ϕ.Vx[2:(end - 1), :, :]) .> 0)
    weightRy = owned_cells(stokes.R.Ry, (1, 1, 1)) .& (@views(ϕ.Vy[:, 2:(end - 1), :]) .> 0)
    weightRz = owned_cells(stokes.R.Rz, (1, 1, 1)) .& (@views(ϕ.Vz[:, :, 2:(end - 1)]) .> 0)
    weightRP = owned_cells(stokes.R.RP) .& (ϕ.center .> 0)
    nRx, nRy, nRz, nRP = map(masked_count_mpi, (weightRx, weightRy, weightRz, weightRP), ("Rx", "Ry", "Rz", "RP"))
    Vi = velocity_unknowns(@velocity(stokes), @residuals(stokes.R), 3)
    lx, lx_dx = residual_lengths(grid)
    err_it1 = 1.0
    rel_err = 1.0
    scales1 = (1.0, 1.0, 0.0)
    err = Inf
    iter = 0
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
    τ_trial = trial_buffers(stokes)
    η_inv = similar(stokes.viscosity.η)

    wtime0 = 0.0
    ητ = deepcopy(η)
    # compute_V! uses enough registers that CUDA caps its blocks at 256 threads, while
    # ParallelStencil's default launch can exceed that (e.g. 17×16 threads for a 17-wide range).
    nthreads_V = (32, 4, 1)
    nblocks_V = cld.(ni .+ 1, nthreads_V)

    compute_ρg!(ρg, phase_ratios, rheology, args; air_phase)
    compute_viscosity!(stokes, phase_ratios, args, rheology, viscosity_cutoff; air_phase)

    displacement2velocity!(stokes, dt, flow_bcs)

    while iter < 2 || ((rel_err > ϵ_rel && err > ϵ_abs) && iter ≤ iterMax)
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
                args;
                air_phase,
            )

            @parallel (@idx ni .+ 1) compute_strain_rate!(
                stokes.∇V, @strain(stokes)..., @velocity(stokes)..., ϕ, _di, _di, _di, _di
            )

            update_ρg!(ρg, phase_ratios, rheology, args; air_phase)

            update_viscosity_τII!(
                stokes,
                phase_ratios,
                args,
                rheology,
                viscosity_cutoff;
                air_phase,
                relaxation = viscosity_relaxation,
            )

            # edge viscosity: harmonic mean of the four cells around the edge
            @. η_inv = inv(stokes.viscosity.η)
            compute_trial_stress!(τ_trial, stokes, η_inv, rheology, phase_ratios, dt, ϕ, air_phase)
            # the cells next to the rank boundary read the edge trial stress
            update_halo!(τ_trial.yz, τ_trial.xz, τ_trial.xy)
            # Fixed 256-thread blocks avoid heuristic rounding above the GPU kernel limit.
            foreach(STRESS_PASSES_3D) do pass
                @parallel (@idx ni .+ 1) cld.(ni .+ 1, (32, 8, 1)) (32, 8, 1) update_stresses_center_vertex!(
                    pass,
                    @strain(stokes),
                    @plastic_strain(stokes),
                    stokes.EII_pl,
                    stokes.ε_vol_pl,
                    @tensor_center(stokes.τ),
                    (stokes.τ.yz, stokes.τ.xz, stokes.τ.xy),
                    τ_trial,
                    θ,
                    stokes.P,
                    fluid_pressure(args, stokes.P),
                    stokes.viscosity.η,
                    λ,
                    (λv_yz, λv_xz, λv_xy),
                    stokes.τ.II,
                    stokes.viscosity.η_vep,
                    λ_relaxation,
                    dt,
                    pt_stokes.θ_dτ,
                    rheology,
                    phase_ratios.center,
                    phase_ratios.xy,
                    phase_ratios.yz,
                    phase_ratios.xz,
                    ϕ,
                    air_phase,
                )
            end
            update_halo!(stokes.τ.yz)
            update_halo!(stokes.τ.xz)
            update_halo!(stokes.τ.xy)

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
            velocity2displacement!(stokes, dt)
            flow_bcs!(stokes, flow_bcs)
            update_halo!(@velocity(stokes)...)
        end

        iter += 1
        if iter % nout == 0 && iter > 1
            for (norm_Ri, Ri, weightRi, nRi) in zip((norm_Rx, norm_Ry, norm_Rz), @residuals(stokes.R), (weightRx, weightRy, weightRz), (nRx, nRy, nRz))
                push!(norm_Ri, masked_rms_mpi(weightRi, Ri, nRi))
            end
            push!(norm_∇V, masked_rms_mpi(weightRP, stokes.R.RP, nRP))
            scales = residual_scales(stokes, Vi, weightRP, (weightRx, weightRy, weightRz), lx, lx_dx, ϵ_rel, last(scales1))
            isempty(err_evo1) && (scales1 = scales)
            err = stokes_error((norm_Rx[end], norm_Ry[end], norm_Rz[end], norm_∇V[end]), lx, scales)
            push!(err_evo1, err)
            push!(err_evo2, iter)
            # the relative test keeps the scales of the first check, so it measures the drop of the residuals alone
            length(err_evo1) == 1 && (err_it1 = err)
            rel_err = stokes_error((norm_Rx[end], norm_Ry[end], norm_Rz[end], norm_∇V[end]), lx, scales1) / err_it1

            if igg.me == 0 && ((verbose && rel_err > ϵ_rel && err > ϵ_abs) || iter == iterMax)
                @printf(
                    "iter = %d, abs_err = %1.3e, rel_err = %1.3e [norm_Rx=%1.3e, norm_Ry=%1.3e, norm_Rz=%1.3e, norm_∇V=%1.3e] \n",
                    iter,
                    err,
                    rel_err,
                    norm_Rx[end],
                    norm_Ry[end],
                    norm_Rz[end],
                    norm_∇V[end]
                )
            end
            isnan(err) && error("NaN(s)")
        end

        if igg.me == 0 && (rel_err < ϵ_rel || (err < ϵ_abs))
            println("Pseudo-transient iterations converged in $iter iterations")
        end
    end

    av_time = wtime0 / (iter - 1)

    extend_velocity_into_air!(stokes, ϕ, flow_bcs)

    @parallel (@idx ni .+ 1) compute_vorticity!(
        stokes.ω.yz, stokes.ω.xz, stokes.ω.xy, @velocity(stokes)..., grid._di.velocity...
    )

    update_shear_halo!(stokes.ε, stokes.ε_pl, stokes.Δε)

    shear2center!(stokes.ε)
    shear2center!(stokes.ε_pl)
    shear2center!(stokes.Δε)

    accumulate_tensor!(stokes.EII_pl, stokes.ε_pl, dt)
    stokes.λ .= λ
    # the outermost edges of a rank hold multipliers from one-sided stencils
    update_halo!(λv_yz, λv_xz, λv_xy)
    stokes.λv_yz .= λv_yz
    stokes.λv_xz .= λv_xz
    stokes.λv_xy .= λv_xy
    accumulate_vol!(stokes.EVol_pl, stokes.ε_vol_pl, dt)

    @parallel (@idx ni .+ 1) multi_copy!(@tensor(stokes.τ_o), @tensor(stokes.τ))
    @parallel (@idx ni) multi_copy!(@tensor_center(stokes.τ_o), @tensor_center(stokes.τ))
    # center shear old stress: mean of the old stress at the vertices or edges that own it
    shear2center!(stokes.τ_o)

    return (; iter, err_evo1, err_evo2, norm_Rx, norm_Ry, norm_Rz, norm_∇V, time = wtime0, av_time)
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
