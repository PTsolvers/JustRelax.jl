@parallel function update_τ_o!(
        τxx_o, τyy_o, τzz_o, τxy_o, τxz_o, τyz_o, τxx, τyy, τzz, τxy, τxz, τyz
    )
    @all(τxx_o) = @all(τxx)
    @all(τyy_o) = @all(τyy)
    @all(τzz_o) = @all(τzz)
    @all(τxy_o) = @all(τxy)
    @all(τxz_o) = @all(τxz)
    @all(τyz_o) = @all(τyz)
    return nothing
end

function update_τ_o!(stokes::JustRelax.StokesArrays)
    return @parallel update_τ_o!(@tensor(stokes.τ_o)..., @stress(stokes)...)
end

"""
    solve!(stokes::StokesArrays, pt_stokes, grid, flow_bcs, ρg, phase_ratios, rheology, args, dt, igg; kwargs...)

Solve the 3D viscoelastoplastic Stokes equations to pseudo-transient convergence, updating
`stokes` (velocity, pressure, stress, viscosity) in place for one physical time step `dt`.
This is the general, multi-phase call form used by most models; dispatch on the type of
the sixth argument also accepts, for simpler/benchmark setups:
- a single-phase `rheology::GeoParams.MaterialParams` in place of `phase_ratios`/`rheology`
  (drop the `phase_ratios` argument), or
- constant `K, G` (bulk and shear modulus) fields in place of `phase_ratios`/`rheology`/`args`,
  for linear viscoelastic problems with no material rheology.
`grid` may also be replaced by the grid spacing `di` alone (a `NTuple`/`NamedTuple`).

# Arguments
- `stokes`: solver state allocated with `StokesArrays`.
- `pt_stokes`: pseudo-transient coefficients, e.g. from `PTStokesCoeffs`.
- `grid`: the model `Geometry`.
- `flow_bcs`: velocity/displacement boundary conditions.
- `ρg`: buoyancy forcing `(ρgx, ρgy, ρgz)`.
- `phase_ratios`: per-cell/per-node phase fractions (a `JustPIC.PhaseRatios`).
- `rheology`: one `GeoParams.MaterialParams` per phase.
- `args`: auxiliary fields (e.g. temperature `T`, pressure `P`) used by the constitutive updates.
- `dt`: physical time step.
- `igg`: the distributed-grid context (`IGG`).

# Keyword arguments
- `iterMax = 10e3`: maximum pseudo-transient iterations.
- `nout = 500`: check convergence every `nout` iterations.
- `viscosity_relaxation = 1e-2`: relaxation factor for nonlinear viscosity updates.
- `viscosity_cutoff = (-Inf, Inf)`: clamp bounds for the effective viscosity.
- `λ_relaxation = 1`: relaxation factor for the plastic multiplier; `1` means no relaxation.
- `b_width = (4, 4, 4)`: halo width used when overlapping communication and computation.
- `verbose = true`: print convergence progress.
- `allow_unconverged = true`: warn when the iterations stop at `iterMax` without converging; `false` throws an error instead.

The returned `NamedTuple` includes `converged`.

Dispatches on the CPU/CUDA/AMDGPU backend selected by `stokes`.
"""
function solve!(stokes::JustRelax.StokesArrays, args...; kwargs)
    reject_periodic_bcs(flow_bcs_of(args), "the 3D `solve!` pseudo-transient solver")
    reject_incompressible_cap(rheology_of(args), "the 3D `solve!` pseudo-transient solver")
    return solve!(backend(stokes), stokes, args...; kwargs)
end

solve!(::CPUBackendTrait, stokes, args...; kwargs) = _solve!(stokes, args...; kwargs...)

# The 3D kernels take every derivative with `_di.center`, indexed by cell. On a nonuniform
# grid that vector holds one spacing fewer than there are cells.
function require_uniform_spacing(grid::Geometry{3}, solver)
    grid._di.center isa NTuple{3, Number} || throw(
        ArgumentError(
            "$solver supports only uniform grids in 3D; build `grid` with `Geometry(ni, li; origin)`"
        )
    )
    return nothing
end

function _solve!(
        stokes::JustRelax.StokesArrays,
        pt_stokes,
        grid::Geometry{3},
        flow_bcs::AbstractFlowBoundaryConditions,
        ρg,
        K,
        G,
        dt,
        igg::IGG;
        viscosity_relaxation = 1.0e-2,
        iterMax = 10.0e3,
        nout = 500,
        b_width = (4, 4, 4),
        verbose = true,
        timer = nothing,
        allow_unconverged = true,
        kwargs...,
    )

    reject_timer(timer, "the 3D `solve!` method with bulk and shear moduli `K, G`")
    (; ϵ_rel, ϵ_abs) = pt_stokes
    require_uniform_spacing(grid, "`solve!`")
    _di = grid._di.center
    reject_free_surface_bcs(flow_bcs, "solve!")
    ni = size(stokes.P)
    (; η) = stokes.viscosity
    @copy stokes.P0 stokes.P

    # ~preconditioner
    ητ = deepcopy(η)
    compute_maxloc!(ητ, η)
    update_halo!(ητ)

    # the residual norms count each overlap entry on its owner only
    weightRx, weightRy, weightRz = map(R -> owned_cells(R, (1, 1, 1)), @residuals(stokes.R))
    weightRP = owned_cells(stokes.R.RP)
    nRx, nRy, nRz, nRP = map(masked_count_mpi, (weightRx, weightRy, weightRz, weightRP), ("Rx", "Ry", "Rz", "RP"))
    Vi = velocity_unknowns(@velocity(stokes), @residuals(stokes.R), 3)
    lx, lx_dx = residual_lengths(grid)
    err_it1 = 1.0
    rel_err = 1.0
    scales1 = (1.0, 1.0, 0.0)
    err = 1.0
    iter = 0
    err_evo1 = Float64[]
    err_evo2 = Int64[]
    norm_Rx = Float64[]
    norm_Ry = Float64[]
    norm_Rz = Float64[]
    norm_∇V = Float64[]

    displacement2velocity!(stokes, dt, flow_bcs)

    wtime0 = 0.0
    while iter < 2 || ((rel_err > ϵ_rel && err > ϵ_abs) && iter ≤ iterMax)
        wtime0 += @elapsed begin
            @parallel (@idx ni) compute_∇V!(stokes.∇V, @velocity(stokes), _di)
            @parallel compute_P!(
                stokes.P,
                stokes.P0,
                stokes.R.RP,
                stokes.∇V,
                stokes.Q,
                η,
                K,
                G,
                dt,
                pt_stokes.r,
                pt_stokes.θ_dτ,
            )
            @parallel (@idx ni .+ 1) compute_strain_rate!(
                stokes.∇V, @strain(stokes)..., @velocity(stokes)..., _di
            )
            @parallel (@idx ni .+ 1) compute_τ!(
                @stress(stokes)...,
                @tensor(stokes.τ_o)...,
                @strain(stokes)...,
                η,
                G,
                dt,
                pt_stokes.θ_dτ,
            )
            update_halo!(@shear(stokes.τ)...)
            @hide_communication b_width begin
                @parallel compute_V!(
                    @velocity(stokes)...,
                    stokes.R.Rx,
                    stokes.R.Ry,
                    stokes.R.Rz,
                    stokes.P,
                    ρg...,
                    @stress(stokes)...,
                    ητ,
                    pt_stokes.ηdτ,
                    _di,
                )
                velocity2displacement!(stokes, dt)
                flow_bcs!(stokes, flow_bcs)
                update_halo!(@velocity(stokes)...)
            end
        end

        iter += 1
        if iter % nout == 0 && iter > 1
            push!(
                norm_Rx,
                masked_rms_mpi(weightRx, stokes.R.Rx, nRx),
            )
            push!(
                norm_Ry,
                masked_rms_mpi(weightRy, stokes.R.Ry, nRy),
            )
            push!(
                norm_Rz,
                masked_rms_mpi(weightRz, stokes.R.Rz, nRz),
            )
            push!(norm_∇V, masked_rms_mpi(weightRP, stokes.R.RP, nRP))

            # this solver does not update τII during its iterations
            _tensor_invariant!(stokes.τ)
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

    @parallel (@idx ni .+ 1) multi_copy!(@tensor(stokes.τ_o), @tensor(stokes.τ))
    @parallel (@idx ni) multi_copy!(@tensor_center(stokes.τ_o), @tensor_center(stokes.τ))

    converged = rel_err ≤ ϵ_rel || err ≤ ϵ_abs
    check_convergence(converged, allow_unconverged, "solve!", iter, (; err, rel_err), (; ϵ_abs, ϵ_rel), igg)

    return (; iter, err_evo1, err_evo2, norm_Rx, norm_Ry, norm_Rz, norm_∇V, time = wtime0, av_time, converged)
end

function _solve!(
        stokes::JustRelax.StokesArrays,
        pt_stokes,
        di::Union{NTuple{3, <:Real}, NamedTuple},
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

## 3D VISCO-ELASTO-PLASTIC STOKES SOLVER WITH GeoParams.jl

function _solve!(
        stokes::JustRelax.StokesArrays,
        pt_stokes,
        grid::Geometry{3},
        flow_bcs::AbstractFlowBoundaryConditions,
        ρg,
        rheology::MaterialParams,
        args,
        dt,
        igg::IGG;
        iterMax = 10.0e3,
        nout = 500,
        b_width = (4, 4, 4),
        viscosity_relaxation = 1.0e-2,
        viscosity_cutoff = (-Inf, Inf),
        verbose = true,
        timer = nothing,
        allow_unconverged = true,
        kwargs...,
    )

    reject_timer(timer, "the 3D `solve!` method without phase ratios")
    (; ϵ_rel, ϵ_abs) = pt_stokes
    require_uniform_spacing(grid, "`solve!`")
    _di = grid._di.center
    reject_free_surface_bcs(flow_bcs, "solve!")
    ni = size(stokes.P)
    (; η, η_vep) = stokes.viscosity

    # ~preconditioner
    ητ = deepcopy(η)

    # the residual norms count each overlap entry on its owner only
    weightRx, weightRy, weightRz = map(R -> owned_cells(R, (1, 1, 1)), @residuals(stokes.R))
    weightRP = owned_cells(stokes.R.RP)
    nRx, nRy, nRz, nRP = map(masked_count_mpi, (weightRx, weightRy, weightRz, weightRP), ("Rx", "Ry", "Rz", "RP"))
    Vi = velocity_unknowns(@velocity(stokes), @residuals(stokes.R), 3)
    lx, lx_dx = residual_lengths(grid)
    err_it1 = 1.0
    rel_err = 1.0
    scales1 = (1.0, 1.0, 0.0)
    err = 1.0
    iter = 0
    err_evo1 = Float64[]
    err_evo2 = Int64[]
    norm_Rx = Float64[]
    norm_Ry = Float64[]
    norm_Rz = Float64[]
    norm_∇V = Float64[]

    Kb = get_Kb(rheology)
    G = get_shear_modulus(rheology)
    @copy stokes.P0 stokes.P
    λ = @zeros(ni...)
    θ = @zeros(ni...)

    compute_ρg!(ρg, rheology, args)
    compute_viscosity!(stokes, args, rheology, viscosity_cutoff)

    displacement2velocity!(stokes, dt, flow_bcs)

    wtime0 = 0.0
    while iter < 2 ||  ((rel_err > ϵ_rel && err > ϵ_abs) && iter ≤ iterMax)
        wtime0 += @elapsed begin
            compute_maxloc!(ητ, η)
            update_halo!(ητ)

            @parallel (@idx ni) compute_∇V!(stokes.∇V, @velocity(stokes), _di)
            @parallel (@idx ni) compute_P!(
                stokes.P,
                stokes.P0,
                stokes.R.RP,
                stokes.∇V,
                stokes.Q,
                ητ,
                Kb,
                G,
                dt,
                pt_stokes.r,
                pt_stokes.θ_dτ,
            )
            @parallel (@idx ni .+ 1) compute_strain_rate!(
                stokes.∇V, @strain(stokes)..., @velocity(stokes)..., _di
            )

            update_ρg!(ρg, rheology, args)

            update_viscosity_τII!(
                stokes,
                args,
                rheology,
                viscosity_cutoff;
                relaxation = viscosity_relaxation,
            )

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
                pt_stokes.θ_dτ,
                args,
            )
            center2vertex!(@shear(stokes.τ)..., @shear_center(stokes.τ)...)
            update_halo!(@shear(stokes.τ)...)

            @hide_communication b_width begin
                @parallel compute_V!(
                    @velocity(stokes)...,
                    stokes.R.Rx,
                    stokes.R.Ry,
                    stokes.R.Rz,
                    stokes.P,
                    ρg...,
                    @stress(stokes)...,
                    ητ,
                    pt_stokes.ηdτ,
                    _di,
                )
                velocity2displacement!(stokes, dt)
                flow_bcs!(stokes, flow_bcs)
                update_halo!(@velocity(stokes)...)
            end
        end

        iter += 1
        if iter % nout == 0 && iter > 1
            push!(
                norm_Rx,
                masked_rms_mpi(weightRx, stokes.R.Rx, nRx),
            )
            push!(
                norm_Ry,
                masked_rms_mpi(weightRy, stokes.R.Ry, nRy),
            )
            push!(
                norm_Rz,
                masked_rms_mpi(weightRz, stokes.R.Rz, nRz),
            )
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

    stokes.P .= θ # θ = P + plastic_overpressure

    av_time = wtime0 / (iter - 1)

    @parallel (@idx ni .+ 1) compute_vorticity!(
        stokes.ω.yz, stokes.ω.xz, stokes.ω.xy, @velocity(stokes)..., grid._di.velocity...
    )

    update_shear_halo!(stokes.ε, stokes.ε_pl)

    shear2center!(stokes.ε)
    shear2center!(stokes.ε_pl)

    accumulate_tensor!(stokes.EII_pl, stokes.ε_pl, dt)
    stokes.λ .= λ
    accumulate_vol!(stokes.EVol_pl, stokes.ε_vol_pl, dt)

    @parallel (@idx ni .+ 1) multi_copy!(@tensor(stokes.τ_o), @tensor(stokes.τ))
    @parallel (@idx ni) multi_copy!(@tensor_center(stokes.τ_o), @tensor_center(stokes.τ))

    converged = rel_err ≤ ϵ_rel || err ≤ ϵ_abs
    check_convergence(converged, allow_unconverged, "solve!", iter, (; err, rel_err), (; ϵ_abs, ϵ_rel), igg)

    return (; iter, err_evo1, err_evo2, norm_Rx, norm_Ry, norm_Rz, norm_∇V, time = wtime0, av_time, converged)
end

function _solve!(
        stokes::JustRelax.StokesArrays,
        pt_stokes,
        di::Union{NTuple{3, <:Real}, NamedTuple},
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

# GeoParams and multiple phases
function _solve!(
        stokes::JustRelax.StokesArrays,
        pt_stokes,
        grid::Geometry{3},
        flow_bcs::AbstractFlowBoundaryConditions,
        ρg,
        phase_ratios::JustPIC.PhaseRatios,
        rheology::NTuple{N, AbstractMaterialParamsStruct},
        args,
        dt,
        igg::IGG;
        iterMax = 10.0e3,
        nout = 500,
        b_width = (4, 4, 4),
        verbose = true,
        viscosity_relaxation = 1.0e-2,
        λ_relaxation = 1,
        viscosity_cutoff = (-Inf, Inf),
        timer = nothing,
        allow_unconverged = true,
        kwargs...,
    ) where {N}

    solve_section = solve_begin!(timer, "solve!", () -> @synchronize, stokes)

    (; ϵ_rel, ϵ_abs) = pt_stokes
    require_uniform_spacing(grid, "`solve!`")
    _di = grid._di.center
    reject_free_surface_bcs(flow_bcs, "solve!")
    ni = size(stokes.P)
    (; η, η_vep) = stokes.viscosity

    # the residual norms count each overlap entry on its owner only
    weightRx, weightRy, weightRz = map(R -> owned_cells(R, (1, 1, 1)), @residuals(stokes.R))
    weightRP = owned_cells(stokes.R.RP)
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

    wtime0 = 0.0
    ητ = deepcopy(η)

    @timed_section timer "material update" begin
        compute_ρg!(ρg, phase_ratios, rheology, args)
        compute_viscosity!(stokes, phase_ratios, args, rheology, viscosity_cutoff)
    end

    displacement2velocity!(stokes, dt, flow_bcs)

    while iter < 2 || ((rel_err > ϵ_rel && err > ϵ_abs) && iter ≤ iterMax)
        @timed_section timer "PT iteration" begin
            wtime0 += @elapsed begin
                @timed_section timer "pseudo-time-step update" begin
                    # ~preconditioner
                    compute_maxloc!(ητ, η)
                    update_halo!(ητ)
                end

                @timed_section timer "pressure update" begin
                    @parallel (@idx ni) compute_∇V!(stokes.∇V, @velocity(stokes), _di)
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
                        pt_stokes.r,
                        pt_stokes.θ_dτ,
                        args,
                    )
                end

                @timed_section timer "strain rate" begin
                    @parallel (@idx ni .+ 1) compute_strain_rate!(
                        stokes.∇V, @strain(stokes)..., @velocity(stokes)..., _di
                    )
                end

                @timed_section timer "material update" begin
                    update_ρg!(ρg, phase_ratios, rheology, args)

                    update_viscosity_τII!(
                        stokes,
                        phase_ratios,
                        args,
                        rheology,
                        viscosity_cutoff;
                        relaxation = viscosity_relaxation,
                    )
                end

                @timed_section timer "stress" begin
                    # Fixed 256-thread blocks avoid heuristic rounding above the GPU kernel limit.
                    foreach(STRESS_PASSES_3D) do pass
                        @parallel (@idx ni .+ 1) cld.(ni .+ 1, (32, 8, 1)) (32, 8, 1) update_stresses_center_vertex_ps!(
                            pass,
                            @strain(stokes),
                            @plastic_strain(stokes),
                            stokes.EII_pl,
                            stokes.ε_vol_pl,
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
                            λ_relaxation,
                            dt,
                            pt_stokes.θ_dτ,
                            rheology,
                            phase_ratios.center,
                            phase_ratios.xy,
                            phase_ratios.yz,
                            phase_ratios.xz,
                        )
                    end
                end
                @timed_section timer "halo exchange" begin
                    update_halo!(stokes.τ.yz)
                    update_halo!(stokes.τ.xz)
                    update_halo!(stokes.τ.xy)
                end

                @timed_section timer "velocity update" begin
                    @hide_communication b_width begin
                        @parallel compute_V!(
                            @velocity(stokes)...,
                            @residuals(stokes.R)...,
                            stokes.P,
                            ρg...,
                            @stress(stokes)...,
                            ητ,
                            pt_stokes.ηdτ,
                            _di,
                        )
                        velocity2displacement!(stokes, dt)
                        flow_bcs!(stokes, flow_bcs)
                        update_halo!(@velocity(stokes)...)
                    end
                end
            end

            iter += 1
            if iter % nout == 0 && iter > 1
                @timed_section timer "convergence check" begin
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
            end

            if igg.me == 0 && (rel_err < ϵ_rel || (err < ϵ_abs))
                println("Pseudo-transient iterations converged in $iter iterations")
            end
        end
    end

    av_time = wtime0 / (iter - 1)

    @parallel (@idx ni .+ 1) compute_vorticity!(
        stokes.ω.yz, stokes.ω.xz, stokes.ω.xy, @velocity(stokes)..., grid._di.velocity...
    )

    update_shear_halo!(stokes.ε, stokes.ε_pl, stokes.Δε)

    shear2center!(stokes.ε)
    shear2center!(stokes.ε_pl)
    shear2center!(stokes.Δε)

    accumulate_tensor!(stokes.EII_pl, stokes.ε_pl, dt)
    stokes.λ .= λ
    stokes.λv_yz .= λv_yz
    stokes.λv_xz .= λv_xz
    stokes.λv_xy .= λv_xy
    accumulate_vol!(stokes.EVol_pl, stokes.ε_vol_pl, dt)

    @parallel (@idx ni .+ 1) multi_copy!(@tensor(stokes.τ_o), @tensor(stokes.τ))
    @parallel (@idx ni) multi_copy!(@tensor_center(stokes.τ_o), @tensor_center(stokes.τ))

    converged = rel_err ≤ ϵ_rel || err ≤ ϵ_abs
    solve_end!(timer, solve_section, () -> @synchronize, converged, iter)
    check_convergence(converged, allow_unconverged, "solve!", iter, (; err, rel_err), (; ϵ_abs, ϵ_rel), igg)

    return (; iter, err_evo1, err_evo2, norm_Rx, norm_Ry, norm_Rz, norm_∇V, time = wtime0, av_time, converged)
end

function _solve!(
        stokes::JustRelax.StokesArrays,
        pt_stokes,
        di::Union{NTuple{3, <:Real}, NamedTuple},
        flow_bcs::AbstractFlowBoundaryConditions,
        ρg,
        phase_ratios::JustPIC.PhaseRatios,
        rheology::NTuple{N, AbstractMaterialParamsStruct},
        args,
        dt,
        igg::IGG;
        kwargs...,
    ) where {N}
    grid = JustRelax.legacy_uniform_grid(size(stokes.P), di)
    return _solve!(stokes, pt_stokes, grid, flow_bcs, ρg, phase_ratios, rheology, args, dt, igg; kwargs...)
end
