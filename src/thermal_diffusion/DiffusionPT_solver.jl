"""
    heatdiffusion_PT!(thermal, args...; kwargs...)

Dispatch pseudo-transient thermal diffusion to the backend associated with
`thermal`.

See the `_heatdiffusion_PT!` methods below for the supported argument groups:
constant `K` and `ρCp` fields, or rheology-driven properties with optional phase
ratios and Stokes fields for adiabatic heating. The keyword arguments are passed
bundled as `kwargs = (; phase, iterMax, …)`; `enthalpy = true` selects the
enthalpy formulation of the energy storage term (default `false`).
"""
function heatdiffusion_PT!(thermal, args...; kwargs)
    return heatdiffusion_PT!(backend(thermal), thermal, args...; kwargs = kwargs)
end

function heatdiffusion_PT!(::CPUBackendTrait, thermal, args...; kwargs)
    return _heatdiffusion_PT!(thermal, args...; kwargs...)
end

"""
    _heatdiffusion_PT!(thermal, pt_thermal, thermal_bc, K, ρCp, dt, grid;
        igg, b_width, iterMax, nout, verbose, enthalpy)

Solve the heat equation with pseudo-transient iterations using precomputed,
cell-centered material properties.

`K` is the thermal conductivity field and `ρCp` is the volumetric heat-capacity
field on the thermal grid. `pt_thermal` supplies the pseudo-transient
coefficients, `thermal_bc` applies the temperature boundary conditions after
each update, and `grid` provides metric terms and halo layout.

Only `enthalpy = false` is supported here; `enthalpy = true` throws an
`ArgumentError`, because enthalpy is evaluated from material parameters.

The solve stops when the residual norm, relative to the norm of the heating rate
(flux divergence and sources), is at most `pt_thermal.ϵ`, or when the updates
reach the round-off of `T`, as they do at a steady state.

Returns a named tuple containing the iteration numbers and relative residual norms
sampled every `nout` iterations.
"""
function _heatdiffusion_PT!(
        thermal::JustRelax.ThermalArrays,
        pt_thermal::JustRelax.PTThermalCoeffs,
        thermal_bc::TemperatureBoundaryConditions,
        K::AbstractArray,
        ρCp::AbstractArray,
        dt,
        grid::Geometry;
        igg = nothing,
        b_width = (4, 4, 1),
        iterMax = 50.0e3,
        nout = 1.0e3,
        verbose = true,
        bc_flux = physical_boundary_flux(thermal_bc.constant_flux, Val(ndims(thermal.H))),
        enthalpy::Bool = false,
        timer = nothing,
    )
    reject_timer(timer, "the `heatdiffusion_PT!` method with precomputed `K` and `ρCp` arrays")
    enthalpy && throw(
        ArgumentError(
            "enthalpy = true requires material parameters: call heatdiffusion_PT! with `rheology` and `args` instead of precomputed `K` and `ρCp` arrays.",
        ),
    )
    _di = grid._di
    _dt = inv(dt)

    ϵ = pt_thermal.ϵ
    ni = size(thermal.H)
    _sq_len_RT = inv(sqrt(prod(global_grid_size(Val(length(ni))))))
    # the residual norm counts each overlap cell on its owner only
    weightT = owned_cells(thermal.ResT)
    @copy thermal.Told thermal.T

    iter_count = Int64[]
    norm_ResT = Float64[]
    sizehint!(iter_count, Int(iterMax))
    sizehint!(norm_ResT, Int(iterMax))

    iter = 0
    wtime0 = 0.0e0
    err = 2 * ϵ

    if isnothing(igg) || igg.me == 0
        verbose && println("\n====================================\n")
        verbose && println("Starting thermal diffusion solver...\n")
    end

    while err > ϵ && iter < iterMax
        wtime0 += @elapsed begin
            @parallel flux_range(ni...) compute_flux!(
                @qT(thermal)...,
                @qT2(thermal)...,
                thermal.T,
                K,
                pt_thermal.θr_dτ,
                _di,
                bc_flux,
                thermal_bc.periodic,
            )
            update_T(
                nothing,
                b_width,
                thermal,
                ρCp,
                pt_thermal,
                thermal_bc.dirichlet,
                _dt,
                _di.vertex,
                ni,
            )
            thermal_bcs!(thermal, thermal_bc)
            # the flux kernel treats each rank edge as a domain boundary
            update_overlap_halo!(thermal.T)
        end

        iter += 1

        if iter % nout == 0
            wtime0 += @elapsed begin
                # with `T` as the old temperature, the residual is the heating rate of the step
                rate, res = map((thermal.T, thermal.Told)) do Told
                    @parallel residual_range(ni...) check_res!(
                        thermal.ResT,
                        thermal.T,
                        Told,
                        @qT2(thermal)...,
                        thermal.H,
                        thermal.shear_heating,
                        ρCp,
                        thermal_bc.dirichlet,
                        _dt,
                        _di.vertex,
                    )
                    masked_norm_mpi(weightT, thermal.ResT) * _sq_len_RT
                end
            end

            err = thermal_error(res, rate, thermal, pt_thermal, weightT, _sq_len_RT)

            push!(norm_ResT, err)
            push!(iter_count, iter)

            if verbose
                @printf("iter = %d, err = %1.3e \n", iter, err)
            end
        end
    end

    if isnothing(igg) || igg.me == 0
        if !(err ≤ ϵ)
            @warn "heatdiffusion_PT! did not converge: err = $err > ϵ = $ϵ after $iter iterations"
        end
        verbose && println("\n ...solver finished in $(round(wtime0, sigdigits = 5)) seconds \n")
        verbose && println("====================================\n")
    end

    @parallel update_ΔT!(thermal.ΔT, thermal.T, thermal.Told)
    return (iter_count = iter_count, norm_ResT = norm_ResT)
end

function _heatdiffusion_PT!(
        thermal::JustRelax.ThermalArrays,
        pt_thermal::JustRelax.PTThermalCoeffs,
        thermal_bc::TemperatureBoundaryConditions,
        K::AbstractArray,
        ρCp::AbstractArray,
        dt,
        di::Union{NTuple{N, <:Real}, NamedTuple};
        kwargs...,
    ) where {N}
    grid = JustRelax.legacy_uniform_grid(size(thermal.H), di)
    return _heatdiffusion_PT!(thermal, pt_thermal, thermal_bc, K, ρCp, dt, grid; kwargs.data...)
end

"""
    _heatdiffusion_PT!(thermal, pt_thermal, thermal_bc, rheology, args, dt, grid;
        igg, phase, stokes, b_width, iterMax, nout, verbose, enthalpy)

Solve the heat equation with pseudo-transient iterations using thermal
properties derived from `rheology`.

`args` is a named tuple of thermodynamic fields, typically including `T` and `P`.
Entries sized like the thermal cell centers are read as-is; larger entries are offset by
one to skip their ghost nodes. When `phase` is provided, pseudo-transient
coefficients are recomputed from the local phase ratios each iteration. When
`stokes` is provided, `thermal.adiabatic` is set to `α DP/Dt = α ((P - P0) / Δt + u·∇P)`
before the iteration loop, and the heat equation gains the adiabatic heating `α T DP/Dt`.
`stokes.P` must be initialized, and the script must not advect it. With `stokes`, the
thermal boundary conditions may be periodic in the horizontal directions only, because the
pressure is not periodic in the vertical direction under gravity.

`enthalpy` sets how stored energy is computed; temperature remains the solved
field and temperature boundary conditions apply unchanged in both. What each
formulation conserves, and when to use it, is described in
[Latent heat and the thermal formulation](@ref).

- `enthalpy = false` (default): storage `ρCp (T - Told) / Δt`, with `ρCp` at the current iterate.
- `enthalpy = true`: storage `ΔE / Δt`, with
  `ΔE = ρ(Told, P) [h(T) - h(Told) + Q_L (ϕ(T) - ϕ(Told))]`. After the solve,
  `thermal.ΔE` holds `ΔE` at the returned temperature and `thermal.capacity` the last
  capacity of the update.

Convergence is checked every `nout` iterations, as in the method with precomputed
`K` and `ρCp`. Returns a named tuple containing the sampled iteration counts and
relative residual norms.
"""
function _heatdiffusion_PT!(
        thermal::JustRelax.ThermalArrays,
        pt_thermal::JustRelax.PTThermalCoeffs,
        thermal_bc::TemperatureBoundaryConditions,
        rheology,
        args::NamedTuple,
        dt,
        grid::Geometry;
        igg = nothing,
        phase = nothing,
        stokes = nothing,
        b_width = (4, 4, 4),
        iterMax = 50.0e3,
        nout = 1.0e3,
        verbose = true,
        bc_flux = physical_boundary_flux(thermal_bc.constant_flux, Val(ndims(thermal.H))),
        enthalpy::Bool = false,
        timer = nothing,
    )
    solve_section = solve_begin!(timer, "heatdiffusion_PT!", () -> @synchronize, thermal)
    formulation = Val(enthalpy)
    enthalpy && fill!(thermal.capacity, 0)

    _di = grid._di
    _dt = inv(dt)
    ϵ = pt_thermal.ϵ
    ni = size(thermal.H)
    _sq_len_RT = inv(sqrt(prod(global_grid_size(Val(length(ni))))))
    # the residual norm counts each overlap cell on its owner only
    weightT = owned_cells(thermal.ResT)
    @copy thermal.Told thermal.T

    phases = get_phase(phase)
    phase_flux = get_phase_fluxes(phase, ni)

    if !isnothing(stokes) && thermal_bc.periodic.bot
        throw(ArgumentError("adiabatic heating requires non-periodic thermal boundary conditions in the vertical direction: the pressure is not periodic under gravity"))
    end
    @timed_section timer "adiabatic heating" begin
        periodic = JustRelax._periodic_dims(thermal_bc.periodic, Val(length(ni)))
        adiabatic_heating!(thermal, stokes, rheology, phases, _dt, grid.di.center, periodic)
        # the pressure stencil is one-sided at each rank edge
        isnothing(stokes) || update_halo!(thermal.adiabatic)
    end

    iter_count = Int64[]
    norm_ResT = Float64[]
    sizehint!(iter_count, Int(iterMax))
    sizehint!(norm_ResT, Int(iterMax))

    iter = 0
    wtime0 = 0.0e0
    err = 2 * ϵ

    if isnothing(igg) || igg.me == 0
        verbose && println("\n====================================\n")
        verbose && println("Starting thermal diffusion solver...\n")
    end

    while err > ϵ && iter < iterMax
        @timed_section timer "PT iteration" begin
            wtime0 += @elapsed begin
                @timed_section timer "pseudo-time-step update" update_pt_thermal_arrays!(pt_thermal, formulation, thermal, phase, rheology, args, _dt)

                @timed_section timer "heat flux" begin
                    @parallel flux_range(ni...) compute_flux!(
                        @qT(thermal)...,
                        @qT2(thermal)...,
                        thermal.T,
                        rheology,
                        phase_flux...,
                        pt_thermal.θr_dτ,
                        grid._di,
                        args,
                        bc_flux,
                        thermal_bc.periodic,
                    )
                end
                @timed_section timer "temperature update" begin
                    update_T(
                        nothing,
                        b_width,
                        thermal,
                        rheology,
                        phases,
                        pt_thermal,
                        thermal_bc.dirichlet,
                        _dt,
                        _di.vertex,
                        ni,
                        args,
                        formulation,
                    )
                end
                @timed_section timer "boundary conditions" thermal_bcs!(thermal, thermal_bc)
                @timed_section timer "halo exchange" begin
                    # the flux kernel treats each rank edge as a domain boundary
                    update_overlap_halo!(thermal.T)
                end
            end

            iter += 1

            if iter % nout == 0
                @timed_section timer "convergence check" begin
                    # with `T` as the old temperature, the residual is the heating rate of the step
                    wtime0 += @elapsed rate, res = map((thermal.T, thermal.Told)) do Told
                        @parallel (@idx ni...) check_res!(
                            thermal.ResT,
                            thermal.T,
                            Told,
                            @qT2(thermal)...,
                            thermal.H,
                            thermal.shear_heating,
                            thermal.adiabatic,
                            rheology,
                            phases,
                            thermal_bc.dirichlet,
                            _dt,
                            _di.vertex,
                            args,
                            formulation,
                        )
                        masked_norm_mpi(weightT, thermal.ResT) * _sq_len_RT
                    end

                    err = thermal_error(res, rate, thermal, pt_thermal, weightT, _sq_len_RT)

                    push!(norm_ResT, err)
                    push!(iter_count, iter)

                    if verbose
                        @printf("iter = %d, err = %1.3e \n", iter, err)
                    end
                end
            end
        end
    end

    if isnothing(igg) || igg.me == 0
        if !(err ≤ ϵ)
            @warn "heatdiffusion_PT! did not converge: err = $err > ϵ = $ϵ after $iter iterations"
        end
        verbose && println("\n ...solver finished in $(round(wtime0, sigdigits = 5)) seconds \n")
        verbose && println("====================================\n")
    end

    @parallel update_ΔT!(thermal.ΔT, thermal.T, thermal.Told)
    enthalpy && @parallel (@idx ni) update_ΔE!(thermal.ΔE, thermal.T, thermal.Told, rheology, phases, args)
    solve_end!(timer, solve_section, () -> @synchronize, err ≤ ϵ, iter)
    return (iter_count = iter_count, norm_ResT = norm_ResT)
end

function _heatdiffusion_PT!(
        thermal::JustRelax.ThermalArrays,
        pt_thermal::JustRelax.PTThermalCoeffs,
        thermal_bc::TemperatureBoundaryConditions,
        rheology,
        args::NamedTuple,
        dt,
        di::Union{NTuple{N, <:Real}, NamedTuple};
        kwargs...,
    ) where {N}
    grid = JustRelax.legacy_uniform_grid(size(thermal.H), di)
    return _heatdiffusion_PT!(thermal, pt_thermal, thermal_bc, rheology, args, dt, grid; kwargs...)
end

# Residual norm `res` relative to `rate`, the norm of the heating rate (flux divergence and sources)
# that the step integrates. Both vanish at a steady state, where round-off bounds `res` from below:
# the error also drops to `ϵ` once the next update, `dτ_ρ * ResT`, is round-off of `T`. The round-off
# of the flux divergence makes that update grow with the number of cells per direction.
function thermal_error(res, rate, thermal, pt_thermal, weightT, _sq_len_RT)
    iszero(res) && return res
    (; ϵ, dτ_ρ) = pt_thermal
    T_max = maximum_mpi(abs, thermal.T)
    round_off = maximum(global_grid_size(Val(ndims(thermal.ResT)))) * eps(T_max)
    update = masked_norm_mpi(weightT, thermal.ResT, dτ_ρ) * _sq_len_RT
    return min(res / rate, ϵ * update / round_off)
end

# Prescribed fluxes act on physical boundaries only: a face shared with another MPI rank
# carries the flux computed from the halo. Computed as a keyword default of
# `_heatdiffusion_PT!` so the solver body specializes on the resulting face types.
function physical_boundary_flux(bc_flux, ::Val{N}) where {N}
    ImplicitGlobalGrid.grid_is_initialized() || return bc_flux
    neighbors = ImplicitGlobalGrid.global_grid().neighbors
    side = (; left = 1, right = 2, front = 1, back = 2, bot = 1, top = 2)
    dim = N == 2 ? (; left = 1, right = 1, front = 3, back = 3, bot = 2, top = 2) :
        (; left = 1, right = 1, front = 2, back = 2, bot = 3, top = 3)
    faces = keys(bc_flux)
    return NamedTuple{faces}(
        map(faces, values(bc_flux)) do k, v
            neighbors[side[k], dim[k]] == MPI.PROC_NULL ? v : false
        end
    )
end

@inline flux_range(nx, ny) = @idx (nx + 1, ny + 1)
@inline flux_range(nx, ny, nz) = @idx (nx + 1, ny + 1, nz + 1)

@inline residual_range(nx, ny) = @idx (nx, ny)
@inline residual_range(nx, ny, nz) = @idx (nx, ny, nz)
