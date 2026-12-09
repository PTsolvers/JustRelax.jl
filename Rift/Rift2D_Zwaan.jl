# Reference models of Zwaan et al. (2026, JGR Solid Earth, doi:10.1029/2025JB033255):
# the initial rifting phase of a 450 x 200 km continental lithosphere. The paper follows
# it with a tectonic pause and an inversion. This script gradually reverses the boundary
# velocities to compression over 0.5 Myr; it does not model the pause. The default rifting
# duration is that of the series A models (Table 1); series B rifts for 15 Myr.
#
# Differences from the paper:
#   - no surface processes (FastScape); the free surface is a marker chain with cut cells,
#   - no viscous strain weakening; plastic strain softens the friction angle only,
#   - the upper-crust creep law uses Maryland strong diabase rather than quartzite,
#   - Drucker-Prager with a tensile cap, and elasticity, in place of rigid-plastic
#     Drucker-Prager,
#   - the bottom boundary has a prescribed inflow balancing the lateral flux instead of a
#     lithostatic traction,
#   - the vertical grid is refined in a fixed depth window instead of above the 750 °C
#     isotherm.

# Select the execution backend before initializing ParallelStencil.
# Example: RIFT_BACKEND=CPU julia --project=. --startup-file=no Rift/Rift2D_Zwaan.jl
ENV["RIFT_BACKEND"] = "CUDA"
const rift_backend = uppercase(get(ENV, "RIFT_BACKEND", "CUDA"))
rift_backend in ("CPU", "CUDA") || throw(ArgumentError("RIFT_BACKEND must be CPU or CUDA"))
const isCUDA = rift_backend == "CUDA"

@static if isCUDA
    using CUDA
    # CUDA.functional(true) || error(
    #     "RIFT_BACKEND=CUDA requested, but CUDA is unavailable. " *
    #         "Run inside a GPU allocation/step with a visible NVIDIA device, " *
    #         "or set RIFT_BACKEND=CPU to restart on the CPU."
    # )
end

using CairoMakie
using JustRelax, JustRelax.JustRelax2D, JustRelax.DataIO
using JustMelt

const backend = @static if isCUDA
    JustRelax.CUDABackend # Options: CPUBackend, CUDABackend, AMDGPUBackend
else
    JustRelax.CPUBackend # Options: CPUBackend, CUDABackend, AMDGPUBackend
end

using ParallelStencil, ParallelStencil.FiniteDifferences2D

@static if isCUDA
    @init_parallel_stencil(CUDA, Float64, 2, nonconst_metadata=true)
else
    @init_parallel_stencil(Threads, Float64, 2, nonconst_metadata=true)
end

using JustPIC
const backend_JP = @static if isCUDA
    CUDA.CUDABackend # Options: JustPIC.CPU, CUDA.CUDABackend, AMDGPU.ROCBackend
else
    JustPIC.CPU # Options: JustPIC.CPU, CUDA.CUDABackend, AMDGPU.ROCBackend
end

# Load script dependencies
using GeoParams

import Pkg#; Pkg.activate("miniapps")
Pkg.add("PoissonGrids")
using PoissonGrids

# Load file with all the rheology configurations
include(joinpath(@__DIR__, "Rift2D_Zwaan_rheology.jl"))
include(joinpath(@__DIR__, "Rift2D_Zwaan_setup.jl"))
include(joinpath(@__DIR__, "Rift2D_Zwaan_restart.jl"))

## SET OF HELPER FUNCTIONS PARTICULAR FOR THIS SCRIPT --------------------------------

# Pure-shear field with lateral boundaries moving at ±`v` and the rock column fed through
# the bottom boundary; the bottom inflow balances the lateral outflow of the rock.
function set_plate_velocity!(stokes, flow_bcs, v, lx, xvi, xci, backend)
    ε = 2 * v / lx
    @views stokes.V.Vx[:, 2:(end - 1)] .= PTArray(backend)([ε * x for x in Array(xvi[1]), y in Array(xci[2])])
    @views stokes.V.Vy[2:(end - 1), :] .= PTArray(backend)([-ε * y * (y < 0) for x in Array(xci[1]), y in Array(xvi[2])])
    flow_bcs!(stokes, flow_bcs)
    update_halo!(@velocity(stokes)...)
    return nothing
end

function compute_meltfraction!(F, thermal, stokes, Xbulk, CharDim)
    Tscale = ustrip(dimensionalize(1.0, K, CharDim))
    Pscale = ustrip(dimensionalize(1.0, GPa, CharDim))

    @parallel_indices (I...) function compute_F!(F, T, P, Xbulk, Tscale, Pscale)
        Pᵢ = P[I...] * Pscale
        Tᵢ = T[I.+1...] * Tscale - 273.15

        F[I...] = melt_fraction(
            Pᵢ, Tᵢ, 0.17, Xbulk, WetMeltingLaw();
            check = Val(false),
        )
        return nothing
    end

    ni = size(F)
    @parallel (@idx ni) compute_F!(
        F, thermal.T, stokes.P, Xbulk, Tscale, Pscale,
    )
    return nothing
end

"""
    grid_solver_options(nc)

Resolution-dependent options for PoissonGrids' 1D iterative solver with the Rift
window monitor. `nc` counts cells along the refined axis, independently of the
horizontal resolution or MPI decomposition.

Keep the original tolerance through 512 cells. Above that, a cubic scaling gives
the residual a margin above the observed Float64 noise at high resolution. The
iteration budget grows linearly with resolution. These choices are benchmarked
for the [-200, 10] km domain and `window_monitor(5, 0.25, 32.5, -27.5)`;
different coordinate units or monitors may require different settings.
"""
function grid_solver_options(nc::Integer)
    nc > 0 || throw(ArgumentError("nc must be positive"))
    tol = 1.0e-7 * max(1.0, nc / 512)^3
    maxiter = max(20_000, 50 * nc)
    return (; tol, maxiter)
end

function resample_fatbox_y(A, y_source, y_target)
    B = Matrix{eltype(A)}(undef, size(A, 1), length(y_target))
    for j in eachindex(y_target)
        y = y_target[j]
        hi = searchsortedfirst(y_source, y)
        if hi <= 1
            B[:, j] .= A[:, 1]
        elseif hi > length(y_source)
            B[:, j] .= A[:, end]
        else
            lo = hi - 1
            w = (y - y_source[lo]) / (y_source[hi] - y_source[lo])
            @views B[:, j] .= (1 - w) .* A[:, lo] .+ w .* A[:, hi]
        end
    end
    return B
end

function write_fatbox_column(path, A_xy, name)
    raster = permutedims(reverse(A_xy; dims = 2))
    # Undo the extraction tutorial's row and x flips when serializing its flat CSV input.
    values = reverse(vec(permutedims(reverse(raster; dims = 2))))
    open(path, "w") do io
        println(io, name)
        for value in values
            println(io, value)
        end
    end
    return nothing
end

function prepare_fatbox_export!(dir, x_centers, y_centers, dx, dy, x_edges, y_edges)
    take(dir)
    open(joinpath(dir, "grid.csv"), "w") do io
        println(io, "nx,ny,dx_km,dy_km,x_min_km,x_max_km,y_min_km,y_max_km,strain_units,rock_mask_threshold,orientation")
        println(
            io,
            "$(length(x_centers)),$(length(y_centers)),$dx,$dy,$(first(x_edges)),$(last(x_edges)),$(first(y_edges)),$(last(y_edges)),dimensionless,0.5,rows_y_descending_cols_x_ascending",
        )
    end
    open(joinpath(dir, "x_centers_km.csv"), "w") do io
        println(io, "x_center_km")
        for x in x_centers
            println(io, x)
        end
    end
    open(joinpath(dir, "y_centers_km.csv"), "w") do io
        println(io, "y_center_km")
        for y in y_centers
            println(io, y)
        end
    end
    open(joinpath(dir, "times.csv"), "w") do io
        println(io, "step,time_years")
    end
    return nothing
end

function write_fatbox_snapshot!(dir, step, time_years, strain, rock_fraction)
    write_fatbox_column(joinpath(dir, "data_$step.csv"), strain, "noninitial_plastic_strain")
    write_fatbox_column(
        joinpath(dir, "rock_mask_$step.csv"),
        Float64.(rock_fraction .≥ 0.5),
        "rock_mask",
    )
    open(joinpath(dir, "times.csv"), "a") do io
        println(io, "$step,$time_years")
    end
    return nothing
end


## BEGIN OF MAIN SCRIPT --------------------------------------------------------------
function main(
        xvi_km, igg; v_plate = 5.0, t_rift = 5.0,
        t_reverse_Myr = Inf, figdir = "figs2D", do_vtk = false, do_fatbox = false, nout = 10,
        thermal_diagnostics = true, restart_from = nothing, ℓ_softening_km = 2.0,
    )

    t_reverse_Myr ≥ 0 || throw(ArgumentError("t_reverse_Myr must be nonnegative"))
    thickness = (last(xvi_km[1]) - first(xvi_km[1])) * km
    η0 = 1.0e22 * Pa * s
    CharDim = GEO_units(;
        length = thickness, viscosity = η0, temperature = (ZWAAN_GEOMETRY.T_bottom + 273.0) * K
    )
    # Physical domain ------------------------------------
    ℓ_softening = nondimensionalize(ℓ_softening_km * km, CharDim)   # nonlocal softening length
    xvi_nd = ntuple(i -> nondimensionalize(collect(xvi_km[i]) .* km, CharDim), Val(2))
    grid = Geometry(PTArray(backend), xvi_nd...)
    (; xci, xvi, ni) = grid   # nodes at the center and vertices of the cells
    li_nd = grid.li
    origin_nd = grid.origin
    grid_vxi = grid.xi_vel
    dxi = grid.di.vertex                 # cell widths along each axis
    di_min = minimum.(grid.di.vertex)    # smallest cell width along each axis
    # ----------------------------------------------------

    # Physical properties using GeoParams ----------------
    rheology = init_rheologies(CharDim)
    dt = nondimensionalize(10.0e3 * yr, CharDim) # initial timestep
    dtmax = nondimensionalize(15.0e3 * yr, CharDim) # maximum timestep
    # ----------------------------------------------------

    # Initialize particles -------------------------------
    nxcell = 75
    max_xcell = 100
    min_xcell = 50
    particles = init_particles(backend_JP, nxcell, max_xcell, min_xcell, grid.xi_vel...)
    subgrid_arrays = SubgridDiffusionCellArrays(particles; loc = :center)
    # material phase, temperature and accumulated plastic strain; `pΔEII` holds the
    # plastic strain increment of one time step and is not advected. `pEII_initial`
    # tracks the seeded baseline along particles for noninitial-strain output.
    pPhases, pT, pEII, pΔEII, pEII_initial = init_cell_arrays(particles, Val(5))

    # particle fields for the stress rotation
    pτ = StressParticles(particles)
    particle_args = (pT, pPhases, pEII, unwrap(pτ)..., pEII_initial)
    particle_args_reduced = (pT, pEII, unwrap(pτ)..., pEII_initial)

    # Assign particles phases and the initial plastic strain noise
    phase_ratios = PhaseRatios(backend_JP, length(rheology), ni)
    init_phases!(pPhases, particles, CharDim)
    init_plastic_strain!(pEII, particles, CharDim)
    update_phase_ratios!(phase_ratios, particles, pPhases)
    # ----------------------------------------------------

    # Free surface: marker chain and the cut-cell rock fractions built from it
    air_phase = 5
    nxcell_chain, max_xcell_chain, min_xcell_chain = 100, 125, 75
    initial_elevation = nondimensionalize(0.0e0 * m, CharDim)
    chain = init_markerchain(
        backend_JP, nxcell_chain, min_xcell_chain, max_xcell_chain, xvi[1], initial_elevation
    )
    update_phases_given_markerchain!(pPhases, chain, particles, origin_nd, dxi, air_phase)
    update_phase_ratios!(phase_ratios, particles, pPhases)
    patch_unsupported_air_ratios!(phase_ratios, air_phase)
    pEII.data[pPhases.data .== air_phase] .= 0.0
    copyto!(pEII_initial.data, pEII.data)
    ϕ = RockRatio(backend, ni)
    compute_rock_fraction!(ϕ, chain, xvi, dxi)
    # ----------------------------------------------------

    # STOKES ---------------------------------------------
    # Allocate arrays needed for every Stokes problem
    stokes = StokesArrays(backend, ni)
    particle2centroid!(stokes.EII_pl, pEII, particles; ghost_1 = false, ghost_2 = false)
    regularize_strain!(stokes.EII_pl, ℓ_softening, grid, igg; ϕ)
    EII_old = similar(stokes.EII_pl)          # plastic strain before the Stokes solve
    EII_noninitial = similar(stokes.EII_pl)
    EII_ghosted = @zeros(ni .+ 2...)         # plastic strain with ghost cells, for injection
    # ----------------------------------------------------

    # TEMPERATURE PROFILE --------------------------------
    Ttop = nondimensionalize((ZWAAN_GEOMETRY.T_surface + 273.0) * K, CharDim)
    Tbot = nondimensionalize((ZWAAN_GEOMETRY.T_bottom + 273.0) * K, CharDim)
    thermal = ThermalArrays(backend, ni)
    init_temperature!(thermal.T, xci, CharDim)
    thermal_bc = TemperatureBoundaryConditions(;
        no_flux = (; left = true, right = true, top = false, bot = false),
        constant_value = (left = false, right = false, top = Ttop, bot = Tbot),
    )
    thermal_bcs!(thermal, thermal_bc)
    thermal.Told .= thermal.T
    # ----------------------------------------------------

    # Buoyancy forces and lithostatic pressure of the rock column. The density depends
    # on pressure, so iterate; the cut-cell weighting is undone after integration.
    ρg = ntuple(_ -> @zeros(ni...), Val(2))
    for _ in 1:10
        compute_ρg!(ρg[2], phase_ratios, rheology, (T = thermal.T, P = stokes.P); air_phase = air_phase)
        compute_lithostatic_pressure!(stokes.P, ρg[2], ϕ, dxi[2], igg)
    end
    @copy stokes.P0 stokes.P

    # Rheology
    args0 = (T = thermal.T, P = stokes.P, dt = Inf)
    # not stated in Zwaan et al.; the usual limits of their ASPECT setups
    viscosity_cutoff = nondimensionalize((1.0e18, 1.0e24) .* (Pa * s), CharDim)
    compute_viscosity!(stokes, phase_ratios, args0, rheology, viscosity_cutoff; air_phase = air_phase)

    # PT coefficients for thermal diffusion
    pt_thermal = PTThermalCoeffs(
        backend, rheology, phase_ratios, args0, dt, ni, di_min, li_nd; ϵ = 1.0e-5, CFL = 0.98 / √2.1
    )

    # Boundary conditions: lateral boundaries moving at ±v_plate, inflow at the base
    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = true, right = true, top = true, bot = true),
        free_surface = false,
    )
    v = nondimensionalize(v_plate * mm / yr, CharDim)
    tmax = nondimensionalize(t_rift * 1.0e6 * yr, CharDim)
    t_reverse = isfinite(t_reverse_Myr) ?
        nondimensionalize(t_reverse_Myr * 1.0e6 * yr, CharDim) : Inf
    t_reverse_duration = nondimensionalize(500.0e3 * yr, CharDim)
    set_plate_velocity!(stokes, flow_bcs, v, li_nd[1], xvi, xci, backend)

    # IO -------------------------------------------------
    # if it does not exist, make folder where figures are stored
    vtk_dir = joinpath(figdir, "vtk")
    fig_dir = joinpath(figdir, "fig")
    checkpoint = joinpath(figdir, "checkpoint")
    fatbox_dir = joinpath(figdir, "fatbox")
    (do_vtk || do_fatbox) && take(vtk_dir)
    if do_fatbox && igg.nprocs != 1
        @warn "Fatbox CSV rasters require one rank; the VTK series will contain the Fatbox fields for later conversion."
    end
    take(fig_dir)
    take(checkpoint)
    # ----------------------------------------------------

    Vx_v = @zeros(ni .+ 1...)
    Vy_v = @zeros(ni .+ 1...)

    centroid2particle!(pT, thermal.T, particles)
    dt₀ = similar(thermal.T)

    P_lith = @zeros(ni...)

    # dimensional host copy of a nondimensional field
    dim(A, unit) = ustrip.(dimensionalize(Array(A), unit, CharDim))
    # dimensional coordinates for output
    xvi_dim = ntuple(i -> dim(xvi[i], km), Val(2))
    xci_dim = ntuple(i -> dim(xci[i], km), Val(2))
    dx_fatbox = xvi_dim[1][2] - xvi_dim[1][1]
    ny_fatbox = floor(Int, (last(xvi_dim[2]) - first(xvi_dim[2])) / dx_fatbox)
    y_fatbox = [
        last(xvi_dim[2]) - (ny_fatbox - j + 0.5) * dx_fatbox for j in 1:ny_fatbox
    ]
    if do_fatbox && igg.nprocs == 1
        prepare_fatbox_export!(
            fatbox_dir,
            xci_dim[1],
            reverse(y_fatbox),
            dx_fatbox,
            dx_fatbox,
            xvi_dim[1],
            (first(y_fatbox) - dx_fatbox / 2, last(y_fatbox) + dx_fatbox / 2),
        )
    end
    # nondimensional length per km, to write the marker chain in km
    chain_conversion = nondimensionalize(1.0km, CharDim)

    t, it = 0.0, 0
    if !isnothing(restart_from)
        igg.nprocs == 1 || error("This restart helper supports serial checkpoints only")
        t, dt, it = reload_zwaan_checkpoint!(
            restart_from, stokes, thermal, particles, particle_args, phase_ratios, chain, pτ; P_lith = P_lith
        )
        compute_rock_fraction!(ϕ, chain, xvi, dxi)
        compute_ρg!(ρg[2], phase_ratios, rheology, (T = thermal.T, P = stokes.P); air_phase = air_phase)
        args0 = (T = thermal.T, P = stokes.P, dt = Inf)
        pt_thermal = PTThermalCoeffs(
            backend, rheology, phase_ratios, args0, dt, ni, di_min, li_nd; ϵ = 1.0e-5, CFL = 0.98 / √2.1
        )
        @info "Restarted Zwaan model" restart_from it t dt
    end

    dyrel = DYREL(backend, stokes, rheology, phase_ratios, ϕ, grid.di, dt; γfact=20, ϵ = 1.0e-3, global_penalty=true)

    F = zero(stokes.P)
    Xbulk = 0.1

    # Time loop
    reversal_complete = false
    while t < tmax

        if !reversal_complete && t ≥ t_reverse
            ramp_elapsed = min(t - t_reverse, t_reverse_duration)
            v_current = v * (1 - 2 * ramp_elapsed / t_reverse_duration)
            set_plate_velocity!(stokes, flow_bcs, v_current, li_nd[1], xvi, xci, backend)
            reversal_complete = ramp_elapsed ≥ t_reverse_duration
        end

        if it == 1
            P_lith .= stokes.P
        end

        # plastic strain before the solve, to extract this step's increment afterwards
        EII_old .= stokes.EII_pl

        args = (; T = thermal.T, P = stokes.P, dt = Inf)

        # Stokes solver -----------------
        t_stokes = @elapsed begin
            result = solve_VariationalDYREL!(
                stokes,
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
                kwargs = (;
                    air_phase = air_phase,
                    verbose_PH = true,
                    verbose_DR = false,
                    iterMax = 150.0e3,
                    total_iterMax = 150.0e3,
                    nout = 50,
                    rel_drop = 1.0e-1,
                    anderson_PH = 3,
                    λ_relaxation_PH = 1,
                    λ_relaxation_DR = 1,
                    viscosity_relaxation = 1.0e-1,
                    viscosity_cutoff = viscosity_cutoff,
                    free_surface = true,
                )
            )
        end

        # add this step's plastic strain increment to the particles
        plastic_strain2particles!(pEII, pΔEII, stokes.EII_pl, EII_old, particles)

        # rotate stresses
        rotate_stress!(pτ, stokes, particles, dt)
        tensor_invariant!(stokes.τ)
        tensor_invariant!(stokes.ε)
        tensor_invariant!(stokes.ε_pl)

        dt = compute_dt(stokes, di_min, dtmax) * 0.98

        println("Stokes solver time             ")
        println("   Total time:      $t_stokes s")
        println("           Δt:      $(ustrip(dimensionalize(dt, yr, CharDim)) / 1.0e3) kyrs")
        # ------------------------------

        compute_shear_heating!(
            thermal,
            stokes,
            phase_ratios,
            rheology, # needs to be a tuple
            dt,
        )

        # Thermal solver ---------------
        heatdiffusion_PT!(
            thermal,
            pt_thermal,
            thermal_bc,
            rheology,
            args,
            dt,
            grid;
            kwargs = (
                igg = igg,
                phase = phase_ratios,
                iterMax = 10.0e3,
                nout = 2.0e2,
                verbose = true,
            )
        )
        @show extrema(thermal.T)

        subgrid_characteristic_time!(
            subgrid_arrays, particles, dt₀, phase_ratios, rheology, thermal, stokes
        )
        centroid2particle!(subgrid_arrays.dt₀, dt₀, particles)
        subgrid_diffusion_centroid!(
            pT, thermal.T, thermal.ΔT, subgrid_arrays, particles, dt
        )
        # ------------------------------

        # Advection --------------------
        # advect particles in space
        advection_MQS!(particles, RungeKutta2(), @velocity(stokes), dt)
        # advect particles in memory
        move_particles!(particles, particle_args)
        # advect the free surface and relabel the particles against it before injection
        semilagrangian_advection_markerchain!(chain, RungeKutta2(), @velocity(stokes), grid_vxi, xvi, dt)
        update_phases_given_markerchain!(pPhases, chain, particles, origin_nd, dxi, air_phase)
        # check if we need to inject particles
        fill_ghost_cells!(EII_ghosted, stokes.EII_pl)
        inject_particles_phase!(
            particles,
            pPhases,
            particle_args_reduced,
            (thermal.T, EII_ghosted, stress_fields(stokes, pτ)..., EII_ghosted),
        )
        update_phases_given_markerchain!(pPhases, chain, particles, origin_nd, dxi, air_phase)

        # update phase ratios and rock fractions
        update_phase_ratios!(phase_ratios, particles, pPhases)
        patch_unsupported_air_ratios!(phase_ratios, air_phase)
        compute_rock_fraction!(ϕ, chain, xvi, dxi)

        # interpolate fields from particles to centroids
        pT.data[pPhases.data .== air_phase] .= Ttop
        pEII.data[pPhases.data .== air_phase] .= 0.0
        pEII_initial.data[pPhases.data .== air_phase] .= 0.0
        particle2centroid!(thermal.T, pT, particles)
        thermal_bcs!(thermal, thermal_bc)
        # the friction softening reads the plastic strain carried by the particles
        particle2centroid!(stokes.EII_pl, pEII, particles; ghost_1 = false, ghost_2 = false)
        regularize_strain!(stokes.EII_pl, ℓ_softening, grid, igg; ϕ)

        # interpolate stress back to the grid
        stress2grid!(stokes, pτ, particles)

        compute_meltfraction!(F, thermal, stokes, Xbulk, CharDim)

        @show it += 1
        t += dt

        # Data I/O and plotting ---------------------
        if it == 1 || rem(it, nout) == 0
            # checkpointing_jld2(
            #     checkpoint, stokes, thermal, t, dt; it = it, EII_pl = stokes.EII_pl, P_lith = P_lith
            # )
            # checkpointing_particles(
            #     checkpoint, particles;
            #     phases = pPhases, phase_ratios = phase_ratios, chain = chain,
            #     particle_args = particle_args, particle_args_reduced = particle_args_reduced,
            #     stress_reference = pτ.τ_grid,
            #     t = t, dt = dt, it = it,
            # )

            (; η_vep, η) = stokes.viscosity
            pΔEII.data .= ifelse.(
                isfinite.(pEII.data) .& isfinite.(pEII_initial.data),
                max.(pEII.data .- pEII_initial.data, zero(eltype(pΔEII.data))),
                zero(eltype(pΔEII.data)),
            )
            particle2centroid!(
                EII_noninitial, pΔEII, particles; ghost_1 = false, ghost_2 = false
            )
            rock = Array(ϕ.center)
            rock_mask = ifelse.(rock .≥ 0.5, 1.0, 0.0)
            time_years = ustrip(dimensionalize(t, yr, CharDim))

            if do_vtk || do_fatbox
                # All rock phases share `pl`; shear flow contributes λ sin(Ψ).
                pl = only(filter(p -> p isa GeoParams.AbstractPlasticity, rheology[1].CompositeRheology[1].elements))
                sinΨ = pl.sinΨ.val
                λ_pl = Array(stokes.λ)
                velocity2vertex!(Vx_v, Vy_v, @velocity(stokes)...)
                data_v = (;
                    Vx = dim(Vx_v, m / s),
                    Vy = dim(Vy_v, m / s),
                )
                data_c = (;
                    dFdt = Array(F),
                    T = dim(thermal.T[2:(end - 1), 2:(end - 1)], C),
                    # Pdyno = dim(stokes.P .- P_lith, Pa),
                    P = dim(stokes.P, Pa),
                    η = dim(η, Pa * s),
                    η_vep = dim(η_vep, Pa * s),
                    τII = dim(stokes.τ.II, Pa),
                    τxx = dim(stokes.τ.xx, Pa),
                    τyy = dim(stokes.τ.yy, Pa),
                    εII = dim(stokes.ε.II, s^-1),
                    εII_pl = dim(stokes.ε_pl.II, s^-1),
                    EII_pl = Array(stokes.EII_pl),
                    noninitial_plastic_strain = Array(EII_noninitial),
                    rock_fraction = rock,
                    rock_mask = rock_mask,
                    # Instantaneous failure: 0 = none, 1 = shear, 2 = tensile cap.
                    # Cap flow exceeds shear dilation, including when Ψ > 0.
                    failure_mode = ifelse.(
                        λ_pl .> 0,
                        ifelse.(Array(stokes.ε_vol_pl) .> λ_pl .* (sinΨ + 100 * eps(sinΨ)), 2, 1),
                        0,
                    ),
                    ρ = dim(ρg[2], m / s^2 * kg / m^3) ./ 9.81,
                )
                velocity_v = (data_v.Vx, data_v.Vy)
                save_vtk(
                    joinpath(vtk_dir, "vtk_" * lpad("$it", 6, "0")),
                    xvi_dim,
                    xci_dim,
                    data_v,
                    data_c,
                    velocity_v;
                    t = time_years,
                    pvd = joinpath(vtk_dir, "Rift2D_Zwaan"),
                )
                save_particles(
                    particles,
                    igg;
                    fname = joinpath(vtk_dir, "particles_" * lpad("$it", 6, "0")),
                    pPhases = pPhases,
                    pvd = joinpath(vtk_dir, "pseries"),
                    t = t,
                )
                save_marker_chain(
                    joinpath(vtk_dir, "topo_" * lpad("$it", 6, "0")),
                    chain;
                    conversion = chain_conversion,
                    t = time_years,
                    pvd = joinpath(vtk_dir, "Rift2D_Zwaan_topo"),
                )
            end

            if do_fatbox && igg.nprocs == 1
                strain = resample_fatbox_y(Array(EII_noninitial), xci_dim[2], y_fatbox)
                rock_fraction = resample_fatbox_y(rock, xci_dim[2], y_fatbox)
                strain .= ifelse.(rock_fraction .≥ 0.5, strain, NaN)
                write_fatbox_snapshot!(
                    fatbox_dir,
                    "$it",
                    time_years,
                    strain,
                    rock_fraction,
                )
            end

            # blank cells that are mostly air
            mask_air(A) = ifelse.(rock .≥ 0.5, A, NaN)
            chain_x = dim(chain.cell_vertices, km)
            chain_y = dim(chain.h_vertices, km)

            with_theme(
                Theme(
                    fontsize = 8,
                    figure_padding = (4, 8, 4, 4),
                    Axis = (
                        xtickalign = 1, ytickalign = 1, xminortickalign = 1, yminortickalign = 1,
                        xticksize = 3, yticksize = 3, xminorticksize = 1.5, yminorticksize = 1.5,
                        xminorticksvisible = true, yminorticksvisible = true,
                        xgridvisible = false, ygridvisible = false,
                        spinewidth = 0.6, xtickwidth = 0.6, ytickwidth = 0.6,
                        titlesize = 8, titlefont = :regular,
                    ),
                    Colorbar = (ticksize = 2.5, tickalign = 1, spinewidth = 0.6, tickwidth = 0.6, width = 6),
                ),
            ) do
                fig2 = Figure(size = (510, 510))
                xlims = (-225.0, 225.0)
                ylims = (-120.0, 15.0)
                depth_ticks = -120:20:0

                ax1 = Axis(
                    fig2[1, 1]; ylabel = "Depth (km)", limits = (xlims, ylims), yticks = depth_ticks,
                    ytickformat = vs -> [string(round(Int, -v)) for v in vs]
                )
                ax2 = Axis(
                    fig2[1, 3]; limits = (xlims, ylims), yticks = depth_ticks,
                    ytickformat = vs -> [string(round(Int, -v)) for v in vs]
                )
                ax3 = Axis(
                    fig2[2, 1]; ylabel = "Depth (km)", limits = (xlims, ylims), yticks = depth_ticks,
                    ytickformat = vs -> [string(round(Int, -v)) for v in vs]
                )
                ax4 = Axis(
                    fig2[2, 3]; limits = (xlims, ylims), yticks = depth_ticks,
                    ytickformat = vs -> [string(round(Int, -v)) for v in vs]
                )
                ax5 = Axis(
                    fig2[3, 1]; xlabel = "Distance (km)", ylabel = "Depth (km)",
                    limits = (xlims, ylims), yticks = depth_ticks,
                    ytickformat = vs -> [string(round(Int, -v)) for v in vs]
                )
                ax6 = Axis(
                    fig2[3, 3]; xlabel = "Distance (km)", limits = (xlims, ylims),
                    yticks = depth_ticks, ytickformat = vs -> [string(round(Int, -v)) for v in vs]
                )

                h1 = heatmap!(ax1, xci_dim..., mask_air(dim(stokes.τ.xx, MPa)); colormap = :batlow)
                T_dim = dim(thermal.T[2:(end - 1), 2:(end - 1)], C)
                h2 = heatmap!(
                    ax2, xci_dim..., T_dim; colormap = :romaO,
                    colorrange = (0, ustrip(dimensionalize(Tbot, C, CharDim)))
                )
                contour!(
                    ax2, xci_dim..., T_dim; levels = [400.0, 800.0, 1200.0],
                    color = :white, linewidth = 0.6
                )
                h3 = heatmap!(ax3, xci_dim..., mask_air(dim(stokes.τ.II, MPa)); colormap = :batlow)
                h4 = heatmap!(
                    ax4, xci_dim..., mask_air(log10.(dim(η_vep, Pa * s)));
                    colormap = :lipari, colorrange = (19, 24)
                )
                h5 = heatmap!(ax5, xci_dim..., mask_air(Array(stokes.EII_pl)); colormap = :batlow)
                h6 = heatmap!(ax6, xci_dim..., mask_air(dim(stokes.P .- P_lith, MPa)); colormap = :roma)

                for (ax, label) in zip((ax1, ax2, ax3, ax4, ax5, ax6), ('a':'f'))
                    lines!(ax, chain_x, chain_y; color = :black, linewidth = 0.9, overdraw = true)
                    text!(
                        ax, 0.012, 0.96; text = string(label), space = :relative,
                        align = (:left, :top), font = :bold, fontsize = 9
                    )
                end

                hidexdecorations!(ax1; ticks = false, minorticks = false)
                hidexdecorations!(ax2; ticks = false, minorticks = false)
                hidexdecorations!(ax3; ticks = false, minorticks = false)
                hidexdecorations!(ax4; ticks = false, minorticks = false)
                hideydecorations!(ax2; ticks = false, ticklabels = false, minorticks = false)
                hideydecorations!(ax4; ticks = false, ticklabels = false, minorticks = false)
                hideydecorations!(ax6; ticks = false, ticklabels = false, minorticks = false)

                Colorbar(fig2[1, 2], h1; label = "τₓₓ (MPa)")
                Colorbar(fig2[1, 4], h2; label = "Temperature (°C)")
                Colorbar(fig2[2, 2], h3; label = "τᴵᴵ (MPa)")
                Colorbar(fig2[2, 4], h4; label = "log₁₀ η (Pa s)")
                Colorbar(fig2[3, 2], h5; label = "Accumulated plastic strain")
                Colorbar(fig2[3, 4], h6; label = "ΔP − Pₗᵢₜₕ (MPa)")

                t_Myr = ustrip(dimensionalize(t, yr, CharDim)) / 1.0e6
                Label(fig2[0, :], "t = $(round(t_Myr; digits = 3)) Myr")
                linkxaxes!(ax1, ax2, ax3, ax4, ax5, ax6)
                rowgap!(fig2.layout, 5)
                colgap!(fig2.layout, 5)
                resize_to_layout!(fig2)

                base = joinpath(fig_dir, "sol_" * lpad("$it", 6, "0"))
                save(base * ".png", fig2; px_per_unit = 300 / 72)
                save(base * ".pdf", fig2; pt_per_unit = 1)
            end
        end
        # ------------------------------

    end

    return nothing
end
## END OF MAIN SCRIPT ----------------------------------------------------------------
do_vtk = true # set to true to generate VTK files for ParaView
do_fatbox = true # save noninitial plastic strain and rock-mask rasters for Fatbox

nx, ny = (450, 256) #.* 2
# nx, ny = (224, 128) .÷ 1

h_air = 15.0 # sticky air above the initial surface [km]

figdir = "/ritom/scratch/cscs/ademonts/Rift2D_Zwaan_rift_$(nx)"
figdir = "Rift2D_Zwaan_rift_$(nx)_reversal"
# figdir = "/ritom/scratch/cscs/ademonts/Rift2D_Zwaan_rift_$(nx)_noCap"

# vertex coordinates [km]: uniform in x; in y, refined inside `y_window`, which spans the
# crust and the uppermost mantle
x_km = range(-ZWAAN_GEOMETRY.lx / 2, ZWAAN_GEOMETRY.lx / 2, nx + 1)
y_window = (-60.0, 5.0)
α_ref = 5.0   # the monitor is 1 + α_ref inside the window and 1 outside
# sharpness of the window edges [1/km]. Sharper edges make neighboring cells differ
# strongly in height, which shows up as a pressure checkerboard at the window edge.
κ_ref = 0.25
M = window_monitor(α_ref, κ_ref, (y_window[2] - y_window[1]) / 2, (y_window[2] + y_window[1]) / 2)
y_km = solve_grid(-ZWAAN_GEOMETRY.depth, h_air, M, ny; grid_solver_options(ny)...)

igg = if !(JustRelax.MPI.Initialized()) # initialize (or not) MPI grid
    IGG(init_global_grid(nx, ny, 1; init_MPI = true)...)
else
    igg
end

# Set RIFT_RESTART=false for a fresh run; otherwise resume from figdir/checkpoint.
# restart_from = get(ENV, "RIFT_RESTART", "true") == "true" ? figdir : nothing
# ENV["RIFT_RESTART"] = "true"
ENV["RIFT_RESTART"] = "false"
restart_from = ENV["RIFT_RESTART"] == "true" ? figdir : nothing

# series A: 5 Myr of rifting at 5 mm/yr on each side
main((x_km, y_km), igg; v_plate = 5.0, t_rift = 15.0, t_reverse_Myr = 3.0, figdir = figdir, do_vtk = do_vtk, do_fatbox = do_fatbox, nout = 5, restart_from = restart_from)
