# Caldera collapse above a recharged and erupting magma chamber in 2D.
#
# Visco-elasto-plastic crust with a volcanic edifice, a free surface tracked by a
# marker chain, and a magma chamber that is recharged until its overpressure reaches
# ΔPc and then erupts. Models of this kind are presented in
#
#   Aellig, P., de Montserrat, A., & Kaus, B. J. P. (2026). Thermo-mechanical controls
#   on central-vent caldera collapse. Journal of Geophysical Research: Solid Earth.
#   https://doi.org/10.1029/2026JB034434
#
# Run with
#
#   julia --project=miniapps miniapps/DYREL2D/volcano/Caldera2D_Aellig2026.jl [depth radius aspect_ratio extension friction_angle thermal_age]
#
# with the chamber depth and vertical semi-axis in km, the extension rate in 1/s, the
# friction angle in degrees and the age of the thermal half-space in Myr. Without
# arguments the defaults below are used.
#
# The Stokes equations are solved with variational DYREL; the paper used the variational
# pseudo-transient solver.

const isCUDA = false

@static if isCUDA
    using CUDA
end

using JustRelax, JustRelax.JustRelax2D, JustRelax.DataIO

const backend = @static if isCUDA
    CUDABackend # Options: CPUBackend, CUDABackend, AMDGPUBackend
else
    JustRelax.CPUBackend
end

using ParallelStencil, ParallelStencil.FiniteDifferences2D

@static if isCUDA
    @init_parallel_stencil(CUDA, Float64, 2)
else
    @init_parallel_stencil(Threads, Float64, 2)
end

using JustPIC
const backend_JP = @static if isCUDA
    CUDA.CUDABackend # Options: JustPIC.CPU, CUDA.CUDABackend, AMDGPU.ROCBackend
else
    JustPIC.CPU
end

using GeoParams, CairoMakie, Statistics

include(joinpath(@__DIR__, "Caldera_setup_Aellig2026.jl"))
include(joinpath(@__DIR__, "Caldera_rheology_Aellig2026.jl"))

## HELPER FUNCTIONS -------------------------------------------------------------------

const yr = 3600 * 24 * 365.25

# Pure-shear background velocity with extension rate εbg, followed by the boundary
# conditions and the halo update.
function apply_pure_shear!(stokes, flow_bcs, εbg, xvi, li)
    xv, yv = xvi
    lx = li[1]

    @parallel_indices (i, j) function pure_shear_x!(Vx, εbg, lx)
        Vx[i, j + 1] = εbg * (xv[i] - lx * 0.5)
        return nothing
    end

    @parallel_indices (i, j) function pure_shear_y!(Vy, εbg)
        Vy[i + 1, j] = abs(yv[j]) * εbg
        return nothing
    end

    Vx, Vy = @velocity(stokes)
    nx, ny = size(Vx)
    @parallel (1:nx, 1:(ny - 2)) pure_shear_x!(Vx, εbg, lx)
    nx, ny = size(Vy)
    @parallel (1:(nx - 2), 1:ny) pure_shear_y!(Vy, εbg)

    flow_bcs!(stokes, flow_bcs)
    update_halo!(@velocity(stokes)...)
    return nothing
end

function extract_topo_from_GMG_phases(phases_GMG, xvi, air_phase)
    topo_idx = [findfirst(x -> x == air_phase, row) - 1 for row in eachrow(phases_GMG)]
    return xvi[2][topo_idx]
end

# Mark the cells that are mostly magma and have a melt fraction of at least `threshold`.
function compute_cells_for_Q!(cells, threshold, phase_ratios, ϕ_m, magma_phases)
    @parallel_indices (I...) function _compute_cells_for_Q!(cells, threshold, ratios, ϕ_m, magma, anomaly)
        is_magma = @index(ratios[magma, I...]) > 0.5 || @index(ratios[anomaly, I...]) > 0.5
        cells[I...] = is_magma && ϕ_m[I...] ≥ threshold
        return nothing
    end

    @parallel (@idx size(cells)) _compute_cells_for_Q!(cells, threshold, phase_ratios.center, ϕ_m, magma_phases...)
    return nothing
end

# Volume of revolution of the marked cells: each row of cells is a disk whose
# diameter is the width of the marked cells in that row.
function compute_total_eruptible_volume(cells, dx, dy)
    widths = vec(sum(Array(cells) .> 0; dims = 1)) .* dx
    return π * sum(abs2, widths ./ 2) * dy
end

# Weights over the marked cells that taper with a cosine from 1 at the top of the
# marked region to 0 at its bottom, normalised to sum to 1.
function compute_vertical_weights!(weights, cells, z)
    weights .= 0
    z_vals = z[cells .> 0]
    isempty(z_vals) && return weights
    z_min, z_max = extrema(z_vals)
    z_max > z_min || error("The eruptible region spans a single row of cells; refine the grid.")

    @parallel_indices (I...) function _compute_vertical_weights!(weights, cells, z, z_min, z_max)
        if cells[I...] > 0
            z_rel = (z[I...] - z_min) / (z_max - z_min)
            weights[I...] = 0.5 * (1 + cos(π * (1 - z_rel)))
        end
        return nothing
    end

    @parallel (@idx size(cells)) _compute_vertical_weights!(weights, cells, z, z_min, z_max)
    weights ./= sum(weights)
    return weights
end

# Volumetric source (recharge, V > 0) or sink (eruption, V < 0) spread over the marked
# cells, for a chamber of volume V_chamber.
function make_it_go_boom!(Q, cells, weights, V, V_chamber, phase_ratios, magma_phases)
    @parallel_indices (I...) function _make_it_go_boom!(Q, cells, weights, V_rel, ratios, magma, anomaly)
        magma_fraction = @index(ratios[magma, I...]) + @index(ratios[anomaly, I...])
        Q[I...] = cells[I...] > 0 ? V_rel * weights[I...] * magma_fraction : 0.0
        return nothing
    end

    @parallel (@idx size(Q)) _make_it_go_boom!(Q, cells, weights, V / V_chamber, phase_ratios.center, magma_phases...)
    return nothing
end

# Heat source [W/m³] that brings the recharged volume V from the local temperature up
# to T_recharge over one time step.
function compute_thermal_source!(H, T_recharge, threshold, V, V_chamber, ϕ_m, cells, phase_ratios, rheology, T, P, dt, magma_phases)
    @parallel_indices (I...) function _compute_thermal_source!(H, T_recharge, threshold, V_rel, ϕ_m, cells, ratios, rheology, T, P, _dt, magma, anomaly)
        magma_ij = @index ratios[magma, I...]
        anomaly_ij = @index ratios[anomaly, I...]
        if (magma_ij > 0.5 || anomaly_ij > 0.5) && ϕ_m[I...] ≥ threshold
            T_ij = T[(I .+ 1)...] # T carries one ghost node per side
            ρCp = JustRelax.JustRelax2D.compute_ρCp(rheology, ratios[I...], (; T = T_ij, P = P[I...]))
            ΔT = max(T_recharge - T_ij, 0.0)
            H[I...] = V_rel * (magma_ij + anomaly_ij) * cells[I...] * ρCp * ΔT * _dt
        end
        return nothing
    end

    @parallel (@idx size(H)) _compute_thermal_source!(
        H, T_recharge, threshold, V / V_chamber, ϕ_m, cells, phase_ratios.center, rheology, T, P, inv(dt), magma_phases...
    )
    return nothing
end

# Volcanic explosivity index of an erupted volume V [m³].
const VEI_bounds = (1.0e4, 1.0e6, 1.0e7, 1.0e8, 1.0e9, 1.0e10, 1.0e11, 1.0e12)
compute_VEI(V) = something(findfirst(≥(V), VEI_bounds), length(VEI_bounds) + 1) - 1

# Host copies of the overpressure, the melt fraction, and a mask of the cells that
# contain any magma.
function chamber_fields(stokes, P_lith, ϕ_m, phase_ratios, magma_phases)
    ΔP = Array(stokes.P .- P_lith)
    in_chamber = [p[magma_phases[1]] > 0 || p[magma_phases[2]] > 0 for p in to_cpu(phase_ratios.center)]
    return ΔP, Array(ϕ_m), in_chamber
end

# `f` (minimum or maximum) of the overpressure in chamber cells with a melt fraction of
# at least ϕ_min; NaN if there are no such cells.
function chamber_overpressure(f, ΔP, ϕ_m, in_chamber, ϕ_min)
    sel = in_chamber .& (ϕ_m .≥ ϕ_min)
    return any(sel) ? f(ΔP[sel]) : NaN
end

## MAIN SCRIPT ------------------------------------------------------------------------

function main(
        li, origin, phases_GMG, T_GMG, T_bg, V_chamber, air_phase, layers, igg;
        nx = 16, ny = 16, nt = 2000, figdir = "figs2D", do_vtk = false, fric_angle = 30,
        extension = 0.0, viscosity_cutoff = (1.0e17, 1.0e23), disl_law = Dislocation.diabase_Caristan_1982,
    )
    igg.nprocs == 1 || error("Caldera2D_Aellig2026 runs on a single process: the eruption logic reads rank-local fields.")

    # Physical domain ------------------------------------
    ni = nx, ny
    di = @. li / ni
    grid = Geometry(ni, li; origin = origin)
    (; xci, xvi) = grid
    # ----------------------------------------------------

    # Physical properties using GeoParams ----------------
    # hypothetical parent liquid of climactic magma chambers (https://doi.org/10.1007/BF00402114, Table 7)
    oxd_wt = (61.6, 0.9, 17.7, 3.65, 2.35, 5.38, 4.98, 1.27, 3.0)
    rheology = init_rheologies(layers, oxd_wt, fric_angle; incompressible = false, disl_law)
    # used for the first time steps, to reach a lithostatic state
    rheology_incomp = init_rheologies(layers, oxd_wt, fric_angle; incompressible = true, plastic = false, disl_law)
    magma_phases = (3, 4) # chamber, hot top of the chamber
    κ = 4 / (rheology[1].HeatCapacity[1].Cp.val * rheology[1].Density[1].ρ0.val)
    dt_diff = 0.5 * min(di...)^2 / κ / 2.01
    dt = min(1.0e3 * yr, dt_diff)
    # ----------------------------------------------------

    # Particles and marker chain -------------------------
    nxcell, max_xcell, min_xcell = 100, 125, 75
    particles = init_particles(backend_JP, nxcell, max_xcell, min_xcell, grid.xi_vel...)
    subgrid_arrays = SubgridDiffusionCellArrays(particles; loc = :center)
    grid_vxi = velocity_grids(xci, xvi, di)
    pPhases, pT = init_cell_arrays(particles, Val(2))

    phase_ratios = PhaseRatios(backend_JP, length(rheology), ni)
    init_phases!(pPhases, PTArray(backend)(phases_GMG), particles, xvi)

    chain = init_markerchain(backend_JP, 100, 75, 150, xvi[1], 0.0)
    topo_y = extract_topo_from_GMG_phases(phases_GMG, xvi, air_phase)
    fill_chain_from_vertices!(chain, PTArray(backend)(topo_y))
    update_phases_given_markerchain!(pPhases, chain, particles, origin, di, air_phase)
    # smooth the initial topography
    for _ in 1:3
        @views hn = 0.5 .* (topo_y[1:(end - 1)] .+ topo_y[2:end])
        @views topo_y[2:(end - 1)] .= 0.5 .* (hn[1:(end - 1)] .+ hn[2:end])
        fill_chain_from_vertices!(chain, PTArray(backend)(topo_y))
        update_phases_given_markerchain!(pPhases, chain, particles, origin, di, air_phase)
    end
    update_phase_ratios!(phase_ratios, particles, pPhases)

    # rock fractions for the variational Stokes solver
    ϕ = RockRatio(backend, ni)
    compute_rock_fraction!(ϕ, chain, xvi, di)

    # particle fields for the stress rotation
    pτ = StressParticles(particles)
    particle_args = (pT, pPhases, unwrap(pτ)...)
    particle_args_reduced = (pT, unwrap(pτ)...)
    # ----------------------------------------------------

    # STOKES ---------------------------------------------
    stokes = StokesArrays(backend, ni)
    σ = PrincipalStress(backend, ni)
    perturbation_C = @rand(ni...) # random cohesion perturbation
    # ----------------------------------------------------

    # TEMPERATURE ----------------------------------------
    thermal = ThermalArrays(backend, ni)
    vertex2center!(thermal.T, PTArray(backend)(T_GMG); ghost_x = true, ghost_y = true)
    # temperature without the chamber; the solution is kept above it
    Temp_bg = @zeros(ni...)
    vertex2center!(Temp_bg, PTArray(backend)(T_bg))
    thermal_bc = TemperatureBoundaryConditions(;
        no_flux = (; left = true, right = true, top = false, bot = false),
        constant_value = (; top = T_GMG[1, end], bot = T_GMG[1, 1]),
    )
    thermal_bcs!(thermal, thermal_bc)
    T_recharge = 1223.0
    # ----------------------------------------------------

    # Buoyancy forces and initial pressure
    ρg = ntuple(_ -> @zeros(ni...), Val(2))
    for _ in 1:5
        compute_ρg!(ρg, phase_ratios, rheology, (T = thermal.T, P = stokes.P))
        compute_lithostatic_pressure!(stokes.P, ρg[2], di[2], igg)
    end

    ϕ_m = @zeros(ni...)
    compute_melt_fraction!(ϕ_m, phase_ratios, rheology, (; T = thermal.T, P = stokes.P))

    args0 = (; ϕ = ϕ_m, T = thermal.T, P = stokes.P, dt = Inf, perturbation_C)
    compute_viscosity!(stokes, phase_ratios, args0, rheology, viscosity_cutoff; air_phase)
    # the variational DYREL solver refreshes these coefficients for the rheology and dt of each call
    dyrel = DYREL(backend, stokes, rheology, phase_ratios, ϕ, grid.di, dt)

    pt_thermal = PTThermalCoeffs(
        backend, rheology, phase_ratios, args0, dt, ni, di, li; ϵ = 1.0e-8, CFL = 0.95 / √2
    )

    # Boundary conditions
    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = true, right = true, top = true, bot = true),
        free_surface = false,
    )
    apply_pure_shear!(stokes, flow_bcs, extension, xvi, li)

    # IO -------------------------------------------------
    checkpoint = joinpath(figdir, "checkpoint")
    vtk_dir = joinpath(figdir, "vtk")
    mkpath(checkpoint)
    do_vtk && mkpath(vtk_dir)
    # ----------------------------------------------------

    Vx_v = @zeros(ni .+ 1...)
    Vy_v = @zeros(ni .+ 1...)
    τxx_v = @zeros(ni .+ 1...)
    τyy_v = @zeros(ni .+ 1...)
    dt₀ = similar(thermal.T)
    centroid2particle!(pT, thermal.T, particles)
    thermal.Told .= thermal.T

    P_lith = copy(stokes.P)
    cells = @zeros(ni...)
    weights = @zeros(ni...)
    z = PTArray(backend)([y for _ in xci[1], y in xci[2]])

    # Chamber state
    ΔPc = 20.0e6           # critical overpressure for an eruption
    eruption = false
    er_it = 0              # time steps since the eruption started
    increased_recharge = 0 # time steps left of a recharge pulse
    compute_cells_for_Q!(cells, 0.01, phase_ratios, ϕ_m, magma_phases)
    V_total = compute_total_eruptible_volume(cells, di...)

    # Time series, written to the checkpoint
    VEI_array = Int[]
    eruption_times = Float64[0]
    eruption_counters = Int[0]
    erupted_volume = Float64[0]
    Volume = Float64[]
    volume_times = Float64[]
    overpressure = Float64[]
    overpressure_04 = Float64[]
    overpressure_05 = Float64[]
    overpressure_t = Float64[]
    source_term = Float64[0.0, 0.0, 0.0]
    Q = Float64[]

    t, it = 0.0, 0
    while it < nt
        # the first steps relax the initial pressure to the lithostatic state
        it < 3 && (P_lith .= stokes.P)

        particle2centroid!(thermal.T, pT, particles)
        thermal_bcs!(thermal, thermal_bc)

        args = (; ϕ = ϕ_m, T = thermal.T, P = stokes.P, dt = eruption ? dt : Inf, perturbation_C)

        # Recharge and eruption ------------------
        if it > 3
            ΔP, ϕ_cpu, in_chamber = chamber_fields(stokes, P_lith, ϕ_m, phase_ratios, magma_phases)
            compute_cells_for_Q!(cells, 0.1, phase_ratios, ϕ_m, magma_phases)
            V_total = min(compute_total_eruptible_volume(cells, di...), V_total)
            ΔP_max = chamber_overpressure(maximum, ΔP, ϕ_cpu, in_chamber, 0.3)

            if !eruption && !isnan(ΔP_max) && ΔP_max ≥ ΔPc &&
                    any(in_chamber .& (ϕ_cpu .≥ 0.5)) && V_total ≥ V_chamber / 2
                println("Critical overpressure reached")
                stokes.Q .= 0.0
                thermal.H .= 0.0
                eruption = true
                er_it = 0
                if rand() < 0.15 || increased_recharge > 0
                    # large eruption: half of the chamber, and extension stops
                    V_erupt = -V_total / 2
                    increased_recharge = 0
                    apply_pure_shear!(stokes, flow_bcs, 0.0, xvi, li)
                else
                    V_erupt = max(-5.0e9, -V_total / 2)
                end
                push!(source_term, V_erupt)
                compute_cells_for_Q!(cells, 0.5, phase_ratios, ϕ_m, magma_phases)
                compute_vertical_weights!(weights, cells, z)
                make_it_go_boom!(stokes.Q, cells, weights, V_erupt, V_total, phase_ratios, magma_phases)
                V_total += V_erupt

                println("Erupted volume: $(round(V_erupt / 1.0e9; digits = 2)) km³")
                push!(VEI_array, compute_VEI(abs(V_erupt)))
                push!(erupted_volume, abs(V_erupt))
                push!(eruption_times, t / yr / 1.0e3)
                push!(eruption_counters, eruption_counters[end] + 1)

            elseif !eruption && !isnan(ΔP_max) && ΔP_max < ΔPc
                stokes.Q .= 0.0
                thermal.H .= 0.0
                compute_cells_for_Q!(cells, 0.3, phase_ratios, ϕ_m, magma_phases)
                compute_vertical_weights!(weights, cells, z)
                # recharge rates [km³/yr] constrained by https://doi.org/10.1029/2018GC008103;
                # every 10th step starts a pulse of six steps at the higher rate
                pulse = rem(it, 10) == 0 || increased_recharge > 0
                flux = pulse ? 3.0e-2 : 3.0e-3
                V_recharge = min(flux * 1.0e9 / yr * dt, V_total / 2)
                if pulse
                    increased_recharge = increased_recharge ≥ 5 ? 0 : increased_recharge + 1
                end
                push!(source_term, V_recharge)
                make_it_go_boom!(stokes.Q, cells, weights, V_recharge, V_total, phase_ratios, magma_phases)
                compute_thermal_source!(
                    thermal.H, T_recharge, 0.3, V_recharge, V_total, ϕ_m, cells, phase_ratios,
                    rheology, thermal.T, stokes.P, dt, magma_phases
                )
                V_total += V_recharge
                println("Recharge: $(round(flux; digits = 3)) km³/yr, chamber volume: $(round(V_total / 1.0e9; digits = 3)) km³")
            end
        end

        # Stokes solver ----------------
        stress2grid!(stokes, pτ, particles)
        rheology_it = it ≤ 3 ? rheology_incomp : rheology
        t_stokes = @elapsed begin
            result = solve_VariationalDYREL!(
                stokes,
                ρg,
                dyrel,
                flow_bcs,
                phase_ratios,
                ϕ,
                rheology_it,
                args,
                grid,
                dt,
                igg;
                air_phase,
                iterMax = 150.0e3,
                total_iterMax = 150.0e3,
                anderson_PH = 3,
                rel_drop = 0.1,
                nout = 400,
                verbose_DR = false,
                viscosity_cutoff,
            )
            result.converged || error("Variational DYREL did not converge at step $it (err = $(result.err))")
        end
        rotate_stress!(pτ, stokes, particles, dt)
        tensor_invariant!(stokes.ε)
        tensor_invariant!(stokes.ε_pl)
        println("Stokes solver time: $t_stokes s")

        dtmax = if eruption
            er_it += 1
            min(dt_diff, 100 * yr)
        elseif it < 3
            Inf
        else
            1.0e3 * yr
        end
        dt = compute_dt(stokes, di, dtmax)
        println("dt = $(dt / yr) years")
        # ------------------------------

        # Thermal solver ---------------
        # skipped after a VEI ≥ 6 eruption, which ends the magmatic system
        if it ≥ 3 && !(!isempty(VEI_array) && VEI_array[end] ≥ 6)
            heatdiffusion_PT!(
                thermal,
                pt_thermal,
                thermal_bc,
                it ≤ 3 ? rheology_incomp : rheology,
                args,
                dt,
                grid;
                kwargs = (
                    igg = igg,
                    phase = phase_ratios,
                    stokes = stokes,
                    iterMax = 100.0e3,
                    nout = 1.0e2,
                    verbose = true,
                )
            )
            @views thermal.T[2:(end - 1), 2:(end - 1)] .= max.(thermal.T[2:(end - 1), 2:(end - 1)], Temp_bg)
            thermal_bcs!(thermal, thermal_bc)
            thermal.ΔT .= thermal.T .- thermal.Told

            subgrid_characteristic_time!(
                subgrid_arrays, particles, dt₀, phase_ratios, rheology, thermal, stokes
            )
            # populate the ghost cells before interpolating to the particles
            @views dt₀[1, :] .= dt₀[2, :]
            @views dt₀[end, :] .= dt₀[end - 1, :]
            @views dt₀[:, 1] .= dt₀[:, 2]
            @views dt₀[:, end] .= dt₀[:, end - 1]
            centroid2particle!(subgrid_arrays.dt₀, dt₀, particles)
            subgrid_diffusion_centroid!(pT, thermal.T, thermal.ΔT, subgrid_arrays, particles, dt)
        end
        # ------------------------------

        # Advection --------------------
        advection_MQS!(particles, RungeKutta4(), @velocity(stokes), dt)
        move_particles!(particles, particle_args)
        # update the surface before injecting particles, so that no injected particle
        # lands in a cell the surface has just left
        semilagrangian_advection_markerchain!(chain, RungeKutta4(), @velocity(stokes), grid_vxi, xvi, dt; max_slope_angle = 60)
        update_phases_given_markerchain!(pPhases, chain, particles, origin, di, air_phase, particle_args_reduced)
        center2vertex!(τxx_v, stokes.τ.xx)
        center2vertex!(τyy_v, stokes.τ.yy)
        inject_particles_phase!(
            particles,
            pPhases,
            particle_args_reduced,
            (thermal.T, τxx_v, τyy_v, stokes.τ.xy, stokes.ω.xy),
        )
        update_phase_ratios!(phase_ratios, particles, pPhases)
        compute_melt_fraction!(ϕ_m, phase_ratios, rheology, (; T = thermal.T, P = stokes.P))
        compute_rock_fraction!(ϕ, chain, xvi, di)

        tensor_invariant!(stokes.τ)
        compute_principal_stresses!(stokes, σ)
        # ------------------------------

        @show it += 1
        t += dt
        it == 1 && (stokes.EII_pl .= 0.0)

        # Chamber diagnostics ----------
        push!(Volume, V_total)
        push!(volume_times, t / yr / 1.0e3)
        ΔP, ϕ_cpu, in_chamber = chamber_fields(stokes, P_lith, ϕ_m, phase_ratios, magma_phases)
        extreme = eruption ? minimum : maximum
        ΔP_03 = chamber_overpressure(extreme, ΔP, ϕ_cpu, in_chamber, 0.3)
        if it > 1 && !isnan(ΔP_03)
            push!(overpressure, ΔP_03)
            push!(overpressure_04, chamber_overpressure(extreme, ΔP, ϕ_cpu, in_chamber, 0.4))
            push!(overpressure_05, chamber_overpressure(extreme, ΔP, ϕ_cpu, in_chamber, 0.5))
            push!(Q, extreme(Array(stokes.Q)))
            push!(overpressure_t, t / yr / 1.0e3)
        end

        # An eruption below VEI 6 ends once the chamber is underpressured.
        if it > 1 && eruption && !isempty(VEI_array) && VEI_array[end] < 6
            ΔP_05_last = isempty(overpressure_05) ? NaN : overpressure_05[end]
            ΔP_03_last = isempty(overpressure) ? NaN : overpressure[end]
            if ΔP_05_last < 0
                eruption = false
                println("Eruption stopped: underpressure where ϕ ≥ 0.5")
            elseif isnan(ΔP_05_last) && ΔP_03_last < 0
                eruption = false
                println("Eruption stopped: no melt-rich core left, underpressure where ϕ ≥ 0.3")
            elseif er_it > 10 && ΔP_05_last < ΔPc
                eruption = false
                println("Eruption stopped after $er_it steps of slow depressurisation")
            end
        end
        # ------------------------------

        # Data I/O and plotting --------
        if it == 1 || rem(it, 5) == 0
            checkpointing_jld2(
                checkpoint, stokes, thermal, t, dt, igg;
                it, source_term, VEI_array, eruption_times, eruption_counters, Volume,
                erupted_volume, volume_times, overpressure, overpressure_04, overpressure_05,
                overpressure_t, Q,
            )
            checkpointing_particles(
                checkpoint, particles; phases = pPhases, phase_ratios, chain, particle_args, t, dt, it
            )

            t_kyr = round(t / (1.0e3 * yr); digits = 3)
            velocity2vertex!(Vx_v, Vy_v, @velocity(stokes)...)

            if do_vtk
                η_eff = @. stokes.τ.II / (2 * stokes.ε.II)
                data_v = (;
                    stress_xy = Array(stokes.τ.xy),
                    strain_rate_xy = Array(stokes.ε.xy),
                    phase_vertices = [argmax(p) for p in to_cpu(phase_ratios.vertex)],
                )
                data_c = (;
                    T = Array(thermal.T[2:(end - 1), 2:(end - 1)]),
                    P = Array(stokes.P),
                    P_lith = Array(P_lith),
                    Overpressure = Array(stokes.P .- P_lith),
                    Q = Array(stokes.Q),
                    H = Array(thermal.H),
                    viscosity_vep = Array(stokes.viscosity.η_vep),
                    viscosity_eff = Array(η_eff),
                    viscosity = Array(stokes.viscosity.η),
                    phases = [argmax(p) for p in to_cpu(phase_ratios.center)],
                    Melt_fraction = Array(ϕ_m),
                    EII_pl = Array(stokes.EII_pl),
                    stress_II = Array(stokes.τ.II),
                    strain_rate_II = Array(stokes.ε.II),
                    plastic_strain_rate_II = Array(stokes.ε_pl.II),
                    density = Array(ρg[2] ./ 9.81),
                    # save_vtk takes scalar fields, so each principal-stress vector is split
                    sigma_1_x = Array(σ.σ1[1, :, :]),
                    sigma_1_y = Array(σ.σ1[2, :, :]),
                    sigma_2_x = Array(σ.σ2[1, :, :]),
                    sigma_2_y = Array(σ.σ2[2, :, :]),
                    nabla_V = Array(stokes.∇V),
                )
                save_vtk(
                    joinpath(vtk_dir, "vtk_" * lpad("$it", 6, "0")),
                    xvi ./ 1.0e3,
                    xci ./ 1.0e3,
                    data_v,
                    data_c,
                    (Array(Vx_v), Array(Vy_v));
                    t = t_kyr,
                    pvd = joinpath(vtk_dir, "Caldera2D_Aellig2026"),
                )
                save_particles(
                    particles, pPhases; conversion = 1.0e3, t = t_kyr,
                    fname = joinpath(vtk_dir, "particles_" * lpad("$it", 6, "0")),
                    pvd = joinpath(vtk_dir, "Caldera2D_Aellig2026_Particles"),
                )
                save_marker_chain(
                    joinpath(vtk_dir, "chain_" * lpad("$it", 6, "0")), chain;
                    t = t_kyr, pvd = joinpath(vtk_dir, "Caldera2D_Aellig2026_Markerchain"),
                )
            end

            # Fields
            xc_km, yc_km = xci ./ 1.0e3
            xv_km, yv_km = xvi ./ 1.0e3
            fig = Figure(size = (1200, 900))
            ax1 = Axis(fig[1, 1], aspect = DataAspect(), title = "T [°C]  (t = $t_kyr kyr)")
            ax2 = Axis(fig[2, 1], aspect = DataAspect(), title = "Vy [cm/yr]")
            ax3 = Axis(fig[1, 3], aspect = DataAspect(), title = "τII [MPa]")
            ax4 = Axis(fig[2, 3], aspect = DataAspect(), title = "log10(η)")
            ax5 = Axis(fig[3, 1], aspect = DataAspect(), title = "EII_pl")
            ax6 = Axis(fig[3, 3], aspect = DataAspect(), title = "P - P_lith [MPa]")
            Vy_cm = Array(Vy_v) .* (100 * yr)
            V_range = maximum(abs, Vy_cm)
            h1 = heatmap!(ax1, xc_km, yc_km, Array(thermal.T[2:(end - 1), 2:(end - 1)]) .- 273, colormap = :batlow)
            h2 = heatmap!(ax2, xv_km, yv_km, Vy_cm, colormap = :vik, colorrange = (-V_range, V_range))
            scatter!(ax2, Array(chain.coords[1].data[:]) ./ 1.0e3, Array(chain.coords[2].data[:]) ./ 1.0e3, color = :red, markersize = 3)
            h3 = heatmap!(ax3, xc_km, yc_km, Array(stokes.τ.II) ./ 1.0e6, colormap = :batlow)
            h4 = heatmap!(ax4, xc_km, yc_km, Array(log10.(stokes.viscosity.η_vep)), colorrange = log10.(viscosity_cutoff), colormap = :batlow)
            h5 = heatmap!(ax5, xc_km, yc_km, Array(stokes.EII_pl), colormap = :batlow)
            h6 = heatmap!(ax6, xc_km, yc_km, Array(stokes.P .- P_lith) ./ 1.0e6, colormap = :roma)
            hidexdecorations!.((ax1, ax2, ax3, ax4))
            hideydecorations!.((ax3, ax4, ax6))
            for (pos, h) in zip(((1, 2), (2, 2), (1, 4), (2, 4), (3, 2), (3, 4)), (h1, h2, h3, h4, h5, h6))
                Colorbar(fig[pos...], h)
            end
            linkaxes!(ax1, ax2, ax3, ax4, ax5, ax6)
            save(joinpath(figdir, "$(it).png"), fig)

            # Chamber volume
            fig = Figure(; size = (1200, 900))
            ax1 = Axis(
                fig[1, 1]; title = L"Volume\ change\ over\ time", xlabel = L"Time\ [Kyrs]", ylabel = L"Volume\ [km³]",
                titlesize = 40, yticklabelsize = 25, xticklabelsize = 25, xlabelsize = 25, ylabelsize = 25,
            )
            scatterlines!(ax1, volume_times, round.(Volume ./ 1.0e9; digits = 5), color = :blue, markersize = 5)
            save(joinpath(figdir, "volume_change.png"), fig)
            save(joinpath(figdir, "volume_change.svg"), fig)

            # Chamber overpressure
            fig = Figure(; size = (1200, 900))
            ax1 = Axis(
                fig[1, 1]; title = L"Overpressure\ \Delta P_c", xlabel = L"Time\ [Kyrs]", ylabel = L"Pressure\ [MPa]",
                titlesize = 40, yticklabelsize = 25, xticklabelsize = 25, xlabelsize = 25, ylabelsize = 25,
            )
            scatterlines!(ax1, overpressure_t, overpressure ./ 1.0e6, color = :violet, markersize = 5, label = "ϕ ≥ 0.3")
            scatterlines!(ax1, overpressure_t, overpressure_04 ./ 1.0e6, color = :green, markersize = 5, label = "ϕ ≥ 0.4")
            scatterlines!(ax1, overpressure_t, overpressure_05 ./ 1.0e6, color = :orange, markersize = 5, label = "ϕ ≥ 0.5")
            hlines!(ax1, [ΔPc / 1.0e6], color = :black, linestyle = :dash, linewidth = 2, label = "ΔPc = $(round(Int, ΔPc / 1.0e6)) MPa")
            hlines!(ax1, [0.0], color = :gray, linestyle = :dot, linewidth = 1.5, label = "Lithostatic")
            fig[1, 2] = Legend(fig, ax1, title = "Melt fraction threshold")
            save(joinpath(figdir, "Overpressure.png"), fig)
            save(joinpath(figdir, "Overpressure.svg"), fig)
        end
        # ------------------------------
    end

    return nothing
end

## RUN ---------------------------------------------------------------------------------

do_vtk = true # write VTK files for ParaView

depth, radius, ar, extension, fric_angle, thermal_age =
    isempty(ARGS) ? (5.0, 2.5, 1.5, 1.0e-15, 15.0, 20.0) : parse.(Float64, ARGS[1:6])

figdir = "Caldera2D_Aellig2026_DYREL_d_$(depth)_r_$(radius)_ar_$(ar)_ex_$(extension)_phi_$(fric_angle)"
n = 384
nx, ny = n, n >> 1
layers = 3 # number of edifice layers

li, origin, phases_GMG, T_GMG, T_bg, V_chamber, roof_ratio, air_phase = setup2D(
    nx + 1, ny + 1;
    sticky_air = 4.0e0,
    dimensions = (40.0e0, 20.0e0), # extent in x and z [km]
    flat = false,
    layers,
    volcano_size = (3.0e0, 5.0e0), # height, radius [km]
    chamber_T = 950.0e0,           # [°C]
    chamber_depth = depth,
    chamber_radius = radius,
    aspect_x = ar,
    thermal_age,
)

igg = if !(JustRelax.MPI.Initialized())
    IGG(init_global_grid(nx, ny, 1; init_MPI = true, select_device = false)...)
else
    igg
end

checkpoint = joinpath(figdir, "checkpoint")
if igg.me == 0
    # also copies the Project.toml and Manifest.toml of miniapps/
    metadata(
        dirname(dirname(@__DIR__)), checkpoint,
        (joinpath("DYREL2D", "volcano", "$(f)_Aellig2026.jl") for f in ("Caldera2D", "Caldera_setup", "Caldera_rheology"))...,
    )
    open(joinpath(checkpoint, "setup_args.txt"), "w") do io
        println(io, "depth: $depth")
        println(io, "radius: $radius")
        println(io, "aspect ratio (ar): $ar")
        println(io, "extension: $extension")
        println(io, "HalfspaceCoolingTemp_age: $thermal_age")
        println(io, "friction angle: $fric_angle")
        println(io, "Roof Ratio: $roof_ratio")
    end
end

main(
    li, origin, phases_GMG, T_GMG, T_bg, V_chamber, air_phase, layers, igg;
    figdir, nx, ny, do_vtk, fric_angle, extension,
)
