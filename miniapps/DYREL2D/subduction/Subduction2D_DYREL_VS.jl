const isCUDA = true

@static if isCUDA
    using CUDA
end

using JustRelax, JustRelax.JustRelax2D, JustRelax.DataIO
using Pkg; Pkg.activate("miniapps")

const backend = @static if isCUDA
    JustRelax.CUDABackend # Options: CPUBackend, CUDABackend, AMDGPUBackend
else
    JustRelax.CPUBackend # Options: CPUBackend, CUDABackend, AMDGPUBackend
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
    JustPIC.CPU # Options: JustPIC.CPU, CUDA.CUDABackend, AMDGPU.ROCBackend
end

# Load script dependencies
using GeoParams, GLMakie, PoissonGrids


# Load file with all the rheology configurations
include(joinpath(@__DIR__, "Subduction2D_setup.jl"))
include(joinpath(@__DIR__, "Subduction2D_rheology.jl"))

## SET OF HELPER FUNCTIONS PARTICULAR FOR THIS SCRIPT --------------------------------

function copyinn_x!(A, B)
    @parallel function f_x(A, B)
        @all(A) = @inn_x(B)
        return nothing
    end

    return @parallel f_x(A, B)
end

## END OF HELPER FUNCTION ------------------------------------------------------------

## BEGIN OF MAIN SCRIPT --------------------------------------------------------------
function main(xvi_m, phases_GMG, igg; figdir = "figs2D", do_vtk = false)

    # Physical domain ------------------------------------
    grid = Geometry(PTArray(backend), xvi_m...)
    (; xci, xvi, ni, li, origin) = grid # nodes at the center and vertices of the cells
    dxi = grid.di.vertex                 # cell widths along each axis
    di_min = minimum.(grid.di.vertex)    # smallest cell width along each axis
    # ----------------------------------------------------

    # Physical properties using GeoParams ----------------
    rheology = init_rheology_nonNewtonian_plastic()
    # rheology = init_rheology_linear()
    dt = 25.0e3 * 3600 * 24 * 365 # diffusive CFL timestep limiter
    dt_max = 25.0e3 * 3600 * 24 * 365 # diffusive CFL timestep limiter
    # ----------------------------------------------------

    # Initialize particles -------------------------------
    nxcell = 20
    max_xcell = 40
    min_xcell = 12
    particles = init_particles(
        backend_JP, nxcell, max_xcell, min_xcell, grid.xi_vel...
    )
    subgrid_arrays = SubgridDiffusionCellArrays(particles; loc = :center)
    grid_vxi = grid.xi_vel
    # material phase & temperature
    pPhases, pT = init_cell_arrays(particles, Val(2))

    # particle fields for the stress rotation
    pτ = StressParticles(particles)
    particle_args = (pT, pPhases, unwrap(pτ)...)
    particle_args_reduced = (pT, unwrap(pτ)...)

    # Assign particles phases anomaly
    phases_device = PTArray(backend)(phases_GMG)
    phase_ratios = phase_ratios = PhaseRatios(backend_JP, length(rheology), ni)
    init_phases!(pPhases, phases_device, particles, xvi)
    update_phase_ratios!(phase_ratios, particles, pPhases)
    # ----------------------------------------------------

    # Free surface: marker chain and the cut-cell rock fractions built from it
    air_phase = 4
    nxcell_chain, max_xcell_chain, min_xcell_chain = 10, 15, 5
    initial_elevation = 0.0
    chain = init_markerchain(
        backend_JP, nxcell_chain, min_xcell_chain, max_xcell_chain, xvi[1], initial_elevation
    )
    update_phases_given_markerchain!(pPhases, chain, particles, origin, dxi, air_phase)
    update_phase_ratios!(phase_ratios, particles, pPhases)
    ϕ = RockRatio(backend, ni)
    compute_rock_fraction!(ϕ, chain, xvi, dxi)
    # ----------------------------------------------------

    # STOKES ---------------------------------------------
    # Allocate arrays needed for every Stokes problem
    stokes = StokesArrays(backend, ni)
    # ----------------------------------------------------

    # TEMPERATURE PROFILE --------------------------------
    Ttop = 20 + 273
    Tbot = maximum(T_GMG)
    thermal = ThermalArrays(backend, ni)
    vertex2center!(thermal.T, PTArray(backend)(T_GMG); ghost_x = true, ghost_y = true)
    thermal_bc = TemperatureBoundaryConditions(;
        no_flux = (left = true, right = true, top = false, bot = false),
        constant_value = (left = false, right = false, top = Ttop, bot = Tbot),
    )
    thermal_bcs!(thermal, thermal_bc)
    # ----------------------------------------------------

    # Buoyancy forces and lithostatic pressure of the rock column; the cut-cell
    # weighting is undone after integration
    ρg = ntuple(_ -> @zeros(ni...), Val(2))
    compute_ρg!(ρg[2], phase_ratios, rheology, (T = thermal.T, P = stokes.P); air_phase)
    compute_lithostatic_pressure!(stokes.P, ρg[2], ϕ, dxi[2], igg)

    # Rheology
    args0 = (T = thermal.T, P = stokes.P, dt = Inf)
    viscosity_cutoff = (1.0e18, 1.0e23)
    compute_viscosity!(stokes, phase_ratios, args0, rheology, viscosity_cutoff; air_phase)
    center2vertex!(stokes.viscosity.ηv, stokes.viscosity.η)
    # ----------------------------------------------------

    # PT coefficients for thermal diffusion
    pt_thermal = PTThermalCoeffs(
        backend, rheology, phase_ratios, args0, dt, ni, di_min, li; ϵ = 1.0e-8, CFL = 0.95 / √2
    )

    # Boundary conditions
    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = true, right = true, top = true, bot = true),
        free_surface = false,
    )
    flow_bcs!(stokes, flow_bcs) # apply boundary conditions
    update_halo!(@velocity(stokes)...)

    # IO -------------------------------------------------
    # if it does not exist, make folder where figures are stored
    if do_vtk
        vtk_dir = joinpath(figdir, "vtk")
        take(vtk_dir)
    end
    take(figdir)
    checkpoint = joinpath(figdir, "checkpoint")
    take(checkpoint)
    # ----------------------------------------------------

    local Vx_v, Vy_v
    if do_vtk
        Vx_v = @zeros(ni .+ 1...)
        Vy_v = @zeros(ni .+ 1...)
    end

    centroid2particle!(pT, thermal.T, particles)

    dyrel = DYREL(backend, stokes, rheology, phase_ratios, ϕ, grid.di, dt; ϵ = 1.0e-3)

    dt₀ = similar(thermal.T)

    # Time loop
    t, it = 0.0, 0
    while it < 1000

        # One time step for the Stokes solve (elasticity and free-surface
        # stabilization), stress rotation, heat diffusion and advection
        # dt = compute_dt(stokes, di_min, dt_max, igg)

        # Stokes solver ----------------
        args = (; T = thermal.T, P = stokes.P, dt = Inf)
        t_stokes = @elapsed begin
            out = solve_VariationalDYREL!(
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
                    air_phase,
                    free_surface = true,
                    anderson_PH = 3,
                    verbose_PH = true,
                    verbose_DR = false,
                    iterMax = 50.0e3,
                    rel_drop = 1.0e-2,
                    nout = 400,
                    λ_relaxation_PH = 1,
                    λ_relaxation_DR = 1,
                    viscosity_relaxation = 1.0e-2,
                    viscosity_cutoff = (1.0e18, 1.0e23),
                )
            )
        end


        # out.converged || error("Stokes solve did not converge (err = $(out.err), iter = $(out.iter))")
        println("Stokes solver time             ")
        println("   Total time:      $t_stokes s")

        # rotate stresses
        rotate_stress!(pτ, stokes, particles, dt)
        # compute strain rate 2nd invartian - for plotting
        tensor_invariant!(stokes.τ)
        tensor_invariant!(stokes.ε)
        tensor_invariant!(stokes.ε_pl)
        # ------------------------------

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
                iterMax = 50.0e3,
                nout = 1.0e1,
                verbose = true,
            )
        )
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
        # advect the free surface and relabel the particles against it before and
        # after injection, so injected particles take the phase of their side
        semilagrangian_advection_markerchain!(chain, RungeKutta2(), @velocity(stokes), grid_vxi, xvi, dt)
        update_phases_given_markerchain!(pPhases, chain, particles, origin, dxi, air_phase)
        inject_particles_phase!(
            particles, pPhases, particle_args_reduced, (thermal.T, stress_fields(stokes, pτ)...)
        )
        update_phases_given_markerchain!(pPhases, chain, particles, origin, dxi, air_phase)
        # update phase ratios and rock fractions
        update_phase_ratios!(phase_ratios, particles, pPhases)
        compute_rock_fraction!(ϕ, chain, xvi, dxi)

        # air carries no stress history and stays at the surface temperature
        for A in (pτ.τ_normal..., pτ.τ_shear...)
            @. A.data = ifelse(pPhases.data == air_phase, 0.0, A.data)
        end
        @. pT.data = ifelse(pPhases.data == air_phase, Ttop, pT.data)

        # interpolate fields from particles to centroids
        particle2centroid!(thermal.T, pT, particles)
        thermal_bcs!(thermal, thermal_bc)

        # interpolate stress back to the grid
        stress2grid!(stokes, pτ, particles)

        dt = compute_dt(stokes, di_min, igg)


        @show it += 1
        t += dt

        # Data I/O and plotting ---------------------
        if it == 1 || rem(it, 5) == 0
            checkpointing_jld2(checkpoint, stokes, thermal, t, dt; it = it)
            checkpointing_particles(checkpoint, particles; phases = pPhases, phase_ratios = phase_ratios, chain = chain, particle_args = particle_args, particle_args_reduced = particle_args_reduced, t = t, dt = dt, it = it)
            (; η_vep, η) = stokes.viscosity
            if do_vtk
                velocity2vertex!(Vx_v, Vy_v, @velocity(stokes)...)
                data_v = (;
                    Vx = Array(Vx_v),
                    Vy = Array(Vy_v),
                )
                data_c = (;
                    εII = Array(stokes.ε.II),
                    P = Array(stokes.P),
                    τII = Array(stokes.τ.II),
                    T = Array(thermal.T[2:(end - 1), 2:(end - 1)]),
                    η = Array(η_vep),
                    εII_pl = Array(stokes.ε_pl.II)
                )
                velocity_v = (
                    Array(Vx_v),
                    Array(Vy_v),
                )
                save_vtk(
                    joinpath(vtk_dir, "vtk_" * lpad("$it", 6, "0")),
                    Array.(xvi),
                    Array.(xci),
                    data_v,
                    data_c,
                    velocity_v;
                    t = t
                )
                save_marker_chain(joinpath(vtk_dir, "chain_" * lpad("$it", 6, "0")), Array(xvi[1]), Array(chain.h_vertices))
            end

            # Make particles plottable
            p = particles.coords
            ppx, ppy = p
            pxv = ppx.data[:] ./ 1.0e3
            pyv = ppy.data[:] ./ 1.0e3
            clr = pPhases.data[:]
            # clr      = pT.data[:]
            idxv = particles.index.data[:]

            # Make Makie figure
            xci_km = Array.(xci) ./ 1.0e3
            ar = 3
            fig = Figure(size = (1200, 900), title = "t = $t")
            ax1 = Axis(fig[1, 1], aspect = ar, title = "T [K]  (t=$(t / (1.0e6 * 3600 * 24 * 365.25)) Myrs)")
            ax2 = Axis(fig[2, 1], aspect = ar, title = "Phase")
            ax3 = Axis(fig[1, 3], aspect = ar, title = "log10(εII)")
            ax4 = Axis(fig[2, 3], aspect = ar, title = "log10(η)")
            # Plot temperature
            h1 = heatmap!(ax1, xci_km..., Array(thermal.T[2:(end - 1), 2:(end - 1)]), colormap = :batlow)
            # Plot particles phase
            h2 = scatter!(ax2, Array(pxv[idxv]), Array(pyv[idxv]), color = Array(clr[idxv]), markersize = 1)
            chain_x = Array(chain.coords[1].data)[:] ./ 1.0e3
            chain_y = Array(chain.coords[2].data)[:] ./ 1.0e3
            scatter!(ax2, chain_x, chain_y, color = :red, markersize = 3)
            # Plot 2nd invariant of strain rate
            h3 = heatmap!(ax3, xci_km..., Array(log10.(stokes.ε.II)), colormap = :batlow)
            # h3 = heatmap!(ax3, xci_km..., Array((stokes.τ.II)), colormap = :batlow)
            # Plot effective viscosity
            h4 = heatmap!(ax4, xci_km..., Array(log10.(stokes.viscosity.η)), colormap = :batlow)
            hidexdecorations!(ax1)
            hidexdecorations!(ax2)
            hidexdecorations!(ax3)
            Colorbar(fig[1, 2], h1)
            Colorbar(fig[2, 2], h2)
            Colorbar(fig[1, 4], h3)
            Colorbar(fig[2, 4], h4)
            linkaxes!(ax1, ax2, ax3, ax4)
            fig
            save(joinpath(figdir, "$(it).png"), fig)

        end
        # ------------------------------

    end

    return nothing
end

## END OF MAIN SCRIPT ----------------------------------------------------------------
do_vtk = true # set to true to generate VTK files for ParaView
figdir = "Subduction2D_VariationalDYREL"
n = 128 * 1
nx, ny = n * 2, n

# Vertex coordinates in km: refined vertically in the top 100 km and horizontally
# around the center of the model. `solve_grid` runs on the unit interval, where it converges
# reliably at every resolution, and the result is scaled to the domain.
refined_vertices(xmin, xmax, M, nc) = xmin .+ (xmax - xmin) .* solve_grid(0.0, 1.0, M, nc)
xv = refined_vertices(0.0, 3000.0, window_monitor(3.0, 60.0, 500 / 3000, 0.5), nx)
yv = refined_vertices(-660.0, 15.0, tanh_monitor(4.0, 67.5, 560 / 675; direction = :right), ny)

li, origin, phases_GMG, T_GMG = GMG_subduction_2D(xv, yv)
igg = if !(JustRelax.MPI.Initialized()) # initialize (or not) MPI grid
    IGG(init_global_grid(nx, ny, 1; init_MPI = true)...)
else
    igg
end

main((xv .* 1.0e3, yv .* 1.0e3), phases_GMG, igg; figdir = figdir, do_vtk = do_vtk);
