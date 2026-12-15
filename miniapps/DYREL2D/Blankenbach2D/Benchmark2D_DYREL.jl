# # Blankenbach thermal-convection benchmark
#
# This two-dimensional model reproduces case 1a of the steady-state
# thermal-convection benchmark of
# [Blankenbach et al. (1989)](https://doi.org/10.1111/j.1365-246X.1989.tb05511.x):
# isoviscous convection at Rayleigh number ``Ra = 10^4`` in a square box with
# free-slip walls, fixed temperatures at the top and bottom, and insulating
# sides. The Stokes equations are solved with the self-tuned dynamic relaxation
# solver (`solve_DYREL!`); temperature is advanced with pseudo-transient
# thermal diffusion and carried by particles with subgrid diffusion.
#
# A temperature anomaly starts a single convection cell, whose root-mean-square
# velocity and surface Nusselt number oscillate with decaying amplitude and
# settle at the published steady-state values:
#
# ![Blankenbach benchmark, case 1a: temperature field at 1350 and 9000 Myr on the 64 × 64 grid, and the root-mean-square velocity and top Nusselt number against time for 32 × 32, 48 × 48 and 64 × 64 grids, with the published steady-state values as dashed lines](../assets/Blankenbach_resolution_study.png)
#
# *Temperature field (64 × 64) and benchmark diagnostics at three grid
# resolutions, solved with DYREL.*
#
# The table compares the mean over the last 500 Myr of the run (8500 to
# 9000 Myr) with the steady-state values of Blankenbach et al. (1989),
# ``Nu = 4.884409`` and ``V_{\mathrm{rms}} = 42.864947``. The range is the
# difference between the largest and smallest value over the same interval:
#
# | Grid | ``Nu`` | Error | ``Nu`` range | ``V_{\mathrm{rms}}`` | Error | ``V_{\mathrm{rms}}`` range | Wall time |
# |---|---|---|---|---|---|---|---|
# | 32 × 32 | 4.850 | −0.70 % | 0.089 | 42.83 | −0.08 % | 0.069 | 5.9 min |
# | 48 × 48 | 4.873 | −0.24 % | 0.057 | 42.88 | +0.04 % | 0.029 | 11 min |
# | 64 × 64 | 4.881 | −0.06 % | 0.060 | 42.89 | +0.06 % | 0.020 | 21 min |
#
# The flow is steady over the last 500 Myr: ``V_{\mathrm{rms}}`` varies by less
# than 0.2 %, and the ``Nu`` range is step-to-step noise from the transfer of
# particle temperatures to the grid, without a trend. The ``Nu`` error decreases
# with resolution. ``V_{\mathrm{rms}}`` is within 0.1 % of the published value
# on all three grids. At this level the particle runs also drift slowly: means
# over 250 Myr windows vary by about ±0.05 % with a period of about 1000 Myr, so
# the ``V_{\mathrm{rms}}`` differences between the grids are not resolved. Wall
# times are for 3 CPU threads and include compilation.
# The diffusive time-step limit makes the number of steps grow as ``n^2``
# (1293 steps on the 32 × 32 grid, 5171 on the 64 × 64 grid).
#
# Run the miniapp from the repository root with
#
# ```sh
# julia --project=miniapps --startup-file=no miniapps/DYREL2D/Blankenbach2D/Benchmark2D_DYREL.jl 64
# ```
#
# where the optional argument is the number of cells in each direction
# (default 64). Add `snapshots` after it to save the temperature field at 1350
# and 9000 Myr.
#
# ## Imports and backends

const isCUDA = false # set to true to run on a CUDA GPU

@static if isCUDA
    using CUDA
end

using JustRelax, JustRelax.JustRelax2D, JustRelax.DataIO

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
using Printf, LinearAlgebra, GeoParams, CairoMakie

# The material parameters are defined in
# [`Blankenbach_Rheology.jl`](https://github.com/PTsolvers/JustRelax.jl/blob/main/miniapps/benchmarks/stokes2D/Blankenbach2D/Blankenbach_Rheology.jl):
# ``\rho_0 = 4000`` kg/m³, ``\alpha = 2.5 \times 10^{-5}`` 1/K, ``g = 10`` m/s²,
# ``k = 5`` W/m/K, ``c_p = 1250`` J/kg/K and ``\eta = 10^{23}`` Pa s. With
# ``\Delta T = 1000`` K across a ``1000`` km box, the thermal diffusivity is
# ``\kappa = 10^{-6}`` m²/s and ``Ra = \rho_0 g \alpha \Delta T H^3 / (\kappa \eta) = 10^4``.
# The benchmark uses the Boussinesq approximation: only the buoyancy uses the
# temperature-dependent density ``\rho_0 (1 - \alpha (T - T_0))``. The heat
# equation and the subgrid diffusion use the constant reference density
# ``\rho_0`` of `init_thermal_rheologies`, so that ``\kappa`` and ``Ra`` keep
# the values above everywhere in the box.
include(joinpath(@__DIR__, "..", "..", "benchmarks", "stokes2D", "Blankenbach2D", "Blankenbach_Rheology.jl"))

# ## Helper functions

# Initialize the conductive thermal profile between the 273 K surface and the
# 1273 K base, including the ghost columns.
@parallel_indices (i, j) function init_T!(T, y)
    depth = -y[j]

    dTdZ = (1273 - 273) / 1000.0e3
    offset = 273.0e0
    T[i, j + 1] = (depth) * dTdZ + offset
    return nothing
end

# Add a 20 K square anomaly of half-width `r` centered at `(xc, yc)`.
function rectangular_perturbation!(T, xc, yc, r, xvi)
    @parallel_indices (i, j) function _rectangular_perturbation!(T, xc, yc, r, x, y)
        if ((x[i] - xc)^2 ≤ r^2) && ((y[j] - yc)^2 ≤ r^2)
            T[i + 1, j + 1] += 20.0
        end
        return nothing
    end
    ni = size(T) .- 2
    @parallel (@idx ni) _rectangular_perturbation!(T, xc, yc, r, xvi...)
    return nothing
end

# ## Model setup and solution

function main2D(igg; ar = 1, nx = 32, ny = 32, figdir = "figs2D", data_dir = "Blankenbach_DYREL_data", do_vtk = false, finalize_MPI = true, snapshot_fracs = ())

    # ### Model domain

    # The domain is a `1000 km` square. `Geometry` provides the staggered
    # cell-center and vertex coordinates.
    ly = 1000.0e3             # domain length in y
    lx = ly                   # domain length in x
    ni = nx, ny               # number of cells
    li = lx, ly               # domain length in x- and y-
    di = @. li / ni           # grid step in x- and -y
    origin = 0.0, -ly         # origin coordinates
    grid = Geometry(ni, li; origin = origin)
    (; xci, xvi) = grid # nodes at the center and vertices of the cells
    # ----------------------------------------------------

    # ### Material properties

    # The thermal diffusivity sets the diffusive time-step limit.
    rheology = init_rheologies()
    rheology_thermal = init_thermal_rheologies(rheology)
    κ = (rheology[1].Conductivity[1].k / (rheology[1].HeatCapacity[1].Cp * rheology[1].Density[1].ρ0))
    dt = dt_diff = 0.9 * min(di...)^2 / κ / 4.0 # diffusive CFL timestep limiter
    # ----------------------------------------------------

    # ### Particles and phase ratios

    # Particles carry temperature and phase information. `SubgridDiffusionCellArrays`
    # supplies the particle-scale diffusion state, and `PhaseRatios` transfers
    # particle phases to the staggered grid.
    nxcell, max_xcell, min_xcell = 24, 36, 12
    particles = init_particles(
        backend_JP, nxcell, max_xcell, min_xcell, grid.xi_vel...
    )
    subgrid_arrays = SubgridDiffusionCellArrays(particles; loc = :center)
    # temperature
    pT, pT0, pPhases = init_cell_arrays(particles, Val(3))
    particle_args = (pT, pT0, pPhases)
    phase_ratios = PhaseRatios(backend_JP, length(rheology), ni)
    init_phases!(pPhases, particles)
    update_phase_ratios!(phase_ratios, particles, pPhases)
    # ----------------------------------------------------

    # ### Stokes and thermal state

    stokes = StokesArrays(backend, ni)
    thermal = ThermalArrays(backend, ni)

    # Initialize the conductive profile and impose fixed temperatures at the
    # top and bottom, with insulating sidewalls.
    @parallel (@idx (nx + 2, ny)) init_T!(thermal.T, xci[2])
    Tbot = -xvi[2][1] * (1273 - 273) / 1000.0e3 + 273.0e0
    Ttop = 273.0e0
    thermal_bc = TemperatureBoundaryConditions(;
        no_flux = (left = true, right = true, top = false, bot = false),
        constant_value = (left = false, right = false, top = Ttop, bot = Tbot),
    )
    # The 20 K anomaly is centered on the left wall at 600 km depth and is
    # 200 km wide in each direction.
    xc_anomaly = 0.0    # origin of thermal anomaly
    yc_anomaly = -600.0e3  # origin of thermal anomaly
    r_anomaly = 100.0e3    # half-width of the anomaly
    rectangular_perturbation!(thermal.T, xc_anomaly, yc_anomaly, r_anomaly, xci)
    thermal_bcs!(thermal, thermal_bc)
    thermal.Told .= thermal.T
    # ----------------------------------------------------

    # Check the Rayleigh number of the setup.
    ΔT = Tbot - Ttop
    Ra = (rheology[1].Density[1].ρ0 * rheology[1].Gravity[1].g * rheology[1].Density[1].α * ΔT * ly^3.0) /
        (κ * rheology[1].CompositeRheology[1].elements[1].η)
    @show Ra

    args = (; T = thermal.T, P = stokes.P, dt = Inf)

    # Initialize buoyancy and viscosity from the thermal field.
    ρg = @zeros(ni...), @zeros(ni...)
    compute_ρg!(ρg[2], phase_ratios, rheology, args)
    compute_viscosity!(
        stokes, phase_ratios, args, rheology, (-Inf, Inf)
    )

    # Allocate pseudo-transient coefficients for thermal diffusion.
    pt_thermal = PTThermalCoeffs(
        backend, rheology_thermal, phase_ratios, args, dt, ni, di, li; ϵ = 1.0e-5, CFL = 0.5 / √2.1
    )

    # Use free-slip velocity boundaries and synchronize the velocity halos.
    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = true, right = true, top = true, bot = true),
    )
    flow_bcs!(stokes, flow_bcs) # apply boundary conditions
    update_halo!(@velocity(stokes)...)

    # `DYREL` holds the dynamic-relaxation state: damping and step sizes are
    # derived from the current viscosity and grid spacing. The tolerance `ϵ`
    # applies to the dimensionless momentum and continuity residuals.
    dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, dt; ϵ = 1.0e-4)

    # ### Output

    # ::: details Output directories and initial profiles
    if do_vtk
        vtk_dir = joinpath(figdir, "vtk")
        take(vtk_dir)
    end
    take(figdir)
    !isdir(data_dir) && mkpath(data_dir)

    fig = let
        Y = [y for x in xci[1], y in xci[2]][:]
        fig = Figure(size = (1200, 900))
        ax1 = Axis(fig[1, 1], aspect = 2 / 3, title = "T")
        ax2 = Axis(fig[1, 2], aspect = 2 / 3, title = "log10(η)")
        scatter!(ax1, Array(thermal.T[2:(end - 1), 2:(end - 1)][:]), Y ./ 1.0e3)
        scatter!(ax2, Array(log10.(stokes.viscosity.η[:])), Y ./ 1.0e3)
        ylims!(ax1, minimum(xvi[2]) ./ 1.0e3, 0)
        ylims!(ax2, minimum(xvi[2]) ./ 1.0e3, 0)
        hideydecorations!(ax2)
        save(joinpath(figdir, "initial_profile.png"), fig)
        fig
    end
    # :::

    T_buffer = thermal.T[2:(end - 1), 2:(end - 1)]
    dt₀ = similar(thermal.T)
    centroid2particle!(pT, thermal.T, particles)
    pT0.data .= pT.data

    # ### Advancing one time step

    # Each iteration updates buoyancy and viscosity, solves Stokes with DYREL,
    # advances thermal and subgrid diffusion, advects particles, and records the
    # Nusselt number and root-mean-square velocity. The run stops after
    # 9000 Myr, a dimensionless time ``t \kappa / H^2 \approx 0.28``.
    t, it = 0.0, 1
    Urms = Float64[]
    Nu_top = Float64[]
    trms = Float64[]

    # Buffer arrays to compute velocity rms
    Vx_v = @zeros(ni .+ 1...)
    Vy_v = @zeros(ni .+ 1...)

    # Snapshot times (temperature-field checkpoints), consumed in order as `t`
    # crosses each target.
    seconds_per_Myr = 1.0e6 * 365.25 * 24 * 60 * 60
    tmax = 9000.0 * seconds_per_Myr
    snapshot_targets = sort(collect(snapshot_fracs) .* tmax)

    while t ≤ tmax
        @show it

        # 1. Update buoyancy and viscosity.
        args = (; T = thermal.T, P = stokes.P, dt = Inf)
        compute_viscosity!(stokes, phase_ratios, args, rheology, (-Inf, Inf))
        compute_ρg!(ρg[2], phase_ratios, rheology, args)
        # ------------------------------

        # 2. Solve Stokes with DYREL and select an adaptive time step.
        # `linear_viscosity = true` skips the nonlinear viscosity updates of a
        # constant-viscosity material; `iterMax` bounds each dynamic-relaxation
        # solve. A solve that does not reach `ϵ` stops the run.
        out = solve_DYREL!(
            stokes,
            ρg,
            dyrel,
            flow_bcs,
            phase_ratios,
            rheology,
            args,
            grid,
            dt,
            igg;
            kwargs = (;
                verbose_PH = true,
                verbose_DR = false,
                iterMax = 150.0e3,
                nout = 200,
                linear_viscosity = true,
                viscosity_cutoff = (-Inf, Inf),
            )
        )
        out.converged || error("DYREL did not converge at time step $it (error $(out.err))")
        dt = compute_dt(stokes, di, dt_diff)
        # ------------------------------

        # 3. Advance grid- and particle-scale thermal diffusion.
        heatdiffusion_PT!(
            thermal,
            pt_thermal,
            thermal_bc,
            rheology_thermal,
            args,
            dt,
            grid;
            kwargs = (;
                igg = igg,
                phase = phase_ratios,
                iterMax = 10.0e3,
                nout = 1.0e2,
                verbose = true,
            )
        )
        subgrid_characteristic_time!(
            subgrid_arrays, particles, dt₀, phase_ratios, rheology_thermal, thermal, stokes
        )
        @views dt₀[1, :] .= dt₀[2, :]
        @views dt₀[end, :] .= dt₀[end - 1, :]
        @views dt₀[:, 1] .= dt₀[:, 2]
        @views dt₀[:, end] .= dt₀[:, end - 1]
        centroid2particle!(subgrid_arrays.dt₀, dt₀, particles)
        subgrid_diffusion_centroid!(
            pT, thermal.T, thermal.ΔT, subgrid_arrays, particles, dt
        )
        # ------------------------------

        # 4. Advect particles and update the phase ratios.
        advection!(particles, RungeKutta2(), @velocity(stokes), dt)
        # advect particles in memory
        move_particles!(particles, particle_args)
        # check if we need to inject particles
        inject_particles_phase!(particles, pPhases, (pT,), (thermal.T,))
        # update phase ratios
        update_phase_ratios!(phase_ratios, particles, pPhases)

        # 5. Record the Nusselt number at the top surface,
        #
        # ```math
        # Nu = \frac{H}{L \Delta T} \int_0^L \frac{\partial T}{\partial z}\,\mathrm{d}x,
        # ```
        #
        # with the gradient between the top cell center and its ghost.
        Nu_it = (ly / (ΔT * lx)) *
            sum(((abs.(thermal.T[2:(end - 1), end] - thermal.T[2:(end - 1), end - 1])) ./ di[2]) .* di[1])
        push!(Nu_top, Nu_it)
        # -------------------------------------------

        # Compute the dimensionless root-mean-square velocity, integrated with
        # the trapezoidal rule on the cell vertices:
        #
        # ```math
        # V_{\mathrm{rms}} = \frac{H \rho_0 c_p}{k}
        # \sqrt{\frac{1}{LH} \int_\Omega (v_x^2 + v_y^2)\,\mathrm{d}\Omega}.
        # ```
        Urms_it = let
            velocity2vertex!(Vx_v, Vy_v, stokes.V.Vx, stokes.V.Vy)
            @. Vx_v = Vx_v^2 + Vy_v^2 # we reuse Vx_v to store the squared velocity magnitude
            V2 = @views sum(Vx_v[1:(end - 1), 1:(end - 1)] .+ Vx_v[2:end, 1:(end - 1)] .+ Vx_v[1:(end - 1), 2:end] .+ Vx_v[2:end, 2:end]) / 4
            sqrt(V2 * prod(di) / lx / ly) *
                ((ly * rheology[1].Density[1].ρ0 * rheology[1].HeatCapacity[1].Cp) / rheology[1].Conductivity[1].k)
        end
        push!(Urms, Urms_it)
        push!(trms, t)
        # -------------------------------------------

        # 6. Interpolate particle temperature back to the cell centers; the
        # ghost cells keep the boundary conditions.
        particle2centroid!(T_buffer, pT, particles; ghost_1 = false, ghost_2 = false, ghost_3 = false)
        @views thermal.T[2:(end - 1), 2:(end - 1)] .= T_buffer
        flow_bcs!(stokes, flow_bcs) # apply boundary conditions

        # 7. Write snapshots and time-series figures at the requested interval.
        #
        # ::: details Output: VTK files and figures
        if it == 1 || rem(it, 200) == 0

            if do_vtk
                velocity2vertex!(Vx_v, Vy_v, @velocity(stokes)...)
                data_v = (;
                    τxy = Array(stokes.τ.xy),
                    εxy = Array(stokes.ε.xy),
                    Vx = Array(Vx_v),
                    Vy = Array(Vy_v),
                )
                data_c = (;
                    P = Array(stokes.P),
                    T = Array(thermal.T[2:(end - 1), 2:(end - 1)]),
                    τxx = Array(stokes.τ.xx),
                    τyy = Array(stokes.τ.yy),
                    εxx = Array(stokes.ε.xx),
                    εyy = Array(stokes.ε.yy),
                    η = Array(stokes.viscosity.η),
                )
                velocity_v = (
                    Array(Vx_v),
                    Array(Vy_v),
                )
                save_vtk(
                    joinpath(vtk_dir, "vtk_" * lpad("$it", 6, "0")),
                    xvi,
                    xci,
                    data_v,
                    data_c,
                    velocity_v,
                    t = t
                )
            end

            # Make particles plottable
            p = particles.coords
            ppx, ppy = p
            pxv = ppx.data[:] ./ 1.0e3
            pyv = ppy.data[:] ./ 1.0e3
            clr = pT.data[:]
            idxv = particles.index.data[:]

            # Make Makie figure
            fig = Figure(size = (900, 900), title = "t = $t")
            ax1 = Axis(fig[1, 1], aspect = ar, title = "T [K]  (t=$(t / seconds_per_Myr) Myrs)")
            ax2 = Axis(fig[2, 1], aspect = ar, title = "Vy [m/s]")
            ax3 = Axis(fig[1, 3], aspect = ar, title = "Vx [m/s]")
            ax4 = Axis(fig[2, 3], aspect = ar, title = "T [K]")
            h1 = heatmap!(ax1, xci[1] .* 1.0e-3, xci[2] .* 1.0e-3, Array(thermal.T[2:(end - 1), 2:(end - 1)]), colormap = :lajolla, colorrange = (273, 1273))
            h2 = heatmap!(ax2, xvi[1] .* 1.0e-3, xvi[2] .* 1.0e-3, Array(stokes.V.Vy), colormap = :batlow)
            h3 = heatmap!(ax3, xvi[1] .* 1.0e-3, xvi[2] .* 1.0e-3, Array(stokes.V.Vx), colormap = :batlow)
            h4 = scatter!(ax4, Array(pxv[idxv]), Array(pyv[idxv]), color = Array(clr[idxv]), colormap = :lajolla, colorrange = (273, 1273), markersize = 3)
            hidexdecorations!(ax1)
            hidexdecorations!(ax2)
            hidexdecorations!(ax3)
            Colorbar(fig[1, 2], h1)
            Colorbar(fig[2, 2], h2)
            Colorbar(fig[1, 4], h3)
            Colorbar(fig[2, 4], h4)
            linkaxes!(ax1, ax2, ax3, ax4)
            save(joinpath(figdir, "$(it).png"), fig)

            fig2 = Figure(size = (900, 1200), title = "Time Series")
            ax21 = Axis(fig2[1, 1], aspect = 3, title = L"V_{RMS}")
            ax22 = Axis(fig2[2, 1], aspect = 3, title = L"Nu_{top}")
            lines!(ax21, trms ./ seconds_per_Myr, Urms)
            lines!(ax22, trms ./ seconds_per_Myr, Nu_top)
            save(joinpath(figdir, "Time_Series_V_Nu.png"), fig2)
        end
        # :::
        it += 1
        t += dt
        # ------------------------------

        # Save the temperature field as `t` crosses each requested snapshot time.
        if !isempty(snapshot_targets) && t >= snapshot_targets[1]
            target = popfirst!(snapshot_targets)
            fname = joinpath(data_dir, "snapshot_$(round(Int, target / seconds_per_Myr))Myr_$(nx)x$(ny).jld2")
            checkpointing_jld2(
                data_dir, stokes, thermal, t, it, fname;
                xci = Array.(xci), xvi = Array.(xvi)
            )
        end
    end

    @show Urms[end] Nu_top[end]

    # Save the time series and the final fields.
    checkpointing_jld2(
        data_dir, stokes, thermal, t, it, joinpath(data_dir, "final_$(nx)x$(ny).jld2");
        Urms = Urms, Nu_top = Nu_top, trms = trms, xci = Array.(xci), xvi = Array.(xvi)
    )

    finalize_global_grid(; finalize_MPI = finalize_MPI)

    return Urms, Nu_top, trms, thermal.T, xvi
end

# ## Run configuration

# Configure the output directories, optional VTK output, resolution (first
# command-line argument), and snapshot output.
figdir = "Blankenbach_DYREL"
data_dir = "Blankenbach_DYREL_data"
do_vtk = false # set to true to generate VTK files for ParaView
ar = 1 # aspect ratio
n = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 64
nx = n
ny = n
save_snapshots = "snapshots" in ARGS
igg = if !(JustRelax.MPI.Initialized()) # initialize (or not) MPI grid
    IGG(init_global_grid(nx, ny, 1; init_MPI = true)...)
else
    igg
end

main2D(
    igg; figdir = figdir, data_dir = data_dir, ar = ar, nx = nx, ny = ny, do_vtk = do_vtk,
    snapshot_fracs = save_snapshots ? (0.15, 1.0) : ()
);
