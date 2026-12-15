push!(LOAD_PATH, "..")
@static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    using AMDGPU
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    import CUDA
end

using Test, Suppressor
using GeoParams
using JustRelax, JustRelax.JustRelax2D
using ParallelStencil, ParallelStencil.FiniteDifferences2D

const backend = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    @init_parallel_stencil(AMDGPU, Float64, 2)
    JustRelax.AMDGPUBackend
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    @init_parallel_stencil(CUDA, Float64, 2)
    JustRelax.CUDABackend
else
    @init_parallel_stencil(Threads, Float64, 2)
    JustRelax.CPUBackend
end

using JustPIC
# Threads is the default backend,
# to run on a CUDA GPU load CUDA.jl (i.e. "using CUDA") at the beginning of the script,
# and to run on an AMD GPU load AMDGPU.jl (i.e. "using AMDGPU") at the beginning of the script.
const backend_JP = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    AMDGPU.ROCBackend
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    CUDA.CUDABackend
else
    JustPIC.CPU
end

# Load file with all the rheology configurations
include("../miniapps/benchmarks/stokes2D/Blankenbach2D/Blankenbach_Rheology.jl")

## SET OF HELPER FUNCTIONS PARTICULAR FOR THIS SCRIPT --------------------------------
# Initial conductive profile, including the x-ghost columns
@parallel_indices (i, j) function init_T!(T, y)
    depth = -y[j]
    dTdZ = (1273 - 273) / 1000.0e3
    offset = 273.0e0
    T[i, j + 1] = (depth) * dTdZ + offset
    return nothing
end

# Thermal rectangular perturbation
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
## END OF HELPER FUNCTION ------------------------------------------------------------

## BEGIN OF MAIN SCRIPT --------------------------------------------------------------
# Setup, solvers and diagnostics of miniapps/DYREL2D/Blankenbach2D/Benchmark2D_DYREL.jl,
# without output, run until `tmax` (in Myr).
function main2D(igg; nx = 16, ny = 16, tmax = 9000.0)

    # Physical domain ------------------------------------
    ly = 1000.0e3             # domain length in y
    lx = ly                   # domain length in x
    ni = nx, ny               # number of cells
    li = lx, ly               # domain length in x- and y-
    di = @. li / ni           # grid step in x- and -y
    origin = 0.0, -ly         # origin coordinates
    grid = Geometry(ni, li; origin)
    (; xci, xvi) = grid # nodes at the center and vertices of the cells
    # ----------------------------------------------------

    # Physical properties using GeoParams ----------------
    rheology = init_rheologies()
    rheology_thermal = init_thermal_rheologies(rheology)
    κ = (rheology[1].Conductivity[1].k / (rheology[1].HeatCapacity[1].Cp * rheology[1].Density[1].ρ0))
    dt = dt_diff = 0.9 * min(di...)^2 / κ / 4.0 # diffusive CFL timestep limiter
    # ----------------------------------------------------

    # Initialize particles -------------------------------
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

    # STOKES ---------------------------------------------
    stokes = StokesArrays(backend, ni)
    # ----------------------------------------------------

    # TEMPERATURE PROFILE --------------------------------
    thermal = ThermalArrays(backend, ni)
    @parallel (@idx (nx + 2, ny)) init_T!(thermal.T, xci[2])
    Tbot = -xvi[2][1] * (1273 - 273) / 1000.0e3 + 273.0e0
    Ttop = 273.0e0
    ΔT = Tbot - Ttop
    thermal_bc = TemperatureBoundaryConditions(;
        no_flux = (left = true, right = true, top = false, bot = false),
        constant_value = (left = false, right = false, top = Ttop, bot = Tbot),
    )
    xc_anomaly = 0.0    # origin of thermal anomaly
    yc_anomaly = -600.0e3  # origin of thermal anomaly
    r_anomaly = 100.0e3    # half-width of the anomaly
    rectangular_perturbation!(thermal.T, xc_anomaly, yc_anomaly, r_anomaly, xci)
    thermal_bcs!(thermal, thermal_bc)
    thermal.Told .= thermal.T
    # ----------------------------------------------------

    args = (; T = thermal.T, P = stokes.P, dt = Inf)

    # Buoyancy forces  & viscosity ----------------------
    ρg = @zeros(ni...), @zeros(ni...)
    compute_ρg!(ρg[2], phase_ratios, rheology, args)
    compute_viscosity!(
        stokes, phase_ratios, args, rheology, (-Inf, Inf)
    )

    # PT coefficients for thermal diffusion -------------
    pt_thermal = PTThermalCoeffs(
        backend, rheology_thermal, phase_ratios, args, dt, ni, di, li; ϵ = 1.0e-5, CFL = 0.5 / √2.1
    )

    # Boundary conditions -------------------------------
    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = true, right = true, top = true, bot = true),
    )
    flow_bcs!(stokes, flow_bcs) # apply boundary conditions
    update_halo!(@velocity(stokes)...)

    dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, dt; ϵ = 1.0e-4)

    T_buffer = thermal.T[2:(end - 1), 2:(end - 1)]
    dt₀ = similar(thermal.T)
    centroid2particle!(pT, thermal.T, particles)
    pT0.data .= pT.data

    # Time loop
    seconds_per_Myr = 1.0e6 * 365.25 * 24 * 60 * 60
    t, it = 0.0, 1
    converged = true
    Urms = Float64[]
    Nu_top = Float64[]
    Nu_bot = Float64[]
    trms = Float64[]

    # Buffer arrays to compute velocity rms
    Vx_v = @zeros(ni .+ 1...)
    Vy_v = @zeros(ni .+ 1...)

    while t ≤ tmax * seconds_per_Myr

        # Update buoyancy and viscosity -
        args = (; T = thermal.T, P = stokes.P, dt = Inf)
        compute_viscosity!(stokes, phase_ratios, args, rheology, (-Inf, Inf))
        compute_ρg!(ρg[2], phase_ratios, rheology, args)
        # ------------------------------

        # Stokes solver ----------------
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
                verbose_PH = false,
                verbose_DR = false,
                iterMax = 150.0e3,
                nout = 200,
                linear_viscosity = true,
                viscosity_cutoff = (-Inf, Inf),
            )
        )
        converged &= out.converged
        dt = compute_dt(stokes, di, dt_diff)
        # ------------------------------

        # Thermal solver ---------------
        heatdiffusion_PT!(
            thermal,
            pt_thermal,
            thermal_bc,
            rheology_thermal,
            args,
            dt,
            grid;
            kwargs = (;
                igg,
                phase = phase_ratios,
                iterMax = 10.0e3,
                nout = 1.0e2,
                verbose = false,
            )
        )
        subgrid_characteristic_time!(
            subgrid_arrays, particles, dt₀, phase_ratios, rheology_thermal, thermal, stokes
        )
        # Populate the ghost cells before interpolating to particles.
        @views dt₀[1, :] .= dt₀[2, :]
        @views dt₀[end, :] .= dt₀[end - 1, :]
        @views dt₀[:, 1] .= dt₀[:, 2]
        @views dt₀[:, end] .= dt₀[:, end - 1]
        centroid2particle!(subgrid_arrays.dt₀, dt₀, particles)
        subgrid_diffusion_centroid!(
            pT, thermal.T, thermal.ΔT, subgrid_arrays, particles, dt
        )
        # ------------------------------

        # Advection --------------------
        advection!(particles, RungeKutta2(), @velocity(stokes), dt)
        move_particles!(particles, particle_args)
        inject_particles_phase!(particles, pPhases, (pT,), (thermal.T,))
        update_phase_ratios!(phase_ratios, particles, pPhases)

        # Nusselt number at the top and bottom, Nu = H/(L ΔT) ∫ |∂T/∂z| dx,
        # with the gradient between the boundary cell center and its ghost
        Nu_scale = ly / (ΔT * lx) * di[1] / di[2]
        push!(Nu_top, Nu_scale * sum(abs.(thermal.T[2:(end - 1), end] .- thermal.T[2:(end - 1), end - 1])))
        push!(Nu_bot, Nu_scale * sum(abs.(thermal.T[2:(end - 1), 2] .- thermal.T[2:(end - 1), 1])))
        # -------------------------------------------

        # Dimensionless root-mean-square velocity, trapezoidal rule on the cell vertices
        Urms_it = let
            velocity2vertex!(Vx_v, Vy_v, stokes.V.Vx, stokes.V.Vy)
            @. Vx_v = Vx_v^2 + Vy_v^2 # we reuse Vx_v to store the squared velocity magnitude
            V2 = @views sum(Vx_v[1:(end - 1), 1:(end - 1)] .+ Vx_v[2:end, 1:(end - 1)] .+ Vx_v[1:(end - 1), 2:end] .+ Vx_v[2:end, 2:end]) / 4
            sqrt(V2 * prod(di) / lx / ly) *
                ((ly * rheology[1].Density[1].ρ0 * rheology[1].HeatCapacity[1].Cp) / rheology[1].Conductivity[1].k)
        end
        push!(Urms, Urms_it)
        push!(trms, t / seconds_per_Myr)
        # -------------------------------------------

        # interpolate fields from particles to centroids; the ghost cells keep the boundary conditions
        particle2centroid!(T_buffer, pT, particles; ghost_1 = false, ghost_2 = false, ghost_3 = false)
        @views thermal.T[2:(end - 1), 2:(end - 1)] .= T_buffer
        flow_bcs!(stokes, flow_bcs) # apply boundary conditions

        it += 1
        t += dt
    end

    return (; converged, trms, Urms, Nu_top, Nu_bot)
end
## END OF MAIN SCRIPT ----------------------------------------------------------------

@testset "Blankenbach 2D" begin
    nx, ny = 16, 16
    init_mpi = JustRelax.MPI.Initialized() ? false : true
    igg = IGG(init_global_grid(nx, ny, 1; init_MPI = init_mpi)...)
    (; converged, trms, Urms, Nu_top, Nu_bot) = @suppress main2D(igg; nx, ny, tmax = 6000.0)
    @test converged
    # Convection is statistically steady after 5000 Myr on this grid. Averaged over
    # 5000-6000 Myr, the 16 × 16 grid gives Vrms ≈ 42.76 (-0.2 %) and Nu ≈ 5.02 (+2.8 %)
    # against the steady state of Blankenbach et al. (1989); the average varies by
    # about 0.1 % with the random initial particle positions.
    window = 5000 .≤ trms .≤ 6000
    mean_window(x) = sum(x[window]) / count(window)
    @test mean_window(Urms) ≈ 42.864947 rtol = 1.0e-2
    @test mean_window(Nu_top) ≈ 4.884409 rtol = 3.5e-2
    # energy balance: no internal heating, so the heat flux through the top and bottom agree
    @test mean_window(Nu_top) ≈ mean_window(Nu_bot) rtol = 1.0e-2
end
