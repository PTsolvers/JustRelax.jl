const isCUDA = false
# const isCUDA = true

@static if isCUDA
    using CUDA
end

using JustRelax, JustRelax.JustRelax3D, JustRelax.DataIO

const backend = @static if isCUDA
    JustRelax.CUDABackend # Options: CPUBackend, CUDABackend, AMDGPUBackend
else
    JustRelax.CPUBackend # Options: CPUBackend, CUDABackend, AMDGPUBackend
end

using ParallelStencil, ParallelStencil.FiniteDifferences3D

@static if isCUDA
    @init_parallel_stencil(CUDA, Float64, 3)
else
    @init_parallel_stencil(Threads, Float64, 3)
end

using JustPIC
const backend_JP = @static if isCUDA
    CUDA.CUDABackend # Options: JustPIC.CPU, CUDA.CUDABackend, AMDGPU.ROCBackend
else
    JustPIC.CPU # Options: JustPIC.CPU, CUDA.CUDABackend, AMDGPU.ROCBackend
end

# Load script dependencies
using GeoParams
using CairoMakie

function init_phases!(phases, particles, A, lx, ly)
    ni = size(phases)

    @parallel_indices (i, j, k) function init_phases!(phases, px, py, pz, index, A, lx, ly)

        f(x, y) = A * sin(π * x / lx) * sin(π * y / ly)

        @inbounds for ip in cellaxes(phases)
            # quick escape
            @index(index[ip, i, j, k]) == 0 && continue

            x = @index px[ip, i, j, k]
            y = @index py[ip, i, j, k]
            depth = -(@index pz[ip, i, j, k])
            @index phases[ip, i, j, k] = 2.0

            if 0.0e0 ≤ depth ≤ 100.0e3
                @index phases[ip, i, j, k] = 1.0

            elseif depth > (-f(x, y) + (200.0e3 - A))
                @index phases[ip, i, j, k] = 3.0

            end

        end
        return nothing
    end

    return @parallel (@idx ni) init_phases!(phases, particles.coords..., particles.index, A, lx, ly)
end
## END OF HELPER FUNCTION ------------------------------------------------------------

n = 32
nx = ny = nz = n
igg = if !(JustRelax.MPI.Initialized()) # initialize (or not) MPI grid
    IGG(init_global_grid(nx, ny, nz; init_MPI = true)...)
else
    igg
end

## BEGIN OF MAIN SCRIPT --------------------------------------------------------------
function main(igg, nx, ny, nz)

    # Physical domain ------------------------------------
    thick_air = 100.0e3             # thickness of sticky air layer
    lz = 500.0e3 + thick_air # domain length in z
    lx = ly = 500.0e3        # domain length in x and y
    ni = nx, ny, nz          # number of cells
    li = lx, ly, lz          # domain length in x-, y- and z-
    di = @. li / ni          # grid step in x-, y- and z-
    origin = 0.0, 0.0, -lz
    grid = Geometry(ni, li; origin = origin)
    (; xci, xvi) = grid # nodes at the center and vertices of the cells
    # ----------------------------------------------------

    # Physical properties using GeoParams ----------------
    rheology = (
        # Name              = "Air",
        SetMaterialParams(;
            Phase = 1,
            Density = ConstantDensity(; ρ = 0.0e0),
            CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0e16),)),
            Gravity = ConstantGravity(; g = 9.81),
        ),
        # Name              = "Crust",
        SetMaterialParams(;
            Phase = 2,
            Density = ConstantDensity(; ρ = 3.3e3),
            CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0e21),)),
            Gravity = ConstantGravity(; g = 9.81),
        ),
        # Name              = "Mantle",
        SetMaterialParams(;
            Phase = 3,
            Density = ConstantDensity(; ρ = 3.2e3),
            CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0e20),)),
            Gravity = ConstantGravity(; g = 9.81),
        ),
    )
    # ----------------------------------------------------

    # Initialize particles -------------------------------
    nxcell, max_xcell, min_xcell = 40, 80, 20
    particles = init_particles(
        backend_JP, nxcell, max_xcell, min_xcell, grid.xi_vel...
    )
    pPhases, = init_cell_arrays(particles, Val(1))
    particle_args = (pPhases,)

    A = 5.0e3    # Amplitude of the interface perturbation
    phase_ratios = PhaseRatios(backend_JP, length(rheology), ni)
    init_phases!(pPhases, particles, A, lx, ly)
    update_phase_ratios!(phase_ratios, particles, pPhases)
    # ----------------------------------------------------

    # Initialize marker surface --------------------------
    air_phase = 1
    initial_elevation = -100.0e3
    surf = init_marker_surface(backend_JP, xvi[1], xvi[2], initial_elevation)
    # ----------------------------------------------------

    # RockRatios
    ϕ = RockRatio(backend, ni)
    compute_rock_fraction!(ϕ, surf, xvi, di)

    # STOKES ---------------------------------------------
    stokes = StokesArrays(backend, ni)
    # ----------------------------------------------------

    # TEMPERATURE PROFILE --------------------------------
    thermal = ThermalArrays(backend, ni)
    # ----------------------------------------------------

    # Buoyancy forces & rheology
    ρg = @zeros(ni...), @zeros(ni...), @zeros(ni...)
    args = (; T = thermal.T, P = stokes.P, dt = Inf)
    compute_ρg!(ρg[3], phase_ratios, rheology, args; air_phase)
    ρg_rock = ρg[3] .* ϕ.center
    compute_lithostatic_pressure!(stokes.P, ρg_rock, di[3], igg)
    @. stokes.P = ifelse(ϕ.center > 0, stokes.P / ϕ.center, 0)
    viscosity_cutoff = (-Inf, Inf)
    compute_viscosity!(stokes, phase_ratios, args, rheology, viscosity_cutoff; air_phase = air_phase)

    # Boundary conditions
    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = true, right = true, front = true, back = true, top = true, bot = false),
        no_slip = (left = false, right = false, front = false, back = false, top = false, bot = true),
        free_surface = false,
    )

    Vx_v = @zeros(ni .+ 1...)
    Vy_v = @zeros(ni .+ 1...)
    Vz_v = @zeros(ni .+ 1...)

    figdir = "RayleighTaylor3D_VariationalDYREL"
    take(figdir)

    # Time loop
    t, it = 0.0, 0
    dt = 10.0e3 * (3600 * 24 * 365.25)
    dt_max = 50.0e3 * (3600 * 24 * 365.25)
    dyrel = DYREL(backend, stokes, rheology, phase_ratios, ϕ, grid.di, dt; ϵ = 1.0e-6)

    while it < 200

        # Stokes solver ----------------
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
                iterMax = 150.0e3,
                total_iterMax = 150.0e3,
                viscosity_relaxation = 1.0e-2,
                nout = 2.0e3,
                free_surface = true,
                viscosity_cutoff = viscosity_cutoff,
            ),
        )
        result.converged || error("Variational DYREL did not converge (err=$(result.err))")
        dt = compute_dt(stokes, di, dt_max)
        println("dt = $(round(dt / (3600 * 24 * 365.25); digits = 3)) yrs")
        # ------------------------------

        # Advection --------------------
        # advect particles in space
        advection_MQS!(particles, RungeKutta2(), @velocity(stokes), dt)
        # advect particles in memory
        move_particles!(particles, particle_args)

        # Apply the updated surface before replenishing particles.
        advect_marker_surface!(surf, @velocity(stokes), grid.xi_vel, dt)
        update_phases_given_markersurface!(pPhases, surf, particles, air_phase)

        # check if we need to inject particles
        inject_particles_phase!(particles, pPhases, (), ())

        # update phase ratios
        update_phase_ratios!(phase_ratios, particles, pPhases)
        compute_rock_fraction!(ϕ, surf, xvi, di)

        @show it += 1
        t += dt

        if it == 1 || rem(it, 2) == 0
            velocity2vertex!(Vx_v, Vy_v, Vz_v, @velocity(stokes)...)
            nt = 2
            j = ny ÷ 2
            Vx_s = Array(Vx_v)[1:nt:(end - 1), j, 1:nt:(end - 1)]
            Vz_s = Array(Vz_v)[1:nt:(end - 1), j, 1:nt:(end - 1)]
            fig = Figure(size = (1400, 650))
            ax1 = Axis(fig[1, 1], aspect = DataAspect(), title = "ρg at y = $(round(xci[2][j] / 1.0e3; digits = 1)) km, t = $(round(t / (1.0e3 * 3600 * 24 * 365.25); digits = 3)) kyr", xlabel = "x [km]", ylabel = "z [km]")
            ax2 = Axis(fig[1, 3], aspect = DataAspect(), title = "Surface topography [km]", xlabel = "x [km]", ylabel = "y [km]")
            h1 = heatmap!(ax1, xci[1] ./ 1.0e3, xci[3] ./ 1.0e3, Array(ρg[3])[:, j, :], colormap = :grayC)
            arrows2d!(
                ax1,
                xvi[1][1:nt:(end - 1)] ./ 1.0e3, xvi[3][1:nt:(end - 1)] ./ 1.0e3, Vx_s, Vz_s,
                lengthscale = 25 / max(maximum(abs, Vx_s), maximum(abs, Vz_s)),
                color = :red,
            )
            h2 = heatmap!(ax2, xvi[1] ./ 1.0e3, xvi[2] ./ 1.0e3, Array(surf.topo) ./ 1.0e3, colormap = :batlow)
            Colorbar(fig[1, 2], h1)
            Colorbar(fig[1, 4], h2)
            save(joinpath(figdir, "$(it).png"), fig)
        end
    end
    return nothing
end

## END OF MAIN SCRIPT ----------------------------------------------------------------
main(igg, nx, ny, nz)
