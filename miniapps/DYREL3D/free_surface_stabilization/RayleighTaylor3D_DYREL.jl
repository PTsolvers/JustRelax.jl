const isCUDA = false

@static if isCUDA
    using CUDA
end

using JustRelax, JustRelax.JustRelax3D

const backend = @static if isCUDA
    JustRelax.CUDABackend # Options: CPUBackend, CUDABackend, AMDGPUBackend
else
    JustRelax.CPUBackend # Options: CPUBackend, CUDABackend, AMDGPUBackend
end

using ParallelStencil, ParallelStencil.FiniteDifferences3D

# The array backend_JP and the ParallelStencil backend_JP have to be the same one: `@zeros` allocates
# through ParallelStencil, and those arrays are handed to kernels alongside the `StokesArrays`.
@static if isCUDA
    @init_parallel_stencil(CUDA, Float64, 3)
else
    @init_parallel_stencil(Threads, Float64, 3)
end

using JustPIC
const backend_JP = @static if isCUDA
    CUDA.CUDABackend
else
    JustPIC.CPU
end

# Load script dependencies
using LinearAlgebra, GeoParams, CairoMakie

import ParallelStencil.INDICES
const idx_k = INDICES[3]
macro all_k(A)
    return esc(:($A[$idx_k]))
end

# Initial pressure profile - not accurate
@parallel function init_P!(P, ρg, z)
    @all(P) = abs(@all(ρg) * @all_k(z)) * <(@all_k(z), 0.0)
    return nothing
end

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

## BEGIN OF MAIN SCRIPT --------------------------------------------------------------
function main(igg, nx, ny, nz; figdir = "RayleighTaylor3D_DYREL")

    # Physical domain ------------------------------------
    thick_air = 100.0e3             # thickness of sticky air layer
    lz = 500.0e3 + thick_air # domain length in z
    lx = ly = 500.0e3        # domain length in x and y
    ni = nx, ny, nz          # number of cells
    li = lx, ly, lz          # domain length in x-, y- and z-
    di = @. li / ni          # grid step in x-, y- and z-
    origin = 0.0, 0.0, -lz   # origin coordinates
    grid = Geometry(ni, li; origin = origin)
    (; xci, xvi) = grid # nodes at the center and vertices of the cells
    # ----------------------------------------------------

    # Physical properties using GeoParams ----------------
    rheology = (
        # Name              = "Air",
        SetMaterialParams(;
            Phase = 1,
            Density = ConstantDensity(; ρ = 1.0e0),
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
    # temperature
    pT, pPhases = init_cell_arrays(particles, Val(2))
    particle_args = (pT, pPhases)
    A = 5.0e3    # Amplitude of the anomaly
    phase_ratios = PhaseRatios(backend_JP, length(rheology), ni)
    init_phases!(pPhases, particles, A, lx, ly)
    update_phase_ratios!(phase_ratios, particles, pPhases)
    # ----------------------------------------------------

    # STOKES ---------------------------------------------
    # Allocate arrays needed for every Stokes problem
    stokes = StokesArrays(backend, ni)
    # ----------------------------------------------------

    # TEMPERATURE PROFILE --------------------------------
    thermal = ThermalArrays(backend, ni)
    # ----------------------------------------------------

    # Buoyancy forces & rheology
    ρg = @zeros(ni...), @zeros(ni...), @zeros(ni...)
    args = (; T = thermal.T, P = stokes.P, dt = Inf)
    compute_ρg!(ρg[3], phase_ratios, rheology, args)
    @parallel init_P!(stokes.P, ρg[3], xci[3])
    compute_viscosity!(stokes, phase_ratios, args, rheology, (-Inf, Inf))

    # Boundary conditions
    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = true, right = true, front = true, back = true, top = true, bot = false),
        no_slip = (left = false, right = false, front = false, back = false, top = false, bot = true),
        free_surface = true,
    )

    Vx_v = @zeros(ni .+ 1...)
    Vy_v = @zeros(ni .+ 1...)
    Vz_v = @zeros(ni .+ 1...)

    take(figdir)

    # Time loop
    t, it = 0.0, 0
    dt = 10.0e3 * (3600 * 24 * 365.25)
    dt_max = 25.0e3 * (3600 * 24 * 365.25)

    dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, dt; ϵ = 1.0e-6, γfact = 110)

    while it < 20 # 100
        # Stokes solver ----------------
        solve_DYREL!(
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
                iterMax = 250.0e3,
                nout = 100,
                rel_drop = 0.75,
                λ_relaxation_PH = 1,
                λ_relaxation_DR = 1,
                viscosity_relaxation = 1.0e-2,
                linear_viscosity = true,
                free_surface = true,
                verbose_PH = true,
                verbose_DR = false,
                viscosity_cutoff = (-Inf, Inf),
            )
        )
        dt = compute_dt(stokes, di, dt_max)
        # ------------------------------

        # Advection --------------------
        # advect particles in space
        advection!(particles, RungeKutta2(), @velocity(stokes), dt)
        # advect particles in memory
        move_particles!(particles, particle_args)
        # check if we need to inject particles
        inject_particles_phase!(particles, pPhases, (), ())
        # update phase ratios
        update_phase_ratios!(phase_ratios, particles, pPhases)

        @show it += 1
        t += dt

        if it == 1 || rem(it, 10) == 0
            velocity2vertex!(Vx_v, Vy_v, Vz_v, @velocity(stokes)...)
            nt = 2
            j = ny ÷ 2
            Vx_s = Array(Vx_v)[1:nt:(end - 1), j, 1:nt:(end - 1)]
            Vz_s = Array(Vz_v)[1:nt:(end - 1), j, 1:nt:(end - 1)]
            println("Plotting...")
            fig = Figure(size = (900, 900), title = "t = $t")
            ax = Axis(fig[1, 1], aspect = DataAspect(), title = "y = $(round(xci[2][j] / 1.0e3; digits = 1)) km, t=$(round.(t / (1.0e3 * 3600 * 24 * 365.25); digits = 3)) Kyrs")
            heatmap!(ax, xci[1] .* 1.0e-3, xci[3] .* 1.0e-3, Array(ρg[3])[:, j, :], colormap = :vikO)
            arrows2d!(
                ax,
                xvi[1][1:nt:(end - 1)] ./ 1.0e3, xvi[3][1:nt:(end - 1)] ./ 1.0e3, Vx_s, Vz_s,
                lengthscale = 25 / max(maximum(abs, Vx_s), maximum(abs, Vz_s)),
                color = :white,
            )
            fig
            save(joinpath(figdir, "$(it).png"), fig)
            println("... figure saved.")

        end
    end
    return nothing
end

## END OF MAIN SCRIPT ----------------------------------------------------------------

# (Path)/folder where output data and figures are stored
n = 32
nx = ny = nz = n
igg = if !(JustRelax.MPI.Initialized()) # initialize (or not) MPI grid
    IGG(init_global_grid(nx, ny, nz; init_MPI = true)...)
else
    igg
end

main(igg, nx, ny, nz; figdir = "RayleighTaylor3D_DYREL")
