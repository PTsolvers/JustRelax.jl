# Crameri et al. (2012, Geophys. J. Int. 189, 38-54), cases 1 and 2, solved with variational DYREL and
# a marker-chain free surface. Both have a 100 km thick stiff lid over a weaker mantle.
# Case 1: a 7 km cosine topography relaxes as h(t) = 7 km · exp(-t / 14825 yr).
# Case 2: a buoyant blob, 50 km in radius, rises below a flat lid and lifts the surface.
# Run with `julia --project=miniapps --startup-file=no <this file> [case]`.
# Select the backend with ENV["JULIA_JUSTRELAX_BACKEND"] (CPU, CUDA or AMDGPU).

const backend_name = get(ENV, "JULIA_JUSTRELAX_BACKEND", "CPU")
@static if backend_name == "CUDA"
    using CUDA
elseif backend_name == "AMDGPU"
    using AMDGPU
end

using JustRelax, JustRelax.JustRelax2D

const backend = @static if backend_name == "CUDA"
    JustRelax.CUDABackend # Options: CPUBackend, CUDABackend, AMDGPUBackend
elseif backend_name == "AMDGPU"
    JustRelax.AMDGPUBackend
else
    JustRelax.CPUBackend
end

using ParallelStencil, ParallelStencil.FiniteDifferences2D

@static if backend_name == "CUDA"
    @init_parallel_stencil(CUDA, Float64, 2)
elseif backend_name == "AMDGPU"
    @init_parallel_stencil(AMDGPU, Float64, 2)
else
    @init_parallel_stencil(Threads, Float64, 2)
end

using JustPIC
const backend_JP = @static if backend_name == "CUDA"
    CUDA.CUDABackend
elseif backend_name == "AMDGPU"
    AMDGPU.ROCBackend
else
    JustPIC.CPU
end

using GeoParams, CairoMakie

const kyr = 1.0e3 * 365.25 * 3600 * 24

topography_solution(t) = 7.0e3 * exp(-t / (14.825 * kyr))

# Case 2, maximum topography [m] of the free-surface codes of Crameri et al. (2012): the sample
# nearest to each time in the curves distributed with ASPECT (benchmarks/crameri_et_al/case_2)
const case2_times = [0.2, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0] .* 1.0e3 # kyr
const case2_published = (
    UNDERWORLD = [224, 287, 342, 506, 730, 814, 803],
    SULEC = [224, 286, 341, 506, 735, 834, 823],
    MILAMIN_VEP = [223, 284, 337, 515, 748, 838, 832],
)

# 1: air, 2: lid, 3: mantle, 4: blob of radius `r_blob`; `surface` holds the elevation at the cell vertices
function init_phases!(phases, particles, surface, x0, dx, r_blob)
    ni = size(phases)

    @parallel_indices (i, j) function _init_phases!(phases, px, py, index, surface, x0, dx, r_blob)
        @inbounds for ip in cellaxes(phases)
            @index(index[ip, i, j]) == 0 && continue

            x = @index px[ip, i, j]
            y = @index py[ip, i, j]
            ω = (x - x0) / dx - (i - 1)
            h = surface[i] * (1 - ω) + surface[i + 1] * ω
            @index phases[ip, i, j] = y > h ? 1.0 : (y > -100.0e3 ? 2.0 : 3.0)
            (x - 1400.0e3)^2 + (y + 400.0e3)^2 < r_blob^2 && (@index phases[ip, i, j] = 4.0)
        end
        return nothing
    end

    return @parallel (@idx ni) _init_phases!(phases, particles.coords..., particles.index, surface, x0, dx, r_blob)
end

# Returns the times [yr] and the maximum topography [m].
function main(
        igg; case = 1, nx = 128, ny = 64, dt = (case == 1 ? 1.0 : 100.0) * kyr,
        ttot = (case == 1 ? 100.0 : 2.0e4) * kyr, figdir = "Crameri2012_case$(case)"
    )

    # Physical domain: 700 km of rock below y = 0 and 100 km of air above
    thick_air = 100.0e3
    li = lx, ly = 2800.0e3, 700.0e3 + thick_air
    ni = nx, ny
    di = @. li / ni
    origin = 0.0, -700.0e3
    grid = Geometry(ni, li; origin = origin)
    (; xci, xvi) = grid
    grid_vxi = velocity_grids(xci, xvi, di)

    # Physical properties using GeoParams ----------------
    material(phase, ρ, η) = SetMaterialParams(;
        Phase = phase,
        Density = ConstantDensity(; ρ = ρ),
        CompositeRheology = CompositeRheology((LinearViscous(; η = η),)),
        Gravity = ConstantGravity(; g = 10.0),
    )
    rheology = (material(1, 0.0, 1.0e18), material(2, 3.3e3, 1.0e23), material(3, 3.3e3, 1.0e21), material(4, 3.2e3, 1.0e20))
    air_phase = 1

    # Free surface and particles -------------------------
    surface = PTArray(backend)([(case == 1) * 7.0e3 * cos(2π * x / lx) for x in xvi[1]])
    chain = init_markerchain(backend_JP, 100, 15, 200, xvi[1], surface)

    particles = init_particles(backend_JP, 60, 80, 40, grid.xi_vel...)
    pPhases, = init_cell_arrays(particles, Val(1))
    phase_ratios = PhaseRatios(backend_JP, length(rheology), ni)
    init_phases!(pPhases, particles, surface, origin[1], di[1], case == 2 ? 50.0e3 : 0.0)
    update_phase_ratios!(phase_ratios, particles, pPhases)

    ϕ = RockRatio(backend, ni)
    compute_rock_fraction!(ϕ, chain, xvi, di)

    # STOKES ---------------------------------------------
    stokes = StokesArrays(backend, ni)
    ρg = @zeros(ni...), @zeros(ni...)
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt = dt)
    viscosity_cutoff = (-Inf, Inf)
    compute_ρg!(ρg[2], phase_ratios, rheology, args; air_phase)
    compute_lithostatic_pressure!(stokes.P, ρg[2] .* ϕ.center, di[2], igg)
    @. stokes.P = ifelse(ϕ.center > 0, stokes.P / ϕ.center, 0)
    compute_viscosity!(stokes, phase_ratios, args, rheology, viscosity_cutoff; air_phase)

    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = true, right = true, top = true, bot = false),
        no_slip = (left = false, right = false, top = false, bot = true),
    )
    flow_bcs!(stokes, flow_bcs)
    update_halo!(@velocity(stokes)...)

    dyrel = DYREL(backend, stokes, rheology, phase_ratios, ϕ, grid.di, dt; ϵ = 1.0e-6)

    # Time loop ------------------------------------------
    times, topography = [0.0], [maximum(chain.h_vertices)]
    for it in 1:round(Int, ttot / dt)
        result = solve_VariationalDYREL!(
            stokes, ρg, dyrel, flow_bcs, phase_ratios, ϕ, rheology, args, grid, dt, igg;
            kwargs = (;
                air_phase,
                verbose_PH = false,
                verbose_DR = false,
                iterMax = 150.0e3,
                total_iterMax = 150.0e3,
                free_surface = true,
                linear_viscosity = true,
                viscosity_cutoff,
            ),
        )
        result.converged || error("Variational DYREL did not converge (err = $(result.err))")

        advection_MQS!(particles, RungeKutta2(), @velocity(stokes), dt)
        move_particles!(particles, (pPhases,))
        semilagrangian_advection_markerchain!(chain, RungeKutta2(), @velocity(stokes), grid_vxi, xvi, dt)
        update_phases_given_markerchain!(pPhases, chain, particles, origin, di, air_phase)
        inject_particles_phase!(particles, pPhases, (), ())
        update_phase_ratios!(phase_ratios, particles, pPhases)
        compute_rock_fraction!(ϕ, chain, xvi, di)

        push!(times, it * dt)
        push!(topography, maximum(chain.h_vertices))
        rem(it, 10) == 0 && println("t = $(it * dt / kyr) kyr: h = $(topography[end]) m")
    end

    if !isnothing(figdir)
        take(figdir)
        fig = Figure(size = (800, 600))
        ax = Axis(fig[1, 1]; xlabel = "t [kyr]", ylabel = "maximum topography [km]")
        case == 1 && lines!(ax, times ./ kyr, topography_solution.(times) ./ 1.0e3; label = "analytical", linewidth = 3, color = :black)
        if case == 1
            scatter!(ax, times ./ kyr, topography ./ 1.0e3; label = "variational DYREL")
        else
            lines!(ax, times ./ kyr, topography ./ 1.0e3; label = "variational DYREL", linewidth = 3, color = :black)
            for (name, h) in pairs(case2_published)
                scatter!(ax, case2_times, h ./ 1.0e3; label = string(name), markersize = 12)
            end
        end
        axislegend(ax; position = case == 1 ? :rt : :rb)
        save(joinpath(figdir, "Crameri2012_case$(case).png"), fig)

        # Vertical velocity and free surface at the final time
        fig = Figure(size = (1000, 400))
        ax = Axis(fig[1, 1]; aspect = DataAspect(), xlabel = "x [km]", ylabel = "y [km]", title = "t = $(round(times[end] / (1.0e3 * kyr); digits = 2)) Myr")
        Vy = Array(stokes.V.Vy) .* (100 * 365.25 * 3600 * 24)
        hm = heatmap!(ax, grid_vxi[2][1] ./ 1.0e3, grid_vxi[2][2] ./ 1.0e3, Vy; colormap = :vik, colorrange = (-1, 1) .* maximum(abs, Vy))
        lines!(ax, xvi[1] ./ 1.0e3, Array(chain.h_vertices) ./ 1.0e3; color = :black, linewidth = 2)
        Colorbar(fig[1, 2], hm; label = "Vy [cm/yr]")
        save(joinpath(figdir, "Crameri2012_case$(case)_field.png"), fig)
    end

    return times ./ (1.0e-3 * kyr), topography
end

if abspath(PROGRAM_FILE) == @__FILE__
    nx, ny = 128, 64
    igg = IGG(init_global_grid(nx, ny, 1; init_MPI = true)...)
    main(igg; case = parse(Int, get(ARGS, 1, "1")), nx = nx, ny = ny)
end
