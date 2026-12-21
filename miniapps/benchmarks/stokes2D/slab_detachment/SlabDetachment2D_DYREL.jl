# Slab detachment benchmark of Schmalholz (2011, Earth Planet. Sci. Lett. 304, 45-54), solved
# with DYREL. A vertical slab of power-law lithosphere (n = 4) hangs from an 80 km thick plate in a
# linear viscous mantle and necks under its own weight. Setup after the ASPECT `slab_detachment`
# benchmark (Glerum et al., 2018, Solid Earth 9, 267-294): no slip on the sides, free slip at the
# top and bottom, viscosity limited to [1e21, 1e25] Pa s.
# The necking width, normalized by the initial slab width, is recorded against t/t_c with
# t_c = (4η0 / (Δρ g L))^n.
# Run with `julia --project=miniapps --startup-file=no <this file> [ny ...]`; each argument
# is one vertical resolution (default 66), nx = 1000/660 · ny.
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

using GeoParams, CairoMakie, Printf, Random

# Necking width of Schmalholz (2011) against t/t_c, digitized from Fig. 13 of Glerum et al. (2018)
const reference_t = [0.0, 0.04, 0.08, 0.12, 0.16, 0.2, 0.24, 0.28, 0.32, 0.36, 0.4, 0.44, 0.48, 0.52, 0.56, 0.6, 0.64, 0.68, 0.72, 0.76, 0.78, 0.8, 0.82, 0.84, 0.86, 0.88, 0.9, 0.92, 0.94, 0.96, 0.98]
const reference_w = [1.0, 0.982, 0.966, 0.946, 0.928, 0.909, 0.889, 0.869, 0.845, 0.82, 0.792, 0.762, 0.729, 0.692, 0.649, 0.601, 0.547, 0.481, 0.402, 0.31, 0.257, 0.205, 0.149, 0.098, 0.062, 0.04, 0.028, 0.022, 0.018, 0.013, 0.013]

# lithosphere: the plate above y = -h_plate and the slab |x - x_slab| ≤ w_slab/2 above y = -h_slab
function init_phases!(phases, particles, x_slab, w_slab, h_plate, h_slab)
    ni = size(phases)

    @parallel_indices (i, j) function _init_phases!(phases, px, py, index)
        @inbounds for ip in cellaxes(phases)
            @index(index[ip, i, j]) == 0 && continue
            x = @index px[ip, i, j]
            y = @index py[ip, i, j]
            in_plate = y > -h_plate
            in_slab = abs(x - x_slab) ≤ w_slab / 2 && y > -h_slab
            @index phases[ip, i, j] = in_plate || in_slab ? 2.0 : 1.0
        end
        return nothing
    end

    return @parallel (@idx ni) _init_phases!(phases, particles.coords..., particles.index)
end

@parallel_indices (i, j) function lithosphere_fraction!(f, ratios)
    f[i, j] = @index ratios[2, i, j]
    return nothing
end

# Minimum over the cell rows between y_bot and y_top of the lithosphere width ∑ᵢ fᵢⱼ dx
function necking_width(f, yc, dx, y_bot, y_top)
    rows = findall(y -> y_bot < y < y_top, yc)
    return minimum(j -> sum(@views f[:, j]) * dx, rows)
end

# t/t_c at which the width w(t) first drops to w_target, linearly interpolated
function crossing_time(t, w, w_target)
    k = findfirst(≤(w_target), w)
    isnothing(k) && return NaN
    k == 1 && return t[1]
    return t[k - 1] + (w_target - w[k - 1]) * (t[k] - t[k - 1]) / (w[k] - w[k - 1])
end

function slab_detachment(;
        ny = 66, nx = round(Int, ny * 1000 / 660), tmax = 1.0, ϵ = 1.0e-6, snapshots = (0.0, 0.5, 0.8),
        seed = 1, init_MPI = true, finalize_MPI = false, verbose = true,
    )
    lx, ly = 1000.0e3, 660.0e3
    ni = nx, ny
    li = lx, ly
    igg = IGG(init_global_grid(nx, ny, 1; init_MPI = init_MPI)...)
    grid = Geometry(ni, li; origin = (0.0, -ly))
    (; xci, xvi) = grid
    di = grid.di.center[1][1], grid.di.center[2][1]

    # Schmalholz (2011): η_eff = η0·εII^(1/n - 1); with εII = A·τII^n this is A = (2η0)^-n
    η0, n = 4.75e11, 4
    ρ_mantle, ρ_lithosphere, g = 3150.0, 3300.0, 9.81
    w_slab, h_plate, l_slab = 80.0e3, 80.0e3, 250.0e3
    t_c = (4η0 / ((ρ_lithosphere - ρ_mantle) * g * l_slab))^n
    rheology = (
        SetMaterialParams(;
            Phase = 1,
            Density = ConstantDensity(; ρ = ρ_mantle),
            Gravity = ConstantGravity(; g = g),
            CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0e21),)),
        ),
        SetMaterialParams(;
            Phase = 2,
            Density = ConstantDensity(; ρ = ρ_lithosphere),
            Gravity = ConstantGravity(; g = g),
            CompositeRheology = CompositeRheology(
                (DislocationCreep(; n = n, r = 0, A = (2η0)^-n, E = 0, V = 0, Apparatus = Invariant),)
            ),
        ),
    )
    viscosity_cutoff = (1.0e21, 1.0e25)

    # particles start at random positions within each cell
    Random.seed!(seed)
    nxcell, max_xcell, min_xcell = 25, 40, 15
    particles = init_particles(backend_JP, nxcell, max_xcell, min_xcell, grid.xi_vel...)
    pPhases, = init_cell_arrays(particles, Val(1))
    particle_args = (pPhases,)
    init_phases!(pPhases, particles, lx / 2, w_slab, h_plate, h_plate + l_slab)
    phase_ratios = PhaseRatios(backend_JP, length(rheology), ni)
    update_phase_ratios!(phase_ratios, particles, pPhases)

    stokes = StokesArrays(backend, ni)
    ρg = @zeros(ni...), @zeros(ni...)
    dt = 1.0e-3 * t_c
    args = (; T = @ones(ni .+ 2...), P = stokes.P, dt = dt)
    compute_ρg!(ρg[2], phase_ratios, rheology, args)
    compute_viscosity!(stokes, phase_ratios, args, rheology, viscosity_cutoff)

    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = false, right = false, top = true, bot = true),
        no_slip = (left = true, right = true, top = false, bot = false),
    )
    flow_bcs!(stokes, flow_bcs)
    update_halo!(@velocity(stokes)...)

    # a local penalty: with the global mean viscosity the pressure stalls at this viscosity contrast
    dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, dt; ϵ = ϵ, global_penalty = false)

    f = @zeros(ni...)
    yc = Array(xci[2])
    # rows from just below the plate to 30 km above the initial slab tip
    y_top, y_bot = -h_plate - di[2], -(h_plate + l_slab) + 30.0e3
    width() = (
        @parallel (@idx ni) lithosphere_fraction!(f, phase_ratios.center);
        necking_width(Array(f), yc, di[1], y_bot, y_top)
    )

    t = 0.0
    # normalized by the measured initial width, which particle sampling biases by up to a few %
    w0 = width()
    ts, ws, iters = [0.0], [1.0], Int[]
    pending = collect(snapshots)
    frames = []
    take_snapshot!() = push!(frames, (t / t_c, log10.(Array(stokes.viscosity.η)), Array(f)))

    t_wall = time()
    while t < tmax * t_c
        out = solve_DYREL!(
            stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, dt, igg;
            kwargs = (;
                verbose_PH = false,
                verbose_DR = false,
                iterMax = 100.0e3,
                total_iterMax = 500.0e3,
                viscosity_relaxation = 1.0e-1,
                anderson_PH = 3,
                viscosity_cutoff = viscosity_cutoff,
            )
        )
        out.converged || error("DYREL did not converge at t/t_c = $(t / t_c) (err = $(out.err), iter = $(out.iter))")
        push!(iters, out.iter)

        if !isempty(pending) && t / t_c ≥ pending[1]
            popfirst!(pending)
            take_snapshot!()
        end

        dt = min(0.5 * compute_dt(stokes, di), 0.02 * t_c)
        advection!(particles, RungeKutta2(), @velocity(stokes), dt)
        move_particles!(particles, particle_args)
        inject_particles_phase!(particles, pPhases, (), ())
        update_phase_ratios!(phase_ratios, particles, pPhases)
        t += dt

        push!(ts, t / t_c)
        push!(ws, width() / w0)
        verbose && @printf("step %4d  t/t_c = %.4f  width = %.4f  max |Vy| = %.4e  DYREL iterations = %d  wall time = %.0f s\n", length(iters), ts[end], ws[end], maximum(abs, stokes.V.Vy), out.iter, time() - t_wall)
        verbose && flush(stdout)
    end
    isempty(pending) || take_snapshot!()

    finalize_global_grid(; finalize_MPI = finalize_MPI)
    return (; t = ts, w = ws, w0, iters, frames, xci = Array.(xci), t_c)
end

function plot_fields(r, path)
    fig = Figure(size = (1200, 330))
    x, y = r.xci[1] ./ 1.0e3, r.xci[2] ./ 1.0e3
    for (k, (tnd, logη, f)) in enumerate(r.frames)
        ax = Axis(fig[1, k]; aspect = DataAspect(), title = @sprintf("t/t_c = %.2f", tnd), xlabel = "x [km]", ylabel = k == 1 ? "y [km]" : "", xticks = 0:250:750)
        k > 1 && hideydecorations!(ax; grid = false)
        h = heatmap!(ax, x, y, logη; colormap = :batlow, colorrange = (21, 25))
        contour!(ax, x, y, f; levels = [0.5], color = :white, linewidth = 1)
        k == length(r.frames) && Colorbar(fig[1, k + 1], h; label = "log₁₀ η [Pa s]")
    end
    save(path, fig)
    return fig
end

function plot_width(results, labels, path)
    fig = Figure(size = (700, 450))
    ax = Axis(fig[1, 1]; xlabel = "t / t_c", ylabel = "necking width / initial width")
    lines!(ax, reference_t, reference_w; color = :black, linewidth = 3, label = "Schmalholz (2011)")
    for (r, label) in zip(results, labels)
        lines!(ax, r.t, r.w; label = label)
    end
    xlims!(ax, 0, 1)
    ylims!(ax, 0, 1.05)
    axislegend(ax; position = :lb)
    save(path, fig)
    return fig
end

if abspath(PROGRAM_FILE) == @__FILE__
    nys = isempty(ARGS) ? [66] : parse.(Int, ARGS)
    figdir = "SlabDetachment2D_DYREL"
    take(figdir)
    results = map(nys) do ny
        r = slab_detachment(; ny, init_MPI = !JustRelax.MPI.Initialized())
        open(joinpath(figdir, "width_$(ny).txt"), "w") do io
            foreach((t, w) -> println(io, t, " ", w), r.t, r.w)
        end
        @printf(
            "ny = %d: t/t_c at width 0.5, 0.2, 0.1 = %.3f %.3f %.3f (reference %.3f %.3f %.3f)\n", ny,
            crossing_time(r.t, r.w, 0.5), crossing_time(r.t, r.w, 0.2), crossing_time(r.t, r.w, 0.1),
            crossing_time(reference_t, reference_w, 0.5), crossing_time(reference_t, reference_w, 0.2),
            crossing_time(reference_t, reference_w, 0.1)
        )
        @printf("initial width / slab width = %.4f\n", r.w0 / 80.0e3)
        @printf("DYREL iterations per step: min %d, median %d, max %d\n", minimum(r.iters), sort(r.iters)[cld(end, 2)], maximum(r.iters))
        r
    end
    plot_fields(results[end], joinpath(figdir, "fields.png"))
    plot_width(results, ["$(round(Int, 1000 / 660 * ny)) × $ny" for ny in nys], joinpath(figdir, "width.png"))
end
