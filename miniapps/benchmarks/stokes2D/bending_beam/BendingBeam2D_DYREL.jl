# Viscoelastic bending beam benchmark of Keller et al. (2013, Geophys. J. Int. 195, 1406-1422,
# appendix B.2.3), in the form of the ASPECT `viscoelastic_bending_beam` benchmark, solved with
# DYREL. A dense viscoelastic beam (η = 1e24 Pa s, G = 1e10 Pa) clamped to the left wall of a
# 7.5 km × 5 km box bends under gravity inside a light viscous fluid (η = 1e18 Pa s). Gravity
# is switched off at 50 kyr and the beam recovers its elastic deflection.
# Phases and stresses are carried by particles; the stresses are advected and rotated with them.
# The vertical displacement of a passive marker at the beam tip is recorded against time and
# compared with the static deflection of an elastic cantilever.
# Run with `julia --project=miniapps --startup-file=no <this file> [ny]` (default ny = 50,
# nx = 1.5 ny). Select the backend with ENV["JULIA_JUSTRELAX_BACKEND"] (CPU, CUDA or AMDGPU).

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

const yr = 365.25 * 24 * 3600

# beam: x ≤ L, y_bot ≤ y ≤ y_bot + h
function init_phases!(phases, particles, L, y_bot, h)
    ni = size(phases)

    @parallel_indices (i, j) function _init_phases!(phases, px, py, index)
        @inbounds for ip in cellaxes(phases)
            @index(index[ip, i, j]) == 0 && continue
            x = @index px[ip, i, j]
            y = @index py[ip, i, j]
            @index phases[ip, i, j] = x ≤ L && y_bot ≤ y ≤ y_bot + h ? 2.0 : 1.0
        end
        return nothing
    end

    return @parallel (@idx ni) _init_phases!(phases, particles.coords..., particles.index)
end

@parallel_indices (i, j) function beam_fraction!(f, ratios)
    f[i, j] = @index ratios[2, i, j]
    return nothing
end

function rheologies(; g, ρ_fluid, ρ_beam, η_fluid, η_beam, G_fluid, G_beam, ν)
    phase(id, ρ, η, G) = (
        el = ConstantElasticity(; G = G, ν = ν);
        SetMaterialParams(;
            Phase = id,
            Density = ConstantDensity(; ρ = ρ),
            Gravity = ConstantGravity(; g = g),
            CompositeRheology = CompositeRheology((LinearViscous(; η = η), el)),
            Elasticity = el,
        )
    )
    return (phase(1, ρ_fluid, η_fluid, G_fluid), phase(2, ρ_beam, η_beam, G_beam))
end

# Tip deflection of a clamped beam under the uniform load q, with the plane-strain modulus
# E' = 2G/(1 - ν) and Timoshenko shear correction (κ = 5/6)
function elastic_tip_deflection(q, L, h, G, ν)
    I = h^3 / 12
    return q * L^4 / (8 * (2G / (1 - ν)) * I) + q * L^2 / (2 * (5 / 6) * G * h)
end

function bending_beam(;
        ny = 50, nx = round(Int, 1.5ny), t_off = 50.0e3 * yr, tmax = 500.0e3 * yr,
        dt_max = 5.0e3 * yr, dt0 = 10.0 * yr, CFL = 0.5, ϵ = 1.0e-5, snapshot_times = (50.0e3 * yr, 150.0e3 * yr),
        seed = 1, init_MPI = true, finalize_MPI = false, verbose = true,
    )
    lx, ly = 7.5e3, 5.0e3
    ni = nx, ny
    li = lx, ly
    igg = IGG(init_global_grid(nx, ny, 1; init_MPI = init_MPI)...)
    grid = Geometry(ni, li; origin = (0.0, 0.0))
    (; xci, xvi) = grid
    di = grid.di.center[1][1], grid.di.center[2][1]

    L, h, y_beam = 4.5e3, 0.5e3, 2.5e3
    params = (; ρ_fluid = 2800.0, ρ_beam = 3300.0, η_fluid = 1.0e18, η_beam = 1.0e24, G_fluid = 1.0e11, G_beam = 1.0e10, ν = 0.49)
    rheology_on = rheologies(; g = 10.0, params...)
    rheology_off = rheologies(; g = 0.0, params...)
    viscosity_cutoff = (1.0e17, 1.0e25)

    # particles start at random positions within each cell
    Random.seed!(seed)
    nxcell, max_xcell, min_xcell = 25, 40, 15
    particles = init_particles(backend_JP, nxcell, max_xcell, min_xcell, grid.xi_vel...)
    pPhases, = init_cell_arrays(particles, Val(1))
    pτ = StressParticles(particles)
    particle_args = (pPhases, unwrap(pτ)...)
    init_phases!(pPhases, particles, L, y_beam, h)
    phase_ratios = PhaseRatios(backend_JP, length(rheology_on), ni)
    update_phase_ratios!(phase_ratios, particles, pPhases)

    # passive marker on the beam axis at the tip
    tip = init_passive_markers(backend_JP, (PTArray(backend)([L]), PTArray(backend)([y_beam + h / 2])))
    tip_y0 = y_beam + h / 2

    stokes = StokesArrays(backend, ni)
    ρg = @zeros(ni...), @zeros(ni...)
    dt = dt0
    args = (; T = @ones(ni .+ 2...), P = stokes.P, dt = dt)
    compute_ρg!(ρg[2], phase_ratios, rheology_on, args)
    compute_viscosity!(stokes, phase_ratios, args, rheology_on, viscosity_cutoff)

    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = false, right = true, top = true, bot = true),
        no_slip = (left = true, right = false, top = false, bot = false),
    )
    flow_bcs!(stokes, flow_bcs)
    update_halo!(@velocity(stokes)...)

    dyrel = DYREL(backend, stokes, rheology_on, phase_ratios, grid.di, dt; ϵ = ϵ)

    f = @zeros(ni...)
    pending = collect(snapshot_times)
    frames = []
    take_snapshot!(t) = (
        tensor_invariant!(stokes.τ);
        @parallel (@idx ni) beam_fraction!(f, phase_ratios.center);
        push!(frames, (t / (1.0e3 * yr), Array(stokes.τ.xx), Array(f)))
    )

    t = 0.0
    ts, ws, iters = [0.0], [0.0], Int[]
    t_wall = time()
    while t < tmax * (1 - 1.0e-12)
        loaded = t < t_off * (1 - 1.0e-12)
        dt = min(dt, (loaded ? t_off : tmax) - t)
        args = (; T = args.T, P = stokes.P, dt = dt)
        out = solve_DYREL!(
            stokes, ρg, dyrel, flow_bcs, phase_ratios, loaded ? rheology_on : rheology_off, args, grid, dt, igg;
            kwargs = (;
                verbose_PH = false,
                verbose_DR = false,
                iterMax = 100.0e3,
                total_iterMax = 500.0e3,
                anderson_PH = 3,
                viscosity_cutoff = viscosity_cutoff,
            )
        )
        out.converged || error("DYREL did not converge at t = $(t / yr) yr (err = $(out.err), iter = $(out.iter))")
        push!(iters, out.iter)

        rotate_stress!(pτ, stokes, particles, dt)
        advection!(particles, RungeKutta2(), @velocity(stokes), dt)
        advection!(tip, RungeKutta2(), @velocity(stokes), grid.xi_vel, dt)
        move_particles!(particles, particle_args)
        inject_particles_phase!(
            particles, pPhases,
            (pτ.τ_normal[1], pτ.τ_normal[2], pτ.τ_shear[1], pτ.ω[1]),
            (stokes.τ.xx, stokes.τ.yy, stokes.τ.xy, stokes.ω.xy),
        )
        update_phase_ratios!(phase_ratios, particles, pPhases)
        stress2grid!(stokes, pτ, particles)
        t += dt

        push!(ts, t)
        push!(ws, tip_y0 - Array(tip.coords[2])[1])
        if !isempty(pending) && t ≥ pending[1] * (1 - 1.0e-12)
            popfirst!(pending)
            take_snapshot!(t)
        end
        verbose && @printf("step %4d  t = %7.2f kyr  tip deflection = %8.3f m  max |V| = %.3e m/yr  DYREL iterations = %d  wall time = %.0f s\n", length(iters), t / (1.0e3 * yr), ws[end], maximum(abs, stokes.V.Vy) * yr, out.iter, time() - t_wall)
        verbose && flush(stdout)

        # the step after unloading restarts from dt0: the beam then moves as fast as at t = 0
        Vmax = max(maximum(abs, stokes.V.Vx), maximum(abs, stokes.V.Vy))
        dt = t ≈ t_off ? dt0 : min(dt_max, 2dt, CFL * minimum(di) / Vmax)
    end
    take_snapshot!(t)

    w_el = elastic_tip_deflection((params.ρ_beam - params.ρ_fluid) * 10.0 * h, L, h, params.G_beam, params.ν)

    finalize_global_grid(; finalize_MPI = finalize_MPI)
    return (; t = ts, w = ws, iters, frames, xci = Array.(xci), w_el, τ_M = params.η_beam / params.G_beam, t_off, L, h, y_beam)
end

function plot_fields(r, path)
    fig = Figure(size = (1100, 380))
    x, y = r.xci[1] ./ 1.0e3, r.xci[2] ./ 1.0e3
    lim = maximum(fr -> maximum(abs, fr[2]), r.frames) / 1.0e6
    for (k, (tkyr, τxx, f)) in enumerate(r.frames)
        ax = Axis(fig[1, k]; aspect = DataAspect(), title = @sprintf("t = %.0f kyr", tkyr), xlabel = "x [km]", ylabel = k == 1 ? "y [km]" : "", xticks = 0:2.5:5)
        k > 1 && hideydecorations!(ax; grid = false)
        hm = heatmap!(ax, x, y, τxx ./ 1.0e6; colormap = :vik, colorrange = (-lim, lim))
        contour!(ax, x, y, f; levels = [0.5], color = :black, linewidth = 1.5)
        lines!(ax, [0, r.L, r.L, 0] ./ 1.0e3, [r.y_beam, r.y_beam, r.y_beam + r.h, r.y_beam + r.h] ./ 1.0e3; color = :black, linestyle = :dash, linewidth = 1)
        k == length(r.frames) && Colorbar(fig[1, k + 1], hm; label = "τxx [MPa]")
    end
    save(path, fig)
    return fig
end

function plot_tip(r, path)
    fig = Figure(size = (750, 450))
    ax = Axis(fig[1, 1]; xlabel = "t [kyr]", ylabel = "tip deflection [m]")
    kyr = 1.0e3 * yr
    hlines!(ax, [r.w_el]; color = :black, linestyle = :dash, label = "static elastic deflection")
    lines!(ax, r.t ./ kyr, r.w; linewidth = 2, label = "DYREL")
    vlines!(ax, [r.t_off / kyr]; color = :gray, linestyle = :dot)
    axislegend(ax; position = :rt)
    save(path, fig)
    return fig
end

if abspath(PROGRAM_FILE) == @__FILE__
    ny = isempty(ARGS) ? 50 : parse(Int, ARGS[1])
    figdir = "BendingBeam2D_DYREL"
    take(figdir)
    r = bending_beam(; ny, init_MPI = !JustRelax.MPI.Initialized())
    open(joinpath(figdir, "tip_$(ny).txt"), "w") do io
        foreach((t, w) -> println(io, t / yr, " ", w), r.t, r.w)
    end
    k_off = findlast(≤(r.t_off * (1 + 1.0e-12)), r.t)
    w_max, k_max = findmax(r.w)
    @printf("tip deflection at gravity removal (%.0f kyr): %.2f m; static elastic deflection %.2f m\n", r.t_off / (1.0e3 * yr), r.w[k_off], r.w_el)
    @printf("maximum tip deflection: %.2f m at %.1f kyr\n", w_max, r.t[k_max] / (1.0e3 * yr))
    @printf("final tip deflection: %.2f m at %.0f kyr; %.1f %% of the maximum deflection recovered\n", r.w[end], r.t[end] / (1.0e3 * yr), 100 * (1 - r.w[end] / w_max))
    # viscous creep of the beam at the rate w/τ_M leaves a permanent deflection of about ∫w dt/τ_M
    w_creep = sum(k -> (r.w[k] + r.w[k + 1]) / 2 * (r.t[k + 1] - r.t[k]), 1:(length(r.t) - 1)) / r.τ_M
    @printf("creep estimate of the permanent deflection, ∫w dt/τ_M: %.2f m\n", w_creep)
    @printf("DYREL iterations per step: min %d, median %d, max %d over %d steps\n", minimum(r.iters), sort(r.iters)[cld(end, 2)], maximum(r.iters), length(r.iters))
    plot_fields(r, joinpath(figdir, "fields.png"))
    plot_tip(r, joinpath(figdir, "tip.png"))
end
