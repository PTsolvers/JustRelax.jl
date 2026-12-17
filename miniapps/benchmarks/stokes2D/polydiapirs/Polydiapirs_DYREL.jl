# Polydiapirism: three-layer Rayleigh-Taylor instability, case II of Weinberg & Schmeling (1992),
# with the setup of the ASPECT `polydiapirs` benchmark. Two light layers lie under a dense one;
# the bottom interface overturns first and its small diapirs are entrained into the larger
# diapirs growing from the upper interface.
#
#   julia --project=miniapps --startup-file=no miniapps/benchmarks/stokes2D/polydiapirs/Polydiapirs_DYREL.jl [nx] [tmax] [noise]
#
# `nx` is the number of cells along x (ny = nx/2, default 128), `tmax` the end time (default 140)
# and `noise` the amplitude of the random interface offsets (default 3e-3).

const isCUDA = false

@static if isCUDA
    using CUDA
end

using JustRelax, JustRelax.JustRelax2D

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
    CUDA.CUDABackend
else
    JustPIC.CPU
end

using GeoParams, CairoMakie, Random

const lx, ly = 2.24, 1.0
const h_top, h_mid = 0.25, 0.125 # heights of the 1-2 and 2-3 interfaces
const g = 9.81

# Phase 1 above y = h_top + δ_top, phase 2 between, phase 3 below y = h_mid + δ_mid, where the
# interface offsets δ are random and constant within each column of cells.
function init_phases!(phases, particles, δ_top, δ_mid)
    ni = size(phases)

    @parallel_indices (i, j) function init_phases!(phases, py, index, δ_top, δ_mid)
        @inbounds for ip in cellaxes(phases)
            @index(index[ip, i, j]) == 0 && continue
            y = @index py[ip, i, j]
            phase = if y < h_mid + δ_mid[i]
                3.0
            elseif y < h_top + δ_top[i]
                2.0
            else
                1.0
            end
            @index phases[ip, i, j] = phase
        end
        return nothing
    end

    return @parallel (@idx ni) init_phases!(phases, particles.coords[2], particles.index, δ_top, δ_mid)
end

# Root-mean-square velocity over the domain; the wall-normal velocity vanishes on the end faces.
function vrms(stokes, ni)
    Vx, Vy = @views stokes.V.Vx[:, 2:(end - 1)], stokes.V.Vy[2:(end - 1), :]
    return sqrt((sum(abs2, Vx) + sum(abs2, Vy)) / prod(ni))
end

function polydiapirs(
        igg; nx = 128, ny = nx ÷ 2, tmax = 140.0, dtmax = 0.25,
        snapshot_times = (0.0, 25.0, 50.0, 75.0, 100.0, 125.0), noise = 3.0e-3,
        figdir = "Polydiapirs_DYREL", seed = 1234,
    )
    Random.seed!(seed)
    ni = nx, ny
    grid = Geometry(ni, (lx, ly); origin = (0.0, 0.0))
    (; xci) = grid
    di = (lx, ly) ./ ni

    # Fluid 1 (top, dense and viscous), fluid 2 (middle), fluid 3 (bottom, lightest)
    layer(ρ, η) = SetMaterialParams(;
        Density = ConstantDensity(; ρ),
        Gravity = ConstantGravity(; g),
        CompositeRheology = CompositeRheology((LinearViscous(; η),)),
    )
    rheology = (layer(100.0, 100.0), layer(90.0, 1.0), layer(89.0, 1.0))

    nxcell, max_p, min_p = 24, 36, 12
    particles = init_particles(backend_JP, nxcell, max_p, min_p, grid.xi_vel...)
    pPhases, = init_cell_arrays(particles, Val(1))
    particle_args = (pPhases,)
    phase_ratios = PhaseRatios(backend_JP, length(rheology), ni)
    # interface offsets, uniform in [-noise, noise]
    δ_top, δ_mid = @zeros(nx), @zeros(nx)
    copyto!(δ_top, noise .* (2 .* rand(nx) .- 1))
    copyto!(δ_mid, noise .* (2 .* rand(nx) .- 1))
    init_phases!(pPhases, particles, δ_top, δ_mid)
    update_phase_ratios!(phase_ratios, particles, pPhases)

    stokes = StokesArrays(backend, ni)
    ρg = @zeros(ni...), @zeros(ni...)
    dt = dtmax
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt)
    compute_ρg!(ρg[2], phase_ratios, rheology, args)
    compute_viscosity!(stokes, phase_ratios, args, rheology, (-Inf, Inf))

    # Free slip on the sides and top, no slip at the bottom
    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = true, right = true, top = true, bot = false),
        no_slip = (left = false, right = false, top = false, bot = true),
    )
    flow_bcs!(stokes, flow_bcs)
    update_halo!(@velocity(stokes)...)

    dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, dt; ϵ = 1.0e-8)

    mkpath(figdir)
    density_snapshots = Pair{Float64, Matrix{Float64}}[]
    targets = sort!(collect(Float64, snapshot_times))
    t, it = 0.0, 0
    series = Matrix{Float64}(undef, 0, 3) # t, Vrms, DYREL iterations

    while true
        compute_ρg!(ρg[2], phase_ratios, rheology, args)
        if !isempty(targets) && t >= targets[1] - 1.0e-9
            push!(density_snapshots, popfirst!(targets) => Array(ρg[2]) ./ g)
        end
        t >= tmax - 1.0e-9 && break

        out = solve_DYREL!(
            stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, dt, igg;
            kwargs = (;
                verbose_PH = false,
                verbose_DR = false,
                iterMax = 50.0e3,
                total_iterMax = 200.0e3,
                linear_viscosity = true,
                viscosity_cutoff = (-Inf, Inf),
            )
        )
        out.converged || error("DYREL did not converge at step $it, t = $t (error $(out.err))")
        series = [series; t vrms(stokes, ni) out.iter]

        # Courant step, capped by dtmax and by the next snapshot or end time
        t_next = isempty(targets) ? tmax : min(targets[1], tmax)
        dt = min(0.8 * compute_dt(stokes, di), dtmax, t_next - t)

        advection!(particles, RungeKutta2(), @velocity(stokes), dt)
        move_particles!(particles, particle_args)
        inject_particles_phase!(particles, pPhases, (), ())
        update_phase_ratios!(phase_ratios, particles, pPhases)

        it += 1
        t += dt
        if it % 20 == 0
            println("step $it, t = $(round(t; digits = 2)), Vrms = $(series[end, 2]), DYREL iterations = $(out.iter)")
            flush(stdout)
        end
    end

    open(joinpath(figdir, "vrms_$(nx)x$(ny).txt"), "w") do io
        foreach(r -> println(io, join(r, ' ')), eachrow(series))
    end
    plot_density(density_snapshots, xci, joinpath(figdir, "polydiapirs_$(nx)x$(ny)_density.png"))
    plot_vrms(("$(nx)×$(ny)" => series,), joinpath(figdir, "polydiapirs_$(nx)x$(ny)_vrms.png"))
    return density_snapshots, series
end

function plot_density(density_snapshots, xci, fname)
    fig = Figure(size = (900, 220 * cld(length(density_snapshots), 2)))
    for (k, (tk, ρ)) in enumerate(density_snapshots)
        ax = Axis(fig[cld(k, 2), mod1(k, 2)]; aspect = DataAspect(), title = "t = $(round(Int, tk))")
        hidedecorations!(ax)
        heatmap!(ax, xci..., ρ; colormap = :Spectral, colorrange = (89, 100))
    end
    Colorbar(fig[:, 3]; colormap = :Spectral, limits = (89, 100), label = "density")
    save(fname, fig)
    return nothing
end

# Vrms against time for `runs` (label => matrix with columns t, Vrms), with the ASPECT curve
# digitized from the figure of its benchmark documentation.
function plot_vrms(runs, fname)
    fig = Figure(size = (700, 400))
    ax = Axis(fig[1, 1]; yscale = log10, xlabel = "t", ylabel = "Vrms")
    for (label, series) in runs
        lines!(ax, series[:, 1], series[:, 2]; label)
    end
    ref = parse.(Float64, mapreduce(split, hcat, readlines(joinpath(@__DIR__, "aspect_vrms.dat"))))
    lines!(ax, ref[1, :], ref[2, :]; color = :black, linestyle = :dash, label = "ASPECT")
    axislegend(ax; position = :rb)
    save(fname, fig)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    nx = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 128
    tmax = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : 140.0
    noise = length(ARGS) >= 3 ? parse(Float64, ARGS[3]) : 3.0e-3
    igg = IGG(init_global_grid(nx, nx ÷ 2, 1; init_MPI = true)...)
    polydiapirs(igg; nx, tmax, noise)
end
