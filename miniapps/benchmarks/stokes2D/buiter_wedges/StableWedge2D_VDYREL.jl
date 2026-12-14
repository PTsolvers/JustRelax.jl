# Buiter et al. (2016, J. Struct. Geol. 92, 140-177), experiment 1: a stable sand wedge.
# A quartz-sand wedge, 3 cm high and 8.24 cm long with a 20° surface slope, lies on a
# horizontal frictional base and is pushed 4 cm to the left by a mobile wall at 2.5 cm/h.
# Critical-taper theory puts this wedge in the stable domain: it should slide over its base
# without internal deformation and keep its 20° slope.
#
# Solved with variational DYREL and a marker-chain free surface (no sticky air). The sand is
# visco-elasto-plastic: regularized Drucker-Prager with friction softening from 36° to 31°
# over a plastic strain of 0.5-1.0. Base and wall friction are thin layers of boundary
# material (16° -> 14°) whose position is reassigned every step. The mobile wall is a rigid
# block whose velocity is prescribed through interior Dirichlet masks, with matching inflow
# through the right boundary.
#
# Run with `julia --project=miniapps --startup-file=no <this file>`.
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

using GeoParams, CairoMakie, Printf
using Random: seed!

const cm = 1.0e-2
const hr = 3600.0
const v_wall = 2.5cm / hr # mobile-wall velocity [m/s]

# phases; 2 and 5 are the same sand, in alternating horizontal stripes for visualization
const air_phase = 1
const sand, boundary, block, sand_stripe = 2, 3, 4, 5

function wedge_rheology(; G = 1.0e6, η_vp = 1.0e2)
    el = ConstantElasticity(; G = G, ν = 0.3)
    visc = LinearViscous(; η = 1.0e12)
    # friction softens linearly between accumulated plastic strains of 0.5 and 1.0
    friction(ϕ_peak, ϕ_stable) = DruckerPrager_regularised(;
        C = 30.0, ϕ = ϕ_peak, Ψ = 0.0, η_vp = η_vp,
        softening_ϕ = LinearSoftening((ϕ_stable, ϕ_peak), (0.5, 1.0)),
    )
    material(phase, ρ, creep) = SetMaterialParams(;
        Phase = phase,
        Density = ConstantDensity(; ρ = ρ),
        Gravity = ConstantGravity(; g = 9.81),
        CompositeRheology = CompositeRheology(creep),
        Elasticity = el,
    )
    quartz = (visc, el, friction(36.0, 31.0))
    return (
        material(air_phase, 0.0, (LinearViscous(; η = 1.0e4),)),
        material(sand, 1560.0, quartz),
        material(boundary, 1560.0, (visc, el, friction(16.0, 14.0))),
        material(block, 1560.0, (visc, el)),
        material(sand_stripe, 1560.0, quartz),
    )
end

# Free-surface elevation of the initial setup: base layer, wedge, wall layer, then the top of
# the block, which stands `y_top - th - H` above the wedge.
surface_elevation(x, x_toe, x_block, th, H, y_top) =
    x ≥ x_block ? y_top : th + clamp((x - x_toe) * tand(20), 0, H)

# Material of every particle from its position: air above the chain, the base layer below
# `th`, the block right of `x_block` and the wall layer of width `tw` in front of it. Elsewhere
# below the surface is sand: a particle keeps its sand stripe, or becomes plain sand if it
# arrived from the air, a layer or the block. `stripe > 0` re-stripes all sand (setup only).
@parallel_indices (i, j) function _set_phases!(
        phases, px, py, index, xv, h, th, x_block, tw, stripe
    )
    dx = xv[2] - xv[1]
    for ip in cellaxes(phases)
        @index(index[ip, i, j]) || continue
        x = @index px[ip, i, j]
        y = @index py[ip, i, j]
        k = clamp(Int(fld(x - xv[1], dx)) + 1, 1, length(xv) - 1)
        ω = (x - xv[k]) / dx
        p = Int(@index phases[ip, i, j])
        hq = h[k] * (1 - ω) + h[k + 1] * ω
        new = if y > hq
            air_phase
        elseif y < th
            # exposed base, with no sand above it, does not deform
            hq < 1.25 * th ? block : boundary
        elseif x ≥ x_block
            block
        elseif x ≥ x_block - tw
            boundary
        elseif stripe > 0
            isodd(Int(fld(y - th, stripe))) ? sand_stripe : sand
        elseif p == sand || p == sand_stripe
            p
        else
            sand
        end
        @index phases[ip, i, j] = Float64(new)
    end
    return nothing
end

function set_phases!(phases, particles, chain, th, x_block, tw, stripe)
    return @parallel (@idx size(phases)) _set_phases!(
        phases, particles.coords..., particles.index, chain.cell_vertices, chain.h_vertices,
        th, x_block, tw, stripe,
    )
end

# Interior Dirichlet masks of the rigid block: every velocity node right of `x_block`, above
# the base layer and below the block top `y_top`.
@parallel_indices (i, j) function block_mask!(mask, x, y, x_block, th, y_top)
    @inbounds mask[i, j] = x[i] ≥ x_block && th ≤ y[j] < y_top
    return nothing
end

# Inflow through the right boundary: the block velocity, ramped to zero across the base layer.
@parallel_indices (j) function right_inflow!(Vx, y, th)
    @inbounds Vx[end, j] = -v_wall * clamp(y[j] / th, 0, 1)
    return nothing
end

# Least-squares slope [°] of the free surface between `x0` and `x1`.
function surface_slope(xv, h, x0, x1)
    sel = x0 .≤ xv .≤ x1
    x, y = xv[sel], h[sel]
    x̄, ȳ = sum(x) / length(x), sum(y) / length(y)
    return atand(sum((x .- x̄) .* (y .- ȳ)) / sum((x .- x̄) .^ 2))
end

function plot_state!(ax, particles, pPhases, chain)
    px, py = Array.(getfield.(particles.coords, :data))
    idx = Array(particles.index.data)
    ph = Array(pPhases.data)
    rock = idx .& (ph .!= air_phase)
    colors = Dict(sand => :burlywood, sand_stripe => :sienna, boundary => :gray40, block => :black)
    scatter!(ax, px[rock] ./ cm, py[rock] ./ cm; color = [colors[Int(p)] for p in ph[rock]], markersize = 2)
    lines!(ax, Array(chain.cell_vertices) ./ cm, Array(chain.h_vertices) ./ cm; color = :red, linewidth = 1.5)
    return nothing
end

# Returns the push distance [cm], the surface slope [°] and the largest accumulated plastic
# strain inside the wedge (two cells away from the base, the wall and the surface) per step.
function main(
        igg; nx = 75, ny = 20, push = 4cm, cfl = 0.25, nlayer = 2, G = 1.0e6, η_vp = 1.0e2,
        global_penalty = false, anderson_PH = 3, ϵ = 1.0e-6, seed = 1234, figdir = "StableWedge2D",
        verbose = false, solver_kwargs = (;),
    )
    # Domain: 15 x 4 cm; base layer of thickness `th`; wedge from x = 5 cm to the wall
    lx, ly = 15cm, 4cm
    ni = nx, ny
    li = lx, ly
    di = @. li / ni
    origin = 0.0, 0.0
    grid = Geometry(ni, li; origin = origin)
    (; xci, xvi) = grid
    grid_vxi = velocity_grids(xci, xvi, di)

    H, L = 3cm, 8.24cm # wedge height at the wall and length
    th, tw = nlayer * di[2], nlayer * di[1] # base- and wall-layer thickness
    x_toe = 5cm
    x_block = x_toe + L + tw # left face of the rigid block
    y_top = th + H + nlayer * di[2] # top of the block

    dt = cfl * di[1] / v_wall
    nsteps = ceil(Int, push / (v_wall * dt))

    rheology = wedge_rheology(; G, η_vp)

    # Free surface and particles -------------------------
    surface = PTArray(backend)([surface_elevation(x, x_toe, x_block, th, H, y_top) for x in xvi[1]])
    chain = init_markerchain(backend_JP, 100, 15, 200, xvi[1], surface)
    xv_chain = chain.cell_vertices

    seed!(seed)
    particles = init_particles(backend_JP, 25, 40, 15, grid.xi_vel...)
    pPhases, pEII = init_cell_arrays(particles, Val(2))
    pτ = StressParticles(particles)
    particle_args = (pPhases, pEII, unwrap(pτ)...)
    injected_args = (pEII, unwrap(pτ)...)

    set_phases!(pPhases, particles, chain, th, x_block, tw, 0.5cm)
    phase_ratios = PhaseRatios(backend_JP, length(rheology), ni)
    update_phase_ratios!(phase_ratios, particles, pPhases)

    ϕ = RockRatio(backend, ni)
    compute_rock_fraction!(ϕ, chain, xvi, di)

    # STOKES ---------------------------------------------
    stokes = StokesArrays(backend, ni)
    ρg = @zeros(ni...), @zeros(ni...)
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt = dt)
    viscosity_cutoff = (1.0, 1.0e12)
    compute_ρg!(ρg[2], phase_ratios, rheology, args; air_phase)
    compute_lithostatic_pressure!(stokes.P, ρg[2] .* ϕ.center, di[2], igg)
    @. stokes.P = ifelse(ϕ.center > 0, stokes.P / ϕ.center, 0)
    compute_viscosity!(stokes, phase_ratios, args, rheology, viscosity_cutoff; air_phase)

    # Rigid block: prescribed velocity inside, inflow through the right boundary, which
    # `flow_bcs!` leaves untouched
    maskVx = @zeros(nx + 1, ny + 2)
    maskVy = @zeros(nx + 2, ny + 1)
    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = true, right = false, top = true, bot = false),
        no_slip = (left = false, right = false, top = false, bot = true),
        dirichlet = (; Vx = (; constant = -v_wall, mask = maskVx), Vy = (; constant = 0.0, mask = maskVy)),
    )
    @parallel (1:(ny + 2)) right_inflow!(stokes.V.Vx, grid_vxi[1][2], th)
    flow_bcs!(stokes, flow_bcs)
    update_halo!(@velocity(stokes)...)

    dyrel = DYREL(backend, stokes, rheology, phase_ratios, ϕ, grid.di, dt; ϵ, global_penalty)
    EII0 = similar(stokes.EII_pl)

    # Time loop ------------------------------------------
    slope(t) = surface_slope(Array(xv_chain), Array(chain.h_vertices), x_toe - v_wall * t + 1cm, x_toe + L - v_wall * t - 1cm)
    function interior_strain(t)
        h = Array(chain.h_vertices)
        xw = x_block - v_wall * t - tw
        E = Array(stokes.EII_pl)
        m = 0.0
        for j in 1:ny, i in 1:nx
            x, y = xci[1][i], xci[2][j]
            k = searchsortedlast(xvi[1], x)
            inside = y > th + 2di[2] && x < xw - 2di[1] && y < (h[k] + h[k + 1]) / 2 - 2di[2]
            inside && (m = max(m, E[i, j]))
        end
        return m
    end
    distance, slopes, strain = [0.0], [slope(0.0)], [0.0]
    t = 0.0
    !isnothing(figdir) && take(figdir)
    fig = Figure(size = (1100, 1150))
    ax0 = Axis(fig[1, 1]; aspect = DataAspect(), title = "initial setup", ylabel = "y [cm]")
    plot_state!(ax0, particles, pPhases, chain)

    @printf("dx = %.2f mm, dt = %.1f s, %d steps, threads = %d\n", di[1] * 1.0e3, dt, nsteps, Threads.nthreads())
    for it in 1:nsteps
        x_now = x_block - v_wall * t
        @parallel (@idx size(maskVx)) block_mask!(maskVx, grid_vxi[1]..., x_now, th, y_top)
        @parallel (@idx size(maskVy)) block_mask!(maskVy, grid_vxi[2]..., x_now, th, y_top)
        @parallel (1:(ny + 2)) right_inflow!(stokes.V.Vx, grid_vxi[1][2], th)
        copyto!(EII0, stokes.EII_pl)

        wall = @elapsed result = solve_VariationalDYREL!(
            stokes, ρg, dyrel, flow_bcs, phase_ratios, ϕ, rheology, args, grid, dt, igg;
            kwargs = (;
                air_phase,
                anderson_PH,
                verbose_PH = verbose,
                verbose_DR = false,
                iterMax = 100.0e3,
                total_iterMax = 100.0e3,
                free_surface = true,
                viscosity_cutoff,
                solver_kwargs...,
            ),
        )
        result.converged || error("Variational DYREL did not converge at step $it (err = $(result.err))")
        tensor_invariant!(stokes.ε)

        # plastic strain and stress follow the particles
        centroid2particle_flip!(pEII, stokes.EII_pl, EII0, particles; ghosted = false)
        rotate_stress!(pτ, stokes, particles, dt)
        advection_MQS!(particles, RungeKutta2(), @velocity(stokes), dt)
        move_particles!(particles, particle_args)
        semilagrangian_advection_markerchain!(chain, RungeKutta2(), @velocity(stokes), grid_vxi, xvi, dt)
        t += dt

        update_phases_given_markerchain!(pPhases, chain, particles, origin, di, air_phase, injected_args)
        inject_particles_phase!(particles, pPhases, injected_args, (stokes.EII_pl, stress_fields(stokes, pτ)...))
        set_phases!(pPhases, particles, chain, th, x_block - v_wall * t, tw, 0.0)
        update_phase_ratios!(phase_ratios, particles, pPhases)
        stress2grid!(stokes, pτ, particles)
        particle2centroid!(stokes.EII_pl, pEII, particles; ghost_1 = false, ghost_2 = false)
        compute_rock_fraction!(ϕ, chain, xvi, di)

        push!(distance, v_wall * t / cm)
        push!(slopes, slope(t))
        push!(strain, interior_strain(t))
        @printf(
            "step %3d  push = %5.2f cm  iter = %6d  wall = %6.1f s  slope = %6.2f°  interior EII_pl = %.3e\n",
            it, distance[end], result.iter, wall, slopes[end], strain[end]
        )
        flush(stdout)
    end

    if !isnothing(figdir)
        ax1 = Axis(fig[2, 1]; aspect = DataAspect(), title = "after $(round(distance[end]; digits = 2)) cm of push", ylabel = "y [cm]")
        plot_state!(ax1, particles, pPhases, chain)
        ax2 = Axis(fig[3, 1]; aspect = DataAspect(), title = "log₁₀ second invariant of strain rate [1/s]", xlabel = "x [cm]", ylabel = "y [cm]")
        εII = ifelse.(Array(ϕ.center) .> 0.5, log10.(Array(stokes.ε.II)), NaN)
        hm = heatmap!(ax2, xci[1] ./ cm, xci[2] ./ cm, εII; colormap = :batlow)
        lines!(ax2, Array(xv_chain) ./ cm, Array(chain.h_vertices) ./ cm; color = :red, linewidth = 1.5)
        Colorbar(fig[3, 2], hm)
        ax3 = Axis(fig[4, 1]; aspect = DataAspect(), title = "accumulated plastic strain", xlabel = "x [cm]", ylabel = "y [cm]")
        E = ifelse.(Array(ϕ.center) .> 0.5, Array(stokes.EII_pl), NaN)
        hm = heatmap!(ax3, xci[1] ./ cm, xci[2] ./ cm, E; colormap = :lajolla, colorrange = (0, 1))
        lines!(ax3, Array(xv_chain) ./ cm, Array(chain.h_vertices) ./ cm; color = :red, linewidth = 1.5)
        Colorbar(fig[4, 2], hm)
        linkaxes!(ax0, ax1, ax2, ax3)
        save(joinpath(figdir, "StableWedge2D_fields.png"), fig)

        fig = Figure(size = (700, 450))
        ax = Axis(fig[1, 1]; xlabel = "push distance [cm]", ylabel = "surface slope [°]")
        hlines!(ax, [20.0]; color = :black, linestyle = :dash, label = "initial and critical-taper (stable)")
        scatterlines!(ax, distance, slopes; label = "variational DYREL")
        ylims!(ax, 15, 25)
        axislegend(ax; position = :rb)
        save(joinpath(figdir, "StableWedge2D_slope.png"), fig)
    end

    return distance, slopes, strain
end

if abspath(PROGRAM_FILE) == @__FILE__
    nx, ny = 75, 20
    igg = IGG(init_global_grid(nx, ny, 1; init_MPI = true)...)
    main(igg; nx, ny)
end
