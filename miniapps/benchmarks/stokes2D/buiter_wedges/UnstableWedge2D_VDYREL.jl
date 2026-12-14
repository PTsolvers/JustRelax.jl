# Buiter et al. (2016, J. Struct. Geol. 92, 140-177), experiment 2: an unstable wedge.
# Three horizontal sand layers (quartz, corundum, quartz; 1 cm each) on a frictional base
# are shortened by a mobile wall moving left at 2.5 cm/h. The sand is visco-elasto-plastic
# Drucker-Prager with friction softening; the base and the wall contact are thin layers with
# the boundary friction; the wall is a rigid block whose velocity is prescribed by an
# interior Dirichlet mask that follows it. Variational DYREL with a marker-chain free surface.
# Run with `julia --project=miniapps --startup-file=no <this file> [nx] [shortening in cm]`.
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

using GeoParams, CairoMakie, JLD2
using Random: seed!

const cm = 1.0e-2
const V_wall = 2.5cm / 3600 # 2.5 cm/h

# Phases: 1 air, 2 quartz sand, 3 corundum sand, 4 boundary layer (base and wall), 5 block
const air_phase = 1

function init_phases!(phases, particles, h_base, h_sand, x_layer, x_block, h_block)
    ni = size(phases)
    @parallel_indices (i, j) function _init!(phases, px, py, index)
        @inbounds for ip in cellaxes(phases)
            @index(index[ip, i, j]) == 0 && continue
            x = @index px[ip, i, j]
            y = @index py[ip, i, j]
            p = if x ≥ x_block
                y < h_block ? 5.0 : 1.0
            elseif y ≥ h_sand
                1.0
            elseif y < h_base || x ≥ x_layer
                4.0
            else
                # quartz 1 cm, corundum 1 cm, quartz 1 cm above the base layer
                (y - h_base) < 1cm || (y - h_base) ≥ 2cm ? 2.0 : 3.0
            end
            @index phases[ip, i, j] = p
        end
        return nothing
    end
    return @parallel (@idx ni) _init!(phases, particles.coords..., particles.index)
end

# Rigid wall: every Vx node at or right of the wall face moves at -V_wall, and the Vy nodes of
# the cells right of it are zero. The face is the grid vertex nearest to the block's left side.
function update_wall_mask!(mask_x, mask_y, xvi, xci, x_wall, dx)
    i_face = round(Int, (x_wall - xvi[1][1]) / dx) + 1
    x_face = xvi[1][i_face]
    mask_x .= PTArray(backend)([x ≥ x_face - 0.25dx for x in xvi[1], _ in 1:size(mask_x, 2)])
    xc_ghost = [xci[1][1] - dx; xci[1]; xci[1][end] + dx]
    mask_y .= PTArray(backend)([x > x_face for x in xc_ghost, _ in 1:size(mask_y, 2)])
    return i_face
end

function main(
        igg; nx = 180, ny = 30, shortening = 1.0cm, dt = 36.0, seed = 1,
        global_penalty = false, anderson_PH = 3, ϵ = 1.0e-6, η_vp = 1.0e4, G = 2.0e6, Kb = 4G, C = 30.0,
        iterMax = 100.0e3, nout = 4, figdir = "UnstableWedge2D", verbose = false
    )
    # Domain: 36 cm × 6 cm. The sand ends at 35 cm, the wall layer at 35.2 cm, and the rigid
    # block fills the rest up to 5 cm height.
    li = lx, ly = 36cm, 6.1cm
    ni = nx, ny
    di = @. li / ni
    origin = 0.0, 0.0
    grid = Geometry(ni, li; origin = origin)
    (; xci, xvi) = grid
    grid_vxi = velocity_grids(xci, xvi, di)
    h_base, h_sand, h_block = 0.2cm, 3.2cm, 5.0cm
    x_layer, x_block0 = 35.0cm, 35.2cm

    # Rheology -------------------------------------------
    el = ConstantElasticity(; G, Kb)
    sand(phase, ρ, ϕp, ϕs) = SetMaterialParams(;
        Phase = phase,
        Density = ConstantDensity(; ρ = ρ),
        CompositeRheology = CompositeRheology(
            (
                LinearViscous(; η = 1.0e12), el,
                DruckerPrager_regularised(;
                    C = C, ϕ = ϕp, Ψ = 0, η_vp = η_vp,
                    softening_ϕ = LinearSoftening((ϕs, ϕp), (0.5, 1.0)),
                ),
            )
        ),
        Elasticity = el,
        Gravity = ConstantGravity(; g = 9.81),
    )
    rheology = (
        SetMaterialParams(;
            Phase = 1, Density = ConstantDensity(; ρ = 0.0),
            CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0e4),)),
            Gravity = ConstantGravity(; g = 9.81),
        ),
        sand(2, 1560.0, 36.0, 31.0), # quartz sand
        sand(3, 1890.0, 36.0, 31.0), # corundum sand
        sand(4, 1560.0, 16.0, 14.0), # boundary friction of quartz sand on foil
        SetMaterialParams(;          # rigid block: its velocity is prescribed
            Phase = 5, Density = ConstantDensity(; ρ = 1560.0),
            CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0e12), el)),
            Elasticity = el,
            Gravity = ConstantGravity(; g = 9.81),
        ),
    )

    # Particles, free surface and phases -----------------
    seed!(seed)
    particles = init_particles(backend_JP, 30, 45, 15, grid.xi_vel...)
    pPhases, pEII = init_cell_arrays(particles, Val(2))
    pτ = StressParticles(particles)
    particle_args = (pPhases, pEII, unwrap(pτ)...)
    particle_args_reduced = (pEII, unwrap(pτ)...)
    init_phases!(pPhases, particles, h_base, h_sand, x_layer, x_block0, h_block)
    phase_ratios = PhaseRatios(backend_JP, length(rheology), ni)
    update_phase_ratios!(phase_ratios, particles, pPhases)

    surface(x_block) = PTArray(backend)([x > x_block + 0.25di[1] ? h_block : h_sand for x in xvi[1]])
    chain = init_markerchain(backend_JP, 20, 10, 40, xvi[1], surface(x_block0))
    ϕ = RockRatio(backend, ni)
    compute_rock_fraction!(ϕ, chain, xvi, di)

    # Stokes ---------------------------------------------
    stokes = StokesArrays(backend, ni)
    ρg = @zeros(ni...), @zeros(ni...)
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt = dt)
    viscosity_cutoff = (1.0e2, 1.0e12)
    compute_ρg!(ρg[2], phase_ratios, rheology, args; air_phase)
    compute_lithostatic_pressure!(stokes.P, ρg[2] .* ϕ.center, di[2], igg)
    @. stokes.P = ifelse(ϕ.center > 0, stokes.P / ϕ.center, 0)
    compute_viscosity!(stokes, phase_ratios, args, rheology, viscosity_cutoff; air_phase)
    EII_old = similar(stokes.EII_pl)

    # Free slip on the left, no slip at the base, free surface on top. The right face is left to
    # this script: material of the block enters there at the wall velocity.
    mask_x, mask_y = @zeros(size(stokes.V.Vx)...), @zeros(size(stokes.V.Vy)...)
    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = true, right = false, top = true, bot = false),
        no_slip = (left = false, right = false, top = false, bot = true),
        dirichlet = (; Vx = (; constant = -V_wall, mask = mask_x), Vy = (; constant = 0.0, mask = mask_y)),
    )
    # the masks the solver reads; `update_wall_mask!` rewrites them in place
    mask_x, mask_y = flow_bcs.dirichlet.Vx.mask.mask, flow_bcs.dirichlet.Vy.mask.mask
    update_wall_mask!(mask_x, mask_y, xvi, xci, x_block0, di[1])
    stokes.V.Vx[end, :] .= -V_wall
    flow_bcs!(stokes, flow_bcs)
    update_halo!(@velocity(stokes)...)

    dyrel = DYREL(backend, stokes, rheology, phase_ratios, ϕ, grid.di, dt; ϵ, global_penalty)

    # Time loop ------------------------------------------
    nsteps = round(Int, shortening / (V_wall * dt))
    snapshots = Dict{Int, Any}()
    history = (; it = Int[], shortening = Float64[], iter = Int[], wtime = Float64[])
    take(figdir)
    t = 0.0
    for it in 1:nsteps
        x_wall = x_block0 - V_wall * t
        update_wall_mask!(mask_x, mask_y, xvi, xci, x_wall, di[1])
        stokes.V.Vx[end, :] .= -V_wall

        compute_ρg!(ρg[2], phase_ratios, rheology, args; air_phase)
        copyto!(EII_old, stokes.EII_pl)
        wtime = @elapsed result = solve_VariationalDYREL!(
            stokes, ρg, dyrel, flow_bcs, phase_ratios, ϕ, rheology, args, grid, dt, igg;
            kwargs = (;
                air_phase,
                anderson_PH,
                iterMax,
                total_iterMax = iterMax,
                nout = 50,
                rel_drop = 1.0e-2,
                free_surface = true,
                linear_viscosity = true,
                viscosity_cutoff,
                verbose_PH = verbose,
                verbose_DR = false,
            ),
        )
        result.converged || error("Variational DYREL did not converge at step $it (err = $(result.err))")
        tensor_invariant!(stokes.ε)
        tensor_invariant!(stokes.ε_pl)
        tensor_invariant!(stokes.τ)

        # plastic strain lives on the particles: add this step's increment, advect, map back
        centroid2particle_flip!(pEII, stokes.EII_pl, EII_old, particles; ghosted = false)
        rotate_stress!(pτ, stokes, particles, dt)
        advection!(particles, RungeKutta2(), @velocity(stokes), dt)
        move_particles!(particles, particle_args)
        t += dt
        semilagrangian_advection_markerchain!(
            chain, RungeKutta2(), @velocity(stokes), grid_vxi, xvi, dt;
            max_slope_angle = nothing, conserve_mean = false,
        )
        # the block top stays flat; the sand surface keeps its slope limit
        x_wall = x_block0 - V_wall * t
        h = Array(chain.h_vertices)
        i_face = round(Int, (x_wall - xvi[1][1]) / di[1]) + 1
        JustPIC.smooth_slopes!(view(h, 1:i_face), view(Array(xvi[1]), 1:i_face), deg2rad(45))
        h[(i_face + 1):end] .= h_block
        fill_chain_from_vertices!(chain, PTArray(backend)(h))
        update_phases_given_markerchain!(pPhases, chain, particles, origin, di, air_phase)
        inject_particles_phase!(particles, pPhases, particle_args_reduced, (stokes.EII_pl, stress_fields(stokes, pτ)...))
        update_phase_ratios!(phase_ratios, particles, pPhases)
        stress2grid!(stokes, pτ, particles)
        particle2centroid!(stokes.EII_pl, pEII, particles; ghost_1 = false, ghost_2 = false)
        compute_rock_fraction!(ϕ, chain, xvi, di)

        push!(history.it, it)
        push!(history.shortening, V_wall * t)
        push!(history.iter, result.iter)
        push!(history.wtime, wtime)
        println(
            "step $it: shortening = $(round(V_wall * t / cm; digits = 3)) cm, iterations = $(result.iter), ",
            "solve = $(round(wtime; digits = 1)) s, max EII_pl = $(round(maximum(Array(stokes.EII_pl)); digits = 2))"
        )
        flush(stdout)

        if rem(it, nout) == 0 || it == nsteps
            snapshots[it] = (;
                shortening = V_wall * t, x_wall,
                εII = Array(stokes.ε.II), εII_pl = Array(stokes.ε_pl.II), EII_pl = Array(stokes.EII_pl),
                rock = Array(ϕ.center), phases = Array(phase_ratios.center),
                surface = Array(chain.h_vertices),
            )
            jldsave(joinpath(figdir, "snapshots.jld2"); snapshots, history, xci = Array.(xci), xvi = Array.(xvi))
        end
    end
    return snapshots, history, (Array.(xci), Array.(xvi))
end

if abspath(PROGRAM_FILE) == @__FILE__
    nx = parse(Int, get(ARGS, 1, "180"))
    ny = nx ÷ 6
    igg = IGG(init_global_grid(nx, ny, 1; init_MPI = true)...)
    main(igg; nx, ny, shortening = parse(Float64, get(ARGS, 2, "1.0")) * cm)
end
