# Stokes' law: a dense sphere sinking in a viscous fluid, solved with DYREL.
# A sphere of radius r, viscosity λ·η and excess density Δρ sits at the center of a cube of side L
# with free-slip walls. One instantaneous solve gives its sinking velocity, the volume average of
# Vz over the sphere. In an unbounded fluid the Hadamard-Rybczynski velocity is
#   V_HR = 2Δρ g r² / (9η) · 3(1 + λ) / (2 + 3λ),
# which is Stokes' law for λ → ∞. The free-slip walls slow the sphere by the factor
#   1 - K_w · (r/L) · (2 + 3λ) / (3(1 + λ)) + O((r/L)³),   K_w = 3.0125,
# where K_w is the image-flow coefficient of a point force at the center of a free-slip cube.
# Non-dimensional units: r = η = Δρ g = 1, so Stokes' law gives V = 2/9.
# Run with `julia --project=miniapps --startup-file=no <this file>`.
# Select the backend with ENV["JULIA_JUSTRELAX_BACKEND"] (CPU, CUDA or AMDGPU).

const backend_name = get(ENV, "JULIA_JUSTRELAX_BACKEND", "CPU")
@static if backend_name == "CUDA"
    using CUDA
elseif backend_name == "AMDGPU"
    using AMDGPU
end

using JustRelax, JustRelax.JustRelax3D

const backend = @static if backend_name == "CUDA"
    JustRelax.CUDABackend # Options: CPUBackend, CUDABackend, AMDGPUBackend
elseif backend_name == "AMDGPU"
    JustRelax.AMDGPUBackend
else
    JustRelax.CPUBackend
end

using ParallelStencil, ParallelStencil.FiniteDifferences3D

@static if backend_name == "CUDA"
    @init_parallel_stencil(CUDA, Float64, 3)
elseif backend_name == "AMDGPU"
    @init_parallel_stencil(AMDGPU, Float64, 3)
else
    @init_parallel_stencil(Threads, Float64, 3)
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

const K_wall = 3.0125

hr_velocity(λ) = 2 / 9 * 3 * (1 + λ) / (2 + 3λ)
wall_factor(r_L, λ) = 1 - K_wall * r_L * (2 + 3λ) / (3 * (1 + λ))

# volume fraction of the unit sphere in the cube of side dx centered at (x, y, z), from ns³ samples
function sphere_fraction(x, y, z, dx, ns)
    f = 0.0
    for a in 1:ns, b in 1:ns, c in 1:ns
        xs = x + dx * ((a - 0.5) / ns - 0.5)
        ys = y + dx * ((b - 0.5) / ns - 0.5)
        zs = z + dx * ((c - 0.5) / ns - 0.5)
        f += xs^2 + ys^2 + zs^2 ≤ 1
    end
    return f / ns^3
end

@parallel_indices (i, j, k) function init_phases!(phases, x, y, z, dx, ns)
    f = sphere_fraction(x[i], y[j], z[k], dx, ns)
    @index phases[1, i, j, k] = 1 - f
    @index phases[2, i, j, k] = f
    return nothing
end

function stokes_law_DYREL(;
        nx = 48, L = 8.0, λ = 1.0, ϵ = 1.0e-8, init_MPI = true, finalize_MPI = false,
        figdir = nothing
    )
    ni = nx, nx, nx
    li = L, L, L
    dx = L / nx
    igg = IGG(init_global_grid(nx, nx, nx; init_MPI = init_MPI)...)
    grid = Geometry(ni, li; origin = (-L / 2, -L / 2, -L / 2))
    (; xci, xvi) = grid
    dt = Inf

    rheology = (
        SetMaterialParams(;
            Phase = 1,
            Density = ConstantDensity(; ρ = 0.0),
            Gravity = ConstantGravity(; g = 1.0),
            CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0),)),
        ),
        SetMaterialParams(;
            Phase = 2,
            Density = ConstantDensity(; ρ = 1.0),
            Gravity = ConstantGravity(; g = 1.0),
            CompositeRheology = CompositeRheology((LinearViscous(; η = λ),)),
        ),
    )
    phase_ratios = PhaseRatios(backend_JP, length(rheology), ni)
    xc, yc, zc = xci
    xv, yv, zv = xvi
    for (ratios, x, y, z) in (
            (phase_ratios.center, xc, yc, zc), (phase_ratios.vertex, xv, yv, zv),
            (phase_ratios.yz, xc, yv, zv), (phase_ratios.xz, xv, yc, zv), (phase_ratios.xy, xv, yv, zc),
        )
        @parallel (@idx size(ratios)) init_phases!(ratios, x, y, z, dx, 4)
    end

    stokes = StokesArrays(backend, ni)
    ρg = @zeros(ni...), @zeros(ni...), @zeros(ni...)
    args = (; T = @zeros(ni .+ 1...), P = stokes.P, dt = dt)
    compute_ρg!(ρg[3], phase_ratios, rheology, args)
    compute_viscosity!(stokes, phase_ratios, args, rheology, (-Inf, Inf))

    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = true, right = true, top = true, bot = true, front = true, back = true),
        no_slip = (left = false, right = false, top = false, bot = false, front = false, back = false),
    )
    flow_bcs!(stokes, flow_bcs)
    update_halo!(@velocity(stokes)...)

    dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, dt; ϵ = ϵ)
    iters = solve_DYREL!(
        stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, dt, igg;
        kwargs = (;
            verbose_PH = false,
            verbose_DR = false,
            iterMax = 5.0e3 * nx,
            total_iterMax = 5.0e3 * nx,
            linear_viscosity = true,
            viscosity_cutoff = (-Inf, Inf),
        )
    )
    iters.converged || error("DYREL did not converge in $(iters.iter) iterations")

    # sinking velocity: Vz at the cell centers averaged over the sphere volume fraction
    Vz = Array(stokes.V.Vz)[2:(end - 1), 2:(end - 1), :]
    Vzc = @views (Vz[:, :, 1:(end - 1)] .+ Vz[:, :, 2:end]) ./ 2
    f = [sphere_fraction(x, y, z, dx, 4) for x in xc, y in yc, z in zc]
    V = -sum(f .* Vzc) / sum(f)

    if !isnothing(figdir)
        take(figdir)
        j = nx ÷ 2 + 1 # Vz plane through the sphere center
        Vz0 = @views (Vz[:, j - 1, :] .+ Vz[:, j, :]) ./ 2
        fig = Figure(size = (700, 600))
        ax = Axis(fig[1, 1]; aspect = 1, title = "Vz on the plane y = 0", xlabel = "x / r", ylabel = "z / r")
        h = heatmap!(ax, xc, zv, Vz0; colormap = :vik, colorrange = (-1, 1) .* maximum(abs, Vz0))
        lines!(ax, cos.(range(0, 2π; length = 200)), sin.(range(0, 2π; length = 200)); color = :black)
        Colorbar(fig[1, 2], h; label = "Vz · η / (Δρ g r²)")
        save(joinpath(figdir, "StokesLaw_DYREL.png"), fig)
    end

    finalize_global_grid(; finalize_MPI = finalize_MPI)

    return (; V, stokes, grid, iters)
end

# sinking velocity against r/L for several viscosity ratios, at a fixed number of cells per radius
function stokes_law_sweep(;
        λs = (1.0, 1.0e2), Ls = (4.0, 6.0, 8.0, 12.0, 16.0), cells_per_radius = 4, figdir = "StokesLaw_DYREL"
    )
    take(figdir)
    fig = Figure(size = (700, 500))
    ax = Axis(fig[1, 1]; xlabel = "r / L", ylabel = "V / V_HR")
    r_L = range(0, 0.3; length = 100)
    results = map(enumerate(λs)) do (c, λ)
        V = map(Ls) do L
            nx = round(Int, cells_per_radius * L)
            r = stokes_law_DYREL(; nx, L, λ, init_MPI = !JustRelax.MPI.Initialized())
            println(
                "λ = $λ, L/r = $L, $(nx)³ cells: V / V_HR = $(r.V / hr_velocity(λ)), " *
                    "first-order wall prediction $(wall_factor(1 / L, λ)), $(r.iters.iter) iterations"
            )
            r.V
        end
        lines!(ax, r_L, wall_factor.(r_L, λ); color = Cycled(c), label = "λ = $λ")
        scatter!(ax, 1 ./ collect(Ls), collect(V) ./ hr_velocity(λ); color = Cycled(c))
        V
    end
    axislegend(ax; position = :lb)
    save(joinpath(figdir, "StokesLaw_DYREL_sweep.png"), fig)
    return results
end

if abspath(PROGRAM_FILE) == @__FILE__
    (; V) = stokes_law_DYREL(; figdir = "StokesLaw_DYREL")
    println("sinking velocity: DYREL = $V, Hadamard-Rybczynski with wall correction = $(hr_velocity(1.0) * wall_factor(1 / 8, 1.0))")
end
