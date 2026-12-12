# Donea & Huerta (2003) manufactured Stokes solution, solved with DYREL.
# Unit square, η = 1, no slip on every wall, and a polynomial body force chosen so that
#   u = x²(1-x)²(2y - 6y² + 4y³),  v = -y²(1-y)²(2x - 6x² + 4x³),  p = x(1-x) - 1/6.
# Reference: Donea & Huerta, Finite Element Methods for Flow Problems, Wiley (2003).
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

using GeoParams, CairoMakie

dh_vx(x, y) = x^2 * (1 - x)^2 * (2y - 6y^2 + 4y^3)
dh_vy(x, y) = -y^2 * (1 - y)^2 * (2x - 6x^2 + 4x^3)
dh_p(x, y) = x * (1 - x) - 1 / 6
dh_bx(x, y) = (12 - 24y) * x^4 + (-24 + 48y) * x^3 + (-48y + 72y^2 - 48y^3 + 12) * x^2 +
    (-2 + 24y - 72y^2 + 48y^3) * x + 1 - 4y + 12y^2 - 8y^3
dh_by(x, y) = (8 - 48y + 48y^2) * x^3 + (-12 + 72y - 72y^2) * x^2 +
    (4 - 24y + 48y^2 - 48y^3 + 24y^4) * x - 12y^2 + 24y^3 - 12y^4

function donea_huerta_DYREL(;
        nx = 64, ny = nx, ϵ = 1.0e-9, init_MPI = true, finalize_MPI = false, figdir = nothing
    )
    ni = nx, ny
    li = 1.0, 1.0
    igg = IGG(init_global_grid(nx, ny, 1; init_MPI = init_MPI)...)
    grid = Geometry(ni, li; origin = (0.0, 0.0))
    (; xci, xvi) = grid
    dt = Inf

    rheology = (
        SetMaterialParams(;
            Phase = 1,
            Density = ConstantDensity(; ρ = 0.0),
            Gravity = ConstantGravity(; g = 0.0),
            CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0),)),
        ),
    )
    phase_ratios = PhaseRatios(backend_JP, length(rheology), ni)
    phase_ratios.center.data .= 1.0
    phase_ratios.vertex.data .= 1.0

    stokes = StokesArrays(backend, ni)
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt = dt)
    compute_viscosity!(stokes, phase_ratios, args, rheology, (-Inf, Inf))

    # the momentum residual is ∇·τ - ∇P - ρg, so a body force b enters as ρg = -b
    ρg = (
        PTArray(backend)([-dh_bx(x, y) for x in xci[1], y in xci[2]]),
        PTArray(backend)([-dh_by(x, y) for x in xci[1], y in xci[2]]),
    )

    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = false, right = false, top = false, bot = false),
        no_slip = (left = true, right = true, top = true, bot = true),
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
            update_material = false, # keep the prescribed body force
        )
    )

    # L2 errors on the staggered nodes; P is defined up to a constant with no slip everywhere
    Vx = Array(stokes.V.Vx)[:, 2:(end - 1)]
    Vy = Array(stokes.V.Vy)[2:(end - 1), :]
    P = Array(stokes.P)
    P .-= sum(P) / length(P)
    dA = prod(li ./ ni)
    L2(num, f, x, y) = sqrt(sum(abs2, num .- [f(xi, yi) for xi in x, yi in y]) * dA)
    errors = (
        vx = L2(Vx, dh_vx, xvi[1], xci[2]),
        vy = L2(Vy, dh_vy, xci[1], xvi[2]),
        p = L2(P, dh_p, xci...),
    )

    if !isnothing(figdir)
        take(figdir)
        fig = Figure(size = (1300, 400))
        for (k, (A, x, y, title)) in enumerate(
                ((Vx, xvi[1], xci[2], "Vx"), (Vy, xci[1], xvi[2], "Vy"), (P, xci..., "P"))
            )
            ax = Axis(fig[1, 2k - 1]; aspect = 1, title = title)
            h = heatmap!(ax, x, y, A; colormap = :vik)
            Colorbar(fig[1, 2k], h)
        end
        save(joinpath(figdir, "DoneaHuerta_DYREL.png"), fig)
    end

    finalize_global_grid(; finalize_MPI = finalize_MPI)

    return errors, stokes, iters
end

function donea_huerta_convergence(; resolutions = (16, 32, 64, 128), figdir = "DoneaHuerta_DYREL")
    errors = map(resolutions) do n
        first(donea_huerta_DYREL(; nx = n, init_MPI = !JustRelax.MPI.Initialized()))
    end
    h = 1 ./ collect(resolutions)

    take(figdir)
    fig = Figure(size = (600, 500))
    ax = Axis(fig[1, 1]; xscale = log10, yscale = log10, xlabel = "h", ylabel = "L2 error")
    for field in (:vx, :vy, :p)
        scatterlines!(ax, h, [getfield(e, field) for e in errors]; label = string(field))
    end
    lines!(ax, h, errors[1].vx .* (h ./ h[1]) .^ 2; color = :black, linestyle = :dash, label = "h²")
    axislegend(ax; position = :rb)
    save(joinpath(figdir, "DoneaHuerta_DYREL_convergence.png"), fig)

    return h, errors
end

if abspath(PROGRAM_FILE) == @__FILE__
    donea_huerta_DYREL(; nx = 64, figdir = "DoneaHuerta_DYREL")
end
