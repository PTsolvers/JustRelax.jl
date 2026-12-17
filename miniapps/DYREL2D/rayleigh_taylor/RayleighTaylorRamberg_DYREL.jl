# Rayleigh-Taylor instability growth rate, solved with DYREL.
# A dense layer (ρ1, η1, thickness h1) overlies a light one (ρ2, η2, thickness h2); the interface
# is perturbed by Δ·cos(2πx/λ). One instantaneous solve gives the interface velocity, which the
# linear stability analysis of Ramberg (1968, Phys. Earth Planet. Inter. 1, 427-447) predicts as
#   vy/Δ = -K·(ρ1 - ρ2)·h2·g / (2·η2).
# Setup after the ASPECT `rayleigh_taylor_instability` benchmark: free slip on the sides, no slip
# at the top and bottom.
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

# growth factor K of Ramberg (1968)
function ramberg_K(η1, η2, h1, h2, λ)
    ϕ1, ϕ2 = 2π * h1 / λ, 2π * h2 / λ
    d1 = cosh(2ϕ1) - 1 - 2ϕ1^2
    d2 = cosh(2ϕ2) - 1 - 2ϕ2^2
    ηr = η1 / η2
    c11 = ηr * 2ϕ1^2 / d1 - 2ϕ2^2 / d2
    d12 = ηr * (sinh(2ϕ1) - 2ϕ1) / d1 + (sinh(2ϕ2) - 2ϕ2) / d2
    i21 = ηr * ϕ2 * (sinh(2ϕ1) + 2ϕ1) / d1 + ϕ2 * (sinh(2ϕ2) + 2ϕ2) / d2
    j22 = ηr * 2ϕ1^2 * ϕ2 / d1 - 2ϕ2^3 / d2
    return -d12 / (c11 * j22 - d12 * i21)
end

ramberg_velocity(Δ, ρ1, ρ2, η1, η2, h1, h2, λ, g) =
    -ramberg_K(η1, η2, h1, h2, λ) * (ρ1 - ρ2) * h2 * g / (2 * η2) * Δ

# phase 1 fills the part of each cell above the interface: the sub-cell amplitude Δ is carried
# by the phase ratio
@parallel_indices (i, j) function init_phases!(phases, x, y, dy, h2, Δ, λ)
    y_interface = h2 + Δ * cos(2π * x[i] / λ)
    f = clamp((y[j] + dy / 2 - y_interface) / dy, 0.0, 1.0)
    @index phases[1, i, j] = f
    @index phases[2, i, j] = 1 - f
    return nothing
end

function rayleigh_taylor_DYREL(;
        nx = 128, ny = nx, λ = 256.0e3, η1 = 1.0e21, η2 = 1.0e21, ρ1 = 3300.0, ρ2 = 3000.0,
        Δ = 3.0e3, g = 10.0, lx = 512.0e3, ly = 512.0e3, ϵ = 1.0e-8,
        init_MPI = true, finalize_MPI = false, figdir = nothing
    )
    iseven(ny) || throw(ArgumentError("`ny` must be even to place a Vy row on the interface"))
    ni = nx, ny
    li = lx, ly
    h1 = h2 = ly / 2
    igg = IGG(init_global_grid(nx, ny, 1; init_MPI = init_MPI)...)
    grid = Geometry(ni, li; origin = (0.0, 0.0))
    (; xci, xvi) = grid
    dy = ly / ny
    dt = Inf

    rheology = (
        SetMaterialParams(;
            Phase = 1,
            Density = ConstantDensity(; ρ = ρ1),
            Gravity = ConstantGravity(; g = g),
            CompositeRheology = CompositeRheology((LinearViscous(; η = η1),)),
        ),
        SetMaterialParams(;
            Phase = 2,
            Density = ConstantDensity(; ρ = ρ2),
            Gravity = ConstantGravity(; g = g),
            CompositeRheology = CompositeRheology((LinearViscous(; η = η2),)),
        ),
    )
    phase_ratios = PhaseRatios(backend_JP, length(rheology), ni)
    @parallel (@idx ni) init_phases!(phase_ratios.center, xci..., dy, h2, Δ, λ)
    @parallel (@idx ni .+ 1) init_phases!(phase_ratios.vertex, xvi..., dy, h2, Δ, λ)

    stokes = StokesArrays(backend, ni)
    ρg = @zeros(ni...), @zeros(ni...)
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt = dt)
    compute_ρg!(ρg[2], phase_ratios, rheology, args)
    compute_viscosity!(stokes, phase_ratios, args, rheology, (-Inf, Inf))

    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = true, right = true, top = false, bot = false),
        no_slip = (left = false, right = false, top = true, bot = true),
    )
    flow_bcs!(stokes, flow_bcs)
    update_halo!(@velocity(stokes)...)

    dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, dt; ϵ = ϵ)
    solve_DYREL!(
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

    # Vy row on the unperturbed interface y = h2
    vy = maximum(abs, @views Array(stokes.V.Vy)[2:(end - 1), ny ÷ 2 + 1])
    vy_ramberg = abs(ramberg_velocity(Δ, ρ1, ρ2, η1, η2, h1, h2, λ, g))

    if !isnothing(figdir)
        take(figdir)
        fig = Figure(size = (700, 600))
        ax = Axis(fig[1, 1]; aspect = 1, title = "Vy [m/s]", xlabel = "x [km]", ylabel = "y [km]")
        h = heatmap!(ax, xci[1] ./ 1.0e3, xvi[2] ./ 1.0e3, Array(stokes.V.Vy)[2:(end - 1), :]; colormap = :vik)
        Colorbar(fig[1, 2], h)
        save(joinpath(figdir, "RayleighTaylorRamberg_DYREL.png"), fig)
    end

    finalize_global_grid(; finalize_MPI = finalize_MPI)

    return vy, vy_ramberg, stokes
end

# interface velocity against ϕ1 = 2π·h1/λ for several viscosity ratios
function rayleigh_taylor_sweep(;
        λs = (64.0e3, 128.0e3, 256.0e3), η2s = (1.0e20, 1.0e21, 1.0e22, 1.0e23), nx = 128,
        figdir = "RayleighTaylorRamberg_DYREL"
    )
    η1, h, Δ, ρ1, ρ2, g = 1.0e21, 256.0e3, 3.0e3, 3300.0, 3000.0, 10.0
    take(figdir)
    fig = Figure(size = (700, 500))
    ax = Axis(fig[1, 1]; xscale = log10, yscale = log10, xlabel = "ϕ1 = 2π·h1/λ", ylabel = "|vy| [m/s]")
    results = map(η2s) do η2
        vy = map(λ -> first(rayleigh_taylor_DYREL(; nx, λ, η2, init_MPI = !JustRelax.MPI.Initialized())), λs)
        ϕ = 10 .^ range(log10(2π * h / 512.0e3), log10(2π * h / 32.0e3); length = 100)
        lines!(ax, ϕ, [abs(ramberg_velocity(Δ, ρ1, ρ2, η1, η2, h, h, 2π * h / ϕi, g)) for ϕi in ϕ]; label = "η2/η1 = $(round(η2 / η1; digits = 2))")
        scatter!(ax, [2π * h / λ for λ in λs], collect(vy))
        vy
    end
    axislegend(ax; position = :lb)
    save(joinpath(figdir, "RayleighTaylorRamberg_DYREL_sweep.png"), fig)
    return results
end

if abspath(PROGRAM_FILE) == @__FILE__
    vy, vy_ramberg, = rayleigh_taylor_DYREL(; figdir = "RayleighTaylorRamberg_DYREL")
    println("interface velocity: DYREL = $vy m/s, Ramberg = $vy_ramberg m/s")
end
