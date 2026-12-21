# Pressure-driven flow of a power-law fluid in a channel, solved with DYREL.
# Unit square, no slip at the top and bottom, periodic in x. A uniform body force f along x stands for
# the pressure gradient. With ε̇ = (τ/η0)^m, the stress is τxy = f(1/2 - y) and
#   Vx(y) = 2(f/η0)^m / (m + 1) · ((1/2)^(m + 1) - |y - 1/2|^(m + 1)).
# Reference: Turcotte & Schubert, Geodynamics, Cambridge University Press (channel flow with a power-law
# rheology).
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

channel_velocity(y, f, η0, m) = 2 * (f / η0)^m / (m + 1) * (0.5^(m + 1) - abs(y - 0.5)^(m + 1))

# `m` is the stress exponent. Returns the relative L2 error of Vx, the heights, Vx and the solution.
function main(igg; nx = 16, ny = 64, m = 3, f = 1.0, η0 = 0.25, ϵ = 1.0e-8, figdir = nothing)
    ni = nx, ny
    grid = Geometry(ni, (1.0, 1.0); origin = (0.0, 0.0))
    dt = Inf

    rheology = (
        SetMaterialParams(;
            Phase = 1,
            Density = ConstantDensity(; ρ = 0.0),
            Gravity = ConstantGravity(; g = 0.0),
            # PowerlawViscous raises the strain rate to `n`, the inverse of the stress exponent
            CompositeRheology = CompositeRheology((PowerlawViscous(; η0 = η0, n = 1 / m, ε0 = 1.0),)),
        ),
    )
    phase_ratios = PhaseRatios(backend_JP, length(rheology), ni)
    phase_ratios.center.data .= 1.0
    phase_ratios.vertex.data .= 1.0

    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = false, right = false, top = false, bot = false),
        no_slip = (left = false, right = false, top = true, bot = true),
        periodic = (left = true, right = true, top = false, bot = false),
    )
    stokes = StokesArrays(backend, ni, flow_bcs)
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt = dt)
    # the momentum residual is ∇·τ - ∇P - ρg, so the body force f enters as ρg = -f
    ρg = @zeros(ni...), @zeros(ni...)
    fill!(ρg[1], -f)

    # the viscosity is infinite at rest and at the centre of the channel: start from a Newtonian profile
    # and cap it
    viscosity_cutoff = (-Inf, 1.0e3)
    yVx = Array(grid.xi_vel[1][2])
    stokes.V.Vx .= PTArray(backend)([channel_velocity(y, f, η0, 1) for _ in 1:(nx + 1), y in yVx])
    flow_bcs!(stokes, flow_bcs)
    update_halo!(@velocity(stokes)...)
    fill!(stokes.ε.xy, 1.0) # strain rate for the first viscosity
    compute_viscosity!(stokes, phase_ratios, args, rheology, viscosity_cutoff)

    dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, dt; ϵ = ϵ)
    iters = solve_DYREL!(
        stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, dt, igg;
        kwargs = (;
            verbose_PH = false,
            verbose_DR = false,
            iterMax = 1.0e6,
            total_iterMax = 1.0e6,
            update_material = false, # keep the prescribed body force
            viscosity_relaxation = 1.0e-1,
            viscosity_cutoff = viscosity_cutoff,
        )
    )
    iters.converged || error("DYREL did not converge")

    y = yVx[2:(end - 1)]
    Vx = Array(stokes.V.Vx)[1, 2:(end - 1)]
    sol = channel_velocity.(y, f, η0, m)
    err = sqrt(sum(abs2, Vx .- sol) / sum(abs2, sol))

    if !isnothing(figdir)
        take(figdir)
        fig = Figure(size = (600, 500))
        ax = Axis(fig[1, 1]; xlabel = "Vx", ylabel = "y")
        lines!(ax, sol, y; label = "analytical", linewidth = 3, color = :black)
        scatter!(ax, Vx, y; label = "DYREL")
        axislegend(ax; position = :lc)
        save(joinpath(figdir, "PowerLawChannel_DYREL.png"), fig)
    end

    return err, y, Vx, sol
end

if abspath(PROGRAM_FILE) == @__FILE__
    nx, ny = 16, 64
    igg = IGG(init_global_grid(nx, ny, 1; init_MPI = true)...)
    err, = main(igg; nx = nx, ny = ny, figdir = "PowerLawChannel_DYREL")
    println("relative L2 error of Vx: $err")
end
