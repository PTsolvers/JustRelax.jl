# Viscoelastic stress relaxation, solved with DYREL.
# A homogeneous Maxwell material at rest starts with a deviatoric stress τxx = -τyy = τ0,
# which decays as τxx(t) = τ0·exp(-G·t/η).
# Setup after the ASPECT `viscoelastic_relaxation` benchmark (η = 1e22 Pa s, G = 1e10 Pa, τ0 = 20 MPa).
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

solution(τ0, t, G, η) = τ0 * exp(-G * t / η)

function main(
        igg; nx = 32, ny = 32, lx = 100.0e3, ly = 100.0e3, endtime = 250, dt_kyr = 1.0,
        η0 = 1.0e22, G = 1.0e10, τ0 = 20.0e6, figdir = "ViscoelasticRelaxation_DYREL"
    )
    ni = nx, ny
    li = lx, ly
    grid = Geometry(ni, li; origin = (0.0, 0.0))

    kyr = 1.0e3 * 365.25 * 3600 * 24
    ttot = endtime * kyr
    dt = dt_kyr * kyr

    el = ConstantElasticity(; G = G, ν = 0.49)
    rheology = (
        SetMaterialParams(;
            Phase = 1,
            Density = ConstantDensity(; ρ = 0.0),
            Gravity = ConstantGravity(; g = 0.0),
            CompositeRheology = CompositeRheology((LinearViscous(; η = η0), el)),
            Elasticity = el,
        ),
    )
    phase_ratios = PhaseRatios(backend_JP, length(rheology), ni)
    phase_ratios.center.data .= 1.0
    phase_ratios.vertex.data .= 1.0

    stokes = StokesArrays(backend, ni)
    ρg = @zeros(ni...), @zeros(ni...)
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt = dt)
    compute_viscosity!(stokes, phase_ratios, args, rheology, (-Inf, Inf))

    # initial stress, on the current and old stress tensors at centers and vertices
    for τ in (stokes.τ, stokes.τ_o)
        fill!(τ.xx, τ0); fill!(τ.xx_v, τ0)
        fill!(τ.yy, -τ0); fill!(τ.yy_v, -τ0)
    end

    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = true, right = true, top = true, bot = true),
    )
    flow_bcs!(stokes, flow_bcs)
    update_halo!(@velocity(stokes)...)

    dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, dt; ϵ = 1.0e-8)

    t = 0.0
    tt, τxx, τxx_sol = [0.0], [τ0], [τ0]
    while t < ttot
        solve_DYREL!(
            stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, dt, igg;
            kwargs = (;
                verbose_PH = false,
                verbose_DR = false,
                iterMax = 50.0e3,
                viscosity_cutoff = (-Inf, Inf),
            )
        )
        t += dt
        push!(tt, t / kyr)
        push!(τxx, maximum(stokes.τ.xx))
        push!(τxx_sol, solution(τ0, t, G, η0))
    end

    if !isnothing(figdir)
        take(figdir)
        fig = Figure(size = (800, 600))
        ax = Axis(fig[1, 1]; xlabel = "t [kyr]", ylabel = "τxx [MPa]")
        lines!(ax, tt, τxx_sol ./ 1.0e6; label = "analytic", linewidth = 3, color = :black)
        scatter!(ax, tt[1:10:end], τxx[1:10:end] ./ 1.0e6; label = "DYREL")
        axislegend(ax; position = :rt)
        save(joinpath(figdir, "ViscoelasticRelaxation_DYREL.png"), fig)
    end

    return tt, τxx, τxx_sol
end

if abspath(PROGRAM_FILE) == @__FILE__
    nx = ny = 32
    igg = IGG(init_global_grid(nx, ny, 1; init_MPI = true)...)
    main(igg; nx = nx, ny = ny)
end
