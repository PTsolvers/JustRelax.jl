push!(LOAD_PATH, "..")

@static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    using AMDGPU
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    import CUDA
end

using Test, Suppressor
using GeoParams
using JustRelax, JustRelax.JustRelax2D
using ParallelStencil

const backend = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    @init_parallel_stencil(AMDGPU, Float64, 2)
    JustRelax.AMDGPUBackend
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    @init_parallel_stencil(CUDA, Float64, 2)
    JustRelax.CUDABackend
else
    @init_parallel_stencil(Threads, Float64, 2)
    JustRelax.CPUBackend
end

using JustPIC
const backend_JP = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    AMDGPU.ROCBackend
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    CUDA.CUDABackend
else
    JustPIC.CPU
end

const TA = PTArray(backend)

# Internal kernels must come from the module initialized for the selected backend.
const JR2K = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    Base.get_extension(JustRelax, :JustRelaxAMDGPUExt).JustRelax2D
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    Base.get_extension(JustRelax, :JustRelaxCUDAExt).JustRelax2D
else
    JustRelax.JustRelax2D
end

@parallel_indices (i, j) function init_inclusion!(phases, xc, yc)
    inside = (xc[i] - 0.5)^2 + (yc[j] - 0.5)^2 ≤ 0.1^2
    @index phases[1, i, j] = inside ? 0.0 : 1.0
    @index phases[2, i, j] = inside ? 1.0 : 0.0
    return nothing
end

# Pure shear of a weak inclusion with a power-law viscosity (GeoParams' `PowerlawViscous`),
# started from a homogeneous shear with uniform η. The stress of that start balances exactly, so
# the momentum and continuity residuals vanish although η is far from the viscosity its stress
# implies; the solve must not stop there. Returns the converged η, the viscosity h(τ(η)) and the
# solver result. `ni` is the local grid of this rank.
function powerlaw_inclusion(igg; variational, ni = (16, 16), n = 1 / 3, viscosity_relaxation = 0.5)
    grid = Geometry(ni, (1.0, 1.0); origin = (0.0, 0.0))
    dt = 0.25
    cutoff = (1.0e-2, 1.0e2)
    elasticity = ConstantElasticity(; G = 1.0, Kb = 1.0e6)
    material(phase, η0) = SetMaterialParams(;
        Phase = phase,
        Density = ConstantDensity(; ρ = 0.0),
        Gravity = ConstantGravity(; g = 0.0),
        Elasticity = elasticity,
        CompositeRheology = CompositeRheology(
            (PowerlawViscous(; η0, n, ε0 = 1.0), elasticity)
        ),
    )
    rheology = (material(1, 1.0), material(2, 0.1))
    phase_ratios = PhaseRatios(backend_JP, length(rheology), ni)
    @parallel (@idx ni) init_inclusion!(phase_ratios.center, grid.xci...)
    @parallel (@idx ni .+ 1) init_inclusion!(phase_ratios.vertex, grid.xvi...)

    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = true, right = true, top = true, bot = true),
    )
    stokes = StokesArrays(backend, ni)
    ρg = @zeros(ni...), @zeros(ni...)
    args = (; T = @ones(ni .+ 2...), P = stokes.P, dt)
    stokes.viscosity.η .= 1.0
    stokes.viscosity.ηv .= 1.0
    xv, yv = Array.(grid.xvi)
    stokes.V.Vx .= TA([x - 0.5 for x in xv, _ in 1:(ni[2] + 2)])
    stokes.V.Vy .= TA([-(y - 0.5) for _ in 1:(ni[1] + 2), y in yv])
    flow_bcs!(stokes, flow_bcs)

    solver_kwargs = (;
        verbose_PH = false, verbose_DR = false, iterMax = 2.0e5, total_iterMax = 4.0e5,
        nout = 100, rel_drop = 1.0e-2, linear_viscosity = false, viscosity_relaxation,
        viscosity_cutoff = cutoff,
    )
    if variational
        ϕ = RockRatio(backend, ni)
        update_rock_ratio!(ϕ, phase_ratios, 0)
        dyrel = DYREL(backend, stokes, rheology, phase_ratios, ϕ, grid.di, dt; ϵ = 1.0e-8)
        info = solve_VariationalDYREL!(
            stokes, ρg, dyrel, flow_bcs, phase_ratios, ϕ, rheology, args, grid, dt, igg;
            solver_kwargs...,
        )
    else
        dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, dt; ϵ = 1.0e-8)
        info = solve_DYREL!(
            stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, dt, igg;
            solver_kwargs...,
        )
    end

    # The solve moves the stress into the history; restore the history it solved with.
    for τ_o in (stokes.τ_o.xx, stokes.τ_o.yy, stokes.τ_o.xy_c, stokes.τ_o.xx_v, stokes.τ_o.yy_v, stokes.τ_o.xy)
        fill!(τ_o, 0.0)
    end
    # stress from η and h(τ) from that stress, unrelaxed
    η = Array(stokes.viscosity.η)
    JR2K.compute_stress_viscosity_DYREL!(
        stokes, @zeros(ni...), @zeros(ni...), rheology, phase_ratios, 1.0, dt, 1.0, args, cutoff, false,
    )
    return η, Array(stokes.viscosity.η), info
end

JustRelax.MPI.Initialized() || JustRelax.MPI.Init()
nranks = JustRelax.MPI.Comm_size(JustRelax.MPI.COMM_WORLD)

if nranks == 1
    @testset "DYREL converges the nonlinear viscosity" begin
        igg = IGG(init_global_grid(16, 16, 1; init_MPI = false)...)
        @testset "$(variational ? "variational" : "standard") solver" for variational in (false, true)
            η, h = @suppress powerlaw_inclusion(igg; variational)
            @test maximum(abs.(h .- η) ./ η) < 1.0e-6
            variational || @test sum(log, η) ≈ 200.73706926926627 rtol = 1.0e-6
        end
        # With n > 1 the viscosity rises during the solve and outgrows the Gershgorin bound on the
        # pseudo-time step unless that bound is refreshed.
        @testset "$(variational ? "variational" : "standard") solver, rising viscosity" for variational in (false, true)
            η, h = @suppress powerlaw_inclusion(igg; variational, n = 3.0)
            @test maximum(abs.(h .- η) ./ η) < 1.0e-6
        end
        finalize_global_grid(; finalize_MPI = false)
    end
else
    # `test_dyrel_viscosity_residual_MPI.jl` runs this file on 2 ranks. The viscosity residual counts
    # each overlap cell on its owner only; a residual over all held cells includes overlap entries
    # that do not settle, and the plain solver then never converges.
    @testset "DYREL viscosity residual on 2 ranks" begin
        @test nranks == 2
        ni = (9, 16) # global 16 × 16 with an overlap of 2
        igg = IGG(init_global_grid(ni..., 1; dimx = 2, dimy = 1, dimz = 1, init_MPI = false, select_device = false)...)
        η, _, info = @suppress powerlaw_inclusion(igg; variational = false, ni)
        @test info.converged
        # the single-rank value of the sum of log η
        @test JR2K.sum_mpi((w, e) -> w ? log(e) : 0.0, JR2K.owned_cells(η), η) ≈ 200.73706926926627 rtol = 1.0e-6
        finalize_global_grid(; finalize_MPI = false)
    end
end
