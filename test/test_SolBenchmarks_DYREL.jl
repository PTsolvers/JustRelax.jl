push!(LOAD_PATH, "..")
@static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    using AMDGPU
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    import CUDA
end

using Test
using GeoParams
using JustRelax, JustRelax.JustRelax2D
using ParallelStencil, ParallelStencil.FiniteDifferences2D

const backend_JR = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    @init_parallel_stencil(AMDGPU, Float64, 2)
    AMDGPUBackend
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    @init_parallel_stencil(CUDA, Float64, 2)
    CUDABackend
else
    @init_parallel_stencil(Threads, Float64, 2)
    CPUBackend
end

using JustPIC
using ExactFieldSolutions, LinearAlgebra, Statistics
import JustPIC.GridGeometryUtils as GGU
const backend_JP = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    AMDGPU.ROCBackend
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    CUDA.CUDABackend
else
    JustPIC.CPU
end

# single trivial phase everywhere: viscosity/density are supplied directly via `args`
function init_single_phase!(phase_ratios)
    ni = size(phase_ratios.center)
    @parallel_indices (i, j) function _init!(phases)
        @index phases[1, i, j] = 1.0
        return nothing
    end
    @parallel (@idx ni) _init!(phase_ratios.center)
    @parallel (@idx ni .+ 1) _init!(phase_ratios.vertex)
    return nothing
end

# viscosity passthrough: η is whatever `args.η_target` holds at this cell (SolKz)
@inline passthrough_εII(a::CustomRheology, TauII; η_target = 1.0, kwargs...) = TauII / η_target * 0.5
@inline passthrough_τII(a::CustomRheology, EpsII; η_target = 1.0, kwargs...) = 2.0 * η_target * EpsII

# density passthrough: ρ is whatever `args.ρ_target` holds at this cell (SolCx, SolKz). The field
# travels through `args` rather than inside the rheology, because a `MaterialParams` holding an
# array is not a bitstype and cannot be passed to a GPU kernel.
struct PassthroughDensity <: AbstractDensity{Float64} end
@inline GeoParams.compute_density(::PassthroughDensity, args) = args.ρ_target

function solve_sol_benchmark(rheology, phase_ratios, args, flow_bcs, grid, dt, igg; γfact, ϵ, iterMax, variational, global_penalty = true, anderson_PH = 0)
    ni = size(phase_ratios.center)
    stokes = StokesArrays(backend_JR, ni)
    ρg = @zeros(ni...), @zeros(ni...)
    compute_ρg!(ρg[2], phase_ratios, rheology, args)
    compute_viscosity!(stokes, phase_ratios, args, rheology, (-Inf, Inf))
    flow_bcs!(stokes, flow_bcs)
    update_halo!(@velocity(stokes)...)

    kwargs = (;
        verbose_PH = false, verbose_DR = false,
        iterMax = iterMax, total_iterMax = iterMax,
        nout = 100, rel_drop = 0.1,
        linear_viscosity = true, viscosity_cutoff = (-Inf, Inf), anderson_PH,
    )

    if variational
        ϕ = RockRatio(backend_JR, ni)
        update_rock_ratio!(ϕ, phase_ratios, 0)
        dyrel = DYREL(backend_JR, stokes, rheology, phase_ratios, ϕ, grid.di, dt; ϵ, γfact, global_penalty)
        iters = solve_VariationalDYREL!(stokes, ρg, dyrel, flow_bcs, phase_ratios, ϕ, rheology, args, grid, dt, igg; kwargs)
    else
        dyrel = DYREL(backend_JR, stokes, rheology, phase_ratios, grid.di, dt; ϵ, γfact, global_penalty)
        iters = solve_DYREL!(stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, dt, igg; kwargs)
    end
    return stokes, iters
end

# Relative L2 errors of P, Vx and Vy against the analytical solution `sol`, evaluated at the
# staggered locations; P is compared up to a constant, which velocity boundary conditions leave
# free. `sign = -1` flips the analytical (P, V) pair for a body force of the opposite sign.
function analytical_error(stokes, ni, sol; sign = 1, li = (1.0, 1.0))
    grid = Geometry(ni, li; origin = (0.0, 0.0))
    xc, yc = grid.xci
    xv, yv = grid.xvi
    P = [sign * sol((x, y)).p for x in xc, y in yc]
    Vx = [sign * sol((x, y)).V.x for x in xv, y in yc]
    Vy = [sign * sol((x, y)).V.y for x in xc, y in yv]
    Pnum = Array(stokes.P)
    rel(A, B) = norm(A .- B) / norm(B)
    return (
        P = rel(Pnum .- mean(Pnum), P .- mean(P)),
        Vx = rel(Array(stokes.V.Vx)[:, 2:(end - 1)], Vx),
        Vy = rel(Array(stokes.V.Vy)[2:(end - 1), :], Vy),
    )
end

# ------------------------------------------------------------------------------------ #
# SolCx: viscosity jump across x = 0.5
# ------------------------------------------------------------------------------------ #
# Phase 1 (η = 1) left of the jump, phase 2 (η = Δη) right of it: each center and vertex holds
# the fraction of its control volume (the cell, or the dual cell clipped at the walls) on either
# side, which is continuous in x, so round-off cannot flip a point lying on the jump
@parallel_indices (i, j) function solcx_phases!(phases, x, dx, lx)
    a, b = max(x[i] - dx / 2, 0), min(x[i] + dx / 2, lx)
    f = clamp((0.5 - a) / (b - a), 0, 1)
    @index phases[1, i, j] = f
    @index phases[2, i, j] = 1 - f
    return nothing
end

function solcx_density(xci, ni)
    xc, yc = xci
    ρ = @zeros(ni...)
    @parallel_indices (i, j) function _density!(ρ, xc, yc)
        ρ[i, j] = sin(π * yc[j]) * cos(π * xc[i])
        return nothing
    end
    @parallel (@idx ni) _density!(ρ, xc, yc)
    return ρ
end

function run_solcx(igg, nx, ny; variational, Δη = 1.0e6, γfact = 20, ϵ = 1.0e-6, global_penalty = false)
    ni = nx, ny
    li = 1.0, 1.0
    grid = Geometry(ni, li; origin = (0.0, 0.0))
    dt = 1.0

    ρ = solcx_density(grid.xci, ni)
    material(phase, η) = SetMaterialParams(;
        Phase = phase, Density = PassthroughDensity(),
        Gravity = ConstantGravity(; g = 1.0), CompositeRheology = CompositeRheology((LinearViscous(; η),)),
    )
    rheology = (material(1, 1.0), material(2, Δη))
    phase_ratios = PhaseRatios(backend_JP, length(rheology), ni)
    @parallel (@idx ni) solcx_phases!(phase_ratios.center, grid.xci[1], li[1] / nx, li[1])
    @parallel (@idx ni .+ 1) solcx_phases!(phase_ratios.vertex, grid.xvi[1], li[1] / nx, li[1])

    args = (; T = @zeros(ni .+ 2...), P = @zeros(ni...), dt = dt, ρ_target = ρ)
    flow_bcs = VelocityBoundaryConditions(; free_slip = (left = true, right = true, top = true, bot = true))

    # Local penalty: with a 1e6 viscosity step, a penalty scaled by the mean viscosity is
    # ~5e6 times the weak-side viscosity and the momentum solve exceeds `iterMax`.
    return solve_sol_benchmark(rheology, phase_ratios, args, flow_bcs, grid, dt, igg; γfact, ϵ, iterMax = 5.0e3 * nx, variational, global_penalty)
end

# ------------------------------------------------------------------------------------ #
# SolKz: smooth exponential viscosity in y
# ------------------------------------------------------------------------------------ #
function solkz_viscosity(xci, ni; B = log(1.0e6))
    _, yc = xci
    η = @zeros(ni...)
    @parallel_indices (i, j) function _viscosity!(η, yc, B)
        η[i, j] = exp(B * yc[j])
        return nothing
    end
    @parallel (@idx ni) _viscosity!(η, yc, B)
    return η
end

function solkz_density(xci, ni; km = 2)
    xc, yc = xci
    ρ = @zeros(ni...)
    @parallel_indices (i, j) function _density!(ρ, xc, yc, km)
        ρ[i, j] = -sin(km * yc[j]) * cos(3 * π * xc[i])
        return nothing
    end
    @parallel (@idx ni) _density!(ρ, xc, yc, km)
    return ρ
end

function run_solkz(igg, nx, ny; variational, Δη = 1.0e6, km = 2, γfact = 3, ϵ = 1.0e-6, anderson_PH = 0, global_penalty = true)
    ni = nx, ny
    li = 1.0, 1.0
    grid = Geometry(ni, li; origin = (0.0, 0.0))
    dt = 0.1

    η_target = solkz_viscosity(grid.xci, ni; B = log(Δη))
    ρ = solkz_density(grid.xci, ni; km = km)
    creep = CustomRheology(passthrough_εII, passthrough_τII, NamedTuple())
    rheology = (
        SetMaterialParams(;
            Phase = 1, Density = PassthroughDensity(),
            Gravity = ConstantGravity(; g = 1.0), CompositeRheology = CompositeRheology((creep,)),
        ),
    )
    phase_ratios = PhaseRatios(backend_JP, length(rheology), ni)
    init_single_phase!(phase_ratios)

    args = (; T = @zeros(ni .+ 2...), P = @zeros(ni...), dt = dt, η_target = η_target, ρ_target = ρ)
    flow_bcs = VelocityBoundaryConditions(; free_slip = (left = true, right = true, top = true, bot = true))

    return solve_sol_benchmark(rheology, phase_ratios, args, flow_bcs, grid, dt, igg; γfact, ϵ, iterMax = 5.0e3 * nx, variational, anderson_PH, global_penalty)
end

# ------------------------------------------------------------------------------------ #
# SolVi: circular viscous inclusion under pure shear
# ------------------------------------------------------------------------------------ #
function solvi_init_phases!(phase_ratios, xci, xvi, circle)
    ni = size(phase_ratios.center)
    @parallel_indices (i, j) function _init!(phases, xc, yc, circle)
        x, y = xc[i], yc[j]
        if GGU.inside(GGU.Point(x, y), circle)
            @index phases[1, i, j] = 0.0
            @index phases[2, i, j] = 1.0
        else
            @index phases[1, i, j] = 1.0
            @index phases[2, i, j] = 0.0
        end
        return nothing
    end
    @parallel (@idx ni) _init!(phase_ratios.center, xci..., circle)
    @parallel (@idx ni .+ 1) _init!(phase_ratios.vertex, xvi..., circle)
    return nothing
end

# analytical solution for an inclusion of radius rc at the center of the domain [0, lx] × [0, ly]
solvi_solution(; Δη = 1.0e3, rc = 0.2, εbg = 1.0, lx = 2.0, ly = 2.0) =
    X -> Stokes2D_Schmid2003_circle((X[1] - lx / 2, X[2] - ly / 2); params = (mm = 1.0, mc = Δη, rc, gr = 0.0, er = -εbg))

function run_solvi(igg, nx, ny; variational, Δη = 1.0e3, lx = 2.0, ly = 2.0, rc = 0.2, εbg = 1.0, ϵ = 1.0e-8)
    ni = nx, ny
    li = lx, ly
    grid = Geometry(ni, li; origin = (0.0, 0.0))
    (; xvi) = grid
    dt = 1.0

    η0 = 1.0
    ηi = Δη * η0
    rheology = (
        SetMaterialParams(;
            Phase = 1, Density = ConstantDensity(; ρ = 0.0), Gravity = ConstantGravity(; g = 0.0),
            CompositeRheology = CompositeRheology((LinearViscous(; η = η0),)),
        ),
        SetMaterialParams(;
            Phase = 2, Density = ConstantDensity(; ρ = 0.0), Gravity = ConstantGravity(; g = 0.0),
            CompositeRheology = CompositeRheology((LinearViscous(; η = ηi),)),
        ),
    )
    phase_ratios = PhaseRatios(backend_JP, length(rheology), ni)
    circle = GGU.Circle((lx / 2, ly / 2), rc)
    solvi_init_phases!(phase_ratios, grid.xci, xvi, circle)

    args = (; T = @zeros(ni .+ 2...), P = @zeros(ni...), dt = dt)
    # analytical velocity on every wall, ghost nodes included; with no face free_slip nor
    # no_slip, `flow_bcs!` leaves these values untouched
    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = false, right = false, top = false, bot = false),
        no_slip = (left = false, right = false, top = false, bot = false),
    )
    sol = solvi_solution(; Δη, rc, εbg, lx, ly)
    V(x, y) = sol((x, y)).V

    stokes = StokesArrays(backend_JR, ni)
    ρg = @zeros(ni...), @zeros(ni...)
    stokes.V.Vx .= PTArray(backend_JR)([V(x, y).x for x in grid.xi_vel[1][1], y in grid.xi_vel[1][2]])
    stokes.V.Vy .= PTArray(backend_JR)([V(x, y).y for x in grid.xi_vel[2][1], y in grid.xi_vel[2][2]])
    compute_viscosity!(stokes, phase_ratios, args, rheology, (-Inf, Inf))
    flow_bcs!(stokes, flow_bcs)
    update_halo!(@velocity(stokes)...)

    kwargs = (;
        verbose_PH = false, verbose_DR = false,
        iterMax = 100.0e3, total_iterMax = 200.0e3, nout = 100,
        linear_viscosity = true, viscosity_cutoff = (-Inf, Inf), anderson_PH = 3,
    )

    if variational
        ϕ = RockRatio(backend_JR, ni)
        update_rock_ratio!(ϕ, phase_ratios, 0)
        dyrel = DYREL(backend_JR, stokes, rheology, phase_ratios, ϕ, grid.di, dt; ϵ, global_penalty = false)
        iters = solve_VariationalDYREL!(stokes, ρg, dyrel, flow_bcs, phase_ratios, ϕ, rheology, args, grid, dt, igg; kwargs)
    else
        dyrel = DYREL(backend_JR, stokes, rheology, phase_ratios, grid.di, dt; ϵ, global_penalty = false)
        iters = solve_DYREL!(stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, dt, igg; kwargs)
    end
    return stokes, iters
end

# ------------------------------------------------------------------------------------ #
@testset "Sol benchmarks DYREL (plain and variational)" begin
    init_mpi = JustRelax.MPI.Initialized() ? false : true
    begin
        nx = ny = 32
        igg = IGG(init_global_grid(nx, ny, 1; init_MPI = init_mpi)...)

        @testset "SolCx" begin
            stokes, iters = run_solcx(igg, nx, ny; variational = false)
            stokes_vs, iters_vs = run_solcx(igg, nx, ny; variational = true)

            @test iters.converged
            @test iters_vs.converged
            @test all(isfinite, Array(stokes.P)) && all(isfinite, Array(stokes_vs.P))
            # discretization errors at 32², measured 2.2e-3 (P), 1.9e-2 (Vx) and 1.5e-2 (Vy)
            solcx = X -> Stokes2D_SolCx_Zhong1996(X; params = (ηA = 1.0, ηB = 1.0e6))
            e = analytical_error(stokes, (nx, ny), solcx; sign = -1)
            @test e.P < 3.0e-3
            @test e.Vx < 2.5e-2
            @test e.Vy < 2.0e-2
            # at full volume the variational solver evaluates the same vertex viscosity, so it
            # shares the plain bounds and references
            e = analytical_error(stokes_vs, (nx, ny), solcx; sign = -1)
            @test e.P < 3.0e-3
            @test e.Vx < 2.5e-2
            @test e.Vy < 2.0e-2
            # reference maxima from solves converged to ϵ = 1e-11
            @test maximum(abs, Array(stokes.V.Vx)) ≈ 0.0016305962988627785 rtol = 1.0e-3
            @test maximum(abs, Array(stokes.V.Vy)) ≈ 0.0035633230030781278 rtol = 1.0e-3
            @test maximum(abs, Array(stokes.P)) ≈ 0.2534200525147882 rtol = 1.0e-3
            @test maximum(abs, Array(stokes_vs.V.Vx)) ≈ 0.0016305962988627785 rtol = 1.0e-3
            @test maximum(abs, Array(stokes_vs.V.Vy)) ≈ 0.0035633230030781278 rtol = 1.0e-3
            @test maximum(abs, Array(stokes_vs.P)) ≈ 0.2534200525147882 rtol = 1.0e-3
        end

        @testset "SolKz" begin
            stokes, iters = run_solkz(igg, nx, ny; variational = false)
            stokes_vs, iters_vs = run_solkz(igg, nx, ny; variational = true)

            @test iters.converged
            @test iters_vs.converged
            @test all(isfinite, Array(stokes.P)) && all(isfinite, Array(stokes_vs.P))
            @test maximum(abs, Array(stokes.V.Vx)) ≈ 0.00010315600575163335 rtol = 1.0e-6
            @test maximum(abs, Array(stokes.V.Vy)) ≈ 6.045855247845517e-5 rtol = 1.0e-6
            @test maximum(abs, Array(stokes.P)) ≈ 0.09905995756760755 rtol = 1.0e-6
            @test maximum(abs, Array(stokes_vs.V.Vx)) ≈ 0.00010315648026599897 rtol = 1.0e-6
            @test maximum(abs, Array(stokes_vs.V.Vy)) ≈ 6.0458681359276525e-5 rtol = 1.0e-6
            @test maximum(abs, Array(stokes_vs.P)) ≈ 0.09905996022296583 rtol = 1.0e-6

            stokes, iters = run_solkz(igg, nx, ny; variational = false, anderson_PH = 3)
            stokes_vs, iters_vs = run_solkz(igg, nx, ny; variational = true, anderson_PH = 3)
            @test iters.converged
            @test iters_vs.converged
            # a residual of ϵ = 1e-6 leaves a pressure error of several percent at Δη = 1e6 with
            # the plain update; the accelerated update has to stay within these bounds
            solkz = X -> Stokes2D_SolKz_Zhong1996(X; params = (Δη = 1.0e6, B = log(1.0e6) / 2, km = 2, n = 3, σ = 1.0))
            e = analytical_error(stokes, (nx, ny), solkz)
            @test e.P < 4.0e-2
            @test e.Vx < 6.0e-3
            @test e.Vy < 8.0e-3
            e = analytical_error(stokes_vs, (nx, ny), solkz)
            @test e.P < 4.0e-2
            @test e.Vx < 6.0e-3
            @test e.Vy < 8.0e-3
            # reference maxima from solves converged to ϵ = 1e-11
            @test maximum(abs, Array(stokes.V.Vx)) ≈ 0.0001031561697245344 rtol = 1.0e-3
            @test maximum(abs, Array(stokes.V.Vy)) ≈ 6.045859033010519e-5 rtol = 1.0e-3
            @test maximum(abs, Array(stokes.P)) ≈ 0.09906051149834855 rtol = 1.0e-3
            @test maximum(abs, Array(stokes_vs.V.Vx)) ≈ 0.0001031561697245344 rtol = 1.0e-3
            @test maximum(abs, Array(stokes_vs.V.Vy)) ≈ 6.045859033010519e-5 rtol = 1.0e-3
            @test maximum(abs, Array(stokes_vs.P)) ≈ 0.09906051149834855 rtol = 1.0e-3
        end

        @testset "SolVi" begin
            stokes, iters = run_solvi(igg, nx, ny; variational = false)
            stokes_vs, iters_vs = run_solvi(igg, nx, ny; variational = true)

            @test iters.converged
            @test iters_vs.converged
            @test all(isfinite, Array(stokes.P)) && all(isfinite, Array(stokes_vs.P))
            # The inclusion radius spans 3.2 cells, so the pressure error is of the order of the
            # pressure itself. Measured: 1.49 (P), 1.17e-2 (Vx, Vy) for both solvers.
            for s in (stokes, stokes_vs)
                e = analytical_error(s, (nx, ny), solvi_solution(); li = (2.0, 2.0))
                @test e.P < 1.6
                @test e.Vx < 1.3e-2
                @test e.Vy < 1.3e-2
            end
            # reference maxima from solves converged to ϵ = 1e-11
            @test maximum(abs, Array(stokes.P)) ≈ 6.593898000671224 rtol = 1.0e-6
            @test maximum(abs, Array(stokes_vs.P)) ≈ 6.593898000671224 rtol = 1.0e-6
        end

        finalize_global_grid(; finalize_MPI = false)
    end

    # Observed order of the relative L2 error between n1 and n2 cells per direction
    function observed_order(run, (n1, n2), sol; kwargs...)
        e = map((n1, n2)) do m
            igg = IGG(init_global_grid(m, m, 1; init_MPI = false)...)
            stokes, iters = run(igg, m)
            @test iters.converged
            finalize_global_grid(; finalize_MPI = false)
            analytical_error(stokes, (m, m), sol; kwargs...)
        end
        return map((a, b) -> log(a / b) / log(n2 / n1), e[1], e[2])
    end

    @testset "Convergence order" begin
        # The viscosity jump at x = 0.5 lies on cell faces for an even number of cells and halves
        # the middle column of cells for an odd number. Measured: 1.99 for Vx, Vy and P on even
        # grids; 2.00 (Vx, Vy) and 1.07 (P) on odd grids.
        solcx = X -> Stokes2D_SolCx_Zhong1996(X; params = (ηA = 1.0, ηB = 1.0e6))
        o = observed_order((igg, n) -> run_solcx(igg, n, n; variational = false), (32, 64), solcx; sign = -1)
        @test o.Vx > 1.8
        @test o.Vy > 1.8
        @test o.P > 1.8
        o = observed_order((igg, n) -> run_solcx(igg, n, n; variational = false), (31, 63), solcx; sign = -1)
        @test o.Vx > 1.8
        @test o.Vy > 1.8
        @test o.P > 0.9

        # measured: 1.76 (Vx), 1.97 (Vy), 1.99 (P)
        solkz = X -> Stokes2D_SolKz_Zhong1996(X; params = (Δη = 1.0e6, B = log(1.0e6) / 2, km = 2, n = 3, σ = 1.0))
        run = (igg, n) -> run_solkz(igg, n, n; variational = false, γfact = 20, global_penalty = false, anderson_PH = 3)
        o = observed_order(run, (32, 64), solkz)
        @test o.Vx > 1.5
        @test o.Vy > 1.5
        @test o.P > 1.5

        # The inclusion boundary does not follow the grid, and the order between two grids varies
        # with the staircase that represents it. Measured: 1.29 (velocity), 0.78 (P)
        o = observed_order((igg, n) -> run_solvi(igg, n, n; variational = false), (64, 128), solvi_solution(); li = (2.0, 2.0))
        @test o.Vx > 1.1
        @test o.Vy > 1.1
        @test o.P > 0.6
    end

    init_mpi && JustRelax.MPI.Finalize()
end
