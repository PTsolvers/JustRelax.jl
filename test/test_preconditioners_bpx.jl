push!(LOAD_PATH, "..")
@static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    using AMDGPU
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    import CUDA
end

using Test, Suppressor
using LinearAlgebra: Symmetric, cholesky, eigvals, opnorm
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

# module that compiles the kernels for the selected backend
const JR2D = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    Base.get_extension(JustRelax, :JustRelaxAMDGPUExt).JustRelax2D
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    Base.get_extension(JustRelax, :JustRelaxCUDAExt).JustRelax2D
else
    JustRelax.JustRelax2D
end

const device = PTArray(backend)
const all_sides = (left = true, right = true, top = true, bot = true)
const no_side = map(!, all_sides)
include("helpers_free_surface.jl")
include("helpers_preconditioners.jl")

# rheology and density read from `args`
@inline passthrough_εII(::CustomRheology, TauII; η_target = 1.0, kwargs...) = TauII / η_target * 0.5
@inline passthrough_τII(::CustomRheology, EpsII; η_target = 1.0, kwargs...) = 2.0 * η_target * EpsII
struct PassthroughDensity <: AbstractDensity{Float64} end
@inline GeoParams.compute_density(::PassthroughDensity, args) = args.ρ_target

@parallel_indices (i, j) function one_phase!(phases)
    @index phases[1, i, j] = 1.0
    return nothing
end

# The inclusion lies off the center. `Jacobi` keeps the mirror symmetry of a centered one, which hides
# its slowest modes, so centered models do not compare preconditioners.
in_inclusion(x, y) = hypot(x - 0.41, y - 0.56) < 0.2
const VISCOSITY = (;
    stiff = (x, y) -> in_inclusion(x, y) ? 1.0e3 : 1.0,
    weak = (x, y) -> in_inclusion(x, y) ? 1.0e-3 : 1.0,
    solcx = (x, y) -> x < 0.5 ? 1.0 : 1.0e3,
)

# Flow driven by a dense inclusion and a smooth load on the grid with the vertices `xv`, `yv`
function solve_model(igg, case, xv, yv; preconditioner, global_penalty, ϵ = 1.0e-6, nout = 20)
    ni = length(xv) - 1, length(yv) - 1
    grid = Geometry(device, xv, yv)
    xc, yc = map(Array, grid.xci)
    rheology = (
        SetMaterialParams(;
            Phase = 1, Density = PassthroughDensity(), Gravity = ConstantGravity(; g = 1.0),
            CompositeRheology = CompositeRheology((CustomRheology(passthrough_εII, passthrough_τII, NamedTuple()),)),
        ),
    )
    phase_ratios = PhaseRatios(backend_JP, 1, ni)
    @parallel (@idx ni) one_phase!(phase_ratios.center)
    @parallel (@idx ni .+ 1) one_phase!(phase_ratios.vertex)
    stokes = StokesArrays(backend, ni)
    ρg = @zeros(ni...), @zeros(ni...)
    args = (;
        η_target = device(VISCOSITY[case].(xc, yc')), ρ_target = device(@. sinpi(yc') * cospi(xc) + in_inclusion(xc, yc')),
        T = @zeros(ni .+ 2...), P = stokes.P, dt = 1.0,
    )
    flow_bcs = VelocityBoundaryConditions(; free_slip = all_sides)
    compute_ρg!(ρg[2], phase_ratios, rheology, args)
    compute_viscosity!(stokes, phase_ratios, args, rheology, (-Inf, Inf))
    dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, 1.0; ϵ, preconditioner, global_penalty)
    time = @elapsed out = solve_DYREL!(
        stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, 1.0, igg;
        verbose_PH = false, verbose_DR = false, linear_viscosity = true, iterMax = 4.0e5, total_iterMax = 4.0e5, nout, rel_drop = 0.1,
    )
    return (; out.iter, out.converged, time, dyrel, Vx = Array(stokes.V.Vx), Vy = Array(stokes.V.Vy), P = Array(stokes.P))
end

# largest relative difference of the velocities and the pressure
difference(a, b) = maximum(k -> maximum(abs, a[k] - b[k]) / maximum(abs, b[k]), (:Vx, :Vy, :P))

# State the solver hands to `build!` for a stiff, light inclusion below a free surface
function surface_context(n; dt, free_surface, ratio, flow_bcs)
    ni = (n, n)
    xv, yv = refined_vertices.(n, ratio)
    grid = Geometry(device, xv, yv; distributed = false, periodic = JustRelax.periodic_dims(flow_bcs))
    phase_ratios, ϕ = surface_phases(grid, ni, 0.75; x0 = 0.41), surface_rock_ratio(ni, xv, yv, 0.75)
    rheology = surface_rheology(LinearViscous(; η = 1.0), LinearViscous(; η = 1.0e2))
    stokes = StokesArrays(backend, ni, flow_bcs)
    ρg = @zeros(ni...), @zeros(ni...)
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt)
    compute_ρg!(ρg, phase_ratios, rheology, args; air_phase = AIR)
    compute_viscosity!(stokes, phase_ratios, ϕ, args, rheology, (1.0e-3, 1.0e3); air_phase = AIR)
    dyrel = DYREL(backend, stokes, rheology, phase_ratios, ϕ, grid.di, dt; preconditioner = BPX())
    return (;
        stokes, ϕ, air_phase = AIR, dyrel, fields = JR2D.dyrel_fields(dyrel, Val(2)), ρg, flow_bcs, grid, rheology,
        phase_ratios, dt, dirichlet = JustRelax.velocity_dirichlet(flow_bcs), free_surface, dim = Val(2),
    )
end

# Function `F!(R, V)` that writes the free-surface term of the momentum residual times the control volume
function surface_term(ctx)
    (; ϕ, ρg, dt, free_surface, dirichlet) = ctx
    (; di, _di) = ctx.grid
    ni = size(ρg[2])
    zero_c, zero_v = @zeros(ni...), @zeros((ni .+ 1)...)
    function residual(V)
        R = map(A -> fill!(similar(A), 0), (ctx.stokes.R.Rx, ctx.stokes.R.Ry))
        @parallel (@idx ni) JR2D.compute_PH_residual_V!(
            R..., V..., zero_c, zero_c, zero_c, zero_c, zero_v, zero_c, ρg[2], ϕ, _di.center, _di.vertex, dt * free_surface, dirichlet,
        )
        return R
    end
    body_force = residual(map(zero, (ctx.stokes.V.Vx, ctx.stokes.V.Vy)))
    return (R, V) -> scale_by_volume!(R, map(.-, residual(V), body_force), di)
end

function test_surface_shift(; kwargs...)
    ctx = surface_context(18; kwargs...)
    state = ctx.dyrel.preconditioner
    λmax = JR2D.build!(state, ctx)
    λ = JR2D.largest_eigenvalue!(state, ctx)
    δ = λmax - λ
    unknown = map(d -> .!iszero.(Array(d)), state.d)
    N = dense_matrix((z, r) -> (foreach(copyto!, state.R, r); JR2D.apply_preconditioner!(z, state)), unknown)
    A = dense_matrix((z, v) -> JR2D.apply_operator!(z, state, ctx, v), unknown)
    # the horizontal part couples the rows of `Vy` to the columns of `Vx`
    E = dense_matrix(surface_term(ctx), unknown)
    nx = count(unknown[1])
    E[:, (nx + 1):end] .= 0
    @test all(≥(0), N)
    U = cholesky(Symmetric(N)).U
    λ_symmetric = last(eigvals(Symmetric(U * A * U')))
    λ_true = eigvals(U * (A - E) * U')
    # largest real and imaginary parts of the quadratic form of `U E Uᵀ`
    shift = opnorm(U * E * U') / 2
    @test 0 < shift ≤ δ ≤ 5 * shift
    @test maximum(real, λ_true) ≤ λ_symmetric + δ
    @test maximum(real, λ_true) ≤ λmax
    @test minimum(real, λ_true) ≥ -δ
    @test maximum(abs ∘ imag, λ_true) ≤ δ
    return nothing
end

function on_grid(f, n)
    igg = IGG(init_global_grid(n, n, 1; init_MPI = !JustRelax.MPI.Initialized(), quiet = true)...)
    f(igg)
    finalize_global_grid(; finalize_MPI = false)
    return nothing
end

@testset "BPX preconditioner" begin
    # 66 cells are coarsened to 33, 16, 8 and 4: the last of the 16 holds three finer ones
    @testset "$n cells per axis, global_penalty = $global_penalty" for (n, ratios, global_penalty) in ((66, ((1, 1), (1, 8)), true), (32, ((1, 1),), false))
        on_grid(n) do igg
            @testset "$case, refinement $ratio" for case in keys(VISCOSITY), ratio in ratios
                xv, yv = refined_vertices.(n, ratio)
                jacobi, fsai, bpx = map((Jacobi(), FSAI(), BPX())) do preconditioner
                    @suppress solve_model(igg, case, xv, yv; preconditioner, global_penalty)
                end
                @test jacobi.converged && fsai.converged && bpx.converged
                @test bpx.iter < fsai.iter
                @test difference(bpx, jacobi) ≤ 1.0e-3
            end
        end
    end

    @testset "horizontal free-surface term" begin
        free_slip = VelocityBoundaryConditions(; free_slip = all_sides)
        no_slip = VelocityBoundaryConditions(; free_slip = no_side, no_slip = all_sides)
        test_surface_shift(; dt = 0.1, free_surface = true, ratio = (1, 1), flow_bcs = free_slip)
        test_surface_shift(; dt = 100.0, free_surface = 0.5, ratio = (1, 8), flow_bcs = free_slip)
        test_surface_shift(; dt = 100.0, free_surface = true, ratio = (1, 1), flow_bcs = no_slip)
        # the stabilization couples the rows on either side of a periodic seam
        periodic_x = VelocityBoundaryConditions(; free_slip = (left = false, right = false, top = true, bot = true), periodic = (left = true, right = true, top = false, bot = false))
        test_surface_shift(; dt = 0.1, free_surface = true, ratio = (1, 1), flow_bcs = periodic_x)
        test_surface_shift(; dt = 100.0, free_surface = 0.5, ratio = (8, 8), flow_bcs = periodic_x)

        ctx = surface_context(18; dt = 0.1, free_surface = false, ratio = (1, 1), flow_bcs = free_slip)
        state = ctx.dyrel.preconditioner
        @test JR2D.build!(state, ctx) == JR2D.largest_eigenvalue!(state, ctx)

        ctx = surface_context(18; dt = 1.0e5, free_surface = true, ratio = (1, 1), flow_bcs = free_slip)
        @test_throws "use a smaller time step `dt` or a smaller `free_surface`" JR2D.start_pass!(ctx.dyrel.preconditioner, ctx)
    end

    # Interpolation from coarse rows in the void reaches rock at the surface. The estimate exceeds 1000 if
    # such a row takes part in the correction.
    @testset "coarse rows above the surface, refinement $ratio, stabilized = $free_surface" for ratio in ((1, 1), (1, 8)), free_surface in (false, true)
        ctx = surface_context(66; dt = 0.1, free_surface, ratio, flow_bcs = VelocityBoundaryConditions(; free_slip = all_sides))
        @test JR2D.build!(ctx.dyrel.preconditioner, ctx) < 6
    end

    # The interpolation from the coarse grids reaches the rows with a prescribed velocity, where the correction
    # is cut off. The stiffness of the cut grows with the number of grids relative to that of a coarse row.
    @testset "prescribed velocity inside the domain, refinement $ratio" for ratio in ((1, 1), (1, 8))
        xv, yv = refined_vertices.(66, ratio)
        yc = [yv[1]; (yv[1:(end - 1)] .+ yv[2:end]) ./ 2; yv[end]]
        mask = device([0.33 < x < 0.49 && 0.28 < y < 0.42 ? 1.0 : 0.0 for x in xv, y in yc])
        flow_bcs = VelocityBoundaryConditions(; free_slip = all_sides, dirichlet = (; Vx = (; constant = 1.0, mask)))
        ctx = surface_context(66; dt = 0.1, free_surface = true, ratio, flow_bcs)
        @test JR2D.build!(ctx.dyrel.preconditioner, ctx) < 6
    end

    n = 34
    linear = surface_rheology(LinearViscous(; η = 1.0), LinearViscous(; η = 1.0e2))
    power_law = surface_rheology(PowerlawViscous(; η0 = 1.0, n = 1 / 3, ε0 = 1.0), PowerlawViscous(; η0 = 0.1, n = 1 / 3, ε0 = 1.0))
    on_grid(n) do igg
        @testset "below a free surface, $name, refinement $ratio, stabilized = $free_surface" for free_surface in (false, true),
                ratio in ((1, 1), (1, 8)), (name, kwargs) in (
                    ("linear", (; rheology = linear, linear_viscosity = true)),
                    ("power law", (; rheology = power_law, linear_viscosity = false, viscosity_relaxation = 0.1)),
                )
            xv, yv = refined_vertices.(n, ratio)
            jacobi, fsai, bpx = map((Jacobi(), FSAI(), BPX())) do preconditioner
                solve_surface(igg, (n, n), xv, yv; preconditioner, ϵ = 1.0e-6, x0 = 0.41, free_surface, kwargs...)
            end
            @test jacobi.converged && fsai.converged && bpx.converged
            @test sum(bpx.iters) < sum(fsai.iters)
            @test difference(bpx, jacobi) ≤ 1.0e-3
        end
    end
end
