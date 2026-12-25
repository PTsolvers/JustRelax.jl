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
using LinearAlgebra: Symmetric, cholesky, eigvals, isposdef
using Random
using LinearAlgebra: eigvals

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
import JustPIC.GridGeometryUtils as GGU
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
const no_side = (left = false, right = false, top = false, bot = false)
include("helpers_free_surface.jl")
include("helpers_preconditioners.jl")

# phase 2 inside `circle`, phase 1 elsewhere
function init_phases!(phase_ratios, xci, xvi, circle)
    ni = size(phase_ratios.center)
    @parallel_indices (i, j) function init_phases!(phases, xc, yc, circle)
        inside = GGU.inside(GGU.Point(xc[i], yc[j]), circle)
        @index phases[1, i, j] = inside ? 0.0 : 1.0
        @index phases[2, i, j] = inside ? 1.0 : 0.0
        return nothing
    end
    @parallel (@idx ni) init_phases!(phase_ratios.center, xci..., circle)
    @parallel (@idx ni .+ 1) init_phases!(phase_ratios.vertex, xvi..., circle)
    return nothing
end

phase(i, η, el...; ρ = ConstantDensity(; ρ = 0.0), g = 0.0) = SetMaterialParams(;
    Phase = i, Density = ρ, Gravity = ConstantGravity(; g),
    CompositeRheology = CompositeRheology((η, el...)),
)

# ------------------------------------------------------------------------------------ #
# Preconditioner of a single operator with random viscosity
# ------------------------------------------------------------------------------------ #
stretched(n) = (x = cumsum([0; 1 .+ 3 .* rand(n)]); x ./ x[end])

# State the solver hands to the hooks, for random cell and vertex viscosities in [1, contrast]. With
# `surface`, a curved free surface cuts the cells and air lies above it.
function operator_context(n, preconditioner; flow_bcs, contrast = 1.0e4, stretch = false, global_penalty = true, surface = false)
    ni = (n, n)
    dt = 1.0
    xv, yv = stretch ? (stretched(n), stretched(n)) : (refined_vertices(n, 1), refined_vertices(n, 1))
    grid = stretch ? Geometry(device, xv, yv; distributed = false) : Geometry(ni, (1.0, 1.0))
    stokes = StokesArrays(backend, ni)
    if surface
        ϕ, phase_ratios = surface_rock_ratio(ni, xv, yv, 0.75), surface_phases(grid, ni, 0.75)
        rheology = surface_rheology(LinearViscous(; η = 1.0), LinearViscous(; η = 1.0))
    else
        ϕ, phase_ratios = nothing, PhaseRatios(backend_JP, 2, ni)
        init_phases!(phase_ratios, grid.xci, grid.xvi, GGU.Circle((0.5, 0.5), 0.2))
        rheology = ntuple(i -> phase(i, LinearViscous(; η = 1.0), ConstantElasticity(; G = (10.0, 1.0e3)[i], Kb = Inf)), Val(2))
    end
    stokes.viscosity.η .= device(contrast .^ rand(n, n))
    stokes.viscosity.ηv .= device(contrast .^ rand(n + 1, n + 1))
    fractions = surface ? (ϕ,) : ()
    dyrel = DYREL(backend, stokes, rheology, phase_ratios, fractions..., grid.di, dt; preconditioner, global_penalty)
    dirichlet = JustRelax.velocity_dirichlet(flow_bcs)
    residuals = (stokes.R.Rx, stokes.R.Ry)
    weightR = map(JR2D.owned_cells, residuals)
    ctx = (;
        stokes, momentum_pressure = stokes.P, ϕ, air_phase = surface ? AIR : 0,
        viscosities = (stokes.viscosity.η, stokes.viscosity.ηv),
        dyrel, fields = JR2D.dyrel_fields(dyrel, Val(2)), residuals, θc = dyrel.P_num,
        ρg = (@zeros(ni...), @zeros(ni...)), flow_bcs, grid, rheology, phase_ratios, dt, dirichlet,
        free_surface = false, linear_viscosity = false,
        η_bound = (copy(stokes.viscosity.η), copy(stokes.viscosity.ηv)),
        weightR, nR = map(sum, weightR), trim = (A, d) -> A, lx = 1.0, nout = 10, dim = Val(2), timer = nothing,
        nblocks = JR2D.thread_blocks(ni)[1], nthreads = JR2D.thread_blocks(ni)[2],
    )
    return ctx
end

# velocity-shaped random vectors, zero on the outermost entries
function random_velocity(n)
    return map(((n + 1, n + 2), (n + 2, n + 1))) do s
        A = zeros(s)
        A[2:(end - 1), 2:(end - 1)] .= rand(s[1] - 2, s[2] - 2) .- 0.5
        device(A)
    end
end

# control volumes of the velocity nodes, shaped like the velocity, and zero in eliminated rows
function control_volumes(grid, n, ϕ)
    width(w, m) = w isa Number ? fill(w, m) : Array(w)[1:m]
    (; center, vertex) = grid.di
    Sx, Sy = zeros(n + 1, n + 2), zeros(n + 2, n + 1)
    Sx[2:(end - 1), 2:(end - 1)] .= width(center[1], n - 1) .* width(vertex[2], n)'
    Sy[2:(end - 1), 2:(end - 1)] .= width(vertex[1], n) .* width(center[2], n - 1)'
    if !isnothing(ϕ)
        Sx[2:(end - 1), 2:(end - 1)] .*= Array(ϕ.Vx)[2:(end - 1), :] .> 0
        Sy[2:(end - 1), 2:(end - 1)] .*= Array(ϕ.Vy)[:, 2:(end - 1)] .> 0
    end
    return device(Sx), device(Sy)
end

volume_dot(S, a, b) = sum(map((s, x, y) -> sum(Array(s) .* Array(x) .* Array(y)), S, a, b))

mask(s...) = (m = zeros(s...); m[5:7, 5:8] .= 1; device(m))

function test_operators(preconditioner)
    # coarsened to 9 and 4 cells per axis, the last coarse cell holding three
    n = 18
    free_slip = VelocityBoundaryConditions(; free_slip = all_sides)
    no_slip = VelocityBoundaryConditions(; free_slip = no_side, no_slip = all_sides)
    prescribed = VelocityBoundaryConditions(;
        free_slip = all_sides,
        dirichlet = (; Vx = (; constant = 0.0, mask = mask(n + 1, n + 2)), Vy = (; constant = 0.0, mask = mask(n + 2, n + 1))),
    )
    @testset "$name, stretched = $stretch, global_penalty = $global_penalty, surface = $surface" for (name, flow_bcs) in
            (("free slip", free_slip), ("no slip", no_slip), ("prescribed", prescribed)),
            stretch in (false, true), global_penalty in (false, true), surface in (false, true)

        ctx = operator_context(n, preconditioner; flow_bcs, stretch, global_penalty, surface)
        state = ctx.dyrel.preconditioner
        λmax = JR2D.build!(state, ctx)
        S = control_volumes(ctx.grid, n, ctx.ϕ)
        for _ in 1:3
            x, y = map(r -> residual(state, r), (random_velocity(n), random_velocity(n)))
            Mx, My = map(zero, x), map(zero, y)
            apply!(Mx, state, x, ctx.grid.di)
            apply!(My, state, y, ctx.grid.di)
            # eliminated rows stay eliminated
            @test all(map((s, z) -> all(iszero, Array(z)[iszero.(Array(s))]), S, Mx))
            xMy = volume_dot(S, x, My)
            # the terms of the sum cancel, so round-off is measured against the size of the vectors
            size_xy = sqrt(volume_dot(S, x, Mx) * volume_dot(S, y, My))
            @test volume_dot(S, x, Mx) > 0
            @test abs(xMy - volume_dot(S, Mx, y)) ≤ 1.0e-12 * size_xy
        end
        test_spectrum(state, ctx, S, λmax)
    end
    return nothing
end

# The restriction of BPX reads every row, and the solver residual vanishes in rows without an unknown
residual(::JustRelax.FSAIState, r) = r
residual(state::JustRelax.BPXState, r) = map((r, d) -> r .* .!iszero.(d), r, state.d)

function test_spectrum(state::JustRelax.FSAIState, ctx, S, λmax)
    @test λmax == 4
    λ = lanczos_λmax(frozen_operator(ctx), state, random_velocity(size(ctx.stokes.P, 1)), S, ctx.grid.di; steps = 40)
    # the upper bound is proven in verification/JustRelax/FSAIBound.lean; the lower one holds
    # because rows away from the walls and cut cells give G S A Gᵀ a unit diagonal
    @test 1 ≤ λ ≤ 4
    return nothing
end

function test_spectrum(state::JustRelax.BPXState, ctx, S, λmax)
    unknown = map(d -> .!iszero.(Array(d)), state.d)
    volumes = reduce(vcat, map((s, u) -> Array(s)[u], S, unknown))
    M = dense_matrix((z, r) -> apply!(z, state, r, ctx.grid.di), unknown) ./ volumes'
    K = -volumes .* dense_matrix(frozen_operator(ctx), unknown)
    # the operator of the eigenvalue estimate is the one of the solver kernels
    K_estimate = dense_matrix((z, v) -> JR2D.apply_operator!(z, state, ctx, v), unknown)
    @test K_estimate ≈ K rtol = 1.0e-13
    @test M ≈ M' rtol = 1.0e-13
    U = cholesky(Symmetric(M)).U
    λ = last(eigvals(Symmetric(U * K * U')))
    @test λ ≤ λmax ≤ 1.35 * λ
    # largest value over these cases: 8.0; the cap of the coarse diagonals keeps it independent of the
    # viscosity contrast
    @test λ ≤ 9
    return nothing
end

# ------------------------------------------------------------------------------------ #
# Periodic grids
# ------------------------------------------------------------------------------------ #
# Free slip on the sides of the directions that are not periodic
periodic_bcs((px, py)) = VelocityBoundaryConditions(;
    free_slip = (left = !px, right = !px, top = !py, bot = !py),
    periodic = (left = px, right = px, top = py, bot = py),
)

# `operator_context` with the periodic directions `periodic`; `uniform` gives one viscosity and one
# shear modulus
function periodic_context(ni, periodic, preconditioner; stretch = false, uniform = false, contrast = 1.0e3)
    dt = 1.0
    flow_bcs = periodic_bcs(periodic)
    grid = stretch ? Geometry(device, stretched(ni[1]), stretched(ni[2]); distributed = false, periodic) : Geometry(ni, (1.0, 1.0))
    stokes = StokesArrays(backend, ni, flow_bcs)
    phase_ratios = PhaseRatios(backend_JP, 2, ni)
    init_phases!(phase_ratios, grid.xci, grid.xvi, GGU.Circle((0.5, 0.5), 0.2))
    G = uniform ? (10.0, 10.0) : (10.0, 1.0e3)
    rheology = ntuple(i -> phase(i, LinearViscous(; η = 1.0), ConstantElasticity(; G = G[i], Kb = Inf)), Val(2))
    η, ηv = uniform ? (ones(ni...), ones((ni .+ 1)...)) : (contrast .^ rand(ni...), contrast .^ rand((ni .+ 1)...))
    # the two copies of a seam vertex are one vertex
    periodic[1] && (ηv[end, :] .= ηv[1, :])
    periodic[2] && (ηv[:, end] .= ηv[:, 1])
    stokes.viscosity.η .= device(η)
    stokes.viscosity.ηv .= device(ηv)
    dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, dt; preconditioner)
    residuals = (stokes.R.Rx, stokes.R.Ry)
    weightR = map(JR2D.owned_cells, residuals)
    return (;
        stokes, momentum_pressure = stokes.P, ϕ = nothing, air_phase = 0,
        viscosities = (stokes.viscosity.η, stokes.viscosity.ηv),
        dyrel, fields = JR2D.dyrel_fields(dyrel, Val(2)), residuals, θc = dyrel.P_num,
        ρg = (@zeros(ni...), @zeros(ni...)), flow_bcs, grid, rheology, phase_ratios, dt,
        dirichlet = JustRelax.velocity_dirichlet(flow_bcs), free_surface = false, linear_viscosity = false,
        η_bound = (copy(stokes.viscosity.η), copy(stokes.viscosity.ηv)),
        weightR, nR = map(sum, weightR), trim = (A, d) -> A, lx = 1.0, nout = 10, dim = Val(2), timer = nothing,
        nblocks = JR2D.thread_blocks(ni)[1], nthreads = JR2D.thread_blocks(ni)[2],
    )
end

# momentum rows `(d, i, j)`, stored at `V[d][i + 1, j + 1]`
momentum_rows(ctx) = [(d, i, j) for d in 1:2 for j in axes(ctx.residuals[d], 2) for i in axes(ctx.residuals[d], 1)]
row_views(ctx) = R -> map((A, B) -> view(A, 1 .+ axes(B, 1), 1 .+ axes(B, 2)), R, ctx.residuals)
unit!(A, (d, i, j)) = (A[d] .= device(setindex!(zeros(size(A[d])), 1.0, i + 1, j + 1)); A)

# spacings on the host, for control volumes evaluated outside a kernel
host_spacing(di) = map(d -> map(x -> x isa Number ? x : Array(x), d), (; di.center, di.vertex))
control_volume(di, (d, i, j)) = d == 1 ?
    JustRelax.@dx(di.center, i) * JustRelax.@dy(di.vertex, j) : JustRelax.@dx(di.vertex, i) * JustRelax.@dy(di.center, j)

# dense `S A` from the residual of unit velocities, and dense `M S⁻¹` of the kernels (`GᵀG` for FSAI) from
# the update of zero velocity for a unit `S R`
function dense_matrices(ctx)
    rows = momentum_rows(ctx)
    state = ctx.dyrel.preconditioner
    A! = frozen_operator(ctx; rows = row_views(ctx))
    V = map(similar, @velocity(ctx.stokes))
    R = map(similar, V)
    dVdτ = map(similar, ctx.residuals)
    SA, GtG = zeros(length(rows), length(rows)), zeros(length(rows), length(rows))
    entries(A) = (A = map(Array, A); [A[c][p + 1, q + 1] for (c, p, q) in rows])
    for (k, r) in enumerate(rows)
        foreach(A -> fill!(A, 0), (V..., R...))
        unit!(V, r)
        A!(R, V)
        SA[:, k] .= .-control_volume.(Ref(host_spacing(ctx.grid.di)), rows) .* entries(R)
        foreach(A -> fill!(A, 0), (V..., dVdτ..., state.R...))
        unit!(state.R, r)
        JR2D.update!(state, V, dVdτ, 0.0, 1.0, unconstrained)
        GtG[:, k] .= entries(V)
    end
    return SA, GtG, rows
end

# lower neighbor of a row along `axis`, wrapped across a periodic seam; `nothing` beyond a wall
function lower_neighbor(ctx, (d, i, j), axis)
    k = (i, j)[axis]
    shift(m) = axis == 1 ? (d, m, j) : (d, i, m)
    k > 1 && return shift(k - 1)
    return JustRelax.periodic_dims(ctx.stokes)[axis] ? shift(size(ctx.residuals[d], axis)) : nothing
end

# `G` with the wrapped pattern {self, W, S}, from the entries of `S A` and the diagonal `S D` of the
# Gershgorin kernel
function reference_factor(ctx, SA, rows)
    index = Dict(r => k for (k, r) in enumerate(rows))
    D = map(Array, ctx.fields.D)
    di = host_spacing(ctx.grid.di)
    SD(r) = control_volume(di, r) * D[r[1]][r[2], r[3]]
    G = zeros(size(SA))
    for (k, r) in enumerate(rows)
        nbrs = filter(!isnothing, [lower_neighbor(ctx, r, axis) for axis in 1:2])
        f = [-SA[k, index[s]] / SD(s) for s in nbrs]
        g = inv(sqrt(SD(r) - sum(f .^ 2 .* SD.(nbrs); init = 0.0)))
        G[k, k] = g
        foreach((s, fs) -> G[k, index[s]] = fs * g, nbrs, f)
    end
    return G
end

function test_periodic_operators()
    @testset "periodic = $periodic, ni = $ni, stretched = $stretch" for periodic in ((true, false), (false, true), (true, true)),
            ni in ((7, 6), (3, 3)), stretch in (false, true)

        ctx = periodic_context(ni, periodic, FSAI(); stretch)
        state = ctx.dyrel.preconditioner
        @test JR2D.build!(state, ctx) == 4
        SA, GtG, rows = dense_matrices(ctx)
        # symmetric, the corner couplings of a doubly periodic grid included
        @test SA ≈ SA' rtol = 1.0e-12
        G = reference_factor(ctx, SA, rows)
        @test GtG ≈ G' * G rtol = 1.0e-12
        # `M A = GᵀG S A` is similar to the symmetric `G S A Gᵀ`; the bound is proven in
        # verification/JustRelax/FSAIPeriodic.lean
        λ = eigvals(GtG * SA)
        @test maximum(abs ∘ imag, λ) ≤ 1.0e-10
        @test maximum(real, λ) ≤ 4
        @test minimum(real, λ) ≥ -1.0e-10
    end

    # with one viscosity and one shear modulus on a uniform grid, the factor is the same at every row
    # along a periodic axis, seam rows included
    @testset "translation invariance, periodic = $periodic" for periodic in ((true, false), (false, true), (true, true))
        ctx = periodic_context((7, 6), periodic, FSAI(); uniform = true)
        state = ctx.dyrel.preconditioner
        JR2D.build!(state, ctx)
        for A in (state.g, state.gW, state.gS), d in 1:2
            B = Array(A[d])[1 .+ axes(ctx.residuals[d], 1), 1 .+ axes(ctx.residuals[d], 2)]
            for axis in 1:2
                periodic[axis] && @test circshift(B, axis == 1 ? (1, 0) : (0, 1)) ≈ B rtol = 1.0e-14
            end
        end
    end
    return nothing
end

# dense `S A` of the operator of the BPX eigenvalue estimate, from unit velocities
function dense_estimate_operator(ctx, rows)
    state = ctx.dyrel.preconditioner
    V, R = map(similar, @velocity(ctx.stokes)), map(similar, @velocity(ctx.stokes))
    entries(A) = (A = map(Array, A); [A[c][p + 1, q + 1] for (c, p, q) in rows])
    return reduce(
        hcat, map(rows) do r
            foreach(A -> fill!(A, 0), (V..., R...))
            unit!(V, r)
            JR2D.apply_operator!(R, state, ctx, V)
            entries(R)
        end
    )
end

function test_periodic_bpx()
    # (16, 16) has two coarse grids, (8, 8) one, the others none
    @testset "periodic = $periodic, ni = $ni, stretched = $stretch" for periodic in ((true, false), (false, true), (true, true)),
            ni in ((8, 6), (6, 8), (8, 8), (16, 16)), stretch in (false, true)

        ctx = periodic_context(ni, periodic, BPX(); stretch)
        state = ctx.dyrel.preconditioner
        @test length(state.levels) == (ni == (16, 16) ? 2 : ni == (8, 8) ? 1 : 0)
        λmax = JR2D.build!(state, ctx)
        SA, N, rows = dense_matrices(ctx)
        @test SA ≈ SA' rtol = 1.0e-12
        @test N ≈ N' rtol = 1.0e-12
        @test isposdef(Symmetric(N))
        # the operator of the estimate is the one of the solver kernels, seam rows included
        @test dense_estimate_operator(ctx, rows) ≈ SA rtol = 1.0e-12
        U = cholesky(Symmetric(N)).U
        λ = eigvals(Symmetric(U * SA * U'))
        # the free-slip walls leave the translations along the periodic directions in the null space of A
        k = count(periodic)
        @test all(abs.(λ[1:k]) .≤ 1.0e-10 * λ[end])
        @test λ[k + 1] > 1.0e-6 * λ[end]
        @test λ[end] ≤ λmax ≤ 1.35 * λ[end]
    end

    # with one viscosity and one shear modulus on a uniform grid, `M` commutes with translations by a cell
    # of the coarsest grid, here four cells
    @testset "translation invariance, periodic = $periodic" for periodic in ((true, false), (false, true), (true, true))
        ctx = periodic_context((16, 16), periodic, BPX(); uniform = true)
        state = ctx.dyrel.preconditioner
        JR2D.build!(state, ctx)
        rows = row_views(ctx)
        function apply(r)
            foreach(A -> fill!(A, 0), state.R)
            foreach((R, x) -> R .= device(x), rows(state.R), r)
            Mr = map(zero, state.R)
            JR2D.apply_preconditioner!(Mr, state)
            return map((A, B) -> Array(A)[1 .+ axes(B, 1), 1 .+ axes(B, 2)], Mr, ctx.residuals)
        end
        r = map(A -> rand(size(A)...) .- 0.5, ctx.residuals)
        z = apply(r)
        for axis in 1:2
            periodic[axis] || continue
            shift = axis == 1 ? (4, 0) : (0, 4)
            z_shifted = apply(map(A -> circshift(A, shift), r))
            @test all(map((a, b) -> isapprox(a, circshift(b, shift); rtol = 1.0e-12), z_shifted, z))
        end
    end
    return nothing
end

# phase 2 fraction varying along `axis`, one period across the domain
function periodic_phases!(phase_ratios, ni, axis)
    @parallel_indices (i, j) function fill_phases!(phases, ni, axis, offset)
        f = 0.5 * (1 + sinpi(2 * ((i, j)[axis] - offset) / ni[axis]))
        @index phases[1, i, j] = f
        @index phases[2, i, j] = 1 - f
        return nothing
    end
    @parallel (@idx ni) fill_phases!(phase_ratios.center, ni, axis, 0.5)
    @parallel (@idx ni .+ 1) fill_phases!(phase_ratios.vertex, ni, axis, 1.0)
    return nothing
end

# Simple shear across the direction that is not periodic, driven by the ghost velocities of its two
# boundaries, which carry no boundary condition; the viscosity varies along the periodic `axis`
function periodic_shear(igg, n, axis; preconditioner, variational = false)
    ni = (n, n)
    grid = Geometry(ni, (1.0, 1.0); origin = (0.0, 0.0))
    p = axis == 1, axis == 2
    flow_bcs = VelocityBoundaryConditions(;
        free_slip = no_side, no_slip = no_side, periodic = (left = p[1], right = p[1], top = p[2], bot = p[2]),
    )
    rheology = (phase(1, LinearViscous(; η = 1.0)), phase(2, LinearViscous(; η = 100.0)))
    phase_ratios = PhaseRatios(backend_JP, 2, ni)
    periodic_phases!(phase_ratios, ni, axis)
    stokes = StokesArrays(backend, ni, flow_bcs)
    dt = Inf
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt)
    compute_viscosity!(stokes, phase_ratios, args, rheology, (-Inf, Inf))
    V = @velocity(stokes)
    across = Array(grid.xi_vel[axis][3 - axis])
    V0 = axis == 1 ? [2 * y - 1 for _ in 1:(n + 1), y in across] : [2 * x - 1 for x in across, _ in 1:(n + 1)]
    axis == 1 ? (V0[:, 2:(end - 1)] .= 0) : (V0[2:(end - 1), :] .= 0)
    V[axis] .= device(V0)
    fill!(V[3 - axis], 0)
    flow_bcs!(stokes, flow_bcs)
    ρg = @zeros(ni...), @zeros(ni...)
    kwargs = (;
        verbose_PH = false, verbose_DR = false, iterMax = 100.0e3, total_iterMax = 200.0e3, nout = 50,
        rel_drop = 1.0e-3, linear_viscosity = true, viscosity_cutoff = (-Inf, Inf),
    )
    out = if variational
        ϕ = RockRatio(backend, ni)
        foreach(A -> fill!(A, 1.0), (ϕ.center, ϕ.vertex, ϕ.Vx, ϕ.Vy))
        dyrel = DYREL(backend, stokes, rheology, phase_ratios, ϕ, grid.di, dt; ϵ = 1.0e-8, preconditioner)
        solve_VariationalDYREL!(stokes, ρg, dyrel, flow_bcs, phase_ratios, ϕ, rheology, args, grid, dt, igg; kwargs)
    else
        dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, dt; ϵ = 1.0e-8, preconditioner)
        solve_DYREL!(stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, dt, igg; kwargs)
    end
    return (; Vx = Array(stokes.V.Vx), Vy = Array(stokes.V.Vy), P = Array(stokes.P), out.iter, out.converged)
end

# ------------------------------------------------------------------------------------ #
# Full solves, with the setups of test_SolBenchmarks_DYREL.jl and test_shearband2D_DYREL.jl
# ------------------------------------------------------------------------------------ #
@inline passthrough_εII(::CustomRheology, TauII; η_target = 1.0, kwargs...) = TauII / η_target * 0.5
@inline passthrough_τII(::CustomRheology, EpsII; η_target = 1.0, kwargs...) = 2.0 * η_target * EpsII
struct PassthroughDensity <: AbstractDensity{Float64} end
@inline GeoParams.compute_density(::PassthroughDensity, args) = args.ρ_target

function solve_steps(igg, grid, rheology, phase_ratios, args, V0, dt; steps = 1, ϵ, preconditioner, kwargs, dyrel_kwargs = (;))
    ni = size(phase_ratios.center)
    stokes = StokesArrays(backend, ni)
    ρg = @zeros(ni...), @zeros(ni...)
    flow_bcs = VelocityBoundaryConditions(; free_slip = all_sides)
    stokes.V.Vx .= device(V0[1])
    stokes.V.Vy .= device(V0[2])
    args = (; args..., T = @zeros(ni .+ 2...), P = stokes.P, dt)
    compute_ρg!(ρg[2], phase_ratios, rheology, args)
    compute_viscosity!(stokes, phase_ratios, args, rheology, (-Inf, Inf))
    flow_bcs!(stokes, flow_bcs)
    dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, dt; ϵ, preconditioner, dyrel_kwargs...)
    iter, converged = 0, true
    for _ in 1:steps
        out = solve_DYREL!(
            stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, dt, igg;
            verbose_PH = false, verbose_DR = false, linear_viscosity = true, kwargs...,
        )
        iter += out.iter
        converged &= out.converged
    end
    return stokes, iter, converged
end

function solcx(igg, n; preconditioner)
    ni = (n, n)
    grid = Geometry(ni, (1.0, 1.0); origin = (0.0, 0.0))
    xc, yc = map(Array, map(collect, grid.xci))
    creep = CustomRheology(passthrough_εII, passthrough_τII, NamedTuple())
    rheology = (phase(1, creep; ρ = PassthroughDensity(), g = 1.0),)
    phase_ratios = PhaseRatios(backend_JP, 1, ni)
    @parallel_indices (i, j) function one_phase!(p)
        @index p[1, i, j] = 1.0
        return nothing
    end
    @parallel (@idx ni) one_phase!(phase_ratios.center)
    @parallel (@idx ni .+ 1) one_phase!(phase_ratios.vertex)
    args = (;
        η_target = device([x ≤ 0.5 ? 1.0 : 1.0e6 for x in xc, _ in yc]),
        ρ_target = device([sin(π * y) * cos(π * x) for x in xc, y in yc]),
    )
    return solve_steps(
        igg, grid, rheology, phase_ratios, args, (zeros(n + 1, n + 2), zeros(n + 2, n + 1)), 1.0;
        ϵ = 1.0e-6, preconditioner, dyrel_kwargs = (; global_penalty = false),
        kwargs = (; iterMax = 5.0e3 * n, total_iterMax = 5.0e3 * n, nout = 100, rel_drop = 0.1),
    )
end

function solvi(igg, n; preconditioner, dyrel_kwargs = (;))
    ni = (n, n)
    grid = Geometry(ni, (2.0, 2.0); origin = (0.0, 0.0))
    xv, yv = map(Array, map(collect, grid.xvi))
    rheology = (phase(1, LinearViscous(; η = 1.0)), phase(2, LinearViscous(; η = 1.0e-3)))
    phase_ratios = PhaseRatios(backend_JP, 2, ni)
    init_phases!(phase_ratios, grid.xci, grid.xvi, GGU.Circle((1.0, 1.0), 0.2))
    V0 = [-x for x in xv, _ in 1:(n + 2)], [y for _ in 1:(n + 2), y in yv]
    return solve_steps(
        igg, grid, rheology, phase_ratios, (;), V0, 1.0; ϵ = 1.0e-8, preconditioner, dyrel_kwargs,
        kwargs = (; iterMax = 100.0e3, total_iterMax = 200.0e3, nout = 100),
    )
end

function shear_band(igg, n; preconditioner)
    ni = (n, n)
    grid = Geometry(ni, (1.0, 1.0); origin = (0.0, 0.0))
    xv, yv = map(Array, map(collect, grid.xvi))
    plastic = DruckerPrager_regularised(; C = 1.6 / cosd(30), ϕ = 30, η_vp = 1.0e-2, Ψ = 0)
    rheology = ntuple(Val(2)) do i
        el = ConstantElasticity(; G = (1.0, 0.5)[i], Kb = 5.0)
        SetMaterialParams(;
            Phase = i, Density = ConstantDensity(; ρ = 0.0), Gravity = ConstantGravity(; g = 0.0),
            CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0), el, plastic)), Elasticity = el,
        )
    end
    phase_ratios = PhaseRatios(backend_JP, 2, ni)
    init_phases!(phase_ratios, grid.xci, grid.xvi, GGU.Circle((0.5, 0.5), 0.1))
    V0 = [x for x in xv, _ in 1:(n + 2)], [-y for _ in 1:(n + 2), y in yv]
    foreach(V -> V[2:(end - 1), 2:(end - 1)] .= 0.0, V0)
    return solve_steps(
        igg, grid, rheology, phase_ratios, (;), V0, 0.25; steps = 10, ϵ = 1.0e-6, preconditioner,
        kwargs = (; iterMax = 50.0e3, nout = 50, rel_drop = 0.5, viscosity_relaxation = 1, anderson_PH = 5),
    )
end

@testset "DYREL preconditioners" begin
    Random.seed!(1)
    n = 32
    igg = IGG(init_global_grid(n, n, 1; init_MPI = !JustRelax.MPI.Initialized(), quiet = true)...)
    free_slip = VelocityBoundaryConditions(; free_slip = all_sides)

    @testset "constructors" begin
        @test DYREL(backend, (8, 6)).preconditioner === Jacobi()
        @test DYREL(backend, 8, 6; preconditioner = Jacobi()).preconditioner === Jacobi()
        @test DYREL(backend, (8, 8, 8)).preconditioner === Jacobi()
        dyrel = DYREL(backend, 8, 6; preconditioner = FSAI())
        state = dyrel.preconditioner
        @test state isa JustRelax.FSAIState{2, typeof(dyrel.Dx), Tuple{}, Float64}
        for A in (state.g, state.gW, state.gS, state.R)
            @test map(size, A) == ((9, 8), (10, 7))
        end
        @test map(size, state.η_build) == ((8, 6), (9, 7))
        @test DYREL(backend, (3, 3), (true, true); preconditioner = FSAI()).preconditioner isa JustRelax.FSAIState
        state = DYREL(backend, (8, 6, 5); preconditioner = FSAI()).preconditioner
        for A in (state.g, state.gW, state.gS, state.gB, state.W, state.R)
            @test map(size, A) == ((9, 8, 7), (10, 7, 7), (10, 8, 6))
        end
        @test map(size, state.η_build) == ((8, 6, 5), (9, 7, 6))

        levels(ni, option) = map(l -> size(l.normal) .- 2, DYREL(backend, ni; preconditioner = option).preconditioner.levels)
        @test levels((64, 34), BPX()) == ((32, 17), (16, 8), (8, 4))
        @test levels((64, 34), BPX(; nlevels = 2)) == ((32, 17),)
        @test levels((64, 34), BPX(; nlevels = 1)) == levels((64, 7), BPX()) == ()
        @test_throws "at least one level" BPX(; nlevels = 0)
        # a periodic direction is halved while its number of cells is even
        periodic_levels(ni, periodic) = map(l -> size(l.normal) .- 2, DYREL(backend, ni, periodic; preconditioner = BPX()).preconditioner.levels)
        @test periodic_levels((64, 34), (true, false)) == levels((64, 34), BPX())
        @test periodic_levels((66, 34), (true, false)) == ((33, 17),)
        @test periodic_levels((64, 34), (false, true)) == ((32, 17),)
        @test periodic_levels((6, 8), (true, true)) == ()
        # a periodic face array keeps its last face, the seam
        @test map(size, first(DYREL(backend, (16, 12), (true, false); preconditioner = BPX()).preconditioner.levels).r) == ((9, 8), (10, 6))
    end

    @testset "rejections" begin
        @test_throws ArgumentError("the `FSAI` preconditioner needs at least 3 cells along a periodic direction; direction 3 has 2") DYREL(backend, (8, 8, 2), (false, false, true); preconditioner = FSAI())
        for (ni, periodic, d) in (((2, 8), (true, false), 1), ((8, 2), (true, true), 2))
            @test_throws ArgumentError("the `FSAI` preconditioner needs at least 3 cells along a periodic direction; direction $d has 2") DYREL(backend, ni, periodic; preconditioner = FSAI())
        end
        @test_throws ArgumentError("the `BPX` preconditioner supports 2D grids only") DYREL(backend, (8, 8, 8); preconditioner = BPX())
        for (name, preconditioner) in (("FSAI", FSAI()), ("BPX", BPX()))

            m = 8
            ctx = operator_context(m, preconditioner; flow_bcs = free_slip)
            (; stokes, dyrel, rheology, phase_ratios, grid, dt, ρg) = ctx
            args = (; T = @zeros(m + 2, m + 2), P = stokes.P, dt)
            solve(bcs, igg; kwargs...) = solve_DYREL!(stokes, ρg, dyrel, bcs, phase_ratios, rheology, args, grid, dt, igg; kwargs...)
            open_top = VelocityBoundaryConditions(; free_slip = (left = true, right = true, top = true, bot = true), free_surface = true)
            # a rejected call leaves the fields untouched
            stokes.P .= device(rand(m, m))
            fields() = map(Array, (stokes.P, stokes.P0, stokes.viscosity.η, stokes.viscosity.ηv, stokes.V.Vx, stokes.V.Vy, stokes.R.Rx, ρg[2], dyrel.γ_eff, dyrel.Dx))
            before = fields()
            for (bcs, kwargs) in ((free_slip, (; free_surface = true)), (open_top, (;)))
                @test_throws ArgumentError("`solve_DYREL!` with the `$name` preconditioner does not support a free surface; use `solve_VariationalDYREL!`") solve(bcs, igg; kwargs...)
                @test fields() == before
            end
        end
    end

    @testset "hooks are type stable" begin
        for preconditioner in (Jacobi(), FSAI(), BPX()), surface in (false, true)
            ctx = operator_context(12, preconditioner; flow_bcs = free_slip, surface)
            pc = ctx.dyrel.preconditioner
            @test (@inferred JR2D.setup!(pc, ctx)) === nothing
            @test (@inferred JR2D.inner_step!(pc, ctx, 10)) === nothing
            @test (@inferred JR2D.check!(pc, ctx, 1.0)) isa NTuple{2, Float64}
        end
    end

    @testset "accelerated iteration" begin
        ctx = operator_context(12, FSAI(); flow_bcs = free_slip)
        state = ctx.dyrel.preconditioner
        (; iteration) = state
        JR2D.setup!(state, ctx)
        @test iteration.λmax == 4
        @test iteration.dτ² ≈ ctx.dyrel.CFL^2
        ctx.ρg[2] .= device(rand(12, 12))
        JR2D.inner_step!(state, ctx, 1)
        @test iteration.k == 1
        # The momentum restarts once the residual norm exceeds twice its smallest value since the last
        # restart. The residual of these calls is constant, and the momentum points along it.
        JR2D.inner_step!(state, ctx, 10)
        R² = iteration.R²
        @test isfinite(R²)
        for (growth, k) in ((1.9, 6), (2.1, 1))
            iteration.k, iteration.R² = 5, R² / growth^2
            JR2D.inner_step!(state, ctx, 10)
            @test iteration.k == k
        end
        η_build = Array(state.η_build[1])
        # a check rebuilds the factor once the viscosity changed by more than 10 %, either way
        ctx.stokes.viscosity.η .*= 0.95
        JR2D.check!(state, ctx, 1.0)
        @test Array(state.η_build[1]) == η_build
        ctx.stokes.viscosity.η .*= 0.9
        JR2D.check!(state, ctx, 1.0)
        @test Array(state.η_build[1]) == Array(ctx.stokes.viscosity.η)
    end

    @testset "growth of the momentum error" begin
        @test (@inferred JR2D.lowest_error(2.0, Inf, 10)) == 2.0
        @test JR2D.lowest_error(1.0, 2.0, 20) == 1.0
        @test JR2D.lowest_error(999.0, 1.0, 30) == 1.0
        @test_throws "at iteration 40 the momentum error is 1001.0, more than 1000.0 times its smallest value 1.0" JR2D.lowest_error(1001.0, 1.0, 40)

        # a pseudo-time step above the stability limit
        dyrel_kwargs = (; CFL = 3.0)
        power_law = surface_rheology(PowerlawViscous(; η0 = 1.0, n = 1 / 3, ε0 = 1.0), PowerlawViscous(; η0 = 0.1, n = 1 / 3, ε0 = 1.0))
        surface(preconditioner; kwargs...) = solve_surface(igg, (n, n), refined_vertices(n, 1), refined_vertices(n, 1); rheology = power_law, preconditioner, ϵ = 1.0e-6, linear_viscosity = false, viscosity_relaxation = 0.1, kwargs...)
        @testset "diverging solve, $(nameof(typeof(preconditioner)))" for preconditioner in (Jacobi(), FSAI(), BPX())
            @test_throws "DYREL velocity solve diverges: at iteration" solvi(igg, n; preconditioner, dyrel_kwargs)
            @test_throws "DYREL velocity solve diverges: at iteration" surface(preconditioner; dyrel_kwargs)
        end

        # Without the stabilization only a change of the viscosity rebuilds the factor
        healthy = @suppress surface(FSAI(); free_surface = false, steps = 1)
        @test healthy.converged
        @test maximum(abs, log.(Array(healthy.dyrel.preconditioner.η_build[1]) ./ healthy.η0)) > log(1.1)
    end

    @testset "limited step" begin
        ctx = operator_context(12, BPX(); flow_bcs = free_slip)
        state = ctx.dyrel.preconditioner
        (; iteration) = state
        JR2D.setup!(state, ctx)
        (; λmax, dτ²) = iteration
        @test dτ² ≈ 4 * ctx.dyrel.CFL^2 / λmax
        # a growing viscosity shortens the step, and rebuilds the preconditioner beyond a factor 1.5
        ctx.stokes.viscosity.η .*= 1.4
        JR2D.inner_step!(state, ctx, 1)
        @test iteration.λmax == λmax
        @test iteration.dτ² ≈ dτ² / 1.4
        ctx.stokes.viscosity.η .*= 1.4
        JR2D.inner_step!(state, ctx, 2)
        @test iteration.λmax != λmax
        @test Array(state.η_build[1]) == Array(ctx.stokes.viscosity.η)
        ctx.stokes.viscosity.η[1:1, 1:1] .= NaN
        @test_throws "invalid largest eigenvalue" JR2D.setup!(state, ctx)
    end

    @testset "operator, $(nameof(typeof(preconditioner)))" for preconditioner in (FSAI(), BPX())
        test_operators(preconditioner)
    end

    @testset "FSAI factor on periodic grids" test_periodic_operators()
    @testset "BPX on periodic grids" test_periodic_bpx()

    @testset "rows without a pivot" begin
        ctx = operator_context(12, FSAI(); flow_bcs = free_slip, surface = true)
        (; ϕ) = ctx
        state = ctx.dyrel.preconditioner
        # a face with rock between cells and vertices without any has no matrix entries: no update
        foreach(A -> A .= 0, (ϕ.center, ϕ.vertex, ϕ.Vx, ϕ.Vy))
        ϕ.center[2:8, 2:6] .= 1
        ϕ.vertex[2:9, 2:7] .= 1
        ϕ.Vx[2:9, 2:6] .= 1
        ϕ.Vy[2:8, 2:7] .= 1
        ϕ.Vx[5:5, 11:11] .= 0.1
        JR2D.setup!(state, ctx)
        @test all(A -> all(isfinite, Array(A)), (state.g..., state.gW..., state.gS...))
        @test iszero(Array(state.g[1])[5, 12])
        @test Array(state.g[1])[5, 5] > 0
        # nothing holds an isolated cut cell in place
        ϕ.center[5:5, 10:10] .= 0.1
        ϕ.Vx[5:6, 10:10] .= 0.1
        ϕ.Vy[5:5, 10:11] .= 0.1
        @test_throws "has a pivot that is not positive" JR2D.setup!(state, ctx)
    end

    # The bounds are 1.2 times the CPU iteration counts. Jacobi takes 3000, 2800 and 19650.
    @testset "FSAI solves" begin
        stokes, iter, converged = @suppress solcx(igg, n; preconditioner = FSAI())
        @test converged
        @test iter ≤ 1.2 * 2600
        @test maximum(abs, Array(stokes.V.Vx)) ≈ 0.001393866775260037 rtol = 1.0e-3
        @test maximum(abs, Array(stokes.V.Vy)) ≈ 0.003158124613995957 rtol = 1.0e-3
        @test maximum(abs, Array(stokes.P)) ≈ 0.2570106654136802 rtol = 1.0e-3

        stokes, iter, converged = @suppress solvi(igg, n; preconditioner = FSAI())
        @test converged
        @test iter ≤ 1.2 * 1700
        @test maximum(abs, Array(stokes.P)) ≈ 2.517811125543723 rtol = 1.0e-6

        stokes, iter, converged = @suppress shear_band(igg, n; preconditioner = FSAI())
        @test converged
        @test iter ≤ 1.2 * 14200
        tensor_invariant!(stokes.τ)
        τII = Array(stokes.τ.II)
        @test minimum(τII) ≈ 1.5439872631289675 atol = 1.0e-3
        @test maximum(τII) ≈ 1.639686985915161 atol = 1.0e-3
    end

    # Jacobi takes 7750 and 8900 iterations in either direction, FSAI 4850 and 5650, BPX 2450 to 2750
    @testset "periodic solve, axis $axis, variational = $variational" for axis in (1, 2), variational in (false, true)
        jacobi, fsai, bpx = map(pc -> periodic_shear(igg, n, axis; preconditioner = pc, variational), (Jacobi(), FSAI(), BPX()))
        @test jacobi.converged && fsai.converged && bpx.converged
        @test bpx.iter < fsai.iter < jacobi.iter
        scale = maximum(abs, jacobi.Vx) + maximum(abs, jacobi.Vy)
        for result in (fsai, bpx)
            @test maximum(abs, result.Vx - jacobi.Vx) ≤ 1.0e-8 * scale
            @test maximum(abs, result.Vy - jacobi.Vy) ≤ 1.0e-8 * scale
            @test result.P ≈ jacobi.P rtol = 1.0e-6
        end
    end

    linear = surface_rheology(LinearViscous(; η = 1.0), LinearViscous(; η = 1.0e2))
    power_law = surface_rheology(PowerlawViscous(; η0 = 1.0, n = 1 / 3, ε0 = 1.0), PowerlawViscous(; η0 = 0.1, n = 1 / 3, ε0 = 1.0))
    @testset "FSAI below a free surface, $name, refinement $ratio" for ratio in ((1, 1), (1, 8), (8, 1)), (name, kwargs) in (
                ("linear", (; rheology = linear, linear_viscosity = true)),
                ("power law", (; rheology = power_law, linear_viscosity = false, viscosity_relaxation = 0.1)),
            )
        xv, yv = refined_vertices.(n, ratio)
        jacobi, fsai = map(pc -> solve_surface(igg, (n, n), xv, yv; preconditioner = pc, ϵ = 1.0e-6, kwargs...), (Jacobi(), FSAI()))
        @test jacobi.converged && fsai.converged
        @test sum(fsai.iters) < sum(jacobi.iters)
        for k in (:Vx, :Vy, :P)
            @test fsai[k] ≈ jacobi[k] rtol = 1.0e-3
        end
    end

    finalize_global_grid(; finalize_MPI = false)
end
