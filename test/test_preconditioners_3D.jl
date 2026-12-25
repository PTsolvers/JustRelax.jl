push!(LOAD_PATH, "..")
@static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    using AMDGPU
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    import CUDA
end

using Test, Suppressor
using GeoParams
using JustRelax, JustRelax.JustRelax3D
using ParallelStencil
using Random
using LinearAlgebra: eigvals

const backend = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    @init_parallel_stencil(AMDGPU, Float64, 3)
    JustRelax.AMDGPUBackend
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    @init_parallel_stencil(CUDA, Float64, 3)
    JustRelax.CUDABackend
else
    @init_parallel_stencil(Threads, Float64, 3)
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
const JR3D = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    Base.get_extension(JustRelax, :JustRelaxAMDGPUExt).JustRelax3D
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    Base.get_extension(JustRelax, :JustRelaxCUDAExt).JustRelax3D
else
    JustRelax.JustRelax3D
end

const device = PTArray(backend)

@parallel_indices (i, j, k) function one_phase!(p)
    @index p[1, i, j, k] = 1.0
    return nothing
end

function one_phase_ratios(ni)
    phase_ratios = PhaseRatios(backend_JP, 1, ni)
    for ratios in (phase_ratios.center, phase_ratios.vertex, phase_ratios.yz, phase_ratios.xz, phase_ratios.xy)
        @parallel (@idx size(ratios)) one_phase!(ratios)
    end
    return phase_ratios
end

linear_phase() = SetMaterialParams(;
    Phase = 1, Density = ConstantDensity(; ρ = 0.0), Gravity = ConstantGravity(; g = 0.0),
    CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0),)),
)
linear_phase(el) = SetMaterialParams(;
    Phase = 1, Density = ConstantDensity(; ρ = 0.0), Gravity = ConstantGravity(; g = 0.0),
    CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0), el)), Elasticity = el,
)

# ------------------------------------------------------------------------------------ #
# Dense factor and spectrum on small grids
# ------------------------------------------------------------------------------------ #
stretched(n) = (x = cumsum([0; 1 .+ 3 .* rand(n)]); x ./ x[end])

# Free slip, or no slip, on the sides of the directions that are not periodic
function flow_conditions((px, py, pz), slip)
    p = (left = px, right = px, front = py, back = py, bot = pz, top = pz)
    walls = map(!, p)
    return VelocityBoundaryConditions(;
        free_slip = slip ? walls : map(_ -> false, p), no_slip = slip ? map(_ -> false, p) : walls, periodic = p,
    )
end

# State the solver hands to the preconditioner hooks, for random cell viscosities in [1, contrast] on a
# stretched grid; `uniform` gives one viscosity on a uniform grid
function dense_context(ni, periodic; slip = true, contrast = 1.0e3, uniform = false)
    dt = 1.0
    flow_bcs = flow_conditions(periodic, slip)
    xvi = uniform ? (collect(range(0.0, 1.0; length = n + 1)) for n in ni) : stretched.(ni)
    grid = Geometry(device, xvi...; distributed = false, periodic)
    stokes = StokesArrays(backend, ni, flow_bcs)
    phase_ratios = one_phase_ratios(ni)
    el = ConstantElasticity(; G = 10.0, Kb = Inf)
    rheology = (linear_phase(el),)
    stokes.viscosity.η .= uniform ? device(ones(ni...)) : device(contrast .^ rand(ni...))
    dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, dt; preconditioner = FSAI())
    residuals = (stokes.R.Rx, stokes.R.Ry, stokes.R.Rz)
    return (;
        stokes, momentum_pressure = stokes.P, ϕ = nothing, air_phase = 0,
        viscosities = (stokes.viscosity.η, stokes.viscosity.ηv),
        dyrel, fields = JR3D.dyrel_fields(dyrel, Val(3)), residuals, θc = dyrel.P_num,
        ρg = ntuple(_ -> @zeros(ni...), Val(3)), flow_bcs, grid, rheology, phase_ratios, dt,
        dirichlet = JustRelax.velocity_dirichlet(flow_bcs), free_surface = false, linear_viscosity = true,
        η_bound = nothing, nout = 10, dim = Val(3), timer = nothing,
    )
end

# momentum rows `(d, i, j, k)`, stored at `V[d][i + 1, j + 1, k + 1]`
momentum_rows(ctx) = [(d, Tuple(I)...) for d in 1:3 for I in CartesianIndices(ctx.residuals[d])]
unit!(A, (d, i, j, k)) = (A[d] .= device(setindex!(zeros(size(A[d])), 1.0, i + 1, j + 1, k + 1)); A)
# spacings on the host, for control volumes evaluated outside a kernel
host_spacing(di) = map(d -> map(x -> x isa Number ? x : Array(x), d), (; di.center, di.vertex))
control_volume(di, (d, i, j, k)) = JR3D.control_volume3D(d, di.center, di.vertex, i, j, k)

# -A V on the momentum rows, from the stress of the solver at the frozen viscosity
function residual!(ctx, V)
    (; stokes, dyrel, rheology, phase_ratios, grid, dt, θc, flow_bcs, dirichlet, ρg, dim) = ctx
    velocities = @velocity(stokes)
    foreach(copyto!, velocities, V)
    JR3D._flow_bcs!(flow_bcs, velocities)
    JR3D.compute_∇V_strain_rate_RP!(stokes, dyrel, rheology, phase_ratios, grid._di, size(stokes.P), dt, true)
    JR3D.compute_stress_viscosity_DYREL!(
        dim, JR3D.trial_buffers(stokes), stokes, θc, dyrel.γ_eff, rheology, phase_ratios, 1, dt, 1.0, (;), (-Inf, Inf), true,
    )
    @parallel (@idx size(stokes.P)) JR3D.compute_PH_residual_V!(
        ctx.residuals..., velocities..., stokes.P, θc, @stress(stokes)..., ρg..., grid._di.center, grid._di.vertex, 0.0, dirichlet,
    )
    return map(Array, ctx.residuals)
end

# dense `S A` from the residual of unit velocities, and dense `GᵀG` of the kernels from the update of
# zero velocity for a unit `S R`
function dense_matrices(ctx)
    rows = momentum_rows(ctx)
    state = ctx.dyrel.preconditioner
    V = map(zero, @velocity(ctx.stokes))
    dVdτ = map(zero, ctx.residuals)
    SA, GtG = zeros(length(rows), length(rows)), zeros(length(rows), length(rows))
    dirichlet = values(ctx.dirichlet)
    di = host_spacing(ctx.grid.di)
    for (k, r) in enumerate(rows)
        foreach(A -> fill!(A, 0), V)
        R = residual!(ctx, unit!(V, r))
        SA[:, k] .= [-control_volume(di, s) * R[s[1]][s[2:end]...] for s in rows]
        foreach(A -> fill!(A, 0), (V..., dVdτ..., state.R...))
        unit!(state.R, r)
        JR3D.update!(state, V, dVdτ, 0.0, 1.0, dirichlet)
        GtG[:, k] .= [Array(V[s[1]])[(s[2:end] .+ 1)...] for s in rows]
    end
    return SA, GtG, rows
end

# lower neighbor of a row along `axis`, wrapped across a periodic seam; `nothing` beyond a wall
function lower_neighbor(ctx, r, axis)
    d, I = r[1], r[2:end]
    shift(m) = (d, Base.setindex(I, m, axis)...)
    I[axis] > 1 && return shift(I[axis] - 1)
    return JustRelax.periodic_dims(ctx.stokes)[axis] ? shift(size(ctx.residuals[d], axis)) : nothing
end

# `G` with the pattern {self, W, S, B}, from the entries of `S A` and the diagonal `S D` of the
# Gershgorin kernel
function reference_factor(ctx, SA, rows)
    index = Dict(r => k for (k, r) in enumerate(rows))
    D = map(Array, ctx.fields.D)
    di = host_spacing(ctx.grid.di)
    SD(r) = control_volume(di, r) * D[r[1]][r[2:end]...]
    G = zeros(size(SA))
    for (k, r) in enumerate(rows)
        nbrs = filter(!isnothing, [lower_neighbor(ctx, r, axis) for axis in 1:3])
        f = [-SA[k, index[s]] / SD(s) for s in nbrs]
        g = inv(sqrt(SD(r) - sum(f .^ 2 .* SD.(nbrs); init = 0.0)))
        G[k, k] = g
        foreach((s, fs) -> G[k, index[s]] = fs * g, nbrs, f)
    end
    return G
end

function test_dense(ni, periodic; slip = true)
    ctx = dense_context(ni, periodic; slip)
    state = ctx.dyrel.preconditioner
    @test JR3D.build!(state, ctx) == 6
    SA, GtG, rows = dense_matrices(ctx)
    @test SA ≈ SA' rtol = 1.0e-12
    G = reference_factor(ctx, SA, rows)
    @test GtG ≈ G' * G rtol = 1.0e-12
    # `M A = GᵀG S A` is similar to the symmetric `G S A Gᵀ`; the bound is proven in
    # verification/JustRelax/FSAIBound3D.lean
    λ = eigvals(GtG * SA)
    @test maximum(abs ∘ imag, λ) ≤ 1.0e-10
    @test maximum(real, λ) ≤ 6
    @test minimum(real, λ) ≥ -1.0e-10
    return nothing
end

# ------------------------------------------------------------------------------------ #
# Solves
# ------------------------------------------------------------------------------------ #
# A unit-viscosity box in pure shear with a sphere of viscosity `ηi` and radius 1/5 of the box at `c`
function inclusion(n, c, ηi; preconditioner)
    ni = (n, n, n)
    grid = Geometry(ni, (1.0, 1.0, 1.0); origin = (0.0, 0.0, 0.0))
    xc, yc, zc = map(Array, grid.xci)
    stokes = StokesArrays(backend, ni)
    stokes.viscosity.η .= device([sum(abs2, (x, y, z) .- c) ≤ 0.2^2 ? ηi : 1.0 for x in xc, y in yc, z in zc])
    xv, yv, zv = map(Array, grid.xvi)
    stokes.V.Vx[:, 2:(end - 1), 2:(end - 1)] .= device([x for x in xv, y in yc, z in zc])
    stokes.V.Vy[2:(end - 1), :, 2:(end - 1)] .= device([y for x in xc, y in yv, z in zc])
    stokes.V.Vz[2:(end - 1), 2:(end - 1), :] .= device([-2z for x in xc, y in yc, z in zv])
    walls = (left = true, right = true, top = true, bot = true, back = true, front = true)
    flow_bcs = VelocityBoundaryConditions(; free_slip = walls, no_slip = map(!, walls))
    return solve(stokes, flow_bcs, grid, ntuple(_ -> @zeros(ni...), Val(3)); preconditioner, prescribed_viscosity = true)
end

# Taylor–Green vortex with the analytical velocity on the boundary
function taylor_green(n; preconditioner)
    ni = (n, n, n)
    grid = Geometry(ni, (1.0, 1.0, 1.0); origin = (0.0, 0.0, 0.0))
    stokes = StokesArrays(backend, ni)
    xc, yc, zc = map(Array, grid.xci)
    fx = device([36π^2 * cospi(2x) * sinpi(2y) * sinpi(2z) for x in xc, y in yc, z in zc])
    vx(x, y, z) = -2cospi(2x) * sinpi(2y) * sinpi(2z)
    vy(x, y, z) = sinpi(2x) * cospi(2y) * sinpi(2z)
    vz(x, y, z) = sinpi(2x) * sinpi(2y) * cospi(2z)
    # analytical values on the outermost entries, which no boundary condition changes
    for (V, f, xi) in zip(@velocity(stokes), (vx, vy, vz), grid.xi_vel)
        x, y, z = map(Array, xi)
        A = [f(x[i], y[j], z[k]) for i in eachindex(x), j in eachindex(y), k in eachindex(z)]
        inner = map(s -> 2:(s - 1), size(A))
        A[inner...] .= 0
        copyto!(V, device(A))
    end
    none = (left = false, right = false, top = false, bot = false, back = false, front = false)
    flow_bcs = VelocityBoundaryConditions(; free_slip = none, no_slip = none)
    return solve(stokes, flow_bcs, grid, (fx, @zeros(ni...), @zeros(ni...)); preconditioner)
end

# Simple shear, periodic along x and y, driven by the velocity on the two z planes, of a box with an
# off-center sphere 1000 times stiffer
function periodic_shear(n; preconditioner)
    ni = (n, n, n)
    periodic = (true, true, false)
    grid = Geometry(device, (collect(range(0.0, 1.0; length = n + 1)) for _ in 1:3)...; distributed = false, periodic)
    none = (left = false, right = false, top = false, bot = false, back = false, front = false)
    flow_bcs = VelocityBoundaryConditions(; free_slip = none, no_slip = none, periodic = (left = true, right = true, top = false, bot = false, back = true, front = true))
    stokes = StokesArrays(backend, ni, flow_bcs)
    xc, yc, zc = map(Array, grid.xci)
    stokes.viscosity.η .= device([sum(abs2, (x, y, z) .- (0.3, 0.6, 0.45)) ≤ 0.2^2 ? 1.0e3 : 1.0 for x in xc, y in yc, z in zc])
    z = Array(grid.xi_vel[1][3])
    stokes.V.Vx .= device([z[k] - 0.5 for _ in 1:(n + 1), _ in 1:(n + 2), k in 1:(n + 2)])
    @views stokes.V.Vx[:, 2:(end - 1), 2:(end - 1)] .= 0.0
    return solve(stokes, flow_bcs, grid, ntuple(_ -> @zeros(ni...), Val(3)); preconditioner, prescribed_viscosity = true)
end

function solve(stokes, flow_bcs, grid, ρg; preconditioner, prescribed_viscosity = false)
    ni = size(stokes.P)
    phase_ratios = one_phase_ratios(ni)
    rheology = (linear_phase(),)
    flow_bcs!(stokes, flow_bcs)
    update_halo!(@velocity(stokes)...)
    dt = Inf
    args = (; T = 0.0, P = stokes.P, dt, prescribed_viscosity)
    prescribed_viscosity || (stokes.viscosity.η .= 1.0)
    dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, dt; ϵ = 1.0e-8, preconditioner)
    out = solve_DYREL!(
        stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, dt, igg;
        kwargs = (; iterMax_DR = 2.0e4, total_iterMax = 2.0e4, nout = 20, rel_drop = 0.1, verbose_PH = false, linear_viscosity = true, update_material = false),
    )
    return (; out.iter, out.converged, V = map(Array, @velocity(stokes)), P = Array(stokes.P))
end

# Both solutions meet the momentum tolerance, which bounds the pressure error only up to the
# viscosity contrast `Δη`. `fewer` asks for fewer FSAI iterations.
function test_same_solution(jacobi, fsai; Δη = 1.0, fewer = true)
    @test jacobi.converged && fsai.converged
    fewer && @test fsai.iter < jacobi.iter
    scale = sum(V -> maximum(abs, V), jacobi.V)
    for (a, b) in zip(jacobi.V, fsai.V)
        @test maximum(abs, a - b) ≤ 1.0e-6 * scale
    end
    @test maximum(abs, jacobi.P - fsai.P) ≤ 1.0e-6 * Δη * maximum(abs, jacobi.P)
    return nothing
end

const igg = let n = 16
    IGG(init_global_grid(n, n, n; init_MPI = !JustRelax.MPI.Initialized(), quiet = true)...)
end

@testset "FSAI 3D" begin
    Random.seed!(1)
    @testset "dense factor, periodic = $periodic, no slip = $(!slip)" for periodic in ((false, false, false), (true, false, false), (false, true, true), (true, true, true)), slip in (true, false)
        all(periodic) && !slip && continue
        test_dense((3, 4, 5), periodic; slip)
    end

    @testset "translation invariance, periodic = $periodic" for periodic in ((true, false, false), (true, true, true))
        ni = (5, 4, 3)
        ctx = dense_context(ni, periodic; uniform = true)
        state = ctx.dyrel.preconditioner
        JR3D.build!(state, ctx)
        for A in (state.g, state.gW, state.gS, state.gB), d in 1:3
            B = Array(A[d])[(1 .+ axes(ctx.residuals[d], a) for a in 1:3)...]
            for axis in findall(periodic)
                # every row along a periodic axis, seam rows included, has the same factor
                @test all(k -> selectdim(B, axis, k) ≈ selectdim(B, axis, 1), axes(B, axis))
            end
        end
    end

    n = 16
    @testset "SolVi" begin
        test_same_solution(map(pc -> inclusion(n, (0.5, 0.5, 0.5), 1.0e-3; preconditioner = pc), (Jacobi(), FSAI()))...; Δη = 1.0e3)
    end
    @testset "off-center inclusion, η = $ηi" for ηi in (1.0e3, 1.0e-3)
        test_same_solution(map(pc -> inclusion(n, (0.37, 0.42, 0.61), ηi; preconditioner = pc), (Jacobi(), FSAI()))...; Δη = 1.0e3)
    end
    @testset "periodic simple shear" begin
        test_same_solution(map(pc -> periodic_shear(n; preconditioner = pc), (Jacobi(), FSAI()))...; Δη = 1.0e3)
    end
    # one viscosity: FSAI takes as many iterations as Jacobi
    @testset "Taylor–Green" begin
        test_same_solution(map(pc -> taylor_green(n; preconditioner = pc), (Jacobi(), FSAI()))...; fewer = false)
    end

    finalize_global_grid(; finalize_MPI = false)
end
