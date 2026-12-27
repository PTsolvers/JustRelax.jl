push!(LOAD_PATH, "..")
@static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    using AMDGPU
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    import CUDA
end

using Test, Suppressor
using LinearAlgebra: Diagonal, Symmetric, cholesky, eigvals, norm, opnorm
using GeoParams
using JustRelax, JustRelax.JustRelax3D
using ParallelStencil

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
const AIR = 3

# the inner products of the eigenvalue estimate are global reductions
JustRelax.MPI.Initialized() || JustRelax.MPI.Init()

# ------------------------------------------------------------------------------------ #
# Models
# ------------------------------------------------------------------------------------ #
in_inclusion(x, y, z) = hypot(x - 0.41, y - 0.56, z - 0.37) < 0.25
const VISCOSITY = (;
    stiff = (x, y, z) -> in_inclusion(x, y, z) ? 1.0e3 : 1.0,
    weak = (x, y, z) -> in_inclusion(x, y, z) ? 1.0e-3 : 1.0,
    layers = (x, y, z) -> 0.3 < z < 0.6 ? 1.0e3 : 1.0,
)

# Vertices of `n` cells on [0, 1]; the largest cell is about `ratio` times wider than the smallest
refined_vertices(n, ratio) = (x = cumsum([0; [ratio^abs((2i - 1) / n - 1) for i in 1:n]]); x ./ x[end])

function flow_conditions(periodic, slip = true)
    px, py, pz = periodic
    p = (left = px, right = px, front = py, back = py, bot = pz, top = pz)
    none = map(_ -> false, p)
    walls = map(!, p)
    return VelocityBoundaryConditions(; free_slip = slip ? walls : none, no_slip = slip ? none : walls, periodic = p)
end

surface_height(x, y) = 0.7 + 0.1 * cospi(2x) * cospi(y)

# Part of a box below the surface
function rock_fraction((x1, x2), (y1, y2), (z1, z2); m = 8)
    at(a, b, l) = a + (b - a) * (l - 0.5) / m
    return sum(clamp((surface_height(at(x1, x2, p), at(y1, y2, q)) - z1) / (z2 - z1), 0, 1) for p in 1:m, q in 1:m) / m^2
end

function surface_rock_ratio(ni, xvi)
    cells(x) = collect(zip(x[1:(end - 1)], x[2:end]))
    # control volumes of the vertices, which end at the domain boundary
    duals(x) = cells([x[1]; (x[1:(end - 1)] .+ x[2:end]) ./ 2; x[end]])
    ϕ = RockRatio(backend, ni)
    for (name, staggered) in pairs((; center = (), vertex = (1, 2, 3), Vx = (1,), Vy = (2,), Vz = (3,), yz = (2, 3), xz = (1, 3), xy = (1, 2)))
        x, y, z = ntuple(d -> d in staggered ? duals(xvi[d]) : cells(xvi[d]), Val(3))
        getfield(ϕ, name) .= device([rock_fraction(a, b, c) for a in x, b in y, c in z])
    end
    return ϕ
end

# Rock of two phases, the second one mostly in the inclusion, below air where `surface` is set
@parallel_indices (i, j, k) function init_phases!(phases, x, y, z, surface)
    air = surface && z[k] > 0.7 + 0.1 * cospi(2 * x[i]) * cospi(y[j])
    fraction = in_inclusion(x[i], y[j], z[k]) ? 0.1 : 0.8
    @index phases[1, i, j, k] = air ? 0.0 : fraction
    @index phases[2, i, j, k] = air ? 0.0 : 1 - fraction
    @index phases[AIR, i, j, k] = air ? 1.0 : 0.0
    return nothing
end

function material(phase; ρ, η, G)
    elasticity = ConstantElasticity(; G, Kb = 100.0)
    return SetMaterialParams(;
        Phase = phase, Density = ConstantDensity(; ρ), Gravity = ConstantGravity(; g = 1.0),
        CompositeRheology = CompositeRheology((LinearViscous(; η), elasticity)), Elasticity = elasticity,
    )
end
# the shear moduli are large enough to keep the contrasts of `VISCOSITY` in the viscoelastic viscosity
const RHEOLOGY = (material(1; ρ = 1.0, η = 1.0, G = 1.0e4), material(2; ρ = 0.5, η = 100.0, G = 2.0e3), material(AIR; ρ = 0.0, η = 1.0e-3, G = 1.0e4))

function mixed_phases(grid, ni; surface = false)
    phase_ratios = PhaseRatios(backend_JP, length(RHEOLOGY), ni)
    for (ratios, staggered) in ((phase_ratios.center, ()), (phase_ratios.vertex, (1, 2, 3)), (phase_ratios.yz, (2, 3)), (phase_ratios.xz, (1, 3)), (phase_ratios.xy, (1, 2)))
        x, y, z = ntuple(d -> d in staggered ? grid.xvi[d] : grid.xci[d], Val(3))
        @parallel (@idx size(ratios)) init_phases!(ratios, x, y, z, surface)
    end
    return phase_ratios
end

# State the solver hands to `build!`. `free_surface` scales the stabilization below a curved surface, and
# `nothing` stands for a box full of rock.
function build_context(ni; viscosity, ratio = 1, periodic = (false, false, false), slip = true, free_surface = nothing, dt = 1.0)
    flow_bcs = flow_conditions(periodic, slip)
    xvi = refined_vertices.(ni, ratio)
    grid = Geometry(device, xvi...; distributed = false, periodic)
    phase_ratios = mixed_phases(grid, ni; surface = !isnothing(free_surface))
    stokes = StokesArrays(backend, ni, flow_bcs)
    xc, yc, zc = map(Array, grid.xci)
    η = [viscosity(x, y, z) for x in xc, y in yc, z in zc]
    ρg = ntuple(_ -> @zeros(ni...), Val(3))
    if isnothing(free_surface)
        ϕ, air_phase = nothing, 0
        stokes.viscosity.η .= device(η)
        dyrel = DYREL(backend, stokes, RHEOLOGY, phase_ratios, grid.di, dt; preconditioner = BPX())
    else
        ϕ, air_phase = surface_rock_ratio(ni, xvi), AIR
        air = [z > surface_height(x, y) for x in xc, y in yc, z in zc]
        stokes.viscosity.η .= device(ifelse.(air, 1.0e-3, η))
        ρg[3] .= device([a ? 0.0 : in_inclusion(x, y, z) ? 0.5 : 1.0 for (a, (x, y, z)) in zip(air, Iterators.product(xc, yc, zc))])
        dyrel = DYREL(backend, stokes, RHEOLOGY, phase_ratios, ϕ, grid.di, dt; preconditioner = BPX())
    end
    return (;
        stokes, ϕ, air_phase, dyrel, fields = JR3D.dyrel_fields(dyrel, Val(3)), ρg, flow_bcs, grid, rheology = RHEOLOGY,
        phase_ratios, dt, dirichlet = JustRelax.velocity_dirichlet(flow_bcs), free_surface = something(free_surface, false), dim = Val(3),
    )
end

# ------------------------------------------------------------------------------------ #
# Dense matrices
# ------------------------------------------------------------------------------------ #
# Matrix of the linear map `apply!(z, x)` from the entries `from` to the entries `to` of the arrays `x` and `z`
function dense_matrix(apply!, to, from)
    z = map(u -> device(zeros(size(u))), to)
    columns = map([(c, I) for c in eachindex(from) for I in findall(from[c])]) do (c, I)
        x = map(u -> zeros(size(u)), from)
        x[c][I] = 1
        foreach(A -> fill!(A, 0), z)
        apply!(z, map(device, x))
        reduce(vcat, map((z, u) -> Array(z)[u], z, to))
    end
    return reduce(hcat, columns)
end
dense_matrix(apply!, unknown) = dense_matrix(apply!, unknown, unknown)

unknown_rows(d) = map(A -> .!iszero.(Array(A)), d)

preconditioner_matrix(state) =
    dense_matrix((z, r) -> (foreach(copyto!, state.R, r); JR3D.apply_preconditioner!(z, state)), unknown_rows(state.d))
operator_matrix(ctx, state) = dense_matrix((R, V) -> JR3D.apply_operator!(R, state, ctx, V), unknown_rows(state.d))

# Momentum residual of the solver for the velocity `V` at a fixed viscosity
function momentum_residual!(ctx, V)
    (; stokes, ϕ, dyrel, rheology, phase_ratios, grid, dt, flow_bcs, ρg, free_surface, dirichlet) = ctx
    (; _di) = grid
    ni = size(stokes.P)
    velocities, residuals, θ = @velocity(stokes), @residuals(stokes.R), dyrel.P_num
    foreach(copyto!, velocities, V)
    JR3D._flow_bcs!(flow_bcs, velocities)
    if isnothing(ϕ)
        JR3D.compute_∇V_strain_rate_RP!(stokes, dyrel, rheology, phase_ratios, _di, ni, dt, true)
        JR3D.compute_stress_viscosity_DYREL!(
            Val(3), JR3D.trial_buffers(stokes), stokes, θ, dyrel.γ_eff, rheology, phase_ratios, 1, dt, 1.0, (;), (-Inf, Inf), true,
        )
        fractions = ()
    else
        JR3D.compute_∇V_strain_rate_RP!(stokes, dyrel, rheology, phase_ratios, ϕ, _di, ni, dt; air_phase = AIR)
        JR3D.compute_stress_DYREL!(stokes, rheology, phase_ratios, ϕ, 1.0, dt; air_phase = AIR)
        @. θ = dyrel.γ_eff * stokes.R.RP
        fractions = (ϕ,)
    end
    @parallel (@idx ni) JR3D.compute_PH_residual_V!(
        residuals..., velocities..., stokes.P, θ, @stress(stokes)..., ρg..., fractions..., _di.center, _di.vertex, dt * free_surface, dirichlet,
    )
    return residuals
end

# Matrix `S A` of the solver, with the whole free-surface stabilization
function solver_matrix(ctx, unknown)
    dc, dv = map(d -> map(x -> x isa Number ? x : Array(x), d), (ctx.grid.di.center, ctx.grid.di.vertex))
    volumes = map(enumerate(unknown)) do (d, u)
        S = zeros(size(u))
        for I in findall(u)
            S[I] = JR3D.control_volume3D(d, dc, dv, (Tuple(I) .- 1)...)
        end
        S
    end
    body_force = map(copy, momentum_residual!(ctx, map(zero, @velocity(ctx.stokes))))
    return dense_matrix(unknown) do R, V
        r = momentum_residual!(ctx, V)
        for d in 1:3
            view(R[d], map(ax -> 1 .+ ax, axes(r[d]))...) .= body_force[d] .- r[d]
            R[d] .*= device(volumes[d])
        end
    end
end

# Restriction `Pᵀ` to every level and prolongation `P` from it. All rows of `interior` hold an unknown of the box.
function test_transfers(state)
    interior(A) = map(eachindex(A)) do c
        u = falses(size(A[c]))
        for I in CartesianIndices(u)
            lower = Tuple(I) .≥ 2
            u[I] = all(lower) && JR3D.holds_row(A[c], c, state.periodic, Tuple(I)...)
        end
        u
    end
    # the last face of a level along a nonperiodic normal is not stored
    level_rows(level) = map(eachindex(level.r)) do c
        n = JR3D.cell_counts(level.normal)
        u = falses(size(level.r[c]))
        u[ntuple(d -> 2:(n[d] + (d != c) + (d == c && state.periodic[d])), Val(3))...] .= true
        u
    end
    fine, rows = map(similar, state.R), Tuple(interior(state.R))
    ones_d = map(A -> fill!(similar(A), 1), state.R)
    for level in state.levels
        coarse = Tuple(level_rows(level))
        restriction = dense_matrix(coarse, rows) do r, R
            JR3D.restrict_residual!(level, R)
            foreach(copyto!, r, level.r)
        end
        prolongation = dense_matrix(rows, coarse) do z, r
            @parallel (@idx JR3D.covering_size(z)) JR3D.bpx_prolong!(z, ones_d, r, level.tables.prolongation)
        end
        @test restriction ≈ prolongation' rtol = 1.0e-14
        @test all(>(0), sum(restriction; dims = 2))
        rows, ones_d = coarse, map(A -> fill!(similar(A), 1), level.r)
    end
    return nothing
end

# Checks the parts of `M A` on a small grid and returns the estimate of its largest eigenvalue over the exact one
function test_matrices(ni; kwargs...)
    ctx = build_context(ni; kwargs...)
    state = ctx.dyrel.preconditioner
    λmax = JR3D.build!(state, ctx)
    λ = JR3D.largest_eigenvalue!(state, ctx)
    test_transfers(state)

    unknown = unknown_rows(state.d)
    N, A = preconditioner_matrix(state), operator_matrix(ctx, state)
    @test N ≈ N' rtol = 1.0e-13
    @test A ≈ A' rtol = 1.0e-12
    U = cholesky(Symmetric(N)).U
    λ_exact = eigvals(Symmetric(U * Symmetric(A) * U'))
    @test 1 ≤ λ / last(λ_exact) ≤ 1.4

    # the solver operator is `A - E`, with `E` the horizontal part of the stabilization
    E = A - solver_matrix(ctx, unknown)
    n_horizontal = count(unknown[1]) + count(unknown[2])
    horizontal, vertical = 1:n_horizontal, (n_horizontal + 1):size(A, 1)
    @test maximum(abs, E[horizontal, :]) ≤ 1.0e-12 * maximum(abs, A)
    @test maximum(abs, E[vertical, vertical]) ≤ 1.0e-12 * maximum(abs, A)
    if iszero(ctx.free_surface)
        @test maximum(abs, E) ≤ 1.0e-12 * maximum(abs, A)
        @test λmax == λ
    else
        E[horizontal, :] .= 0
        E[vertical, vertical] .= 0
        @test all(≥(0), N)
        # largest real and imaginary parts of the quadratic form of `U E Uᵀ`
        δ, shift = λmax - λ, opnorm(U * E * U') / 2
        @test 0 < shift ≤ δ ≤ 5 * shift
        λ_solver = eigvals(U * (A - E) * U')
        @test maximum(real, λ_solver) ≤ λmax
        @test maximum(abs ∘ imag, λ_solver) ≤ δ
    end
    return λ / last(λ_exact)
end

# ------------------------------------------------------------------------------------ #
# Solves
# ------------------------------------------------------------------------------------ #
linear_phase() = SetMaterialParams(;
    Phase = 1, Density = ConstantDensity(; ρ = 0.0), Gravity = ConstantGravity(; g = 0.0),
    CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0),)),
)

# Flow driven by a dense inclusion of viscosity `viscosity` and a smooth load
function solve_box(n; viscosity, preconditioner, ratio = 1, periodic = (false, false, false), slip = true, ϵ = 1.0e-8)
    ni = (n, n, n)
    flow_bcs = flow_conditions(periodic, slip)
    grid = Geometry(device, refined_vertices.(ni, ratio)...; distributed = false, periodic)
    igg = IGG(init_global_grid(ni...; init_MPI = !JustRelax.MPI.Initialized(), quiet = true)...)
    phase_ratios = PhaseRatios(backend_JP, 1, ni)
    for ratios in (phase_ratios.center, phase_ratios.vertex, phase_ratios.yz, phase_ratios.xz, phase_ratios.xy)
        @parallel (@idx size(ratios)) one_phase!(ratios)
    end
    stokes = StokesArrays(backend, ni, flow_bcs)
    xc, yc, zc = map(Array, grid.xci)
    stokes.viscosity.η .= device([viscosity(x, y, z) for x in xc, y in yc, z in zc])
    load = [sinpi(z) * cospi(2x) * cospi(2y) + in_inclusion(x, y, z) for x in xc, y in yc, z in zc]
    ρg = @zeros(ni...), @zeros(ni...), device(load)
    rheology = (linear_phase(),)
    dt = Inf
    args = (; T = 0.0, P = stokes.P, dt, prescribed_viscosity = true)
    dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, dt; ϵ, preconditioner)
    time = @elapsed out = solve_DYREL!(
        stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, dt, igg;
        iterMax_DR = 1.0e5, total_iterMax = 1.0e5, nout = 20, rel_drop = 0.1, verbose_PH = false, verbose_DR = false, linear_viscosity = true, update_material = false,
    )
    finalize_global_grid(; finalize_MPI = false)
    return (; out.iter, out.converged, time, V = map(Array, @velocity(stokes)), P = Array(stokes.P), λmax = largest_eigenvalue(dyrel.preconditioner))
end

largest_eigenvalue(::Jacobi) = nothing
largest_eigenvalue(state) = state.iteration.λmax

@parallel_indices (i, j, k) function one_phase!(phases)
    @index phases[1, i, j, k] = 1.0
    return nothing
end

# Flow of the two rock phases below the curved surface
function solve_surface(n; preconditioner, ratio = 1, dt = 0.1, ϵ = 1.0e-9)
    ni = (n, n, n)
    flow_bcs = flow_conditions((false, false, false))
    xvi = refined_vertices.(ni, ratio)
    grid = Geometry(device, xvi...; distributed = false)
    igg = IGG(init_global_grid(ni...; init_MPI = !JustRelax.MPI.Initialized(), quiet = true)...)
    phase_ratios, ϕ = mixed_phases(grid, ni; surface = true), surface_rock_ratio(ni, xvi)
    stokes = StokesArrays(backend, ni)
    ρg = ntuple(_ -> @zeros(ni...), Val(3))
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt)
    dyrel = DYREL(backend, stokes, RHEOLOGY, phase_ratios, ϕ, grid.di, dt; ϵ, preconditioner)
    time = @elapsed out = solve_VariationalDYREL!(
        stokes, ρg, dyrel, flow_bcs, phase_ratios, ϕ, RHEOLOGY, args, grid, dt, igg;
        air_phase = AIR, free_surface = true, nout = 20, iterMax_DR = 5000, total_iterMax = 50_000,
        linear_viscosity = true, rel_drop = 0.1, verbose_PH = false, verbose_DR = false,
    )
    finalize_global_grid(; finalize_MPI = false)
    return (; out.iter, out.converged, time, V = map(Array, @velocity(stokes)), P = Array(stokes.P), λmax = largest_eigenvalue(dyrel.preconditioner))
end

function test_same_solution(jacobi, bpx; Δη = 1.0)
    @test jacobi.converged && bpx.converged
    @test bpx.iter < jacobi.iter
    scale = maximum(V -> maximum(abs, V), jacobi.V)
    for (a, b) in zip(jacobi.V, bpx.V)
        @test maximum(abs, a - b) ≤ 1.0e-6 * scale
    end
    # the momentum tolerance bounds the pressure error only up to the viscosity contrast
    @test maximum(abs, jacobi.P - bpx.P) ≤ 1.0e-6 * Δη * maximum(abs, jacobi.P)
    return nothing
end

@testset "BPX 3D" begin
    @testset "matrices, $name" for (name, ni, kwargs) in (
            ("stiff inclusion", (8, 9, 10), (; viscosity = VISCOSITY.stiff)),
            ("weak inclusion, nonuniform, no slip", (9, 8, 11), (; viscosity = VISCOSITY.weak, ratio = 4, slip = false)),
            ("layers, nonuniform", (8, 8, 11), (; viscosity = VISCOSITY.layers, ratio = 4)),
            ("stiff inclusion, periodic along x", (8, 9, 8), (; viscosity = VISCOSITY.stiff, periodic = (true, false, false))),
            ("layers, periodic along y, nonuniform", (9, 8, 8), (; viscosity = VISCOSITY.layers, ratio = 4, periodic = (false, true, false))),
            ("free surface", (8, 9, 10), (; viscosity = VISCOSITY.stiff, free_surface = false)),
            ("free surface, stabilized, nonuniform", (9, 8, 10), (; viscosity = VISCOSITY.stiff, ratio = 4, free_surface = true, dt = 0.1)),
        )
        ratio = test_matrices(ni; kwargs...)
        @info "estimate over exact λmax" name ratio
    end

    # 18 cells are coarsened to 9 and 4, and the last of the 4 holds three finer ones
    @testset "transfers and update on three grids" begin
        ctx = build_context((18, 16, 17); viscosity = VISCOSITY.layers, ratio = 4)
        state = ctx.dyrel.preconditioner
        @test length(state.levels) == 2
        @test JR3D.build!(state, ctx) < 9
        # `update!` from rest applies the same operator as `apply_preconditioner!`
        r = map(d -> device(rand(size(d)...) .* .!iszero.(Array(d))), state.d)
        z, V, dVdτ = map(zero, r), map(zero, r), map(zero, ctx.fields.dVdτ)
        foreach(copyto!, state.R, r)
        JR3D.apply_preconditioner!(z, state)
        foreach(copyto!, state.R, r)
        JR3D.update!(state, V, dVdτ, 0.0, 1.0, values(ctx.dirichlet))
        @synchronize
        @test all(map((a, b) -> Array(a) ≈ Array(b), z, V))
    end

    n = 16
    @testset "stiff inclusion" begin
        test_same_solution(map(preconditioner -> solve_box(n; viscosity = VISCOSITY.stiff, preconditioner), (Jacobi(), BPX()))...; Δη = 1.0e3)
    end
    # no slip in z: free slip would leave the mean horizontal velocity undetermined
    @testset "stiff inclusion, periodic along x and y" begin
        test_same_solution(map(preconditioner -> solve_box(n; viscosity = VISCOSITY.stiff, periodic = (true, true, false), slip = false, preconditioner), (Jacobi(), BPX()))...; Δη = 1.0e3)
    end
    @testset "below a free surface" begin
        test_same_solution(map(preconditioner -> solve_surface(n; preconditioner), (Jacobi(), BPX()))...)
    end
end
