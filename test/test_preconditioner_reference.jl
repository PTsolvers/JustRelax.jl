# Compare the 2D momentum operator, its diagonal, the FSAI preconditioner and the transfers of the BPX
# preconditioner with the exact values of the Lean models in `verification/JustRelax/` (see
# `verification/README.md`). The inputs are dyadic rationals, which `Float64` holds exactly, so every
# difference is round-off of the kernels.
push!(LOAD_PATH, "..")
@static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    using AMDGPU
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    import CUDA
end

using Test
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
const DT = 0.5
const RTOL = 1.0e-13

include("helpers_lean_reference.jl")
include("helpers_preconditioners.jl")

@parallel_indices (i, j) function one_phase!(p)
    @index p[1, i, j] = 1.0
    return nothing
end

rows(ni) = (ni[1] - 1, ni[2]), (ni[1], ni[2] - 1)

# both components of a quantity on the momentum rows
momentum(data, key, ni) = map((k, s) -> reshape(data[key * k], s), ("x", "y"), rows(ni))

# velocity-shaped device arrays that hold `A` on the momentum rows and zero elsewhere
function padded(A)
    return map(A) do a
        b = zeros(size(a) .+ 2)
        b[2:(end - 1), 2:(end - 1)] .= a
        device(b)
    end
end
unpadded(A) = map(a -> Array(a)[2:(end - 1), 2:(end - 1)], A)
host(A) = map(Array, A)

function flow_conditions(data, ni)
    ghosts = NamedTuple{(:left, :right, :bot, :top)}(data["ghosts"])
    @assert all(g -> abs(g) == 1, ghosts)
    select(g) = map(k -> ghosts[k] == g, (left = :left, right = :right, top = :top, bot = :bot))
    dirichlet = haskey(data, "fixedx") ?
        NamedTuple{(:Vx, :Vy)}(map(mask -> (; constant = 0.0, mask), padded(momentum(data, "fixed", ni)))) : (;)
    return VelocityBoundaryConditions(; free_slip = select(1), no_slip = select(-1), dirichlet)
end

function rock_ratio(data, ni)
    haskey(data, "rock_center") || return nothing
    ϕ = RockRatio(backend, ni)
    for (A, key) in ((ϕ.center, "rock_center"), (ϕ.vertex, "rock_vertex"), (ϕ.Vx, "rock_Vx"), (ϕ.Vy, "rock_Vy"))
        copyto!(A, device(reshape(data[key], size(A))))
    end
    return ϕ
end

# State the solver hands to the preconditioner hooks
function reference_context(data)
    xv, yv = data["x"], data["y"]
    ni = (length(xv), length(yv)) .- 1
    grid = Geometry(device, xv, yv; distributed = false)
    flow_bcs = flow_conditions(data, ni)
    ϕ = rock_ratio(data, ni)

    phase_ratios = PhaseRatios(backend_JP, 1, ni)
    @parallel (@idx ni) one_phase!(phase_ratios.center)
    @parallel (@idx ni .+ 1) one_phase!(phase_ratios.vertex)
    # `Inf`, a viscous material, for `inv(G dt) = 0`
    el = ConstantElasticity(; G = inv(only(data["invGdt"]) * DT), Kb = Inf)
    rheology = (
        SetMaterialParams(;
            Phase = 1, Density = ConstantDensity(; ρ = 0.0), Gravity = ConstantGravity(; g = 0.0),
            CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0), el)), Elasticity = el,
        ),
    )

    stokes = StokesArrays(backend, ni)
    copyto!(stokes.viscosity.η, device(reshape(data["eta"], ni)))
    copyto!(stokes.viscosity.ηv, device(reshape(data["etav"], ni .+ 1)))
    fractions = isnothing(ϕ) ? () : (ϕ,)
    dyrel = DYREL(backend, stokes, rheology, phase_ratios, fractions..., grid.di, DT; preconditioner = FSAI())
    copyto!(dyrel.γ_eff, device(reshape(data["gamma"], ni)))

    ρg = @zeros(ni...), @zeros(ni...)
    haskey(data, "rhog") && copyto!(ρg[2], device(reshape(data["rhog"], ni)))
    nblocks, nthreads = JR2D.thread_blocks(ni)
    return (;
        stokes, momentum_pressure = stokes.P, ϕ, air_phase = 0,
        viscosities = (stokes.viscosity.η, stokes.viscosity.ηv),
        dyrel, fields = JR2D.dyrel_fields(dyrel, Val(2)), residuals = (stokes.R.Rx, stokes.R.Ry), θc = dyrel.P_num,
        ρg, flow_bcs, grid, rheology, phase_ratios, dt = DT, dirichlet = JustRelax.velocity_dirichlet(flow_bcs),
        free_surface = haskey(data, "theta_dt") ? only(data["theta_dt"]) / DT : false, linear_viscosity = true,
        η_bound = nothing, weightR = nothing, nout = 10, dim = Val(2), timer = nothing, nblocks, nthreads,
    )
end

# Strain rate, stress and penalty pressure of the velocity `V`, as in an iteration of the solvers
function update_stress!(ctx, V)
    (; stokes, dyrel, rheology, phase_ratios, ϕ, grid, dt, θc, flow_bcs, dim) = ctx
    ni = size(stokes.P)
    foreach(copyto!, (stokes.V.Vx, stokes.V.Vy), V)
    JR2D._flow_bcs!(flow_bcs, (stokes.V.Vx, stokes.V.Vy))
    τ_trial = JR2D.trial_buffers(stokes)
    if isnothing(ϕ)
        JR2D.compute_∇V_strain_rate_RP!(stokes, dyrel, rheology, phase_ratios, grid._di, ni, dt, true)
        JR2D.compute_stress_viscosity_DYREL!(
            dim, τ_trial, stokes, θc, dyrel.γ_eff, rheology, phase_ratios, 1, dt, 1.0, (; P = stokes.P), (-Inf, Inf), true,
        )
    else
        JR2D.compute_∇V_strain_rate_RP!(stokes, dyrel, rheology, phase_ratios, ϕ, grid._di, ni, dt, true)
        JR2D.compute_stress_DYREL!(dim, τ_trial, stokes, rheology, phase_ratios, 1, dt; ϕ)
        @. θc = dyrel.γ_eff * stokes.R.RP + stokes.ΔPψ
    end
    return nothing
end

# Momentum residual at `V` from one iteration of each velocity update, and `dVdτ = M R` of the FSAI one
function solver_residuals!(ctx, V)
    (; fields, residuals) = ctx
    foreach(A -> fill!(A, 0.0), fields.dVdτ)
    update_stress!(ctx, V)
    JR2D.inner_step!(Jacobi(), ctx, 1)
    jacobi = map((R, D) -> R .* D, host(residuals), host(fields.D))

    foreach(A -> fill!(A, 0.0), fields.dVdτ)
    update_stress!(ctx, V)
    state = ctx.dyrel.preconditioner
    state.iteration.k = 0
    # a residual check every iteration: FSAI writes `residuals` only on iterations with one
    JR2D.inner_step!(state, merge(ctx, (; nout = 1)), 1)
    return jacobi, host(residuals), host(fields.dVdτ)
end

function test_reference_case(data)
    ctx = reference_context(data)
    (; stokes, fields, dyrel, grid, ϕ) = ctx
    ni = size(stokes.P)
    state = dyrel.preconditioner
    reference(key) = momentum(data, key, ni)
    load = haskey(data, "rhog")
    JR2D.setup!(state, ctx)
    JR2D.start_pass!(state, ctx)

    # The pivot 1/g² is a difference of terms as large as the diagonal S D, which amplifies round-off by
    # S D g², at most 180 here
    S = map(similar, state.R)
    scale_by_volume!(S, map(R -> fill!(similar(R), 1.0), ctx.residuals), grid.di)
    amplification = map((s, D, g2) -> max.(s .* D .* g2, 1.0), unpadded(S), reference("D"), reference("g2"))

    @testset "diagonal" begin
        # rows without a diagonal hold 1
        D = map(d -> ifelse.(iszero.(d), 1.0, d), reference("D"))
        @test relative_error(host(fields.D), D) ≤ RTOL
    end

    @testset "FSAI factor" begin
        g, gW, gS = map(unpadded, (state.g, state.gW, state.gS))
        g2 = reference("g2")
        @test map(x -> iszero.(x), g) == map(x -> iszero.(x), g2)
        rounding(expected) = map((a, e) -> a .* e, amplification, expected)
        @test relative_error(map(x -> x .^ 2, g), g2, rounding(g2)) ≤ RTOL
        @test relative_error(map((x, y) -> x .* y, g, gW), reference("ggW"), rounding(reference("ggW"))) ≤ RTOL
        @test relative_error(map((x, y) -> x .* y, g, gS), reference("ggS"), rounding(reference("ggS"))) ≤ RTOL
    end

    # The factor has no negative entry, so `M |r|` bounds the terms of `M r`
    preconditioned(r) = (z = map(zero, r); apply!(z, state, r, grid.di); unpadded(z))
    preconditioned_scale(r) = maximum(maximum, amplification) .* preconditioned(padded(map(x -> abs.(x), r)))
    @testset "M r" begin
        r = reference("r")
        @test relative_error(preconditioned(padded(r)), reference("Mr"), preconditioned_scale(r)) ≤ RTOL
    end

    V = padded(reference("V"))
    # The Gershgorin kernel stores the sum of the absolute entries of a row over its diagonal
    row_scale = map((D, λ) -> D .* λ .* maximum(x -> maximum(abs, x), reference("V")), host(fields.D), host(fields.λmaxV))
    AV = reference("AV")
    if load
        ρg_max = maximum(abs, data["rhog"])
        scale = map(s -> s .+ ρg_max, row_scale)
        # The residual also holds the body force, which its value at `V = 0` removes
        function residual_errors()
            R0, R = solver_residuals!(ctx, map(zero, V)), solver_residuals!(ctx, V)
            return ntuple(k -> relative_error(map(-, R0[k], R[k]), AV, scale), 2)
        end
        @testset "momentum residual" begin
            jacobi, fsai = residual_errors()
            @test fsai ≤ RTOL
            @test jacobi ≤ RTOL
        end
    else
        jacobi, fsai, dVdτ = solver_residuals!(ctx, V)
        @testset "momentum residual, $name" for (name, R) in (("Jacobi", jacobi), ("FSAI", fsai))
            @test relative_error(map(-, R), AV, row_scale) ≤ RTOL
        end
        @testset "M A V" begin
            @test relative_error(map(-, dVdτ), reference("MAV"), preconditioned_scale(row_scale)) ≤ RTOL
        end
        @testset "frozen operator" begin
            R = map(zero, V)
            frozen_operator(ctx)(R, map(copy, V))
            @test relative_error(map(-, unpadded(R)), AV, row_scale) ≤ RTOL
        end
    end
    return nothing
end

# 1D prolongation of the BPX preconditioner, and its restriction, the exact transpose. A case without
# `nodes` is on a uniform grid.
function test_transfer(name, data)
    periodic = startswith(name, "transfer-periodic")
    kind = occursin("-faces", name) ? :face : :cell
    m, N = Int.(data["size"])
    P = reshape(data["P"], m, N)
    x = get(data, "nodes", collect(0.0:(kind === :face && !periodic ? m + 1 : m)))
    rows = JR2D.axis_rows(x, get(data, "ghosts", (1, 1)), periodic)
    # the tables index arrays shaped like the velocity
    dense(table, n) = [sum(w for (k, w) in row if k == i + 1; init = 0.0) for row in table, i in 1:n]
    parents, children = kind === :face ? (rows.face_parents, rows.face_children) : (rows.cell_parents, rows.cell_children)
    @test maximum(abs, dense(parents, N) - P) ≤ RTOL
    @test dense(children, m) == dense(parents, N)'
    return nothing
end

@testset "Lean reference cases of the DYREL preconditioners" begin
    init_global_grid(8, 8, 1; init_MPI = !JustRelax.MPI.Initialized(), quiet = true)
    # the fixture also holds the 3D transfers of the BPX preconditioner
    cases = read_reference(joinpath(@__DIR__, "fixtures", "lean_preconditioners.tsv"); keep = !startswith("transfer3D-"))
    transfers = filter(startswith("transfer-") ∘ first, cases)
    operators = setdiff(cases, transfers)
    @test length(operators) == 23
    @test length(transfers) == 57
    @testset "$name" for (name, data) in operators
        test_reference_case(data)
    end
    @testset "$name" for (name, data) in transfers
        test_transfer(name, data)
    end
    finalize_global_grid(; finalize_MPI = false)
end
