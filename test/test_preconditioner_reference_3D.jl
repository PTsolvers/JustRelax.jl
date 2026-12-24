# Compare the 3D momentum operator of the DYREL velocity solve, its diagonal and the row sums behind the
# pseudo-time steps with the exact values of the Lean model in `verification/JustRelax/Reference3D.lean`
# (see `verification/README.md`). The inputs are dyadic rationals, which `Float64` holds exactly, so
# every difference is round-off of the kernels.
push!(LOAD_PATH, "..")
@static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    using AMDGPU
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    import CUDA
end

using Test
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
const DT = 0.5
const RTOL = 1.0e-13

include("helpers_lean_reference.jl")

@parallel_indices (i, j, k) function one_phase!(p)
    @index p[1, i, j, k] = 1.0
    return nothing
end

# the three components of a quantity on the momentum rows
rows(ni) = ntuple(d -> ntuple(k -> ni[k] - (k == d), 3), 3)
momentum(data, key, ni) = map((k, s) -> reshape(data[key * k], s), ("x", "y", "z"), rows(ni))

# velocity-shaped device arrays that hold `A` on the momentum rows and zero elsewhere
function padded(A)
    return map(A) do a
        b = zeros(size(a) .+ 2)
        b[2:(end - 1), 2:(end - 1), 2:(end - 1)] .= a
        device(b)
    end
end
host(A) = map(Array, A)

function flow_conditions(data)
    ghosts = NamedTuple{(:left, :right, :front, :back, :bot, :top)}(data["ghosts"])
    @assert all(g -> abs(g) == 1, ghosts)
    select(g) = map(==(g), ghosts)
    return VelocityBoundaryConditions(; free_slip = select(1), no_slip = select(-1))
end

function rock_ratio(data, ni)
    haskey(data, "rock_center") || return nothing
    ϕ = RockRatio(backend, ni)
    for location in fieldnames(typeof(ϕ))
        A = getfield(ϕ, location)
        copyto!(A, device(reshape(data["rock_$location"], size(A))))
    end
    return ϕ
end

# State the solver hands to the preconditioner hooks
function reference_context(data)
    nodes = data["x"], data["y"], data["z"]
    ni = length.(nodes) .- 1
    grid = Geometry(device, nodes...; distributed = false)
    flow_bcs = flow_conditions(data)
    ϕ = rock_ratio(data, ni)

    phase_ratios = PhaseRatios(backend_JP, 1, ni)
    for ratios in (phase_ratios.center, phase_ratios.vertex, phase_ratios.yz, phase_ratios.xz, phase_ratios.xy)
        @parallel (@idx size(ratios)) one_phase!(ratios)
    end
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
    fractions = isnothing(ϕ) ? () : (ϕ,)
    dyrel = DYREL(backend, stokes, rheology, phase_ratios, fractions..., grid.di, DT)
    copyto!(dyrel.γ_eff, device(reshape(data["gamma"], ni)))

    ρg = ntuple(_ -> @zeros(ni...), 3)
    haskey(data, "rhog") && copyto!(ρg[3], device(reshape(data["rhog"], ni)))
    nthreads = (32, 4, 1)
    return (;
        stokes, momentum_pressure = stokes.P, ϕ, air_phase = 0,
        viscosities = (stokes.viscosity.η, stokes.viscosity.ηv),
        dyrel, fields = JR3D.dyrel_fields(dyrel, Val(3)), residuals = (stokes.R.Rx, stokes.R.Ry, stokes.R.Rz),
        θc = dyrel.P_num, ρg, flow_bcs, grid, rheology, phase_ratios, dt = DT,
        dirichlet = JustRelax.velocity_dirichlet(flow_bcs),
        free_surface = haskey(data, "theta_dt") ? only(data["theta_dt"]) / DT : false, linear_viscosity = true,
        η_bound = nothing, nout = 10, dim = Val(3), timer = nothing, nblocks = cld.(ni, nthreads), nthreads,
    )
end

# Strain rate, stress and penalty pressure of the velocity `V`, as in an iteration of the solvers
function update_stress!(ctx, V)
    (; stokes, dyrel, rheology, phase_ratios, ϕ, grid, dt, θc, flow_bcs, dim) = ctx
    ni = size(stokes.P)
    velocities = (stokes.V.Vx, stokes.V.Vy, stokes.V.Vz)
    foreach(copyto!, velocities, V)
    JR3D._flow_bcs!(flow_bcs, velocities)
    τ_trial = JR3D.trial_buffers(stokes)
    if isnothing(ϕ)
        JR3D.compute_∇V_strain_rate_RP!(stokes, dyrel, rheology, phase_ratios, grid._di, ni, dt, true)
        JR3D.compute_stress_viscosity_DYREL!(
            dim, τ_trial, stokes, θc, dyrel.γ_eff, rheology, phase_ratios, 1, dt, 1.0, (;), (-Inf, Inf), true,
        )
    else
        JR3D.compute_∇V_strain_rate_RP!(stokes, dyrel, rheology, phase_ratios, ϕ, grid._di, ni, dt, true)
        JR3D.compute_stress_DYREL!(dim, τ_trial, stokes, rheology, phase_ratios, 1, dt; ϕ)
        @. θc = dyrel.γ_eff * stokes.R.RP + stokes.ΔPψ
    end
    return nothing
end

# Momentum residual at `V` that one iteration of the velocity update leaves behind
function fused_residual!(ctx, V)
    (; fields, residuals) = ctx
    foreach(A -> fill!(A, 0.0), fields.dVdτ)
    update_stress!(ctx, V)
    JR3D.inner_step!(Jacobi(), ctx, 1)
    return map((R, D) -> R .* D, host(residuals), host(fields.D))
end

# Momentum residual at `V` from the kernel of the outer iterations, which updates no velocity
function outer_residual!(ctx, V)
    (; stokes, residuals, ρg, grid, dt, free_surface, dirichlet, θc, ϕ) = ctx
    update_stress!(ctx, V)
    mask = isnothing(ϕ) ? () : (ϕ,)
    @parallel (@idx size(stokes.P)) JR3D.compute_PH_residual_V!(
        residuals..., stokes.V.Vx, stokes.V.Vy, stokes.V.Vz, stokes.P, θc,
        stokes.τ.xx, stokes.τ.yy, stokes.τ.zz, stokes.τ.yz, stokes.τ.xz, stokes.τ.xy, ρg..., mask...,
        grid._di.center, grid._di.vertex, dt * free_surface, dirichlet,
    )
    return host(residuals)
end

function test_reference_case(data)
    ctx = reference_context(data)
    (; stokes, fields, dyrel) = ctx
    ni = size(stokes.P)
    reference(key) = momentum(data, key, ni)
    JR3D.refresh_pseudo_time_steps!(ctx)

    # rows without a diagonal hold 1
    D = map(d -> ifelse.(iszero.(d), 1.0, d), reference("D"))
    λmax = map((c, d) -> ifelse.(iszero.(d), 1.0, c ./ d), reference("C"), reference("D"))
    @testset "diagonal" begin
        @test relative_error(host(fields.D), D) ≤ RTOL
    end
    @testset "row sums and pseudo-time steps" begin
        @test relative_error(host(fields.λmaxV), λmax) ≤ RTOL
        @test relative_error(host(fields.dτV), map(λ -> 2 * dyrel.CFL ./ sqrt.(λ), λmax)) ≤ RTOL
    end

    V = padded(reference("V"))
    AV = reference("AV")
    load = haskey(data, "rhog")
    ρg_max = load ? maximum(abs, data["rhog"]) : 0.0
    # the row sums bound the terms of a row for velocities of absolute value 1
    scale = map((d, λ) -> d .* λ .+ ρg_max, D, λmax)
    # The residual also holds the body force, which its value at `V = 0` removes
    operator_error(residual!) = map((R0, R, A, s) -> relative_error((R0 - R,), (A,), (s,)), residual!(ctx, map(zero, V)), residual!(ctx, V), AV, scale)

    @testset "operator, outer residual" begin
        @test maximum(operator_error(outer_residual!)) ≤ RTOL
    end
    @testset "operator, fused residual and update" begin
        @test maximum(operator_error(fused_residual!)) ≤ RTOL
    end
    return nothing
end

@testset "Lean reference cases of the 3D DYREL operator" begin
    cases = read_reference(joinpath(@__DIR__, "fixtures", "lean_operators_3D.tsv"))
    @test length(cases) == 14
    @testset "$name" for (name, data) in cases
        test_reference_case(data)
    end
end
