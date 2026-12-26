# Compare the 3D momentum operator of the DYREL velocity solve, its diagonal, the row sums behind the
# pseudo-time steps, the FSAI factor and the transfers of the BPX preconditioner with the exact values of the
# Lean models in `verification/JustRelax/` (see `verification/README.md`). The inputs are dyadic rationals, which `Float64` holds exactly, so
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

# control volumes of the momentum rows
function volumes(grid, ni)
    dc, dv = map(Array, grid.di.center), map(Array, grid.di.vertex)
    return ntuple(d -> [JR3D.control_volume3D(d, dc, dv, Tuple(I)...) for I in CartesianIndices(rows(ni)[d])], 3)
end
inner(A) = map(a -> Array(a)[2:(end - 1), 2:(end - 1), 2:(end - 1)], A)

# M y, as the velocity update of the solver from zero velocity, for a momentum-shaped `S y`
function apply_fsai!(ctx, state, Sy)
    foreach(copyto!, state.R, padded(Sy))
    V = map(zero, @velocity(ctx.stokes))
    JR3D.update!(state, V, map(zero, ctx.residuals), 0.0, 1.0, values(ctx.dirichlet))
    return inner(V)
end

function test_fsai(ctx, data, reference)
    ni = size(ctx.stokes.P)
    state = JR3D.preconditioner_state(FSAI(), ni, (false, false, false))
    if haskey(data, "singular")
        @test_throws "has a pivot that is not positive" JR3D.build!(state, ctx)
        return nothing
    end
    @test JR3D.build!(state, ctx) == 6
    g = inner(state.g)
    @test relative_error(map(a -> a .^ 2, g), reference("g2")) ≤ RTOL
    for (key, A) in (("ggW", state.gW), ("ggS", state.gS), ("ggB", state.gB))
        @test relative_error(map(.*, g, inner(A)), reference(key)) ≤ RTOL
    end
    # the terms of `M y` cancel, so round-off is measured against its largest entry
    largest(A) = map(a -> fill(maximum(abs, a), size(a)), A)
    S = volumes(ctx.grid, ni)
    Mr = reference("Mr")
    @test relative_error(apply_fsai!(ctx, state, map(.*, S, reference("r"))), Mr, largest(Mr)) ≤ RTOL
    if haskey(data, "MAVx")
        # `S A V` of the kernels, from the residual at `V` and at zero velocity
        V = padded(reference("V"))
        residual_AV = map((s, R0, R) -> s .* (R0 - R), S, outer_residual!(ctx, map(zero, V)), outer_residual!(ctx, V))
        MAV = reference("MAV")
        @test relative_error(apply_fsai!(ctx, state, residual_AV), MAV, largest(MAV)) ≤ RTOL
    end
    return nothing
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
    @testset "FSAI factor" test_fsai(ctx, data, reference)
    return nothing
end

# Prolongation and restriction of the BPX preconditioner between `ni` cells and the grid below, from the
# kernels applied to unit vectors. The restriction is the exact transpose.
function test_transfer(data)
    nodes = data["x"], data["y"], data["z"]
    ni = length.(nodes) .- 1
    n = ni .÷ 2
    periodic = Tuple(data["periodic"] .== 1)
    ghosts = ntuple(d -> Tuple(Int.(data["ghosts"][(2d - 1):(2d)])), 3)
    R, d, z = JR3D.velocity_arrays(ni), JR3D.velocity_arrays(ni), JR3D.face_arrays(n, periodic)
    normal, offset = first(JR3D.fine_coefficients(ni)), (0, 0, 0)
    level = JR3D.BPXLevel(
        JR3D.face_arrays(n, periodic), JR3D.face_arrays(n, periodic), JR3D.coefficients(n)...,
        JR3D.bpx_tables(normal, n, map(size, R), periodic), nothing,
    )
    JR3D.set_level_tables!(level, (; R, normal, offset), map(JR3D.axis_rows, nodes, ghosts, periodic), offset)

    # array indices of the unknowns on a grid with `m` cells
    unknowns(m) = ntuple(c -> CartesianIndices(ntuple(a -> 2:(m[a] + (a != c || periodic[a])), 3)), 3)
    fine, coarse = unknowns(ni), unknowns(n)
    # matrix of `apply!`, which maps `input` to `output`, for each component
    function matrices(apply!, output, rows, input, columns)
        M = map((i, j) -> zeros(length(i), length(j)), rows, columns)
        for m in 1:maximum(length, columns)
            foreach(input, columns) do A, j
                unit = zeros(size(A))
                m ≤ length(j) && (unit[j[m]] = 1)
                copyto!(A, device(unit))
            end
            foreach(A -> fill!(A, 0.0), output)
            apply!()
            foreach((B, A, i, j) -> m ≤ length(j) && (B[:, m] .= vec(Array(A)[i])), M, output, rows, columns)
        end
        return M
    end
    prolong!() = @parallel (@idx ni .+ 2) JR3D.bpx_prolong!(R, d, z, level.tables.prolongation)
    prolongation = matrices(prolong!, R, fine, z, coarse)
    restriction = matrices(() -> JR3D.restrict_residual!(level, R), level.r, coarse, R, fine)
    for (key, P, Pᵀ) in zip(("Px", "Py", "Pz"), prolongation, restriction)
        @test maximum(abs, vec(P) - data[key]) ≤ RTOL
        @test Pᵀ == P'
    end
    return nothing
end

@testset "Lean reference cases of the 3D DYREL operator" begin
    # the global reductions of the FSAI build need MPI
    JustRelax.MPI.Initialized() || JustRelax.MPI.Init()
    cases = read_reference(joinpath(@__DIR__, "fixtures", "lean_operators_3D.tsv"))
    @test length(cases) == 16
    @testset "$name" for (name, data) in cases
        test_reference_case(data)
    end
    transfers = read_reference(joinpath(@__DIR__, "fixtures", "lean_preconditioners.tsv"); keep = startswith("transfer3D-"))
    @test length(transfers) == 3
    @testset "$name" for (name, data) in transfers
        test_transfer(data)
    end
end
