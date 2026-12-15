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
import LinearAlgebra: dot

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

# Internal kernels and pullbacks live in the module of the selected backend.
const JR2K = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    Base.get_extension(JustRelax, :JustRelaxAMDGPUExt).JustRelax2D
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    Base.get_extension(JustRelax, :JustRelaxCUDAExt).JustRelax2D
else
    JustRelax2D
end

const TA = PTArray(backend)

# `DYREL` reduces over MPI; the grid size varies between cases, so no global grid is set up.
JustRelax.MPI.Initialized() || JustRelax.MPI.Init()

# Each test checks that a pullback is the transpose of the linearized forward map,
# ⟨J v, w⟩ = ⟨v, Jᵀ w⟩, for pseudo-random directions v and seeds w. J v is a central
# difference of the production forward kernels; Jᵀ w comes from the adjoint wrappers.

# Deterministic pseudo-random values in (-1, 1); the test environment has no `Random`.
function pseudo_random(dims, seed)
    values = [2 * mod(sin(12.9898 * k + 78.233 * seed) * 43758.5453, 1.0) - 1 for k in 1:prod(dims)]
    return reshape(values, dims)
end

# Every floating-point array of a solver state, to restore it between forward evaluations.
state_arrays!(out, x::AbstractArray{<:AbstractFloat}) = push!(out, x)
state_arrays!(out, x::Union{Tuple, NamedTuple}) = (foreach(y -> state_arrays!(out, y), x); out)
function state_arrays!(out, x)
    parentmodule(typeof(x)) === JustRelax || return out
    foreach(name -> state_arrays!(out, getfield(x, name)), fieldnames(typeof(x)))
    return out
end
state_arrays(x...) = unique(objectid, state_arrays!(Any[], x))

"""
    dot_product_test(forward!, reverse!, inputs, outputs, state; masks, h)

`inputs` and `outputs` are tuples of `primal => adjoint` array pairs; an in-place update lists
its array in both. `forward!()` evaluates the forward map from the primals in `state`;
`reverse!()` consumes the output seeds and accumulates into the input adjoints. The masks limit
the directions and seeds to the degrees of freedom of a reduced system.
"""
function dot_product_test(
        forward!, reverse!, inputs, outputs, state, adjoint_state;
        input_masks = map(_ -> nothing, inputs), output_masks = map(_ -> nothing, outputs),
        h = 1.0e-6, seed = 1,
    )
    # Linearize about a consistent state: the reverse reads the intermediates of the chain.
    forward!()
    arrays = state_arrays(state...)
    saved = map(copy, arrays)
    restore!() = foreach(copyto!, arrays, saved)
    restrict(A, ::Nothing) = A
    restrict(A, mask) = A .* mask
    v = map((p, m, k) -> restrict(pseudo_random(size(first(p)), seed + k), m), inputs, input_masks, Tuple(eachindex(inputs)))
    w = map((p, m, k) -> restrict(pseudo_random(size(first(p)), seed + 100 + k), m), outputs, output_masks, Tuple(eachindex(outputs)))

    function response(step)
        restore!()
        foreach((p, d) -> first(p) .+= step .* TA(d), inputs, v)
        forward!()
        return map(p -> Array(first(p)), outputs)
    end
    plus, minus = response(h), response(-h)
    Jv_w = sum(map((a, b, c) -> dot(a - b, c), plus, minus, w)) / 2h

    restore!()
    foreach(A -> fill!(A, 0), state_arrays(adjoint_state...))
    foreach((p, d) -> copyto!(last(p), TA(d)), outputs, w)
    reverse!()
    v_JTw = sum(map((p, d) -> dot(d, Array(last(p))), inputs, v))
    restore!()
    return Jv_w, v_JTw
end

@parallel_indices (i, j) function init_two_phases!(phases, offset)
    f = 0.5 + 0.4 * sin(1.3 * i + 0.7 * j + offset)
    @index phases[1, i, j] = f
    @index phases[2, i, j] = 1 - f
    return nothing
end

# Phase 2 is air above y = 0.7, with a mixed layer, so the rock ratio masks some rows.
@parallel_indices (i, j) function init_air!(phases, y)
    air = clamp((y[j] - 0.6) / 0.2, 0.0, 1.0)
    @index phases[1, i, j] = 1 - air
    @index phases[2, i, j] = air
    return nothing
end

function two_phase_ratios(ni; air = nothing)
    phase_ratios = PhaseRatios(backend_JP, 2, ni)
    if isnothing(air)
        @parallel (@idx ni) init_two_phases!(phase_ratios.center, 0.0)
        @parallel (@idx ni .+ 1) init_two_phases!(phase_ratios.vertex, 0.3)
    else
        @parallel (@idx ni) init_air!(phase_ratios.center, air.xci[2])
        @parallel (@idx ni .+ 1) init_air!(phase_ratios.vertex, air.xvi[2])
    end
    return phase_ratios
end

function material(phase; plasticity = (), G = 1.0, η = 1.0)
    elasticity = ConstantElasticity(; G, Kb = 5.0)
    return SetMaterialParams(;
        Phase = phase,
        Density = PT_Density(; ρ0 = 1.0 + 0.2 * phase, β = 0.05, α = 0.0, T0 = 0.0),
        Gravity = ConstantGravity(; g = 1.0),
        Elasticity = elasticity,
        CompositeRheology = CompositeRheology((LinearViscous(; η), elasticity, plasticity...)),
    )
end

const rheologies = (
    viscoelastic = (material(1), material(2; G = 0.5, η = 3.0)),
    drucker_prager = (
        material(1; plasticity = (DruckerPrager_regularised(; C = 0.05, ϕ = 30.0, Ψ = 10.0, η_vp = 0.1),)),
        material(2; G = 0.5, plasticity = (DruckerPrager_regularised(; C = 0.08, ϕ = 25.0, Ψ = 5.0, η_vp = 0.2),)),
    ),
    cap = (
        material(1; plasticity = (DruckerPragerCap(; C = 0.05, ϕ = 30.0, Ψ = 0.0, η_vp = 0.1, pT = -0.05),)),
        material(2; G = 0.5),
    ),
)

const flow_bcs_cases = (
    free_slip = VelocityBoundaryConditions(;
        free_slip = (left = true, right = true, top = true, bot = true),
    ),
    no_slip = VelocityBoundaryConditions(;
        no_slip = (left = true, right = true, top = true, bot = true),
        free_slip = (left = false, right = false, top = false, bot = false),
    ),
    periodic_x = VelocityBoundaryConditions(;
        free_slip = (left = false, right = false, top = true, bot = true),
        no_slip = (left = false, right = false, top = false, bot = false),
        periodic = (left = true, right = true, top = false, bot = false),
    ),
)

# A forward state with O(1) strain rates, so that the plastic cases yield.
function setup(ni, bcs, rheology; air = false)
    grid = Geometry(ni, (1.0, 1.0); origin = (0.0, 0.0))
    stokes = StokesArrays(backend, ni, bcs)
    adjoint = AdjointStokesArrays(backend, ni, bcs)
    phase_ratios = two_phase_ratios(ni; air = air ? grid : nothing)
    fields = (
        stokes.V.Vx, stokes.V.Vy, stokes.P, stokes.ΔPψ, stokes.ε.xx, stokes.ε.yy, stokes.ε.xy,
        stokes.τ.xx, stokes.τ.yy, stokes.τ.xy, stokes.τ.xy_c, stokes.τ.xx_v, stokes.τ.yy_v,
        stokes.τ_o.xx, stokes.τ_o.yy, stokes.τ_o.xy_c, stokes.τ_o.xx_v, stokes.τ_o.yy_v, stokes.τ_o.xy,
    )
    for (k, A) in enumerate(fields)
        copyto!(A, TA(pseudo_random(size(A), k)))
    end
    stokes.P .= 0.1 .+ 0.15 .* stokes.P
    stokes.viscosity.η .= 1.0 .+ 0.5 .* TA(pseudo_random(size(stokes.viscosity.η), 50)) .^ 2
    stokes.viscosity.ηv .= 1.0 .+ 0.5 .* TA(pseudo_random(size(stokes.viscosity.ηv), 51)) .^ 2
    ρg = (TA(pseudo_random(ni, 60)), 1.0 .+ 0.1 .* TA(pseudo_random(ni, 61)))
    dt = 0.5
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt)
    ϕ = RockRatio(backend, ni)
    update_rock_ratio!(ϕ, phase_ratios, air ? 2 : 0)
    dyrel = DYREL(backend, stokes, rheology, phase_ratios, ϕ, grid.di, dt)
    return (; grid, stokes, adjoint, phase_ratios, ρg, dt, args, ϕ, dyrel, rheology, bcs, ni)
end

# Threads compiling the same deferred Enzyme gradient at once used to deadlock the pointwise
# reverse. The test process may run with one thread, so this starts its own with two.
@testset "Pointwise reverse with two threads" begin
    if backend === JustRelax.CPUBackend
        code = """
        using JustRelax, JustRelax.JustRelax2D, ParallelStencil
        @init_parallel_stencil(Threads, Float64, 2)
        square!(y, x, i, j) = (y[i, j] = x[i, j]^2; nothing)
        ni = (8, 6)
        x, x̄ = rand(ni...), zeros(ni...)
        JustRelax2D.enzyme_reverse_pointwise!(square!, ni, (zeros(ni...) => ones(ni...), x => x̄))
        exit(x̄ ≈ 2 .* x ? 0 : 1)
        """
        command = `$(Base.julia_cmd()) -t 2 --startup-file=no --project=$(Base.active_project()) -e $code`
        process = run(pipeline(command; stdout = devnull, stderr = devnull); wait = false)
        finished = timedwait(() -> process_exited(process), 600.0) === :ok
        finished || kill(process)
        @test finished
        @test finished && success(process)
    end
end

@testset "Adjoint pullbacks are transposes of the forward kernels" begin
    sizes = ((5, 4), (4, 5))

    @testset "pressure-dependent buoyancy, ni = $ni" for ni in sizes
        s = setup(ni, flow_bcs_cases.free_slip, rheologies.viscoelastic)
        (; stokes, adjoint, phase_ratios, ρg, args, rheology) = s
        forward!() = JR2K.update_ρg!(ρg, phase_ratios, rheology, args)
        reverse!() = JR2K.enzyme_compute_ρg!(ρg, adjoint, phase_ratios, rheology, args, ni)
        inputs = (stokes.P => adjoint.P,)
        outputs = (ρg[1] => adjoint.dρgx, ρg[2] => adjoint.ρ)
        Jv_w, v_JTw = dot_product_test(forward!, reverse!, inputs, outputs, (stokes, ρg), (adjoint,))
        @test Jv_w ≈ v_JTw rtol = 1.0e-7
        # the adjoint sweep applies ∂ρg/∂P computed once per solve
        tangent = JR2K.buoyancy_pressure_tangent(ρg, phase_ratios, rheology, args, ni)
        @test !isnothing(tangent)
        reverse_tangent!() = JR2K.apply_buoyancy_tangent!(adjoint, tangent)
        Jv_w, v_JTw = dot_product_test(forward!, reverse_tangent!, inputs, outputs, (stokes, ρg), (adjoint,))
        @test Jv_w ≈ v_JTw rtol = 1.0e-7
    end

    # The implicit viscosity pullback, from local derivatives computed once per solve, against
    # its definition by Enzyme reverse sweeps: η̄ = (∂τ/∂η)ᵀ τ̄ / (1 − F), τ̄ += (∂η/∂τ)ᵀ η̄ and
    # P̄ += (∂η/∂P)ᵀ η̄, with F from unit viscosity seeds.
    @testset "implicit viscosity pullback, $name" for (name, bcs) in pairs(flow_bcs_cases)
        ni = (7, 6)
        elasticity = ConstantElasticity(; G = 1.0, Kb = 5.0)
        rheology = ntuple(2) do phase
            creep = DislocationCreep(; n = 3.0, r = 0.0, A = 1.0 / phase, E = 0.0, V = 8.3145)
            SetMaterialParams(;
                Phase = phase, Elasticity = elasticity,
                CompositeRheology = CompositeRheology((creep, elasticity)),
            )
        end
        s = setup(ni, bcs, rheology; air = true)
        (; stokes, adjoint, phase_ratios, dt, ϕ) = s
        args = (; T = @ones(ni .+ 2...), P = stokes.P, dt)
        air_phase = 2
        cutoff = (-Inf, Inf)
        center_stress = (stokes.τ.xx, stokes.τ.yy, stokes.τ.xy_c)
        JR2K.compute_stress_DYREL!(stokes, rheology, phase_ratios, ϕ, 1.0, dt; air_phase)
        seeds = (
            adjoint.τ.xx, adjoint.τ.yy, adjoint.τ.xy_c, adjoint.τ.xx_v, adjoint.τ.yy_v,
            adjoint.τ.xy, adjoint.τ.II, adjoint.θ,
        )
        initial = map((A, k) -> TA(pseudo_random(size(A), 200 + k)), seeds, Tuple(eachindex(seeds)))
        reverse_stress!(τ̄; η̄, η̄v) = JR2K.enzyme_reverse_stress_DYREL!(
            stokes, rheology, phase_ratios, ϕ, 1.0, dt, args;
            τ_bar = τ̄[1:3], τv_bar = τ̄[4:6], τII_bar = τ̄[7], θ_bar = τ̄[8], η_bar = η̄,
            ηv_bar = η̄v, air_phase,
        )
        # reverse of one center-viscosity evaluation: τ̄ += (∂η/∂τ)ᵀ η̄, and P̄ += (∂η/∂P)ᵀ η̄
        # when `P_bar` is given
        function reverse_viscosity!(η̄, τ̄; P_bar = nothing)
            point, pressure = if isnothing(P_bar)
                JR2K.compute_viscosity_kernel_point!, (args => nothing,)
            else
                JR2K.compute_viscosity_pressure_point!,
                    (args.P => P_bar, merge(args, (; P = nothing)) => nothing)
            end
            JR2K.enzyme_reverse_pointwise!(
                point, size(η̄),
                (
                    copy(stokes.viscosity.η) => η̄, 1.0 => nothing, phase_ratios.center => nothing,
                    center_stress[1] => τ̄[1], center_stress[2] => τ̄[2], center_stress[3] => τ̄[3],
                    pressure..., rheology => nothing, air_phase => nothing, cutoff => nothing,
                    JR2K.compute_viscosity_τII => nothing, JR2K.local_viscosity_args => nothing,
                ),
            )
            return nothing
        end
        zeros_like(A) = fill!(similar(A), 0)
        # the same at the vertices, from the vertex stresses and the arguments interpolated to
        # the vertices; P̄ goes through that interpolation
        args_v = JR2K.sample_vertex_viscosity_args(args, stokes)
        vertex_stress = (stokes.τ.xx_v, stokes.τ.yy_v, stokes.τ.xy)
        function reverse_vertex_viscosity!(η̄, τ̄; P_bar = nothing)
            P̄v = zeros_like(η̄)
            JR2K.enzyme_reverse_pointwise!(
                JR2K.compute_viscosity_pressure_point!, size(η̄),
                (
                    copy(stokes.viscosity.ηv) => η̄, 1.0 => nothing, phase_ratios.vertex => nothing,
                    vertex_stress[1] => τ̄[1], vertex_stress[2] => τ̄[2], vertex_stress[3] => τ̄[3],
                    args_v.P => P̄v, merge(args_v, (; P = nothing)) => nothing,
                    rheology => nothing, air_phase => nothing, cutoff => nothing,
                    JR2K.compute_viscosity_τII => nothing, JR2K.sampled_args => nothing,
                ),
            )
            isnothing(P_bar) || JR2K.enzyme_reverse_pointwise!(
                JR2K.vertex_pressure_point!, size(η̄),
                (zeros_like(η̄) => P̄v, stokes.P => P_bar, JR2K.periodic_dims(stokes) => nothing),
            )
            return nothing
        end

        # definition
        foreach(copyto!, seeds, initial)
        adjoint.P .= 0
        η̄, η̄v = zeros_like(stokes.viscosity.η), zeros_like(stokes.viscosity.ηv)
        reverse_stress!(map(copy, initial); η̄, η̄v)
        F, Fv = zeros_like(η̄), zeros_like(η̄v)
        τ̄_unit = (map(zeros_like, center_stress)..., map(zeros_like, seeds[4:6])...)
        reverse_viscosity!(fill!(similar(η̄), 1), τ̄_unit[1:3])
        reverse_vertex_viscosity!(fill!(similar(η̄v), 1), τ̄_unit[4:6])
        reverse_stress!((τ̄_unit..., zeros_like(stokes.τ.II), zeros_like(stokes.ΔPψ)); η̄ = F, η̄v = Fv)
        η̄ ./= 1 .- F
        η̄v ./= 1 .- Fv
        expected_η, expected_ηv = Array(η̄), Array(η̄v)
        reverse_viscosity!(η̄, seeds[1:3]; P_bar = adjoint.P)
        reverse_vertex_viscosity!(η̄v, seeds[4:6]; P_bar = adjoint.P)
        expected = (map(Array, seeds)..., Array(adjoint.P))

        # cached
        foreach(copyto!, seeds, initial)
        adjoint.P .= 0
        scratch = JR2K.implicit_viscosity_scratch(stokes, ϕ)
        JR2K.enzyme_prepare_variational_implicit_viscosity_τII!(
            scratch, stokes, adjoint, rheology, phase_ratios, ϕ, 1.0, dt, args, cutoff;
            air_phase,
        )
        @test maximum(abs, Array(F)) > 1.0e-3
        @test maximum(abs, expected[end]) > 1.0e-3
        @test Array(scratch.feedback) ≈ Array(F) rtol = 1.0e-10
        @test Array(scratch.η) ≈ expected_η rtol = 1.0e-10
        @test maximum(abs, Array(Fv)) > 1.0e-3
        @test Array(scratch.feedback_v) ≈ Array(Fv) rtol = 1.0e-10
        @test Array(scratch.ηv) ≈ expected_ηv rtol = 1.0e-10
        for (A, B) in zip((map(Array, seeds)..., Array(adjoint.P)), expected)
            @test A ≈ B rtol = 1.0e-10
        end
    end

    @testset "velocity boundary conditions, $name, ni = $ni" for (name, bcs) in pairs(flow_bcs_cases), ni in sizes
        s = setup(ni, bcs, rheologies.viscoelastic)
        (; stokes, adjoint) = s
        forward!() = flow_bcs!(stokes, bcs)
        reverse!() = JR2K.enzyme_flow_bcs!(stokes, adjoint, bcs)
        velocities = (stokes.V.Vx => adjoint.V.Vx, stokes.V.Vy => adjoint.V.Vy)
        Jv_w, v_JTw = dot_product_test(forward!, reverse!, velocities, velocities, (stokes,), (adjoint,))
        @test Jv_w ≈ v_JTw rtol = 1.0e-7
    end

    # One sweep of `variational_adjoint_residual!` is the transpose of the linearized forward
    # residual chain: boundary conditions, buoyancy, strain rate and continuity, stress,
    # momentum. With sticky air: directions and seeds live on the reduced (rock) space, the
    # degrees of freedom of the adjoint.
    @testset "variational adjoint residual, $rheology_name, $name, ni = $ni" for (rheology_name, rheology) in pairs(rheologies),
            (name, bcs) in pairs(flow_bcs_cases), ni in sizes
        s = setup(ni, bcs, rheology; air = true)
        (; stokes, adjoint, phase_ratios, ρg, dyrel, grid, dt, args, ϕ) = s
        air_phase = 2
        free_surface = true
        maskV = (
            similar(ϕ.Vx, Bool, size(stokes.R.Rx)), similar(ϕ.Vy, Bool, size(stokes.R.Ry)),
        )
        maskP = similar(ϕ.center, Bool)
        @parallel (@idx ni) JR2K.update_valid_c_mask!(maskP, ϕ)
        @parallel (@idx ni) JR2K.update_valid_v_masks!(maskV..., ϕ)
        @test !all(Array(maskP)) && any(Array(maskP))
        function forward!()
            flow_bcs!(stokes, bcs)
            JR2K.update_ρg!(ρg, phase_ratios, rheology, args; air_phase)
            JR2K.compute_∇V_strain_rate_RP!(
                stokes, dyrel, rheology, phase_ratios, ϕ, grid._di, ni, dt, true; args..., air_phase
            )
            JR2K.compute_stress_DYREL!(
                stokes, rheology, phase_ratios, ϕ, 1.0, dt;
                Pf = JR2K.fluid_pressure(args, stokes.P), air_phase,
            )
            @parallel (@idx ni) JR2K.compute_PH_residual_V!(
                stokes.R.Rx, stokes.R.Ry, @velocity(stokes)..., stokes.P, stokes.ΔPψ,
                @stress(stokes)..., ρg..., ϕ, grid._di.center, grid._di.vertex, dt * free_surface,
                VelocityBoundaryConditions().dirichlet,
            )
            return nothing
        end
        function reverse!()
            Rx, Ry = size(stokes.R.Rx), size(stokes.R.Ry)
            adjoint.λV.Vx[2:(Rx[1] + 1), 2:(Rx[2] + 1)] .= adjoint.R.Rx
            adjoint.λV.Vy[2:(Ry[1] + 1), 2:(Ry[2] + 1)] .= adjoint.R.Ry
            adjoint.λP .= adjoint.R.RP
            JR2K.initialize_adjoint_iteration!(adjoint, ni)
            JR2K.variational_adjoint_residual!(
                stokes, adjoint, ρg, dyrel, bcs, phase_ratios, ϕ, rheology, args, grid._di, ni,
                dt, 1.0, free_surface, air_phase, maskP, nothing, (-Inf, Inf),
            )
            return nothing
        end
        # Velocity rows in the reduced space; the boundary and ghost entries are not unknowns.
        function velocity_mask(V, mask)
            full = zeros(Bool, size(V))
            full[2:(size(mask, 1) + 1), 2:(size(mask, 2) + 1)] .= Array(mask)
            return full
        end
        inputs = (stokes.V.Vx => adjoint.V.Vx, stokes.V.Vy => adjoint.V.Vy, stokes.P => adjoint.P)
        outputs = (stokes.R.Rx => adjoint.R.Rx, stokes.R.Ry => adjoint.R.Ry, stokes.R.RP => adjoint.R.RP)
        Jv_w, v_JTw = dot_product_test(
            forward!, reverse!, inputs, outputs, (stokes, ρg), (adjoint,);
            input_masks = (velocity_mask(stokes.V.Vx, maskV[1]), velocity_mask(stokes.V.Vy, maskV[2]), Array(maskP)),
            output_masks = (Array(maskV[1]), Array(maskV[2]), Array(maskP)),
        )
        @test Jv_w ≈ v_JTw rtol = 1.0e-6
    end
    # The stress pullback of every sweep, through the local Jacobian recorded once per solve,
    # equals the full reverse of the stress kernel, and leaves the forward state unchanged.
    power_law = ntuple(2) do phase
        creep = DislocationCreep(; n = 3.0, r = 0.0, A = 1.0 / phase, E = 0.0, V = 8.3145)
        material(phase; plasticity = (creep,))
    end
    @testset "frozen stress pullback, $(air ? "sticky air" : "rock only"), $rheology_name, $name" for air in (false, true),
            (rheology_name, rheology) in pairs(merge(rheologies, (; power_law))), (name, bcs) in pairs(flow_bcs_cases)
        s = setup((7, 6), bcs, rheology; air)
        (; stokes, adjoint, phase_ratios, dt, args, ϕ) = s
        JR2K.compute_stress_DYREL!(stokes, rheology, phase_ratios, ϕ, 1.0, dt)
        arrays = state_arrays(stokes)
        saved = map(copy, arrays)
        law = JR2K.local_tangent(stokes, rheology, phase_ratios, ϕ, 1.0, dt, args)
        seeds = (
            adjoint.τ.xx, adjoint.τ.yy, adjoint.τ.xy_c, adjoint.τ.xx_v, adjoint.τ.yy_v,
            adjoint.τ.xy, adjoint.τ.II, adjoint.θ,
        )
        derivatives = (adjoint.ε.xx, adjoint.ε.yy, adjoint.ε.xy, adjoint.P, adjoint.viscosity.η)
        function pullback(stress)
            foreach(A -> fill!(A, 0), state_arrays(adjoint))
            foreach((A, k) -> copyto!(A, TA(pseudo_random(size(A), 300 + k))), seeds, Tuple(eachindex(seeds)))
            JR2K.enzyme_compute_stress_DYREL!(stokes, adjoint, stress, phase_ratios, ϕ, 1.0, dt, args)
            return map(Array, derivatives)
        end
        frozen = pullback(law)
        @test all(map((A, B) -> Array(A) == Array(B), arrays, saved))
        full = pullback(rheology)
        @test any(A -> !iszero(A), full)
        for (a, b) in zip(frozen, full)
            @test a ≈ b rtol = 1.0e-10 atol = 1.0e-12 * maximum(abs, b)
        end
    end
    # The colored probe of the inner preconditioner recovers the diagonal of the Schur-corrected
    # adjoint velocity operator exactly: against one unit vector per probe (period ≥ rows), on
    # a grid that needs wrap-aware colors in the periodic case.
    @testset "probed diagonal, $(air ? "sticky air" : "rock only"), $rheology_name, $name" for air in (false, true),
            (rheology_name, rheology) in pairs(merge(rheologies, (; power_law))), (name, bcs) in pairs(flow_bcs_cases)
        ni = (7, 6)
        s = setup(ni, bcs, rheology; air)
        (; stokes, adjoint, phase_ratios, ρg, dyrel, grid, dt, args, ϕ) = s
        JR2K.compute_stress_DYREL!(stokes, rheology, phase_ratios, ϕ, 1.0, dt)
        saved = map(copy, state_arrays(stokes))
        maskP = similar(ϕ.center, Bool)
        @parallel (@idx ni) JR2K.update_valid_c_mask!(maskP, ϕ)
        stress_law = JR2K.local_tangent(stokes, rheology, phase_ratios, ϕ, 1.0, dt, args)
        λV = (adjoint.λV.Vx, adjoint.λV.Vy)
        R = map(
            (A, S) -> @view(A[2:(size(S, 1) + 1), 2:(size(S, 2) + 1)]),
            (adjoint.V.Vx, adjoint.V.Vy), (stokes.R.Rx, stokes.R.Ry),
        )
        function residual!(λV_at, λP_at; seed)
            JR2K.reset_adjoint_residuals!(adjoint, ni, λV_at, λP_at)
            JR2K.variational_adjoint_residual!(
                stokes, adjoint, ρg, dyrel, bcs, phase_ratios, ϕ, rheology, args, grid._di, ni,
                dt, 1.0, true, air ? 2 : 0, maskP, nothing, (-Inf, Inf); stress_law,
            )
            @parallel (@idx ni) JR2K.adjoint_schur_correction!(
                adjoint.V.Vx, adjoint.V.Vy, adjoint.P, dyrel.γ_eff, dyrel.Dx, dyrel.Dy, ϕ, grid._di.center,
            )
            return nothing
        end
        periodic = JR2K.periodic_dims(stokes)
        colored, sweeps = JR2K.probed_diagonal(residual!, λV, R, adjoint.λP, periodic)
        single, _ = JR2K.probed_diagonal(residual!, λV, R, adjoint.λP, periodic; period = 100)
        @test sweeps < sum(length, R)
        for (a, b, g) in zip(colored, single, (dyrel.Dx, dyrel.Dy))
            a, b, g = Array(a), Array(b), Array(g)
            @test any(>(0), a)
            @test a ≈ b rtol = 1.0e-12
            # every row the Gershgorin diagonal excludes is excluded here too; it also gives
            # some eliminated rows (e.g. under sticky air) a placeholder value
            @test all(iszero, a[g .== 0])
        end
        @test all(map((A, B) -> Array(A) == Array(B), state_arrays(stokes), saved))
    end
    # The per-iteration reset (`reset_adjoint_residuals!`) zeroes only P and V: one reverse sweep
    # must consume every stress, strain-rate and residual seed.
    @testset "sweep consumes its seeds, $(air ? "sticky air" : "rock only"), $rheology_name, $name" for air in (false, true),
            (rheology_name, rheology) in pairs(rheologies), (name, bcs) in pairs(flow_bcs_cases)
        ni = (5, 4)
        s = setup(ni, bcs, rheology; air)
        (; stokes, adjoint, phase_ratios, ρg, dyrel, grid, dt, args, ϕ) = s
        adjoint.λV.Vx .= TA(pseudo_random(size(adjoint.λV.Vx), 7))
        adjoint.λV.Vy .= TA(pseudo_random(size(adjoint.λV.Vy), 8))
        adjoint.λP .= TA(pseudo_random(ni, 9))
        JR2K.initialize_adjoint_iteration!(adjoint, ni)
        maskP = similar(ϕ.center, Bool)
        @parallel (@idx ni) JR2K.update_valid_c_mask!(maskP, ϕ)
        JR2K.variational_adjoint_residual!(
            stokes, adjoint, ρg, dyrel, bcs, phase_ratios, ϕ, rheology, args, grid._di, ni,
            dt, 1.0, true, air ? 2 : 0, maskP, nothing, (-Inf, Inf),
        )
        seeds = (
            adjoint.ε.xx, adjoint.ε.yy, adjoint.ε.xy, adjoint.τ.xx, adjoint.τ.yy, adjoint.τ.xy_c,
            adjoint.τ.II, adjoint.τ.xx_v, adjoint.τ.yy_v, adjoint.τ.xy, adjoint.θ,
            adjoint.R.Rx, adjoint.R.Ry, adjoint.R.RP,
        )
        @test all(A -> all(iszero, Array(A)), seeds)
    end
end

@testset "Adjoint penalty parameters" begin
    @test isnothing(JR2K.adjoint_penalty_factor(:global, nothing))
    @test JR2K.adjoint_penalty_factor(:local, nothing) == 320.0
    @test JR2K.adjoint_penalty_factor(:local, nothing, 20.0) == 20.0
    @test JR2K.adjoint_penalty_factor(:local, 2.0) == 2.0
    @test_throws ArgumentError JR2K.adjoint_penalty_factor(:unknown, nothing)
    @test_throws ArgumentError JR2K.adjoint_penalty_factor(:global, 20.0)
    for factor in (0, -1, Inf, NaN, "20")
        @test_throws ArgumentError JR2K.adjoint_penalty_factor(:local, factor)
    end
    for air in (false, true), bulk in (2.5, Inf), bcs in (flow_bcs_cases.free_slip, flow_bcs_cases.periodic_x)
        (; stokes, adjoint, dyrel, phase_ratios, ϕ, rheology, grid, dt, ρg, ni) =
            setup((6, 5), bcs, rheologies.viscoelastic; air)
        fill!(dyrel.ηb, bulk)
        ds = JR2K.adjoint_dyrel!(adjoint, dyrel)
        η = copy(stokes.viscosity.η)
        penalty = copy(dyrel.γ_eff)
        mask = similar(stokes.P, Bool)
        @parallel (@idx ni) JR2K.update_valid_c_mask!(mask, ϕ)
        weight = Array(ϕ.center)
        num = 20 .* Array(η)
        expected = isinf(bulk) ? num ./ 2 : bulk .* num ./ (bulk .+ num)
        expected = map((g, w, m) -> m ? g / w : 0.0, expected, weight, Array(mask))
        configure!(factor, free_surface) = JR2K.configure_adjoint_penalty!(
            ds, stokes, phase_ratios, ϕ, rheology, grid, dt, ρg, free_surface, factor,
        )
        configure!(nothing, false)
        @test Array(ds.γ_eff) == Array(penalty)
        fill!(ds.Dx, NaN)
        fill!(ds.λmaxVx, NaN)
        configure!(20.0, false)
        @test Array(ds.γ_eff) ≈ expected
        @test all(isfinite, Array(ds.Dx))
        @test all(isfinite, Array(ds.λmaxVx))
        @test all(isfinite, Array(ds.dτVx))
        @test Array(ds.ηb) == Array(dyrel.ηb)
        @test Array(stokes.viscosity.η) == Array(η)
        @test Array(dyrel.γ_eff) == Array(penalty)
        diagonal = copy(ds.Dy)
        configure!(20.0, true)
        @test Array(ds.Dy) != Array(diagonal)
    end
end
