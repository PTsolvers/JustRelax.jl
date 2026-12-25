push!(LOAD_PATH, "..")

using GeoParams
using JustPIC
using JustRelax, JustRelax.JustRelax2D
using ParallelStencil
using Test
using TimerOutputs

@init_parallel_stencil(Threads, Float64, 2)

@parallel_indices (i, j) function _fill_phase!(phase)
    @index phase[1, i, j] = 1.0
    return nothing
end

@parallel_indices (i, j) function _fill_air_rock!(phase)
    @index phase[1, i, j] = 0.5
    @index phase[2, i, j] = 0.5
    return nothing
end

function full_volume_dyrel(igg; variational, hydrostatic = false, partial = false, plastic = false, legacy_grid = false, friction = 0.0, Pf = nothing, anderson_PH = 0, free_surface = false, dipping_gravity = false, solver_kwargs = (;))
    ni = (8, 8)
    grid = Geometry(ni, (1.0, 1.0))
    creep = LinearViscous(; η = 1.0)
    composite = plastic ?
        CompositeRheology((creep, DruckerPrager_regularised(; C = 0.5, ϕ = friction, η_vp = 0.1, Ψ = 0.0))) :
        CompositeRheology((creep,))
    gravity = dipping_gravity ?
        DippingGravity(; g = 1.0, gx = inv(sqrt(2)), gy = 0.0, gz = inv(sqrt(2))) :
        ConstantGravity(; g = hydrostatic ? 1.0 : 0.0)
    rheology = (
        SetMaterialParams(;
            Phase = 1,
            Density = ConstantDensity(; ρ = hydrostatic ? 1.0 : 0.0),
            Gravity = gravity,
            CompositeRheology = composite,
        ),
    )
    phase_ratios = PhaseRatios(JustPIC.CPU, 1, ni)
    @parallel (@idx ni) _fill_phase!(phase_ratios.center)
    @parallel (@idx ni .+ 1) _fill_phase!(phase_ratios.vertex)

    stokes = StokesArrays(CPUBackend, ni)
    ρg = @zeros(ni...), @zeros(ni...)
    dt = 1.0
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt)
    Pf === nothing || (args = (; args..., Pf))
    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = true, right = true, top = true, bot = true), free_surface,
    )
    if !hydrostatic
        stokes.V.Vx .= [x - 0.5 for x in grid.xvi[1], _ in 1:(ni[2] + 2)]
        stokes.V.Vy .= [0.5 - y for _ in 1:(ni[1] + 2), y in grid.xvi[2]]
        @views stokes.V.Vx[2:(end - 1), 2:(end - 1)] .= 0.0
        @views stokes.V.Vy[2:(end - 1), 2:(end - 1)] .= 0.0
    end
    flow_bcs!(stokes, flow_bcs)
    update_halo!(@velocity(stokes)...)

    kwargs = (;
        verbose_PH = false,
        verbose_DR = false,
        iterMax = hydrostatic ? 10_000 : 500,
        total_iterMax = hydrostatic ? 20_000 : 1_000,
        nout = 20,
        rel_drop = 0.5,
        linear_viscosity = !plastic,
        free_surface = partial,
        anderson_PH,
        solver_kwargs...,
    )
    ϕ = nothing
    if variational
        ϕ = RockRatio(CPUBackend, ni)
        update_rock_ratio!(ϕ, phase_ratios, 0)
        if partial
            ϕ.center[:, end] .= 0.25
            ϕ.vertex[:, (end - 1):end] .= 0.25
            ϕ.Vx[:, end] .= 0.25
            ϕ.Vy[:, end] .= 0.25
            ϕ.Vy[:, end - 1] .= 0.25
            ϕ.Vx[4, 4] = 0.0
        end
        dyrel = DYREL(CPUBackend, stokes, rheology, phase_ratios, ϕ, grid.di, dt; ϵ = 1.0e-6)
        # `legacy_grid` doubles as the switch between the two accepted keyword forms: the bundled
        # `kwargs = (; ...)` used by the miniapps and the plain keywords used by the docs.
        result = if legacy_grid
            solve_VariationalDYREL!(
                stokes, ρg, dyrel, flow_bcs, phase_ratios, ϕ, rheology, args,
                grid.di, dt, igg; kwargs
            )
        else
            solve_VariationalDYREL!(
                stokes, ρg, dyrel, flow_bcs, phase_ratios, ϕ, rheology, args,
                grid, dt, igg; kwargs...
            )
        end
    else
        dyrel = DYREL(CPUBackend, stokes, rheology, phase_ratios, grid.di, dt; ϵ = 1.0e-6)
        result = solve_DYREL!(
            stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, dt, igg; kwargs
        )
    end
    return stokes, result, ϕ
end

const TEST_IGG = IGG(init_global_grid(8, 8, 1; init_MPI = !JustRelax.MPI.Initialized())...)

@testset "DYREL pressure relaxation" begin
    P = zeros(2)
    JustRelax2D.relax_volumetric_mode!(P, fill(2.0, 2), fill(4.0, 2), trues(2), 0.25)
    @test P == fill(2.0, 2)
end

# Closed box, linear viscous and compressible, with a uniform volumetric source Q: the exact
# solution is V = 0 and the uniform pressure P = Kb·Q, a pure constant-pressure mode.
@testset "DYREL constant-pressure mode (variational = $variational, anderson_PH = $anderson_PH)" for variational in (false, true), anderson_PH in (0, 3)
    ni, Kb, Q, dt = (8, 8), 1.0e5, 1.0e-3, 1.0
    grid = Geometry(ni, (1.0, 1.0))
    el = ConstantElasticity(; G = 1.0, Kb)
    rheology = (
        SetMaterialParams(;
            Phase = 1, Density = ConstantDensity(; ρ = 0.0), Gravity = ConstantGravity(; g = 0.0),
            Elasticity = el, CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0), el)),
        ),
    )
    phase_ratios = PhaseRatios(JustPIC.CPU, 1, ni)
    @parallel (@idx ni) _fill_phase!(phase_ratios.center)
    @parallel (@idx ni .+ 1) _fill_phase!(phase_ratios.vertex)
    stokes = StokesArrays(CPUBackend, ni)
    stokes.Q .= Q
    ρg = @zeros(ni...), @zeros(ni...)
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt)
    flow_bcs = VelocityBoundaryConditions(; free_slip = (left = true, right = true, top = true, bot = true))
    flow_bcs!(stokes, flow_bcs)
    update_halo!(@velocity(stokes)...)
    # without the mode correction, plain DYREL does not converge here within 1,000 PH passes
    kwargs = (; verbose_PH = false, verbose_DR = false, iterMax = 2_000, total_iterMax = 2_000, nout = 20, rel_drop = 0.5, linear_viscosity = true, anderson_PH)
    result = if variational
        ϕ = RockRatio(CPUBackend, ni)
        update_rock_ratio!(ϕ, phase_ratios, 0)
        dyrel = DYREL(CPUBackend, stokes, rheology, phase_ratios, ϕ, grid.di, dt; ϵ = 1.0e-6)
        solve_VariationalDYREL!(stokes, ρg, dyrel, flow_bcs, phase_ratios, ϕ, rheology, args, grid, dt, TEST_IGG; kwargs...)
    else
        dyrel = DYREL(CPUBackend, stokes, rheology, phase_ratios, grid.di, dt; ϵ = 1.0e-6)
        solve_DYREL!(stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, dt, TEST_IGG; kwargs)
    end
    @test result.converged
    @test stokes.P ≈ fill(Kb * Q, ni) rtol = 1.0e-8
end

@testset "Variational DYREL volumetric compliance" begin
    # A uniform shift of the retained pressures moves each residual by ϕ.center / ηb,
    # because the continuity residual carries the rock fraction.
    ni = (2, 1)
    ϕ = RockRatio(CPUBackend, ni)
    ϕ.center[1, 1] = 1.0
    ϕ.center[2, 1] = 0.25
    ηb = reshape([4.0, 2.0], ni)
    mask = trues(ni)

    @test JustRelax2D.volumetric_compliance_total(ηb, ϕ, mask) ≈ 1 / 4 + 0.25 / 2
    # An incompressible rheology carries no uniform volumetric correction.
    @test JustRelax2D.volumetric_compliance_total(fill(Inf, ni), ϕ, mask) == 0.0
    mask[2, 1] = false
    @test JustRelax2D.volumetric_compliance_total(ηb, ϕ, mask) ≈ 1 / 4
end

# Cells mixing rock and air particles: air lies outside the rock domain, so with `air_phase` set
# their bulk modulus and thermal expansion are the rock's. Mixed in, the air's missing elasticity
# (Kb = Inf) makes the cell incompressible and its zero α halves the rock's.
@testset "Variational solvers exclude air from material averages" begin
    ni = (4, 4)
    grid = Geometry(ni, (1.0, 1.0))
    dt, Kb, α, ΔT0 = 0.5, 4.0, 0.1, 2.0
    el = ConstantElasticity(; G = 1.0, Kb)
    rock = SetMaterialParams(;
        Phase = 1,
        Density = PT_Density(; ρ0 = 1.0, β = 0.0, T0 = 0.0, α),
        CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0), el)),
        Elasticity = el,
    )
    air = SetMaterialParams(;
        Phase = 2,
        Density = ConstantDensity(; ρ = 0.0),
        CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0),)),
    )
    rheology = (rock, air)
    phase_ratios = PhaseRatios(JustPIC.CPU, 2, ni)
    @parallel (@idx ni) _fill_air_rock!(phase_ratios.center)
    @parallel (@idx ni .+ 1) _fill_air_rock!(phase_ratios.vertex)
    # every cell stays whole, so only the material averages change
    ϕ = RockRatio(CPUBackend, ni)
    update_rock_ratio!(ϕ, phase_ratios, 0)
    stokes = StokesArrays(CPUBackend, ni)
    stokes.viscosity.η .= 1.0
    dyrel = DYREL(CPUBackend, stokes, rheology, phase_ratios, ϕ, grid.di, dt)
    ΔT = fill(ΔT0, ni .+ 2)

    # DYREL: bulk viscosity, and the continuity residual of a still, unloaded state (α ΔT / dt)
    function dyrel_material(air_phase)
        JustRelax2D.DYREL!(dyrel, stokes, rheology, phase_ratios, ϕ, grid.di, dt; air_phase)
        JustRelax2D.compute_∇V_strain_rate_RP!(stokes, dyrel, rheology, phase_ratios, ϕ, grid._di, ni, dt; ΔT, air_phase)
        return copy(dyrel.ηb), copy(stokes.R.RP)
    end
    ηb, RP = dyrel_material(2)
    @test all(≈(Kb * dt), ηb)
    @test all(≈(α * ΔT0 / dt), RP)
    ηb, RP = dyrel_material(0)
    @test all(isinf, ηb)
    @test all(≈(α * ΔT0 / 2dt), RP)

    # Gershgorin bound: without air the mixed grid is a pure-rock grid; mixed in, the air's G = Inf
    # drops the rock's elasticity from the viscoelastic viscosity the bound is built on
    rock_only = PhaseRatios(JustPIC.CPU, 2, ni)
    @parallel (@idx ni) _fill_phase!(rock_only.center)
    @parallel (@idx ni .+ 1) _fill_phase!(rock_only.vertex)
    function bound(ratios, air_phase)
        JustRelax2D.DYREL!(dyrel, stokes, rheology, ratios, ϕ, grid.di, dt; air_phase)
        return copy(dyrel.Dx), copy(dyrel.Dy), copy(dyrel.λmaxVx), copy(dyrel.λmaxVy)
    end
    @test all(map(≈, bound(phase_ratios, 2), bound(rock_only, 0)))
    @test !all(map(≈, bound(phase_ratios, 0), bound(rock_only, 0)))

    # PT: continuity residual of a unit pressure change, -(P - P0) / (Kb dt)
    function pt_residual(air_phase)
        stokes.P .= 1.0
        stokes.P0 .= 0.0
        JustRelax2D.compute_variational_P!(
            stokes.P, stokes.P0, stokes.R.RP, stokes.∇V, stokes.Q, stokes.viscosity.η,
            rheology, phase_ratios, ϕ, dt, 1.0, 1.0, (;); air_phase,
        )
        return copy(stokes.R.RP)
    end
    @test all(≈(-1 / (Kb * dt)), pt_residual(2))
    @test all(iszero, pt_residual(0))
end

# PT stress update on the same mixed grid, one pseudo-time step from rest. Elastic: the old stress
# relaxes through the rock's shear modulus; mixed in, the air (G = Inf) makes the arithmetic phase
# mean of the shear modulus infinite, so the trial stress has no elastic part. Plastic: a trial stress below the rock's
# yield stress stays elastic; above it, the rock returns it alone, and mixed in, the air has no plastic
# law and weights the rock's multiplier by the rock fraction.
@testset "Variational PT stress update excludes air" begin
    ni = (4, 4)
    dt, θ_dτ = 0.5, 1.0
    air = SetMaterialParams(; Phase = 2, CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0),)))
    phase_ratios = PhaseRatios(JustPIC.CPU, 2, ni)
    @parallel (@idx ni) _fill_air_rock!(phase_ratios.center)
    @parallel (@idx ni .+ 1) _fill_air_rock!(phase_ratios.vertex)
    ϕ = RockRatio(CPUBackend, ni)
    update_rock_ratio!(ϕ, phase_ratios, 0)

    function pt_stress(rock, air_phase; τ_old = 0.0, ε0 = 0.0)
        stokes = StokesArrays(CPUBackend, ni)
        stokes.viscosity.η .= 1.0
        stokes.τ_o.xx .= τ_old
        stokes.τ_o.yy .= -τ_old
        stokes.ε.xx .= ε0
        stokes.ε.yy .= -ε0
        λ = zeros(ni)
        (; ε, ε_pl, τ) = stokes
        τ_trial = JustRelax2D.trial_buffers(stokes)
        JustRelax2D.compute_trial_stress!(τ_trial, stokes, stokes.viscosity.ηv, (rock, air), phase_ratios, dt, ϕ, air_phase)
        foreach(JustRelax2D.STRESS_PASSES_2D) do pass
            @parallel (@idx ni .+ 1) JustRelax2D.update_stresses_center_vertex!(
                pass,
                (ε.xx, ε.yy, ε.xy), (ε_pl.xx, ε_pl.yy, ε_pl.xy), stokes.EII_pl, stokes.ε_vol_pl,
                (τ.xx, τ.yy, τ.xy_c), (τ.xx_v, τ.yy_v, τ.xy), τ_trial,
                stokes.P, stokes.P, nothing, stokes.viscosity.η, stokes.viscosity.ηv, λ, zeros(ni .+ 1), τ.II, stokes.viscosity.η_vep,
                1.0, dt, θ_dτ, (rock, air), phase_ratios.center, phase_ratios.vertex, ϕ, air_phase,
            )
        end
        return copy(τ.xx), λ
    end

    # τ = dτ_r (1 + a) T with the trial stress T = 2 η_ve τ_old / (2 Ḡ dt), Ḡ = Σ r_p G_p,
    # η_ve = η / (1 + a), a = η / (Ḡ dt) and dτ_r = 1 / (θ_dτ + a + 1).
    # Rock alone (Ḡ = 1, η_ve = 1/3): T = 2/3, a = 2, dτ_r = 1/4, τ = 1/2. Half air: Ḡ = Inf, T = 0.
    el = ConstantElasticity(; G = 1.0, Kb = 4.0)
    elastic = SetMaterialParams(; Phase = 1, CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0), el)), Elasticity = el)
    @test all(≈(0.5), first(pt_stress(elastic, 2; τ_old = 1.0)))
    @test all(iszero, first(pt_stress(elastic, 0; τ_old = 1.0)))

    # trial τII = 2 η ε0 = 0.6, below the rock's yield stress C cos ϕ ≈ 0.87
    pl = DruckerPrager_regularised(; C = 1.0, ϕ = 30.0, η_vp = 1.0e-3, Ψ = 0.0)
    plastic = SetMaterialParams(; Phase = 1, CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0), pl)))
    τxx, λ = pt_stress(plastic, 2; ε0 = 0.3)
    @test all(iszero, λ)
    @test all(≈(0.3), τxx)
    @test all(iszero, last(pt_stress(plastic, 0; ε0 = 0.3)))
    # trial τII = 1.2: λ_rock = (τII - C cos ϕ) / (η + η_vp); half air: λ = λ_rock / 2
    λ_rock = (1.2 - cosd(30)) / (1 + 1.0e-3)
    @test all(≈(λ_rock), last(pt_stress(plastic, 2; ε0 = 0.6)))
    @test all(≈(λ_rock / 2), last(pt_stress(plastic, 0; ε0 = 0.6)))
end

@testset "Variational DYREL volumetric mode needs a closed domain" begin
    ni = (2, 2)
    ϕ = RockRatio(CPUBackend, ni)
    ϕ.center .= 1.0
    @test JustRelax2D.volumetric_mode_closed(ϕ)
    # a cut cell marks an embedded traction-free interface
    ϕ.center[1, 2] = 0.25
    @test !JustRelax2D.volumetric_mode_closed(ϕ)
end

@testset "DYREL free surface at the top fixes the pressure level" begin
    # closed box: P keeps its initial zero mean; free surface: P = ρg (ytop - y) with ρ = g = 1
    closed, closed_result, _ = full_volume_dyrel(TEST_IGG; variational = false, hydrostatic = true)
    open_box, open_result, _ = full_volume_dyrel(TEST_IGG; variational = false, hydrostatic = true, free_surface = true)
    grid = Geometry((8, 8), (1.0, 1.0))
    depth = [last(grid.xvi[2]) - y for _ in grid.xci[1], y in grid.xci[2]]
    @test closed_result.converged && open_result.converged
    @test sum(closed.P) / length(closed.P) ≈ 0 atol = 1.0e-6
    @test open_box.P ≈ depth rtol = 1.0e-5
    @test maximum(abs, open_box.V.Vy) < 1.0e-5
    @test_throws "free surface at the top boundary" full_volume_dyrel(TEST_IGG; variational = true, hydrostatic = true, free_surface = true)
end

@testset "Variational DYREL hydrostatic convergence" begin
    stokes, _, _ = full_volume_dyrel(TEST_IGG; variational = false, hydrostatic = true)
    stokes_variational, result, _ = full_volume_dyrel(
        TEST_IGG; variational = true, hydrostatic = true, legacy_grid = true
    )

    @test result.converged
    @test maximum(abs, stokes_variational.V.Vx) < 1.0e-5
    @test maximum(abs, stokes_variational.V.Vy) < 1.0e-5
    @test all(isfinite, stokes_variational.P)
    @test diff(stokes_variational.P; dims = 2) ≈ diff(stokes.P; dims = 2) rtol = 1.0e-4 atol = 1.0e-6

end

# Gravity tilted by 45° in the x-z plane: both buoyancy components drive the solve, so the
# fluid at rest carries a hydrostatic pressure that changes along x as well as along y.
function _test_directional_hydrostatics(stokes; atol_V = 1.0e-5)
    @test all(isfinite, stokes.P)
    @test maximum(abs, stokes.V.Vx) < atol_V
    @test maximum(abs, stokes.V.Vy) < atol_V
    # ρ gx dx = 1 · (1/√2) · (1/8) ≈ 0.088 per cell
    @test maximum(abs, diff(stokes.P; dims = 1)) ≈ inv(sqrt(2)) / 8 rtol = 0.05
    return nothing
end

@testset "DYREL directional gravity (variational = $variational)" for variational in (false, true)
    stokes, result, _ = full_volume_dyrel(
        TEST_IGG; variational, hydrostatic = true, dipping_gravity = true
    )
    @test result.converged
    _test_directional_hydrostatics(stokes)
end

@testset "Pseudo-transient Stokes directional gravity (variational = $variational)" for variational in (false, true)
    ni, li = (8, 8), (1.0, 1.0)
    grid = Geometry(ni, li)
    el = ConstantElasticity(; G = 1.0, Kb = Inf)
    rheology = (
        SetMaterialParams(;
            Phase = 1,
            Density = ConstantDensity(; ρ = 1.0),
            Gravity = DippingGravity(; g = 1.0, gx = inv(sqrt(2)), gy = 0.0, gz = inv(sqrt(2))),
            # the pseudo-transient solvers take their damping from the shear modulus
            CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0), el)),
            Elasticity = el,
        ),
    )
    stokes = StokesArrays(CPUBackend, ni)
    pt_stokes = PTStokesCoeffs(li, li ./ ni; ϵ_abs = 1.0e-10, ϵ_rel = 1.0e-10, Re = 3π, r = 0.7, CFL = 0.9 / √2.1)
    ρg = @zeros(ni...), @zeros(ni...)
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt = 1.0)
    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = true, right = true, top = true, bot = true),
    )
    kwargs = (; iterMax = 50_000, nout = 1_000, verbose = false)
    if variational
        phase_ratios = PhaseRatios(JustPIC.CPU, 1, ni)
        @parallel (@idx ni) _fill_phase!(phase_ratios.center)
        @parallel (@idx ni .+ 1) _fill_phase!(phase_ratios.vertex)
        ϕ = RockRatio(CPUBackend, ni)
        update_rock_ratio!(ϕ, phase_ratios, 0)
        solve_VariationalStokes!(
            stokes, pt_stokes, grid, flow_bcs, ρg, phase_ratios, ϕ, rheology, args, 1.0, TEST_IGG;
            kwargs...
        )
    else
        # the solver without phase ratios takes a single material
        solve!(stokes, pt_stokes, grid, flow_bcs, ρg, rheology[1], args, 1.0, TEST_IGG; kwargs)
    end
    _test_directional_hydrostatics(stokes)
end

@testset "Variational DYREL partial-volume rows" begin
    stokes, result, ϕ = full_volume_dyrel(
        TEST_IGG; variational = true, hydrostatic = true, partial = true
    )

    @test all(isfinite, stokes.V.Vx)
    @test all(isfinite, stokes.V.Vy)
    @test all(isfinite, stokes.P)
    # The dry face ϕ.Vx[4, 4] (stored at Vx[4, 5]) carries the mean of its active neighbours.
    active = filter(K -> checkbounds(Bool, ϕ.Vx, K...) && ϕ.Vx[K...] > 0, [(3, 4), (5, 4), (4, 3), (4, 5)])
    @test !isempty(active)
    @test stokes.V.Vx[4, 5] ≈ sum(K -> stokes.V.Vx[K[1], K[2] + 1], active) / length(active)
    # A single dry face eliminates the continuity row of both cells it separates,
    # even though they are full: the pressure of each acts back on that face through
    # the weighted gradient, so the divergence it contributes cannot be relieved.
    @test ϕ.center[3, 4] == 1.0
    @test ϕ.center[4, 4] == 1.0
    @test !JustRelax2D.isvalid_vx(ϕ, 4, 4)
    @test stokes.P[3, 4] == 0.0
    @test stokes.P[4, 4] == 0.0
    @test ϕ.center[1, end] == 0.25
    @test isfinite(result.err)
    # The free-surface stabilization resists a uniform pressure shift; the secant
    # correction of the mean pressure removes that slow mode.
    @test result.converged
    @test result.iter < 10_000
    @test isnothing(JustRelax2D.pressure_mean_secant(false, stokes.P))

    # The fused DYREL kernel must apply the same cut-cell weights as the
    # reference variational strain-rate kernel.
    ni = size(stokes.P)
    grid = Geometry(ni, (1.0, 1.0))
    reference = StokesArrays(CPUBackend, ni)
    copyto!(reference.V.Vx, stokes.V.Vx)
    copyto!(reference.V.Vy, stokes.V.Vy)
    @parallel (@idx ni) JustRelax2D.compute_∇V!(reference.∇V, @velocity(reference), ϕ, grid._di.vertex)
    @parallel (@idx ni .+ 1) JustRelax2D.compute_strain_rate!(
        @strain(reference)...,
        reference.∇V,
        @velocity(reference)...,
        ϕ,
        grid._di.vertex,
        grid._di.velocity...,
    )
    @test stokes.ε.xx ≈ reference.ε.xx
    @test stokes.ε.yy ≈ reference.ε.yy
    @test stokes.ε.xy ≈ reference.ε.xy
end

# Rock fractions of a flat free surface lying `frac` of a cell above vertex row
# `jcut`, on a grid of unit cells with vertices at integer heights. Each staggered
# control volume gets the fraction of its own box that sits below the surface, the
# way a geometric cut-cell routine builds them: the `Vy` and vertex volumes straddle
# two cell halves, so they run dry as soon as the surface drops below a cell centre.
function flat_surface_ratios(ni, jcut, frac)
    ϕ = RockRatio(CPUBackend, ni)
    nx, ny = ni
    h = jcut + frac
    below(ybot, ytop) = clamp((h - ybot) / (ytop - ybot), 0, 1)
    for j in 1:ny, i in 1:nx
        ϕ.center[i, j] = below(j - 1, j)
    end
    for j in 1:ny, i in 1:(nx + 1)
        ϕ.Vx[i, j] = below(j - 1, j)
    end
    for j in 1:(ny + 1), i in 1:nx
        ϕ.Vy[i, j] = below(j - 1.5, j - 0.5)
    end
    for j in 1:(ny + 1), i in 1:(nx + 1)
        ϕ.vertex[i, j] = below(j - 1.5, j - 0.5)
    end
    return ϕ
end

# A column at rest under a flat free surface. `ρ = g = 1` and the cells are unit
# squares, so `ϕ.center * P`, the pressure the momentum operator sees, is the depth of
# the cell centre below the surface; in a cut cell whose centre lies above the surface
# it is zero.
function hydrostatic_column(igg, frac; ni = (4, 8), jcut = 5, start_at_rest = true)
    grid = Geometry(ni, Float64.(ni))
    rheology = (
        SetMaterialParams(;
            Phase = 1,
            Density = ConstantDensity(; ρ = 1.0),
            Gravity = ConstantGravity(; g = 1.0),
            CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0),)),
        ),
    )
    phase_ratios = PhaseRatios(JustPIC.CPU, 1, ni)
    @parallel (@idx ni) _fill_phase!(phase_ratios.center)
    @parallel (@idx ni .+ 1) _fill_phase!(phase_ratios.vertex)

    ϕ = flat_surface_ratios(ni, jcut, frac)
    h = jcut + frac
    stokes = StokesArrays(CPUBackend, ni)
    for j in axes(stokes.P, 2), i in axes(stokes.P, 1)
        f = ϕ.center[i, j]
        stokes.P[i, j] = iszero(f) ? 0.0 : max(h - (j - 0.5), 0.0) / f
    end
    exact = copy(stokes.P)
    start_at_rest || fill!(stokes.P, 0.0)

    ρg = @zeros(ni...), @zeros(ni...)
    dt = 1.0
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt)
    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = true, right = true, top = true, bot = true),
    )
    flow_bcs!(stokes, flow_bcs)
    dyrel = DYREL(CPUBackend, stokes, rheology, phase_ratios, ϕ, grid.di, dt; ϵ = 1.0e-10)
    result = solve_VariationalDYREL!(
        stokes, ρg, dyrel, flow_bcs, phase_ratios, ϕ, rheology, args, grid, dt, igg;
        kwargs = (;
            air_phase = 0, verbose_PH = false, verbose_DR = false,
            linear_viscosity = true, iterMax = 50_000, total_iterMax = 100_000, nout = 50,
        ),
    )
    return stokes, ϕ, exact, result
end

@testset "Variational DYREL hydrostatic cut cells" begin
    for frac in (0.05, 0.25, 0.5, 0.75, 0.95)
        stokes, ϕ, exact, result = hydrostatic_column(TEST_IGG, frac)

        @test result.converged
        # A column already at rest must stay there, whether the surface cuts the top
        # cell above or below its centre.
        @test maximum(abs, stokes.V.Vy) < 1.0e-8

        # The body force on each `Vy` face is weighted by the face's own rock
        # fraction, so the column is exact whether or not the cut cell survives
        # `isvalid_c`, which drops it once its top `Vy` face runs dry (frac ≤ 0.5).
        @test stokes.P ≈ exact atol = 1.0e-8
        frac ≤ 0.5 && @test stokes.P[2, 6] == 0.0
    end
end

@testset "Variational DYREL cut-cell penalty" begin
    # `γ_eff` is the step length of the pressure update `P += γ_eff * RP`, and `RP`
    # carries `ϕ.center` once. Their product is what sets how fast a pressure relaxes,
    # so it must not depend on how much rock the cell holds; otherwise a cut cell
    # converges `ϕ.center` times slower than the interior and is left visibly
    # under-converged along a free surface.
    ni = (3, 1)
    rheology = (
        SetMaterialParams(;
            Phase = 1,
            Density = ConstantDensity(; ρ = 1.0),
            CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0),)),
        ),
    )
    phase_ratios = PhaseRatios(JustPIC.CPU, 1, ni)
    @parallel (@idx ni) _fill_phase!(phase_ratios.center)

    ϕ = RockRatio(CPUBackend, ni)
    foreach(f -> fill!(getfield(ϕ, f), 1.0), (:center, :vertex, :Vx, :Vy))
    ϕ.center[2, 1] = 0.5
    ϕ.center[3, 1] = 0.05

    ηb, γ_eff = @zeros(ni...), @zeros(ni...)
    η = @ones(ni...)
    @parallel (@idx ni) JustRelax2D.compute_bulk_viscosity_and_penalty!(
        ηb, γ_eff, rheology, phase_ratios.center, η, @ones((ni .+ 1)...), ϕ, 0, 1.0, 4.0, 1.0, GlobalPenalty()
    )

    @test all(γ_eff .* ϕ.center .≈ γ_eff[1, 1])
    # The bulk viscosity is a coefficient of the continuity equation, not a step
    # length, and stays the plain material value.
    @test all(ηb .≈ ηb[1, 1])
end

@testset "Variational DYREL vertex viscosity" begin
    # `compute_stress_DYREL!` builds the vertex stress from the vertex viscosity `ηv`
    # evaluated at the vertices, so the Gershgorin diagonal has to sample `ηv` as well,
    # not a combination of the cell viscosities.
    ni = (4, 4)
    grid = Geometry(ni, Float64.(ni))
    rheology = (
        SetMaterialParams(;
            Phase = 1,
            Density = ConstantDensity(; ρ = 1.0),
            CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0),)),
        ),
    )
    phase_ratios = PhaseRatios(JustPIC.CPU, 1, ni)
    @parallel (@idx ni) _fill_phase!(phase_ratios.center)
    @parallel (@idx ni .+ 1) _fill_phase!(phase_ratios.vertex)

    ϕ = RockRatio(CPUBackend, ni)
    foreach(f -> fill!(getfield(ϕ, f), 1.0), (:center, :vertex, :Vx, :Vy))

    # heterogeneous by orders of magnitude and unrelated to each other, so a vertex term
    # built from the cell viscosities cannot match `ηv`
    η = [10.0^(i + j) for i in 1:ni[1], j in 1:ni[2]]
    ηv = [3.0^(i + 2j) for i in 1:(ni[1] + 1), j in 1:(ni[2] + 1)]
    γ_eff = @zeros(ni...)
    Dx, λmaxVx = @zeros(ni[1] - 1, ni[2]), @zeros(ni[1] - 1, ni[2])
    Dy, λmaxVy = @zeros(ni[1], ni[2] - 1), @zeros(ni[1], ni[2] - 1)

    JustRelax2D.Gershgorin_Stokes2D_SchurComplement!(
        Dx, Dy, λmaxVx, λmaxVy, η, ηv, γ_eff, phase_ratios, ϕ, rheology, grid.di, 1.0
    )

    # unit rock fraction and no penalty, so the diagonal is the bare viscous stencil
    @test grid.di.center == grid.di.vertex
    _dx2, _dy2 = inv.(grid.di.center) .^ 2
    for j in axes(Dx, 2), i in axes(Dx, 1)
        @test Dx[i, j] ≈ (ηv[i + 1, j + 1] + ηv[i + 1, j]) * _dy2 +
            4 / 3 * (η[i + 1, j] + η[i, j]) * _dx2
    end
    for j in axes(Dy, 2), i in axes(Dy, 1)
        @test Dy[i, j] ≈ (ηv[i, j + 1] + ηv[i + 1, j + 1]) * _dx2 +
            4 / 3 * (η[i, j + 1] + η[i, j]) * _dy2
    end
    @test all(isfinite, λmaxVx)
    @test all(isfinite, λmaxVy)
    stretched = Geometry(Array, [0.0, 0.05, 0.2, 0.6, 1.0], [0.0, 0.1, 0.3, 0.7, 1.0]; distributed = false)
    JustRelax2D.Gershgorin_Stokes2D_SchurComplement!(
        Dx, Dy, λmaxVx, λmaxVy, η, ηv, γ_eff, phase_ratios, ϕ, rheology, stretched.di, 1.0
    )
    i, j = 2, 2
    dc, dv, dvel = stretched.di.center, stretched.di.vertex, stretched.di.velocity
    @test Dx[i, j] ≈ ηv[i + 1, j + 1] / (dv[2][j] * dvel[1][2][j + 1]) +
        ηv[i + 1, j] / (dv[2][j] * dvel[1][2][j]) +
        4 / 3 * (η[i + 1, j] / dv[1][i + 1] + η[i, j] / dv[1][i]) / dc[1][i]
    @test Dy[i, j] ≈ ηv[i + 1, j + 1] / (dv[1][i] * dvel[2][1][i + 1]) +
        ηv[i, j + 1] / (dv[1][i] * dvel[2][1][i]) +
        4 / 3 * (η[i, j + 1] / dv[2][j + 1] + η[i, j] / dv[2][j]) / dc[2][j]
end

@testset "Variational DYREL stress mask keeps vertices independent of cells" begin
    # A masked cell must not clear the plastic strain rate of a valid vertex that
    # shares its index.
    ni = (4, 4)
    el = ConstantElasticity(; G = 1.0, Kb = 5.0)
    rheology = (
        SetMaterialParams(;
            Phase = 1,
            Density = ConstantDensity(; ρ = 1.0),
            CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0), el, DruckerPrager_regularised(; C = 0.1, ϕ = 30, η_vp = 0.1))),
            Elasticity = el,
        ),
    )
    phase_ratios = PhaseRatios(JustPIC.CPU, 1, ni)
    @parallel (@idx ni) _fill_phase!(phase_ratios.center)
    @parallel (@idx ni .+ 1) _fill_phase!(phase_ratios.vertex)

    εxy_pl = map((false, true)) do masked
        ϕ = RockRatio(CPUBackend, ni)
        foreach(f -> fill!(getfield(ϕ, f), 1.0), (:center, :vertex, :Vx, :Vy))
        masked && (ϕ.center[2, 2] = 0.0)
        @test JustRelax2D.isvalid_v(ϕ, 2, 2)
        stokes = StokesArrays(CPUBackend, ni)
        stokes.viscosity.η .= 1.0
        stokes.ε.xy .= 1.0
        JustRelax2D.compute_stress_DYREL!(stokes, rheology, phase_ratios, ϕ, 1.0, 1.0)
        masked && @test stokes.τ.xy_c[2, 2] == 0.0
        stokes.ε_pl.xy[2, 2]
    end
    @test εxy_pl[1] > 0
    @test εxy_pl[2] == εxy_pl[1]
end

@testset "Variational DYREL cut-cell convergence rate" begin
    # From a cold start the cut cell must not be the slow mode: a thin sliver of rock
    # has to reach the same pressure in the same order of iterations as a nearly full
    # one.
    iters = map((0.95, 0.5, 0.05)) do frac
        stokes, ϕ, exact, result = hydrostatic_column(TEST_IGG, frac; start_at_rest = false)
        @test result.converged
        @test stokes.P ≈ exact atol = 1.0e-8
        result.iter
    end
    @test maximum(iters) < 2 * minimum(iters)
end

@testset "Variational DYREL plasticity" begin
    stokes, result, _ = full_volume_dyrel(TEST_IGG; variational = true, plastic = true)

    @test all(isfinite, stokes.V.Vx)
    @test all(isfinite, stokes.V.Vy)
    @test all(isfinite, stokes.P)
    @test all(isfinite, stokes.λ)
    @test minimum(stokes.λ) ≥ 0.0
    @test isfinite(result.err)
end

@testset "DYREL Anderson PH acceleration (variational = $variational)" for variational in (true, false)
    run(m) = full_volume_dyrel(TEST_IGG; variational, plastic = true, friction = 30.0, anderson_PH = m)
    plain, = run(0)
    accelerated, = run(3)

    # Anderson changes the path, not the fixed point. P is near zero here, so it is compared
    # against the O(1) stress scale.
    @test accelerated.P ≈ plain.P atol = 1.0e-5
    @test accelerated.V.Vx ≈ plain.V.Vx rtol = 1.0e-4
    @test accelerated.V.Vy ≈ plain.V.Vy rtol = 1.0e-4
    @test_throws ArgumentError run(-1)
end

@testset "DYREL fluid pressure (variational = $variational)" for variational in (true, false)
    ni = (8, 8)
    run(Pf) = full_volume_dyrel(TEST_IGG; variational, plastic = true, friction = 30.0, Pf)[1]
    dry = run(nothing)
    zero_Pf = run(@zeros(ni...))
    wet = run(@fill(0.5, ni...))

    @test zero_Pf.P == dry.P
    @test zero_Pf.λ == dry.λ
    # Pf lowers the effective pressure, so the frictional cone yields more.
    @test all(isfinite, wet.P)
    @test maximum(wet.λ) > maximum(dry.λ)
    @test maximum(wet.τ.II) < maximum(dry.τ.II)
    @test_throws "fluid pressure `Pf` must be a cell-centered field" run(@zeros(ni .+ 1...))
end

@testset "Variational DYREL thermal and melt dispatch" begin
    ni = (2, 2)
    phase_ratios = PhaseRatios(JustPIC.CPU, 1, ni)
    @parallel (@idx ni) _fill_phase!(phase_ratios.center)
    rheology = (
        SetMaterialParams(;
            Phase = 1,
            Density = PT_Density(; ρ0 = 1.0, α = 3.0e-5, β = 0.0, T0 = 0.0),
            CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0),)),
        ),
    )
    ΔT = fill(2.0, ni .+ 2)
    melt_fraction = fill(0.1, ni)
    RP_thermal = JustRelax2D._RP_cell(
        0.0, 0.0, 0.5, 0.0, Inf, 1.0, rheology, phase_ratios.center, 0, ΔT, nothing, 1, 1
    )
    RP_melt = JustRelax2D._RP_cell(
        0.0, 0.0, 0.5, 0.0, Inf, 1.0, rheology, phase_ratios.center, 0, ΔT, melt_fraction, 1, 1
    )

    @test RP_thermal ≈ -0.5 + 6.0e-5
    @test RP_melt ≈ RP_thermal
    @test isfinite(RP_melt)
end

@testset "Variational DYREL air-phase buoyancy" begin
    ni = (2, 2)
    phase_ratios = PhaseRatios(JustPIC.CPU, 2, ni)
    @parallel (@idx ni) _fill_air_rock!(phase_ratios.center)
    rheology = (
        SetMaterialParams(; Phase = 1, Density = ConstantDensity(; ρ = 1.0), Gravity = ConstantGravity(; g = 1.0)),
        SetMaterialParams(; Phase = 2, Density = ConstantDensity(; ρ = 3.0), Gravity = ConstantGravity(; g = 1.0)),
    )
    ρg = zeros(ni)
    args = (; T = zeros(ni .+ 2), P = zeros(ni))

    JustRelax2D.compute_ρg!(ρg, phase_ratios, rheology, args; air_phase = 1)
    @test all(==(3.0), ρg)
end

# Section paths each DYREL solver records; the manual page lists the same tree.
function dyrel_timer_paths(variational)
    root = variational ? "solve_VariationalDYREL!" : "solve_DYREL!"
    ph = [
        "material update", "strain rate and pressure residual", "stress", "halo exchange", "PH residual",
        "convergence check", "DR iteration", "pressure update", variational ? "pseudo-time-step update" : "boundary conditions",
    ]
    dr = [
        "strain rate and pressure residual", "stress", "halo exchange", "boundary conditions",
        "pseudo-time-step update", "momentum residual and velocity update", "convergence check",
    ]
    return Set(
        [
            root; root .* "/" .* ["material update", "pseudo-time-step update", "PH iteration"];
            root .* "/PH iteration/" .* ph; root .* "/PH iteration/DR iteration/" .* dr
        ]
    )
end

@testset "DYREL solver timer (variational = $variational)" for variational in (false, true)
    fields(stokes) = Array.((stokes.V.Vx, stokes.V.Vy, stokes.P, stokes.τ.xx, stokes.τ.xy, stokes.viscosity.η))
    ref, ref_result, _ = full_volume_dyrel(TEST_IGG; variational, plastic = true)
    stokes, _, _ = full_volume_dyrel(TEST_IGG; variational, plastic = true, solver_kwargs = (; timer = nothing))
    @test fields(stokes) == fields(ref)

    timer = SolverTimer(TimerOutput())
    stokes, result, _ = full_volume_dyrel(TEST_IGG; variational, plastic = true, solver_kwargs = (; timer))
    @test fields(stokes) == fields(ref)
    @test length(timer.calls) == 1
    @test timer.calls[1].converged == result.converged == ref_result.converged
    @test timer.calls[1].iter == result.iter
    @test Set(r.path for r in TimerOutputs.Tables.rows(timer.sections)) == dyrel_timer_paths(variational)

    timer = SolverTimer()
    @test_throws InexactError full_volume_dyrel(TEST_IGG; variational, solver_kwargs = (; timer, iterMax_PH = NaN))
    @test_throws "open section" full_volume_dyrel(TEST_IGG; variational, solver_kwargs = (; timer))
end

@testset "Pseudo-transient Stokes solver timer" begin
    ni, li = (8, 8), (1.0, 1.0)
    grid = Geometry(ni, li)
    el = ConstantElasticity(; G = 1.0, Kb = Inf)
    rheology = (
        SetMaterialParams(;
            Phase = 1, Density = ConstantDensity(; ρ = 1.0), Gravity = ConstantGravity(; g = 1.0),
            CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0), el)), Elasticity = el,
        ),
    )
    phase_ratios = PhaseRatios(JustPIC.CPU, 1, ni)
    @parallel (@idx ni) _fill_phase!(phase_ratios.center)
    @parallel (@idx ni .+ 1) _fill_phase!(phase_ratios.vertex)
    pt_stokes = PTStokesCoeffs(li, li ./ ni; ϵ_abs = 1.0e-10, ϵ_rel = 1.0e-10, Re = 3π, r = 0.7, CFL = 0.9 / √2.1)
    flow_bcs = VelocityBoundaryConditions(; free_slip = (left = true, right = true, top = true, bot = true))
    function run(solver_kwargs; phases = true)
        stokes = StokesArrays(CPUBackend, ni)
        ρg = @zeros(ni...), @zeros(ni...)
        args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt = 1.0)
        kwargs = (; iterMax = 1_000, nout = 500, verbose = false, solver_kwargs...)
        if phases
            solve!(stokes, pt_stokes, grid, flow_bcs, ρg, phase_ratios, rheology, args, 1.0, TEST_IGG; kwargs)
        else
            solve!(stokes, pt_stokes, grid, flow_bcs, ρg, rheology[1], args, 1.0, TEST_IGG; kwargs)
        end
        return Array.((stokes.V.Vx, stokes.V.Vy, stokes.P, stokes.τ.xx, stokes.τ.xy))
    end
    ref = run((;))
    @test run((; timer = nothing)) == ref
    timer = SolverTimer(TimerOutput())
    @test run((; timer)) == ref
    @test length(timer.calls) == 1
    pt = [
        "pseudo-time-step update", "pressure update", "material update", "strain rate", "stress",
        "halo exchange", "boundary conditions", "velocity update", "convergence check",
    ]
    paths = Set([["solve!", "solve!/material update", "solve!/PT iteration"]; "solve!/PT iteration/" .* pt])
    @test Set(r.path for r in TimerOutputs.Tables.rows(timer.sections)) == paths
    @test_throws "2D `solve!` method without phase ratios does not support timing" run((; timer = SolverTimer()); phases = false)
    ϕ = RockRatio(CPUBackend, ni)
    update_rock_ratio!(ϕ, phase_ratios, 0)
    stokes = StokesArrays(CPUBackend, ni)
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt = 1.0)
    @test_throws "`solve_VariationalStokes!` does not support timing" solve_VariationalStokes!(
        stokes, pt_stokes, grid, flow_bcs, (@zeros(ni...), @zeros(ni...)), phase_ratios, ϕ, rheology, args, 1.0, TEST_IGG;
        timer = SolverTimer(),
    )
end

@testset "Variational DYREL full-volume equivalence" begin
    stokes, _, _ = full_volume_dyrel(TEST_IGG; variational = false)
    stokes_variational, _, _ = full_volume_dyrel(TEST_IGG; variational = true)

    @test stokes_variational.V.Vx ≈ stokes.V.Vx rtol = 1.0e-5
    @test stokes_variational.V.Vy ≈ stokes.V.Vy rtol = 1.0e-5
    @test maximum(abs, stokes.P) < 1.0e-5
    @test maximum(abs, stokes_variational.P) < 1.0e-5
    @test all(isfinite, stokes_variational.P)
    @test all(isfinite, stokes_variational.V.Vx)
    @test all(isfinite, stokes_variational.V.Vy)

    finalize_global_grid(; finalize_MPI = true)
end
