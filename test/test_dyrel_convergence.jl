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

# Elasto-viscoplastic shear band (Kb = 5, regularized Drucker-Prager, weak inclusion, pure shear),
# or with `at_rest` an incompressible box of uniform density under gravity with zero boundary
# velocities, whose solution is hydrostatic and has no velocity scale. Time is measured in units of the base time
# divided by `f`: η → f·η, dt → f·dt, ε → ε/f, V → V/f; stresses keep their units.
function rheology(f; at_rest)
    visc = LinearViscous(; η = f)
    Kb = at_rest ? Inf : 5.0
    el_bg = ConstantElasticity(; G = 1.0, Kb)
    el_inc = ConstantElasticity(; G = 0.5, Kb)
    pl = DruckerPrager_regularised(; C = 1.6 / cosd(30), ϕ = 30, η_vp = 1.0e-2 * f, Ψ = 0)
    law(el) = at_rest ? CompositeRheology((visc, el)) : CompositeRheology((visc, el, pl))
    return ntuple(Val(2)) do i
        el = (el_bg, el_inc)[i]
        SetMaterialParams(;
            Phase = i, Density = ConstantDensity(; ρ = at_rest ? 1.0 : 0.0),
            Gravity = ConstantGravity(; g = at_rest ? 1.0 : 0.0),
            CompositeRheology = law(el), Elasticity = el,
        )
    end
end

# Runs the time steps `steps`, each `(dt, εbg, f)` in base units, and returns the iteration count,
# convergence flag and residual of every step, and the last pressure increment per unit base time. With
# `pseudo_transient`, the steps use the pseudo-transient solver in place of DYREL. With `dirty`,
# the `DYREL` object carries momentum and damping as if an earlier call had used it. `options` are
# passed on to the solver.
function run_steps(igg, steps; ϵ = 1.0e-6, at_rest = false, nx = 32, pseudo_transient = false, dirty = false, options = (;))
    ni = (nx, nx)
    grid = Geometry(ni, (1.0, 1.0); origin = (0.0, 0.0))
    (; xci, xvi) = grid
    phase_ratios = PhaseRatios(backend_JP, 2, ni)
    init_phases!(phase_ratios, xci, xvi, GGU.Circle((0.5, 0.5), 0.1))
    stokes = StokesArrays(backend, ni)
    ρg = @zeros(ni...), @zeros(ni...)
    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = true, right = true, top = true, bot = true),
        no_slip = (left = false, right = false, top = false, bot = false),
    )
    dt1, ε1, f1 = first(steps)
    if !at_rest
        stokes.V.Vx .= PTArray(backend)([x * ε1 / f1 for x in xvi[1], _ in 1:(nx + 2)])
        stokes.V.Vy .= PTArray(backend)([-y * ε1 / f1 for _ in 1:(nx + 2), y in xvi[2]])
        @views stokes.V.Vx[2:(end - 1), 2:(end - 1)] .= 0.0
        @views stokes.V.Vy[2:(end - 1), 2:(end - 1)] .= 0.0
    end
    flow_bcs!(stokes, flow_bcs)
    update_halo!(@velocity(stokes)...)

    f_now, ε_now = f1, ε1 / f1
    rheo = rheology(f_now; at_rest)
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt = dt1 * f1)
    compute_viscosity!(stokes, phase_ratios, args, rheo, (-Inf, Inf))
    pt_stokes = PTStokesCoeffs((1.0, 1.0), (1.0, 1.0) ./ ni; ϵ_rel = ϵ, CFL = 0.75 / √2.1)
    dyrel = DYREL(backend, stokes, rheo, phase_ratios, grid.di, dt1 * f1; ϵ)
    dirty && foreach(A -> fill!(A, 1.0), (dyrel.dVxdτ, dyrel.dVydτ, dyrel.dVx, dyrel.dVy, dyrel.cVx, dyrel.cVy, dyrel.Rx0, dyrel.Ry0))
    iters, converged, errs, ΔP_dt = Int[], Bool[], Float64[], nothing
    for (dt, εbg, f) in steps
        if f != f_now
            # change of units at a step: stresses keep their values, velocities scale below
            f_now = f
            rheo = rheology(f; at_rest)
            dyrel = DYREL(backend, stokes, rheo, phase_ratios, grid.di, dt * f; ϵ)
        end
        # warm start: the velocity scales with the loading rate in the current units
        at_rest || foreach(V -> V .*= (εbg / f) / ε_now, (stokes.V.Vx, stokes.V.Vy))
        ε_now = εbg / f
        args = (; args..., dt = dt * f)
        P0 = Array(stokes.P)
        out = if pseudo_transient
            solve!(
                stokes, pt_stokes, grid, flow_bcs, ρg, phase_ratios, rheo, args, dt * f, igg;
                kwargs = (; verbose = false, iterMax = 50.0e3, nout = 100, viscosity_cutoff = (-Inf, Inf), options...),
            )
        else
            solve_DYREL!(
                stokes, ρg, dyrel, flow_bcs, phase_ratios, rheo, args, grid, dt * f, igg;
                kwargs = (;
                    verbose_PH = false, verbose_DR = false, iterMax = 50.0e3, nout = 50, rel_drop = 0.5,
                    linear_viscosity = true, viscosity_cutoff = (-Inf, Inf), options...,
                )
            )
        end
        push!(iters, out.iter)
        push!(converged, out.converged)
        push!(errs, pseudo_transient ? NaN : out.err)
        ΔP_dt = (Array(stokes.P) .- P0) ./ dt
    end
    return (; iters, converged, errs, ΔP_dt, P = Array(stokes.P), Vx = Array(stokes.V.Vx) .* f_now)
end

relerr(A, B) = maximum(abs, A .- B) / maximum(abs, B)

# Isoviscous square block, 100 km wide and 100 kg/m³ denser than the matrix, sinking in a
# 500 km free-slip box, in SI units. The initial pressure ρg·|y| is set cell by cell, so it
# jumps at the block edges and the pressure has to be corrected by the outer iterations.
# Returns the maximum velocity and the maximum divergence times the box length over it.
function sinking_block(igg, nx; ϵ)
    ni = (nx, nx)
    ly = 500.0e3
    grid = Geometry(ni, (ly, ly); origin = (-ly / 2, -ly))
    (; xci, xvi) = grid
    phase_ratios = PhaseRatios(backend_JP, 2, ni)
    init_phases!(phase_ratios, xci, xvi, GGU.Rectangle((0.0, -100.0e3), 100.0e3, 100.0e3))
    rheology = ntuple(Val(2)) do i
        SetMaterialParams(;
            Phase = i, Density = ConstantDensity(; ρ = 3.2e3 + 100 * (i - 1)), Gravity = ConstantGravity(; g = 9.81),
            CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0e21),)),
        )
    end
    stokes = StokesArrays(backend, ni)
    ρg = @zeros(ni...), @zeros(ni...)
    args = (; T = @ones(ni .+ 2...), P = stokes.P, dt = 1.0)
    compute_ρg!(ρg[2], phase_ratios, rheology, args)
    stokes.P .= ρg[2] .* abs.(PTArray(backend)([y for _ in 1:nx, y in xci[2]]))
    compute_viscosity!(stokes, phase_ratios, args, rheology, (-Inf, Inf))
    flow_bcs = VelocityBoundaryConditions(; free_slip = (left = true, right = true, top = true, bot = true))
    flow_bcs!(stokes, flow_bcs)
    update_halo!(@velocity(stokes)...)
    dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, 1.0; ϵ)
    out = solve_DYREL!(
        stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, 1.0, igg;
        kwargs = (;
            verbose_PH = false, verbose_DR = false, iterMax = 50.0e3, nout = 10, rel_drop = 1.0e-2,
            viscosity_relaxation = 1, viscosity_cutoff = (-Inf, Inf),
        )
    )
    Vmax = max(maximum(abs, Array(stokes.V.Vx)), maximum(abs, Array(stokes.V.Vy)))
    return (; out.converged, Vmax, div = maximum(abs, Array(stokes.∇V)) * ly / Vmax)
end

@testset "DYREL convergence test" begin
    igg = IGG(init_global_grid(32, 32, 1; init_MPI = !JustRelax.MPI.Initialized())...)
    steps = [(1 / 6, 1.0, 1.0) for _ in 1:3]

    @testset "same iterations and fields in units 1e6 apart" begin
        a = @suppress run_steps(igg, steps)
        b = @suppress run_steps(igg, [(dt, ε, 1.0e6) for (dt, ε, _) in steps])
        @test all(a.converged) && all(b.converged)
        @test a.iters == b.iters
        @test relerr(b.P, a.P) < 1.0e-10
        @test relerr(b.Vx, a.Vx) < 1.0e-10
    end

    @testset "pseudo-transient solver: same iterations and fields in units 1e6 apart" begin
        a = @suppress run_steps(igg, steps; pseudo_transient = true)
        b = @suppress run_steps(igg, [(dt, ε, 1.0e6) for (dt, ε, _) in steps]; pseudo_transient = true)
        @test all(a.converged) && all(b.converged)
        @test a.iters == b.iters
        @test relerr(b.P, a.P) < 1.0e-10
        @test relerr(b.Vx, a.Vx) < 1.0e-10
    end

    # The increment over the dropped step is about 1e-7 of the pressure, so the steps before it
    # are converged far below that; otherwise their residual error dominates ΔP.
    @testset "warm start after a drop of dt by 1e6" begin
        drop(D, f) = vcat(steps, [(1 / 6 / D, 1.0, f)])
        resolved = @suppress run_steps(igg, drop(1.0e2, 1.0); ϵ = 1.0e-10)
        for f in (1.0, 1.0e6)  # fixed units, and units rescaled to the new time step
            r = @suppress run_steps(igg, drop(1.0e6, f); ϵ = 1.0e-10)
            @test r.converged[end]
            @test r.iters[end] > 0
            @test relerr(r.ΔP_dt, resolved.ΔP_dt) < 1.0e-2
        end
    end

    @testset "reused solver state" begin
        a = @suppress run_steps(igg, steps[1:1])
        b = @suppress run_steps(igg, steps[1:1]; dirty = true)
        @test a.iters == b.iters
        @test b.P == a.P
        @test b.Vx == a.Vx
    end

    # A solve that stops at a limit reports the residual of the fields it returns. With
    # iterMax_PH = 0 the solve only measures the residual of the initial fields; one pass then
    # lowers it, which a residual taken at the start of that pass would not show.
    @testset "unconverged solve reports the final residual" begin
        r0 = @suppress run_steps(igg, steps[1:1]; options = (; iterMax_PH = 0))
        r1 = @suppress run_steps(igg, steps[1:1]; options = (; iterMax_PH = 1))
        @test r0.iters[1] == 0
        @test r1.iters[1] > 0
        @test !r1.converged[1]
        @test r1.errs[1] < 0.5 * r0.errs[1]
    end

    @testset "field at rest" begin
        r = @suppress run_steps(igg, steps[1:1]; at_rest = true)
        @test r.converged[1]
        # the buoyancy velocity scale ρ·g·L²/η is 1
        @test maximum(abs, r.Vx) < 1.0e-6
        # the floor of the inner tolerance ends each inner solve on a round-off residual
        @test r.iters[1] < 10.0e3
    end

    # velocities of order 1e-9 m/s: the continuity residual is tiny in absolute terms and
    # the stopping test must still enforce incompressibility
    @testset "isoviscous sinking block in SI units" begin
        r = @suppress sinking_block(igg, 32; ϵ = 1.0e-6)
        @test r.converged
        # maximum velocity of this setup solved with ϵ = 1e-9
        @test r.Vmax ≈ 8.7498062658e-10 rtol = 1.0e-3
        @test r.div < 1.0e-4
    end

    @testset "iteration limit" begin
        # one Powell-Hestenes pass, or one residual check, cannot meet the tolerance
        for (pseudo_transient, cap) in ((false, (; iterMax_PH = 1)), (true, (; iterMax = 100)))
            @test_throws "did not converge" @suppress run_steps(
                igg, steps[1:1]; pseudo_transient, options = (; cap..., allow_unconverged = false)
            )
            r = @test_logs (:warn, r"did not converge") match_mode = :any run_steps(
                igg, steps[1:1]; pseudo_transient, options = cap
            )
            @test !r.converged[1]
        end
    end

    finalize_global_grid(; finalize_MPI = false)
end
