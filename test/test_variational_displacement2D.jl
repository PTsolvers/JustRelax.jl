using JustRelax, JustRelax.JustRelax2D
using GeoParams, ParallelStencil, Test
import JustPIC

@init_parallel_stencil(Threads, Float64, 2)

const JR = JustRelax.JustRelax2D
const igg = IGG(init_global_grid(16, 16, 1; init_MPI = !JustRelax.MPI.Initialized())...)
const free_slip = (left = true, right = true, top = true, bot = true)
const velocity_bcs = VelocityBoundaryConditions(; free_slip)
const displacement_bcs = DisplacementBoundaryConditions(; free_slip)
const dt = 0.1

function material(Phase, ρ, Kb)
    el = ConstantElasticity(; G = 1.0, Kb)
    return SetMaterialParams(;
        Phase, Density = PT_Density(; ρ0 = ρ, α = 0.1, β = 0.0, T0 = 0.0), Gravity = ConstantGravity(; g = 1.0),
        CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0), el)), Elasticity = el,
    )
end

# Rock fills the box up to `surface`, measured in cells; phase 2 is air, with a bulk modulus
# that would dominate any average it enters.
function model(; surface = Inf, ρ = 1.0)
    ni = 16, 16
    li = 1.0, 1.0
    grid = Geometry(ni, li)
    phase_ratios = PhaseRatios(JustPIC.CPU, 2, ni)
    for (A, shift) in (
            (phase_ratios.center, 1.0), (phase_ratios.Vx, 1.0),
            (phase_ratios.vertex, 1.5), (phase_ratios.Vy, 1.5),
        )
        for I in CartesianIndices(size(A))
            rock = clamp(surface - (I[2] - shift), 0.0, 1.0)
            JR.@index A[1, Tuple(I)...] = rock
            JR.@index A[2, Tuple(I)...] = 1 - rock
        end
    end
    ϕ = RockRatio(CPUBackend, ni)
    update_rock_ratio!(ϕ, phase_ratios, 2)
    stokes = StokesArrays(CPUBackend, ni)
    pt_stokes = PTStokesCoeffs(li, li ./ ni; ϵ_abs = 1.0e-9, ϵ_rel = 1.0e-9, CFL = 0.9 / √2.1)
    ρg = @zeros(ni...), @zeros(ni...)
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt)
    return (; grid, phase_ratios, ϕ, stokes, pt_stokes, ρg, args, rheology = (material(1, ρ, 10.0), material(2, 0.0, 1.0e6)))
end

function solve(solver, m, bcs; args = m.args, kwargs...)
    return redirect_stdout(devnull) do
        solver(
            m.stokes, m.pt_stokes, m.grid, bcs, m.ρg, m.phase_ratios, m.ϕ, m.rheology, args, dt, igg;
            air_phase = 2, iterMax = 60.0e3, nout = 100, verbose = false, kwargs...,
        )
    end
end

# Pure shear whose interior `Vx` varies with depth, so that the ghosts have to move.
function pure_shear!(m)
    (; V, U) = m.stokes
    V.Vx .= [(i - 1) / 16 * (1 + 0.3 * sin(j)) for i in axes(V.Vx, 1), j in axes(V.Vx, 2)]
    V.Vy .= [-(j - 1) / 16 for i in axes(V.Vy, 1), j in axes(V.Vy, 2)]
    flow_bcs!(m.stokes, velocity_bcs)
    velocity2displacement!(m.stokes, dt)
    return m
end

same(a, b; atol = 1.0e-7) = maximum(abs, a .- b) < atol

@testset "Variational Stokes 2D, displacement form" begin
    @testset "flow_bcs! keeps V = U / dt" begin
        for bcs in (
                displacement_bcs,
                DisplacementBoundaryConditions(; no_slip = free_slip, free_slip = map(!, free_slip)),
            )
            stokes = StokesArrays(CPUBackend, (4, 5))
            stokes.V.Vx .= rand.()
            stokes.V.Vy .= rand.()
            velocity2displacement!(stokes, dt)
            flow_bcs!(stokes, bcs)
            @test stokes.V.Vx ≈ stokes.U.Ux ./ dt
            @test stokes.V.Vy ≈ stokes.U.Uy ./ dt
        end
    end

    @testset "boundary conditions are exact before convergence" begin
        m = pure_shear!(model(; ρ = 0.0))
        solve(solve_VariationalStokes_displacement!, m, displacement_bcs; iterMax = 150)
        (; V, U) = m.stokes
        @test V.Vx[:, 1] == V.Vx[:, 2]
        @test V.Vy[end, :] == V.Vy[end - 1, :]
        @test V.Vx ≈ U.Ux ./ dt
        @test V.Vy ≈ U.Uy ./ dt
    end

    @testset "same solution as the velocity form" begin
        # a uniform source and a thermal strain, so that every continuity term takes part
        function run(solver, bcs; surface, ρ, thermal)
            m = pure_shear!(model(; surface, ρ))
            m.stokes.Q .= 1.0e-3 .* (1:16) ./ 16
            m.stokes.Q .*= isinf(surface)
            ΔT = [1.0e-3 * i * j for i in 1:18, j in 1:18]
            solve(solver, m, bcs; args = thermal ? (; m.args..., ΔT, melt_fraction = @zeros(16, 16)) : m.args)
            return m.stokes
        end
        for (surface, ρ, thermal) in ((Inf, 0.0, false), (Inf, 0.0, true), (11.25, 1.0, false), (11.75, 1.0, false))
            reference = run(solve_VariationalStokes!, velocity_bcs; surface, ρ, thermal)
            for solver in (solve_VariationalStokes_displacement!, solve_VariationalStokes!)
                stokes = run(solver, displacement_bcs; surface, ρ, thermal)
                @test same(stokes.V.Vx, reference.V.Vx)
                @test same(stokes.V.Vy, reference.V.Vy)
                @test same(stokes.P, reference.P)
                @test same(stokes.τ.xx, reference.τ.xx)
            end
        end
    end

    @testset "velocity conditions are rejected" begin
        @test_throws "requires `DisplacementBoundaryConditions`" solve(
            solve_VariationalStokes_displacement!, model(), velocity_bcs
        )
    end
end
