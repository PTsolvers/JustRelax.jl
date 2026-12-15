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
using LinearAlgebra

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

const JR2K = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    Base.get_extension(JustRelax, :JustRelaxAMDGPUExt).JustRelax2D
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    Base.get_extension(JustRelax, :JustRelaxCUDAExt).JustRelax2D
else
    JustRelax.JustRelax2D
end

@parallel_indices (i, j) function _init_single_phase!(phases)
    @index phases[1, i, j] = 1.0
    return nothing
end

# Coefficients of an affine normal-momentum residual `residual(Vh, Vn, θdt)` (host arrays in,
# host residual out): the diagonal entry of each normal row and the absolute row sum over the
# horizontal velocities `Vh`.
function fssa_coefficients(residual, Vh, Vn, θdt)
    bump(A, I) = (B = copy(A); B[I] += 1; B)
    R = residual(Vh, Vn, θdt)
    a_n = [residual(Vh, bump(Vn, I + oneunit(I)), θdt)[I] - R[I] for I in CartesianIndices(R)]
    a_h = sum(eachindex(Vh)) do d
        sum(I -> abs.(residual(Base.setindex(Vh, bump(Vh[d], I), d), Vn, θdt) - R), CartesianIndices(Vh[d]))
    end
    return a_n, a_h
end

@testset "DYREL kernels" begin

    # ------------------------------------------------------------------ #
    # Pure, analytic helpers (no grid / rheology needed)
    # ------------------------------------------------------------------ #
    @testset "pure helpers" begin
        # _compute_RP!(P, P0, ∇V, Q, ηb, dt) = -∇V - (P - P0)/ηb + Q/dt
        P, P0, ∇V, Q, ηb, dt = 3.0, 1.0, 0.5, 0.2, 4.0, 0.25
        expected = -∇V - (P - P0) / ηb + Q / dt
        @test JustRelax2D._compute_RP!(P, P0, ∇V, Q, ηb, dt) ≈ expected

        # thermal variant: _compute_RP!(P, P0, ∇V, Q, ΔT, α, ηb, dt)
        ΔT, α = 10.0, 3.0e-5
        expected_T = -∇V - (P - P0) / ηb + α * (ΔT / dt) + Q / dt
        @test JustRelax2D._compute_RP!(P, P0, ∇V, Q, ΔT, α, ηb, dt) ≈ expected_T

        # damped_update_V(dVdτ, R, α, β, dτ) = (dVdτ_new, dVdτ_new*β*dτ)
        dVdτ, R, a, b, dτ = 2.0, 0.5, 0.9, 0.8, 0.3
        dVdτ_new, ΔV = JustRelax2D.damped_update_V(dVdτ, R, a, b, dτ)
        @test dVdτ_new ≈ a * dVdτ + R
        @test ΔV ≈ (a * dVdτ + R) * b * dτ
    end

    # On an eigenmode λ of D⁻¹A the damped update is stable iff λ dτ² < 4, and
    # dτ = 2 CFL / √λmax meets that for every λ ≤ λmax when CFL < 1.
    @testset "damped update stability" begin
        λmax, CFL, c = 4.0, 0.99, 0.3
        dτV, βV, αV = ntuple(_ -> (@zeros(1, 1), @zeros(1, 1)), 3)
        cV = (@fill(c, 1, 1), @fill(c, 1, 1))
        λmaxV = (@fill(λmax, 1, 1), @fill(λmax, 1, 1))
        JR2K.update_dτV_α_β!(dτV, βV, αV, cV, λmaxV, CFL)
        dτ, β, α = only(Array(dτV[1])), only(Array(βV[1])), only(Array(αV[1]))
        function step(w, v, λ)
            w′, ΔV = JustRelax2D.damped_update_V(w, -λ * v, α, β, dτ)
            return [w′, v + ΔV]
        end
        ρ(λ) = maximum(abs, eigvals(hcat(step(1.0, 0.0, λ), step(0.0, 1.0, λ))))
        @test dτ ≈ 2CFL / √λmax
        @test all(ρ(λ) < 1 for λ in range(1.0e-3, λmax; length = 50))
        @test ρ(3.96 / dτ^2) < 1
        @test ρ(4.04 / dτ^2) > 1
    end

    # ------------------------------------------------------------------ #
    # Geometric divergence + deviatoric strain rate (2D), driven through
    # the public wrapper with an analytic pure-strain velocity field:
    #   Vx = a·x , Vy = b·y  ⇒  ∇V = a+b, εxx = a-(a+b)/3, εyy = b-(a+b)/3, εxy = 0
    # ------------------------------------------------------------------ #
    @testset "compute_∇V_strain_rate! 2D" begin
        nx, ny = 6, 5
        ni = nx, ny
        li = 1.0, 1.0
        grid = Geometry(ni, li; origin = (0.0, 0.0))
        (; xvi) = grid
        _di = grid._di

        stokes = StokesArrays(backend, ni)
        a, b = 2.0, -0.7
        stokes.V.Vx .= PTArray(backend)([a * x for x in xvi[1], _ in 1:(ny + 2)])
        stokes.V.Vy .= PTArray(backend)([b * y for _ in 1:(nx + 2), y in xvi[2]])

        JR2K.compute_∇V_strain_rate!(stokes, _di, ni, Val(2))

        div = a + b
        @test all(Array(stokes.∇V) .≈ div)
        @test all(Array(stokes.ε.xx) .≈ a - div / 3)
        @test all(Array(stokes.ε.yy) .≈ b - div / 3)
        @test all(abs.(Array(stokes.ε.xy)) .< 1.0e-12)
    end

    @testset "standard APT free-surface pseudo-time" begin
        nx, ny = 5, 4
        ni = nx, ny
        grid = Geometry(ni, (1.0, 1.0); origin = (0.0, 0.0))
        stokes = StokesArrays(backend, ni)
        stokes.V.Vy .= 1.0
        ρgx = @zeros(ni...)
        ρgy = PTArray(backend)([3.0 - y for _ in 1:nx, y in 1:ny])
        ητ = @ones(ni...) .* 2.0
        ηdτ = 0.5
        dt = 0.25
        i, j = 2, 2
        Vy_old = Array(stokes.V.Vy)[i + 1, j + 1]

        @parallel (@idx ni) JR2K.compute_V!(
            stokes.V.Vx, stokes.V.Vy, stokes.P,
            stokes.τ.xx, stokes.τ.yy, stokes.τ.xy,
            ηdτ, ρgx, ρgy, ητ,
            grid._di.center, grid._di.vertex, dt,
        )

        _dy = grid._di.center[2]
        ρgy_host = Array(ρgy)
        ρg_S, ρg_N = ρgy_host[i, j], ρgy_host[i, j + 1]
        c_fs = JustRelax2D.free_surface_diagonal(ρg_S, ρg_N, _dy, dt)
        residual = -JustRelax2D._av_ya(ρgy_host, i, j) - c_fs * Vy_old
        expected = Vy_old + residual * JustRelax2D.free_surface_pseudotime(ηdτ, 2.0, c_fs)
        @test Array(stokes.V.Vy)[i + 1, j + 1] ≈ expected
    end

    @testset "free-surface stabilization factor" begin
        msg = "θ must be 0 (off) or in [1/2, 1]"
        @test_throws msg JustRelax2D.check_free_surface(0.3)
        @test_throws msg JustRelax2D.check_free_surface(1.5)
        @test_throws msg JustRelax2D.check_free_surface(-1)
        @test isnothing(JustRelax2D.check_free_surface(0.5))
        @test isnothing(JustRelax2D.check_free_surface(true))
        @test isnothing(JustRelax2D.check_free_surface(false))
    end

    # The normal residual coefficient of the stabilization term is minus the diagonal increment,
    # vanishes where ρg increases upward, scales with θ, and the horizontal couplings sum to the
    # Gershgorin row-sum increment. A periodic x-direction gives the x-momentum one row per cell.
    @testset "free-surface stabilization operator ($(masked ? "variational" : "plain"), periodic x = $periodic)" for masked in (false, true), periodic in (false, true)
        xv, yv = [0.0, 0.1, 0.3, 0.45, 0.7, 1.0], [0.0, 0.2, 0.35, 0.6, 1.0]
        ni = nx, ny = length(xv) - 1, length(yv) - 1
        grid = Geometry(PTArray(backend), xv, yv)
        stokes = StokesArrays(backend, ni)
        nRx = periodic ? nx : nx - 1
        Rx = @zeros(nRx, ny)
        ρgx = @zeros(ni...)
        ρgy_h = [sin(1.3 * i + 0.7 * j) + 0.1 * j for i in 1:nx, j in 1:ny]
        ρgy = PTArray(backend)(ρgy_h)
        dirichlet = VelocityBoundaryConditions().dirichlet
        ϕ = RockRatio(backend, ni)
        foreach(f -> getfield(ϕ, f) .= 1.0, (:center, :vertex, :Vx, :Vy))
        ϕc_h = [0.6 + 0.4 * cos(i + 2j)^2 for i in 1:nx, j in 1:ny]
        masked && (ϕ.center .= PTArray(backend)(ϕc_h))
        ρgy_eff = masked ? ρgy_h .* ϕc_h : ρgy_h

        function residual((Vx,), Vy, θdt)
            stokes.V.Vx .= PTArray(backend)(Vx)
            stokes.V.Vy .= PTArray(backend)(Vy)
            V = stokes.V.Vx, stokes.V.Vy
            S = stokes.P, stokes.ΔPψ, stokes.τ.xx, stokes.τ.yy, stokes.τ.xy, ρgx, ρgy
            if masked
                @parallel (@idx ni) JR2K.compute_PH_residual_V!(
                    Rx, stokes.R.Ry, V..., S..., ϕ, grid._di.center, grid._di.vertex, θdt, dirichlet,
                )
            else
                @parallel (@idx ni) JR2K.compute_PH_residual_V!(
                    Rx, stokes.R.Ry, V..., S..., grid._di.center, grid._di.vertex, θdt, dirichlet,
                )
            end
            return Array(stokes.R.Ry)
        end

        dt = 0.7
        Vx, Vy = rand(size(stokes.V.Vx)...), rand(size(stokes.V.Vy)...)
        R0, R1 = residual((Vx,), Vy, 0.0), residual((Vx,), Vy, dt)
        @test residual((Vx,), Vy, dt / 2) - R0 ≈ (R1 - R0) / 2
        a_n, a_h = fssa_coefficients(residual, (Vx,), Vy, dt)

        # increments of the diagonal and of the absolute row sum
        if masked
            rheology = (
                SetMaterialParams(;
                    Phase = 1,
                    CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0),)),
                    Elasticity = ConstantElasticity(; G = Inf, Kb = Inf),
                ),
            )
            phases = PhaseRatios(backend_JP, 1, ni)
            @parallel (@idx ni) _init_single_phase!(phases.center)
            @parallel (@idx ni .+ 1) _init_single_phase!(phases.vertex)
            η, ηv, γ = @ones(ni...), @ones(ni .+ 1...), @ones(ni...)
            D = map(_ -> (@zeros(nRx, ny), @zeros(nx, ny - 1)), 1:2)
            λ = map(_ -> (@zeros(nRx, ny), @zeros(nx, ny - 1)), 1:2)
            for (Di, λi, g) in zip(D, λ, (nothing, ρgy))
                JR2K.Gershgorin_Stokes2D_SchurComplement!(Di..., λi..., η, ηv, γ, phases, ϕ, rheology, grid.di, 1.0, g, dt)
            end
            Dy0, Dy = Array(D[1][2]), Array(D[2][2])
            row0, row = Array(λ[1][2]) .* Dy0, Array(λ[2][2]) .* Dy
        else
            Dy0 = ones(nx, ny - 1)
            row0 = 3 .* Dy0
            Dy, λy = PTArray(backend)(Dy0), PTArray(backend)(row0 ./ Dy0)
            JustRelax2D.apply_free_surface_diagonal!(Dy, λy, ρgy, grid.di.center, dt, (periodic, false))
            Dy, row = Array(Dy), Array(λy) .* Array(Dy)
        end
        c_fs = Dy - Dy0
        @test a_n ≈ -c_fs
        @test row - row0 ≈ c_fs + a_h
        @test all(>(0), a_h)
        unstable = diff(ρgy_eff; dims = 2) .> 0
        @test any(unstable) && !all(unstable)
        @test all(iszero, a_n[unstable]) && all(iszero, c_fs[unstable])
        @test all(>(0), c_fs[.!unstable])
    end

    # Under a free surface the stabilization rows of a column carry the whole density jump, whether
    # or not the face above the surface cell is a degree of freedom.
    @testset "free-surface stabilization in cut cells" begin
        nx, ny = 6, 8
        ni = nx, ny
        grid = Geometry(ni, (1.0, 1.0); origin = (0.0, 0.0))
        dy = grid.di.center[2][1]
        stokes = StokesArrays(backend, ni)
        Rx, ρgx, ρgy = @zeros(nx - 1, ny), @zeros(ni...), @ones(ni...)
        dirichlet = VelocityBoundaryConditions().dirichlet
        j0 = 5 # surface cell
        fill_fraction = [0.1, 0.3, 0.49, 0.51, 0.7, 0.9]
        ϕ = RockRatio(backend, ni)
        foreach(f -> getfield(ϕ, f) .= 1.0, (:vertex, :Vx))
        ϕ.center .= PTArray(backend)([j < j0 ? 1.0 : j == j0 ? fill_fraction[i] : 0.0 for i in 1:nx, j in 1:ny])
        # face `j` lies below cell `j`; its control volume is half of each neighboring cell
        ϕ.Vy .= PTArray(backend)(
            [j ≤ j0 ? (j < j0 ? 1.0 : min(1.0, 0.5 + fill_fraction[i])) : j == j0 + 1 ? max(0.0, fill_fraction[i] - 0.5) : 0.0 for i in 1:nx, j in 1:(ny + 1)]
        )
        stokes.V.Vy .= 1.0
        function residual(θdt)
            @parallel (@idx ni) JR2K.compute_PH_residual_V!(
                Rx, stokes.R.Ry, stokes.V.Vx, stokes.V.Vy, stokes.P, stokes.ΔPψ, stokes.τ.xx, stokes.τ.yy, stokes.τ.xy,
                ρgx, ρgy, ϕ, grid._di.center, grid._di.vertex, θdt, dirichlet,
            )
            return Array(stokes.R.Ry)
        end
        dt = 0.7
        term = residual(dt) - residual(0.0)
        @test sum(term; dims = 2) .* dy ≈ fill(-dt, nx, 1)
        @test term[1:3, j0 - 1] ≈ fill(-dt / dy, 3)
        @test all(iszero, term[1:3, j0])
        @test term[4:6, j0] ≈ -dt .* fill_fraction[4:6] ./ dy
    end

    @testset "Gershgorin bound on a stretched grid" begin
        xv = [0.0, 0.05, 0.2, 0.6, 1.0]
        yv = [0.0, 0.1, 0.3, 0.7, 1.0]
        ni = (length(xv) - 1, length(yv) - 1)
        grid = Geometry(PTArray(backend), xv, yv)
        phases = PhaseRatios(backend_JP, 1, ni)
        @parallel (@idx ni) _init_single_phase!(phases.center)
        @parallel (@idx ni .+ 1) _init_single_phase!(phases.vertex)
        η = @ones(ni...)
        ηv = @ones(ni .+ 1...)
        γ = @ones(ni...)
        Dx, λx = @zeros(ni[1] - 1, ni[2]), @zeros(ni[1] - 1, ni[2])
        Dy, λy = @zeros(ni[1], ni[2] - 1), @zeros(ni[1], ni[2] - 1)
        rheology = (
            SetMaterialParams(;
                Phase = 1,
                CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0),)),
                Elasticity = ConstantElasticity(; G = Inf, Kb = Inf),
            ),
        )
        JR2K.Gershgorin_Stokes2D_SchurComplement!(
            Dx, Dy, λx, λy, η, ηv, γ, phases, rheology, grid.di, 1.0,
        )

        i, j = 2, 2
        dc, dv = Array.(grid.di.center), Array.(grid.di.vertex)
        dvel = map(v -> Array.(v), grid.di.velocity)
        expected_Dx = (inv(dvel[1][2][j]) + inv(dvel[1][2][j + 1])) / dv[2][j] +
            (1 + 4 / 3) * (inv(dv[1][i]) + inv(dv[1][i + 1])) / dc[1][i]
        expected_Dy = (inv(dvel[2][1][i]) + inv(dvel[2][1][i + 1])) / dv[1][i] +
            (1 + 4 / 3) * (inv(dv[2][j]) + inv(dv[2][j + 1])) / dc[2][j]
        @test Array(Dx)[i, j] ≈ expected_Dx
        @test Array(Dy)[i, j] ≈ expected_Dy
        @test Array(λx)[i, j] ≈ 2 + 16 / (3 * dc[1][i] * dv[2][j] * expected_Dx)
        @test Array(λy)[i, j] ≈ 2 + 16 / (3 * dv[1][i] * dc[2][j] * expected_Dy)
    end

    # ------------------------------------------------------------------ #
    # Fused DYREL kernels (2D). A tiny single-phase, viscoelastic setup
    # drives the fused strain-rate+RP, stress+τII-viscosity (nonlinear
    # `linear_viscosity = false` branch), and the residual kernels.
    # ------------------------------------------------------------------ #
    @testset "fused kernels 2D" begin
        nx, ny = 6, 5
        ni = nx, ny
        li = 1.0, 1.0
        grid = Geometry(ni, li; origin = (0.0, 0.0))
        (; xvi) = grid
        di = grid.di
        _di = grid._di
        dt = 1.0

        el = ConstantElasticity(; G = 1.0, Kb = 5.0)
        rheology = (
            SetMaterialParams(;
                Phase = 1,
                Density = ConstantDensity(; ρ = 1.0),
                Gravity = ConstantGravity(; g = 1.0),
                CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0), el)),
                Elasticity = el,
            ),
        )

        phase_ratios = PhaseRatios(backend_JP, length(rheology), ni)
        @parallel (@idx ni) _init_single_phase!(phase_ratios.center)
        @parallel (@idx ni .+ 1) _init_single_phase!(phase_ratios.vertex)

        stokes = StokesArrays(backend, ni)
        args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt = dt)
        compute_viscosity!(stokes, phase_ratios, args, rheology, (-Inf, Inf))

        # analytic pure-strain velocity field ⇒ known divergence a+b
        a, b = 1.3, -0.4
        stokes.V.Vx .= PTArray(backend)([a * x for x in xvi[1], _ in 1:(ny + 2)])
        stokes.V.Vy .= PTArray(backend)([b * y for _ in 1:(nx + 2), y in xvi[2]])

        dyrel = DYREL(backend, stokes, rheology, phase_ratios, di, dt; ϵ = 1.0e-6)

        # --- fused divergence + strain rate + pressure residual ---
        # P0 = P and Q = 0 ⇒ RP = -∇V = -(a+b), independent of ηb
        stokes.P0 .= stokes.P
        stokes.Q .= 0.0
        JR2K.compute_∇V_strain_rate_RP!(stokes, dyrel, rheology, phase_ratios, _di, ni, dt; args...)
        @test all(Array(stokes.R.RP) .≈ -(a + b))
        @test all(Array(stokes.ε.xx) .≈ a - (a + b) / 3)

        # --- fused stress + τII viscosity refresh (nonlinear branch) ---
        θc = copy(dyrel.P_num)
        η_before = copy(stokes.viscosity.η)
        JR2K.compute_stress_viscosity_DYREL!(
            stokes, θc, dyrel.γ_eff, rheology, phase_ratios,
            1.0, dt, 1.0, args, (-Inf, Inf), false,
        )
        @test all(isfinite, Array(stokes.viscosity.η))
        @test all(>(0), Array(stokes.viscosity.η))
        @test all(isfinite, Array(stokes.viscosity.ηv))
        # θc assembles the small pressure correction γ_eff·RP + ΔPψ
        @test Array(θc) ≈ Array(dyrel.γ_eff) .* Array(stokes.R.RP) .+ Array(stokes.ΔPψ)

        # --- Powell-Hestenes velocity residual (no D division: safe) ---
        ρg = @zeros(ni...), @zeros(ni...)
        @parallel (@idx ni) JR2K.compute_PH_residual_V!(
            stokes.R.Rx, stokes.R.Ry, stokes.P, stokes.ΔPψ,
            stokes.τ.xx, stokes.τ.yy, stokes.τ.xy, ρg...,
            _di.center, _di.vertex,
        )
        @test all(isfinite, Array(stokes.R.Rx))
        @test all(isfinite, Array(stokes.R.Ry))

        @parallel (@idx ni) JR2K.compute_PH_residual_V!(
            stokes.R.Rx, stokes.R.Ry, stokes.V.Vx, stokes.V.Vy,
            stokes.P, stokes.ΔPψ,
            stokes.τ.xx, stokes.τ.yy, stokes.τ.xy, ρg...,
            _di.center, _di.vertex, 0.0, VelocityBoundaryConditions().dirichlet,
        )
        @test all(isfinite, Array(stokes.R.Rx))
        @test all(isfinite, Array(stokes.R.Ry))

        # --- fused DR residual + damped velocity update ---
        # D = 1, β = 0 ⇒ ΔV = 0 (velocity unchanged), residuals finite
        dyrel.Dx .= 1.0; dyrel.Dy .= 1.0
        dyrel.βVx .= 0.0; dyrel.βVy .= 0.0
        dyrel.αVx .= 0.0; dyrel.αVy .= 0.0
        dyrel.dτVx .= 1.0; dyrel.dτVy .= 1.0
        Vx_before = copy(stokes.V.Vx)
        Vy_before = copy(stokes.V.Vy)
        @parallel (@idx ni) JR2K.compute_DR_residual_update_V!(
            stokes.R.Rx, stokes.R.Ry,
            stokes.V.Vx, stokes.V.Vy,
            dyrel.dVxdτ, dyrel.dVydτ,
            stokes.P, θc,
            stokes.τ.xx, stokes.τ.yy, stokes.τ.xy,
            ρg...,
            dyrel.Dx, dyrel.Dy,
            dyrel.αVx, dyrel.αVy,
            dyrel.βVx, dyrel.βVy,
            dyrel.dτVx, dyrel.dτVy,
            _di.center, _di.vertex,
            0.0, VelocityBoundaryConditions().dirichlet,
        )
        @test all(isfinite, Array(stokes.R.Rx))
        @test Array(stokes.V.Vx) == Array(Vx_before)
        @test Array(stokes.V.Vy) == Array(Vy_before)

        # The stabilized residual adds Vy*dt*∂y(ρg), using the same local
        # density-gradient coefficient included in the DYREL diagonal.
        ρg[2] .= PTArray(backend)([3.0 - y for _ in 1:nx, y in 1:ny])
        @parallel (@idx ni) JR2K.compute_DR_residual_update_V!(
            stokes.R.Rx, stokes.R.Ry,
            stokes.V.Vx, stokes.V.Vy,
            dyrel.dVxdτ, dyrel.dVydτ,
            stokes.P, θc,
            stokes.τ.xx, stokes.τ.yy, stokes.τ.xy,
            ρg...,
            dyrel.Dx, dyrel.Dy,
            dyrel.αVx, dyrel.αVy,
            dyrel.βVx, dyrel.βVy,
            dyrel.dτVx, dyrel.dτVy,
            _di.center, _di.vertex,
            0.0, VelocityBoundaryConditions().dirichlet,
        )
        Ry_without_fs = copy(stokes.R.Ry)
        @parallel (@idx ni) JR2K.compute_DR_residual_update_V!(
            stokes.R.Rx, stokes.R.Ry,
            stokes.V.Vx, stokes.V.Vy,
            dyrel.dVxdτ, dyrel.dVydτ,
            stokes.P, θc,
            stokes.τ.xx, stokes.τ.yy, stokes.τ.xy,
            ρg...,
            dyrel.Dx, dyrel.Dy,
            dyrel.αVx, dyrel.αVy,
            dyrel.βVx, dyrel.βVy,
            dyrel.dτVx, dyrel.dτVy,
            _di.center, _di.vertex,
            0.5, VelocityBoundaryConditions().dirichlet,
        )
        ∂ρg∂y = -inv(grid.di.center[2])
        expected_correction = Array(stokes.V.Vy[2:(end - 1), 2:(end - 1)]) .* (0.5 * ∂ρg∂y)
        @test Array(stokes.R.Ry) .- Array(Ry_without_fs) ≈ expected_correction

        # --- interior Dirichlet velocities ---
        # momentum row (i, j) drives V[i + 1, j + 1]; prescribe one Vx and one Vy node
        one_node(A, I) = PTArray(backend)(setindex!(zeros(size(A)), 1.0, I...))
        Ix, Iy = (4, 3), (3, 4)
        rx, ry = Ix .- 1, Iy .- 1
        dirichlet = VelocityBoundaryConditions(;
            dirichlet = (;
                Vx = (; constant = 2.5, mask = one_node(stokes.V.Vx, Ix)),
                Vy = (; constant = 0.0, mask = one_node(stokes.V.Vy, Iy)),
            ),
        ).dirichlet
        @test Array(stokes.V.Vy)[Iy...] != 0

        @parallel (@idx ni) JR2K.compute_PH_residual_V!(
            stokes.R.Rx, stokes.R.Ry, stokes.V.Vx, stokes.V.Vy,
            stokes.P, stokes.ΔPψ,
            stokes.τ.xx, stokes.τ.yy, stokes.τ.xy, ρg...,
            _di.center, _di.vertex, 0.0, dirichlet,
        )
        Rx, Ry = Array(stokes.R.Rx), Array(stokes.R.Ry)
        @test iszero(Rx[rx...]) && iszero(Ry[ry...])
        @test count(!iszero, Ry) == length(Ry) - 1

        dyrel.βVx .= 1.0; dyrel.βVy .= 1.0
        dyrel.dVxdτ .= 1.0; dyrel.dVydτ .= 1.0
        Vy_before = Array(stokes.V.Vy)
        @parallel (@idx ni) JR2K.compute_DR_residual_update_V!(
            stokes.R.Rx, stokes.R.Ry,
            stokes.V.Vx, stokes.V.Vy,
            dyrel.dVxdτ, dyrel.dVydτ,
            stokes.P, θc,
            stokes.τ.xx, stokes.τ.yy, stokes.τ.xy,
            ρg...,
            dyrel.Dx, dyrel.Dy,
            dyrel.αVx, dyrel.αVy,
            dyrel.βVx, dyrel.βVy,
            dyrel.dτVx, dyrel.dτVy,
            _di.center, _di.vertex,
            0.0, dirichlet,
        )
        Vx, Vy = Array(stokes.V.Vx), Array(stokes.V.Vy)
        @test Vx[Ix...] == 2.5
        @test Vy[Iy...] == 0.0
        @test iszero(Array(stokes.R.Rx)[rx...]) && iszero(Array(stokes.R.Ry)[ry...])
        @test iszero(Array(dyrel.dVxdτ)[rx...]) && iszero(Array(dyrel.dVydτ)[ry...])
        # the free rows still relax
        free_y = trues(size(Vy))
        free_y[Iy...] = false
        free_y[[1, end], :] .= false
        free_y[:, [1, end]] .= false
        @test all(Vy[free_y] .!= Vy_before[free_y])
    end
end

@testset "Variational DYREL diagonal matches refined momentum operator" begin
    ni = (6, 5)
    xv = [0.0, 0.05, 0.12, 0.3, 0.5, 0.7, 1.0]
    yv = [0.0, 0.1, 0.15, 0.4, 0.8, 1.0]
    grid = Geometry(PTArray(backend), xv, yv; distributed = false)
    el = ConstantElasticity(; G = 3.0, Kb = 5.0)
    rheology = (
        SetMaterialParams(;
            Phase = 1,
            CompositeRheology = CompositeRheology((LinearViscous(; η = 2.0), el)),
            Elasticity = el,
        ),
    )
    phases = PhaseRatios(backend_JP, 1, ni)
    @parallel (@idx ni) _init_single_phase!(phases.center)
    @parallel (@idx ni .+ 1) _init_single_phase!(phases.vertex)
    stokes = StokesArrays(backend, ni)
    stokes.viscosity.η .= 2.0
    stokes.viscosity.ηv .= 2.0
    ϕ = RockRatio(backend, ni)
    foreach(A -> fill!(A, 0.6), (ϕ.center, ϕ.vertex, ϕ.Vx, ϕ.Vy))
    dt = 0.7
    dyrel = DYREL(backend, stokes, rheology, phases, ϕ, grid.di, dt)
    ρg = @zeros(ni...), @zeros(ni...)
    θc = similar(stokes.P)
    dirichlet = VelocityBoundaryConditions().dirichlet
    i, j = 3, 3
    # A unit velocity at the row's own unknown extracts its diagonal from the actual
    # Schur-complement residual, independently of the Gershgorin coefficient formulas.
    function row_residual(d, component, ii, jj)
        foreach(A -> fill!(A, 0.0), @velocity(stokes))
        V = @velocity(stokes)[component]
        basis = zeros(size(V))
        basis[ii, jj] = 1.0
        V .= PTArray(backend)(basis)
        JR2K.compute_∇V_strain_rate_RP!(stokes, dyrel, rheology, phases, ϕ, grid._di, ni, dt)
        JR2K.compute_stress_DYREL!(stokes, rheology, phases, ϕ, 1.0, dt)
        @. θc = dyrel.γ_eff * stokes.R.RP
        @parallel (@idx ni) JR2K.compute_PH_residual_V!(
            stokes.R.Rx, stokes.R.Ry, stokes.V.Vx, stokes.V.Vy, stokes.P, θc,
            stokes.τ.xx, stokes.τ.yy, stokes.τ.xy, ρg..., ϕ,
            grid._di.center, grid._di.vertex, 0.0, dirichlet,
        )
        return Array((stokes.R.Rx, stokes.R.Ry)[d])[i, j]
    end
    for d in 1:2
        diagonal = Array((dyrel.Dx, dyrel.Dy)[d])[i, j]
        @test diagonal ≈ -row_residual(d, d, i + 1, j + 1)
        row_sum = sum(abs(row_residual(d, c, ii, jj)) for c in 1:2, ii in i:(i + 2), jj in j:(j + 2))
        bound = Array((dyrel.λmaxVx, dyrel.λmaxVy)[d])[i, j] * diagonal
        @test bound ≈ row_sum
    end
end

@testset "Variational FSSA never lowers the Vy diagonal" begin
    ni = nx, ny = (6, 5)
    grid = Geometry(ni, (1.0, 1.0); origin = (0.0, 0.0))
    rheology = (SetMaterialParams(; Phase = 1, CompositeRheology = CompositeRheology((LinearViscous(; η = 2.0),))),)
    phases = PhaseRatios(backend_JP, 1, ni)
    @parallel (@idx ni) _init_single_phase!(phases.center)
    @parallel (@idx ni .+ 1) _init_single_phase!(phases.vertex)
    stokes = StokesArrays(backend, ni)
    stokes.viscosity.η .= 2.0
    stokes.viscosity.ηv .= 2.0
    stokes.V.Vy .= PTArray(backend)(rand(size(stokes.V.Vy)...))
    ϕ = RockRatio(backend, ni)
    foreach(A -> fill!(A, 1.0), (ϕ.center, ϕ.vertex, ϕ.Vx, ϕ.Vy))
    dt = 0.7
    dyrel = DYREL(backend, stokes, rheology, phases, ϕ, grid.di, dt)
    JR2K.Gershgorin_variational!(Val(2), dyrel, stokes, phases, ϕ, rheology, grid.di, dt, nothing)
    Dy_viscous = Array(dyrel.Dy)
    ρgx = @zeros(ni...)
    dirichlet = VelocityBoundaryConditions().dirichlet
    function Ry_fssa(ρgy)
        Ry(dt) = (
            @parallel (@idx ni) JR2K.compute_PH_residual_V!(
                stokes.R.Rx, stokes.R.Ry, stokes.V.Vx, stokes.V.Vy, stokes.P, stokes.ΔPψ,
                stokes.τ.xx, stokes.τ.yy, stokes.τ.xy, ρgx, ρgy, ϕ,
                grid._di.center, grid._di.vertex, dt, dirichlet,
            ); Array(stokes.R.Ry)
        )
        return Ry(dt) .- Ry(0.0)
    end
    Vy = Array(stokes.V.Vy)[2:(end - 1), 2:(end - 1)]
    # density decreasing upward, as across the rock/air interface: the term stabilizes
    ∂ρg∂y = -ny
    ρgy = PTArray(backend)([3.0 + ∂ρg∂y * y for _ in 1:nx, y in grid.xci[2]])
    JR2K.Gershgorin_variational!(Val(2), dyrel, stokes, phases, ϕ, rheology, grid.di, dt, ρgy)
    @test Array(dyrel.Dy) ≈ Dy_viscous .- ∂ρg∂y * dt
    @test Ry_fssa(ρgy) ≈ Vy .* (∂ρg∂y * dt)
    # density increasing upward, as in a Rayleigh–Taylor-unstable layer: the term is left out
    ρgy = PTArray(backend)([3.0 + ny * y for _ in 1:nx, y in grid.xci[2]])
    JR2K.Gershgorin_variational!(Val(2), dyrel, stokes, phases, ϕ, rheology, grid.di, dt, ρgy)
    @test Array(dyrel.Dy) == Dy_viscous
    @test all(iszero, Ry_fssa(ρgy))
end

@testset "Variational DYREL damping recovers a single mode" begin
    n = 8
    ni = n, n
    grid = Geometry(ni, (1.0, 1.0); origin = (0.0, 0.0))
    bcs = VelocityBoundaryConditions(; free_slip = (left = false, right = false, top = false, bot = false), periodic = (left = true, right = true, top = true, bot = true))
    stokes = StokesArrays(backend, ni, bcs)
    rheology = (SetMaterialParams(; Phase = 1, Density = ConstantDensity(; ρ = 1.0), Gravity = ConstantGravity(; g = 0.0), CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0),))),)
    phases = PhaseRatios(backend_JP, 1, ni)
    @parallel (@idx ni) _init_single_phase!(phases.center)
    @parallel (@idx ni .+ 1) _init_single_phase!(phases.vertex)
    ϕ = RockRatio(backend, ni)
    foreach(A -> fill!(A, 1.0), (ϕ.center, ϕ.vertex, ϕ.Vx, ϕ.Vy))
    stokes.V.Vx .= PTArray(backend)([sinpi(2 * x) for x in grid.xvi[1], _ in 1:(n + 2)])
    stokes.viscosity.η .= 1.0
    stokes.viscosity.ηv .= 1.0
    dyrel = DYREL(backend, stokes, rheology, phases, ϕ, grid.di, Inf; ϵ = 1.0e-12)
    args = (; T = @zeros(ni .+ 2...), P = stokes.P)
    igg = IGG(init_global_grid(n, n, 1; init_MPI = !JustRelax.MPI.Initialized())...)
    # One PH pass leaves the first damping estimate available for inspection.
    solve_VariationalDYREL!(
        stokes, (@zeros(ni...), @zeros(ni...)), dyrel, bcs, phases, ϕ, rheology, args, grid, Inf, igg;
        linear_viscosity = true, verbose_PH = false, verbose_DR = false,
        iterMax_PH = 1, iterMax_DR = 50, total_iterMax = 50, nout = 50
    )
    # This sinusoidal velocity is an eigenvector of the uniform Schur operator.
    diagonal = Array(dyrel.Dx)[1, 1]
    γ = Array(dyrel.γ_eff)[1, 1]
    λ = (γ + 4 / 3) * 4 * sinpi(1 / n)^2 * n^2 / diagonal
    @test all(isapprox.(Array(dyrel.cVx), 2 * sqrt(λ) * dyrel.c_fact; rtol = 1.0e-10))
    finalize_global_grid()
end
