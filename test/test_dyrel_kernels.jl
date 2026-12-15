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

        # --- fused adjoint Schur correction + preconditioning + update ---
        rock = RockRatio(backend, ni)
        foreach(A -> fill!(A, 1.0), (rock.center, rock.vertex, rock.Vx, rock.Vy))
        adjoint = JustRelax2D.AdjointStokesArrays(backend, ni)
        adjoint.P .= 1.0
        adjoint.V.Vx .= 1.0
        adjoint.V.Vy .= 1.0
        adjoint.ε.xx .= 1.0
        adjoint.ε.yy .= 1.0
        adjoint.ε.xy .= 1.0
        adjoint.τ.xx .= 1.0
        adjoint.τ.yy .= 1.0
        adjoint.τ.xy .= 1.0
        adjoint.λV.Vx .= 2.0
        adjoint.λV.Vy .= 3.0
        adjoint.λP .= 4.0
        JR2K.initialize_adjoint_iteration!(adjoint, ni)
        @test all(iszero, Array(adjoint.P))
        @test all(iszero, Array(adjoint.V.Vx))
        @test all(iszero, Array(adjoint.V.Vy))
        @test all(iszero, Array(adjoint.ε.xx))
        @test all(iszero, Array(adjoint.ε.yy))
        @test all(iszero, Array(adjoint.ε.xy))
        @test all(iszero, Array(adjoint.τ.xx))
        @test all(iszero, Array(adjoint.τ.yy))
        @test all(iszero, Array(adjoint.τ.xy))
        @test all(==(2.0), Array(adjoint.R.Rx))
        @test all(==(3.0), Array(adjoint.R.Ry))
        @test all(==(4.0), Array(adjoint.R.RP))

        adjoint.V.Vx .= 4.0
        adjoint.V.Vy .= 5.0
        adjoint.P .= PTArray(backend)([i + 2j for i in 1:nx, j in 1:ny])
        adjoint.λV.Vx .= 0.0
        adjoint.λV.Vy .= 0.0
        dyrel.γ_eff .= 2.0
        dyrel.Dx .= 2.0
        dyrel.Dy .= 4.0
        dyrel.αVx .= 0.0
        dyrel.αVy .= 0.0
        dyrel.βVx .= 0.5
        dyrel.βVy .= 0.5
        dyrel.dτVx .= 0.25
        dyrel.dτVy .= 0.25
        dyrel.dVxdτ .= 0.0
        dyrel.dVydτ .= 0.0

        Rx0 = Array(adjoint.V.Vx)
        Ry0 = Array(adjoint.V.Vy)
        P = Array(adjoint.P)
        γ = Array(dyrel.γ_eff)
        expected_Rx = @views Rx0[2:(end - 1), 2:(end - 1)] .-
            (γ[1:(end - 1), :] .* P[1:(end - 1), :] .- γ[2:end, :] .* P[2:end, :]) .* _di.center[1]
        expected_Ry = @views Ry0[2:(end - 1), 2:(end - 1)] .-
            (γ[:, 1:(end - 1)] .* P[:, 1:(end - 1)] .- γ[:, 2:end] .* P[:, 2:end]) .* _di.center[2]

        @parallel (@idx ni) JR2K.adjoint_schur_correction!(
            adjoint.V.Vx, adjoint.V.Vy, adjoint.P, dyrel.γ_eff, dyrel.Dx, dyrel.Dy,
            rock, _di.center,
        )
        @parallel (@idx ni) JR2K.adjoint_damped_update!(
            adjoint.λV.Vx, adjoint.λV.Vy,
            dyrel.dVxdτ, dyrel.dVydτ,
            adjoint.V.Vx, adjoint.V.Vy,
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
            rock,
        )

        @test Array(adjoint.V.Vx[2:(end - 1), 2:(end - 1)]) ≈ expected_Rx
        @test Array(adjoint.V.Vy[2:(end - 1), 2:(end - 1)]) ≈ expected_Ry
        @test Array(dyrel.dVxdτ) ≈ expected_Rx ./ 2
        @test Array(dyrel.dVydτ) ≈ expected_Ry ./ 4
        @test Array(adjoint.λV.Vx[2:(end - 1), 2:(end - 1)]) ≈ expected_Rx ./ 16
        @test Array(adjoint.λV.Vy[2:(end - 1), 2:(end - 1)]) ≈ expected_Ry ./ 32

        # The adjoint penalty uses the local center spacing on a nonuniform grid.
        _di_nonuniform = (
            PTArray(backend)([1.0, 2.0, 3.0, 4.0, 5.0]),
            PTArray(backend)([2.0, 3.0, 4.0, 5.0]),
        )
        adjoint.V.Vx .= 4.0
        adjoint.V.Vy .= 5.0
        adjoint.λV.Vx .= 0.0
        adjoint.λV.Vy .= 0.0
        dyrel.dVxdτ .= 0.0
        dyrel.dVydτ .= 0.0
        expected_Rx = @views Rx0[2:(end - 1), 2:(end - 1)] .-
            (γ[1:(end - 1), :] .* P[1:(end - 1), :] .- γ[2:end, :] .* P[2:end, :]) .*
            reshape(Array(_di_nonuniform[1]), :, 1)
        expected_Ry = @views Ry0[2:(end - 1), 2:(end - 1)] .-
            (γ[:, 1:(end - 1)] .* P[:, 1:(end - 1)] .- γ[:, 2:end] .* P[:, 2:end]) .*
            reshape(Array(_di_nonuniform[2]), 1, :)

        @parallel (@idx ni) JR2K.adjoint_schur_correction!(
            adjoint.V.Vx, adjoint.V.Vy, adjoint.P, dyrel.γ_eff, dyrel.Dx, dyrel.Dy,
            rock, _di_nonuniform,
        )

        @test Array(adjoint.V.Vx[2:(end - 1), 2:(end - 1)]) ≈ expected_Rx
        @test Array(adjoint.V.Vy[2:(end - 1), 2:(end - 1)]) ≈ expected_Ry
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

@testset "Adjoint backend allocation and pullback" begin
    ni = (5, 4)
    TA = PTArray(backend)
    stokes = StokesArrays(backend, ni)
    adjoint = AdjointStokesArrays(backend, ni, (true, false))
    @test adjoint.P isa TA
    @test adjoint.λV.Vx isa TA
    @test size(adjoint.R.Rx) == (ni[1], ni[2])
    @test AdjointStokesArrays(backend, ni...).ρ isa TA
    controls = material_controls(backend, ni, (:ρ0,); nphases = 2)
    @test controls.ρ0.center isa TA
    @test controls.ρ0.vertex isa TA
    @test size(controls.ρ0.center) == (2, ni...)
    @test size(controls.ρ0.vertex) == (2, (ni .+ 1)...)
    @test_throws ArgumentError material_controls(backend, ni, (:ρ0,))

    adjoint = AdjointStokesArrays(backend, ni)
    grid = Geometry(ni, (1.0, 1.0))
    observation = JR2K.observation_mask(
        adjoint, grid, (; field = :P, center = (0.5, 0.5), half_width = (0.5, 0.5))
    )
    JR2K.seed_observation!(observation)
    @test all(==(-1.0), Array(adjoint.P))

    # Exercise deferred Enzyme differentiation inside the selected device kernel, with all
    # rows in rock.
    ϕ = RockRatio(backend, ni)
    foreach(A -> fill!(A, 1.0), (ϕ.center, ϕ.vertex, ϕ.Vx, ϕ.Vy))
    adjoint.R.Rx .= 1.0
    adjoint.R.Ry .= 1.0
    ρg = (TA(zeros(ni)), TA(ones(ni)))
    JR2K.enzyme_compute_PH_residual_V!(stokes, adjoint, ρg, ϕ, grid._di, ni)
    @test any(!iszero, Array(adjoint.τ.xy))
    @test all(isfinite, Array(adjoint.P))
    expected_density = fill(-1.0, ni)
    expected_density[:, [1, end]] .= -0.5
    @test Array(adjoint.ρ) ≈ expected_density
end


@testset "Continuity pressure pullback with infinite bulk viscosity" begin
    ni = (3, 2)
    stokes = StokesArrays(backend, ni)
    stokes.P .= 2.0
    phases = PhaseRatios(backend_JP, 1, ni)
    ϕ = RockRatio(backend, ni)
    foreach(A -> fill!(A, 1.0), (ϕ.center, ϕ.vertex, ϕ.Vx, ϕ.Vy))
    grid = Geometry(ni, (1.0, 1.0))
    ηb = similar(stokes.P)
    for bulk in (5.0, Inf), seed in (1.0, 1.0e15)
        fill!(ηb, bulk)
        adjoint = AdjointStokesArrays(backend, ni)
        adjoint.R.RP .= seed
        JR2K.enzyme_compute_∇V_strain_rate_RP!(
            stokes, adjoint, (; ηb), (), phases, ϕ, grid._di, ni, 3.0e11, (;)
        )
        @test Array(adjoint.P) ≈ fill(-seed / bulk, ni)
        @test all(isfinite, Array(adjoint.V.Vx))
        @test all(isfinite, Array(adjoint.V.Vy))
    end
end

@inline function material_gradient_test_point!(out, rheology, i, j)
    out[i, j] = rheology[1].a^2
    return nothing
end

@testset "Material-gradient annotations on the selected backend" begin
    ni = (3, 2)
    TA = PTArray(backend)
    out = TA(zeros(ni))
    seed = TA(ones(ni))
    fields = (; a = TA(zeros(1, ni...)))
    paths = ((; a = (Val((:a,)),)),)
    JR2K.differentiate_pointwise_material_kernel!(
        material_gradient_test_point!, ni, fields, paths,
        (out => seed, ((; a = 2.0),) => JR2K.Enzyme.Active),
    )
    @test Array(fields.a) == fill(4.0, 1, ni...)
    @test all(iszero, Array(seed))
end

@inline cap_test_λ(rheology, s, p) =
    JR2K.cap_return_mapping(rheology, 1, JR2K.cap_geometry(rheology, 1, 0.0), s, p, 0.0, 0.5, 4.0, 0.1)[1][3]

# Material derivative through the cap return map, whose Newton solve Enzyme skips. With an
# Active rheology handed to that solve, CUDA failed with an invalid address space (error 717).
@parallel_indices (i, j) function cap_rheology_gradient!(out, rheology, s, p)
    Enzyme = JR2K.Enzyme
    d = Enzyme.autodiff_deferred(
        Enzyme.Reverse, Enzyme.Const(cap_test_λ), Enzyme.Active,
        Enzyme.Active(rheology), Enzyme.Active(s), Enzyme.Active(p),
    )[1]
    out[1] = d[2]
    out[2] = d[3]
    out[3] = d[1][1].CompositeRheology[1].elements[3].C.val
    return nothing
end

@testset "Cap return-map material derivative on the selected backend" begin
    el = ConstantElasticity(; G = 1.0, Kb = 4.0)
    cap = DruckerPragerCap(; C = 1.0, ϕ = 30.0, Ψ = 0.0, η_vp = 0.1, pT = -0.5)
    rheology = (
        SetMaterialParams(;
            Phase = 1, Elasticity = el,
            CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0), el, cap)),
        ),
    )
    s, p = 1.0, -0.8 # yields on the cap
    out = PTArray(backend)(zeros(3))
    @parallel (1:1, 1:1) cap_rheology_gradient!(out, rheology, s, p)
    Enzyme = JR2K.Enzyme
    host = Enzyme.autodiff(
        Enzyme.Reverse, Enzyme.Const(cap_test_λ), Enzyme.Active,
        Enzyme.Active(rheology), Enzyme.Active(s), Enzyme.Active(p),
    )[1]
    expected = [host[2], host[3], host[1][1].CompositeRheology[1].elements[3].C.val]
    @test !iszero(expected[3])
    @test Array(out) ≈ expected
end

@inline function periodic_neighbor_sum_point!(out, input, i, j)
    ip = i == size(out, 1) ? 1 : i + 1
    jp = j == size(out, 2) ? 1 : j + 1
    out[i, j] = input[i, j] + input[ip, j] + input[i, jp]
    return nothing
end

@inline function periodic_vertex_sum_point!(out, input, i, j)
    nx, ny = size(input)
    # not mod1: its DivideError path breaks Enzyme GPU kernels on CUDA 6.6
    i0, ic = JR2K._wrap_index(i - 1, nx), JR2K._wrap_index(i, nx)
    j0, jc = JR2K._wrap_index(j - 1, ny), JR2K._wrap_index(j, ny)
    out[i, j] = input[i0, j0] + input[ic, j0] + input[i0, jc] + input[ic, jc]
    return nothing
end

@testset "Adjoint support guard" begin
    single_rank = (; me = 0, nprocs = 1)
    @test isnothing(JR2K.check_adjoint_support(Val(2), single_rank))
    @test isnothing(JR2K.check_adjoint_support(Val(2), (; me = 0)))
    @test_throws "2D only" JR2K.check_adjoint_support(Val(3), single_rank)
    @test_throws "does not support MPI" JR2K.check_adjoint_support(Val(2), (; me = 0, nprocs = 2))
end

@testset "Race-free point coloring on the selected backend" begin
    TA = PTArray(backend)
    for ni in ((6, 4), (5, 3))
        input = TA(zeros(ni))
        input_ad = TA(zeros(ni))
        out = TA(zeros(ni))
        out_ad = TA(ones(ni))
        JR2K.enzyme_reverse_pointwise!(
            periodic_neighbor_sum_point!, ni, (out => out_ad, input => input_ad)
        )
        @test Array(input_ad) == fill(3.0, ni)
        @test all(iszero, Array(out_ad))
    end

    # Vertex points with the periodic `clamped_indices` stencil of the stress kernel: vertices
    # 1 and nx + 1 both read cells nx and 1. Odd cell counts used to put two of them in one color.
    for ni in ((6, 4), (5, 3), (5, 6))
        input = TA(zeros(ni))
        input_ad = TA(zeros(ni))
        out = TA(zeros(ni .+ 1))
        out_ad = TA(ones(ni .+ 1))
        JR2K.enzyme_reverse_pointwise!(
            periodic_vertex_sum_point!, ni .+ 1, (out => out_ad, input => input_ad);
            periodic = (true, true),
        )
        readers(n) = [count(v -> c in mod1.((v - 1, v), n), 1:(n + 1)) for c in 1:n]
        @test Array(input_ad) == readers(ni[1]) * readers(ni[2])'
        @test all(iszero, Array(out_ad))
    end

    # No two points of one color may read the same cell: vertex points read cells i - 1 and i,
    # cell points i and i + 1, wrapped across a periodic seam.
    for ncells in 2:9, periodic in (false, true), (extent, offset) in ((ncells + 1, -1), (ncells, 0))
        cells(i) = unique(
            periodic ? mod1.((i + offset, i + offset + 1), ncells) :
                clamp.((i + offset, i + offset + 1), 1, ncells)
        )
        groups = JR2K.color_groups(extent, periodic)
        points = [first + stride * k for (first, stride, count) in groups for k in 0:(count - 1)]
        @test sort(points) == 1:extent
        @test all(groups) do (first, stride, count)
            allunique(reduce(vcat, (cells(first + stride * k) for k in 0:(count - 1)); init = Int[]))
        end
    end
end

@testset "DYREL momentum residual scale" begin
    JustRelax.MPI.Initialized() || JustRelax.MPI.Init()
    TA = PTArray(backend)
    ρgx = zeros(4, 4)
    ρgy = fill(3.0, 4, 4)
    ρgy[2, 2] = 7.0
    ρg = TA(ρgx), TA(ρgy)
    # uniform part 3 + one anomalous cell of +4: mean 3.25, variance 4²·(1/16)·(15/16)
    anomaly, rms = JR2K.body_force_scales(ρg)
    @test anomaly ≈ 4 * sqrt(15) / 16
    @test rms ≈ sqrt((15 * 9 + 49) / 16)
    # masked cells are excluded: without the anomalous cell the body force is uniform
    mask = trues(4, 4)
    mask[2, 2] = false
    anomaly_masked, rms_masked = JR2K.body_force_scales(ρg, TA(mask))
    @test anomaly_masked ≈ 0 atol = 1.0e-14
    @test rms_masked ≈ 3

    lx, dx_min, ϵ, Pspan = 2.0, 0.1, 1.0e-6, 100.0
    floor = 10 * eps() / ϵ * lx / dx_min * Pspan / lx
    # the driving force, not the hydrostatic gradient Pspan/lx = 50, sets the scale
    @test JR2K.momentum_force_scale(0.5, 0.0, 0.2, Pspan, lx, dx_min, ϵ) == 0.5
    @test JR2K.momentum_force_scale(0.0, 0.0, 3.0, Pspan, lx, dx_min, ϵ) == 1.5
    # a field at rest falls back to the round-off floor of the hydrostatic balance
    @test JR2K.momentum_force_scale(0.0, 0.0, 0.0, Pspan, lx, dx_min, ϵ) ≈ floor
end
