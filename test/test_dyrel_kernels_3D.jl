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
using StaticArrays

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

const JR3K = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    Base.get_extension(JustRelax, :JustRelaxAMDGPUExt).JustRelax3D
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    Base.get_extension(JustRelax, :JustRelaxCUDAExt).JustRelax3D
else
    JustRelax3D
end

@parallel_indices (i, j, k) function _init_single_phase_3D!(phases)
    @index phases[1, i, j, k] = 1.0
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

@testset "DYREL 3D kernels" begin
    ni = 4, 3, 5
    dt = 1.0

    @testset "pure helpers" begin
        P, P0, ∇V, Q, ηb, local_dt = 3.0, 1.0, 0.5, 0.2, 4.0, 0.25
        @test JR3K._compute_RP!(P, P0, ∇V, Q, ηb, local_dt) ≈ -∇V - (P - P0) / ηb + Q / local_dt

        ΔT, α = 10.0, 3.0e-5
        @test JR3K._compute_RP!(P, P0, ∇V, Q, ΔT, α, ηb, local_dt) ≈
            -∇V - (P - P0) / ηb + α * ΔT / local_dt + Q / local_dt

        dVdτ, R, a, b, dτ = 2.0, 0.5, 0.9, 0.8, 0.3
        dVdτ_new, ΔV = JR3K.damped_update_V(dVdτ, R, a, b, dτ)
        @test dVdτ_new ≈ a * dVdτ + R
        @test ΔV ≈ dVdτ_new * b * dτ
    end

    @testset "compute_∇V_strain_rate! 3D" begin
        local_ni = 6, 5, 4
        grid = Geometry(local_ni, (1.0, 1.0, 1.0))
        (; xvi) = grid
        stokes = StokesArrays(backend, local_ni)
        a, b, c = 2.0, -0.7, 0.4
        nx, ny, nz = local_ni
        stokes.V.Vx .= PTArray(backend)([a * x for x in xvi[1], _ in 1:(ny + 2), _ in 1:(nz + 2)])
        stokes.V.Vy .= PTArray(backend)([b * y for _ in 1:(nx + 2), y in xvi[2], _ in 1:(nz + 2)])
        stokes.V.Vz .= PTArray(backend)([c * z for _ in 1:(nx + 2), _ in 1:(ny + 2), z in xvi[3]])

        JR3K.compute_∇V_strain_rate!(stokes, grid._di, local_ni, Val(3))

        div = a + b + c
        @test all(Array(stokes.∇V) .≈ div)
        @test all(Array(stokes.ε.xx) .≈ a - div / 3)
        @test all(Array(stokes.ε.yy) .≈ b - div / 3)
        @test all(Array(stokes.ε.zz) .≈ c - div / 3)
        @test all(A -> all(abs.(Array(A)) .< 1.0e-12), (stokes.ε.yz, stokes.ε.xz, stokes.ε.xy))
    end

    @testset "3D shear-stress divergence stencil" begin
        local_ni = 6, 5, 4
        nx, ny, nz = local_ni
        li = 1.7, 2.9, 5.3
        grid = Geometry(local_ni, li)
        stokes = StokesArrays(backend, local_ni)
        ρg = ntuple(_ -> @zeros(local_ni...), Val(3))

        foreach(A -> fill!(A, 0.0), (stokes.P, stokes.ΔPψ, stokes.τ.xx, stokes.τ.yy, stokes.τ.zz))
        copyto!(stokes.τ.xy, [10i + 2j + 13k for i in 1:(nx + 1), j in 1:(ny + 1), k in 1:nz])
        copyto!(stokes.τ.xz, [3i + 17j + 5k for i in 1:(nx + 1), j in 1:ny, k in 1:(nz + 1)])
        copyto!(stokes.τ.yz, [19i + 7j + 11k for i in 1:nx, j in 1:(ny + 1), k in 1:(nz + 1)])

        @parallel (@idx local_ni) JR3K.compute_PH_residual_V!(
            stokes.R.Rx, stokes.R.Ry, stokes.R.Rz,
            stokes.P, stokes.ΔPψ, @stress(stokes)..., ρg...,
            grid._di.center, grid._di.vertex,
        )

        idx, idy, idz = local_ni ./ li
        @test Array(stokes.R.Rx) ≈ fill(2idy + 5idz, size(stokes.R.Rx))
        @test Array(stokes.R.Ry) ≈ fill(10idx + 11idz, size(stokes.R.Ry))
        @test Array(stokes.R.Rz) ≈ fill(3idx + 7idy, size(stokes.R.Rz))
    end

    @testset "power-law viscosity where the invariant underflows" begin
        local_ni = 4, 3, 3
        local_dt = 1.0
        el = ConstantElasticity(; G = 1.0, Kb = 5.0)
        local_rheology = (
            SetMaterialParams(;
                Phase = 1,
                CompositeRheology = CompositeRheology((PowerlawViscous(; η0 = 1.0, n = 1 / 3, ε0 = 1.0), el)),
                Elasticity = el,
            ),
        )
        local_phases = PhaseRatios(backend_JP, 1, local_ni)
        for ratios in (
                local_phases.center, local_phases.vertex,
                local_phases.yz, local_phases.xz, local_phases.xy,
            )
            @parallel (@idx size(ratios)) _init_single_phase_3D!(ratios)
        end
        cutoff = (1.0e-3, 1.0e3)

        # nonzero components whose squares are zero give the viscosity of a point at rest
        for δ in (0.0, 1.0e-170)
            stokes = StokesArrays(backend, local_ni)
            args = (; T = @zeros(local_ni .+ 2...), P = stokes.P, dt = local_dt)
            (; η) = stokes.viscosity
            foreach(A -> A .= δ, (stokes.ε.xx, stokes.ε.yz, stokes.ε.xz, stokes.ε.xy))
            stokes.ε.yy .= -δ
            at_cutoff() = all(==(cutoff[2]), Array(η))

            compute_viscosity!(stokes, local_phases, args, local_rheology, cutoff)
            @test at_cutoff()

            θc, γ_eff = @zeros(local_ni...), @zeros(local_ni...)
            JR3K.compute_stress_viscosity_DYREL!(stokes, θc, γ_eff, local_rheology, local_phases, 1.0, local_dt, 1.0, args, cutoff, false)
            @test all(iszero, Array(stokes.τ.xx)) == iszero(δ)
            @test at_cutoff()
            JR3K.update_viscosity_τII!(stokes, local_phases, args, local_rheology, cutoff)
            @test at_cutoff()
        end
    end

    @testset "fused kernels 3D" begin
        local_ni = 6, 5, 4
        nx, ny, nz = local_ni
        grid = Geometry(local_ni, (1.0, 1.0, 1.0))
        (; xvi) = grid
        local_dt = 1.0
        elasticity = ConstantElasticity(; G = 1.0, Kb = 5.0)
        local_rheology = (
            SetMaterialParams(;
                Phase = 1,
                Density = ConstantDensity(; ρ = 1.0),
                Gravity = ConstantGravity(; g = 1.0),
                CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0), elasticity)),
                Elasticity = elasticity,
            ),
        )
        local_phases = PhaseRatios(backend_JP, 1, local_ni)
        for ratios in (
                local_phases.center, local_phases.vertex,
                local_phases.yz, local_phases.xz, local_phases.xy,
            )
            @parallel (@idx size(ratios)) _init_single_phase_3D!(ratios)
        end

        stokes = StokesArrays(backend, local_ni)
        args = (; T = @zeros(local_ni .+ 2...), P = stokes.P, dt = local_dt)
        compute_viscosity!(stokes, local_phases, args, local_rheology, (-Inf, Inf))

        a, b, c = 1.3, -0.4, 0.2
        stokes.V.Vx .= PTArray(backend)([a * x for x in xvi[1], _ in 1:(ny + 2), _ in 1:(nz + 2)])
        stokes.V.Vy .= PTArray(backend)([b * y for _ in 1:(nx + 2), y in xvi[2], _ in 1:(nz + 2)])
        stokes.V.Vz .= PTArray(backend)([c * z for _ in 1:(nx + 2), _ in 1:(ny + 2), z in xvi[3]])

        dyrel = JustRelax3D.DYREL(backend, stokes, local_rheology, local_phases, grid.di, local_dt; CFL = 0.61, γfact = 37.0)
        JR3K.DYREL!(dyrel, stokes, local_rheology, local_phases, grid.di, local_dt)
        @test all(
            pair -> all(Array(pair[1] .^ 2 .* pair[2]) .≈ 4 * dyrel.CFL^2),
            zip((dyrel.dτVx, dyrel.dτVy, dyrel.dτVz), (dyrel.λmaxVx, dyrel.λmaxVy, dyrel.λmaxVz)),
        )
        @test dyrel.γfact === 37.0
        @test all(Array(dyrel.ηb) .≈ 5.0)
        @test all(Array(dyrel.γ_eff) .≈ 5.0 * 37.0 / (5.0 + 37.0))
        @test all(
            A -> all(isfinite, Array(A)), (
                dyrel.Dx, dyrel.Dy, dyrel.Dz,
                dyrel.λmaxVx, dyrel.λmaxVy, dyrel.λmaxVz,
                dyrel.dτVx, dyrel.dτVy, dyrel.dτVz,
            )
        )
        @test all(A -> all(>(0), Array(A)), (dyrel.Dx, dyrel.Dy, dyrel.Dz))
        stokes.P0 .= stokes.P
        stokes.Q .= 0.0
        JR3K.compute_∇V_strain_rate_RP!(stokes, dyrel, local_rheology, local_phases, grid._di, local_ni, local_dt; args...)
        @test all(Array(stokes.R.RP) .≈ -(a + b + c))
        @test all(Array(stokes.ε.xx) .≈ a - (a + b + c) / 3)

        thermal_rheology = (
            SetMaterialParams(;
                Phase = 1,
                Density = PT_Density(; ρ0 = 1.0, α = 0.02, β = 0.0, T0 = 0.0),
                Gravity = ConstantGravity(; g = 1.0),
                CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0), elasticity)),
                Elasticity = elasticity,
            ),
        )
        ΔT = @ones(local_ni .+ 2...) .* 10.0
        thermal_args = merge(args, (; ΔT))
        JR3K.compute_∇V_strain_rate_RP!(stokes, dyrel, thermal_rheology, local_phases, grid._di, local_ni, local_dt; thermal_args...)
        expected_RP = -(a + b + c) + 0.02 * 10.0 / local_dt
        @test all(Array(stokes.R.RP) .≈ expected_RP)

        θc = copy(dyrel.P_num)
        JR3K.compute_stress_viscosity_DYREL!(
            stokes, θc, dyrel.γ_eff, local_rheology, local_phases,
            1.0, local_dt, 1.0, args, (-Inf, Inf), false,
        )
        @test all(isfinite, Array(stokes.viscosity.η))
        @test all(>(0), Array(stokes.viscosity.η))
        @test Array(θc) ≈ Array(dyrel.γ_eff) .* Array(stokes.R.RP) .+ Array(stokes.ΔPψ)

        ρg = ntuple(_ -> @zeros(local_ni...), Val(3))
        @parallel (@idx local_ni) JR3K.compute_PH_residual_V!(
            stokes.R.Rx, stokes.R.Ry, stokes.R.Rz,
            stokes.P, stokes.ΔPψ, @stress(stokes)..., ρg...,
            grid._di.center, grid._di.vertex,
        )
        @test all(A -> all(isfinite, Array(A)), (stokes.R.Rx, stokes.R.Ry, stokes.R.Rz))

        faces = (left = true, right = true, front = true, back = true, top = true, bot = true)
        no_dirichlet = VelocityBoundaryConditions(; free_slip = faces, no_slip = map(!, faces)).dirichlet

        @parallel (@idx local_ni) JR3K.compute_PH_residual_V!(
            stokes.R.Rx, stokes.R.Ry, stokes.R.Rz,
            stokes.V.Vx, stokes.V.Vy, stokes.V.Vz,
            stokes.P, stokes.ΔPψ, @stress(stokes)..., ρg...,
            grid._di.center, grid._di.vertex, 0.0, no_dirichlet,
        )
        @test all(A -> all(isfinite, Array(A)), (stokes.R.Rx, stokes.R.Ry, stokes.R.Rz))

        residuals = (stokes.R.Rx, stokes.R.Ry, stokes.R.Rz)
        velocities = (stokes.V.Vx, stokes.V.Vy, stokes.V.Vz)
        active_velocities = (
            @view(stokes.V.Vx[2:nx, 2:(ny + 1), 2:(nz + 1)]),
            @view(stokes.V.Vy[2:(nx + 1), 2:ny, 2:(nz + 1)]),
            @view(stokes.V.Vz[2:(nx + 1), 2:(ny + 1), 2:nz]),
        )
        D = (dyrel.Dx, dyrel.Dy, dyrel.Dz)
        αV = (dyrel.αVx, dyrel.αVy, dyrel.αVz)
        βV = (dyrel.βVx, dyrel.βVy, dyrel.βVz)
        dτV = (dyrel.dτVx, dyrel.dτVy, dyrel.dτVz)
        dVdτ = (dyrel.dVxdτ, dyrel.dVydτ, dyrel.dVzdτ)
        foreach(A -> fill!(A, 0.0), (velocities..., dVdτ..., stokes.P, θc, @stress(stokes)...))
        for d in 1:3
            D[d] .= d
            ρg[d] .= d
            αV[d] .= 0.0
            βV[d] .= 0.5
            dτV[d] .= 0.25
        end
        @parallel (@idx local_ni) JR3K.compute_DR_residual_update_V!(
            stokes.R.Rx, stokes.R.Ry, stokes.R.Rz,
            stokes.V.Vx, stokes.V.Vy, stokes.V.Vz,
            dyrel.dVxdτ, dyrel.dVydτ, dyrel.dVzdτ,
            stokes.P, θc, @stress(stokes)..., ρg...,
            dyrel.Dx, dyrel.Dy, dyrel.Dz,
            dyrel.αVx, dyrel.αVy, dyrel.αVz,
            dyrel.βVx, dyrel.βVy, dyrel.βVz,
            dyrel.dτVx, dyrel.dτVy, dyrel.dτVz,
            grid._di.center, grid._di.vertex, 0.0, no_dirichlet,
        )
        @test all(A -> all(Array(A) .≈ -1.0), residuals)
        @test all(A -> all(Array(A) .≈ -1.0), dVdτ)
        @test all(A -> all(Array(A) .≈ -0.125), active_velocities)

        foreach(A -> fill!(A, 0.0), (ρg..., stokes.P, stokes.ΔPψ, θc, @stress(stokes)...))
        stokes.V.Vz .= 2.0
        # ρg decreasing upward: the stabilizing sign of the free-surface term
        ρg[3] .= PTArray(backend)(
            [
                -k for _ in 1:nx, _ in 1:ny, k in 1:nz
            ]
        )
        @parallel (@idx local_ni) JR3K.compute_PH_residual_V!(
            stokes.R.Rx, stokes.R.Ry, stokes.R.Rz,
            stokes.P, stokes.ΔPψ, @stress(stokes)..., ρg...,
            grid._di.center, grid._di.vertex,
        )
        PH_unstabilized = map(copy, residuals)
        @parallel (@idx local_ni) JR3K.compute_PH_residual_V!(
            stokes.R.Rx, stokes.R.Ry, stokes.R.Rz,
            stokes.V.Vx, stokes.V.Vy, stokes.V.Vz,
            stokes.P, stokes.ΔPψ, @stress(stokes)..., ρg...,
            grid._di.center, grid._di.vertex, 0.5, no_dirichlet,
        )
        expected_correction = -2.0 * grid._di.center[3] * 0.5
        @test Array(stokes.R.Rx) ≈ Array(PH_unstabilized[1])
        @test Array(stokes.R.Ry) ≈ Array(PH_unstabilized[2])
        @test Array(stokes.R.Rz) ≈ Array(PH_unstabilized[3]) .+ expected_correction

        foreach(A -> fill!(A, 1.0), D)
        foreach(A -> fill!(A, 0.0), (αV..., βV..., dVdτ...))
        @parallel (@idx local_ni) JR3K.compute_DR_residual_update_V!(
            stokes.R.Rx, stokes.R.Ry, stokes.R.Rz,
            stokes.V.Vx, stokes.V.Vy, stokes.V.Vz,
            dyrel.dVxdτ, dyrel.dVydτ, dyrel.dVzdτ,
            stokes.P, θc, @stress(stokes)..., ρg...,
            dyrel.Dx, dyrel.Dy, dyrel.Dz,
            dyrel.αVx, dyrel.αVy, dyrel.αVz,
            dyrel.βVx, dyrel.βVy, dyrel.βVz,
            dyrel.dτVx, dyrel.dτVy, dyrel.dτVz,
            grid._di.center, grid._di.vertex, 0.0, no_dirichlet,
        )
        DR_unstabilized = map(copy, residuals)
        @parallel (@idx local_ni) JR3K.compute_DR_residual_update_V!(
            stokes.R.Rx, stokes.R.Ry, stokes.R.Rz,
            stokes.V.Vx, stokes.V.Vy, stokes.V.Vz,
            dyrel.dVxdτ, dyrel.dVydτ, dyrel.dVzdτ,
            stokes.P, θc, @stress(stokes)..., ρg...,
            dyrel.Dx, dyrel.Dy, dyrel.Dz,
            dyrel.αVx, dyrel.αVy, dyrel.αVz,
            dyrel.βVx, dyrel.βVy, dyrel.βVz,
            dyrel.dτVx, dyrel.dτVy, dyrel.dτVz,
            grid._di.center, grid._di.vertex, 0.5, no_dirichlet,
        )
        @test Array(stokes.R.Rx) ≈ Array(DR_unstabilized[1])
        @test Array(stokes.R.Ry) ≈ Array(DR_unstabilized[2])
        @test Array(stokes.R.Rz) ≈ Array(DR_unstabilized[3]) .+ expected_correction
    end

    # The normal residual coefficient of the stabilization term is minus the diagonal increment,
    # vanishes where ρg increases upward, scales with θ, and the horizontal couplings sum to the
    # Gershgorin row-sum increment.
    @testset "free-surface stabilization operator" begin
        xv, yv, zv = [0.0, 0.1, 0.3, 0.6, 1.0], [0.0, 0.4, 0.55, 1.0], [0.0, 0.2, 0.35, 0.6, 1.0]
        local_ni = nx, ny, nz = length(xv) - 1, length(yv) - 1, length(zv) - 1
        grid = Geometry(PTArray(backend), xv, yv, zv)
        stokes = StokesArrays(backend, local_ni)
        ρgz_h = [sin(1.3 * i - 0.9 * j + 0.7 * k) + 0.1 * k for i in 1:nx, j in 1:ny, k in 1:nz]
        ρg = @zeros(local_ni...), @zeros(local_ni...), PTArray(backend)(ρgz_h)
        faces = (left = true, right = true, front = true, back = true, top = true, bot = true)
        no_dirichlet = VelocityBoundaryConditions(; free_slip = faces, no_slip = map(!, faces)).dirichlet

        function residual((Vx, Vy), Vz, θdt)
            foreach((A, B) -> A .= PTArray(backend)(B), @velocity(stokes), (Vx, Vy, Vz))
            @parallel (@idx local_ni) JR3K.compute_PH_residual_V!(
                @residuals(stokes.R)..., @velocity(stokes)...,
                stokes.P, stokes.ΔPψ, @stress(stokes)..., ρg...,
                grid._di.center, grid._di.vertex, θdt, no_dirichlet,
            )
            return Array(stokes.R.Rz)
        end

        θdt = 0.7
        Vx, Vy, Vz = map(A -> rand(size(A)...), @velocity(stokes))
        R0, R1 = residual((Vx, Vy), Vz, 0.0), residual((Vx, Vy), Vz, θdt)
        @test residual((Vx, Vy), Vz, θdt / 2) - R0 ≈ (R1 - R0) / 2
        a_n, a_h = fssa_coefficients(residual, (Vx, Vy), Vz, θdt)

        Dz0 = ones(nx, ny, nz - 1)
        row0 = 3 .* Dz0
        Dz, λz = PTArray(backend)(Dz0), PTArray(backend)(row0 ./ Dz0)
        JR3K.apply_free_surface_diagonal!(Dz, λz, ρg[3], grid.di.center, θdt)
        Dz, row = Array(Dz), Array(λz) .* Array(Dz)
        c_fs = Dz - Dz0
        @test a_n ≈ -c_fs
        @test row - row0 ≈ c_fs + a_h
        @test all(>(0), a_h)
        unstable = diff(ρgz_h; dims = 3) .> 0
        @test any(unstable) && !all(unstable)
        @test all(iszero, a_n[unstable]) && all(iszero, c_fs[unstable])
        @test all(>(0), c_fs[.!unstable])
    end

    elasticity = ConstantElasticity(; G = 1.0, Kb = 5.0)
    rheology = (
        SetMaterialParams(;
            Phase = 1,
            CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0), elasticity)),
            Elasticity = elasticity,
        ),
    )

    phase_ratios = PhaseRatios(backend_JP, 1, ni)
    for ratios in (
            phase_ratios.center, phase_ratios.vertex,
            phase_ratios.yz, phase_ratios.xz, phase_ratios.xy,
        )
        @parallel (@idx size(ratios)) _init_single_phase_3D!(ratios)
    end

    stokes = StokesArrays(backend, ni)
    stokes.viscosity.η .= 1.0
    stokes.ε.yz .= 1.0
    stokes.ε.xz .= 2.0
    stokes.ε.xy .= 3.0
    stokes.ε.yz_c .= NaN
    stokes.ε.xz_c .= NaN
    stokes.ε.xy_c .= NaN

    θc = @zeros(ni...)
    γ_eff = @zeros(ni...)
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt = dt)
    JR3K.compute_stress_viscosity_DYREL!(
        stokes, θc, γ_eff, rheology, phase_ratios,
        1.0, dt, 1.0, args, (-Inf, Inf), true,
    )

    # η_ve = ηGdt/(η + Gdt) = 1/2, hence τij = 2η_ve εij = εij.
    # In particular, the physical boundary shear stresses must not be zeroed.
    @test Array(stokes.τ.yz) ≈ ones(size(stokes.τ.yz))
    @test Array(stokes.τ.xz) ≈ fill(2.0, size(stokes.τ.xz))
    @test Array(stokes.τ.xy) ≈ fill(3.0, size(stokes.τ.xy))
    @test Array(stokes.τ.yz_c) ≈ ones(ni...)
    @test Array(stokes.τ.xz_c) ≈ fill(2.0, ni...)
    @test Array(stokes.τ.xy_c) ≈ fill(3.0, ni...)
    @test Array(stokes.τ.II) ≈ fill(sqrt(14.0), ni...)
    @test all(A -> all(isnan, Array(A)), (stokes.ε.yz_c, stokes.ε.xz_c, stokes.ε.xy_c))

    stokes.τ.yz .= 0.0
    stokes.τ.xz .= 0.0
    stokes.τ.xy .= 0.0
    JR3K.compute_stress_DYREL!(stokes, rheology, phase_ratios, 1.0, dt)

    @test Array(stokes.τ.yz) ≈ ones(size(stokes.τ.yz))
    @test Array(stokes.τ.xz) ≈ fill(2.0, size(stokes.τ.xz))
    @test Array(stokes.τ.xy) ≈ fill(3.0, size(stokes.τ.xy))
    @test Array(stokes.τ.yz_c) ≈ ones(ni...)
    @test Array(stokes.τ.xz_c) ≈ fill(2.0, ni...)
    @test Array(stokes.τ.xy_c) ≈ fill(3.0, ni...)
    @test Array(stokes.τ.II) ≈ fill(sqrt(14.0), ni...)
    @test all(A -> all(isnan, Array(A)), (stokes.ε.yz_c, stokes.ε.xz_c, stokes.ε.xy_c))

    shear2center!(stokes.ε)
    @test Array(stokes.ε.yz_c) ≈ ones(ni...)
    @test Array(stokes.ε.xz_c) ≈ fill(2.0, ni...)
    @test Array(stokes.ε.xy_c) ≈ fill(3.0, ni...)

    @testset "viscoelastoplastic stress" begin
        plasticity = DruckerPrager_regularised(;
            C = 0.1,
            ϕ = 30.0,
            η_vp = 1.0e-2,
            Ψ = 10.0,
        )
        plastic_rheology = (
            SetMaterialParams(;
                Phase = 1,
                CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0), elasticity, plasticity)),
                Elasticity = elasticity,
            ),
        )
        out = JR3K.compute_local_stress(
            (1.0, -0.5, -0.5, 0.2, 0.3, 0.4),
            ntuple(_ -> 0.0, Val(6)),
            1.0,
            0.0,
            0.0,
            1.0,
            plastic_rheology,
            SVector(1.0),
            dt,
            0.0,
        )

        @test all(isfinite, out)
        @test out[14] > 0
        @test any(!iszero, out[7:12])
        @test !iszero(out[15])
        @test out[17] > 0

        incompressible_elasticity = ConstantElasticity(; G = 1.0, ν = 0.5)
        nondilatant_rheology = (
            SetMaterialParams(;
                Phase = 1,
                CompositeRheology = CompositeRheology(
                    (
                        LinearViscous(; η = 1.0),
                        incompressible_elasticity,
                        DruckerPrager_regularised(; C = 0.1, ϕ = 30.0, η_vp = 1.0e-2, Ψ = 0.0),
                    )
                ),
                Elasticity = incompressible_elasticity,
            ),
        )
        out = JR3K.compute_local_stress(
            (1.0, -0.5, -0.5, 0.2, 0.3, 0.4),
            ntuple(_ -> 0.0, Val(6)),
            1.0,
            0.0,
            0.0,
            1.0,
            nondilatant_rheology,
            SVector(1.0),
            dt,
            0.0,
        )

        @test all(isfinite, out)
        @test out[14] > 0
        @test any(!iszero, out[7:12])
        @test iszero(out[15])
        @test iszero(out[17])
    end

    @testset "bounded penalty" begin
        γfact, Kb = 7.0, 100.0
        el = ConstantElasticity(; G = 1.0, Kb)
        rheology = (SetMaterialParams(; Phase = 1, Density = ConstantDensity(; ρ = 0.0), CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0), el)), Elasticity = el),)
        phase_ratios = PhaseRatios(backend_JP, 1, ni)
        @parallel (@idx ni) _init_single_phase_3D!(phase_ratios.center)
        # `η_loc` is the cell viscosity: the vertex viscosities of the containers stay unset
        function expected(η, rock)
            finite = η[rock .& isfinite.(η)]
            A, H = sum(finite) / length(finite), length(finite) / sum(inv, finite)
            γ_num = @. γfact * min(A, max(30 * η, 10 * H))
            return @. γ_num * Kb * dt / (γ_num + Kb * dt)
        end
        η = reshape(10.0 .^ range(-3, 3; length = prod(ni)), ni)
        η[2, 2, 2] = Inf
        stokes = StokesArrays(backend, ni)
        stokes.viscosity.η .= PTArray(backend)(η)
        dyrel = DYREL(backend, ni; γfact, penalty = BoundedPenalty())
        JR3K.compute_bulk_viscosity_and_penalty!(dyrel, stokes, rheology, phase_ratios, γfact, dt)
        @test Array(dyrel.γ_eff) ≈ expected(η, trues(ni)) rtol = 1.0e-13

        # the top layer of cells is void, and the one below is cut
        ϕ = RockRatio(backend, ni)
        nz = ni[3]
        for A in (ϕ.center, ϕ.Vx, ϕ.Vy, ϕ.Vz)
            A[:, :, 1:nz] .= 1.0
            A === ϕ.Vz || (A[:, :, nz:nz] .= 0.0)
        end
        ϕ.center[:, :, (nz - 1):(nz - 1)] .= 0.5
        JR3K.compute_bulk_viscosity_and_penalty!(dyrel, stokes, rheology, phase_ratios, ϕ, γfact, dt, 0)
        center = Array(ϕ.center)
        rock = center .> 0
        γ = Array(dyrel.γ_eff)
        @test count(!, rock) == ni[1] * ni[2]
        @test all(iszero, γ[.!rock])
        @test (γ .* center)[rock] ≈ expected(η, rock)[rock] rtol = 1.0e-13
    end

    @testset "Gershgorin shear staggering G=$G, stretched=$stretched" for G in (Inf, 0.2, 5.0), stretched in (false, true)
        η_host = [10.0^mod(i + 2j + 3k, 4) for i in 1:ni[1], j in 1:ni[2], k in 1:ni[3]]
        γ_host = [isodd(i + j + k) ? 0.01 : 1000.0 for i in 1:ni[1], j in 1:ni[2], k in 1:ni[3]]
        copyto!(stokes.viscosity.η, η_host)
        # Stretched: irregular widths in every direction, so neighbors of a row differ in size.
        stretched_nodes(n, l) = l .* cumsum([0.0; [1.0 + 0.9 * isodd(i) + 0.4 * i for i in 1:n]]) ./ sum(1.0 + 0.9 * isodd(i) + 0.4 * i for i in 1:n)
        grid = if stretched
            Geometry(PTArray(backend), stretched_nodes.(ni, (1.7, 2.9, 5.3))...; distributed = false)
        else
            Geometry(ni, (1.7, 2.9, 5.3))
        end
        dyrel = JustRelax3D.DYREL(backend, ni; CFL = 0.99)
        copyto!(dyrel.γ_eff, γ_host)
        gersh_rheology = (
            SetMaterialParams(;
                Phase = 1,
                CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0),)),
                Elasticity = ConstantElasticity(; G, Kb = Inf),
            ),
        )
        JR3K.Gershgorin_Stokes3D_SchurComplement!(
            dyrel.Dx, dyrel.Dy, dyrel.Dz,
            dyrel.λmaxVx, dyrel.λmaxVy, dyrel.λmaxVz,
            stokes.viscosity.η, stokes.viscosity.ηv, dyrel.γ_eff,
            phase_ratios, gersh_rheology, grid.di, dt,
        )

        phases = map(to_cpu, (phase_ratios.center, phase_ratios.yz, phase_ratios.xz, phase_ratios.xy))
        nonperiodic = (false, false, false)
        center, yz, xz, xy = phases
        ηc(i, j, k) = JustRelax.JustRelax3D._ηve_center(η_host, center, 0, gersh_rheology, dt, i, j, k)
        ηyz(i, j, k) = JustRelax.JustRelax3D._ηve_yz(η_host, yz, 0, gersh_rheology, dt, ni, nonperiodic, i, j, k)
        ηxz(i, j, k) = JustRelax.JustRelax3D._ηve_xz(η_host, xz, 0, gersh_rheology, dt, ni, nonperiodic, i, j, k)
        ηxy(i, j, k) = JustRelax.JustRelax3D._ηve_xy(η_host, xy, 0, gersh_rheology, dt, ni, nonperiodic, i, j, k)
        i, j, k = 2, 2, 3
        # closed-form entries for uniform spacing; the row sums below cover both grids
        _dx, _dy, _dz = stretched ? (1.0, 1.0, 1.0) : grid._di.center
        _dx2, _dy2, _dz2 = _dx^2, _dy^2, _dz^2
        _dxdy, _dxdz, _dydz = _dx * _dy, _dx * _dz, _dy * _dz

        ηW, ηE = ηc(i, j, k), ηc(i + 1, j, k)
        ηS, ηN = ηxy(i + 1, j, k), ηxy(i + 1, j + 1, k)
        ηB, ηF = ηxz(i + 1, j, k), ηxz(i + 1, j, k + 1)
        γW, γE = γ_host[i, j, k], γ_host[i + 1, j, k]
        expected_Dx = (ηN + ηS) * _dy2 + (ηB + ηF) * _dz2 +
            (γE + γW + 4 / 3 * (ηE + ηW)) * _dx2
        expected_Cx = abs((γE + 4 / 3 * ηE) * _dx2) + abs((γW + 4 / 3 * ηW) * _dx2) +
            abs(ηN * _dy2) + abs(ηS * _dy2) + abs(ηB * _dz2) + abs(ηF * _dz2) +
            abs((γE - 2 / 3 * ηE + ηN) * _dxdy) + abs((γE - 2 / 3 * ηE + ηS) * _dxdy) +
            abs((γW + ηN - 2 / 3 * ηW) * _dxdy) + abs((γW + ηS - 2 / 3 * ηW) * _dxdy) +
            abs((γE + ηB - 2 / 3 * ηE) * _dxdz) + abs((γW + ηB - 2 / 3 * ηW) * _dxdz) +
            abs((γE - 2 / 3 * ηE + ηF) * _dxdz) + abs((γW + ηF - 2 / 3 * ηW) * _dxdz) + abs(expected_Dx)

        ηW, ηE = ηxy(i, j + 1, k), ηxy(i + 1, j + 1, k)
        ηS, ηN = ηc(i, j, k), ηc(i, j + 1, k)
        ηB, ηF = ηyz(i, j + 1, k), ηyz(i, j + 1, k + 1)
        γS, γN = γ_host[i, j, k], γ_host[i, j + 1, k]
        expected_Dy = (ηE + ηW) * _dx2 + (ηB + ηF) * _dz2 +
            (γN + γS + 4 / 3 * (ηN + ηS)) * _dy2
        expected_Cy = abs(ηE * _dx2) + abs(ηW * _dx2) +
            abs((γN + 4 / 3 * ηN) * _dy2) + abs((γS + 4 / 3 * ηS) * _dy2) +
            abs(ηB * _dz2) + abs(ηF * _dz2) +
            abs((γN + ηE - 2 / 3 * ηN) * _dxdy) + abs((γS + ηE - 2 / 3 * ηS) * _dxdy) +
            abs((γN - 2 / 3 * ηN + ηW) * _dxdy) + abs((γS - 2 / 3 * ηS + ηW) * _dxdy) +
            abs((γN + ηB - 2 / 3 * ηN) * _dydz) + abs((γS + ηB - 2 / 3 * ηS) * _dydz) +
            abs((γN + ηF - 2 / 3 * ηN) * _dydz) + abs((γS + ηF - 2 / 3 * ηS) * _dydz) + abs(expected_Dy)

        ηW, ηE = ηxz(i, j, k + 1), ηxz(i + 1, j, k + 1)
        ηS, ηN = ηyz(i, j, k + 1), ηyz(i, j + 1, k + 1)
        ηB, ηF = ηc(i, j, k), ηc(i, j, k + 1)
        γB, γF = γ_host[i, j, k], γ_host[i, j, k + 1]
        expected_Dz = (ηE + ηW) * _dx2 + (ηN + ηS) * _dy2 +
            (γB + γF + 4 / 3 * (ηB + ηF)) * _dz2
        expected_Cz = abs(ηE * _dx2) + abs(ηW * _dx2) + abs(ηN * _dy2) + abs(ηS * _dy2) +
            abs((γB + 4 / 3 * ηB) * _dz2) + abs((γF + 4 / 3 * ηF) * _dz2) +
            abs((γB - 2 / 3 * ηB + ηE) * _dxdz) + abs((γB - 2 / 3 * ηB + ηW) * _dxdz) +
            abs((γF + ηE - 2 / 3 * ηF) * _dxdz) + abs((γF - 2 / 3 * ηF + ηW) * _dxdz) +
            abs((γB - 2 / 3 * ηB + ηN) * _dydz) + abs((γB - 2 / 3 * ηB + ηS) * _dydz) +
            abs((γF - 2 / 3 * ηF + ηN) * _dydz) + abs((γF - 2 / 3 * ηF + ηS) * _dydz) + abs(expected_Dz)

        D = map(Array, (dyrel.Dx, dyrel.Dy, dyrel.Dz))
        λmax = map(Array, (dyrel.λmaxVx, dyrel.λmaxVy, dyrel.λmaxVz))
        if !stretched
            @test D[1][i, j, k] ≈ expected_Dx
            @test D[2][i, j, k] ≈ expected_Dy
            @test D[3][i, j, k] ≈ expected_Dz
            @test λmax[1][i, j, k] ≈ expected_Cx / expected_Dx
            @test λmax[2][i, j, k] ≈ expected_Cy / expected_Dy
            @test λmax[3][i, j, k] ≈ expected_Cz / expected_Dz
        end

        if backend == CPUBackend
            @testset "actual operator row sums" begin
                dyrel.ηb .= Inf
                stokes.P .= 0.0
                stokes.P0 .= 0.0
                stokes.Q .= 0.0
                # Stress memory is an affine forcing, not part of the velocity operator.
                foreach(A -> fill!(A, 0.0), (@tensor_center(stokes.τ_o)..., stokes.τ_o.yz, stokes.τ_o.xz, stokes.τ_o.xy))
                θc = dyrel.P_num
                ρg = ntuple(_ -> zeros(ni), 3)
                linear_args = (; T = zeros(ni .+ 2), P = stokes.P, dt = dt)
                flow_bcs = VelocityBoundaryConditions(;
                    free_slip = (left = true, right = true, top = true, bot = false, front = true, back = true),
                    no_slip = (left = false, right = false, top = false, bot = true, front = false, back = false),
                )
                active = (
                    @view(stokes.V.Vx[2:ni[1], 2:(ni[2] + 1), 2:(ni[3] + 1)]),
                    @view(stokes.V.Vy[2:(ni[1] + 1), 2:ni[2], 2:(ni[3] + 1)]),
                    @view(stokes.V.Vz[2:(ni[1] + 1), 2:(ni[2] + 1), 2:ni[3]]),
                )
                lengths = length.(active)
                offsets = (0, lengths[1], lengths[1] + lengths[2])
                operator = zeros(sum(lengths), sum(lengths))

                function apply_column!(out, column)
                    foreach(A -> fill!(A, 0.0), (stokes.V.Vx, stokes.V.Vy, stokes.V.Vz))
                    for d in 1:3
                        if offsets[d] < column ≤ offsets[d] + lengths[d]
                            active[d][column - offsets[d]] = 1.0
                        end
                    end
                    flow_bcs!(stokes, flow_bcs)
                    JR3K.compute_∇V_strain_rate_RP!(stokes, dyrel, gersh_rheology, phase_ratios, grid._di, ni, dt; linear_args...)
                    JR3K.compute_stress_viscosity_DYREL!(
                        stokes, θc, dyrel.γ_eff, gersh_rheology, phase_ratios,
                        1.0, dt, 1.0, linear_args, (-Inf, Inf), true,
                    )
                    @parallel (@idx ni) JR3K.compute_DR_residual_V!(
                        stokes.R.Rx, stokes.R.Ry, stokes.R.Rz,
                        stokes.P, θc, stokes.ΔPψ, @stress(stokes)..., ρg...,
                        dyrel.Dx, dyrel.Dy, dyrel.Dz, grid._di.center, grid._di.vertex,
                    )
                    out .= vcat(vec(stokes.R.Rx), vec(stokes.R.Ry), vec(stokes.R.Rz))
                    return nothing
                end

                for column in axes(operator, 2)
                    apply_column!(@view(operator[:, column]), column)
                end
                measured = vec(sum(abs, operator; dims = 2))
                estimated = vcat(vec(dyrel.λmaxVx), vec(dyrel.λmaxVy), vec(dyrel.λmaxVz))
                @test all(measured .≤ estimated .* (1 + 1.0e-12))
                @test maximum(measured ./ estimated) ≈ 1.0 atol = 1.0e-12
            end
        end
    end

end

# The residual of a pass is that of the velocity the pass starts from, although the normal rows
# read the horizontal velocities of neighboring faces.
@testset "stabilized fused update is a Jacobi step (variational = $variational)" for variational in (false, true)
    ni = (8, 8, 8)
    grid = Geometry(ni, (1.0, 1.0, 1.0))
    stokes = StokesArrays(backend, ni)
    R, V, τ = @residuals(stokes.R), @velocity(stokes), @stress(stokes)
    field(A, f) = PTArray(backend)(f(size(A)...))
    foreach(A -> copyto!(A, field(A, rand)), (V..., τ..., stokes.P))
    V0 = map(copy, V)
    ρg = @zeros(ni...), @zeros(ni...), field(stokes.P, rand)
    ϕ = RockRatio(backend, ni)
    foreach(f -> fill!(getfield(ϕ, f), 1.0), fieldnames(typeof(ϕ)))
    mask = variational ? (ϕ,) : ()
    constant(x) = map(A -> field(A, (n...) -> fill(x, n)), R)
    dVdτ, D, α, β = constant(0.0), constant(2.0), constant(0.0), constant(0.5)
    θc, dt = @zeros(ni...), 0.7
    faces = (left = true, right = true, front = true, back = true, top = true, bot = true)
    dirichlet = VelocityBoundaryConditions(; free_slip = faces, no_slip = map(!, faces)).dirichlet
    function pass!(dτ)
        foreach(copyto!, V, V0)
        @parallel (@idx ni) JR3K.compute_DR_residual_update_V!(
            R..., V..., dVdτ..., stokes.P, θc, τ..., ρg..., D..., α..., β..., dτ..., mask...,
            grid._di.center, grid._di.vertex, dt, dirichlet,
        )
        JR3K.update_horizontal_V!(V, dVdτ, β, dτ, dt)
        return map(Array, R)
    end
    frozen = pass!(constant(0.0))
    @test all(map(==, map(Array, V), map(Array, V0)))
    @test pass!(constant(1.0e-2)) == frozen
    for (A, A0, Rd) in zip(map(Array, V), map(Array, V0), frozen)
        interior = ntuple(k -> 2:(size(Rd, k) + 1), ndims(A))
        @test A[interior...] ≈ A0[interior...] .+ 0.5e-2 .* Rd
    end
end
