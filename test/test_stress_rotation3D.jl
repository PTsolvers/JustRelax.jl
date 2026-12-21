@static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    using AMDGPU
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    import CUDA
end
using Test
using GeoParams
using JustRelax, JustRelax.JustRelax3D
using ParallelStencil, ParallelStencil.FiniteDifferences3D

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
    JustRelax.JustRelax3D
end

# host copy of the values held by the active particles
active_values(p, particles) = Array(p.data)[Array(particles.index.data)]

@testset "Stress rotation on particles 3D" begin
    ni = (5, 4, 3)
    grid = Geometry(ni, (1.0, 1.0, 1.0))
    particles = init_particles(backend_JP, 9, 18, 3, grid.xi_vel...)
    stokes = StokesArrays(backend, ni)

    @testset "stress_fields" begin
        pτ = StressParticles(particles)
        grid_fields = stress_fields(stokes, pτ)
        @test length(grid_fields) == length(unwrap(pτ))
        @test grid_fields[1:3] == (stokes.τ.xx, stokes.τ.yy, stokes.τ.zz)
        @test grid_fields[4] === stokes.τ.yz_c
        @test grid_fields[5] === stokes.τ.xz_c
        @test grid_fields[6] === stokes.τ.xy_c
        @test grid_fields[7:9] == (stokes.ω.yz_c, stokes.ω.xz_c, stokes.ω.xy_c)
    end

    @testset "rigid rotation" begin
        pτ = StressParticles(particles)
        components = (JustRelax.normal_stress(pτ)..., JustRelax.shear_stress(pτ)...)
        # Voigt order xx, yy, zz, yz, xz, xy
        τ0 = (1.0, -0.5, -0.5, 0.1, -0.3, 0.2)
        # angular velocity, i.e. the half components ½(∂vᵢ/∂xⱼ - ∂vⱼ/∂xᵢ) as (yz, xz, xy)
        Ω = (0.1, -0.2, 0.3)
        dt = 1.0
        foreach((p, v) -> fill!(p.data, v), components, τ0)
        foreach((p, v) -> fill!(p.data, v), JustRelax.shear_vorticity(pτ), Ω)

        JustRelax3D.rotate_stress_particles!(components, JustRelax.shear_vorticity(pτ), particles, dt)

        # rotation by |Ω| dt about Ω / |Ω| (Rodrigues)
        θ = sqrt(sum(abs2, Ω)) * dt
        n = collect(Ω) ./ sqrt(sum(abs2, Ω))
        K = [0 -n[3] n[2]; n[3] 0 -n[1]; -n[2] n[1] 0]
        R = cos(θ) * [1 0 0; 0 1 0; 0 0 1] + sin(θ) * K + (1 - cos(θ)) * (n * n')
        T = [τ0[1] τ0[6] τ0[5]; τ0[6] τ0[2] τ0[4]; τ0[5] τ0[4] τ0[3]]
        τ_exact = R * T * R'
        expected = (τ_exact[1, 1], τ_exact[2, 2], τ_exact[3, 3], τ_exact[2, 3], τ_exact[1, 3], τ_exact[1, 2])
        for (p, e) in zip(components, expected)
            @test all(isapprox.(active_values(p, particles), e; atol = 1.0e-12))
        end
    end

    @testset "FLIP update keeps sub-grid stress" begin
        pτ = StressParticles(particles)
        components = (JustRelax.normal_stress(pτ)..., JustRelax.shear_stress(pτ)...)
        for p in components
            p.data .= PTArray(backend)(rand(size(p.data)...))
        end

        stress2grid!(stokes, pτ, particles)
        τ_o = stokes.τ_o
        for (ref, τ) in zip(JustRelax.grid_stress(pτ), (τ_o.xx, τ_o.yy, τ_o.zz, τ_o.yz_c, τ_o.xz_c, τ_o.xy_c))
            @test Array(ref) == Array(τ)
        end

        Δτ = (0.1, -0.2, 0.3, -0.05, 0.15, 0.25)
        τ = stokes.τ
        for (dst, src, Δ) in zip(
                (τ.xx, τ.yy, τ.zz, τ.yz_c, τ.xz_c, τ.xy_c),
                (τ_o.xx, τ_o.yy, τ_o.zz, τ_o.yz_c, τ_o.xz_c, τ_o.xy_c),
                Δτ,
            )
            dst .= src .+ Δ
        end
        foreach(ω -> fill!(ω, 0.0), (stokes.ω.yz_c, stokes.ω.xz_c, stokes.ω.xy_c))
        before = map(p -> active_values(p, particles), components)

        rotate_stress!(pτ, stokes, particles, 1.0)

        for (p, τ_before, Δ) in zip(components, before, Δτ)
            @test active_values(p, particles) ≈ τ_before .+ Δ
        end
    end

    @testset "vanishing vorticity" begin
        pτ = StressParticles(particles)
        components = (JustRelax.normal_stress(pτ)..., JustRelax.shear_stress(pτ)...)
        τ0 = (1.0, -0.5, -0.5, 0.1, -0.3, 0.2)
        foreach((p, v) -> fill!(p.data, v), components, τ0)
        foreach(ω -> fill!(ω.data, 0.0), JustRelax.shear_vorticity(pτ))

        JustRelax3D.rotate_stress_particles!(components, JustRelax.shear_vorticity(pτ), particles, 1.0)

        # the stress is left unchanged instead of producing NaNs
        for (p, v) in zip(components, τ0)
            @test all(==(v), active_values(p, particles))
        end
    end

    @testset "shear history on cell edges" begin
        pτ = StressParticles(particles)
        foreach(p -> fill!(p.data, 1.0), (JustRelax.normal_stress(pτ)..., JustRelax.shear_stress(pτ)...))
        # boundary edges are not written by `stress2grid!`; they hold zeros as after a solve
        fill!.((stokes.τ_o.yz, stokes.τ_o.xz, stokes.τ_o.xy), 0.0)
        view(stokes.τ_o.yz, :, 2:ni[2], 2:ni[3]) .= NaN
        view(stokes.τ_o.xz, 2:ni[1], :, 2:ni[3]) .= NaN
        view(stokes.τ_o.xy, 2:ni[1], 2:ni[2], :) .= NaN
        stress2grid!(stokes, pτ, particles)
        @test all(A -> all(isfinite, Array(A)), (stokes.τ_o.yz, stokes.τ_o.xz, stokes.τ_o.xy))
    end

    @testset "center shear history is the mean of the edges" begin
        pτ = StressParticles(particles)
        for p in (JustRelax.normal_stress(pτ)..., JustRelax.shear_stress(pτ)...)
            p.data .= PTArray(backend)(rand(size(p.data)...))
        end
        stress2grid!(stokes, pτ, particles)
        yz, xz, xy = Array.((stokes.τ_o.yz, stokes.τ_o.xz, stokes.τ_o.xy))
        yz_c = [(yz[i, j, k] + yz[i, j + 1, k] + yz[i, j, k + 1] + yz[i, j + 1, k + 1]) / 4 for i in 1:ni[1], j in 1:ni[2], k in 1:ni[3]]
        xz_c = [(xz[i, j, k] + xz[i + 1, j, k] + xz[i, j, k + 1] + xz[i + 1, j, k + 1]) / 4 for i in 1:ni[1], j in 1:ni[2], k in 1:ni[3]]
        xy_c = [(xy[i, j, k] + xy[i + 1, j, k] + xy[i, j + 1, k] + xy[i + 1, j + 1, k]) / 4 for i in 1:ni[1], j in 1:ni[2], k in 1:ni[3]]
        @test Array(stokes.τ_o.yz_c) ≈ yz_c
        @test Array(stokes.τ_o.xz_c) ≈ xz_c
        @test Array(stokes.τ_o.xy_c) ≈ xy_c
        # and is the reference of the FLIP update
        @test Array(JustRelax.grid_stress(pτ)[4]) == Array(stokes.τ_o.yz_c)
        @test Array(JustRelax.grid_stress(pτ)[6]) == Array(stokes.τ_o.xy_c)
    end
end

@parallel_indices (I...) function set_rock_ratio!(ratios, z, z_surface)
    r = z[I[3]] ≤ z_surface ? 1.0 : 0.0
    @index ratios[1, I...] = r
    @index ratios[2, I...] = 1.0 - r
    return nothing
end

# Rock up to `z_surface`, air (phase 2) above. Each field's z coordinates follow from its
# extent along z: cell centers, vertices, or cell centers with one ghost on either side.
function rock_air_ratios(grid, ni, z_surface)
    pr = PhaseRatios(backend_JP, 2, ni)
    zc, zv = Array(grid.xci[3]), Array(grid.xvi[3])
    dz = zv[2] - zv[1]
    for f in (:center, :vertex, :Vx, :Vy, :Vz, :yz, :xz, :xy)
        A = getfield(pr, f)
        n = size(A, 3)
        z = n == ni[3] ? zc : n == ni[3] + 1 ? zv : [zc[1] + (k - 2) * dz for k in 1:n]
        @parallel (@idx size(A)) set_rock_ratio!(A, PTArray(backend)(z), z_surface)
    end
    return pr
end

# With zero strain rate and a viscosity so high that the stress update returns the old
# stress, repeated `stress2grid!`, stress update and `rotate_stress!` must leave the particle
# stress untouched.
@testset "Particle stress held through stress updates 3D" begin
    ni = (5, 4, 4)
    grid = Geometry(ni, (1.0, 1.0, 1.0))
    dt = 1.0
    el = ConstantElasticity(; G = 1.0, Kb = 1.0)
    rheology = ntuple(
        p -> SetMaterialParams(;
            Phase = p, CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0e30), el)), Elasticity = el,
        ),
        2,
    )
    z_surface = 0.75

    # APT; with a free surface, the variational APT kernel
    function apt_update!(stokes, pr, ϕ)
        θ, λ = @zeros(ni...), @zeros(ni...)
        λv = (@zeros(size(stokes.τ.yz)...), @zeros(size(stokes.τ.xz)...), @zeros(size(stokes.τ.xy)...))
        τ_trial = JR3K.trial_buffers(stokes)
        JR3K.compute_trial_stress!(τ_trial, stokes, inv.(stokes.viscosity.η), rheology, pr, dt, ϕ, isnothing(ϕ) ? 0 : 2)
        common = (
            @strain(stokes), @plastic_strain(stokes), stokes.EII_pl, stokes.ε_vol_pl,
            @tensor_center(stokes.τ), (stokes.τ.yz, stokes.τ.xz, stokes.τ.xy), τ_trial,
            θ, stokes.P, nothing, stokes.viscosity.η, λ, λv, stokes.τ.II, stokes.viscosity.η_vep,
            1.0, dt, 1.0, rheology, pr.center, pr.xy, pr.yz, pr.xz,
        )
        for _ in 1:3, pass in JR3K.STRESS_PASSES_3D
            if isnothing(ϕ)
                @parallel (@idx ni .+ 1) JR3K.update_stresses_center_vertex_ps!(pass, common...)
            else
                @parallel (@idx ni .+ 1) JR3K.update_stresses_center_vertex!(pass, common..., ϕ, 2)
            end
        end
        return nothing
    end
    dyrel_update!(stokes, pr, ϕ) = JR3K.compute_stress_DYREL!(stokes, rheology, pr, 1.0, dt; ϕ, air_phase = isnothing(ϕ) ? 0 : 2)

    @testset "$name, free surface = $free_surface" for (name, update!) in (("DYREL", dyrel_update!), ("APT", apt_update!)),
            free_surface in (false, true)

        particles = init_particles(backend_JP, 9, 18, 3, grid.xi_vel...)
        stokes = StokesArrays(backend, ni)
        stokes.viscosity.η .= 1.0e30
        pr = rock_air_ratios(grid, ni, free_surface ? z_surface : Inf)
        ϕ = if free_surface
            ϕ = RockRatio(backend, ni)
            update_rock_ratio!(ϕ, pr, 2)
            ϕ
        else
            nothing
        end
        pτ = StressParticles(particles)
        components = (JustRelax.normal_stress(pτ)..., JustRelax.shear_stress(pτ)...)
        for p in components
            p.data .= PTArray(backend)(rand(size(p.data)...))
        end
        before = map(p -> active_values(p, particles), components)

        for _ in 1:20
            stress2grid!(stokes, pτ, particles, ϕ)
            update!(stokes, pr, ϕ)
            rotate_stress!(pτ, stokes, particles, dt)
        end

        # with a free surface, only particles that interpolate from rock cells alone
        zp = active_values(particles.coords[3], particles)
        zc = Array(grid.xci[3])
        held = free_surface ? zp .< zc[findlast(<(z_surface), zc)] : trues(length(zp))
        @test count(held) > 0
        for (p, τ0) in zip(components, before)
            @test maximum(abs, active_values(p, particles)[held] .- τ0[held]) ≤ 1.0e-8 * maximum(abs, τ0)
        end
    end
end

@testset "Vorticity 3D" begin
    ni = 5, 4, 3
    grid = Geometry(ni, ni .* (0.3, 0.2, 0.25); origin = (0.0, 0.0, 0.0))
    xc = collect.(grid.xci)
    xv = collect.(grid.xvi)

    @testset "rigid rotation" begin
        Ω = (0.3, -0.5, 0.8)
        stokes = StokesArrays(backend, ni)
        # V = Ω × r on the staggered velocity coordinates
        V(x, y, z) = (Ω[2] * z - Ω[3] * y, Ω[3] * x - Ω[1] * z, Ω[1] * y - Ω[2] * x)
        for (d, A) in enumerate((stokes.V.Vx, stokes.V.Vy, stokes.V.Vz))
            copyto!(A, [V(x, y, z)[d] for x in grid.xi_vel[d][1], y in grid.xi_vel[d][2], z in grid.xi_vel[d][3]])
        end
        JR3K.compute_vorticity!(stokes, grid._di, ni, Val(3))
        for (d, (edge, center)) in enumerate(((stokes.ω.yz, stokes.ω.yz_c), (stokes.ω.xz, stokes.ω.xz_c), (stokes.ω.xy, stokes.ω.xy_c)))
            @test all(Array(edge) .≈ Ω[d])
            @test all(Array(center) .≈ Ω[d])
        end
    end

    @testset "evaluated on its own edges" begin
        # Vy = x z²: ω_xy = ∂Vy/∂x / 2 = z² / 2 on the xy edges (z at cell centers),
        # ω_yz = -∂Vy/∂z / 2 = -x z on the yz edges (x at cell centers, z at vertices);
        # centered differences are exact for both
        stokes = StokesArrays(backend, ni)
        copyto!(stokes.V.Vy, [x * z^2 for x in grid.xi_vel[2][1], _ in grid.xi_vel[2][2], z in grid.xi_vel[2][3]])
        ωxy_exact = [0.5 * z^2 for _ in xv[1], _ in xv[2], z in xc[3]]
        ωyz_exact = [-x * z for x in xc[1], _ in xv[2], z in xv[3]]

        JR3K.compute_vorticity!(stokes, grid._di, ni, Val(3))
        @test Array(stokes.ω.xy) ≈ ωxy_exact
        @test Array(stokes.ω.yz) ≈ ωyz_exact
        @test all(iszero, Array(stokes.ω.xz))
    end
end
