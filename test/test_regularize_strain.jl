@static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    using AMDGPU
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    import CUDA
end
using Test
using JustRelax, JustRelax.JustRelax2D
import JustRelax.JustRelax3D as JR3
using ImplicitGlobalGrid

const backend = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    JustRelax.AMDGPUBackend
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    JustRelax.CUDABackend
else
    JustRelax.CPUBackend
end

device(A) = JustRelax.PTArray(backend)(A)

@testset "regularize_strain!" begin
    nx, ny = 37, 11
    igg = IGG(init_global_grid(nx, ny, 1; init_MPI = !JustRelax.MPI.Initialized(), select_device = false)...)
    lx, ly = 2.0, 1.0
    grid = Geometry((nx, ny), (lx, ly))
    dx = lx / nx
    xc = grid.xci[1]

    @testset "discrete Fourier mode is damped exactly" begin
        ℓ, k = 3dx, 2
        A0 = [cos(k * π * (x / lx)) for x in xc, _ in 1:ny]
        A = device(A0)
        regularize_strain!(A, ℓ, grid, igg; rtol = 1.0e-12)
        damping = 1 / (1 + ℓ^2 * 4 / dx^2 * sin(k * π / (2nx))^2)
        @test Array(A) ≈ damping .* A0 atol = 1.0e-10
    end

    @testset "over-nonlocal blend" begin
        ℓ = 3dx
        A0 = zeros(nx, ny)
        A0[nx ÷ 2, :] .= 1.0 # a band one cell wide
        Ā = device(A0)
        regularize_strain!(Ā, ℓ, grid, igg; rtol = 1.0e-12)
        A1 = device(A0)
        regularize_strain!(A1, ℓ, grid, igg; m = 1, rtol = 1.0e-12)
        @test Array(A1) == Array(Ā)
        A2 = device(A0)
        regularize_strain!(A2, ℓ, grid, igg; m = 2, rtol = 1.0e-12)
        expected = max.(2 .* Array(Ā) .- A0, 0)
        @test Array(A2) ≈ expected atol = 1.0e-10
        @test minimum(Array(A2)) ≥ 0
        @test Array(A2)[nx ÷ 2, 1] == 0 # the local peak exceeds twice its average and is clipped
        @test_throws "must be ≥ 1" regularize_strain!(device(A0), ℓ, grid, igg; m = 0.5)
    end

    @testset "constant preserved, ℓ = 0 identity, ℓ < 0 rejected" begin
        A = device(fill(0.7, nx, ny))
        regularize_strain!(A, 0.2, grid, igg)
        @test all(≈(0.7), Array(A))
        A0 = rand(nx, ny)
        A = device(A0)
        regularize_strain!(A, 0.0, grid, igg)
        @test Array(A) == A0
        @test_throws "must be non-negative" regularize_strain!(A, -1.0, grid, igg)
        @test_throws "after 1 iterations" regularize_strain!(A, 0.5, grid, igg; maxiter = 1)
    end

    @testset "volume-weighted integral conserved on a stretched grid" begin
        xv = cumsum([0.0; 0.5 .+ rand(nx)]) |> v -> lx .* v ./ v[end]
        yv = collect(range(0.0, ly, length = ny + 1))
        sgrid = Geometry(JustRelax.PTArray(backend), xv, yv)
        h = diff(xv) .* diff(yv)'
        A0 = zeros(nx, ny)
        A0[nx ÷ 2, ny ÷ 2] = 1.0
        A = device(A0)
        regularize_strain!(A, 0.1, sgrid, igg; rtol = 1.0e-12)
        Ah = Array(A)
        @test sum(h .* Ah) ≈ sum(h .* A0) rtol = 1.0e-8
        @test maximum(Ah) < 1 && minimum(Ah) > 0
    end

    @testset "RockRatio blocks exchange with air" begin
        jr = ny ÷ 2 # rock in rows 1:jr, air above
        ϕ = RockRatio(backend, nx, ny)
        Vx = zeros(nx + 1, ny)
        Vx[:, 1:jr] .= 1
        Vy = zeros(nx, ny + 1)
        Vy[:, 1:jr] .= 1 # face jr + 1 separates rock from air
        ϕ.Vx .= device(Vx)
        ϕ.Vy .= device(Vy)
        A0 = rand(nx, ny)
        A = device(A0)
        regularize_strain!(A, 0.2, grid, igg; ϕ, rtol = 1.0e-12)
        Ah = Array(A)
        @test Ah[:, (jr + 1):end] ≈ A0[:, (jr + 1):end]
        @test sum(Ah[:, 1:jr]) ≈ sum(A0[:, 1:jr])
        @test !(Ah[:, 1:jr] ≈ A0[:, 1:jr])
        @test_throws DimensionMismatch regularize_strain!(device(rand(nx + 1, ny)), 0.2, grid, igg; ϕ)
    end

    @testset "crack-band scaling" begin
        A0 = rand(nx, ny)
        A = device(A0)
        crack_band_strain!(A, 0.1, grid)
        @test Array(A) ≈ A0 .* (√(dx * ly / ny) / 0.1)
        @test_throws "must be positive" crack_band_strain!(A, 0.0, grid)

        xv = cumsum([0.0; 0.5 .+ rand(nx)])
        yv = cumsum([0.0; 0.5 .+ rand(ny)])
        sgrid = Geometry(JustRelax.PTArray(backend), xv, yv)
        A = device(A0)
        crack_band_strain!(A, 0.1, sgrid)
        @test Array(A) ≈ A0 .* sqrt.(diff(xv) .* diff(yv)') ./ 0.1
    end

    finalize_global_grid(; finalize_MPI = false)
end

@testset "regularize_strain! 3D" begin
    ni = (9, 7, 5)
    igg = IGG(init_global_grid(ni...; init_MPI = !JustRelax.MPI.Initialized(), select_device = false)...)
    grid = Geometry(ni, (1.0, 1.0, 1.0))
    A0 = zeros(ni)
    A0[5, 4, 3] = 1.0
    A = device(A0)
    JR3.regularize_strain!(A, 0.2, grid, igg; rtol = 1.0e-12)
    Ah = Array(A)
    @test sum(Ah) ≈ 1
    @test Ah[5, 4, 3] < 1 && minimum(Ah) > 0
    B = device(ones(ni))
    JR3.crack_band_strain!(B, 0.5, grid)
    @test all(≈(cbrt(1 / prod(ni)) / 0.5), Array(B))
    finalize_global_grid(; finalize_MPI = false)
end
