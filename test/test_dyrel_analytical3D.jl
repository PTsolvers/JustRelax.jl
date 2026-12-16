# Analytical checks behind the 3D benchmark pages of the manual, on small grids

push!(LOAD_PATH, "..")
@static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    using AMDGPU
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    import CUDA
end

using Test, Suppressor
using GeoParams
using JustRelax, JustRelax.JustRelax3D
using ParallelStencil

const backend = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    @init_parallel_stencil(AMDGPU, Float64, 3)
    AMDGPUBackend
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    @init_parallel_stencil(CUDA, Float64, 3)
    CUDABackend
else
    @init_parallel_stencil(Threads, Float64, 3)
    CPUBackend
end

using JustPIC
const backend_JP = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    AMDGPU.ROCBackend
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    CUDA.CUDABackend
else
    JustPIC.CPU
end

# volume fraction of the unit sphere in the cube of side dx centered at (x, y, z), from 4³ samples
function sphere_fraction(x, y, z, dx)
    n = 0
    for a in 1:4, b in 1:4, c in 1:4
        xs, ys, zs = x + dx * ((a - 0.5) / 4 - 0.5), y + dx * ((b - 0.5) / 4 - 0.5), z + dx * ((c - 0.5) / 4 - 0.5)
        n += xs^2 + ys^2 + zs^2 ≤ 1
    end
    return n / 64
end

@parallel_indices (i, j, k) function sphere_phases!(phases, x, y, z, dx)
    f = sphere_fraction(x[i], y[j], z[k], dx)
    @index phases[1, i, j, k] = 1 - f
    @index phases[2, i, j, k] = f
    return nothing
end

# Stokes' law: a sphere of radius 1, viscosity λ and excess density 1 (g = 1) in a fluid of
# viscosity 1, at the center of a free-slip cube of side L
function stokes_law(igg, nx, L, λ)
    ni = nx, nx, nx
    dx = L / nx
    grid = Geometry(ni, (L, L, L); origin = (-L / 2, -L / 2, -L / 2))
    xc, yc, zc = grid.xci
    xv, yv, zv = grid.xvi
    material(phase, ρ, η) = SetMaterialParams(;
        Phase = phase, Density = ConstantDensity(; ρ), Gravity = ConstantGravity(; g = 1.0),
        CompositeRheology = CompositeRheology((LinearViscous(; η),)),
    )
    rheology = (material(1, 0.0, 1.0), material(2, 1.0, λ))
    phase_ratios = PhaseRatios(backend_JP, 2, ni)
    for (ratios, x, y, z) in (
            (phase_ratios.center, xc, yc, zc), (phase_ratios.vertex, xv, yv, zv),
            (phase_ratios.yz, xc, yv, zv), (phase_ratios.xz, xv, yc, zv), (phase_ratios.xy, xv, yv, zc),
        )
        @parallel (@idx size(ratios)) sphere_phases!(ratios, x, y, z, dx)
    end
    stokes = StokesArrays(backend, ni)
    ρg = @zeros(ni...), @zeros(ni...), @zeros(ni...)
    args = (; T = @zeros(ni .+ 1...), P = stokes.P, dt = Inf)
    compute_ρg!(ρg[3], phase_ratios, rheology, args)
    compute_viscosity!(stokes, phase_ratios, args, rheology, (-Inf, Inf))
    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = true, right = true, top = true, bot = true, front = true, back = true),
        no_slip = (left = false, right = false, top = false, bot = false, front = false, back = false),
    )
    flow_bcs!(stokes, flow_bcs)
    update_halo!(@velocity(stokes)...)
    dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, Inf; ϵ = 1.0e-8)
    iters = solve_DYREL!(
        stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, Inf, igg;
        kwargs = (;
            verbose_PH = false, verbose_DR = false, iterMax = 5.0e3 * nx, total_iterMax = 5.0e3 * nx,
            linear_viscosity = true, viscosity_cutoff = (-Inf, Inf),
        ),
    )
    Vz = Array(stokes.V.Vz)[2:(end - 1), 2:(end - 1), :]
    Vzc = (Vz[:, :, 1:(end - 1)] .+ Vz[:, :, 2:end]) ./ 2
    f = [sphere_fraction(x, y, z, dx) for x in xc, y in yc, z in zc]
    return (; iters.converged, V = -sum(f .* Vzc) / sum(f))
end

include("../miniapps/DYREL3D/benchmarks/burstedde/Burstedde_DYREL.jl")

@testset "DYREL analytical benchmarks 3D" begin
    nx = 24
    igg = IGG(init_global_grid(nx, nx, nx; init_MPI = !JustRelax.MPI.Initialized())...)

    @testset "Stokes' law" begin
        L, λ = 6.0, 1.0
        r = @suppress stokes_law(igg, nx, L, λ)
        @test r.converged
        # Hadamard-Rybczynski velocity times the first-order wall factor of a free-slip cube;
        # the tolerance covers the (r/L)³ wall terms and the 4-cells-per-radius discretization
        V_HR = 2 / 9 * 3 * (1 + λ) / (2 + 3λ)
        @test r.V ≈ V_HR * (1 - 3.0125 / L * (2 + 3λ) / (3 * (1 + λ))) rtol = 0.03
    end
    finalize_global_grid(; finalize_MPI = false)

    @testset "Burstedde" begin
        errors = map((8, 16)) do n
            geometry, stokes, iters = @suppress burstedde(; nx = n, ny = n, nz = n, init_MPI = false)
            @test iters.converged
            error_norms(stokes, geometry)
        end
        order = log2.(first(errors) ./ last(errors))
        # the pressure order is about 0.5 if the edge viscosity on a wall is taken from the cells next to it
        @test order[1] > 1.2
        @test all(>(1.9), order[2:end])
        @test last(errors)[1] < 7.0e-2
    end
end
