# NSinker (eight smooth, dense, viscous spheres in a no-slip unit cube) on a small grid:
# DYREL converges with the global and the local penalty, and both give the same flow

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

# the first eight sinker centers of the ASPECT NSinker material model
const centers = (
    (2.425782989e-1, 1.3469574514e-2, 3.8313885004e-1),
    (4.1465269048e-1, 6.7768972864e-2, 9.9312692973e-1),
    (4.8430804651e-1, 7.6533776604e-1, 3.1833815403e-2),
    (3.0935481671e-2, 9.3264044027e-1, 8.8787953411e-1),
    (5.9132973039e-1, 4.7877868473e-1, 8.333543366e-1),
    (1.8633519681e-1, 7.3565270739e-1, 1.1505317181e-1),
    (6.9865863058e-1, 3.5560411138e-1, 6.3830000658e-1),
    (9.0821050755e-1, 2.940004148e-1, 2.6497158886e-1),
)

@parallel_indices (i, j, k) function nsinker_fields!(η, ρgz, x, y, z, centers, R)
    χ = 1.0
    for (cx, cy, cz) in centers
        d = sqrt((x[i] - cx)^2 + (y[j] - cy)^2 + (z[k] - cz)^2)
        χ *= 1 - exp(-200 * max(0.0, d - 0.05)^2)
    end
    η[i, j, k] = (sqrt(R) - 1 / sqrt(R)) * (1 - χ) + 1 / sqrt(R)
    ρgz[i, j, k] = 10 * (1 - χ)
    return nothing
end

@parallel_indices (I...) function single_phase!(ratios)
    @index ratios[1, I...] = 1.0
    return nothing
end

function nsinker(igg, nx, R; global_penalty, anderson_PH)
    ni = nx, nx, nx
    grid = Geometry(ni, (1.0, 1.0, 1.0))
    rheology = (
        SetMaterialParams(;
            Phase = 1, Density = ConstantDensity(; ρ = 0.0), Gravity = ConstantGravity(; g = 0.0),
            CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0),)),
        ),
    )
    phase_ratios = PhaseRatios(backend_JP, 1, ni)
    for ratios in (phase_ratios.center, phase_ratios.vertex, phase_ratios.yz, phase_ratios.xz, phase_ratios.xy)
        @parallel (@idx size(ratios)) single_phase!(ratios)
    end
    stokes = StokesArrays(backend, ni)
    ρg = @zeros(ni...), @zeros(ni...), @zeros(ni...)
    @parallel (@idx ni) nsinker_fields!(stokes.viscosity.η, ρg[3], grid.xci..., centers, R)
    args = (; T = @zeros(ni .+ 1...), P = stokes.P, dt = Inf)
    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = false, right = false, top = false, bot = false, front = false, back = false),
        no_slip = (left = true, right = true, top = true, bot = true, front = true, back = true),
    )
    flow_bcs!(stokes, flow_bcs)
    update_halo!(@velocity(stokes)...)
    dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, Inf; ϵ = 1.0e-8, global_penalty)
    iters = solve_DYREL!(
        stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, Inf, igg;
        kwargs = (;
            verbose_PH = false, verbose_DR = false, anderson_PH, iterMax_DR = 4.0e3 * nx,
            total_iterMax = 4.0e3 * nx, linear_viscosity = true, update_material = false,
        ),
    )
    return iters.converged, Array(stokes.V.Vz)
end

@testset "DYREL NSinker 3D" begin
    nx = 16
    igg = IGG(init_global_grid(nx, nx, nx; init_MPI = !JustRelax.MPI.Initialized())...)
    converged_g, Vz_g = @suppress nsinker(igg, nx, 1.0e2; global_penalty = true, anderson_PH = 0)
    converged_l, Vz_l = @suppress nsinker(igg, nx, 1.0e2; global_penalty = false, anderson_PH = 3)
    @test converged_g
    @test converged_l
    @test maximum(abs, Vz_g) > 1.0e-2
    @test Vz_l ≈ Vz_g rtol = 1.0e-5
end
