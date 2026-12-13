push!(LOAD_PATH, "..")
ENV["JULIA_JUSTRELAX_BACKEND"] = "asd"
@static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    using AMDGPU
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    import CUDA
end

using Test #, Suppressor
using GeoParams
using JustRelax, JustRelax.JustRelax2D
using ParallelStencil, ParallelStencil.FiniteDifferences2D

const backend_JR = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    @init_parallel_stencil(AMDGPU, Float64, 2)
    AMDGPUBackend
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    @init_parallel_stencil(CUDA, Float64, 2)
    CUDABackend
else
    @init_parallel_stencil(Threads, Float64, 2)
    CPUBackend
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


import ParallelStencil.INDICES
const idx_j = INDICES[2]
macro all_j(A)
    return esc(:($A[$idx_j]))
end

@parallel function init_P!(P, ρg, z)
    @all(P) = abs(@all(ρg) * @all_j(z)) * <(@all_j(z), 0.0)
    return nothing
end

# deterministic, grid-based phase init: sticky-air layer on top, plume anomaly, mantle elsewhere
function init_phases!(phase_ratios, xci, xvi)
    ni = size(phase_ratios.center)
    circle = GGU.Circle((250.0e3, 250.0e3), 100.0e3)   # (x, depth)

    @parallel_indices (i, j) function _init!(phases, xc, yc, circle)
        x = xc[i]
        depth = -yc[j]
        ph = 2  # mantle
        if 0.0e0 ≤ depth ≤ 100.0e3
            ph = 1  # air
        elseif GGU.inside(GGU.Point(x, depth), circle)
            ph = 3  # plume
        end
        for k in 1:3
            @index phases[k, i, j] = (k == ph) ? 1.0 : 0.0
        end
        return nothing
    end

    @parallel (@idx ni) _init!(phase_ratios.center, xci..., circle)
    @parallel (@idx ni .+ 1) _init!(phase_ratios.vertex, xvi..., circle)
    @parallel (@idx size(phase_ratios.Vx)) _init!(phase_ratios.Vx, xvi[1], xci[2], circle)
    @parallel (@idx size(phase_ratios.Vy)) _init!(phase_ratios.Vy, xci[1], xvi[2], circle)
    return nothing
end

function PlumeFreeSurface_DYREL(igg, nx, ny; free_surface = false, nsolves = 1, variational = true, anderson_PH = 0)
    # Physical domain ------------------------------------
    thick_air = 100.0e3
    ly = 400.0e3 + thick_air
    lx = 500.0e3
    ni = nx, ny
    li = lx, ly
    di = @. li / ni
    origin = 0.0, -ly
    grid = Geometry(ni, li; origin = origin)
    (; xci, xvi) = grid

    # Physical properties using GeoParams ----------------
    rheology = (
        SetMaterialParams(;
            Phase = 1, Density = ConstantDensity(; ρ = 1.0e1),
            CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0e17),)),
            Gravity = ConstantGravity(; g = 9.81),
        ),
        SetMaterialParams(;
            Phase = 2, Density = ConstantDensity(; ρ = 3.3e3),
            CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0e21),)),
            Gravity = ConstantGravity(; g = 9.81),
        ),
        SetMaterialParams(;
            Phase = 3, Density = ConstantDensity(; ρ = 3.2e3),
            CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0e20),)),
            Gravity = ConstantGravity(; g = 9.81),
        ),
    )

    viscosity_cutoff = (1.0e16, 1.0e24)

    # Phase ratios + rock ratio (deterministic) ----------
    phase_ratios = PhaseRatios(backend_JP, length(rheology), ni)
    init_phases!(phase_ratios, xci, xvi)
    air_phase = 1
    ϕ = RockRatio(backend_JR, ni)
    update_rock_ratio!(ϕ, phase_ratios, air_phase)

    # STOKES ---------------------------------------------
    stokes = StokesArrays(backend_JR, ni)
    thermal = ThermalArrays(backend_JR, ni)

    ρg = @zeros(ni...), @zeros(ni...)
    args = (; T = thermal.T, P = stokes.P, dt = Inf)
    compute_ρg!(ρg[2], phase_ratios, rheology, (T = thermal.T, P = stokes.P))
    @parallel init_P!(stokes.P, ρg[2], xci[2])
    compute_viscosity!(stokes, phase_ratios, args, rheology, viscosity_cutoff; air_phase = air_phase)

    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = true, right = true, top = true, bot = true),
        free_surface = false,
    )

    dt = 1.0e3 * (3600 * 24 * 365.25)
    dyrel = if variational
        DYREL(backend_JR, stokes, rheology, phase_ratios, ϕ, grid.di, dt; ϵ = 1.0e-6)
    else
        DYREL(backend_JR, stokes, rheology, phase_ratios, grid.di, dt; ϵ = 1.0e-6)
    end

    local iters
    for _ in 1:nsolves
        common_kwargs = (;
            verbose_PH = false,
            verbose_DR = false,
            iterMax = 100.0e3,
            nout = 50,
            rel_drop = 1.0e-2,
            λ_relaxation_PH = 1,
            λ_relaxation_DR = 1,
            viscosity_relaxation = 1.0e-2,
            linear_viscosity = true,
            free_surface = free_surface,
            viscosity_cutoff = viscosity_cutoff,
            anderson_PH,
        )
        iters = if variational
            solve_VariationalDYREL!(
                stokes,
                ρg,
                dyrel,
                flow_bcs,
                phase_ratios,
                ϕ,
                rheology,
                args,
                grid,
                dt,
                igg;
                kwargs = (;
                    air_phase = air_phase,
                    common_kwargs...,
                ),
            )
        else
            solve_DYREL!(
                stokes,
                ρg,
                dyrel,
                flow_bcs,
                phase_ratios,
                rheology,
                args,
                grid,
                dt,
                igg;
                kwargs = common_kwargs,
            )
        end
    end

    maxVx = maximum(abs, Array(stokes.V.Vx))
    maxVy = maximum(abs, Array(stokes.V.Vy))
    allfinite = all(isfinite, Array(stokes.P)) &&
        all(isfinite, Array(stokes.V.Vx)) &&
        all(isfinite, Array(stokes.V.Vy))
    return iters, maxVx, maxVy, allfinite
end

@testset "PlumeFreeSurface DYREL (variational)" begin
    # @suppress begin
    nx = ny = 40
    init_mpi = JustRelax.MPI.Initialized() ? false : true
    igg = IGG(init_global_grid(nx, ny, 1; init_MPI = init_mpi)...)

    # --- free_surface = false (instantaneous Stokes solve from rest) ---
    iters, maxVx, maxVy, allfinite = PlumeFreeSurface_DYREL(igg, nx, ny)
    @test allfinite
    @test maxVy ≈ 5.6249825376420955e-9 rtol = 1.0e-6
    @test maxVx ≈ 2.2429260325015676e-9 rtol = 1.0e-6
    @test maxVy > maxVx

    # reference maxima from solves converged to ϵ = 1e-10; the plain update above meets them too
    _, maxVx_aa, maxVy_aa, allfinite_aa = PlumeFreeSurface_DYREL(igg, nx, ny; anderson_PH = 3)
    @test allfinite_aa
    @test maxVy_aa ≈ 5.623336468404699e-9 rtol = 5.0e-3
    @test maxVx_aa ≈ 2.2429370294684706e-9 rtol = 5.0e-3


    iters_air, _, maxVy_air, allfinite_air = PlumeFreeSurface_DYREL(igg, nx, ny; variational = false)
    @test allfinite_air
    @test iters_air.converged
    @test iters.iter <= 1.25 * iters_air.err_evo_it[end]
    # the sticky-air layer resists the surface, so the free surface must move at least as fast
    @test maxVy >= maxVy_air

    # --- free_surface = true (stabilization term active on the 2nd solve, Vy ≠ 0) ---
    iters_fs, maxVx_fs, maxVy_fs, allfinite_fs = PlumeFreeSurface_DYREL(igg, nx, ny; free_surface = true, nsolves = 2)
    @test allfinite_fs
    @test iters_fs.converged
    @test maxVy_fs ≈ 5.285627331051875e-9 rtol = 1.0e-2
    @test !isapprox(maxVy_fs, 9.6799854388711294e-9; rtol = 5.0e-4)

    iters_fs_aa, _, maxVy_fs_aa, allfinite_fs_aa = PlumeFreeSurface_DYREL(igg, nx, ny; free_surface = true, nsolves = 2, anderson_PH = 3)
    @test allfinite_fs_aa
    @test iters_fs_aa.converged
    @test maxVy_fs_aa ≈ 5.2845005685903634e-9 rtol = 5.0e-3

    # finalize_global_grid(; finalize_MPI = true)
    # end
end
