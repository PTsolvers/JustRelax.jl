# Second-order convergence of the 2D Stokes solvers for a smooth viscosity that varies along the
# normal of walls with prescribed velocity, so that the shear stress on the walls matters.
# Velocity and pressure: C. R. Dohrmann and P. B. Bochev. A stabilized finite element method for
# the Stokes problem based on polynomial pressure projections. Int. J. Numer. Meth. Fluids, 2004.

push!(LOAD_PATH, "..")
@static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    using AMDGPU
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    import CUDA
end

using Test, Suppressor
using GeoParams, JustPIC
using JustRelax, JustRelax.JustRelax2D
using ParallelStencil
using Statistics: mean

const backend, backend_JP = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    @init_parallel_stencil(AMDGPU, Float64, 2)
    AMDGPUBackend, AMDGPU.ROCBackend
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    @init_parallel_stencil(CUDA, Float64, 2)
    CUDABackend, CUDA.CUDABackend
else
    @init_parallel_stencil(Threads, Float64, 2)
    CPUBackend, JustPIC.CPU
end

@parallel_indices (I...) function single_phase!(ratios)
    @index ratios[1, I...] = 1.0
    return nothing
end

const β = 10.0
logη(x, y) = 1 - β * (x * (1 - x) + y * (1 - y))
vx(x, y) = x + x^2 - 2x * y + x^3 - 3x * y^2 + x^2 * y
vy(x, y) = -y - 2x * y + y^2 - 3x^2 * y + y^3 - x * y^2
pressure(x, y) = x * y + x + y + x^3 * y^2 - 4 / 3

# ρg = ∇⋅τ - ∇P, with τxx = -τyy = 2ηE and τxy = ηS
function body_force(x, y)
    η = exp(logη(x, y))
    ηx, ηy = -β * (1 - 2x) * η, -β * (1 - 2y) * η
    E = 1 + 2x - 2y + 3x^2 - 3y^2 + 2x * y
    S = x^2 - y^2 - 2x - 2y - 12x * y
    fx = -(y + 1 + 3x^2 * y^2) + 2ηx * E + 2η * (2 + 6x + 2y) + ηy * S + η * (-2y - 2 - 12x)
    fy = -(x + 1 + 2x^3 * y) + ηx * S + η * (2x - 2 - 12y) - 2ηy * E - 2η * (-2 - 6y + 2x)
    return fx, fy
end

# L2 errors of P, Vx, Vy on n × n cells
function manufactured_errors(n, solver)
    ni, li = (n, n), (1.0, 1.0)
    igg = IGG(init_global_grid(n, n, 1; init_MPI = !JustRelax.MPI.Initialized())...)
    di = li ./ ni
    grid = Geometry(ni, li)
    xc, xv = collect.(first.((grid.xci, grid.xvi)))
    xg = [xc[1] - di[1]; xc; xc[end] + di[1]]
    dev = PTArray(backend)

    # exact velocity on the domain boundary and in the ghost cells, zero inside
    Vx, Vy = [vx(x, y) for x in xv, y in xg], [vy(x, y) for x in xg, y in xv]
    V = copy(Vx), copy(Vy)
    foreach(v -> v[2:(end - 1), 2:(end - 1)] .= 0, V)
    # the pressure has a fixed point only if the prescribed net flux is zero
    I = 2:(n + 1)
    δ = (sum(Vx[end, I]) - sum(Vx[1, I]) + sum(Vy[I, end]) - sum(Vy[I, 1])) / 4n
    V[1][1, :] .+= δ
    V[1][end, :] .-= δ
    V[2][:, 1] .+= δ
    V[2][:, end] .-= δ

    stokes = StokesArrays(backend, ni)
    copyto!(stokes.V.Vx, V[1])
    copyto!(stokes.V.Vy, V[2])
    copyto!(stokes.viscosity.η, [exp(logη(x, y)) for x in xc, y in xc])
    force = [body_force(x, y) for x in xc, y in xc]
    ρg = dev(first.(force)), dev(last.(force))
    off = (left = false, right = false, top = false, bot = false)
    flow_bcs = VelocityBoundaryConditions(; free_slip = off, no_slip = off)

    # the temperature sets the viscosity, and the density the vertical force
    rheology = (
        SetMaterialParams(;
            Phase = 1,
            Density = Vector_Density(; rho = vec(ρg[2])),
            Gravity = ConstantGravity(; g = 1.0),
            CompositeRheology = CompositeRheology((ArrheniusType(; η0 = exp(-6.0), E_η = 1.0, T_O = 0.0, T_η = 1.0),)),
        ),
    )
    T = dev([1 / (7 + logη(x, y)) for x in xg, y in xg])
    args = (; T, P = stokes.P, dt = Inf, index = dev(collect(reshape(1:prod(ni), ni))))
    phase_ratios = PhaseRatios(backend_JP, 1, ni)
    for ratios in (phase_ratios.center, phase_ratios.vertex)
        @parallel (@idx size(ratios)) single_phase!(ratios)
    end

    pt_stokes = PTStokesCoeffs(li, di; ϵ_rel = 1.0e-9, ϵ_abs = 1.0e-9, CFL = 0.9 / √2.1)
    kwargs = (; iterMax = 30.0e3, nout = 500, verbose = false, allow_unconverged = false)
    if solver === :moduli
        K, G = dev(fill(Inf, ni)), dev(fill(Inf, ni))
        solve!(stokes, pt_stokes, grid, flow_bcs, ρg, K, G, Inf, igg; kwargs)
    elseif solver === :rheology
        solve!(stokes, pt_stokes, grid, flow_bcs, ρg, phase_ratios, rheology, args, Inf, igg; kwargs)
    else
        compute_viscosity!(stokes, phase_ratios, args, rheology, (-Inf, Inf))
        dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, Inf; ϵ = 1.0e-8)
        solve_DYREL!(
            stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, Inf, igg;
            kwargs = (; iterMax = 30.0e3, nout = 100, verbose_PH = false, verbose_DR = false, allow_unconverged = false)
        )
    end
    finalize_global_grid(; finalize_MPI = false)

    L2(e) = sqrt(mean(abs2, e))
    P, P_exact = Array(stokes.P), [pressure(x, y) for x in xc, y in xc]
    return [
        L2((P .- mean(P)) .- (P_exact .- mean(P_exact))),
        L2((Array(stokes.V.Vx) .- Vx)[:, I]),
        L2((Array(stokes.V.Vy) .- Vy)[I, :]),
    ]
end

@testset "Manufactured 2D Stokes flow: $solver" for solver in (:moduli, :rheology, :DYREL)
    errors = @suppress manufactured_errors.((16, 32), solver)
    # the pressure order is about 1 if the wall viscosity is taken from the cells next to the wall
    @test all(>(1.7), log2.(errors[1] ./ errors[2]))
    @test errors[2][1] < 0.08
    @test all(<(3.0e-3), errors[2][2:3])
end
