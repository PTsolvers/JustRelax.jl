push!(LOAD_PATH, "..")
@static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    using AMDGPU
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    import CUDA
end

using Test, Suppressor
using GeoParams
using JustRelax, JustRelax.JustRelax2D
using ParallelStencil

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
import JustPIC.GridGeometryUtils as GGU

const backend_JP = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    AMDGPU.ROCBackend
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    CUDA.CUDABackend
else
    JustPIC.CPU
end

# Initialize phases on the particles
function init_phases!(phase_ratios, xci, xvi, circle)
    ni = size(phase_ratios.center)

    @parallel_indices (i, j) function init_phases!(phases, xc, yc, circle)
        x, y = xc[i], yc[j]
        p = GGU.Point(x, y)
        if GGU.inside(p, circle)
            @index phases[1, i, j] = 0.0
            @index phases[2, i, j] = 1.0
        else
            @index phases[1, i, j] = 1.0
            @index phases[2, i, j] = 0.0
        end
        return nothing
    end

    @parallel (@idx ni) init_phases!(phase_ratios.center, xci..., circle)
    @parallel (@idx ni .+ 1) init_phases!(phase_ratios.vertex, xvi..., circle)
    return nothing
end

# MAIN SCRIPT --------------------------------------------------------------------
function ShearBand2D_DPCap()
    n = 32
    nx = ny = n
    init_mpi = JustRelax.MPI.Initialized() ? false : true
    igg = IGG(init_global_grid(nx, ny, 1; init_MPI = init_mpi)...)

    # Physical domain ------------------------------------
    ly = 1.0e0
    lx = ly
    ni = nx, ny
    li = lx, ly
    di = @. li / ni
    origin = 0.0, 0.0
    grid = Geometry(ni, li; origin = origin)
    (; xci, xvi) = grid

    # Physical properties ----------------
    τ_y = 1.6
    ϕ = 30
    ψ = 3                    # nonzero dilation triggers ε_vol_pl path
    C = τ_y
    η0 = 1.0
    ηi = 1.0
    G0 = 1.0
    Gi = G0 / 2.0
    εbg_x = 1.0
    εbg_y = 1.0
    η_reg = 1.0e-3
    dt = η0 / G0 / 8.0

    el_bg = ConstantElasticity(; G = G0, Kb = 4)
    el_inc = ConstantElasticity(; G = Gi, Kb = 4)
    visc_bg = LinearViscous(; η = η0)
    visc_inc = LinearViscous(; η = ηi)

    pl = DruckerPragerCap(;
        C = C / cosd(ϕ),
        ϕ = ϕ,
        η_vp = η_reg,
        Ψ = ψ,
        pT = -0.5,
    )

    rheology = (
        SetMaterialParams(;
            Phase = 1,
            Density = ConstantDensity(; ρ = 0.0),
            Gravity = ConstantGravity(; g = 0.0),
            CompositeRheology = CompositeRheology((visc_bg, el_bg, pl)),
            Elasticity = el_bg,
        ),
        SetMaterialParams(;
            Phase = 2,
            Density = ConstantDensity(; ρ = 0.0),
            Gravity = ConstantGravity(; g = 0.0),
            CompositeRheology = CompositeRheology((visc_inc, el_inc, pl)),
            Elasticity = el_inc,
        ),
    )

    phase_ratios = PhaseRatios(backend_JP, length(rheology), ni)
    radius = 0.1
    origin_c = 0.5, 0.5
    circle = GGU.Circle(origin_c, radius)
    init_phases!(phase_ratios, xci, xvi, circle)

    # STOKES ---------------------------------------------
    stokes = StokesArrays(backend, ni)
    pt_stokes = PTStokesCoeffs(li, di; ϵ_abs = 1.0e-6, ϵ_rel = 1.0e-6, CFL = 0.95 / √2.1)

    ρg = @zeros(ni...), @zeros(ni...)
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt = dt)

    compute_viscosity!(stokes, phase_ratios, args, rheology, (-Inf, Inf))

    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = true, right = true, top = true, bot = true),
        no_slip = (left = false, right = false, top = false, bot = false),
    )
    stokes.V.Vx .= PTArray(backend)([ x * εbg_x for x in xvi[1], _ in 1:(ny + 2)])
    stokes.V.Vy .= PTArray(backend)([-y * εbg_y for _ in 1:(nx + 2), y in xvi[2]])
    flow_bcs!(stokes, flow_bcs)
    update_halo!(@velocity(stokes)...)

    t, it = 0.0, 0
    local iters
    τII = similar(stokes.τ.II)

    # ~25 Maxwell-time steps are needed before τII reaches the yield envelope
    while it < 10
        iters = solve!(
            stokes,
            pt_stokes,
            grid,
            flow_bcs,
            ρg,
            phase_ratios,
            rheology,
            args,
            dt,
            igg;
            kwargs = (
                verbose = false,
                iterMax = 50.0e3,
                allow_unconverged = false,
                nout = 1.0e3,
                viscosity_cutoff = (-Inf, Inf),
            )
        )
        # τII as the stress update left it, before `tensor_invariant!` recomputes it
        # from the vertex-averaged shear stress
        copyto!(τII, stokes.τ.II)
        tensor_invariant!(stokes.ε)
        tensor_invariant!(stokes.ε_pl)
        tensor_invariant!(stokes.τ)

        it += 1
        t += dt
    end

    # Converged states satisfy F(τII, P) = η_vp λ̇ where plastic and F ≤ 0 elsewhere
    # (Popov et al., 2025, Eq. 42); both phases share `pl`.
    P, λ = Array(stokes.P), Array(stokes.λ)
    F = map(Array(τII), P) do s, p
        compute_yieldfunction(pl; P = p, τII = s, EII = 0.0, Pf = 0.0, perturbation_C = 1.0)
    end
    active = λ .> 0

    finalize_global_grid(; finalize_MPI = true)

    return (;
        iters,
        τII_max = maximum(Array(stokes.τ.II)),
        ε_pl_max = maximum(Array(stokes.ε_pl.II)),
        Pmin = minimum(Array(stokes.P)),
        Pmax = maximum(Array(stokes.P)),
        EVol_max = maximum(abs, Array(stokes.EVol_pl)),
        ε_vol_extrema = extrema(Array(stokes.ε_vol_pl)),
        n_active = count(active),
        consistency = maximum(abs, F[active] .- η_reg .* λ[active]) / C,
        F_elastic = maximum(F[.!active]) / C,
    )
end

@testset "ShearBand2D_DPCap" begin
    @suppress begin
        out = ShearBand2D_DPCap()

        @test out.iters.norm_Rx[end] < 1.0e-5
        @test out.iters.norm_Ry[end] < 1.0e-5
        @test out.iters.norm_∇V[end] < 1.0e-5
        @test isfinite(out.τII_max)
        @test out.τII_max < 2.0
        @test out.ε_pl_max > 0.0
        # Volumetric plastic strain accumulator
        @test out.EVol_max > 0.0
        # ε_vol_pl = -λ * dQ/dP; with ψ > 0, dQ/dP < 0, so ε_vol_pl ≥ 0 (dilation)
        @test out.ε_vol_extrema[1] ≥ 0.0
        @test out.ε_vol_extrema[2] > 0.0
        @test out.n_active > 0
        @test out.consistency < 1.0e-6
        @test out.F_elastic < 1.0e-6
    end
end
