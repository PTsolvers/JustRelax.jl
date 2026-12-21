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
function ShearBand2D_DPCap_DYREL(; variational = false)
    n = 32
    nx = ny = n
    init_mpi = JustRelax.MPI.Initialized() ? false : true
    igg = IGG(init_global_grid(nx, ny, 1; init_MPI = init_mpi)...)

    # Physical domain ------------------------------------
    ly = 1.0e0
    lx = ly
    ni = nx, ny
    li = lx, ly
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

    # the variational solver takes a rock ratio, here without air
    rock = if variational
        ϕ_rock = RockRatio(backend, ni)
        update_rock_ratio!(ϕ_rock, phase_ratios, 0)
        (ϕ_rock,)
    else
        ()
    end
    solver! = variational ? solve_VariationalDYREL! : solve_DYREL!
    dyrel = DYREL(backend, stokes, rheology, phase_ratios, rock..., grid.di, dt; ϵ = 1.0e-6)

    t, it = 0.0, 0
    local iters
    total_iter = 0

    # ~25 Maxwell-time steps are needed before τII reaches the yield envelope
    while it < 10
        iters = solver!(
            stokes,
            ρg,
            dyrel,
            flow_bcs,
            phase_ratios,
            rock...,
            rheology,
            args,
            grid,
            dt,
            igg;
            kwargs = (;
                verbose_PH = false,
                verbose_DR = false,
                iterMax = 50.0e3,
                nout = 10,
                rel_drop = 1.0e-2,
                λ_relaxation_PH = 1.0,
                λ_relaxation_DR = 0.2,
                viscosity_relaxation = 1,
                linear_viscosity = true,
                viscosity_cutoff = (-Inf, Inf),
            )
        )
        total_iter += iters.iter
        tensor_invariant!(stokes.ε)
        tensor_invariant!(stokes.ε_pl)
        tensor_invariant!(stokes.τ)

        it += 1
        t += dt
    end

    finalize_global_grid(; finalize_MPI = false)

    return (;
        iters, total_iter,
        τII_max = maximum(Array(stokes.τ.II)),
        ε_pl_max = maximum(Array(stokes.ε_pl.II)),
        Pmin = minimum(Array(stokes.P)),
        Pmax = maximum(Array(stokes.P)),
        EVol_max = maximum(abs, Array(stokes.EVol_pl)),
        ε_vol_extrema = extrema(Array(stokes.ε_vol_pl)),
    )
end

@testset "ShearBand2D_DPCap_DYREL (variational = $variational)" for variational in (false, true)
    @suppress begin
        out = ShearBand2D_DPCap_DYREL(; variational)

        # Outer (Powell–Hestenes) loop reached the requested tolerance
        @test out.iters.converged
        # with the cap evaluated at the pressure of the previous pass this takes about 14000
        @test out.total_iter < 4000
        @test isfinite(out.τII_max)
        @test out.τII_max < 2.0
        @test out.ε_pl_max > 0.0
        # Volumetric plastic strain accumulator
        @test out.EVol_max > 0.0
        # ε_vol_pl = -λ * dQ/dP; with ψ > 0, dQ/dP < 0, so ε_vol_pl ≥ 0 (dilation)
        @test out.ε_vol_extrema[1] ≥ 0.0
        @test out.ε_vol_extrema[2] > 0.0
    end
end
