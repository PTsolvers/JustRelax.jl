# Timing and profiling harness of the 2D DYREL stress kernel `compute_stress_DYREL!`.
#
# Run from the repository root with the main project; CUDA.jl is loaded from the default
# environment stack:
#
#   julia --startup-file=no --project=. benchmarking/stress_kernel/mwe_dyrel_stress2D.jl \
#       [--backend=CPU|CUDA] [--n=1024] [--nrep=50] [--profile] [--sass=<file>]
#
# The problem is the shear-band material of `miniapps/benchmarks/stokes2D/shear_band`: linear
# viscosity, elasticity and regularized Drucker-Prager plasticity, two phases (matrix and a
# circular inclusion of half the shear modulus) in pure shear. The cohesion is low enough for
# every cell to yield, so the plastic branch is measured everywhere. Three variants are timed:
#
#   stress              compute_stress_DYREL!            without diagnostics stores
#   stress+viscosity    compute_stress_viscosity_DYREL!  τII viscosity refresh and θc assembly
#   variational         compute_stress_DYREL! with a ϕ::RockRatio of ones (masked code path)
#
# `--profile` on CUDA runs the `stress` variant under `CUDA.@profile`. Hardware counters
# (registers, occupancy, achieved bandwidth) come from Nsight Compute on the same script:
#
#   ncu --set full -k regex:compute_stress_DYREL -c 3 julia --startup-file=no --project=. \
#       benchmarking/stress_kernel/mwe_dyrel_stress2D.jl --backend=CUDA --n=1024 --nrep=1

flag(name, default) = begin
    hits = filter(startswith("--$name="), ARGS)
    isempty(hits) ? default : split(only(hits), '='; limit = 2)[2]
end
const BACKEND = flag("backend", "CPU")
const N = parse(Int, flag("n", "1024"))
const NREP = parse(Int, flag("nrep", "50"))
const PROFILE = "--profile" in ARGS
# `--sass=<file>` writes the SASS of the `stress` kernel; the dump has to wrap its first,
# compiling, call.
const SASS = flag("sass", "")
BACKEND in ("CPU", "CUDA") || error("use --backend=CPU|CUDA, got $(repr(BACKEND))")

@static if BACKEND == "CUDA"
    using CUDA
end
using JustRelax, JustRelax.JustRelax2D, JustPIC, GeoParams, ParallelStencil

const backend = @static if BACKEND == "CUDA"
    @init_parallel_stencil(CUDA, Float64, 2)
    JustRelax.CUDABackend
else
    @init_parallel_stencil(Threads, Float64, 2)
    JustRelax.CPUBackend
end
const backend_JP = BACKEND == "CUDA" ? CUDA.CUDABackend : JustPIC.CPU
# the kernels are not exported; the CUDA ones live in the extension's dimension module
const JR2K = BACKEND == "CUDA" ? Base.get_extension(JustRelax, :JustRelaxCUDAExt).JustRelax2D : JustRelax2D
sync() = BACKEND == "CUDA" ? CUDA.synchronize() : nothing
toarr(A) = JustRelax.PTArray(backend)(A)

function shear_band_rheology()
    plasticity = DruckerPrager_regularised(; C = 0.1 / cosd(30), ϕ = 30, η_vp = 8.0e-3, Ψ = 0)
    phase(Phase, G) = let el = ConstantElasticity(; G, Kb = 4)
        SetMaterialParams(;
            Phase, Elasticity = el, CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0), el, plasticity)),
            Density = ConstantDensity(; ρ = 0.0), Gravity = ConstantGravity(; g = 0.0),
        )
    end
    return (phase(1, 1.0), phase(2, 0.5))
end

function setup(n)
    ni = (n, n)
    li = (1.0, 1.0)
    εbg, dt = 1.0, 0.25
    grid = Geometry(ni, li; origin = (0.0, 0.0))
    xc, xv = Array.(grid.xci), Array.(grid.xvi)
    inclusion = [sum(abs2, x .- 0.5) < 0.1^2 for x in Iterators.product(xc...)]
    rheology = shear_band_rheology()
    phase_ratios = PhaseRatios(backend_JP, length(rheology), ni)
    update_phase_ratios_2D!(phase_ratios, toarr.((Float64.(.!inclusion), Float64.(inclusion))), grid.xci, grid.xvi)

    stokes = StokesArrays(backend, ni)
    stokes.V.Vx .= toarr([εbg * x for x in xv[1], _ in 1:(ni[2] + 2)])
    stokes.V.Vy .= toarr([-εbg * y for _ in 1:(ni[1] + 2), y in xv[2]])
    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = true, right = true, top = true, bot = true),
        no_slip = (left = false, right = false, top = false, bot = false),
    )
    flow_bcs!(stokes, flow_bcs)
    args = (; T = toarr(zeros(ni .+ 2)), P = stokes.P, dt)
    # strain rate and viscous trial stress of the pure-shear velocity field
    stokes.ε.xx .= εbg
    stokes.ε.yy .= -εbg
    compute_viscosity!(stokes, phase_ratios, args, rheology, (-Inf, Inf))
    @. stokes.τ.xx = 2 * stokes.viscosity.η * εbg
    @. stokes.τ.yy = -stokes.τ.xx
    dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, dt)
    ϕ = RockRatio(backend, ni)
    update_rock_ratio!(ϕ, phase_ratios, 0)
    return (; stokes, dyrel, ϕ, rheology, phase_ratios, args, dt)
end

# Approximate traffic per cell of the `stress` variant: 19 fields read (old stresses, strain
# rates, pressure, plastic strain, viscosities, multipliers, two phase ratios at centers and
# vertices) and 9 written (stresses, multipliers, ΔPψ), 8 bytes each.
const BYTES_PER_CELL = 28 * 8

function bench(name, f, ncells; nrep = NREP)
    f()
    sync()
    allocs = @allocated f()
    sync()
    t = @elapsed begin
        for _ in 1:nrep
            f()
        end
        sync()
    end
    per_call = t / nrep
    gbs = ncells * BYTES_PER_CELL / per_call / 1.0e9
    println(
        rpad(name, 18), lpad(round(per_call * 1.0e3; digits = 3), 9), " ms  ",
        lpad(round(gbs; digits = 1), 7), " GB/s (approx.)  ", allocs, " bytes allocated"
    )
    return per_call
end

state = setup(N)
(; stokes, dyrel, ϕ, rheology, phase_ratios, args, dt) = state
ncells = prod(size(stokes.P))
println("backend $BACKEND, $(N)×$(N) cells, $NREP repetitions per variant")

stress() = JR2K.compute_stress_DYREL!(stokes, rheology, phase_ratios, 1.0, dt; diagnostics = Val(false))
stress_viscosity() = JR2K.compute_stress_viscosity_DYREL!(
    stokes, dyrel.P_num, dyrel.γ_eff, rheology, phase_ratios, 1.0, dt, 1.0e-2, args, (-Inf, Inf), false;
    diagnostics = Val(false),
)
variational() = JR2K.compute_stress_DYREL!(stokes, rheology, phase_ratios, ϕ, 1.0, dt; diagnostics = Val(false))

@static if BACKEND == "CUDA"
    if !isempty(SASS)
        open(SASS, "w") do io
            CUDA.@device_code_sass io = io stress()
        end
        sync()
    end
end

bench("stress", stress, ncells)
bench("stress+viscosity", stress_viscosity, ncells)
bench("variational", variational, ncells)

# the plastic branch must have been taken somewhere
any(!iszero, Array(stokes.λ)) || error("no cell yielded; the plastic branch was not measured")
all(isfinite, Array(stokes.τ.xx)) || error("non-finite stress")

@static if BACKEND == "CUDA"
    if PROFILE
        prof = CUDA.@profile begin
            for _ in 1:3
                stress()
            end
            sync()
        end
        show(stdout, MIME"text/plain"(), prof)
        println()
    end
end
