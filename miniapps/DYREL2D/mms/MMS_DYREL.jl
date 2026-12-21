# Method of manufactured solutions (Roache, 2002) solved with DYREL: Stokes flow on [0, 10]²
# with variable viscosity and a velocity field that is not divergence-free. With k = 4π/10,
#   vx = 4e-5 sin(kx) cos(ky),  vy = 5e-5 cos(kx) sin(ky),  P = -3e3 cos(kx) cos(ky),
#   η = 1e3 - 9e2 cos(kx) sin(ky).
# The momentum source enters as ρg and the divergence of v as the volumetric source Q/dt.
# Run with `julia --project=miniapps --startup-file=no <this file>`.
# Select the backend with ENV["JULIA_JUSTRELAX_BACKEND"] (CPU, CUDA or AMDGPU).

const backend_name = get(ENV, "JULIA_JUSTRELAX_BACKEND", "CPU")
@static if backend_name == "CUDA"
    using CUDA
elseif backend_name == "AMDGPU"
    using AMDGPU
end

using JustRelax, JustRelax.JustRelax2D

const backend = @static if backend_name == "CUDA"
    JustRelax.CUDABackend # Options: CPUBackend, CUDABackend, AMDGPUBackend
elseif backend_name == "AMDGPU"
    JustRelax.AMDGPUBackend
else
    JustRelax.CPUBackend
end

using ParallelStencil, ParallelStencil.FiniteDifferences2D

@static if backend_name == "CUDA"
    @init_parallel_stencil(CUDA, Float64, 2)
elseif backend_name == "AMDGPU"
    @init_parallel_stencil(AMDGPU, Float64, 2)
else
    @init_parallel_stencil(Threads, Float64, 2)
end

using JustPIC
const backend_JP = @static if backend_name == "CUDA"
    CUDA.CUDABackend
elseif backend_name == "AMDGPU"
    AMDGPU.ROCBackend
else
    JustPIC.CPU
end

using GeoParams, CairoMakie

const k = 4π / 10
mms_vx(x, y) = 4.0e-5 * sin(k * x) * cos(k * y)
mms_vy(x, y) = 5.0e-5 * cos(k * x) * sin(k * y)
mms_p(x, y) = -3.0e3 * cos(k * x) * cos(k * y)
mms_η(x, y) = 1.0e3 - 9.0e2 * cos(k * x) * sin(k * y)
mms_∇v(x, y) = 9.0e-5 * k * cos(k * x) * cos(k * y)
# ρg = ∇·(2ηε̇) - ∇P with the deviatoric ε̇xx = ∂x vx - ∇·v/3; ε̇ = k (exx cC, eyy cC, exy sS)
const exx, eyy, exy = 1.0e-5, 2.0e-5, -4.5e-5
function mms_ρgx(x, y)
    s, c, S, C = sin(k * x), cos(k * x), sin(k * y), cos(k * y)
    ηx, ηy, ηk = 9.0e2 * k * s * S, -9.0e2 * k * c * C, mms_η(x, y) * k
    return 2k * exx * (ηx * c * C - ηk * s * C) + 2k * exy * (ηy * s * S + ηk * s * C) - 3.0e3 * k * s * C
end
function mms_ρgy(x, y)
    s, c, S, C = sin(k * x), cos(k * x), sin(k * y), cos(k * y)
    ηx, ηy, ηk = 9.0e2 * k * s * S, -9.0e2 * k * c * C, mms_η(x, y) * k
    return 2k * exy * (ηx * s * S + ηk * c * S) + 2k * eyy * (ηy * c * C - ηk * c * S) - 3.0e3 * k * c * S
end

function main(igg; nx = 64, ny = nx, figdir = "MMS_DYREL")
    ni = nx, ny
    grid = Geometry(ni, (10.0, 10.0); origin = (0.0, 0.0))
    (; xci, xvi) = grid
    field(f, x, y) = PTArray(backend)([f(xi, yi) for xi in Array(x), yi in Array(y)])
    dt = 1.0 # carries the source Q/dt; the material is viscous and incompressible

    rheology = (
        SetMaterialParams(;
            Phase = 1,
            Density = ConstantDensity(; ρ = 0.0),
            Gravity = ConstantGravity(; g = 0.0),
            CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0),)),
        ),
    )
    phase_ratios = PhaseRatios(backend_JP, length(rheology), ni)
    phase_ratios.center.data .= 1.0
    phase_ratios.vertex.data .= 1.0

    stokes = StokesArrays(backend, ni)
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt)
    stokes.viscosity.η .= field(mms_η, xci...)
    stokes.viscosity.ηv .= field(mms_η, xvi...)
    stokes.Q .= field(mms_∇v, xci...) .* dt
    ρg = field(mms_ρgx, xci...), field(mms_ρgy, xci...)

    # the exact normal velocity and shear stress vanish on every wall
    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = true, right = true, top = true, bot = true),
        no_slip = (left = false, right = false, top = false, bot = false),
    )
    flow_bcs!(stokes, flow_bcs)
    update_halo!(@velocity(stokes)...)

    dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, dt; ϵ = 1.0e-9)
    iters = solve_DYREL!(
        stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, dt, igg;
        kwargs = (;
            verbose_PH = false,
            verbose_DR = false,
            iterMax = 5.0e3 * nx,
            total_iterMax = 5.0e3 * nx,
            linear_viscosity = true,
            update_material = false, # keep the prescribed viscosity and body force
        )
    )

    # relative L2 errors on the staggered nodes; P is defined up to a constant
    Vx = Array(stokes.V.Vx)[:, 2:(end - 1)]
    Vy = Array(stokes.V.Vy)[2:(end - 1), :]
    P = Array(stokes.P)
    P_sol = Array(field(mms_p, xci...))
    P .-= sum(P .- P_sol) / length(P)
    rel(A, B) = sqrt(sum(abs2, A .- B) / sum(abs2, B))
    errors = (
        vx = rel(Vx, Array(field(mms_vx, xvi[1], xci[2]))),
        vy = rel(Vy, Array(field(mms_vy, xci[1], xvi[2]))),
        p = rel(P, P_sol),
    )
    println("relative L2 errors: $errors, $(iters.iter) iterations")

    take(figdir)
    fig = Figure(size = (900, 800))
    panels = ((Vx, xvi[1], xci[2], "Vx"), (Vy, xci[1], xvi[2], "Vy"), (P, xci..., "P"), (Array(stokes.viscosity.η), xci..., "η"))
    for (n, (A, x, y, title)) in enumerate(panels)
        row, col = fldmod1(n, 2)
        ax = Axis(fig[row, 2col - 1]; aspect = 1, title)
        Colorbar(fig[row, 2col], heatmap!(ax, Array(x), Array(y), A; colormap = :vik))
    end
    save(joinpath(figdir, "MMS_DYREL.png"), fig)

    return errors, iters, fig
end

if abspath(PROGRAM_FILE) == @__FILE__
    nx = ny = 64
    igg = IGG(init_global_grid(nx, ny, 1; init_MPI = true)...)
    main(igg; nx, ny)
end
