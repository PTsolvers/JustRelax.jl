# Two analytical Stokes solutions with a prescribed viscosity field, solved with DYREL.
# - Layered flow: a horizontal shear flow across a viscosity step of adjustable width.
# - Viscosity grooves: a manufactured solution with narrow bands of low viscosity.
# Both follow the ASPECT benchmarks of the same name (C. Thieulot, D. May).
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

# Solves for the viscosity `η(x, y)` and the body-force term `ρg = (ρgx, ρgy)(x, y)`, with the velocity
# `(u, v)(x, y)` prescribed on every wall that is not periodic. Returns L2 errors and the fields.
function solve_prescribed(igg, ni, li, origin, η, ρg, u, v, p; periodic = false, ϵ = 1.0e-9)
    nx, ny = ni
    grid = Geometry(ni, li; origin = origin)
    (; xci, xvi) = grid
    dt = Inf
    field(f, x, y) = PTArray(backend)([f(xi, yi) for xi in Array(x), yi in Array(y)])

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

    # faces without a condition keep the velocity stored on them
    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = false, right = false, top = false, bot = false),
        no_slip = (left = false, right = false, top = false, bot = false),
        periodic = (left = periodic, right = periodic, top = false, bot = false),
    )
    stokes = StokesArrays(backend, ni, flow_bcs)
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt = dt)
    stokes.viscosity.η .= field(η, xci...)
    stokes.viscosity.ηv .= field(η, xvi...)
    ρg_c = field(ρg[1], xci...), field(ρg[2], xci...)

    Vx = [u(x, y) for x in Array(grid.xi_vel[1][1]), y in Array(grid.xi_vel[1][2])]
    Vy = [v(x, y) for x in Array(grid.xi_vel[2][1]), y in Array(grid.xi_vel[2][2])]
    if !periodic
        # the wall velocities are point values, so their net flux is not exactly zero: remove it, or
        # the incompressible problem has no solution
        dx, dy = li ./ ni
        flux = dy * sum(Vx[end, 2:(end - 1)] .- Vx[1, 2:(end - 1)]) + dx * sum(Vy[2:(end - 1), end] .- Vy[2:(end - 1), 1])
        Vy[:, end] .-= flux / li[1]
    end
    Vx[(periodic ? (:) : 2:(end - 1)), 2:(end - 1)] .= 0.0
    Vy[2:(end - 1), 2:(end - 1)] .= 0.0
    stokes.V.Vx .= PTArray(backend)(Vx)
    stokes.V.Vy .= PTArray(backend)(Vy)
    flow_bcs!(stokes, flow_bcs)
    update_halo!(@velocity(stokes)...)

    dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, dt; ϵ = ϵ)
    iters = solve_DYREL!(
        stokes, ρg_c, dyrel, flow_bcs, phase_ratios, rheology, args, grid, dt, igg;
        kwargs = (;
            verbose_PH = false,
            verbose_DR = false,
            iterMax = 5.0e3 * ny,
            total_iterMax = 5.0e3 * ny,
            linear_viscosity = true,
            update_material = false, # keep the prescribed viscosity and body force
        )
    )
    iters.converged || error("DYREL did not converge")

    Vx = Array(stokes.V.Vx)[:, 2:(end - 1)]
    Vy = Array(stokes.V.Vy)[2:(end - 1), :]
    P = Array(stokes.P)
    P_sol = Array(field(p, xci...))
    P .-= sum(P .- P_sol) / length(P) # the pressure is defined up to a constant
    L2(A, B) = sqrt(sum(abs2, A .- B) * prod(li ./ ni))
    errors = (;
        vx = L2(Vx, Array(field(u, xvi[1], xci[2]))),
        vy = L2(Vy, Array(field(v, xci[1], xvi[2]))),
        p = L2(P, P_sol),
    )
    return errors, (; Vx, Vy, P, η = Array(stokes.viscosity.η), xc = Array.(xci), xv = Array.(xvi))
end

# The viscosity changes from 1/ϵη to 1/(1 + ϵη) across y0, over a distance of about β
function layered_flow(igg; nx = 8, ny = 64, y0 = 1 / 3, β = 0.1, ϵη = 0.05)
    fluidity(x, y) = atan((y - y0) / β) / π + 1 / 2 + ϵη
    F(y) = ((y - y0) * atan((y - y0) / β) - β / 2 * log(β^2 + (y - y0)^2)) / π + (1 / 2 + ϵη) * y
    u(x, y) = (F(y) - F(-1.0)) / (F(1.0) - F(-1.0))
    zero_field(x, y) = 0.0
    return solve_prescribed(
        igg, (nx, ny), (1.0, 2.0), (0.0, -1.0), (x, y) -> 1 / fluidity(x, y),
        (zero_field, zero_field), u, zero_field, zero_field; periodic = true,
    )
end

# `L` is the side of the box; the viscosity varies between ϵη and 2 + ϵη
function viscosity_grooves(igg; nx = 64, ny = nx, L = 1.0, ϵη = 0.1)
    u(x, y) = x^3 * y + x^2 + x * y + x
    v(x, y) = -3 / 2 * x^2 * y^2 - 2 * x * y - y^2 / 2 - y
    p(x, y) = x^2 * y^2 + x * y + 5
    η(x, y) = -sin(p(x, y)) + 1 + ϵη
    # derivatives for ρg = ∇·(2ηε) - ∇p
    px(x, y) = 2x * y^2 + y
    py(x, y) = 2x^2 * y + x
    ux(x, y) = 3x^2 * y + 2x + y + 1
    γ(x, y) = x^3 + x - 3x * y^2 - 2y # ∂u/∂y + ∂v/∂x
    function ρgx(x, y)
        dη = -cos(p(x, y))
        return 2 * dη * px(x, y) * ux(x, y) + dη * py(x, y) * γ(x, y) +
            η(x, y) * (2 * (6x * y + 2) - 6x * y - 2) - px(x, y)
    end
    function ρgy(x, y)
        dη = -cos(p(x, y))
        return dη * px(x, y) * γ(x, y) - 2 * dη * py(x, y) * ux(x, y) +
            η(x, y) * (3x^2 + 1 - 3y^2 - 2 * (3x^2 + 1)) - py(x, y)
    end
    return solve_prescribed(igg, (nx, ny), (L, L), (0.0, 0.0), η, (ρgx, ρgy), u, v, p)
end

if abspath(PROGRAM_FILE) == @__FILE__
    figdir = "VariableViscosity_DYREL"
    take(figdir)
    fig = Figure(size = (1100, 450))
    for (k, (name, ni, f)) in enumerate(
            (("layered flow", (8, 64), layered_flow), ("viscosity grooves", (64, 64), viscosity_grooves))
        )
        igg = IGG(init_global_grid(ni..., 1; init_MPI = k == 1)...)
        errors, s = f(igg; nx = ni[1], ny = ni[2])
        finalize_global_grid(; finalize_MPI = false)
        println("$name: L2 errors $errors")
        ax = Axis(fig[1, 2k - 1]; title = "$name: log10(η)", xlabel = "x", ylabel = "y")
        Colorbar(fig[1, 2k], heatmap!(ax, s.xc..., log10.(s.η)))
    end
    save(joinpath(figdir, "VariableViscosity_DYREL.png"), fig)
end
