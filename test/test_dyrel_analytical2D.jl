# Analytical checks behind the benchmark pages of the manual, on small grids

push!(LOAD_PATH, "..")
@static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    using AMDGPU
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    import CUDA
end

using Test, Suppressor
using GeoParams
using JustRelax, JustRelax.JustRelax2D
using ParallelStencil, ParallelStencil.FiniteDifferences2D

const backend = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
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
const backend_JP = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    AMDGPU.ROCBackend
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    CUDA.CUDABackend
else
    JustPIC.CPU
end

material(phase, ρ, g, elements; kwargs...) = SetMaterialParams(;
    Phase = phase, Density = ConstantDensity(; ρ = ρ), Gravity = ConstantGravity(; g = g),
    CompositeRheology = CompositeRheology(elements), kwargs...,
)

function single_phase_ratios(ni)
    phase_ratios = PhaseRatios(backend_JP, 1, ni)
    phase_ratios.center.data .= 1.0
    phase_ratios.vertex.data .= 1.0
    return phase_ratios
end

solver_kwargs(nx; kwargs...) = (;
    verbose_PH = false, verbose_DR = false, iterMax = 5.0e3 * nx, total_iterMax = 5.0e3 * nx,
    linear_viscosity = true, viscosity_cutoff = (-Inf, Inf), kwargs...,
)

# Donea & Huerta (2003): manufactured body force, no slip
function donea_huerta(igg, nx)
    Vx(x, y) = x^2 * (1 - x)^2 * (2y - 6y^2 + 4y^3)
    p(x, y) = x * (1 - x) - 1 / 6
    bx(x, y) = (12 - 24y) * x^4 + (-24 + 48y) * x^3 + (-48y + 72y^2 - 48y^3 + 12) * x^2 +
        (-2 + 24y - 72y^2 + 48y^3) * x + 1 - 4y + 12y^2 - 8y^3
    by(x, y) = (8 - 48y + 48y^2) * x^3 + (-12 + 72y - 72y^2) * x^2 +
        (4 - 24y + 48y^2 - 48y^3 + 24y^4) * x - 12y^2 + 24y^3 - 12y^4

    ni = nx, nx
    grid = Geometry(ni, (1.0, 1.0); origin = (0.0, 0.0))
    (; xci, xvi) = grid
    rheology = (material(1, 0.0, 0.0, (LinearViscous(; η = 1.0),)),)
    phase_ratios = single_phase_ratios(ni)
    stokes = StokesArrays(backend, ni)
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt = Inf)
    compute_viscosity!(stokes, phase_ratios, args, rheology, (-Inf, Inf))
    # the momentum residual is ∇·τ - ∇P - ρg, so a body force b enters as ρg = -b
    ρg = map(b -> PTArray(backend)([-b(x, y) for x in xci[1], y in xci[2]]), (bx, by))
    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = false, right = false, top = false, bot = false),
        no_slip = (left = true, right = true, top = true, bot = true),
    )
    flow_bcs!(stokes, flow_bcs)
    update_halo!(@velocity(stokes)...)
    dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, Inf; ϵ = 1.0e-9)
    iters = solve_DYREL!(
        stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, Inf, igg;
        kwargs = solver_kwargs(nx; update_material = false),
    )
    L2(num, f, x, y) = sqrt(sum(abs2, num .- [f(xi, yi) for xi in x, yi in y]) / prod(ni))
    P = Array(stokes.P)
    return (;
        iters.converged,
        Vx = L2(Array(stokes.V.Vx)[:, 2:(end - 1)], Vx, xvi[1], xci[2]),
        P = L2(P .- sum(P) / length(P), p, xci...),
    )
end

# Method of manufactured solutions (Roache, 2002): variable viscosity, ∇·v = Q/dt ≠ 0, free slip
function manufactured(igg, nx)
    L = 10.0
    k = 4π / L
    aU, aW, aP, η0, aη = 4.0e-5, 5.0e-5, -3.0e3, 1.0e3, -9.0e2
    exx, eyy, exy = (2aU - aW) / 3, (2aW - aU) / 3, -(aU + aW) / 2
    vx(x, y) = aU * sin(k * x) * cos(k * y)
    vy(x, y) = aW * cos(k * x) * sin(k * y)
    p(x, y) = aP * cos(k * x) * cos(k * y)
    η(x, y) = η0 + aη * cos(k * x) * sin(k * y)
    function ρgx(x, y)
        s, c, S, C = sin(k * x), cos(k * x), sin(k * y), cos(k * y)
        ηx, ηy, ηk = -aη * k * s * S, aη * k * c * C, η(x, y) * k
        return 2k * exx * (ηx * c * C - ηk * s * C) + 2k * exy * (ηy * s * S + ηk * s * C) + aP * k * s * C
    end
    function ρgy(x, y)
        s, c, S, C = sin(k * x), cos(k * x), sin(k * y), cos(k * y)
        ηx, ηy, ηk = -aη * k * s * S, aη * k * c * C, η(x, y) * k
        return 2k * exy * (ηx * s * S + ηk * c * S) + 2k * eyy * (ηy * c * C - ηk * c * S) + aP * k * c * S
    end

    ni = nx, nx
    grid = Geometry(ni, (L, L); origin = (0.0, 0.0))
    (; xci, xvi) = grid
    field(f, x, y) = PTArray(backend)([f(xi, yi) for xi in Array(x), yi in Array(y)])
    dt = 1.0 # carries the source Q/dt; the material is viscous and incompressible
    rheology = (material(1, 0.0, 0.0, (LinearViscous(; η = 1.0),)),)
    phase_ratios = single_phase_ratios(ni)
    stokes = StokesArrays(backend, ni)
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt)
    stokes.viscosity.η .= field(η, xci...)
    stokes.viscosity.ηv .= field(η, xvi...)
    stokes.Q .= field((x, y) -> (aU + aW) * k * cos(k * x) * cos(k * y), xci...) .* dt
    ρg = field(ρgx, xci...), field(ρgy, xci...)
    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = true, right = true, top = true, bot = true),
        no_slip = (left = false, right = false, top = false, bot = false),
    )
    flow_bcs!(stokes, flow_bcs)
    update_halo!(@velocity(stokes)...)
    dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, dt; ϵ = 1.0e-9)
    iters = solve_DYREL!(
        stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, dt, igg;
        kwargs = solver_kwargs(nx; update_material = false),
    )
    rel(A, B) = sqrt(sum(abs2, A .- B) / sum(abs2, B))
    P = Array(stokes.P)
    P_sol = Array(field(p, xci...))
    return (;
        iters.converged,
        Vx = rel(Array(stokes.V.Vx)[:, 2:(end - 1)], Array(field(vx, xvi[1], xci[2]))),
        Vy = rel(Array(stokes.V.Vy)[2:(end - 1), :], Array(field(vy, xci[1], xvi[2]))),
        P = rel(P .- sum(P .- P_sol) / length(P), P_sol),
    )
end

# Ramberg (1968): velocity of a sinusoidal interface between two isoviscous layers of equal thickness
@parallel_indices (i, j) function layer_phases!(phases, x, y, dy, h, Δ, λ)
    f = clamp((y[j] + dy / 2 - h - Δ * cos(2π * x[i] / λ)) / dy, 0.0, 1.0)
    @index phases[1, i, j] = f
    @index phases[2, i, j] = 1 - f
    return nothing
end

function rayleigh_taylor(igg, nx)
    L, η, ρ1, ρ2, g, Δ = 512.0e3, 1.0e21, 3300.0, 3000.0, 10.0, 3.0e3
    λ, h = L / 2, L / 2
    ni = nx, nx
    grid = Geometry(ni, (L, L); origin = (0.0, 0.0))
    (; xci, xvi) = grid
    rheology = (material(1, ρ1, g, (LinearViscous(; η),)), material(2, ρ2, g, (LinearViscous(; η),)))
    phase_ratios = PhaseRatios(backend_JP, 2, ni)
    @parallel (@idx ni) layer_phases!(phase_ratios.center, xci..., L / nx, h, Δ, λ)
    @parallel (@idx ni .+ 1) layer_phases!(phase_ratios.vertex, xvi..., L / nx, h, Δ, λ)
    stokes = StokesArrays(backend, ni)
    ρg = @zeros(ni...), @zeros(ni...)
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt = Inf)
    compute_ρg!(ρg[2], phase_ratios, rheology, args)
    compute_viscosity!(stokes, phase_ratios, args, rheology, (-Inf, Inf))
    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = true, right = true, top = false, bot = false),
        no_slip = (left = false, right = false, top = true, bot = true),
    )
    flow_bcs!(stokes, flow_bcs)
    update_halo!(@velocity(stokes)...)
    dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, Inf; ϵ = 1.0e-8)
    iters = solve_DYREL!(
        stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, Inf, igg;
        kwargs = solver_kwargs(nx),
    )
    vy = maximum(abs, Array(stokes.V.Vy)[2:(end - 1), nx ÷ 2 + 1])
    # growth factor for equal layers, where the diagonal terms of the general expression cancel
    ϕ = 2π * h / λ
    d = cosh(2ϕ) - 1 - 2ϕ^2
    K = d / (2ϕ * (sinh(2ϕ) + 2ϕ))
    return (; iters.converged, vy, exact = K * (ρ1 - ρ2) * h * g / (2η) * Δ)
end

# Maxwell relaxation of a uniform initial stress in a closed box
function relaxation(igg, nx, dt, nsteps)
    ni = nx, nx
    grid = Geometry(ni, (1.0, 1.0); origin = (0.0, 0.0))
    el = ConstantElasticity(; G = 1.0, ν = 0.49)
    rheology = (material(1, 0.0, 0.0, (LinearViscous(; η = 1.0), el); Elasticity = el),)
    phase_ratios = single_phase_ratios(ni)
    stokes = StokesArrays(backend, ni)
    ρg = @zeros(ni...), @zeros(ni...)
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt = dt)
    compute_viscosity!(stokes, phase_ratios, args, rheology, (-Inf, Inf))
    for τ in (stokes.τ, stokes.τ_o)
        foreach(A -> fill!(A, 1.0), (τ.xx, τ.xx_v))
        foreach(A -> fill!(A, -1.0), (τ.yy, τ.yy_v))
    end
    flow_bcs = VelocityBoundaryConditions(; free_slip = (left = true, right = true, top = true, bot = true))
    flow_bcs!(stokes, flow_bcs)
    dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, dt; ϵ = 1.0e-8)
    for _ in 1:nsteps
        solve_DYREL!(
            stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, dt, igg;
            kwargs = solver_kwargs(nx),
        )
    end
    return extrema(Array(stokes.τ.xx))
end

# Homogeneous simple shear, periodic in x, past the Drucker-Prager yield stress τy
function simple_shear(igg, nx, dt, nsteps; τy = 1.6, η_vp = 1.0e-2)
    ni = nx, nx
    grid = Geometry(ni, (1.0, 1.0); origin = (0.0, 0.0))
    el = ConstantElasticity(; G = 1.0, Kb = 5.0)
    pl = DruckerPrager_regularised(; C = τy / cosd(30), ϕ = 30, η_vp, Ψ = 0)
    rheology = (material(1, 0.0, 0.0, (LinearViscous(; η = 1.0), el, pl); Elasticity = el),)
    phase_ratios = single_phase_ratios(ni)
    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = false, right = false, top = false, bot = false),
        no_slip = (left = false, right = false, top = false, bot = false),
        periodic = (left = true, right = true, top = false, bot = false),
    )
    stokes = StokesArrays(backend, ni, flow_bcs)
    ρg = @zeros(ni...), @zeros(ni...)
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt = dt)
    compute_viscosity!(stokes, phase_ratios, args, rheology, (-Inf, Inf))
    # the top and bottom rows carry no condition, so the plate velocity stored there persists
    stokes.V.Vx .= PTArray(backend)([2 * (y - 0.5) for _ in 1:(nx + 1), y in Array(grid.xi_vel[1][2])])
    @views stokes.V.Vx[:, 2:(end - 1)] .= 0.0
    flow_bcs!(stokes, flow_bcs)
    update_halo!(@velocity(stokes)...)
    dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, dt; ϵ = 1.0e-6)
    τxy = Float64[]
    for _ in 1:nsteps
        solve_DYREL!(
            stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, dt, igg;
            kwargs = solver_kwargs(
                nx; λ_relaxation_PH = 1, λ_relaxation_DR = 1, viscosity_relaxation = 1, rel_drop = 1.0e-2
            ),
        )
        push!(τxy, maximum(Array(stokes.τ.xy)))
    end
    return τxy
end

# Power-law channel flow along x, driven by a unit body force; `m` is the stress exponent
function channel_flow(igg, nx, ny; m = 3, η0 = 0.25)
    ni = nx, ny
    grid = Geometry(ni, (1.0, 1.0); origin = (0.0, 0.0))
    rheology = (material(1, 0.0, 0.0, (PowerlawViscous(; η0, n = 1 / m, ε0 = 1.0),)),)
    phase_ratios = single_phase_ratios(ni)
    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = false, right = false, top = false, bot = false),
        no_slip = (left = false, right = false, top = true, bot = true),
        periodic = (left = true, right = true, top = false, bot = false),
    )
    stokes = StokesArrays(backend, ni, flow_bcs)
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt = Inf)
    ρg = @zeros(ni...), @zeros(ni...)
    fill!(ρg[1], -1.0)
    solution(y, m) = 2 * (1 / η0)^m / (m + 1) * (0.5^(m + 1) - abs(y - 0.5)^(m + 1))
    y = Array(grid.xi_vel[1][2])
    stokes.V.Vx .= PTArray(backend)([solution(yi, 1) for _ in 1:(nx + 1), yi in y])
    flow_bcs!(stokes, flow_bcs)
    update_halo!(@velocity(stokes)...)
    fill!(stokes.ε.xy, 1.0)
    viscosity_cutoff = (-Inf, 1.0e3)
    compute_viscosity!(stokes, phase_ratios, args, rheology, viscosity_cutoff)
    dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, Inf; ϵ = 1.0e-8)
    iters = solve_DYREL!(
        stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, Inf, igg;
        kwargs = (;
            verbose_PH = false, verbose_DR = false, iterMax = 4.0e5, total_iterMax = 4.0e5,
            viscosity_relaxation = 1.0e-1, viscosity_cutoff, update_material = false,
        ),
    )
    sol = [solution(yi, m) for yi in y[2:(end - 1)]]
    Vx = Array(stokes.V.Vx)[1, 2:(end - 1)]
    return (; iters.converged, err = sqrt(sum(abs2, Vx .- sol) / sum(abs2, sol)))
end

# Marginal convection mode in a square free-slip box: growth rate in units of κ/h²
@parallel_indices (i, j) function conductive_T!(T, x, y, amplitude)
    T[i + 1, j + 1] = 1 - y[j] + amplitude * cos(π * x[i]) * sin(π * y[j])
    return nothing
end

function convection_onset(igg, nx, Ra, dt, nsteps)
    ni = nx, nx
    li = 1.0, 1.0
    di = li ./ ni
    grid = Geometry(ni, li; origin = (0.0, 0.0))
    rheology = (
        SetMaterialParams(;
            Phase = 1, Density = PT_Density(; ρ0 = 1.0, T0 = 0.0, α = 1.0e-2, β = 0.0),
            HeatCapacity = ConstantHeatCapacity(; Cp = 1.0), Conductivity = ConstantConductivity(; k = 1.0),
            CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0),)),
            Gravity = ConstantGravity(; g = 1.0e2 * Ra),
        ),
    )
    phase_ratios = PhaseRatios(backend_JP, 1, ni)
    foreach(f -> fill!(getfield(phase_ratios, f).data, 1.0), fieldnames(typeof(phase_ratios)))
    thermal = ThermalArrays(backend, ni)
    thermal_bc = TemperatureBoundaryConditions(;
        no_flux = (left = true, right = true, top = false, bot = false),
        constant_value = (left = false, right = false, top = 0.0, bot = 1.0),
    )
    @parallel (@idx ni) conductive_T!(thermal.T, grid.xci..., 1.0e-2)
    thermal_bcs!(thermal, thermal_bc)
    stokes = StokesArrays(backend, ni)
    ρg = @zeros(ni...), @zeros(ni...)
    args = (; T = thermal.T, P = stokes.P, dt = Inf)
    compute_viscosity!(stokes, phase_ratios, args, rheology, (-Inf, Inf))
    flow_bcs = VelocityBoundaryConditions(; free_slip = (left = true, right = true, top = true, bot = true))
    flow_bcs!(stokes, flow_bcs)
    dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, Inf; ϵ = 1.0e-8)
    pt_thermal = PTThermalCoeffs(backend, rheology, phase_ratios, args, dt, ni, di, li; ϵ = 1.0e-8, CFL = 0.5 / √2.1)
    weno = WENO5(backend, Val(2), ni .+ 1)
    T, Vx, Vy = @zeros(ni...), @zeros(ni...), @zeros(ni...)
    Vrms = Float64[]
    for it in 0:nsteps
        compute_ρg!(ρg[2], phase_ratios, rheology, args)
        solve_DYREL!(
            stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, Inf, igg;
            kwargs = solver_kwargs(nx),
        )
        @views @. Vx = (stokes.V.Vx[1:(end - 1), 2:(end - 1)] + stokes.V.Vx[2:end, 2:(end - 1)]) / 2
        @views @. Vy = (stokes.V.Vy[2:(end - 1), 1:(end - 1)] + stokes.V.Vy[2:(end - 1), 2:end]) / 2
        push!(Vrms, sqrt(sum(abs2, Vx) + sum(abs2, Vy)))
        it == nsteps && break
        heatdiffusion_PT!(
            thermal, pt_thermal, thermal_bc, rheology, args, dt, grid;
            kwargs = (; igg, phase = phase_ratios, iterMax = 50.0e3, nout = 10, verbose = false),
        )
        T .= @view(thermal.T[2:(end - 1), 2:(end - 1)])
        WENO_advection!(T, (Vx, Vy), weno, di, dt)
        @views thermal.T[2:(end - 1), 2:(end - 1)] .= T
        thermal_bcs!(thermal, thermal_bc)
    end
    return log(Vrms[end] / Vrms[1]) / (nsteps * dt)
end

@testset "DYREL analytical benchmarks 2D" begin
    nx = 32
    igg = IGG(init_global_grid(nx, nx, 1; init_MPI = !JustRelax.MPI.Initialized())...)

    @testset "Donea & Huerta" begin
        e = @suppress donea_huerta(igg, nx)
        # discretization error at 32², second order in the cell size
        @test e.converged
        @test e.Vx < 4.0e-5
        @test e.P < 2.0e-4
    end

    @testset "manufactured solution" begin
        e = @suppress manufactured(igg, nx)
        # relative L2 errors at 32² (vx 8.4e-3, vy 9.1e-3, P 1.3e-2), second order in the cell size
        @test e.converged
        @test e.Vx < 1.0e-2
        @test e.Vy < 1.0e-2
        @test e.P < 1.5e-2
    end

    @testset "Rayleigh-Taylor growth" begin
        r = @suppress rayleigh_taylor(igg, nx)
        @test r.converged
        @test r.vy ≈ r.exact rtol = 0.05
    end

    @testset "power-law channel flow" begin
        r = @suppress channel_flow(igg, nx, nx)
        @test r.converged
        @test r.err < 1.0e-2
    end

    # both checks use the implicit-Euler value of the Maxwell model, which the solver reproduces
    # without a time-discretisation error
    @testset "Maxwell relaxation" begin
        dt, nsteps = 0.1, 10
        τ = @suppress relaxation(igg, nx, dt, nsteps)
        @test all(≈((1 + dt)^-nsteps; rtol = 1.0e-5), τ)
    end

    @testset "simple shear with yielding" begin
        dt = 1 / 12
        τ = @suppress simple_shear(igg, nx, dt, 30)
        @test τ[10] ≈ 2 * (1 - (1 + dt)^-10) rtol = 1.0e-5
        # plateau from the balance of viscous and regularised plastic strain rates
        @test τ[end] ≈ (2 + 1.6 / 1.0e-2) / (1 + 1 / 1.0e-2) rtol = 1.0e-5
    end

    @testset "onset of convection" begin
        # linear stability: σ = 2π²(Ra / Ra_c - 1), with Ra_c = 8π⁴ for aspect ratio 1
        for r in (0.8, 1.2)
            σ = @suppress convection_onset(igg, nx, r * 8π^4, 2.5e-4, 10)
            @test σ ≈ 2π^2 * (r - 1) rtol = 0.05
        end
    end
end
