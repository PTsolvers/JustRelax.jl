# Inclusion below a curved free surface, shared by test_preconditioners.jl and
# test_preconditioners_MPI.jl. Phases: matrix, inclusion, air.
const AIR = 3

# Vertices of `n` cells on [0, 1], refined at the center; the largest cell is about `ratio` times
# wider than the smallest
refined_vertices(n, ratio) = (x = cumsum([0; [ratio^abs((2i - 1) / n - 1) for i in 1:n]]); x ./ x[end])

surface_height(x, H) = H + 0.1 * cospi(2x)

# Part of the box [a, b] × [c, d] below the surface
rock_fraction(a, b, c, d, H; m = 32) = sum(clamp((surface_height(a + (b - a) * (k - 0.5) / m, H) - c) / (d - c), 0, 1) for k in 1:m) / m

@parallel_indices (i, j) function init_surface_phases!(phases, x, y, H, x0)
    air = y[j] > surface_height(x[i], H)
    inside = (x[i] - x0)^2 + (y[j] - 0.35)^2 ≤ 0.2^2
    @index phases[1, i, j] = !air && !inside ? 1.0 : 0.0
    @index phases[2, i, j] = !air && inside ? 1.0 : 0.0
    @index phases[AIR, i, j] = air ? 1.0 : 0.0
    return nothing
end

function surface_phases(grid, ni, H; x0 = 0.5)
    phase_ratios = PhaseRatios(backend_JP, 3, ni)
    @parallel (@idx ni) init_surface_phases!(phase_ratios.center, grid.xci..., H, x0)
    @parallel (@idx ni .+ 1) init_surface_phases!(phase_ratios.vertex, grid.xvi..., H, x0)
    return phase_ratios
end

# Rock fractions of the control volumes below a surface of mean height `H`, on the grid with the global
# vertices `xv`, `yv`; `part` picks the entries of a rank out of a global array
function surface_rock_ratio(ni, xv, yv, H; part = identity)
    # edges of the staggered control volumes, which end at the domain boundary
    edges(x) = [x[1]; (x[1:(end - 1)] .+ x[2:end]) ./ 2; x[end]]
    fractions(x, y) = [rock_fraction(x[i], x[i + 1], y[j], y[j + 1], H) for i in 1:(length(x) - 1), j in 1:(length(y) - 1)]
    ϕ = RockRatio(backend, ni)
    ϕ.center .= device(part(fractions(xv, yv)))
    ϕ.Vx .= device(part(fractions(edges(xv), yv)))
    ϕ.Vy .= device(part(fractions(xv, edges(yv))))
    ϕ.vertex .= device(part(fractions(edges(xv), edges(yv))))
    return ϕ
end

surface_material(phase, creep, ρ) = SetMaterialParams(;
    Phase = phase, Density = ConstantDensity(; ρ), Gravity = ConstantGravity(; g = 1.0),
    CompositeRheology = CompositeRheology((creep, ConstantElasticity(; G = 1.0, Kb = 100.0))),
    Elasticity = ConstantElasticity(; G = 1.0, Kb = 100.0),
)
surface_rheology(matrix, inclusion) = (
    surface_material(1, matrix, 1.0), surface_material(2, inclusion, 0.5), surface_material(AIR, LinearViscous(; η = 1.0e-3), 0.0),
)

# Rise of the inclusion, centered at x = `x0`, and relaxation of the surface, whose mean height is `H`
function solve_surface(igg, ni, xv, yv; rheology, preconditioner, ϵ, dt = 0.1, steps = 2, part = identity, free_surface = true, H = 0.75, x0 = 0.5, dyrel_kwargs = (;), kwargs...)
    grid = Geometry(device, xv, yv)
    phase_ratios = surface_phases(grid, ni, H; x0)
    ϕ = surface_rock_ratio(ni, xv, yv, H; part)
    stokes = StokesArrays(backend, ni)
    ρg = @zeros(ni...), @zeros(ni...)
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt)
    flow_bcs = VelocityBoundaryConditions(; free_slip = all_sides)
    # a velocity gradient for the first viscosity of a power law
    stokes.ε.xx .= 1.0
    stokes.ε.yy .= -1.0
    viscosity_cutoff = (1.0e-3, 1.0e3)
    compute_viscosity!(stokes, phase_ratios, ϕ, args, rheology, viscosity_cutoff; air_phase = AIR)
    dyrel = DYREL(backend, stokes, rheology, phase_ratios, ϕ, grid.di, dt; ϵ, preconditioner, dyrel_kwargs...)
    η0 = Array(stokes.viscosity.η)
    iters, converged = Int[], true
    for _ in 1:steps
        out = solve_VariationalDYREL!(
            stokes, ρg, dyrel, flow_bcs, phase_ratios, ϕ, rheology, args, grid, dt, igg;
            air_phase = AIR, free_surface, viscosity_cutoff, verbose_PH = false, verbose_DR = false,
            nout = 20, rel_drop = 0.1, kwargs...,
        )
        push!(iters, out.iter)
        converged &= out.converged
    end
    # the unknowns: neither ghost values nor the extension of the velocity into the air
    rock(V, active) = Array(V)[2:(end - 1), 2:(end - 1)] .* active
    Vx = rock(stokes.V.Vx, Array(ϕ.Vx)[2:(end - 1), :] .> 0)
    Vy = rock(stokes.V.Vy, Array(ϕ.Vy)[:, 2:(end - 1)] .> 0)
    return (; iters, converged, Vx, Vy, P = Array(stokes.P), η = Array(stokes.viscosity.η), η0, dyrel)
end
