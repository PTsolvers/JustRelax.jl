# Setups to test the penalty modes of `DYREL`, shared by test_dyrel_penalty.jl and test_dyrel_penalty_MPI.jl

# Viscosity `η_γ` of `BoundedPenalty` from host arrays: `rock` and `rock_v` mark the cells and vertices in the rock
function bounded_penalty_viscosity(η, ηv, rock, rock_v)
    finite = η[rock .& isfinite.(η)]
    A, H = sum(finite) / length(finite), length(finite) / sum(inv, finite)
    return map(CartesianIndices(η)) do I
        corners = [J for J in I:(I + CartesianIndex(1, 1)) if rock_v[J]]
        min(A, max(30 * max(η[I], maximum(ηv[corners]; init = 0.0)), 10 * H))
    end
end

weak_inclusion(x, y) = (x - 0.41)^2 + (y - 0.56)^2 ≤ 0.2^2
right_half(x, y) = x > 0.5

@parallel_indices (i, j) function init_two_phases!(phases, x, y, inside)
    @index phases[1, i, j] = inside(x[i], y[j]) ? 0.0 : 1.0
    @index phases[2, i, j] = inside(x[i], y[j]) ? 1.0 : 0.0
    return nothing
end

# Pure shear with the buoyancy of the temperature sin(πy)cos(πx); phase 2 fills `inside`
function solve_two_phases(igg, ni, inside, creep; preconditioner, dyrel_kwargs = (;), dt = 1.0, elasticity = (), steps = 1, xvi = nothing, kwargs...)
    grid = isnothing(xvi) ? Geometry(ni, (1.0, 1.0)) : Geometry(PTArray(backend), xvi...)
    rheology = ntuple(Val(2)) do i
        SetMaterialParams(;
            Phase = i, Density = PT_Density(; ρ0 = 1.0, α = 1.0, β = 0.0, T0 = 0.0, P0 = 0.0), Gravity = ConstantGravity(; g = 10.0),
            CompositeRheology = CompositeRheology((creep[i], elasticity...)),
        )
    end
    phase_ratios = PhaseRatios(backend_JP, 2, ni)
    @parallel (@idx ni) init_two_phases!(phase_ratios.center, grid.xci..., inside)
    @parallel (@idx ni .+ 1) init_two_phases!(phase_ratios.vertex, grid.xvi..., inside)
    stokes = StokesArrays(backend, ni)
    ρg = @zeros(ni...), @zeros(ni...)
    (xc, yc), (xv, yv) = map(Array ∘ collect, grid.xci), map(Array ∘ collect, grid.xvi)
    T = zeros(ni .+ 2)
    T[2:(end - 1), 2:(end - 1)] .= sinpi.(yc') .* cospi.(xc)
    args = (; T = PTArray(backend)(T), P = stokes.P, dt)
    flow_bcs = VelocityBoundaryConditions(; free_slip = (left = true, right = true, top = true, bot = true))
    stokes.V.Vx .= PTArray(backend)([x - 0.5 for x in xv, _ in 1:(ni[2] + 2)])
    stokes.V.Vy .= PTArray(backend)([0.5 - y for _ in 1:(ni[1] + 2), y in yv])
    # a velocity gradient for the first viscosity of a power law
    stokes.ε.xx .= 1.0
    stokes.ε.yy .= -1.0
    compute_viscosity!(stokes, phase_ratios, args, rheology, (1.0e-3, 1.0e3))
    flow_bcs!(stokes, flow_bcs)
    dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, dt; ϵ = 1.0e-6, preconditioner, dyrel_kwargs...)
    iters, converged = Int[], true
    for _ in 1:steps
        out = @suppress solve_DYREL!(
            stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, dt, igg;
            verbose_PH = false, verbose_DR = false, viscosity_cutoff = (1.0e-3, 1.0e3), nout = 20, rel_drop = 0.1,
            iterMax = 5.0e4, total_iterMax = 5.0e4, kwargs...,
        )
        push!(iters, out.iter)
        converged &= out.converged
    end
    return (; iters, converged, Vx = Array(stokes.V.Vx), Vy = Array(stokes.V.Vy), P = Array(stokes.P), γ_eff = Array(dyrel.γ_eff))
end
