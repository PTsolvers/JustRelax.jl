# Residual history of one plastic time step of the 2D shear-band benchmark
# (miniapps/benchmarks/stokes2D/shear_band) solved with the accelerated
# pseudo-transient `solve!`, with `solve_DYREL!`, and with `solve_DYREL!` plus
# Anderson acceleration of the Powell--Hestenes loop.
using JustRelax, JustRelax.JustRelax2D
using ParallelStencil
@init_parallel_stencil(Threads, Float64, 2)
using JustPIC, GeoParams
import JustPIC.GridGeometryUtils as GGU
include(joinpath(@__DIR__, "style.jl"))

const backend = JustRelax.CPUBackend

function init_phases!(phase_ratios, xci, xvi, circle)
    @parallel_indices (i, j) function _init!(phases, xc, yc, circle)
        inside = GGU.inside(GGU.Point(xc[i], yc[j]), circle)
        @index phases[1, i, j] = inside ? 0.0 : 1.0
        @index phases[2, i, j] = inside ? 1.0 : 0.0
        return nothing
    end
    ni = size(phase_ratios.center)
    @parallel (@idx ni) _init!(phase_ratios.center, xci..., circle)
    @parallel (@idx ni .+ 1) _init!(phase_ratios.vertex, xvi..., circle)
    return nothing
end

# Shear-band model as in ShearBand2D.jl; `solver` is :APT or the DYREL Anderson depth.
function shear_band_history(solver, igg; n = 32, nsteps = 19)
    ni = (n, n)
    li = (1.0, 1.0)
    grid = Geometry(ni, li; origin = (0.0, 0.0))
    (; xci, xvi) = grid
    η0, G0, ϕ, C, εbg = 1.0, 1.0, 30, 1.6, 1.0
    dt = η0 / G0 / 6
    pl = DruckerPrager_regularised(; C = C / cosd(ϕ), ϕ, η_vp = 8.0e-3, Ψ = 0)
    material(phase, G) = SetMaterialParams(;
        Phase = phase,
        Density = ConstantDensity(; ρ = 0.0),
        Gravity = ConstantGravity(; g = 0.0),
        CompositeRheology = CompositeRheology((LinearViscous(; η = η0), ConstantElasticity(; G, Kb = 4), pl)),
        Elasticity = ConstantElasticity(; G, Kb = 4),
    )
    rheology = (material(1, G0), material(2, G0 / 2))
    phase_ratios = PhaseRatios(JustPIC.CPU, length(rheology), ni)
    init_phases!(phase_ratios, xci, xvi, GGU.Circle((0.5, 0.5), 0.1))

    stokes = StokesArrays(backend, ni)
    ρg = @zeros(ni...), @zeros(ni...)
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt)
    compute_viscosity!(stokes, phase_ratios, args, rheology, (-Inf, Inf))
    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = true, right = true, top = true, bot = true),
        no_slip = (left = false, right = false, top = false, bot = false),
    )
    stokes.V.Vx .= [x * εbg for x in xvi[1], _ in 1:(n + 2)]
    stokes.V.Vy .= [-y * εbg for _ in 1:(n + 2), y in xvi[2]]
    flow_bcs!(stokes, flow_bcs)
    update_halo!(@velocity(stokes)...)

    pt_stokes = PTStokesCoeffs(li, li ./ ni; ϵ_abs = 1.0e-6, ϵ_rel = 1.0e-6, CFL = 0.95 / √2.1)
    dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, dt; ϵ = 1.0e-6)
    local history
    for _ in 1:nsteps
        history = if solver === :APT
            r = solve!(
                stokes, pt_stokes, grid, flow_bcs, ρg, phase_ratios, rheology, args, dt, igg;
                kwargs = (; verbose = false, iterMax = 50.0e3, nout = 100, viscosity_cutoff = (-Inf, Inf)),
            )
            (; it = r.err_evo2, err = r.err_evo1)
        else
            r = solve_DYREL!(
                stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, dt, igg;
                kwargs = (;
                    anderson_PH = solver, verbose_PH = false, verbose_DR = false, iterMax = 50.0e3,
                    nout = 10, rel_drop = 1.0e-2, viscosity_relaxation = 1, linear_viscosity = true,
                    viscosity_cutoff = (-Inf, Inf),
                ),
            )
            (; it = r.err_evo_it, err = max.(r.err_evo_V, r.err_evo_P))
        end
    end
    @assert any(>(0), stokes.EII_pl) "the recorded time step must be plastic"
    return history
end

igg = IGG(init_global_grid(32, 32, 1; init_MPI = !JustRelax.MPI.Initialized(), quiet = true)...)
runs = (
    ("Accelerated pseudo-transient", shear_band_history(:APT, igg)),
    ("DYREL", shear_band_history(0, igg)),
    ("DYREL + Anderson (m = 3)", shear_band_history(3, igg)),
)

set_theme!(JR_THEME)
fig = Figure(size = (640, 380))
ax = Axis(fig[1, 1]; xlabel = "Iteration", ylabel = "Error", yscale = log10)
for (label, h) in runs
    lines!(ax, h.it, h.err; label)
end
hlines!(ax, 1.0e-6; color = JR_COLORS.text, linestyle = :dash, linewidth = 1)
axislegend(ax; position = :rt)
save_asset("residual_convergence", fig)
