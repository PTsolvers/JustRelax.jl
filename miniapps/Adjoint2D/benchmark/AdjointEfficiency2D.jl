# Adjoint efficiency benchmark: forward iterations against adjoint sweeps, and forward against
# adjoint wall time, per time step of the in-repo benchmark cases.
#
#   julia --project=miniapps --startup-file=no miniapps/Adjoint2D/benchmark/AdjointEfficiency2D.jl
#
# An optional argument sets `adjoint_kwargs` for every case, e.g. "(; diagonal = :probed)".
#
# The backend is the `isCUDA` switch of helpers.jl. The non-associated case selects its own
# backend from `JULIA_JUSTRELAX_BACKEND`, so set both to the same backend.
#
# Sweep ratio = adjoint sweeps / forward iterations.
# Efficiency  = (forward + adjoint wall time) / forward wall time (Ghelichkhan et al., 2024).
# The first adjoint step of each case compiles and is not measured.

using JustRelax, Printf, Statistics # JustRelax re-exports ImplicitGlobalGrid

const ADJOINT_KWARGS = isempty(ARGS) ? (;) : eval(Meta.parse(only(ARGS)))::NamedTuple

# Each case file sets up its own backend and kernels, so it gets a module of its own.
function load_case(file)
    case = Module(gensym(:case))
    Core.eval(case, :(const NO_AUTORUN = true))
    Core.eval(case, :(include(path) = Base.include($case, path)))
    Base.include(case, joinpath(@__DIR__, file))
    return case
end

function case_igg(nx, ny)
    ImplicitGlobalGrid.grid_is_initialized() && finalize_global_grid(; finalize_MPI = false)
    return IGG(init_global_grid(nx, ny, 1; init_MPI = !JustRelax.MPI.Initialized(), quiet = true)...)
end

const CASES = (
    (
        name = "linear sinking block", n = 64, file = "SinkingBlock2D_adjoint.jl",
        run = (case, igg, n, timer) -> case.sinking_block2D(
            igg; ar = 1, nx = n, ny = n, nt = 4, plot_results = false, verbose = false,
            adjoint_kwargs = ADJOINT_KWARGS, timer,
        ),
    ),
    (
        name = "Drucker–Prager shear band", n = 64, file = "ShearBand2D_adjoint_materials.jl",
        run = (case, igg, n, timer) -> case.shear_band2D_adjoint_materials(
            igg; nx = n, adjoint_steps = 4, plot_results = false, verbose = false,
            adjoint_kwargs = ADJOINT_KWARGS, timer,
        ),
    ),
    (
        name = "associated Drucker–Prager", n = 64, file = "ShearBand2D_adjoint_materials.jl",
        run = (case, igg, n, timer) -> case.shear_band2D_adjoint_materials(
            igg; nx = n, adjoint_steps = 4, plot_results = false, verbose = false,
            adjoint_kwargs = ADJOINT_KWARGS, timer,
            rheology = case.material_shear_band_rheology(;
                parameters = map(p -> merge(p, (; Ψ = p.ϕ)), case.material_shear_band_parameters()),
            ),
        ),
    ),
    (
        # One step from a fixed stress history, repeated on fresh state: a second time step and
        # 32² do not converge in the forward.
        name = "non-associated plasticity", n = 16, file = "../NonAssociatedPlasticity2D_adjoint.jl",
        run = (case, igg, n, timer) -> map(1:4) do _
            out = case.non_associated_plasticity_adjoint(
                igg; nx = n, ny = n, verbose = false, adjoint_kwargs = ADJOINT_KWARGS, timer,
            )
            out.converged || error(out.message)
            out.result
        end,
    ),
)

orders(err0, err) = log10(err0 / err)

# `call` is the solver's `SolverTimer` record, which spans the adjoint solve as well.
function step_row(r, call)
    a = r.adjoint
    t_fwd = call.time - a.time - a.time_sensitivities
    return (;
        iter = r.iter, sweeps = a.sweeps, ratio = a.sweeps / r.iter,
        t_fwd, t_adj = a.time, t_sens = a.time_sensitivities,
        orders_fwd = orders(r.err0, r.err), orders_adj = orders(a.err0, a.err),
        efficiency = (t_fwd + a.time) / t_fwd,
    )
end

function run_case(c)
    igg = case_igg(c.n, c.n)
    timer = SolverTimer()
    results = Base.invokelatest(c.run, load_case(c.file), igg, c.n, timer)
    # one timer record per solve; drop the forward-only steps and the compiling first adjoint step
    steps = filter(((r, _),) -> haskey(r, :adjoint), collect(zip(results, timer.calls)))[2:end]
    return map(((r, call),) -> step_row(r, call), steps)
end

function main()
    header = @sprintf(
        "%-28s %4s %8s %8s %6s %9s %9s %9s %6s %6s %6s",
        "case", "step", "fwd it", "adj sw", "ratio", "t_fwd [s]", "t_adj [s]", "t_sens[s]",
        "dec_f", "dec_a", "eff",
    )
    summary = String[]
    for c in CASES
        println("\n######## ", c.name, " (", c.n, "²) ########")
        rows = try
            run_case(c)
        catch err
            msg = sprint(showerror, err)
            push!(summary, @sprintf("%-28s FAILED: %s", c.name, first(msg, 200)))
            continue
        end
        println(header)
        for (k, r) in enumerate(rows)
            @printf(
                "%-28s %4d %8d %8d %6.2f %9.3f %9.3f %9.3f %6.2f %6.2f %6.2f\n",
                c.name, k, r.iter, r.sweeps, r.ratio, r.t_fwd, r.t_adj, r.t_sens,
                r.orders_fwd, r.orders_adj, r.efficiency,
            )
        end
        push!(
            summary, @sprintf(
                "%-28s median sweep ratio %6.2f   median efficiency %6.2f",
                c.name, median(r.ratio for r in rows), median(r.efficiency for r in rows),
            )
        )
    end
    println("\n######## summary ########")
    foreach(println, summary)
    return nothing
end

main()
