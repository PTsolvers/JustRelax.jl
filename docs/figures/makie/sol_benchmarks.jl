# Field and convergence figures of the SolCx, SolKz, and SolVi benchmark pages, solved with DYREL.
# Run from the repository root, once per benchmark (`solcx`, `solkz`, or `solvi`), optionally
# followed by the cell counts per direction (default 16 32 64 128 256):
#   julia --project=miniapps --startup-file=no docs/figures/makie/sol_benchmarks.jl solcx
# SolCx is also solved on the odd grids n - 1, where the viscosity jump halves the middle
# column of cells.
using CairoMakie, Printf
using Statistics: mean

const name = first(ARGS)
const title, script = Dict(
    "solcx" => ("SolCx", "solcx/SolCx_DYREL.jl"),
    "solkz" => ("SolKz", "solkz/SolKz_DYREL.jl"),
    "solvi" => ("SolVi", "solvi/SolVi_DYREL.jl"),
)[name]
include(joinpath(@__DIR__, "..", "..", "..", "miniapps", "DYREL2D", script))

run_benchmark(n; kw...) =
if name == "solcx"
    solCx_DYREL(; nx = n, ny = n, ϵ = 1.0e-7, kw...)
elseif name == "solkz"
    solKz_DYREL(; nx = n, ny = n, ϵ = 1.0e-7, kw...)
else
    solVi_DYREL(; nx = n, ny = n, kw...)
end

function exact_solution(geometry)
    name == "solcx" && return solCx_solution(geometry)
    name == "solkz" && return solkz_solution(geometry)
    return solvi_solution(geometry, 1.0e3, 0.2, 1.0)
end

# discrete L1 errors Σ|e|ΔA, the pressure with its mean removed
function solve_and_compare(n)
    geometry, stokes, iters = run_benchmark(n; init_MPI = !JustRelax.MPI.Initialized())
    iters.converged || error("$title did not converge at $n × $n cells")
    exact = exact_solution(geometry)
    P = Array(stokes.P)
    fields = (
        P = (P .- mean(P), exact.p .- mean(exact.p)),
        Vx = (Array(stokes.V.Vx)[:, 2:(end - 1)], exact.vx),
        Vy = (Array(stokes.V.Vy)[2:(end - 1), :], exact.vy),
    )
    errors = map(((num, ana),) -> sum(abs, num .- ana) * prod(geometry.di), fields)
    @printf("%s %4d²  P %.2e  Vx %.2e  Vy %.2e  iterations %d\n", title, n, errors..., iters.iter)
    flush(stdout)
    return (; geometry, fields, errors)
end

function plot_fields((; geometry, fields), n)
    fig = Figure(; size = (1050, 680))
    Label(fig[0, 1:6], "$title (2D, DYREL), $n × $n cells"; fontsize = 18)
    (; xci, xvi) = geometry
    for (row, key, xy) in ((1, :Vy, (xci[1], xvi[2])), (2, :P, xci))
        num, ana = fields[key]
        limit = maximum(abs, ana)
        panels = (
            ("numerical", num, :vik, (-limit, limit)),
            ("analytical", ana, :vik, (-limit, limit)),
            ("|error|", abs.(num .- ana), :batlow, Makie.automatic),
        )
        for (col, (label, A, colormap, colorrange)) in enumerate(panels)
            ax = Axis(
                fig[row, 2col - 1]; title = "$key $label", aspect = DataAspect(),
                xlabel = "x", ylabel = "y",
            )
            row == 1 && hidexdecorations!(ax)
            col > 1 && hideydecorations!(ax)
            hm = heatmap!(ax, xy..., A; colormap, colorrange)
            Colorbar(fig[row, 2col], hm)
        end
    end
    return fig
end

# `series` holds (label suffix, linestyle, h, errors) per grid family
function plot_convergence(series)
    fig = Figure(; size = (820, 520))
    ax = Axis(
        fig[1, 1]; title = "$title (2D, DYREL)", xlabel = "h", ylabel = "L1 error",
        xscale = log10, yscale = log10,
    )
    colors = Makie.wong_colors()
    for (suffix, linestyle, h, errors) in series
        for (k, (key, marker)) in enumerate(((:P, :circle), (:Vx, :rect), (:Vy, :utriangle)))
            e = getindex.(errors, key)
            # the staircase that represents the inclusion makes the order between two grids erratic
            order = name == "solvi" ? "" : @sprintf(" (last order %.2f)", log(e[end - 1] / e[end]) / log(h[end - 1] / h[end]))
            scatterlines!(ax, h, e; marker, linestyle, color = colors[k], linewidth = 2.5, label = "$key$suffix$order")
        end
    end
    h, errors = series[1][3], series[1][4]
    e0 = first(errors).Vx
    lines!(ax, h, e0 .* (h ./ h[1]); color = :gray, linestyle = :dash, label = "O(h)")
    lines!(ax, h, e0 .* (h ./ h[1]) .^ 2; color = :black, linestyle = :dot, label = "O(h²)")
    Legend(fig[1, 2], ax; framevisible = false)
    return fig
end

ns = length(ARGS) > 1 ? parse.(Int, ARGS[2:end]) : [16, 32, 64, 128, 256]
results = solve_and_compare.(ns)
spacing(results) = [result.geometry.di[1] for result in results]
series = [(name == "solcx" ? ", even" : "", :solid, spacing(results), getproperty.(results, :errors))]
if name == "solcx"
    odd = solve_and_compare.(ns .- 1)
    push!(series, (", odd", :dash, spacing(odd), getproperty.(odd, :errors)))
end
# field figure: 128² for SolCx and SolKz, 256² for SolVi, whose inclusion needs the finer grid
i = something(findfirst(==(name == "solvi" ? 256 : 128), ns), lastindex(ns))
assets = joinpath(@__DIR__, "..", "..", "src", "assets")
save(joinpath(assets, "benchmark_$(name)_fields.png"), plot_fields(results[i], ns[i]); px_per_unit = 2)
save(joinpath(assets, "benchmark_$(name)_convergence.png"), plot_convergence(series); px_per_unit = 2)
