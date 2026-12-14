# Field and convergence figures of the SolCx, SolKz, and SolVi benchmark pages, solved with DYREL.
# Run from the repository root, once per benchmark (`solcx`, `solkz`, or `solvi`):
#   julia --project=miniapps --startup-file=no docs/figures/makie/sol_benchmarks.jl solcx
using CairoMakie, Printf
using Statistics: mean

const name = only(ARGS)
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

function plot_convergence(h, errors)
    fig = Figure(; size = (820, 520))
    ax = Axis(
        fig[1, 1]; title = "$title (2D, DYREL)", xlabel = "h", ylabel = "L1 error",
        xscale = log10, yscale = log10,
    )
    for (key, marker) in ((:P, :circle), (:Vx, :rect), (:Vy, :utriangle))
        e = getindex.(errors, key)
        # the staircase that represents the inclusion makes the order between two grids erratic
        order = name == "solvi" ? "" : @sprintf(" (last order %.2f)", log2(e[end - 1] / e[end]))
        scatterlines!(ax, h, e; marker, linewidth = 2.5, label = "$key$order")
    end
    e0 = first(errors).Vx
    lines!(ax, h, e0 .* (h ./ h[1]); color = :gray, linestyle = :dash, label = "O(h)")
    lines!(ax, h, e0 .* (h ./ h[1]) .^ 2; color = :black, linestyle = :dot, label = "O(h²)")
    Legend(fig[1, 2], ax; framevisible = false)
    return fig
end

ns = [16, 32, 64, 128, 256]
results = solve_and_compare.(ns)
h = [result.geometry.di[1] for result in results]
i = name == "solvi" ? 5 : 4 # the inclusion needs the finest grid
assets = joinpath(@__DIR__, "..", "..", "src", "assets")
save(joinpath(assets, "benchmark_$(name)_fields.png"), plot_fields(results[i], ns[i]); px_per_unit = 2)
save(joinpath(assets, "benchmark_$(name)_convergence.png"), plot_convergence(h, getproperty.(results, :errors)); px_per_unit = 2)
