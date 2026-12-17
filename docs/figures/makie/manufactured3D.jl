# Field and convergence figures of the Burstedde and Taylor-Green benchmark pages, solved with
# DYREL. Run from the repository root with the benchmark, `burstedde` or `taylor_green`, optionally
# followed by the cell counts per direction (default 8 16 32):
#   julia --project=miniapps --startup-file=no docs/figures/makie/manufactured3D.jl burstedde
using CairoMakie, GeoParams, JustPIC, JustRelax, JustRelax.JustRelax3D, ParallelStencil, Printf
using Statistics: mean
@init_parallel_stencil(Threads, Float64, 3)
const backend = CPUBackend
const backend_JP = JustPIC.CPU

const name = ARGS[1]
const title, script, benchmark = if name == "burstedde"
    "Burstedde", "Burstedde_DYREL.jl", :burstedde
elseif name == "taylor_green"
    "Taylor-Green", "TaylorGreen_DYREL.jl", :taylorGreen
else
    error("unknown benchmark $name")
end
include(joinpath(@__DIR__, "..", "..", "..", "miniapps", "DYREL3D", "benchmarks", name, script))
const solve = getfield(@__MODULE__, benchmark)

function solve_and_compare(n)
    geometry, stokes, iters = solve(; nx = n, ny = n, nz = n, init_MPI = !JustRelax.MPI.Initialized())
    iters.converged || error("$title did not converge at $(n)³ cells")
    errors = NamedTuple{(:P, :Vx, :Vy, :Vz)}(error_norms(stokes, geometry))
    @printf("%s %3d³  P %.2e  Vx %.2e  Vy %.2e  Vz %.2e  iterations %d\n", title, n, errors..., iters.iter)
    flush(stdout)
    return (; geometry, stokes, errors)
end

# numerical and analytical fields on the plane of cell centers next to x = 0.5
function plot_fields((; geometry, stokes), n)
    (; xci, xvi) = geometry
    _, _, vz, p = analytical_solution(xci, xvi)
    P = Array(stokes.P)
    i = n ÷ 2
    fields = (
        ("Vz", (xci[2], xvi[3]), Array(stokes.V.Vz)[i + 1, 2:(end - 1), :], vz[i, :, :]),
        ("P", (xci[2], xci[3]), P[i, :, :] .- mean(P), p[i, :, :] .- mean(p)),
    )
    fig = Figure(; size = (1050, 680))
    Label(fig[0, 1:6], @sprintf("%s (3D, DYREL), %d³ cells, plane x = %.3f", title, n, xci[1][i]); fontsize = 18)
    for (row, (key, yz, num, ana)) in enumerate(fields)
        limit = maximum(abs, ana)
        panels = (
            ("numerical", num, :vik, (-limit, limit)),
            ("analytical", ana, :vik, (-limit, limit)),
            ("|error|", abs.(num .- ana), :batlow, Makie.automatic),
        )
        for (col, (label, A, colormap, colorrange)) in enumerate(panels)
            ax = Axis(
                fig[row, 2col - 1]; title = "$key $label", aspect = DataAspect(),
                xlabel = "y", ylabel = "z",
            )
            row == 1 && hidexdecorations!(ax)
            col > 1 && hideydecorations!(ax)
            hm = heatmap!(ax, yz..., A; colormap, colorrange)
            Colorbar(fig[row, 2col], hm)
        end
    end
    return fig
end

function plot_convergence(ns, errors)
    h = 1 ./ ns
    fig = Figure(; size = (820, 520))
    ax = Axis(
        fig[1, 1]; title = "$title (3D, DYREL)", xlabel = "h", ylabel = "L2 error",
        xscale = log10, yscale = log10, xticks = (h, ["1/$n" for n in ns]),
    )
    for (key, marker) in ((:P, :circle), (:Vx, :rect), (:Vy, :utriangle), (:Vz, :diamond))
        e = getindex.(errors, key)
        order = log(e[end - 1] / e[end]) / log(h[end - 1] / h[end])
        scatterlines!(ax, h, e; marker, linewidth = 2.5, label = @sprintf("%s (last order %.2f)", key, order))
    end
    e0 = first(errors).Vy
    lines!(ax, h, e0 .* (h ./ h[1]); color = :gray, linestyle = :dash, label = "O(h)")
    lines!(ax, h, e0 .* (h ./ h[1]) .^ 2; color = :black, linestyle = :dot, label = "O(h²)")
    Legend(fig[1, 2], ax; framevisible = false)
    return fig
end

ns = length(ARGS) == 1 ? [8, 16, 32] : parse.(Int, ARGS[2:end])
results = solve_and_compare.(ns)
assets = joinpath(@__DIR__, "..", "..", "src", "assets")
save(joinpath(assets, "benchmark_$(name)_fields.png"), plot_fields(last(results), last(ns)); px_per_unit = 2)
save(joinpath(assets, "benchmark_$(name)_convergence.png"), plot_convergence(ns, getproperty.(results, :errors)); px_per_unit = 2)
