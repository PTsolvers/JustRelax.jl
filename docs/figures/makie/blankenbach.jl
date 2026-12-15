# Resolution-study figure of the Blankenbach benchmark page. Its inputs are the
# output directories `Blankenbach_DYREL_data` of
#   julia --project=miniapps --startup-file=no miniapps/DYREL2D/Blankenbach2D/Benchmark2D_DYREL.jl <n> snapshots
# for n = 32, 48 and 64, each run from its own directory. Run from the repository root
# with those directories as arguments, coarsest first; the temperature panels show the
# finest grid:
#   julia --project=miniapps --startup-file=no docs/figures/makie/blankenbach.jl dir32 dir48 dir64
# The script also prints the table of the page: means and ranges over the last 500 Myr.
using CairoMakie, JLD2, Printf
using Statistics: mean

const Nu_ref, Vrms_ref = 4.884409, 42.864947
const seconds_per_Myr = 1.0e6 * 365.25 * 24 * 3600

final_file(dir) = joinpath(dir, only(filter(startswith("final_"), readdir(dir))))
snapshot_files(dir) = sort(filter(startswith("snapshot_"), readdir(dir; join = false)); by = f -> parse(Int, match(r"snapshot_(\d+)Myr", f)[1]))

function load_run(dir)
    return jldopen(final_file(dir)) do f
        n = length(f["xci"][1])
        (; n, t = f["trms"] ./ seconds_per_Myr, Vrms = f["Urms"], Nu = f["Nu_top"])
    end
end

function print_table(runs)
    println("| Grid | Nu | Error | Nu range | Vrms | Error | Vrms range |")
    for r in runs
        m = r.t .>= r.t[end] - 500
        Nu, V = r.Nu[m], r.Vrms[m]
        @printf(
            "| %d × %d | %.3f | %+.2f %% | %.3f | %.2f | %+.2f %% | %.3f |\n", r.n, r.n,
            mean(Nu), 100 * (mean(Nu) / Nu_ref - 1), maximum(Nu) - minimum(Nu),
            mean(V), 100 * (mean(V) / Vrms_ref - 1), maximum(V) - minimum(V),
        )
    end
    return nothing
end

function plot_study(dirs)
    runs = load_run.(dirs)
    print_table(runs)
    fig = Figure(; size = (1600, 700))
    snapshots = snapshot_files(dirs[end])
    length(snapshots) == 2 || error("expected two snapshots in $(dirs[end]), found $snapshots")
    local hm
    for (row, file) in enumerate(snapshots)
        T, xc, yc, t = jldopen(joinpath(dirs[end], file)) do f
            f["thermal"].T[2:(end - 1), 2:(end - 1)], f["xci"][1] ./ 1.0e3, f["xci"][2] ./ 1.0e3, f["time"] / seconds_per_Myr
        end
        ax = Axis(
            fig[row, 1]; aspect = DataAspect(), xlabel = "x [km]", ylabel = "y [km]",
            title = @sprintf("T, t = %.0f Myr (%d × %d)", t, runs[end].n, runs[end].n),
        )
        hm = heatmap!(ax, xc, yc, T; colormap = :lajolla, colorrange = (273, 1273))
        contour!(ax, xc, yc, T; levels = 373:100:1173, color = :black, linewidth = 0.5)
        limits!(ax, 0, 1000, -1000, 0)
    end
    Colorbar(fig[1:2, 2], hm; label = "T [K]")
    for (row, (key, label, ref)) in enumerate(((:Vrms, "Vrms", Vrms_ref), (:Nu, "Nu (top)", Nu_ref)))
        ax = Axis(fig[row, 3]; xlabel = "t [Myr]", ylabel = label)
        for r in runs
            lines!(ax, r.t, getproperty(r, key); label = "$(r.n) × $(r.n)")
        end
        hlines!(ax, ref; color = :black, linestyle = :dash, label = "Blankenbach et al. (1989)")
        row == 1 && axislegend(ax; position = :rb)
    end
    colsize!(fig.layout, 3, Relative(0.55))
    return fig
end

fig = plot_study(ARGS)
save(joinpath(@__DIR__, "..", "..", "src", "assets", "Blankenbach_resolution_study.png"), fig; px_per_unit = 2)
