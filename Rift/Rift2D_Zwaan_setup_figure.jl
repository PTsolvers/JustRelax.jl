using CairoMakie
using JustRelax, JustRelax.JustRelax2D
using ParallelStencil, ParallelStencil.FiniteDifferences2D
using Random: MersenneTwister, rand
using GeoParams

@init_parallel_stencil(Threads, Float64, 2, nonconst_metadata = true)

include(joinpath(@__DIR__, "Rift2D_Zwaan_rheology.jl"))
include(joinpath(@__DIR__, "Rift2D_Zwaan_setup.jl"))

const ZWAAN_PHASE_NAMES = (
    "Upper crust", "Lower crust", "Lithospheric mantle", "Asthenosphere", "Sticky air",
)
const ZWAAN_PHASE_COLORS = ("#E9C9A0", "#B98B6A", "#8DAA91", "#D5D8DC", "#F5F5F5")
const ZWAAN_SETUP_THEME = Theme(
    fontsize = 8,
    figure_padding = (4, 8, 4, 4),
    Axis = (
        xtickalign = 1, ytickalign = 1, xticksize = 3, yticksize = 3,
        spinewidth = 0.6, xtickwidth = 0.6, ytickwidth = 0.6,
        xgridvisible = false, ygridvisible = false,
        titlesize = 8, titlefont = :regular,
    ),
    Colorbar = (ticksize = 2.5, tickalign = 1, spinewidth = 0.6, tickwidth = 0.6, width = 6),
    Legend = (framevisible = false, patchsize = (8, 8), colgap = 8, padding = (0, 0, 0, 0)),
)

function zwaan_initial_fields(x, y; seed = 1234)
    geometry = ZWAAN_GEOMETRY
    phase = Matrix{Float32}(undef, length(x), length(y))
    temperature = similar(phase)
    strain_noise = fill!(similar(phase), NaN32)
    noise = geometry.noise_max .* rand(MersenneTwister(seed), length(x), length(y))

    for j in eachindex(y), i in eachindex(x)
        depth = -y[j]
        phase[i, j] = zwaan_phase(x[i], depth)
        temperature[i, j] = zwaan_geotherm(x[i], depth)
        if 0 ≤ depth ≤ geometry.noise_depth
            strain_noise[i, j] = noise[i, j]
        end
    end
    return (; phase, temperature, strain_noise)
end

function zwaan_setup_figure(; output_dir = get(ENV, "RIFT_SETUP_FIGDIR", joinpath(@__DIR__, "figures")))
    geometry = ZWAAN_GEOMETRY
    zmax = 120.0
    x = collect(range(-geometry.lx / 2, geometry.lx / 2; length = 451))
    y = collect(range(-zmax, 15.0; length = 136))
    fields = zwaan_initial_fields(x, y)
    xlims = (first(x), last(x))
    ylims = (first(y), last(y))
    phase_colormap = cgrad(collect(ZWAAN_PHASE_COLORS), length(ZWAAN_PHASE_COLORS); categorical = true)
    map_width = 200
    map_height = round(Int, map_width * (zmax + 15) / geometry.lx)

    fig = with_theme(ZWAAN_SETUP_THEME) do
        figure = Figure(size = (510, 330))
        Label(
            figure[0, :],
            "Initial model setup  |  450 × 200 km  |  120 km depth shown  |  15 km sticky air  |  flat surface  |  ±5 mm yr⁻¹ extension",
            fontsize = 9,
        )

        ax_phase = Axis(
            figure[1, 1]; title = "a  Material architecture", ylabel = "Depth (km)",
            limits = (xlims, ylims), aspect = DataAspect(), width = map_width, height = map_height,
        )
        heatmap!(
            ax_phase, x, y, fields.phase;
            colormap = phase_colormap, colorrange = (0.5, 5.5),
        )
        lines!(ax_phase, x, zero.(x); color = :black, linewidth = 0.9, overdraw = true)
        for (depth, linestyle) in (
                (geometry.h_uc, :solid),
                (geometry.h_uc + geometry.h_lc, :solid),
                (geometry.lab, :dash),
            )
            z = depth == geometry.h_uc ? upper_crust_base.(x) :
                depth == geometry.h_uc + geometry.h_lc ? upper_crust_base.(x) .+ geometry.h_lc :
                fill(geometry.lab, length(x))
            lines!(ax_phase, x, -z; color = :black, linewidth = 0.65, linestyle)
        end
        ax_temp = Axis(
            figure[1, 2]; title = "b  Initial geotherm", limits = (xlims, ylims),
            aspect = DataAspect(), width = map_width, height = map_height,
        )
        h_temp = heatmap!(
            ax_temp, x, y, fields.temperature;
            colormap = :romaO, colorrange = (geometry.T_surface, geometry.T_bottom),
        )
        contour!(
            ax_temp, x, y, fields.temperature;
            levels = [400.0, 800.0, 1200.0], color = :white, linewidth = 0.65,
        )
        lines!(ax_temp, x, fill(-geometry.lab, length(x)); color = :black, linestyle = :dash, linewidth = 0.65)

        ax_strain = Axis(
            figure[2, 1]; title = "c  Initial plastic-strain noise", ylabel = "Depth (km)",
            xlabel = "Distance (km)", limits = (xlims, ylims), aspect = DataAspect(),
            width = map_width, height = map_height,
        )
        heatmap!(
            ax_strain, x, y, fields.strain_noise;
            colormap = :batlow, colorrange = (0, geometry.noise_max),
        )
        lines!(ax_strain, x, zero.(x); color = :black, linewidth = 0.9, overdraw = true)
        lines!(
            ax_strain, x, fill(-geometry.noise_depth, length(x));
            color = :black, linestyle = :dash, linewidth = 0.65,
        )

        ax_profile = Axis(
            figure[2, 2]; title = "d  Geotherm profiles", xlabel = "Temperature (°C)",
            limits = ((0, geometry.T_bottom), (0, zmax)), yreversed = true,
            width = map_width, height = map_height,
        )
        profile_depth = collect(0.0:0.5:zmax)
        lines!(
            ax_profile, zwaan_geotherm.(0.0, profile_depth), profile_depth;
            color = "#0072B2", linewidth = 1.4, label = "Central column",
        )
        lines!(
            ax_profile, zwaan_geotherm.(geometry.lx / 2, profile_depth), profile_depth;
            color = "#D55E00", linewidth = 1.4, label = "Flank",
        )
        hlines!(ax_profile, geometry.lab; color = :gray45, linestyle = :dash, linewidth = 0.7)
        axislegend(ax_profile; position = :rb, labelsize = 7, framevisible = false)

        for ax in (ax_phase, ax_temp, ax_strain)
            ax.xticks = -200:100:200
            ax.yticks = -120:20:0
            ax.ytickformat = values -> [string(round(Int, -v)) for v in values]
        end
        hideydecorations!(ax_temp; ticks = false, ticklabels = false)
        hideydecorations!(ax_profile; ticks = false, ticklabels = false)

        Legend(
            figure[3, 1:3],
            [PolyElement(color = color) for color in ZWAAN_PHASE_COLORS],
            collect(ZWAAN_PHASE_NAMES);
            orientation = :horizontal, nbanks = 1, tellheight = true,
        )
        Colorbar(figure[1, 3], h_temp; label = "Temperature (°C)")
        Label(
            figure[4, :],
            "Noise: uniform 0–$(geometry.noise_max), confined to the upper $(Int(geometry.noise_depth)) km (seed 1234; cell-sampled illustration).  " *
                "Layer boundaries: upper crust 20–25 km, lower crust 15 km, LAB 115 km.",
            fontsize = 7, color = :gray35,
        )
        rowgap!(figure.layout, 5)
        colgap!(figure.layout, 6)
        resize_to_layout!(figure)
        figure
    end

    mkpath(output_dir)
    base = joinpath(output_dir, "Rift2D_Zwaan_initial_conditions")
    @show base
    save(base * ".pdf", fig; pt_per_unit = 1)
    save(base * ".png", fig; px_per_unit = 300 / 72)
    return fig
end

zwaan_setup_figure()