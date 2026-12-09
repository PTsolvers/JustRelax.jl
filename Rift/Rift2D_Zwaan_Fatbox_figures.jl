# First use: PYTHON="$HOME/.venvs/fatbox/bin/python" julia --project=Rift --startup-file=no -e 'using Pkg; Pkg.instantiate(); Pkg.build("PyCall")'
# Run: julia --project=Rift --startup-file=no Rift/Rift2D_Zwaan_Fatbox_figures.jl
using CairoMakie
using PyCall
using Statistics

const REPOSITORY_ROOT = normpath(joinpath(@__DIR__, ".."))
const RUN_DIRECTORY = joinpath(REPOSITORY_ROOT, "Rift2D_Zwaan_rift_224_reversal")
const DEPTH_CUTOFF_KM = 120.0
const MIN_FAULT_LENGTH_KM = 6.0
const DEFAULT_PYTHON = joinpath(homedir(), ".venvs", "fatbox", "bin", "python")
const FATBOX_PYTHON = normpath(abspath(get(ENV, "FATBOX_PYTHON", DEFAULT_PYTHON)))
const FATBOX_MODULES = normpath(
    abspath(
        get(
            ENV, "FATBOX_MODULES", joinpath(homedir(), ".local", "share", "Fatbox", "modules"),
        )
    )
)

const FIGURE_THEME = Theme(
    fontsize = 9,
    figure_padding = (6, 8, 6, 5),
    Axis = (
        xtickalign = 1, ytickalign = 1, xticksize = 3, yticksize = 3,
        spinewidth = 0.7, xtickwidth = 0.7, ytickwidth = 0.7,
        xgridvisible = false, ygridvisible = false,
        titlesize = 9, titlefont = :regular,
    ),
    Colorbar = (ticksize = 2.5, tickalign = 1, spinewidth = 0.7, tickwidth = 0.7, width = 7),
)

py_sys = pyimport("sys")
py_path = pycall(py_sys.__getattribute__, PyObject, "path")
pycall(py_path.insert, PyAny, 0, FATBOX_MODULES)
python_executable = pycall(py_sys.__getattribute__, String, "executable")
normpath(abspath(python_executable)) == FATBOX_PYTHON ||
    error(
    "PyCall uses Python at '$python_executable', not '$FATBOX_PYTHON'. " *
        "Rebuild PyCall with PYTHON='$FATBOX_PYTHON' in the Rift environment.",
)
isdir(FATBOX_MODULES) || error("Fatbox modules directory not found: $FATBOX_MODULES")

py"""
import numpy as _fb_np
import pandas as _fb_pd
import networkx as _fb_nx
import preprocessing as _fb_preprocessing
import edits as _fb_edits
import metrics as _fb_metrics
import structural_analysis as _fb_structural_analysis

def _zwaan_fatbox_extract(strain_path, mask_path, nx_pixels, ny_pixels,
                          crop_rows, dx_km, min_fault_length_km):
    strain = _fb_pd.read_csv(
        strain_path, usecols=["noninitial_plastic_strain"]
    )["noninitial_plastic_strain"].to_numpy(dtype=float)
    strain = _fb_np.flip(strain, axis=0).reshape((ny_pixels, nx_pixels))
    strain = _fb_np.flip(strain, axis=1)[:crop_rows, :]

    rock = _fb_pd.read_csv(mask_path, usecols=["rock_mask"])["rock_mask"].to_numpy(dtype=float)
    rock = _fb_np.flip(rock, axis=0).reshape((ny_pixels, nx_pixels))
    rock = _fb_np.flip(rock, axis=1)[:crop_rows, :] > 0.5

    valid_rock = rock & _fb_np.isfinite(strain)
    if not _fb_np.any(valid_rock):
        raise ValueError(f"No valid rock pixels in {strain_path}")
    maximum_strain = float(_fb_np.nanmax(strain[valid_rock]))
    if maximum_strain <= 0.0:
        binary = _fb_np.zeros(strain.shape, dtype=_fb_np.uint8)
    else:
        cutoff = maximum_strain * 0.1
        binary = (
            valid_rock
            & ((strain >= cutoff) | (strain >= 1.0))
        ).astype(_fb_np.uint8)

    skeleton = _fb_preprocessing.skeleton_guo_hall(binary)
    skeleton = _fb_np.asarray(skeleton, dtype=_fb_np.uint8)

    graph = _fb_nx.Graph()
    rows, cols = _fb_np.nonzero(skeleton)
    for row, col in zip(rows.tolist(), cols.tolist()):
        node = row * nx_pixels + col
        graph.add_node(
            node, pos=(col, row), x=col, y=row, z=0, component=0
        )

    for row, col in zip(rows.tolist(), cols.tolist()):
        node = row * nx_pixels + col
        for dr, dc in ((0, 1), (1, -1), (1, 0), (1, 1)):
            other_row, other_col = row + dr, col + dc
            if (
                0 <= other_row < crop_rows
                and 0 <= other_col < nx_pixels
                and skeleton[other_row, other_col]
            ):
                graph.add_edge(node, other_row * nx_pixels + other_col)

    graph = _fb_metrics.compute_edge_length(graph)
    graph = _fb_edits.remove_self_edge(graph)
    graph = _fb_edits.label_components(graph)
    graph = _fb_edits.remove_triangles(graph)
    graph = _fb_edits.split_triple_junctions(
        graph, 8, split="minimum", threshold=20, plot=False
    )
    minimum_nodes = max(2, int(_fb_np.ceil(min_fault_length_km / dx_km)) + 1)
    graph = _fb_edits.remove_small_components(graph, minimum_size=minimum_nodes)
    graph = _fb_edits.label_components(graph)

    components = sorted(_fb_nx.connected_components(graph), key=min)
    for fault, nodes in enumerate(components):
        for node in nodes:
            graph.nodes[node]["fault"] = fault

    lengths_km = (
        _fb_np.asarray(_fb_metrics.calculate_fault_lengths(graph), dtype=float) * dx_km
    )
    dips = []
    for nodes in components:
        points = _fb_np.asarray(
            [graph.nodes[node]["pos"] for node in nodes], dtype=float
        )
        centered = points - points.mean(axis=0)
        eigenvalues, eigenvectors = _fb_np.linalg.eigh(centered.T @ centered)
        axis = eigenvectors[:, int(_fb_np.argmax(eigenvalues))]
        projection = centered @ axis
        point0 = points.mean(axis=0) + projection.min() * axis
        point1 = points.mean(axis=0) + projection.max() * axis
        dips.append(abs(_fb_structural_analysis.dip(
            point0[0], point0[1], point1[0], point1[1]
        )))

    edges = _fb_np.asarray(
        [
            (
                graph.nodes[left]["x"], graph.nodes[left]["y"],
                graph.nodes[right]["x"], graph.nodes[right]["y"],
            )
            for left, right in graph.edges
        ],
        dtype=float,
    ).reshape((-1, 4))

    return {
        "edges": edges,
        "lengths_km": lengths_km,
        "dips_deg": _fb_np.asarray(dips, dtype=float),
        "fault_count": _fb_metrics.number_of_faults(graph),
    }
"""

struct RiftSnapshot
    step::Int
    time_myr::Float64
    strain::Matrix{Float64}
    rock::BitMatrix
    segments::Vector{Point2f}
    fault_lengths_km::Vector{Float64}
    fault_dips_deg::Vector{Float64}
    fault_count::Int
end

function read_numeric_column(path, expected_header)
    lines = readlines(path)
    isempty(lines) && error("Empty CSV: $path")
    strip(first(lines)) == expected_header ||
        error("Unexpected CSV header in $path; expected '$expected_header'.")
    values = Vector{Float64}(undef, length(lines) - 1)
    for i in eachindex(values)
        values[i] = parse(Float64, strip(lines[i + 1]))
    end
    return values
end

function read_metadata(path)
    lines = readlines(path)
    length(lines) >= 2 || error("Expected one metadata row in $path")
    headers = split(strip(lines[1]), ',')
    values = split(strip(lines[2]), ',')
    length(headers) == length(values) || error("Malformed metadata in $path")
    return Dict(strip(key) => strip(value) for (key, value) in zip(headers, values))
end

function read_times(path)
    lines = readlines(path)
    isempty(lines) && error("Empty time table: $path")
    strip(first(lines)) == "step,time_years" ||
        error("Unexpected time-table header in $path")
    snapshots = Tuple{Int, Float64}[]
    for line in @view lines[2:end]
        isempty(strip(line)) && continue
        step, time_years = split(strip(line), ',')
        push!(snapshots, (parse(Int, step), parse(Float64, time_years) / 1.0e6))
    end
    return snapshots
end

function read_raster_yx(path, header, nx, ny)
    values = read_numeric_column(path, header)
    length(values) == nx * ny ||
        error("Raster size mismatch in $path: expected $(nx * ny), got $(length(values))")
    return reverse(permutedims(reshape(reverse(values), nx, ny)); dims = 2)
end

function resolve_data_directory()
    if !isempty(ARGS)
        path = abspath(ARGS[1])
        isdir(path) || error("Fatbox input directory not found: $path")
        return path
    end
    for name in ("FatBox", "fatbox")
        path = joinpath(RUN_DIRECTORY, name)
        isdir(path) && return path
    end
    error("Could not find FatBox/fatbox under $RUN_DIRECTORY; pass the CSV directory as the first argument.")
end

function make_snapshot(data_dir, step, time_myr, nx, ny, crop_rows, dx_km, x, y_desc)
    data_path = joinpath(data_dir, "data_$(step).csv")
    mask_path = joinpath(data_dir, "rock_mask_$(step).csv")
    isfile(data_path) || error("Missing completed strain raster: $data_path")
    isfile(mask_path) || error("Missing completed rock mask: $mask_path")

    strain_yx = read_raster_yx(data_path, "noninitial_plastic_strain", nx, ny)
    rock_yx = read_raster_yx(mask_path, "rock_mask", nx, ny) .> 0.5
    strain_yx = strain_yx[1:crop_rows, :]
    rock_yx = rock_yx[1:crop_rows, :]
    strain_xy = permutedims(reverse(strain_yx; dims = 1))
    rock_xy = permutedims(reverse(rock_yx; dims = 1))

    analysis = pycall(
        py"_zwaan_fatbox_extract", PyObject,
        data_path, mask_path, nx, ny, crop_rows, dx_km, MIN_FAULT_LENGTH_KM,
    )
    get_value(key) = pycall(analysis.__getitem__, PyObject, key)
    numpy_asarray = pyimport("numpy").asarray
    edges = pycall(numpy_asarray, Matrix{Float64}, get_value("edges"))
    lengths = pycall(numpy_asarray, Vector{Float64}, get_value("lengths_km"))
    dips = pycall(numpy_asarray, Vector{Float64}, get_value("dips_deg"))
    fault_count = convert(Int, get_value("fault_count"))
    fault_count == length(lengths) == length(dips) ||
        error("Fatbox returned inconsistent fault counts for snapshot $step")

    segments = Point2f[]
    for i in axes(edges, 1)
        x0, row0, x1, row1 = round.(Int, edges[i, :])
        push!(segments, Point2f(x[x0 + 1], y_desc[row0 + 1]))
        push!(segments, Point2f(x[x1 + 1], y_desc[row1 + 1]))
    end

    return RiftSnapshot(
        step, time_myr, strain_xy, BitMatrix(rock_xy), segments,
        lengths, dips, fault_count,
    )
end

function strain_display(snapshots)
    positive = Float64[]
    for snapshot in snapshots
        for i in eachindex(snapshot.strain)
            value = snapshot.strain[i]
            if snapshot.rock[i] && isfinite(value) && value > 0
                push!(positive, value)
            end
        end
    end
    if isempty(positive)
        fields = Matrix{Float64}[]
        for snapshot in snapshots
            display = fill(NaN, size(snapshot.strain))
            display[snapshot.rock] .= -8.0
            push!(fields, display)
        end
        return fields, (-8.0, 0.0)
    end

    lower = max(quantile(positive, 0.05), 1.0e-12)
    upper = max(quantile(positive, 0.995), lower * 10)
    colorrange = (log10(lower), log10(upper))
    fields = Matrix{Float64}[]
    for snapshot in snapshots
        display = fill(NaN, size(snapshot.strain))
        for i in eachindex(display)
            value = snapshot.strain[i]
            if snapshot.rock[i] && isfinite(value)
                display[i] = log10(max(value, lower))
            end
        end
        push!(fields, display)
    end
    return fields, colorrange
end

function strain_colorbar_ticks(colorrange)
    ticks = collect(ceil(Int, colorrange[1]):floor(Int, colorrange[2]))
    isempty(ticks) && (ticks = round.(Int, range(colorrange...; length = 3)))
    return ticks, string.(ticks)
end

function draw_fault_map!(ax, snapshot, display_field, x, y, colorrange)
    heat = heatmap!(
        ax, x, y, display_field;
        colormap = :magma, colorrange, nan_color = :transparent,
    )
    contour!(
        ax, x, y, Float64.(snapshot.rock);
        levels = [0.5], color = "#252B35", linewidth = 0.5,
    )
    if !isempty(snapshot.segments)
        linesegments!(ax, snapshot.segments; color = "#252B35", linewidth = 2.0)
        linesegments!(ax, snapshot.segments; color = "#F5F5F5", linewidth = 0.9)
    end
    return heat
end

function save_evolution_figure(output_dir, snapshots, x, y, display_fields, colorrange, xlims, ylims)
    selected = unique(round.(Int, range(1, length(snapshots); length = min(4, length(snapshots)))))
    fig = with_theme(FIGURE_THEME) do
        figure = Figure(size = (1080, 460))
        Label(
            figure[0, :],
            "Rift fault-network evolution  |  noninitial plastic strain and Fatbox fault traces  |  $(Int(DEPTH_CUTOFF_KM)) km depth",
            fontsize = 10,
        )
        colorbar_plot = nothing
        for (panel, snapshot_index) in enumerate(selected)
            row = cld(panel, 2)
            col = mod1(panel, 2)
            snapshot = snapshots[snapshot_index]
            fault_label = snapshot.fault_count == 1 ? "fault" : "faults"
            ax = Axis(
                figure[row, col];
                title = "$(Char('a' + panel - 1))  t = $(round(snapshot.time_myr; digits = 3)) Myr  |  $(snapshot.fault_count) $fault_label",
                ylabel = col == 1 ? "Depth (km)" : "",
                xlabel = row == cld(length(selected), 2) ? "Distance from model center (km)" : "",
                limits = (xlims, ylims),
                aspect = DataAspect(),
            )
            ax.xticks = -200:100:200
            ax.yticks = [-120, -90, -60, -30, 0]
            ax.ytickformat = values -> [string(round(Int, -value)) for value in values]
            heat = draw_fault_map!(ax, snapshot, display_fields[snapshot_index], x, y, colorrange)
            colorbar_plot === nothing && (colorbar_plot = heat)
        end
        tick_values, tick_labels = strain_colorbar_ticks(colorrange)
        Colorbar(
            figure[1:2, 3], colorbar_plot;
            label = "log10 noninitial plastic strain",
            ticks = (tick_values, tick_labels),
        )
        colgap!(figure.layout, 8)
        rowgap!(figure.layout, 5)
        resize_to_layout!(figure)
        figure
    end
    base = joinpath(output_dir, "Rift2D_Zwaan_Fatbox_fault_evolution")
    save(base * ".pdf", fig; pt_per_unit = 1)
    save(base * ".png", fig; px_per_unit = 300 / 72)
    return fig
end

function save_snapshot_figures(output_dir, snapshots, x, y, display_fields, colorrange, xlims, ylims)
    snapshot_dir = joinpath(output_dir, "snapshots")
    mkpath(snapshot_dir)
    tick_values, tick_labels = strain_colorbar_ticks(colorrange)

    for (snapshot, display_field) in zip(snapshots, display_fields)
        fault_label = snapshot.fault_count == 1 ? "fault" : "faults"
        fig = with_theme(FIGURE_THEME) do
            figure = Figure(size = (1000, 380))
            Label(
                figure[0, :],
                "Rift fault network  |  noninitial plastic strain and Fatbox traces  |  $(Int(DEPTH_CUTOFF_KM)) km depth",
                fontsize = 10,
            )
            ax = Axis(
                figure[1, 1];
                title = "Step $(snapshot.step)  |  t = $(round(snapshot.time_myr; digits = 3)) Myr  |  $(snapshot.fault_count) $fault_label",
                xlabel = "Distance from model center (km)",
                ylabel = "Depth (km)",
                limits = (xlims, ylims),
                aspect = DataAspect(),
            )
            ax.xticks = -200:100:200
            ax.yticks = [-120, -90, -60, -30, 0]
            ax.ytickformat = values -> [string(round(Int, -value)) for value in values]
            heat = draw_fault_map!(ax, snapshot, display_field, x, y, colorrange)
            Colorbar(
                figure[1, 2], heat;
                label = "log10 noninitial plastic strain",
                ticks = (tick_values, tick_labels),
            )
            colgap!(figure.layout, 10)
            resize_to_layout!(figure)
            figure
        end
        step_label = lpad(string(snapshot.step), 5, '0')
        base = joinpath(snapshot_dir, "Rift2D_Zwaan_Fatbox_step_$(step_label)")
        save(base * ".pdf", fig; pt_per_unit = 1)
        save(base * ".png", fig; px_per_unit = 300 / 72)
    end
    return snapshot_dir
end

function save_metrics_figure(output_dir, snapshots)
    times = [snapshot.time_myr for snapshot in snapshots]
    counts = [snapshot.fault_count for snapshot in snapshots]
    total_lengths = [sum(snapshot.fault_lengths_km) for snapshot in snapshots]
    median_lengths = [
        isempty(snapshot.fault_lengths_km) ? NaN : median(snapshot.fault_lengths_km)
            for snapshot in snapshots
    ]
    median_dips = [
        isempty(snapshot.fault_dips_deg) ? NaN : median(snapshot.fault_dips_deg)
            for snapshot in snapshots
    ]
    panels = (
        ("a  Fault count", counts, "#0072B2"),
        ("b  Total fault length (km)", total_lengths, "#D55E00"),
        ("c  Median fault length (km)", median_lengths, "#009E73"),
        ("d  Median fault dip (degrees)", median_dips, "#CC79A7"),
    )
    fig = with_theme(FIGURE_THEME) do
        figure = Figure(size = (850, 540))
        Label(
            figure[0, :],
            "Fault-network metrics  |  Fatbox extraction  |  minimum network length $(MIN_FAULT_LENGTH_KM) km  |  $(Int(DEPTH_CUTOFF_KM)) km depth",
            fontsize = 10,
        )
        for (index, (title, values, color)) in enumerate(panels)
            row = cld(index, 2)
            col = mod1(index, 2)
            ax = Axis(
                figure[row, col]; title,
                xlabel = row == 2 ? "Time (Myr)" : "",
                ylabel = (
                    "Fault count",
                    "Length (km)",
                    "Length (km)",
                    "Dip (degrees)",
                )[index],
            )
            lines!(ax, times, values; color, linewidth = 1.5)
            scatter!(ax, times, values; color, markersize = 5)
            ax.xticks = LinearTicks(5)
        end
        rowgap!(figure.layout, 8)
        colgap!(figure.layout, 12)
        resize_to_layout!(figure)
        figure
    end
    base = joinpath(output_dir, "Rift2D_Zwaan_Fatbox_fault_metrics")
    save(base * ".pdf", fig; pt_per_unit = 1)
    save(base * ".png", fig; px_per_unit = 300 / 72)
    return fig
end

function main()
    data_dir = resolve_data_directory()
    output_dir = length(ARGS) >= 2 ? abspath(ARGS[2]) : joinpath(data_dir, "figures")
    mkpath(output_dir)

    metadata = read_metadata(joinpath(data_dir, "grid.csv"))
    nx = parse(Int, metadata["nx"])
    ny = parse(Int, metadata["ny"])
    dx_km = parse(Float64, metadata["dx_km"])
    dy_km = parse(Float64, metadata["dy_km"])
    isapprox(dx_km, dy_km; rtol = 1.0e-10) ||
        error("Fatbox extraction requires square pixels; found dx=$dx_km km and dy=$dy_km km")
    get(metadata, "orientation", "") == "rows_y_descending_cols_x_ascending" ||
        error("Unsupported raster orientation in grid.csv")
    x = read_numeric_column(joinpath(data_dir, "x_centers_km.csv"), "x_center_km")
    y_desc = read_numeric_column(joinpath(data_dir, "y_centers_km.csv"), "y_center_km")
    length(x) == nx || error("x-coordinate count does not match grid.csv")
    length(y_desc) == ny || error("y-coordinate count does not match grid.csv")
    crop_rows = count(value -> value >= -DEPTH_CUTOFF_KM, y_desc)
    crop_rows > 0 ||
        error("No raster rows fall within the $(Int(DEPTH_CUTOFF_KM)) km depth crop")
    y = reverse(y_desc[1:crop_rows])
    xlims = (first(x) - dx_km / 2, last(x) + dx_km / 2)
    ylims = (-DEPTH_CUTOFF_KM, first(y_desc) + dy_km / 2)

    times_path = joinpath(data_dir, "times.csv")
    times = read_times(times_path)
    if isempty(times)
        @info "No completed Fatbox snapshots yet; wait for the model to append its first times.csv row, then rerun." times_path
        return nothing
    end
    @info "Snapshot table loaded" count = length(times)
    snapshots = RiftSnapshot[]
    for (step, time_myr) in times
        @info "Processing Fatbox snapshot" step time_myr
        push!(snapshots, make_snapshot(data_dir, step, time_myr, nx, ny, crop_rows, dx_km, x, y_desc))
    end

    fields, colorrange = strain_display(snapshots)
    snapshot_dir = save_snapshot_figures(output_dir, snapshots, x, y, fields, colorrange, xlims, ylims)
    save_evolution_figure(output_dir, snapshots, x, y, fields, colorrange, xlims, ylims)
    save_metrics_figure(output_dir, snapshots)
    println("Figures saved to: $output_dir")
    println("Per-timestep figures saved to: $snapshot_dir")
    println(
        "Processed $(length(snapshots)) snapshots; maximum shown depth is " *
            "$(Int(DEPTH_CUTOFF_KM)) km.",
    )
    current_steps = Set(step for (step, _) in read_times(times_path))
    processed_steps = Set(snapshot.step for snapshot in snapshots)
    new_steps = sort!(collect(setdiff(current_steps, processed_steps)))
    if !isempty(new_steps)
        @warn "New completed snapshots appeared during rendering; rerun to include them" steps = new_steps
    end
    return nothing
end

main()
