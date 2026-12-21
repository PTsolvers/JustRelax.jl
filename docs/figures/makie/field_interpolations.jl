# Sketches of the staggered-grid layout and of the interpolations between staggered locations
# used by the stress update (`man/field_interpolations.md`). Writes
# `docs/src/assets/field_interpolations_*.svg`. Needs CairoMakie (in `docs/Project.toml`):
#
#     julia --project=docs --startup-file=no docs/figures/makie/field_interpolations.jl
#
# Marker language shared by all panels: squares = cell centers, circles = vertices (2D) or
# edges (3D), triangles = velocity faces; filled = owned/valid, hollow = ghost or masked.
include(joinpath(@__DIR__, "style.jl"))

const C = JR_COLORS
const ORANGE = colorant"#D9822B"   # third 3D edge family
const AIR = RGBAf(0.6, 0.6, 0.6, 0.25)
const CELL = (color = C.text, linewidth = 1)
const MS = 15                      # marker size

set_theme!(merge(JR_THEME, Theme(fontsize = 15)))

function sketch_axis(pos; title = "", kw...)
    ax = Axis(pos; title, aspect = DataAspect(), titlefont = :regular, kw...)
    hidedecorations!(ax)
    hidespines!(ax)
    return ax
end

grid_lines!(ax, xs, ys) = (
    foreach(x -> lines!(ax, [x, x], [first(ys), last(ys)]; CELL...), xs);
    foreach(y -> lines!(ax, [first(xs), last(xs)], [y, y]; CELL...), ys)
)

center_marker!(ax, p; filled = true, color = C.blue, markersize = MS) =
    scatter!(ax, p; marker = :rect, markersize, color = filled ? color : :transparent, strokecolor = color, strokewidth = 1.5)
vertex_marker!(ax, p; filled = true, color = C.red, markersize = MS) =
    scatter!(ax, p; marker = :circle, markersize, color = filled ? color : :transparent, strokecolor = color, strokewidth = 1.5)
face_marker!(ax, p, marker; filled = true) =
    scatter!(ax, p; marker, markersize = MS, color = filled ? C.green : :transparent, strokecolor = C.green, strokewidth = 1.5)

# arrows from each point of `from` to `to`, stopping `gap` short of both ends
function feed!(ax, from, to; color = C.text, gap = 0.12)
    for p in from
        d = to - p
        u = d / sqrt(sum(abs2, d))
        arrows2d!(ax, [p + gap * u], [d - 2gap * u]; color, shaftwidth = 1.5, tipwidth = 8, tiplength = 9)
    end
    return nothing
end

highlight!(ax, p) = scatter!(ax, [p]; marker = :circle, markersize = 34, color = :transparent, strokecolor = C.text, strokewidth = 1.2)

# ---------------------------------------------------------------------------------------------
# (a) 2D layout of a 3 × 3 grid: owned components and ghost velocities
fig_layout = let nx = 3, ny = 3
    fig = Figure(size = (700, 360))
    ax = sketch_axis(fig[1, 1])
    grid_lines!(ax, 0:nx, 0:ny)
    # Vx: (nx + 1, ny + 2), the outer rows are ghosts; Vy: (nx + 2, ny + 1)
    vx = [Point2f(i, j - 0.5) for i in 0:nx, j in 0:(ny + 1)]
    vy = [Point2f(i - 0.5, j) for i in 0:(nx + 1), j in 0:ny]
    ghost_vx = [p[2] < 0 || p[2] > ny for p in vx]
    ghost_vy = [p[1] < 0 || p[1] > nx for p in vy]
    face_marker!(ax, vec(vx[.!ghost_vx]), :rtriangle)
    face_marker!(ax, vec(vx[ghost_vx]), :rtriangle; filled = false)
    face_marker!(ax, vec(vy[.!ghost_vy]), :utriangle)
    face_marker!(ax, vec(vy[ghost_vy]), :utriangle; filled = false)
    center_marker!(ax, vec([Point2f(i - 0.5, j - 0.5) for i in 1:nx, j in 1:ny]))
    vertex_marker!(ax, vec([Point2f(i, j) for i in 0:nx, j in 0:ny]))
    xlims!(ax, -0.8, nx + 0.8)
    ylims!(ax, -0.8, ny + 0.8)
    m(marker, color; filled = true) = MarkerElement(; marker, markersize = MS, color = filled ? color : :transparent, strokecolor = color, strokewidth = 1.5)
    Legend(
        fig[1, 2],
        [m(:rect, C.blue), m(:circle, C.red), m(:rtriangle, C.green), m(:utriangle, C.green), m(:utriangle, C.green; filled = false)],
        [
            "centers  (nx, ny)\nP, τxx, τyy, εxx, εyy, η",
            "vertices  (nx+1, ny+1)\nτxy, εxy, ηv",
            "x-faces  (nx+1, ny+2)\nVx",
            "y-faces  (nx+2, ny+1)\nVy",
            "ghost velocities",
        ];
        rowgap = 8, halign = :left,
    )
    colsize!(fig.layout, 1, Relative(0.52))
    fig
end

# ---------------------------------------------------------------------------------------------
# (b) 2D stencils of the trial stress of components away from their owner
fig_stencils = let
    fig = Figure(size = (700, 300))
    axl = sketch_axis(fig[1, 1]; title = "shear at a center")
    axr = sketch_axis(fig[1, 2]; title = "normals at a vertex")
    for ax in (axl, axr)
        grid_lines!(ax, 0:2, 0:2)
        xlims!(ax, -0.25, 2.25)
    end
    # center (1.5, 1.5) of the upper-right cell takes the mean of its four vertices
    c = Point2f(1.5, 1.5)
    vs = [Point2f(1, 1), Point2f(2, 1), Point2f(1, 2), Point2f(2, 2)]
    vertex_marker!(axl, vs)
    center_marker!(axl, [c])
    highlight!(axl, c)
    feed!(axl, vs, c; color = C.red)
    text!(axl, 1.0, -0.2; text = L"\bar{T}_{xy} = \frac{1}{4}\sum_{v=1}^{4} T_{xy,v}", fontsize = 17, align = (:center, :top))
    # vertex (1, 1) takes the mean of its four cells
    v = Point2f(1, 1)
    cs = [Point2f(0.5, 0.5), Point2f(1.5, 0.5), Point2f(0.5, 1.5), Point2f(1.5, 1.5)]
    center_marker!(axr, cs)
    vertex_marker!(axr, [v])
    highlight!(axr, v)
    feed!(axr, cs, v; color = C.blue)
    text!(axr, 1.0, -0.2; text = L"\bar{T}_{ii} = \frac{1}{4}\sum_{c=1}^{4} T_{ii,c}", fontsize = 17, align = (:center, :top))
    ylims!(axr, -0.85, 2.1)
    ylims!(axl, -0.85, 2.1)
    fig
end

# ---------------------------------------------------------------------------------------------
# (c) 3D cell: the three edge families, and the stencils of an edge and of a center
proj(x, y, z) = Point2f(x + 0.4 * y, z + 0.42 * y)
proj(p) = proj(p...)
const EDGE_COLORS = (C.red, C.purple, ORANGE)

function box!(ax, lo, hi; kw...)
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    for (a, b) in (
            ((x0, y0, z0), (x1, y0, z0)), ((x0, y1, z0), (x1, y1, z0)), ((x0, y0, z1), (x1, y0, z1)), ((x0, y1, z1), (x1, y1, z1)),
            ((x0, y0, z0), (x0, y1, z0)), ((x1, y0, z0), (x1, y1, z0)), ((x0, y0, z1), (x0, y1, z1)), ((x1, y0, z1), (x1, y1, z1)),
            ((x0, y0, z0), (x0, y0, z1)), ((x1, y0, z0), (x1, y0, z1)), ((x0, y1, z0), (x0, y1, z1)), ((x1, y1, z0), (x1, y1, z1)),
        )
        lines!(ax, [proj(a), proj(b)]; color = C.text, linewidth = 1, kw...)
    end
    return nothing
end

# edge midpoints of the unit cell [0, 1]³: yz edges run along x, xz along y, xy along z
yz_edges(o = (0, 0, 0)) = [Point3f(o .+ (0.5, j, k)) for j in 0:1, k in 0:1]
xz_edges(o = (0, 0, 0)) = [Point3f(o .+ (i, 0.5, k)) for i in 0:1, k in 0:1]
xy_edges(o = (0, 0, 0)) = [Point3f(o .+ (i, j, 0.5)) for i in 0:1, j in 0:1]

fig_3d = let
    fig = Figure(size = (720, 400))
    axl = sketch_axis(fig[1, 1]; title = "shear at a center")
    axr = sketch_axis(fig[1, 2]; title = "yz edge: normals and xz shear")
    # left: one cell, all edges, the center taking the mean of its four yz edges
    box!(axl, (0, 0, 0), (1, 1, 1))
    for (edges, color) in zip((yz_edges(), xz_edges(), xy_edges()), EDGE_COLORS)
        vertex_marker!(axl, vec(proj.(edges)); color, markersize = 13)
    end
    c = Point3f(0.5, 0.5, 0.5)
    center_marker!(axl, [proj(c)])
    feed!(axl, vec(proj.(yz_edges())), proj(c); color = C.red, gap = 0.08)
    text!(axl, proj(0.5, 0.0, 0.0) + Point2f(0.1, -0.12); text = L"\bar{T}_{yz} = \frac{1}{4}\sum_{4\ \mathrm{edges}} T_{yz}", align = (:center, :top), fontsize = 16)
    xlims!(axl, -0.2, 1.6)
    ylims!(axl, -0.6, 1.5)
    # right: 1 × 2 × 2 cells around the yz edge at (lx/2, 1, 1), drawn longer in x for legibility
    lx = 1.6
    for j in 0:1, k in 0:1
        box!(axr, (0, j, k), (lx, j + 1, k + 1); linewidth = 0.8)
    end
    e = Point3f(lx / 2, 1, 1)
    cs = vec([Point3f(lx / 2, j + 0.5, k + 0.5) for j in 0:1, k in 0:1])
    xz = vec([Point3f(i * lx, j + 0.5, 1) for i in 0:1, j in 0:1])
    center_marker!(axr, proj.(cs); markersize = 13)
    vertex_marker!(axr, proj.(xz); color = C.purple, markersize = 13)
    vertex_marker!(axr, [proj(e)]; color = C.red, markersize = 18)
    feed!(axr, proj.(cs), proj(e); color = C.blue, gap = 0.07)
    feed!(axr, proj.(xz), proj(e); color = C.purple, gap = 0.07)
    xlims!(axr, -0.1, lx + 0.9)
    ylims!(axr, -0.1, 2.9)
    m(color) = MarkerElement(; marker = :circle, markersize = 13, color, strokecolor = color, strokewidth = 1.5)
    Legend(
        fig[2, 1:2],
        [MarkerElement(; marker = :rect, markersize = 13, color = C.blue), m(C.red), m(C.purple), m(ORANGE)],
        ["center (nx, ny, nz)", "yz edges (nx, ny+1, nz+1)", "xz edges (nx+1, ny, nz+1)", "xy edges (nx+1, ny+1, nz)"];
        orientation = :horizontal, colgap = 12, nbanks = 2,
    )
    rowgap!(fig.layout, 4)
    fig
end

# ---------------------------------------------------------------------------------------------
# (d) a stiff cell among weak vertices: interpolated strain rate × local viscosity versus the
# mean of the owners' trial stresses. G dt = 1e21 Pa s, εxy = 1e-14 1/s at the four vertices,
# no old stress.
visco_elastic(η, Gdt) = η / (1 + η / Gdt)
const GDT, ε_v, η_c, η_v = 1.0e21, 1.0e-14, 1.0e23, 5.0e18
const τ_wrong = 2 * visco_elastic(η_c, GDT) * ε_v   # 2 η_ve,c av(ε)
const τ_owner = 2 * visco_elastic(η_v, GDT) * ε_v   # av(2 η_ve,v ε)

fig_defect = let
    fig = Figure(size = (700, 330))
    ax = sketch_axis(fig[1, 1])
    poly!(ax, Rect2f(0, 0, 1, 1); color = RGBAf(0.25, 0.39, 0.85, 0.18), strokecolor = C.text, strokewidth = 1)
    center_marker!(ax, [Point2f(0.5, 0.5)])
    vs = [Point2f(0, 0), Point2f(1, 0), Point2f(0, 1), Point2f(1, 1)]
    vertex_marker!(ax, vs)
    text!(ax, 0.5, 0.6; text = L"\eta = 10^{23}", align = (:center, :bottom), fontsize = 14)
    text!(ax, 0.5, 1.12; text = L"\eta_v = 5\cdot 10^{18},\ \dot\varepsilon_{xy} = 10^{-14}", align = (:center, :bottom), fontsize = 14)
    text!(ax, 0.5, -0.12; text = L"G\Delta t = 10^{21}\ \mathrm{Pa\,s}", align = (:center, :top), fontsize = 14)
    xlims!(ax, -0.5, 1.5)
    ylims!(ax, -0.45, 1.5)
    bx = Axis(
        fig[1, 2]; yscale = log10, ylabel = "τxy trial at the center [MPa]",
        xticks = ([1, 2], ["center viscosity ×\ninterpolated ε̇", "mean of the vertex\ntrial stresses"]),
        yticks = ([0.1, 1, 10], ["0.1", "1", "10"]),
    )
    barplot!(bx, [1, 2], [τ_wrong, τ_owner] ./ 1.0e6; color = [C.red, C.blue], gap = 0.45, fillto = 0.03)
    text!(bx, [1, 2], [τ_wrong, τ_owner] ./ 1.0e6; text = [string(round(τ_wrong / 1.0e6; sigdigits = 3)), string(round(τ_owner / 1.0e6; sigdigits = 3))], align = (:center, :bottom), offset = (0, 3))
    ylims!(bx, 0.03, 60)
    colsize!(fig.layout, 1, Relative(0.42))
    fig
end

# ---------------------------------------------------------------------------------------------
# (e) free surface: masked centers and vertices of a stair-stepped surface
fig_free_surface = let nx = 5, ny = 3, h = (2, 2, 1, 1, 1)
    rock = [j ≤ h[i] for i in 1:nx, j in 1:ny]
    isrock(i, j) = 1 ≤ i ≤ nx && 1 ≤ j ≤ ny && rock[i, j]
    # a face carries rock when one of its two cells does; walls clamp onto the inner cell
    vx_valid(i, j) = isrock(clamp(i, 1, nx), j) || isrock(clamp(i + 1, 1, nx), j)   # face x = i, row j
    vy_valid(i, j) = isrock(i, clamp(j, 1, ny)) || isrock(i, clamp(j + 1, 1, ny))   # face y = j, column i
    # vertex (x, y) = (i, j): the four faces through it carry rock, as does one of its cells
    vertex_valid(i, j) = vx_valid(i, clamp(j + 1, 1, ny)) && vx_valid(i, clamp(j, 1, ny)) &&
        vy_valid(clamp(i + 1, 1, nx), j) && vy_valid(clamp(i, 1, nx), j) &&
        any(isrock(i + a, j + b) for a in 0:1, b in 0:1)
    fig = Figure(size = (720, 300))
    axl = sketch_axis(fig[1, 1]; title = "shear at a center: divisor 4")
    axr = sketch_axis(fig[1, 2]; title = "normals at a vertex: valid cells")
    for ax in (axl, axr)
        for i in 1:nx, j in 1:ny
            rock[i, j] || poly!(ax, Rect2f(i - 1, j - 1, 1, 1); color = AIR, strokewidth = 0)
        end
        grid_lines!(ax, 0:nx, 0:ny)
        lines!(ax, [0, 2, 2, 5], [2, 2, 1, 1]; color = C.text, linewidth = 3)
        cells = vec([(i, j) for i in 1:nx, j in 1:ny])
        center_marker!(ax, [Point2f(i - 0.5, j - 0.5) for (i, j) in cells if rock[i, j]]; markersize = 12)
        center_marker!(ax, [Point2f(i - 0.5, j - 0.5) for (i, j) in cells if !rock[i, j]]; filled = false, markersize = 12)
        verts = vec([(i, j) for i in 0:nx, j in 0:ny])
        vertex_marker!(ax, [Point2f(i, j) for (i, j) in verts if vertex_valid(i, j)]; markersize = 12)
        vertex_marker!(ax, [Point2f(i, j) for (i, j) in verts if !vertex_valid(i, j)]; filled = false, markersize = 12)
        xlims!(ax, -0.3, nx + 0.3)
        ylims!(ax, -0.85, ny + 0.3)
    end
    # center (3.5, 0.5): its two upper vertices are masked and count as zero
    c = Point2f(3.5, 0.5)
    vs = [Point2f(3, 0), Point2f(4, 0), Point2f(3, 1), Point2f(4, 1)]
    highlight!(axl, c)
    feed!(axl, vs, c; color = C.red)
    text!(axl, 3, 1; text = "0", align = (:right, :bottom), offset = (-3, 3), color = C.red, fontsize = 14)
    text!(axl, 4, 1; text = "0", align = (:left, :bottom), offset = (3, 3), color = C.red, fontsize = 14)
    text!(axl, 2.5, -0.35; text = L"\bar{T}_{xy} = (T_1 + T_2 + 0 + 0)/4", align = (:center, :top), fontsize = 15)
    # vertex (2, 1): three valid cells, one air cell left out
    v = Point2f(2, 1)
    cs = [Point2f(1.5, 0.5), Point2f(2.5, 0.5), Point2f(1.5, 1.5)]
    highlight!(axr, v)
    feed!(axr, cs, v; color = C.blue)
    text!(axr, 2.5, -0.35; text = L"\bar{T}_{ii} = (T_1 + T_2 + T_3)/3", align = (:center, :top), fontsize = 15)
    fig
end

# ---------------------------------------------------------------------------------------------
# (f) shear heating of a cell: mean of the owners' dissipation versus product of means
fig_shear_heating = let η = [1, 1, 100, 100], ε = [1, 1, -0.03, -0.03]
    τ = 2 .* η .* ε
    owner_mean = 2 * sum(τ .* ε) / 4                  # mean of 2 τ ε over the owners
    product = 2 * (sum(τ) / 4) * (sum(ε) / 4)          # 2 av(τ) av(ε)
    fig = Figure(size = (520, 280))
    ax = Axis(
        fig[1, 1]; ylabel = "shear dissipation",
        xticks = ([1, 2], ["mean over owners\nof 2τε̇", "2 × mean τ\n× mean ε̇"]),
    )
    hlines!(ax, 0; color = C.text, linewidth = 1)
    barplot!(ax, [1, 2], [owner_mean, product]; color = [C.blue, C.red], gap = 0.45)
    text!(
        ax, [1, 2], [owner_mean, product]; text = [string(round(owner_mean; digits = 2)), string(round(product; digits = 2))],
        align = [(:center, :bottom), (:center, :top)], offset = [(0, 3), (0, -3)],
    )
    ylims!(ax, -2.8, 3.0)
    fig
end

save_asset("field_interpolations_layout2D", fig_layout)
save_asset("field_interpolations_stencils2D", fig_stencils)
save_asset("field_interpolations_stencils3D", fig_3d)
save_asset("field_interpolations_stiff_cell", fig_defect)
save_asset("field_interpolations_free_surface", fig_free_surface)
save_asset("field_interpolations_shear_heating", fig_shear_heating)
