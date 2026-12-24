# Figures of `man/preconditioners.md`: the stencil of the FSAI factor, the grids of BPX, measured
# iterations of a subduction model, and the spectrum of the momentum operator of the SolVi setup of
# test/test_preconditioners.jl with Jacobi and FSAI.
# Writes `docs/src/assets/preconditioner_*.svg`.
using JustRelax, JustRelax.JustRelax2D
using ParallelStencil
@init_parallel_stencil(Threads, Float64, 2)
using JustPIC, GeoParams, LinearAlgebra
import JustPIC.GridGeometryUtils as GGU
include(joinpath(@__DIR__, "style.jl"))

const backend = JustRelax.CPUBackend
const JR2D = JustRelax.JustRelax2D
include(joinpath(@__DIR__, "..", "..", "..", "test", "helpers_preconditioners.jl"))

const C = JR_COLORS
set_theme!(merge(JR_THEME, Theme(fontsize = 15)))

# ---------------------------------------------------------------------------------------------
# Stencils of G and of GᵀG around a Vx node
fig_stencil = let
    node = Point2f(2, 1.5)
    west, east, south, north = Point2f(-1, 0), Point2f(1, 0), Point2f(0, -1), Point2f(0, 1)
    names = ("W" => west, "S" => south, "E" => east, "N" => north, "SE" => south + east, "NW" => north + west)
    fig = Figure(size = (680, 300))
    for (col, title, used) in ((1, "one row of G", names[1:2]), (2, "one row of GᵀG", names))
        ax = Axis(fig[1, col]; title, aspect = DataAspect(), titlefont = :regular)
        hidedecorations!(ax)
        hidespines!(ax)
        foreach(x -> lines!(ax, [x, x], [0, 3]; color = C.text, linewidth = 1), 0:4)
        foreach(y -> lines!(ax, [0, 4], [y, y]; color = C.text, linewidth = 1), 0:3)
        scatter!(ax, vec([Point2f(i, j - 0.5) for i in 0:4, j in 1:3]); marker = :rtriangle, markersize = 12, color = C.text)
        for (label, shift) in used
            p = node + shift
            scatter!(ax, p; markersize = 38, color = C.purple)
            text!(ax, p; text = label, align = (:center, :center), color = :white, fontsize = 14)
        end
        scatter!(ax, node; markersize = 38, color = C.blue)
        text!(ax, node; text = "i", align = (:center, :center), color = :white, fontsize = 16)
        limits!(ax, -0.1, 4.1, -0.1, 3.1)
    end
    fig
end
save_asset("preconditioner_stencil", fig_stencil)

# ---------------------------------------------------------------------------------------------
# Additive correction of BPX: every grid scales the restricted residual on its own
fig_levels = let
    fig = Figure(size = (680, 400))
    ax = Axis(fig[1, 1]; aspect = DataAspect())
    hidedecorations!(ax)
    hidespines!(ax)
    levels = (
        (16, 4.6, C.red, "16 × 16 cells", rich("D", Makie.superscript("−1"))),
        (8, 2.3, C.green, "8 × 8 cells", rich("C", Makie.subscript("2"))),
        (4, 0.0, C.green, "4 × 4 cells", rich("C", Makie.subscript("3"))),
    )
    xin, xgrid, xscale, xout, y0 = 0.0, 3.3, 5.6, 8.9, 2.3
    arrow!(a, b, color) = arrows2d!(ax, [Point2f(a)], [Point2f(b)]; argmode = :endpoint, color, shaftwidth = 1.5, tipwidth = 10, tiplength = 10)
    for (n, y, color, label, factor) in levels
        ticks = range(-0.75, 0.75, n + 1)
        linesegments!(ax, [Point2f(xgrid + t, y + s) for t in ticks for s in (-0.75, 0.75)]; color, linewidth = 1)
        linesegments!(ax, [Point2f(xgrid + s, y + t) for t in ticks for s in (-0.75, 0.75)]; color, linewidth = 1)
        text!(ax, xgrid, y - 0.82; text = label, align = (:center, :top), fontsize = 13)
        shift = 0.1 * (y - y0)
        arrow!((xin + 0.5, y0 + shift), (xgrid - 0.9, y), color)
        arrow!((xgrid + 0.85, y), (xscale - 0.6, y), color)
        poly!(ax, Rect2f(xscale - 0.5, y - 0.36, 1.0, 0.72); color = :transparent, strokecolor = color, strokewidth = 1.5)
        text!(ax, xscale, y; text = factor, align = (:center, :center), fontsize = 17)
        arrow!((xscale + 0.6, y), (xout - 0.5, y0 + shift), color)
    end
    text!(ax, xin, y0; text = "R", align = (:center, :center), fontsize = 20)
    text!(ax, xin, y0 - 0.45; text = "residual", align = (:center, :top), fontsize = 13)
    text!(ax, xout, y0; text = "+", align = (:center, :center), fontsize = 26)
    scatter!(ax, xout, y0; markersize = 34, color = :transparent, strokecolor = C.text, strokewidth = 1.5)
    arrow!((xout + 0.45, y0), (xout + 1.15, y0), C.text)
    text!(ax, xout + 1.3, y0; text = "M R", align = (:left, :center), fontsize = 20)
    for (x, label) in ((1.3, "restrict"), (xscale, "scale"), (7.5, "interpolate"))
        text!(ax, x, 5.75; text = label, align = (:center, :center))
    end
    limits!(ax, -0.7, 11.0, -1.35, 6.1)
    fig
end
save_asset("preconditioner_levels", fig_levels)

# ---------------------------------------------------------------------------------------------
# Measured iterations, summed over 5 time steps, of miniapps/DYREL2D/subduction/Subduction2D_DYREL.jl with
# the rheology `init_rheology_nonNewtonian_plastic`, the global penalty and ϵ = 3e-5, on one CPU rank
fig_resolution = let
    cells = [64, 128, 256]
    fig = Figure(size = (560, 300))
    ax = Axis(
        fig[1, 1]; xlabel = "cells", ylabel = "iterations", xscale = log2, yscale = log10,
        xticks = (cells, ["64 × 32", "128 × 64", "256 × 128"]),
        yticks = ([5000, 10000, 20000, 50000], ["5000", "10000", "20000", "50000"]),
    )
    for (label, color, iterations) in (
            ("Jacobi", C.red, [14100, 27000, 50300]),
            ("FSAI", C.blue, [7900, 13800, 27100]),
            ("BPX", C.green, [5900, 6900, 7600]),
        )
        scatterlines!(ax, cells, iterations; color, linewidth = 2, markersize = 9)
        text!(ax, 256, last(iterations); text = label, align = (:left, :center), offset = (10, 0))
    end
    limits!(ax, 56, 340, 4500, 65000)
    fig
end
save_asset("preconditioner_resolution", fig_resolution)

# ---------------------------------------------------------------------------------------------
# SolVi: circular inclusion, 1000 times less viscous than the matrix, in pure shear
function solvi_spectrum(preconditioner; n = 32)
    ni = (n, n)
    dt = 1.0
    grid = Geometry(ni, (2.0, 2.0); origin = (0.0, 0.0))
    rheology = map((1, 2), (1.0, 1.0e-3)) do phase, η
        SetMaterialParams(;
            Phase = phase, Density = ConstantDensity(; ρ = 0.0), Gravity = ConstantGravity(; g = 0.0),
            CompositeRheology = CompositeRheology((LinearViscous(; η),)),
        )
    end
    phase_ratios = PhaseRatios(JustPIC.CPU, 2, ni)
    circle = GGU.Circle((1.0, 1.0), 0.2)
    for (ratios, (xs, ys)) in ((phase_ratios.center, grid.xci), (phase_ratios.vertex, grid.xvi)), j in axes(ratios, 2), i in axes(ratios, 1)
        inside = GGU.inside(GGU.Point(xs[i], ys[j]), circle)
        @index ratios[1, i, j] = inside ? 0.0 : 1.0
        @index ratios[2, i, j] = inside ? 1.0 : 0.0
    end
    stokes = StokesArrays(backend, ni)
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt)
    sides = (left = true, right = true, top = true, bot = true)
    flow_bcs = VelocityBoundaryConditions(; free_slip = sides)
    compute_viscosity!(stokes, phase_ratios, args, rheology, (-Inf, Inf))
    dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, dt; preconditioner, penalty = GlobalPenalty())
    return spectrum((; stokes, dyrel, rheology, phase_ratios, grid, dt, flow_bcs))
end

# Eigenvalues of the preconditioned momentum operator `M A`, assembled column by column
function spectrum(setup)
    (; stokes, dyrel, grid, flow_bcs) = setup
    ctx = (;
        setup..., ϕ = nothing, air_phase = 0, fields = JR2D.dyrel_fields(dyrel, Val(2)),
        dirichlet = JustRelax.velocity_dirichlet(flow_bcs), free_surface = false, ρg = nothing, dim = Val(2),
    )
    A! = frozen_operator(ctx)
    M! = apply_preconditioner(dyrel.preconditioner, ctx)
    V, R, Z = ntuple(_ -> (zero(stokes.V.Vx), zero(stokes.V.Vy)), Val(3))
    flat(X) = mapreduce(vec ∘ momentum_view, vcat, X)
    # `A!` overwrites the ghost velocities, so every column starts from zero
    columns = map([(d, I) for d in 1:2 for I in CartesianIndices(momentum_view(V[d]))]) do (d, I)
        foreach(X -> fill!(X, 0), V)
        momentum_view(V[d])[I] = 1
        A!(R, V)
        M!(Z, R)
        -flat(Z)
    end
    λ = eigvals(reduce(hcat, columns))
    @assert maximum(abs ∘ imag, λ) < 1.0e-8
    return sort(real(λ))
end

function apply_preconditioner(::Jacobi, ctx)
    JR2D.momentum_diagonal!(ctx)
    return (Z, R) -> foreach((z, r, D) -> momentum_view(z) .= momentum_view(r) ./ D, Z, R, ctx.fields.D)
end
function apply_preconditioner(state, ctx)
    JR2D.build!(state, ctx)
    return (Z, R) -> apply!(Z, state, R, ctx.grid.di)
end

init_global_grid(32, 32, 1; init_MPI = !JustRelax.MPI.Initialized(), quiet = true)
fig_spectrum = let
    fig = Figure(size = (680, 210))
    ax = Axis(
        fig[1, 1]; xlabel = "eigenvalue", xscale = log10, xticks = LogTicks(-4:0),
        yticks = ([2, 1], ["Jacobi", "FSAI"]), yticksvisible = false, leftspinevisible = false,
    )
    vlines!(ax, 4; color = C.text, linestyle = :dash, linewidth = 1)
    text!(ax, 3.6, 2.45; text = "bound 4", align = (:right, :bottom))
    for (y, color, preconditioner) in ((2, C.red, Jacobi()), (1, C.blue, FSAI()))
        λ = solvi_spectrum(preconditioner)
        @info preconditioner λmin = first(λ) λmax = last(λ) condition = last(λ) / first(λ)
        # one tick for all eigenvalues that agree to 1 %
        ticks = unique(x -> round(200 * log10(x)), λ)
        linesegments!(ax, [Point2f(x, y + s) for x in ticks for s in (-0.33, 0.33)]; color, linewidth = 1)
    end
    ylims!(ax, 0.5, 2.95)
    fig
end
save_asset("preconditioner_spectrum", fig_spectrum)
