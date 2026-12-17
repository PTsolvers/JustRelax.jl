using ExactFieldSolutions

# Phase 1 (η_left) lies left of the jump at x = 0.5, phase 2 (η_right) right of it, on a uniform
# single-process grid with its origin at x = 0. Each center and vertex holds the fraction of its
# control volume (the cell, or the dual cell clipped at the walls) on either side. The fraction
# is continuous in x, so round-off in the coordinates cannot flip a point lying on the jump.
@inline function solCx_left_fraction(x, dx, lx)
    a, b = max(x - dx / 2, 0), min(x + dx / 2, lx)
    return clamp((0.5 - a) / (b - a), 0, 1)
end

@parallel_indices (i, j) function _solCx_phases!(phases, x, dx, lx, binary)
    f = solCx_left_fraction(x[i], dx, lx)
    f = ifelse(binary, ifelse(f ≥ 0.25, one(f), zero(f)), f)
    @index phases[1, i, j] = f
    @index phases[2, i, j] = 1 - f
    return nothing
end

# `binary_centers = true` makes every center purely weak where at least a quarter of its cell lies
# left of the jump, and purely stiff otherwise, so the middle column of an odd grid (fraction 0.5)
# is weak. The APT stress kernel takes the vertex viscosity as the arithmetic mean of the center
# values, which a half/half middle column would raise on the weak side of the jump.
function solCx_phases!(phase_ratios, grid; binary_centers = false)
    ni = size(phase_ratios.center)
    lx = grid.li[1]
    dx = lx / ni[1]
    @parallel (@idx ni) _solCx_phases!(phase_ratios.center, grid.xci[1], dx, lx, binary_centers)
    @parallel (@idx ni .+ 1) _solCx_phases!(phase_ratios.vertex, grid.xvi[1], dx, lx, false)
    return nothing
end

# reference solution: Stokes2D_SolCx_Zhong1996 (Zhong, 1996), matching the density field of
# solCx_density, ρ = sin(π*y)*cos(π*x), and the viscosity η_left for x < 0.5, η_right for x > 0.5.
#
# solCx_density's ρ (no leading minus) has the opposite sign, at fixed g>0, from the
# body force that makes Stokes2D_SolCx_Zhong1996's own (p, V) solve JustRelax's momentum
# equation (Ry = ... - ρg). Since that equation is linear in the forcing, the whole
# (p, V) pair flips sign together, not pressure alone: both must be negated here.
@parallel_indices (i, j) function _solcx_p!(ps, xci, yci, params)
    ps[i, j] = -Stokes2D_SolCx_Zhong1996((xci[i], yci[j]); params).p
    return nothing
end

@parallel_indices (i, j) function _solcx_vx!(vxs, xvi, yci, params)
    vxs[i, j] = -Stokes2D_SolCx_Zhong1996((xvi[i], yci[j]); params).V.x
    return nothing
end

@parallel_indices (i, j) function _solcx_vy!(vys, xci, yvi, params)
    vys[i, j] = -Stokes2D_SolCx_Zhong1996((xci[i], yvi[j]); params).V.y
    return nothing
end

function solCx_solution(geometry; η_left = 1, η_right = 1.0e6)
    params = (ηA = η_left, ηB = η_right)
    xci, yci = geometry.xci
    xvi, yvi = geometry.xvi

    ps = @zeros(length(xci), length(yci))
    @parallel (@idx size(ps)) _solcx_p!(ps, xci, yci, params)

    vxs = @zeros(length(xvi), length(yci))
    @parallel (@idx size(vxs)) _solcx_vx!(vxs, xvi, yci, params)

    vys = @zeros(length(xci), length(yvi))
    @parallel (@idx size(vys)) _solcx_vy!(vys, xci, yvi, params)

    return (vx = vxs, vy = vys, p = ps)
end

# Discrete Lp error (Σ|e|ᵖ ΔA)^(1/p) at the staggered locations. Pressure is compared with the
# mean removed: free-slip walls leave it defined up to a constant.
function solcx_error(geometry, stokes; order = 2, Δη = 1.0e6)
    Li(A, B) = norm(A .- B, order) * prod(geometry.di)^(1 / order)
    demean(A) = A .- sum(A) / length(A)

    solk = solCx_solution(geometry; η_right = Δη)
    L2_vx = Li(stokes.V.Vx[:, 2:(end - 1)], solk.vx)
    L2_vy = Li(stokes.V.Vy[2:(end - 1), :], solk.vy)
    L2_p = Li(demean(stokes.P), demean(solk.p))

    return L2_vx, L2_vy, L2_p
end

function plot_solCx(geometry, stokes, ρ; cmap = :vik, fun = heatmap!)
    f = Figure(; size = (3000, 1800), fontsize = 28)

    #Density
    ax1 = Axis(f[1, 1]; aspect = 1)
    h1 = fun(ax1, geometry.xci[1], geometry.xci[2], ρ; colormap = cmap)

    xlims!(ax1, (0, 1))
    ylims!(ax1, (0, 1))
    Colorbar(f[1, 2], h1; label = "density")

    # Pressure
    ax1 = Axis(f[1, 3]; aspect = 1)
    h1 = fun(ax1, geometry.xci[1], geometry.xci[2], stokes.P; colormap = cmap)
    xlims!(ax1, (0, 1))
    ylims!(ax1, (0, 1))
    Colorbar(f[1, 4], h1; label = "P")

    # Velocity-x
    ax1 = Axis(f[2, 1]; aspect = 1)
    h1 = fun(ax1, geometry.xvi[1], geometry.xci[2], stokes.V.Vx[:, 2:(end - 1)]; colormap = cmap)
    xlims!(ax1, (0, 1))
    ylims!(ax1, (0, 1))
    Colorbar(f[2, 2], h1; label = "Vx")

    # Velocity-y
    ax1 = Axis(f[2, 3]; aspect = 1)
    h1 = fun(ax1, geometry.xci[1], geometry.xvi[2], stokes.V.Vy[2:(end - 1), :]; colormap = cmap)
    xlims!(ax1, (0, 1))
    ylims!(ax1, (0, 1))
    Colorbar(f[2, 4], h1; label = "Vy")

    save("SolCx.png", f)

    return f
end

function plot_solCx_error(geometry, stokes, Δη; cmap = :vik)
    solc = solCx_solution(geometry; η_right = Δη)

    # Plot
    f = Figure(; size = (1200, 1000), fontsize = 20)

    # ROW 1: PRESSURE
    # Numerical pressure
    ax1 = Axis(f[1, 1]; aspect = 1, title = "numerical")
    h1 = heatmap!(
        ax1,
        geometry.xci[1],
        geometry.xci[2],
        Array(stokes.P);
        colormap = cmap,
        colorrange = extrema(stokes.P),
    )
    xlims!(ax1, (0, 1))
    ylims!(ax1, (0, 1))
    # Colorbar(f[1,2], h1, label="Pressure")

    ax1.xticks = 0:1
    ax1.yticks = 0:1

    hidexdecorations!(ax1)

    # Analytical pressure
    ax1 = Axis(f[1, 2]; aspect = 1, title = "analytical")
    h1 = heatmap!(
        ax1,
        geometry.xci[1],
        geometry.xci[2],
        Array(solc.p);
        colormap = cmap,
        colorrange = extrema(stokes.P),
    )
    xlims!(ax1, (0, 1))
    ylims!(ax1, (0, 1))
    Colorbar(f[1, 3], h1; label = "P", width = 20, height = 300, tellheight = true)

    ax1.xticks = 0:1
    ax1.yticks = 0:1

    hidexdecorations!(ax1)
    hideydecorations!(ax1)

    # Pressure error
    ax1 = Axis(f[1, 4]; aspect = 1)
    h1 = heatmap!(
        ax1,
        geometry.xci[1],
        geometry.xci[2],
        log10.(err1(Array(stokes.P), Array(solc.p)));
        colormap = :batlow,
    )
    xlims!(ax1, (0, 1))
    ylims!(ax1, (0, 1))
    Colorbar(f[1, 5], h1; label = "log10 error P")

    ax1.xticks = 0:1
    ax1.yticks = 0:1

    hidexdecorations!(ax1)
    hideydecorations!(ax1)

    # ROW 2: Velocity-x
    # Numerical
    ax1 = Axis(f[2, 1]; aspect = 1)
    h1 = heatmap!(ax1, geometry.xvi[1], geometry.xci[2], Array(stokes.V.Vx[:, 2:(end - 1)]); colormap = cmap)
    xlims!(ax1, (0, 1))
    ylims!(ax1, (0, 1))

    ax1.xticks = 0:1
    ax1.yticks = 0:1

    hidexdecorations!(ax1)

    ax1 = Axis(f[2, 2]; aspect = 1)
    h1 = heatmap!(ax1, geometry.xvi[1], geometry.xci[2], Array(solc.vx); colormap = cmap)
    xlims!(ax1, (0, 1))
    ylims!(ax1, (0, 1))
    Colorbar(f[2, 3], h1; label = "Vx", width = 20, height = 300, tellheight = true)

    ax1.xticks = 0:1
    ax1.yticks = 0:1

    hidexdecorations!(ax1)
    hideydecorations!(ax1)

    ax1 = Axis(f[2, 4]; aspect = 1)
    h1 = heatmap!(
        ax1,
        geometry.xvi[1],
        geometry.xci[2],
        log10.(err1(Array(stokes.V.Vx[:, 2:(end - 1)]), Array(solc.vx)));
        colormap = :batlow,
    )
    xlims!(ax1, (0, 1))
    ylims!(ax1, (0, 1))
    Colorbar(f[2, 5], h1; label = "log10 error Vx", width = 20, tellheight = true)

    ax1.xticks = 0:1
    ax1.yticks = 0:1

    hidexdecorations!(ax1)
    hideydecorations!(ax1)

    # ROW 3: Velocity-y
    # Numerical
    ax1 = Axis(f[3, 1]; aspect = 1)
    h1 = heatmap!(ax1, geometry.xci[1], geometry.xvi[2], Array(stokes.V.Vy[2:(end - 1), :]); colormap = cmap)
    xlims!(ax1, (0, 1))
    ylims!(ax1, (0, 1))

    ax1.xticks = 0:1
    ax1.yticks = 0:1

    ax1 = Axis(f[3, 2]; aspect = 1)
    h1 = heatmap!(ax1, geometry.xci[1], geometry.xvi[2], Array(solc.vy); colormap = cmap)
    xlims!(ax1, (0, 1))
    ylims!(ax1, (0, 1))
    Colorbar(f[3, 3], h1; label = "Vy", width = 20, height = 300, tellheight = true)

    ax1.xticks = 0:1
    ax1.yticks = 0:1
    hideydecorations!(ax1)

    ax1 = Axis(f[3, 4]; aspect = 1)
    h1 = heatmap!(
        ax1,
        geometry.xci[1],
        geometry.xvi[2],
        log10.(err1(Array(stokes.V.Vy[2:(end - 1), :]), Array(solc.vy)));
        colormap = :batlow,
    )
    xlims!(ax1, (0, 1))
    ylims!(ax1, (0, 1))
    Colorbar(f[3, 5], h1; label = "log10 error Vy", width = 20, tellheight = true)

    ax1.xticks = 0:1
    ax1.yticks = 0:1

    hideydecorations!(ax1)

    save("SolCx_error.png", f)

    return f
end

err1(A::AbstractArray, B::AbstractArray) = @. abs(A - B)
err2(A::AbstractArray, B::AbstractArray) = @. √(((A - B)^2))
