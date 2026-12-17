# Analytical solution for a viscous sphere of radius rc and viscosity Δη in an infinite matrix of
# viscosity 1, with the far-field velocity εbg * (x, y, -2z). The strain rate inside the sphere is
# uniform, 5 / (2Δη + 3) times the far-field value, and the pressure there is zero:
#   J. D. Eshelby. The determination of the elastic field of an ellipsoidal inclusion, and related
#   problems. Proceedings of the Royal Society of London A, 241:376–396, 1957.
# An incompressible elastic solid and a viscous fluid obey the same equations, with the shear modulus
# in place of the viscosity and the displacement in place of the velocity.
# `X` is the position relative to the center of the sphere.
function solvi3D_point(X, Δη, rc, εbg)
    EX = εbg .* (X[1], X[2], -2 * X[3])
    r = hypot(X...)
    r ≤ rc && return (V = 5 / (2 * Δη + 3) .* EX, p = 0.0)
    α = 2 * (1 - Δη) / (2 * Δη + 3)
    q = rc / r
    XEX = sum(X .* EX) / r^2
    V = @. (1 + α * q^5) * EX + 5 / 2 * α * (q^3 - q^5) * XEX * X
    return (; V, p = 5 * α * q^3 * XEX)
end

# analytical solution on the staggered grid, without ghost nodes
function solvi3D_solution(geometry, Δη, rc, εbg)
    (; xci, xvi, li) = geometry
    solution(x, y, z) = solvi3D_point((x, y, z) .- li ./ 2, Δη, rc, εbg)
    return (
        vx = [solution(x, y, z).V[1] for x in xvi[1], y in xci[2], z in xci[3]],
        vy = [solution(x, y, z).V[2] for x in xci[1], y in xvi[2], z in xci[3]],
        vz = [solution(x, y, z).V[3] for x in xci[1], y in xci[2], z in xvi[3]],
        p = [solution(x, y, z).p for x in xci[1], y in xci[2], z in xci[3]],
    )
end

# Write the analytical velocity into every velocity node, ghost nodes included. With no face set
# to free_slip or no_slip, `flow_bcs!` leaves the wall values untouched.
function solvi3D_velocity!(stokes, grid, li, Δη, rc, εbg)
    for (i, V) in enumerate((stokes.V.Vx, stokes.V.Vy, stokes.V.Vz))
        xi = grid.xi_vel[i]
        V .= PTArray(backend)([solvi3D_point((x, y, z) .- li ./ 2, Δη, rc, εbg).V[i] for x in xi[1], y in xi[2], z in xi[3]])
    end
    return nothing
end

# discrete Lp norms (Σ|e|^p ΔV)^(1/p) of the errors in Vx, Vy, Vz, and P (mean removed)
function Li_error(geometry, stokes, Δη, εbg, rc; order = 2)
    sol = solvi3D_solution(geometry, Δη, rc, εbg)
    Li(A, B) = norm(A .- B, order) * prod(geometry.di)^(1 / order)
    zero_mean(A) = A .- sum(A) / length(A)

    return (
        vx = Li(Array(stokes.V.Vx)[:, 2:(end - 1), 2:(end - 1)], sol.vx),
        vy = Li(Array(stokes.V.Vy)[2:(end - 1), :, 2:(end - 1)], sol.vy),
        vz = Li(Array(stokes.V.Vz)[2:(end - 1), 2:(end - 1), :], sol.vz),
        p = Li(zero_mean(Array(stokes.P)), zero_mean(sol.p)),
    )
end

# numerical solution, analytical solution, and error on the y-z plane through the center
function plot(stokes, geometry, Δη, εbg, rc; cmap = :vik)
    (; xci, xvi, li, ni) = geometry
    sol = solvi3D_solution(geometry, Δη, rc, εbg)
    i = ni[1] ÷ 2 + 1
    θ = LinRange(0, 2π, 100)
    circle = @.(rc * cos(θ) + li[2] / 2), @.(rc * sin(θ) + li[3] / 2)

    f = Figure(; size = (1500, 1200), fontsize = 20)
    fields = (
        ("P", xci[2], xci[3], Array(stokes.P)[i, :, :], sol.p[i, :, :]),
        ("Vy", xvi[2], xci[3], Array(stokes.V.Vy)[i + 1, :, 2:(end - 1)], sol.vy[i, :, :]),
        ("Vz", xci[2], xvi[3], Array(stokes.V.Vz)[i + 1, 2:(end - 1), :], sol.vz[i, :, :]),
    )
    for (row, (name, y, z, numerical, analytical)) in enumerate(fields)
        limit = maximum(abs, analytical)
        panels = (
            ("numerical", numerical, (-limit, limit)),
            ("analytical", analytical, (-limit, limit)),
            ("error", numerical .- analytical, Makie.automatic),
        )
        for (col, (title, A, colorrange)) in enumerate(panels)
            ax = Axis(f[row, 2col - 1]; title = "$name $title", aspect = DataAspect())
            h = heatmap!(ax, y, z, A; colormap = cmap, colorrange)
            lines!(ax, circle...; linewidth = 3, color = :black)
            Colorbar(f[row, 2col], h)
        end
    end

    save("SolVi3D.png", f)

    return f
end
