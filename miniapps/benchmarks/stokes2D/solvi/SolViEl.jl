# include benchmark related functions
include("vizSolVi.jl")

# Analytical solution for a Maxwell inclusion in a Maxwell matrix of viscosity 1, with the same shear
# modulus G everywhere, loaded from rest at time t = 0 by the far-field velocity εbg * (-x, y).
# By the correspondence principle, the fields relax from the uniform elastic response at t = 0 to
# the viscous solution of Schmid and Podladchikov (2003).
function solviel_factors(Δη, G, t)
    Δη == 1 && throw(ArgumentError("Δη = 1 has no inclusion, and the pressure factor is singular"))
    θ = 2 * Δη / (G * (1 + Δη)) # relaxation time of the inclusion problem
    τm = 1 / G # Maxwell time of the matrix
    return (V = 1 - exp(-t / θ), p = 1 - (θ * exp(-t / θ) - τm * exp(-t / τm)) / (θ - τm))
end

function solviel_solution(geometry, Δη, rc, εbg, G, t)
    (; xci, xvi, li) = geometry
    viscous = solvi_solution(geometry, Δη, rc, εbg)
    f = solviel_factors(Δη, G, t)
    vx0 = [-εbg * (x - li[1] / 2) for x in xvi[1], _ in xci[2]]
    vy0 = [εbg * (y - li[2] / 2) for _ in xci[1], y in xvi[2]]
    return (
        p = f.p .* viscous.p,
        vx = @.(vx0 + f.V * (viscous.vx - vx0)),
        vy = @.(vy0 + f.V * (viscous.vy - vy0)),
    )
end

function solvi_viscosity(xci, ni, li, rc, η0, ηi)
    cx, cy = li ./ 2
    η = fill(η0, ni...)
    Rad2 = [(x - cx)^2 + (y - cy)^2 for x in xci[1], y in xci[2]]
    η[Rad2 .< rc^2] .= ηi

    return η
end

function solViEl(;
        Δη = 1.0e1, # the iterations per time step grow steeply with the contrast (> 1e5 for 1e3 at 64²)
        nx = 64,
        ny = 64,
        lx = 2.0e0,
        ly = 2.0e0,
        rc = 0.2,
        εbg = 1.0e0,
        G = 1.0e0, # shear modulus of the matrix and the inclusion
        ttot = 1.0e0, # total simulation time; the Maxwell time of the matrix is 1 / G
        nt = 16, # number of time steps
        init_MPI = !JustRelax.MPI.Initialized(),
        finalize_MPI = false,
    )
    ## Spatial domain: This object represents a rectangular domain decomposed into a Cartesian product of cells
    # Here, we only explicitly store local sizes, but for some applications
    # concerned with strong scaling, it might make more sense to define global sizes,
    # independent of (MPI) parallelization
    ni = nx, ny # number of nodes in x- and y-
    li = lx, ly  # domain length in x- and y-
    origin = zero(nx), zero(ny)
    igg = IGG(init_global_grid(nx, ny, 1; init_MPI = init_MPI)...) #init MPI
    di = @. li / (nx_g(), ny_g()) # grid step in x- and -y
    grid = Geometry(ni, li; origin = origin)
    (; xci, xvi) = grid # nodes at the center and vertices of the cells

    ## (Physical) Time domain and discretization
    dt = ttot / nt

    ## Allocate arrays needed for every Stokes problem
    # general stokes arrays
    stokes = StokesArrays(backend, ni)
    # general numerical coeffs for PT stokes
    pt_stokes = PTStokesCoeffs(li, di)

    ## Setup-specific parameters and fields
    η0 = 1.0e0  # matrix viscosity
    ηi = Δη # inclusion viscosity
    η0 = solvi_viscosity(xci, ni, li, rc, η0, ηi) # viscosity field
    (; η) = stokes.viscosity
    η .= PTArray(backend)(η0)
    Gc = @fill(G, ni...)
    Kb = @fill(Inf, ni...)
    ρg = @zeros(ni...), @zeros(ni...)

    ## Boundary conditions
    # Analytical velocity on every wall, ghost nodes included. No face is free_slip nor no_slip,
    # so `flow_bcs!` leaves the values written before each time step untouched.
    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = false, right = false, top = false, bot = false),
        no_slip = (left = false, right = false, top = false, bot = false),
    )
    params = (mm = 1.0, mc = ηi, rc, gr = 0.0, er = -εbg)
    Vviscous(x, y) = Stokes2D_Schmid2003_circle([x - lx / 2, y - ly / 2]; params).V
    xi_vx, xi_vy = grid.xi_vel[1], grid.xi_vel[2]
    Vx0 = PTArray(backend)([-εbg * (x - lx / 2) for x in xi_vx[1], _ in xi_vx[2]])
    Vy0 = PTArray(backend)([εbg * (y - ly / 2) for _ in xi_vy[1], y in xi_vy[2]])
    Vx∞ = PTArray(backend)([Vviscous(x, y)[1] for x in xi_vx[1], y in xi_vx[2]])
    Vy∞ = PTArray(backend)([Vviscous(x, y)[2] for x in xi_vy[1], y in xi_vy[2]])

    # Physical time loop
    local iters
    iterMax = 100.0e3
    for it in 1:nt
        f = solviel_factors(Δη, G, it * dt).V
        @. stokes.V.Vx = Vx0 + f * (Vx∞ - Vx0)
        @. stokes.V.Vy = Vy0 + f * (Vy∞ - Vy0)
        flow_bcs!(stokes, flow_bcs) # apply boundary conditions
        update_halo!(@velocity(stokes)...)

        iters = solve!(
            stokes,
            pt_stokes,
            grid,
            flow_bcs,
            ρg,
            Kb,
            Gc,
            dt,
            igg;
            kwargs = (;
                iterMax,
                nout = 1.0e3,
                b_width = (4, 4, 1),
                verbose = true,
            )
        )
        iters.iter > iterMax && error("time step $it did not converge within $iterMax iterations")
    end

    finalize_global_grid(; finalize_MPI = finalize_MPI)

    return (ni = ni, xci = xci, xvi = xvi, li = li, di = di), stokes, iters
end

# The time step is refined with the grid, because the solver is first order in time.
function multiple_solViEl(; Δη = 1.0e1, lx = 2.0e0, ly = 2.0e0, rc = 0.2, εbg = 1.0e0, G = 1.0e0, ttot = 1.0e0, nrange::UnitRange = 4:8)
    L1_vx, L1_vy, L1_p = Float64[], Float64[], Float64[]
    for i in nrange
        nx = ny = 2^i
        geometry, stokes, iters = solViEl(;
            Δη = Δη,
            nx = nx,
            ny = ny,
            lx = lx,
            ly = ly,
            rc = rc,
            εbg = εbg,
            G = G,
            ttot = ttot,
            nt = nx ÷ 4,
            init_MPI = !JustRelax.MPI.Initialized(),
            finalize_MPI = false,
        )
        sol = solviel_solution(geometry, Δη, rc, εbg, G, ttot)
        L1_vxi, L1_vyi, L1_pi = Li_error(geometry, stokes, Δη, εbg, rc; order = 1, sol)
        push!(L1_vx, L1_vxi)
        push!(L1_vy, L1_vyi)
        push!(L1_p, L1_pi)
    end

    nx = @. 2^nrange
    h = @. (lx / nx)
    f = Figure(; fontsize = 28)
    ax = Axis(
        f[1, 1];
        yscale = log10,
        xscale = log10,
        yminorticksvisible = true,
        yminorticks = IntervalsBetween(8),
    )
    lines!(ax, h, (L1_vx); linewidth = 3, label = "Vx")
    lines!(ax, h, (L1_vy); linewidth = 3, label = "Vy")
    lines!(ax, h, (L1_p); linewidth = 3, label = "P")
    axislegend(ax; position = :lt)
    ax.xlabel = "h"
    ax.ylabel = "L1 norm"
    return f
end
