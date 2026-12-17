using ParallelStencil.FiniteDifferences2D # this is needed because the density function lives outside JustRelax scope
using GeoParams, JLD2

# include plotting and error related functions
include("vizSolCx.jl")

function solCx_density(xci, ni, di)
    xc, yc = xci
    # make grid array (will be eaten by GC)
    x = PTArray(backend)([xci for xci in xc, _ in yc])
    y = PTArray(backend)([yci for _ in xc, yci in yc])
    ρ = PTArray(backend)(zeros(ni))

    # Opposite sign to Stokes2D_SolCx_Zhong1996's forcing; vizSolCx.jl negates its (p, V).
    _density(x, y) = sin(π * y) * cos(π * x)

    @parallel function density(ρ, x, y)

        @all(ρ) = _density(@all(x), @all(y))
        return nothing
    end

    # compute density
    @parallel density(ρ, x, y)

    return ρ
end

function solCx(
        Δη = Δη;
        nx = 64,
        ny = 64,
        lx = 1.0e0,
        ly = 1.0e0,
        init_MPI = !JustRelax.MPI.Initialized(),
        finalize_MPI = false,
        b_width = (4, 4),
    )
    ## Spatial domain: This object represents a rectangular domain decomposed into a Cartesian product of cells
    # Here, we only explicitly store local sizes, but for some applications
    # concerned with strong scaling, it might make more sense to define global sizes,
    # independent of (MPI) parallelization
    ni = nx, ny # number of nodes in x- and y-
    li = lx, ly # domain length in x- and y-
    origin = zero(nx), zero(ny)
    igg = IGG(init_global_grid(nx, ny, 1; init_MPI = init_MPI)...) #init MPI
    di = @. li / (nx_g(), ny_g()) # grid step in x- and -y
    grid = Geometry(ni, li; origin = origin)
    (; xci, xvi) = grid # nodes at the center and vertices of the cells
    g = 1

    ## (Physical) Time domain and discretization
    ttot = 1 # total simulation time
    Δt = 1 # physical time step

    ## Allocate arrays needed for every Stokes problem
    # general stokes arrays
    stokes = StokesArrays(backend, ni)
    # general numerical coeffs for PT stokes
    pt_stokes = PTStokesCoeffs(li, di; CFL = 1 / √2.1, ϵ_abs = 1.0e-8, ϵ_rel = 1.0e-9)

    ## Setup-specific parameters and fields
    # two phases carry the viscosity jump
    rheology = ntuple(
        k -> SetMaterialParams(; Phase = k, CompositeRheology = CompositeRheology((LinearViscous(; η = (1.0, Δη)[k]),))), 2
    )
    phase_ratios = PhaseRatios(backend_JP, length(rheology), ni)
    solCx_phases!(phase_ratios, grid; binary_centers = true)
    compute_viscosity!(stokes, phase_ratios, (; T = @zeros(ni .+ 2...), P = stokes.P, dt = Δt), rheology, (-Inf, Inf))
    ρ = solCx_density(xci, ni, di)
    ρg = @zeros(ni...), ρ .* g
    G = @fill(Inf, ni...)
    K = @fill(Inf, ni...)

    ## Boundary conditions
    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = true, right = true, top = true, bot = true)
    )
    flow_bcs!(stokes, flow_bcs) # apply boundary conditions
    update_halo!(@velocity(stokes)...)

    # Physical time loop
    t = 0.0
    local iters
    while t < ttot
        iters = solve!(
            stokes,
            pt_stokes,
            grid,
            flow_bcs,
            ρg,
            K,
            G,
            Δt,
            igg;
            kwargs = (
                iterMax = 500.0e3,
                nout = 5.0e3,
                b_width = (4, 4, 0),
                verbose = true,
            )
        )
        t += Δt
    end

    finalize_global_grid(; finalize_MPI = finalize_MPI)

    return (ni = ni, xci = xci, xvi = xvi, li = li, di = di), stokes, iters, ρ
end

# `solve!` averages the center viscosity arithmetically to the vertices: the velocity converges
# at second order on odd grids, whose middle column is weak, and at first order on even grids.
function multiple_solCx(; Δη = 1.0e6, nrange::UnitRange = 6:10)
    L2_vx, L2_vy, L2_p = Float64[], Float64[], Float64[]
    for i in nrange
        nx = ny = 2^i
        geometry, stokes, = solCx(Δη; nx, ny, init_MPI = !JustRelax.MPI.Initialized(), finalize_MPI = false)
        L2_vxi, L2_vyi, L2_pi = solcx_error(geometry, stokes; order = 1, Δη)
        push!(L2_vx, L2_vxi)
        push!(L2_vy, L2_vyi)
        push!(L2_p, L2_pi)
    end

    nx = @. 2^nrange
    h = @. (1 / nx)

    # Plotting
    f = Figure(; fontsize = 28)
    ax = Axis(
        f[1, 1];
        yscale = log10,
        xscale = log10,
        yminorticksvisible = true,
        yminorticks = IntervalsBetween(8),
    )
    lines!(ax, h, (L2_vx); linewidth = 3, label = "Vx")
    lines!(ax, h, (L2_vy); linewidth = 3, label = "Vy")
    lines!(ax, h, (L2_p); linewidth = 3, label = "P")
    axislegend(ax; position = :lt)
    ax.xlabel = "h"
    ax.ylabel = "L1 norm"

    save("SolCx_error.png", f)

    jldsave(joinpath(@__DIR__, "solcx_normal_error.jld2"); h, L2_vx, L2_vy, L2_p, Δη, nrange)

    return f
end
