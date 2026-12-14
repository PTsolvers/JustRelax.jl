using ParallelStencil.FiniteDifferences3D

# Viscous sphere in a weaker matrix, the 3D counterpart of the circular SolVi inclusion.
# Benchmark reference:
#   J. D. Eshelby. The determination of the elastic field of an ellipsoidal inclusion, and related
#   problems. Proceedings of the Royal Society of London A, 241:376–396, 1957.

include(joinpath(@__DIR__, "vizSolVi3D.jl"))

@parallel_indices (ix, iy, iz) function _viscosity!(η, ηi, rc, li, di)
    lx, ly, lz = li
    dx, dy, dz = di
    if sqrt(
            ((ix - 1) * dx + 0.5 * dx - 0.5 * lx)^2 +
                ((iy - 1) * dy + 0.5 * dy - 0.5 * ly)^2 +
                ((iz - 1) * dz + 0.5 * dz - 0.5 * lz)^2,
        ) ≤ rc
        η[ix, iy, iz] = ηi
    end
    return nothing
end

function viscosity(ni, di, li, rc, η0, ηi)
    η = @fill(η0, ni...)

    @parallel (1:ni[1], 1:ni[2], 1:ni[3]) _viscosity!(η, ηi, rc, li, di)

    return η
end

function solVi3D(;
        Δη = 1.0e3,
        nx = 32 - 1,
        ny = 32 - 1,
        nz = 32 - 1,
        lx = 2.0e0,
        ly = 2.0e0,
        lz = 2.0e0,
        rc = 0.4,
        εbg = 1.0e0,
        init_MPI = true,
        finalize_MPI = false,
    )
    ## Spatial domain: This object represents a rectangular domain decomposed into a Cartesian product of cells
    # Here, we only explicitly store local sizes, but for some applications
    # concerned with strong scaling, it might make more sense to define global sizes,
    # independent of (MPI) parallelization
    ni = nx, ny, nz # number of nodes in x- and y-
    igg = IGG(init_global_grid(nx, ny, nz; init_MPI = init_MPI)...) # init MPI
    li = (lx, ly, lz)  # domain length in x- and y-
    origin = zero(nx), zero(ny), zero(nz)
    di = @. li / (nx_g(), ny_g(), nz_g()) # grid step in x- and -y
    grid = Geometry(ni, li; origin = origin)
    (; xci, xvi) = grid # nodes at the center and vertices of the cells

    ## (Physical) Time domain and discretization
    ttot = 1 # total simulation time
    Δt = 1 # physical time step

    ## Allocate arrays needed for every Stokes problem
    # general stokes arrays
    stokes = StokesArrays(backend, ni)
    (; η) = stokes.viscosity
    # general numerical coeffs for PT stokes
    pt_stokes = PTStokesCoeffs(li, di; CFL = 1 / √3)

    ## Setup-specific parameters and fields
    ξ = 1.0 # Maxwell relaxation time
    η0 = 1.0 # matrix viscosity
    ηi = Δη # inclusion viscosity
    G = 1.0 # elastic shear modulus
    # dt = η0 / (G * ξ)
    dt = Inf
    η .= viscosity(ni, di, li, rc, η0, ηi)
    Gc = @fill(G, ni...)
    Kb = @fill(Inf, ni...)

    ## Boundary conditions
    # Analytical velocity on every wall: the solution is for an infinite matrix, so free slip
    # would add an error that does not converge.
    solvi3D_velocity!(stokes, grid, li, Δη, rc, εbg)
    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = false, right = false, top = false, bot = false, back = false, front = false),
        no_slip = (left = false, right = false, top = false, bot = false, back = false, front = false),
    )
    flow_bcs!(stokes, flow_bcs) # apply boundary conditions
    update_halo!(@velocity(stokes)...)

    ## Body forces
    ρg = ntuple(_ -> @zeros(ni...), Val(3))

    ## Time loop
    t = 0.0
    local iters
    iterMax = 50.0e3
    while t < ttot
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
                nout = 100,
                verbose = false,
            ),
        )
        iters.iter > iterMax && error("the solver did not converge within $iterMax iterations")
        t += Δt
    end

    finalize_global_grid(; finalize_MPI = finalize_MPI)

    return (ni = ni, xci = xci, xvi = xvi, li = li, di = di), stokes, iters
end
