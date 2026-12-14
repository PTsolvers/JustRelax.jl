using ParallelStencil.FiniteDifferences3D

# Viscous sphere in a weaker matrix, the 3D counterpart of the circular SolVi inclusion.
# Benchmark reference:
#   J. D. Eshelby. The determination of the elastic field of an ellipsoidal inclusion, and related
#   problems. Proceedings of the Royal Society of London A, 241:376–396, 1957.

include("../../../benchmarks/stokes3D/solvi/vizSolVi3D.jl")

# phase 2 (inclusion) inside the sphere, phase 1 (matrix) outside
@parallel_indices (i, j, k) function init_solvi_phase!(ratios, x, y, z, li, rc)
    inside = (x[i] - li[1] / 2)^2 + (y[j] - li[2] / 2)^2 + (z[k] - li[3] / 2)^2 ≤ rc^2
    @index ratios[1, i, j, k] = inside ? 0.0 : 1.0
    @index ratios[2, i, j, k] = inside ? 1.0 : 0.0
    return nothing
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
    ## Setup-specific parameters and fields
    η0 = 1.0 # matrix viscosity
    ηi = Δη # inclusion viscosity
    dt = Inf
    rheology = (
        SetMaterialParams(;
            Phase = 1,
            Density = ConstantDensity(; ρ = 0.0),
            Gravity = ConstantGravity(; g = 0.0),
            CompositeRheology = CompositeRheology((LinearViscous(; η = η0),)),
        ),
        SetMaterialParams(;
            Phase = 2,
            Density = ConstantDensity(; ρ = 0.0),
            Gravity = ConstantGravity(; g = 0.0),
            CompositeRheology = CompositeRheology((LinearViscous(; η = ηi),)),
        ),
    )
    phase_ratios = PhaseRatios(backend_JP, length(rheology), ni)
    (xc, yc, zc), (xv, yv, zv) = xci, xvi
    for (ratios, x, y, z) in (
            (phase_ratios.center, xc, yc, zc), (phase_ratios.vertex, xv, yv, zv),
            (phase_ratios.yz, xc, yv, zv), (phase_ratios.xz, xv, yc, zv), (phase_ratios.xy, xv, yv, zc),
        )
        @parallel (@idx size(ratios)) init_solvi_phase!(ratios, x, y, z, li, rc)
    end
    args = (; T = 0.0, P = stokes.P, dt = dt)
    compute_viscosity!(stokes, phase_ratios, args, rheology, (-Inf, Inf))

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

    dyrel = DYREL(
        backend, stokes, rheology, phase_ratios, grid.di, dt;
        ϵ = 1.0e-8, CFL = 0.99, γfact = 20.0, global_penalty = false,
    )

    ## Time loop
    t = 0.0
    local iters
    while t < ttot
        iters = solve_DYREL!(
            stokes,
            ρg,
            dyrel,
            flow_bcs,
            phase_ratios,
            rheology,
            args,
            grid,
            dt,
            igg;
            kwargs = (;
                iterMax_DR = 50.0e3,
                total_iterMax = 50.0e3,
                nout = 20,
                rel_drop = 0.1,
                anderson_PH = 3,
                verbose_PH = true,
                verbose_DR = false,
                linear_viscosity = true,
                update_material = false,
            ),
        )
        t += Δt
    end

    finalize_global_grid(; finalize_MPI = finalize_MPI)

    return (ni = ni, xci = xci, xvi = xvi, li = li, di = di), stokes, iters
end
