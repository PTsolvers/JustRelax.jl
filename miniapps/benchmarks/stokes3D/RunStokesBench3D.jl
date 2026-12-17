const isCUDA = false
# const isCUDA = true

@static if isCUDA
    using CUDA
end

using JustRelax, JustRelax.JustRelax3D
using Pkg; Pkg.activate("miniapps")

const backend = @static if isCUDA
    JustRelax.CUDABackend # Options: CPUBackend, CUDABackend, AMDGPUBackend
else
    JustRelax.CPUBackend # Options: CPUBackend, CUDABackend, AMDGPUBackend
end

using ParallelStencil, ParallelStencil.FiniteDifferences3D

@static if isCUDA
    @init_parallel_stencil(CUDA, Float64, 3)
else
    @init_parallel_stencil(Threads, Float64, 3)
end

# Load script dependencies
using LinearAlgebra, CairoMakie
using JustRelax: MPI


# choose benchmark
benchmark = :solvi

# model resolution (number of gridpoints)
nx, ny, nz = 16, 16, 16

# set MPI
finalize_MPI = false

if benchmark == :taylorGreen
    # benchmark reference:
    #   FVCA8 benchmark for the Stokes and Navier-Stokes
    #       equations with the TrioCFD code – benchmark session
    #       P.-E. Angeli, M.-A. Puscas, G. Fauchet, A. Cartalade
    #   HAL Id: cea-02434556
    #   https://hal-cea.archives-ouvertes.fr/cea-02434556

    # include benchmark
    include("taylor_green/TaylorGreen.jl")

    # run benchmark
    geometry, stokes, iters = taylorGreen(;
        nx = nx,
        ny = ny,
        nz = nz,
        init_MPI = MPI.Initialized() ? false : true,
        finalize_MPI = finalize_MPI,
    )

    # plot results
    f = plot(stokes, geometry; cmap = :vik)

    display(f)

    # compute error
    L2_p, L2_vx, L2_vy, L2_vz = error_norms(stokes, geometry)

elseif benchmark == :Burstedde
    # benchmark reference:
    #   C. Burstedde, G. Stadler, L. Alisic, L. C. Wilcox, E. Tan, M. Gurnis, and O. Ghattas.
    #   Large-scale adaptive mantle convection simulation. Geophysical Journal International, 2013

    # include benchmark
    include("burstedde/Burstedde.jl")

    # run benchmark
    geometry, stokes, iters = burstedde(;
        nx = nx,
        ny = ny,
        nz = nz,
        init_MPI = MPI.Initialized() ? false : true,
        finalize_MPI = finalize_MPI,
    )

    # plot results
    f = plot(stokes, geometry; cmap = :vik)

    display(f)

    # compute error
    L2_p, L2_vx, L2_vy, L2_vz = error_norms(stokes, geometry)

elseif benchmark == :solvi
    # Benchmark reference:
    #   J. D. Eshelby. The determination of the elastic field of an ellipsoidal inclusion, and related
    #   problems. Proceedings of the Royal Society of London A, 241:376–396, 1957.

    # include benchmark
    include("solvi/SolVi3D.jl") # need to call this again if we switch from gpu <-/-> cpu

    # model specific parameters
    Δη = 1.0e3 # viscosity ratio between inclusion and matrix
    rc = 0.4 # radius of the inclusion
    εbg = 1.0e0 # background strain rate
    lx, ly, lz = 2.0e0, 2.0e0, 2.0e0 # domain size

    # run model
    geometry, stokes, iters = solVi3D(;
        Δη = Δη,
        nx = nx,
        ny = ny,
        nz = nz,
        lx = lx,
        ly = ly,
        lz = lz,
        rc = rc,
        εbg = εbg,
        init_MPI = MPI.Initialized() ? false : true,
        finalize_MPI = finalize_MPI,
    )
    # plot results
    f = plot(stokes, geometry, Δη, εbg, rc; cmap = :vik)

    display(f)

    # compute error
    L1_vx, L1_vy, L1_vz, L1_p = Li_error(geometry, stokes, Δη, εbg, rc; order = 1)

else
    throw("Benchmark not available.")
end
