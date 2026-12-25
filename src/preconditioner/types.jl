"""
    abstract type AbstractPreconditioner end

Velocity preconditioner of [`solve_DYREL!`](@ref JustRelax.JustRelax2D.solve_DYREL!) and
`solve_VariationalDYREL!`, passed as `DYREL(...; preconditioner)`. The available ones are
[`Jacobi`](@ref) and [`FSAI`](@ref).
"""
abstract type AbstractPreconditioner end

"""
    Jacobi()

Diagonal preconditioner with per-node pseudo-time steps and damping. It is the default of `DYREL`,
stores no arrays, and works with every DYREL solver, grid and boundary condition.
"""
struct Jacobi <: AbstractPreconditioner end

"""
    FSAI()

Factorized sparse approximate inverse of the momentum operator, with a global pseudo-time step and
restarted momentum. It couples each velocity node to its neighbors of the same component, and
usually takes fewer iterations than [`Jacobi`](@ref).

It stores eight more face arrays in 2D and eighteen in 3D, and two viscosity copies. It works with
[`solve_DYREL!`](@ref JustRelax.JustRelax2D.solve_DYREL!) and `solve_VariationalDYREL!` in 2D and
3D, on uniform and nonuniform grids, on periodic boundaries, and on several MPI ranks. Along a
periodic direction the coupling wraps across the seam, and the grid needs at least 3 cells there. A
periodic direction with fewer cells and a free surface in `solve_DYREL!` throw an `ArgumentError`.

The pseudo-time step relies on the bound 4 in 2D and 6 in 3D of the largest eigenvalue, which is
proven for these cases, except for the horizontal part of the free-surface stabilization (see
`verification/`).
"""
struct FSAI <: AbstractPreconditioner end

# Scalars of the accelerated velocity iteration, shared by the preconditioners with a global step
mutable struct AcceleratedIteration{T}
    λmax::T        # bound of the largest eigenvalue of the preconditioned operator
    dτ²::T         # squared pseudo-time step
    k::Int         # iterations since the last momentum restart
    R²::T          # smallest squared norm of the residual since that restart
end
AcceleratedIteration{T}() where {T} = AcceleratedIteration{T}(zero(T), zero(T), 0, T(Inf))

# State of the FSAI preconditioner `M = GᵀG S`, with `S` the control volumes. Every array is shaped
# like its velocity component: momentum row (i, j[, k]) is stored at (i + 1, j + 1[, k + 1]). The
# outermost entries hold rows of the neighboring rank; on the domain boundary they are zero, except in
# `W`, where they are not used. `gB` and `W` are empty in 2D.
struct FSAIState{N, A, B, T}
    g::NTuple{N, A}        # diagonal of G
    gW::NTuple{N, A}       # west neighbor
    gS::NTuple{N, A}       # south neighbor
    gB::B                  # bottom neighbor
    W::B                   # G S R
    R::NTuple{N, A}        # S R, with R the momentum residual; S D while the factor is built
    η_build::NTuple{2, A}  # center and vertex viscosities of the last build
    iteration::AcceleratedIteration{T}
end
