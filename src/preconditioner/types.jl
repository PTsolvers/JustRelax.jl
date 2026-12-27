"""
    abstract type AbstractPreconditioner end

Velocity preconditioner of [`solve_DYREL!`](@ref JustRelax.JustRelax2D.solve_DYREL!) and
`solve_VariationalDYREL!`, passed as `DYREL(...; preconditioner)`. The available ones are
[`Jacobi`](@ref), [`FSAI`](@ref) and [`BPX`](@ref).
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

"""
    BPX(; nlevels = typemax(Int))

Additive multilevel (Bramble–Pasciak–Xu) preconditioner of the momentum operator, with a global
pseudo-time step and restarted momentum. It adds corrections from coarser grids, each with half the
cells of the one above, to the diagonal scaling of the fine grid. `nlevels` limits the number of grids,
the fine grid included; coarsening also stops at grids with fewer than 8 cells in one direction.

It works with [`solve_DYREL!`](@ref JustRelax.JustRelax2D.solve_DYREL!) and `solve_VariationalDYREL!`
in 2D and 3D, on uniform and nonuniform grids, with any number of cells on one rank, on several MPI ranks, and
on periodic boundaries on one rank. A periodic direction is coarsened only while its number of cells is even.
Periodic boundaries on several MPI ranks and a free surface in `solve_DYREL!` throw an `ArgumentError`.

On several MPI ranks, every axis divided among ranks needs an even number `n` of at least 6 local cells,
the overlap of 2 included, and every other axis at least 8 cells; otherwise an `ArgumentError` is thrown.
Along a divided axis, each further grid halves `n - 2`, as long as that is even and leaves four local cells,
or five where the last cell of a coarse grid holds three finer ones. Sizes `n = m * 2^k + 2` with a small `m`
give the most grids. The number of iterations does not depend on the ranks if the number of grids does not.
Create `DYREL` after `init_global_grid`.

The pseudo-time step uses an estimate of the largest eigenvalue from ten Lanczos steps, repeated whenever
the viscosity changes by more than a factor 1.5. The estimate leaves out plasticity. With a free surface,
it grows by a bound of the eigenvalue shift that the horizontal part of the stabilization causes; the solver
throws an error if that bound exceeds a tenth of the estimate, which happens at large time steps.
"""
struct BPX <: AbstractPreconditioner
    nlevels::Int  # upper limit, the fine grid included
    function BPX(nlevels)
        nlevels ≥ 1 || throw(ArgumentError("the `BPX` preconditioner needs at least one level, got nlevels = $nlevels"))
        return new(nlevels)
    end
end
BPX(; nlevels = typemax(Int)) = BPX(nlevels)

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

# Coarse grid of the BPX preconditioner. Face arrays are shaped like the velocity on that grid, without the
# last face along a nonperiodic normal. Cell and vertex arrays have one layer more on each side in 2D, two in 3D.
struct BPXLevel{N, A, X, G}
    r::NTuple{N, A}  # restricted residual, then the velocity correction
    d::NTuple{N, A}  # inverse diagonal, zero in rows without coefficients
    normal::A        # 4/3 η + γ at the cells
    shear::A         # η at the vertices in 2D, at the cells in 3D
    tables::X        # 1D stencils between this grid and the one above
    grid::G          # global grid for the halo exchange, `nothing` on one rank
end

# State of the BPX preconditioner. Face arrays are shaped like the velocity. Cell and vertex arrays have one
# layer more on each side in 2D and two in 3D, except in `η_build`.
struct BPXState{N, A, S, T, L, G}
    R::NTuple{N, A}        # S R, with R the momentum residual
    d::NTuple{N, A}        # (S D)⁻¹, zero in rows without an unknown
    z::NTuple{N, A}        # velocity of the eigenvalue estimate
    normal::A              # 4/3 η + γ at the cells
    shear::S               # η at the vertices in 2D, `nothing` in 3D
    coupling::A            # γ - 2/3 η at the cells
    levels::L              # tuple of `BPXLevel`, from fine to coarse
    η_build::NTuple{2, A}  # center and vertex viscosities of the last build
    iteration::AcceleratedIteration{T}
    grid::G                # global grid at construction, `nothing` on one rank
    periodic::NTuple{N, Bool}
end
