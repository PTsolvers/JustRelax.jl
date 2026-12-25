"""
    abstract type AbstractPenalty end

Viscosity scale `η_γ` of the numerical penalty `γ_num = γfact * η_γ` of the DYREL solvers, passed as
`DYREL(...; penalty)`. The available ones are [`GlobalPenalty`](@ref), [`LocalPenalty`](@ref) and
[`BoundedPenalty`](@ref). The converged solution does not depend on it.
"""
abstract type AbstractPenalty end

"""
    GlobalPenalty()

Scale the numerical penalty with the arithmetic mean of the finite cell viscosities of the domain. It is
the same as `global_penalty = true`.
"""
struct GlobalPenalty <: AbstractPenalty end

"""
    LocalPenalty()

Scale the numerical penalty with the viscosity of each cell. Cells of infinite viscosity use the mean of
[`GlobalPenalty`](@ref). It is the same as `global_penalty = false`.
"""
struct LocalPenalty <: AbstractPenalty end

"""
    BoundedPenalty()

Scale the numerical penalty of each cell with a bounded viscosity. It is the default of `DYREL`:

    min(A, max(30 * η_loc, 10 * H))

where `η_loc` is the largest viscosity of the cell and, in 2D, of its four vertices, and `A` and `H` are the
arithmetic and harmonic means of the finite cell viscosities of the domain. In 3D `η_loc` is the cell
viscosity. `solve_VariationalDYREL!` leaves void cells and void vertices out of `η_loc` and the means.

The factors 30 and 10 are tuned on 2D models with uniform, nonperiodic grids. The means weight all cells
equally, whatever their size.
"""
struct BoundedPenalty <: AbstractPenalty end

"""
    struct DYREL{T, F, P, M}

Structure containing parameters and arrays for the DYREL (Dynamic Relaxation) solver.

# Fields
- `γ_eff`: Effective penalty parameter.
- `Dx`, `Dy`, `Dz`: Diagonal preconditioners for velocity updates in x, y, (and z) directions.
- `λmaxVx`, `λmaxVy`, `λmaxVz`: Maximum eigenvalues for stability calculation.
- `dVxdτ`, `dVydτ`, `dVzdτ`: Pseudo-time step related damping terms.
- `dτVx`, `dτVy`, `dτVz`: Pseudo-time steps for velocity fields.
- `dVx`, `dVy`, `dVz`: Velocity increments for the current iteration.
- `βVx`, `βVy`, `βVz`: Damping coefficients for momentum equation.
- `cVx`, `cVy`, `cVz`: Damping coefficients related to dynamic relaxation.
- `αVx`, `αVy`, `αVz`: Scaling factors for damping.
- `ηb`: Bulk viscosity field.
- `P_num`: Numerical pressure scratch field.
- `Rx0`, `Ry0`, `Rz0`: Velocity residual history scratch fields.
- `CFL`: Courant-Friedrichs-Lewy number.
- `γfact`: Penalty scaling factor.
- `penalty`: Viscosity scale of the numerical penalty: [`GlobalPenalty`](@ref), [`LocalPenalty`](@ref) or [`BoundedPenalty`](@ref).
- `ϵ`: General convergence tolerance.
- `ϵ_vel`: Velocity convergence tolerance.
- `c_fact`: Damping scaling factor.
- `preconditioner`: Preconditioner of the velocity solve: [`Jacobi`](@ref), or the state of another one.
"""
struct DYREL{T, F, P, M}
    γ_eff::T  # penalty parameter
    Dx::T     # diagonal preconditioner
    Dy::T     # diagonal preconditioner
    Dz::T     # diagonal preconditioner (3D)
    λmaxVx::T # maximum eigenvalue in x-direction
    λmaxVy::T # maximum eigenvalue in y-direction
    λmaxVz::T # maximum eigenvalue in z-direction (3D)
    dVxdτ::T  # damping coefficients
    dVydτ::T  # damping coefficients
    dVzdτ::T  # damping coefficients (3D)
    dτVx::T   # damping coefficients
    dτVy::T   # damping coefficients
    dτVz::T   # damping coefficients (3D)
    dVx::T    # damping coefficients
    dVy::T    # damping coefficients
    dVz::T    # damping coefficients (3D)
    βVx::T    # damping coefficients
    βVy::T    # damping coefficients
    βVz::T    # damping coefficients (3D)
    cVx::T    # damping coefficients
    cVy::T    # damping coefficients
    cVz::T    # damping coefficients (3D)
    αVx::T    # damping coefficients
    αVy::T    # damping coefficients
    αVz::T    # damping coefficients (3D)
    ηb::T     # bulk viscosity
    P_num::T  # numerical pressure scratch
    Rx0::T    # velocity residual history scratch
    Ry0::T    # velocity residual history scratch
    Rz0::T    # velocity residual history scratch (3D)
    CFL::F    # Courant-Friedrichs-Lewy condition
    γfact::F  # penalty scaling factor
    penalty::M # viscosity scale of the numerical penalty
    ϵ::F      # convergence criterion
    ϵ_vel::F  # convergence criterion
    c_fact::F # damping factor
    preconditioner::P # preconditioner of the velocity solve
end
