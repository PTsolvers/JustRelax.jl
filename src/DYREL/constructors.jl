"""
    DYREL(ni::NTuple{N, Integer}[, periodic]; ϵ=1e-6, ϵ_vel=1e-6, CFL=0.99, c_fact=0.5, γfact=20.0, penalty=BoundedPenalty(), preconditioner=Jacobi()) where N

Creates a new `DYREL` struct with fields initialized to zero.

# Arguments
- `ni`: Tuple containing the grid dimensions `(nx, ny)` for 2D or `(nx, ny, nz)` for 3D.
- `periodic`: `N`-tuple marking the periodic directions, which each carry one extra momentum row
  (see [`momentum_rows`](@ref)). Defaults to all-`false`. The `StokesArrays` method below reads it
  off the containers instead, so the two cannot disagree.

# Keyword arguments
- `ϵ`: Convergence tolerance on dimensionless errors: the root-mean-square momentum residual times the domain length over the maximum deviatoric stress, and the root-mean-square continuity residual times the domain length over the velocity scale. It does not depend on the units of the model. Default: `1.0e-6`.
- `ϵ_vel`: Velocity convergence tolerance. Default: `1.0e-6`.
- `CFL`: Courant-Friedrichs-Lewy number. Default: `0.99`.
- `c_fact`: Damping scaling factor. Default: `0.5`.
- `γfact`: Penalty scaling factor. Default: `20.0`.
- `penalty`: Viscosity that scales the numerical penalty, [`BoundedPenalty`](@ref)`()`, [`GlobalPenalty`](@ref)`()` or [`LocalPenalty`](@ref)`()`. Default: `BoundedPenalty()`.
- `global_penalty`: `true` selects `GlobalPenalty()` and `false` selects `LocalPenalty()`; unset by default.
- `preconditioner`: Preconditioner of the velocity solve, [`Jacobi`](@ref)`()`, [`FSAI`](@ref)`()` or [`BPX`](@ref)`()`. Default: `Jacobi()`.
"""
function DYREL(ni::NTuple{2}, periodic::NTuple{2, Bool} = (false, false); ϵ = 1.0e-6, ϵ_vel = 1.0e-6, CFL = 0.99, c_fact = 0.5, γfact = 20.0, global_penalty = nothing, penalty = nothing, preconditioner = Jacobi())
    nx, ny = ni
    # Every per-face array is indexed by the momentum row it belongs to, so they all share the
    # residual's shape -- one row longer in a periodic direction, which carries the seam face.
    nVx = momentum_rows(ni, periodic, 1)
    nVy = momentum_rows(ni, periodic, 2)
    # penalty parameter
    γ_eff = @zeros(nx, ny)
    # bulk viscosity
    ηb = @zeros(nx, ny)
    # Diagonal preconditioner arrays
    Dx = @zeros(nVx...)
    Dy = @zeros(nVy...)
    Dz = @zeros(1, 1)  # dummy for 2D
    # maximum eigenvalue estimates
    λmaxVx = @zeros(nVx...)
    λmaxVy = @zeros(nVy...)
    λmaxVz = @zeros(1, 1)  # dummy for 2D
    dVxdτ = @zeros(nVx...)
    dVydτ = @zeros(nVy...)
    dVzdτ = @zeros(1, 1)  # dummy for 2D
    dτVx = @zeros(nVx...)
    dτVy = @zeros(nVy...)
    dτVz = @zeros(1, 1)  # dummy for 2D
    dVx = @zeros(nVx...)
    dVy = @zeros(nVy...)
    dVz = @zeros(1, 1)  # dummy for 2D
    βVx = @zeros(nVx...)
    βVy = @zeros(nVy...)
    βVz = @zeros(1, 1)  # dummy for 2D
    cVx = @zeros(nVx...)
    cVy = @zeros(nVy...)
    cVz = @zeros(1, 1)  # dummy for 2D
    αVx = @zeros(nVx...)
    αVy = @zeros(nVy...)
    αVz = @zeros(1, 1)  # dummy for 2D
    P_num = @zeros(nx, ny)
    Rx0 = @zeros(nVx...)
    Ry0 = @zeros(nVy...)
    Rz0 = @zeros(1, 1)  # dummy for 2D

    state = preconditioner_state(preconditioner, ni, periodic)
    T = typeof(γ_eff)
    F = typeof(CFL)
    mode = penalty_mode(penalty, global_penalty)
    return JustRelax.DYREL{T, F, typeof(state), typeof(mode)}(
        γ_eff, Dx, Dy, Dz, λmaxVx, λmaxVy, λmaxVz, dVxdτ, dVydτ, dVzdτ, dτVx, dτVy, dτVz,
        dVx, dVy, dVz, βVx, βVy, βVz, cVx, cVy, cVz, αVx, αVy, αVz, ηb, P_num, Rx0, Ry0,
        Rz0, CFL, γfact, mode, ϵ, ϵ_vel, c_fact, state
    )
end

DYREL(nx::Integer, ny::Integer; ϵ = 1.0e-6, ϵ_vel = 1.0e-6, CFL = 0.99, c_fact = 0.5, γfact = 20.0, global_penalty = nothing, penalty = nothing, preconditioner = Jacobi()) = DYREL((nx, ny); ϵ = ϵ, ϵ_vel = ϵ_vel, CFL = CFL, c_fact = c_fact, γfact = γfact, global_penalty = global_penalty, penalty, preconditioner)

function DYREL(ni::NTuple{3}, periodic::NTuple{3, Bool} = (false, false, false); ϵ = 1.0e-6, ϵ_vel = 1.0e-6, CFL = 0.99, c_fact = 0.5, γfact = 20.0, global_penalty = nothing, penalty = nothing, preconditioner = Jacobi())
    nx, ny, nz = ni
    # Every per-face array is indexed by the momentum row it belongs to, so they all share the
    # residual's shape -- one row longer in a periodic direction, which carries the seam face.
    nVx = momentum_rows(ni, periodic, 1)
    nVy = momentum_rows(ni, periodic, 2)
    nVz = momentum_rows(ni, periodic, 3)
    # penalty parameter
    γ_eff = @zeros(nx, ny, nz)
    # bulk viscosity
    ηb = @zeros(nx, ny, nz)
    # Diagonal preconditioner arrays
    Dx = @zeros(nVx...)
    Dy = @zeros(nVy...)
    Dz = @zeros(nVz...)
    # maximum eigenvalue estimates
    λmaxVx = @zeros(nVx...)
    λmaxVy = @zeros(nVy...)
    λmaxVz = @zeros(nVz...)
    dVxdτ = @zeros(nVx...)
    dVydτ = @zeros(nVy...)
    dVzdτ = @zeros(nVz...)
    dτVx = @zeros(nVx...)
    dτVy = @zeros(nVy...)
    dτVz = @zeros(nVz...)
    dVx = @zeros(nVx...)
    dVy = @zeros(nVy...)
    dVz = @zeros(nVz...)
    βVx = @zeros(nVx...)
    βVy = @zeros(nVy...)
    βVz = @zeros(nVz...)
    cVx = @zeros(nVx...)
    cVy = @zeros(nVy...)
    cVz = @zeros(nVz...)
    αVx = @zeros(nVx...)
    αVy = @zeros(nVy...)
    αVz = @zeros(nVz...)
    P_num = @zeros(nx, ny, nz)
    Rx0 = @zeros(nVx...)
    Ry0 = @zeros(nVy...)
    Rz0 = @zeros(nVz...)

    state = preconditioner_state(preconditioner, ni, periodic)
    T = typeof(γ_eff)
    F = typeof(CFL)
    mode = penalty_mode(penalty, global_penalty)
    return JustRelax.DYREL{T, F, typeof(state), typeof(mode)}(
        γ_eff, Dx, Dy, Dz, λmaxVx, λmaxVy, λmaxVz, dVxdτ, dVydτ, dVzdτ, dτVx, dτVy, dτVz,
        dVx, dVy, dVz, βVx, βVy, βVz, cVx, cVy, cVz, αVx, αVy, αVz, ηb, P_num, Rx0, Ry0,
        Rz0, CFL, γfact, mode, ϵ, ϵ_vel, c_fact, state
    )
end

DYREL(nx::Integer, ny::Integer, nz::Integer; ϵ = 1.0e-6, ϵ_vel = 1.0e-6, CFL = 0.99, c_fact = 0.5, γfact = 20.0, global_penalty = nothing, penalty = nothing, preconditioner = Jacobi()) = DYREL((nx, ny, nz); ϵ = ϵ, ϵ_vel = ϵ_vel, CFL = CFL, c_fact = c_fact, γfact = γfact, global_penalty = global_penalty, penalty, preconditioner)


DYREL(::Type{ModuleBackend}, ni::NTuple{N, Integer}, periodic::NTuple{N, Bool} = ntuple(_ -> false, Val(N)); ϵ = 1.0e-6, ϵ_vel = 1.0e-6, CFL = 0.99, c_fact = 0.5, γfact = 20.0, global_penalty = nothing, penalty = nothing, preconditioner = Jacobi()) where {N} = DYREL(ni, periodic; ϵ = ϵ, ϵ_vel = ϵ_vel, CFL = CFL, c_fact = c_fact, γfact = γfact, global_penalty = global_penalty, penalty, preconditioner)
DYREL(::Type{ModuleBackend}, nx::Integer, ny::Integer; ϵ = 1.0e-6, ϵ_vel = 1.0e-6, CFL = 0.99, c_fact = 0.5, γfact = 20.0, global_penalty = nothing, penalty = nothing, preconditioner = Jacobi()) = DYREL((nx, ny); ϵ = ϵ, ϵ_vel = ϵ_vel, CFL = CFL, c_fact = c_fact, γfact = γfact, global_penalty = global_penalty, penalty, preconditioner)
DYREL(::Type{ModuleBackend}, nx::Integer, ny::Integer, nz::Integer; ϵ = 1.0e-6, ϵ_vel = 1.0e-6, CFL = 0.99, c_fact = 0.5, γfact = 20.0, global_penalty = nothing, penalty = nothing, preconditioner = Jacobi()) = DYREL((nx, ny, nz); ϵ = ϵ, ϵ_vel = ϵ_vel, CFL = CFL, c_fact = c_fact, γfact = γfact, global_penalty = global_penalty, penalty, preconditioner)

function DYREL(::Type{ModuleBackend}, stokes::JustRelax.StokesArrays, rheology, phase_ratios, di, dt; ϵ = 1.0e-6, ϵ_vel = 1.0e-6, CFL = 0.99, c_fact = 0.5, γfact = 20.0, global_penalty = nothing, penalty = nothing, preconditioner = Jacobi())
    return DYREL(stokes, rheology, phase_ratios, di, dt; ϵ = ϵ, ϵ_vel = ϵ_vel, CFL = CFL, c_fact = c_fact, γfact = γfact, global_penalty = global_penalty, penalty, preconditioner)
end

function DYREL(::Type{ModuleBackend}, stokes::JustRelax.StokesArrays, rheology, phase_ratios, ϕ::JustRelax.RockRatio, di, dt; ϵ = 1.0e-6, ϵ_vel = 1.0e-6, CFL = 0.99, c_fact = 0.5, γfact = 20.0, global_penalty = nothing, penalty = nothing, preconditioner = Jacobi())
    return DYREL(stokes, rheology, phase_ratios, ϕ, di, dt; ϵ = ϵ, ϵ_vel = ϵ_vel, CFL = CFL, c_fact = c_fact, γfact = γfact, global_penalty = global_penalty, penalty, preconditioner)
end


# Penalty mode of the `penalty` and `global_penalty` keywords
penalty_mode(::Nothing, ::Nothing) = BoundedPenalty()
penalty_mode(::Nothing, global_penalty::Bool) = global_penalty ? GlobalPenalty() : LocalPenalty()
penalty_mode(penalty::JustRelax.AbstractPenalty, ::Nothing) = penalty
function penalty_mode(penalty::JustRelax.AbstractPenalty, global_penalty::Bool)
    penalty === penalty_mode(nothing, global_penalty) ||
        throw(ArgumentError("`penalty = $penalty` contradicts `global_penalty = $global_penalty`; pass `penalty` only"))
    return penalty
end

"""
    DYREL(stokes, rheology, phase_ratios, di, dt; ϵ=1e-6, ϵ_vel=1e-6, CFL=0.99, c_fact=0.5, γfact=20.0, penalty=BoundedPenalty(), preconditioner=Jacobi())
    DYREL(stokes, rheology, phase_ratios, ϕ::RockRatio, di, dt; kwargs...)

Constructs and initializes a `DYREL` object based on existing Stokes fields.
The `RockRatio` method builds the volume-weighted state required by
`solve_VariationalDYREL!` in 2D and 3D; pass the same `ϕ` to the solver.

This function:
1. Allocates zero-initialized arrays using grid dimensions from `stokes`.
2. Computes initial bulk viscosity and penalty parameters.
3. Computes Gershgorin estimates for eigenvalues and preconditioners.
4. Updates damping coefficients.

# Arguments
- `stokes`: `JustRelax.StokesArrays` struct.
- `rheology`: Material properties.
- `phase_ratios`: Phase fraction information.
- `ϕ`: `JustRelax.RockRatio` volume fractions (variational method only).
- `di`: Grid spacing tuple.
- `dt`: Time step.

# Keyword arguments
- `ϵ`: Convergence tolerance on dimensionless errors: the root-mean-square momentum residual times the domain length over the maximum deviatoric stress, and the root-mean-square continuity residual times the domain length over the velocity scale. It does not depend on the units of the model. Default: `1.0e-6`.
- `ϵ_vel`: Velocity convergence tolerance. Default: `1.0e-6`.
- `CFL`: Courant-Friedrichs-Lewy number. Default: `0.99`.
- `c_fact`: Damping scaling factor. Default: `0.5`.
- `γfact`: Factor for the penalty parameter calculation. Default: `20.0`.
- `penalty`: Viscosity that scales the numerical penalty, [`BoundedPenalty`](@ref)`()`, [`GlobalPenalty`](@ref)`()` or [`LocalPenalty`](@ref)`()`. Default: `BoundedPenalty()`.
- `global_penalty`: `true` selects `GlobalPenalty()` and `false` selects `LocalPenalty()`; unset by default.
- `preconditioner`: Preconditioner of the velocity solve, [`Jacobi`](@ref)`()`, [`FSAI`](@ref)`()` or [`BPX`](@ref)`()`. Default: `Jacobi()`.
"""
function DYREL(stokes::JustRelax.StokesArrays, rheology, phase_ratios, di, dt; ϵ = 1.0e-6, ϵ_vel = 1.0e-6, CFL = 0.99, c_fact = 0.5, γfact = 20.0, global_penalty = nothing, penalty = nothing, preconditioner = Jacobi())

    ni = size(stokes.P)
    dim = Val(length(ni))

    # instantiate DYREL object
    dyrel = DYREL(ni, periodic_dims(stokes); ϵ = ϵ, ϵ_vel = ϵ_vel, CFL = CFL, c_fact = c_fact, γfact = γfact, global_penalty = global_penalty, penalty, preconditioner)

    # compute bulk viscosity and penalty parameter
    compute_bulk_viscosity_and_penalty!(dyrel, stokes, rheology, phase_ratios, γfact, dt)

    # compute Gershgorin estimates for maximum eigenvalues and diagonal preconditioners
    Gershgorin_Stokes_SchurComplement!(dim, dyrel.Dx, dyrel.Dy, dyrel.Dz, dyrel.λmaxVx, dyrel.λmaxVy, dyrel.λmaxVz, stokes.viscosity.η, stokes.viscosity.ηv, dyrel.γ_eff, phase_ratios, rheology, di, dt)

    # compute damping coefficients
    update_dτV_α_β!(dyrel, CFL)

    return dyrel
end

function DYREL(stokes::JustRelax.StokesArrays, rheology, phase_ratios, ϕ::JustRelax.RockRatio, di, dt; ϵ = 1.0e-6, ϵ_vel = 1.0e-6, CFL = 0.99, c_fact = 0.5, γfact = 20.0, global_penalty = nothing, penalty = nothing, preconditioner = Jacobi())
    dyrel = DYREL(size(stokes.P), periodic_dims(stokes); ϵ = ϵ, ϵ_vel = ϵ_vel, CFL = CFL, c_fact = c_fact, γfact = γfact, global_penalty = global_penalty, penalty, preconditioner)
    DYREL!(dyrel, stokes, rheology, phase_ratios, ϕ, di, dt; CFL = CFL, γfact = γfact)
    return dyrel
end


"""
    DYREL!(dyrel::JustRelax.DYREL, stokes::JustRelax.StokesArrays, rheology, phase_ratios, di, dt; CFL=dyrel.CFL, γfact=dyrel.γfact)
    DYREL!(dyrel, stokes, rheology, phase_ratios, ϕ::JustRelax.RockRatio, di, dt, ρgy = nothing, θdt = dt; CFL=dyrel.CFL, γfact=dyrel.γfact, air_phase=0)

Updates the fields of the `DYREL` struct in-place for the current time step.

This function recomputes:
- Bulk viscosity and penalty parameter `γ_eff`.
- Gershgorin estimates for eigenvalues and preconditioners.
- Damping coefficients.

# Arguments
- `dyrel`: `JustRelax.DYREL` struct to modify.
- `stokes`: `JustRelax.StokesArrays` containing current simulation state.
- `rheology`, `phase_ratios`: Material properties.
- `ϕ`: `JustRelax.RockRatio` volume fractions (variational method only).
- `di`: Grid spacing.
- `dt`: Current time step.
- `ρgy`: normal body force for the free-surface diagonal; `nothing` omits it (variational method only).
- `θdt`: free-surface stabilization time `θ·dt` (variational method only).
- `CFL`: Courant number (default: the value stored in `dyrel`).
- `γfact`: Penalty factor (default: the value stored in `dyrel`).
- `air_phase`: Phase index excluded from the bulk modulus average; `0` disables the correction (variational method only).

Returns `nothing`.
"""
function DYREL!(dyrel::JustRelax.DYREL, stokes::JustRelax.StokesArrays, rheology, phase_ratios, di, dt; CFL = dyrel.CFL, γfact = dyrel.γfact)
    dim = Val(ndims(stokes.P))

    # compute bulk viscosity and penalty parameter
    compute_bulk_viscosity_and_penalty!(dyrel, stokes, rheology, phase_ratios, γfact, dt)

    # compute Gershgorin estimates for maximum eigenvalues and diagonal preconditioners
    Gershgorin_Stokes_SchurComplement!(dim, dyrel.Dx, dyrel.Dy, dyrel.Dz, dyrel.λmaxVx, dyrel.λmaxVy, dyrel.λmaxVz, stokes.viscosity.η, stokes.viscosity.ηv, dyrel.γ_eff, phase_ratios, rheology, di, dt)

    # compute damping coefficients
    update_dτV_α_β!(dyrel, CFL)

    return nothing
end

# variational version
function DYREL!(dyrel::JustRelax.DYREL, stokes::JustRelax.StokesArrays, rheology, phase_ratios, ϕ, di, dt, ρgy = nothing, θdt = dt; CFL = dyrel.CFL, γfact = dyrel.γfact, air_phase::Integer = 0)
    # compute bulk viscosity and penalty parameter
    compute_bulk_viscosity_and_penalty!(dyrel, stokes, rheology, phase_ratios, ϕ, γfact, dt, air_phase)
    if ndims(stokes.P) == 3 && ImplicitGlobalGrid.grid_is_initialized()
        update_halo!(stokes.viscosity.η, dyrel.γ_eff)
    end

    # compute Gershgorin estimates for maximum eigenvalues and diagonal preconditioners
    Gershgorin_variational!(Val(ndims(stokes.P)), dyrel, stokes, phase_ratios, ϕ, rheology, di, dt, ρgy, θdt; air_phase)

    # compute damping coefficients
    update_dτV_α_β!(dyrel, CFL)

    return nothing
end


"""
    compute_bulk_viscosity_and_penalty!(dyrel, stokes, rheology, phase_ratios, γfact, dt)

Compute the bulk viscosity `dyrel.ηb` and the effective penalty `dyrel.γ_eff` at cell
centers, with `Kb` the phase-averaged bulk modulus:

- `ηb = Kb * dt` (infinite for incompressible phases);
- `γ_num = γfact * η`, with `η` the viscosity `penalty_viscosity` selects for `dyrel.penalty`;
- `γ_phy = Kb * dt` (`γ_num` where `Kb` is infinite);
- `γ_eff = γ_phy * γ_num / (γ_phy + γ_num)`.

# Arguments
- `dyrel`: `JustRelax.DYREL` struct to update.
- `stokes`: `JustRelax.StokesArrays`.
- `rheology`: Material properties.
- `phase_ratios`: Phase fraction information.
- `γfact`: Numerical factor for penalty parameter.
- `dt`: Time step.
"""
function compute_bulk_viscosity_and_penalty!(dyrel, stokes, rheology, phase_ratios, γfact, dt)
    ni = size(stokes.P)
    (; η, ηv) = stokes.viscosity
    (; penalty) = dyrel
    η_mean = mean_penalty_viscosity(penalty, η, nothing)
    @parallel (@idx ni) compute_bulk_viscosity_and_penalty!(dyrel.ηb, dyrel.γ_eff, rheology, phase_ratios.center, η, ηv, η_mean, γfact, dt, penalty)
    update_penalty_halo!(penalty, dyrel.γ_eff)
    return nothing
end

function mean_penalty_viscosity(η)
    MPI.Initialized() || return mean(η[.!isinf.(η)])
    # count every global cell once, so the penalty does not depend on the domain decomposition
    weight = owned_cells(η) .& .!isinf.(η)
    η_sum = sum_mpi((ηᵢ, w) -> w ? ηᵢ : zero(ηᵢ), η, weight)
    return η_sum / sum_mpi(weight)
end

mean_penalty_viscosity(::JustRelax.AbstractPenalty, η, _) = mean_penalty_viscosity(η)

# Arithmetic and harmonic means of the finite viscosities of the rock cells
function mean_penalty_viscosity(::BoundedPenalty, η, ϕ)
    weight = owned_rock_cells(η, ϕ) .& .!isinf.(η)
    total(f) = MPI.Initialized() ? sum_mpi(f, η, weight) : mapreduce(f, +, η, weight)
    n = total((_, w) -> w)
    return total((ηᵢ, w) -> w ? ηᵢ : zero(ηᵢ)) / n, n / total((ηᵢ, w) -> w ? inv(ηᵢ) : zero(ηᵢ))
end

owned_rock_cells(η, ::Nothing) = owned_cells(η)
function owned_rock_cells(η, ϕ::JustRelax.RockRatio)
    rock = similar(η, Bool)
    @parallel (@idx size(η)) update_valid_c_mask!(rock, ϕ)
    return rock .& owned_cells(η)
end

# Bounds of `BoundedPenalty` in units of the viscosity around the cell and of the harmonic mean
const PENALTY_NEIGHBOR_FACTOR = 30
const PENALTY_FLOOR_FACTOR = 10

# Viscosity that scales the numerical penalty of cell `I`; `ϕ` is the `RockRatio` or `nothing`.
Base.@propagate_inbounds @inline penalty_viscosity(::GlobalPenalty, η, ηv, ϕ, η_mean, I::Vararg{Integer, N}) where {N} = η_mean
Base.@propagate_inbounds @inline function penalty_viscosity(::LocalPenalty, η, ηv, ϕ, η_mean, I::Vararg{Integer, N}) where {N}
    η_local = η[I...]
    return isinf(η_local) ? η_mean : η_local
end
Base.@propagate_inbounds @inline function penalty_viscosity(::BoundedPenalty, η, ηv, ϕ, η_means, I::Vararg{Integer, N}) where {N}
    arithmetic, harmonic = η_means
    return min(arithmetic, max(PENALTY_NEIGHBOR_FACTOR * max_cell_viscosity(η, ηv, ϕ, I...), PENALTY_FLOOR_FACTOR * harmonic))
end

# Largest viscosity of a cell and its vertices. `ηv` is not computed in 3D.
Base.@propagate_inbounds @inline max_cell_viscosity(η, ηv, ϕ, i, j, k) = η[i, j, k]
Base.@propagate_inbounds @inline max_cell_viscosity(η, ηv, ϕ, i, j) = max(
    η[i, j], rock_vertex_viscosity(ηv, ϕ, i, j), rock_vertex_viscosity(ηv, ϕ, i + 1, j),
    rock_vertex_viscosity(ηv, ϕ, i, j + 1), rock_vertex_viscosity(ηv, ϕ, i + 1, j + 1),
)

Base.@propagate_inbounds @inline rock_vertex_viscosity(ηv, ::Nothing, i, j) = ηv[i, j]
Base.@propagate_inbounds @inline rock_vertex_viscosity(ηv, ϕ::JustRelax.RockRatio, i, j) =
    isvalid(ϕ.vertex, i, j) ? ηv[i, j] : zero(eltype(ηv))

# The outermost vertex viscosities of a rank are one-sided until the solver exchanges them, so the
# cells that read them take the value of the neighboring rank.
update_penalty_halo!(::JustRelax.AbstractPenalty, γ_eff) = nothing
update_penalty_halo!(::BoundedPenalty, γ_eff) = update_halo_synced!(γ_eff)


@parallel_indices (I...) function compute_bulk_viscosity_and_penalty!(ηb, γ_eff, rheology, phase_ratios_center, η, ηv, η_mean, γfact, dt, penalty)

    # bulk viscosity
    ratios = @inbounds @cell phase_ratios_center[I...]
    Kbdt = fn_ratio(get_bulk_modulus, rheology, ratios) * dt
    ηb[I...] = Kbdt

    γ_num = γfact * @inbounds penalty_viscosity(penalty, η, ηv, nothing, η_mean, I...)
    γ_phy = isinf(Kbdt) ? γ_num : Kbdt
    γ_eff[I...] = γ_phy * γ_num / (γ_phy + γ_num)

    return nothing
end


# variational version

function compute_bulk_viscosity_and_penalty!(dyrel, stokes, rheology, phase_ratios, ϕ, γfact, dt, air_phase)
    ni = size(stokes.P)
    (; η, ηv) = stokes.viscosity
    (; penalty) = dyrel
    η_mean = mean_penalty_viscosity(penalty, η, ϕ)
    @parallel (@idx ni) compute_bulk_viscosity_and_penalty!(dyrel.ηb, dyrel.γ_eff, rheology, phase_ratios.center, η, ηv, ϕ, air_phase, η_mean, γfact, dt, penalty)
    update_penalty_halo!(penalty, dyrel.γ_eff)
    return nothing
end

# `ηb` holds the same material quantity as the full-volume solver: the rock fraction
# reaches the continuity equation through the assembled residual (see
# `variational_continuity_residual`), not through its coefficients.
#
# `γ_eff` is not a coefficient of that equation but the step length of the pressure
# update `P += γ_eff * RP`, so it must undo the weight `RP` carries. The Schur
# complement of a cut cell is proportional to `ϕ.center` — the row is weighted by it
# while the momentum rows it drives are normalized by their own rock fraction through
# `Dx`/`Dy` — hence the reciprocal factor here. Without it the pressure of a cut cell
# relaxes `ϕ.center` times slower than the rest of the domain and is left visibly
# under-converged along a free surface. Every consumer multiplies at least one rock
# fraction back in (`γ_eff * RP` and the single center-fraction factor used by the
# Gershgorin bound), so no second volume-fraction factor is introduced; `isvalid_c`
# guarantees the divisor is positive.
@parallel_indices (I...) function compute_bulk_viscosity_and_penalty!(ηb, γ_eff, rheology, phase_ratios_center, η, ηv, ϕ::JustRelax.RockRatio, air_phase, η_mean, γfact, dt, penalty)

    if isvalid_c(ϕ, I...)
        ratios = viscosity_phase_ratio(air_phase, @cell(phase_ratios_center[I...]))
        Kbdt = fn_ratio(get_bulk_modulus, rheology, ratios) * dt
        ηb[I...] = Kbdt

        γ_num = γfact * @inbounds penalty_viscosity(penalty, η, ηv, ϕ, η_mean, I...)
        γ_phy = isinf(Kbdt) ? γ_num : Kbdt
        γ_eff[I...] = γ_phy * γ_num / (γ_phy + γ_num) / ϕ.center[I...]
    else
        ηb[I...] = 0.0e0
        γ_eff[I...] = 0.0e0
    end

    return nothing
end
