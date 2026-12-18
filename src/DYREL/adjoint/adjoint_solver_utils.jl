# Setup and residual utilities of the adjoint solve. The inner velocity solver (damped dynamic
# relaxation) and the FGMRES are in `adjoint_linear_solver.jl`.

# At the start of a solve: clear the stress and strain-rate seeds and reset the residuals.
function initialize_adjoint_iteration!(adjoint, ni)
    (; ε, τ) = adjoint
    foreach(A -> fill!(A, 0), (ε.xx, ε.yy, ε.xy, τ.xx, τ.yy, τ.xy_c, τ.II, τ.xx_v, τ.yy_v, τ.xy))
    reset_adjoint_residuals!(adjoint, ni)
    return nothing
end

const ADJOINT_SOLVER_OPTIONS = (
    :ϵ, :total_iterMax, :nout, :verbose_PH, :pressure_relaxation, :penalty_factor,
    :precond_sweeps, :restart,
)

# Iteration controls of the adjoint solve: those of the forward solve, overridden by
# `adjoint_kwargs`.
function adjoint_solver_options(forward::NamedTuple, adjoint_kwargs)
    adjoint_kwargs isa NamedTuple ||
        throw(ArgumentError("`adjoint_kwargs` must be a NamedTuple, got $(typeof(adjoint_kwargs))"))
    unknown = filter(∉(ADJOINT_SOLVER_OPTIONS), keys(adjoint_kwargs))
    isempty(unknown) || throw(
        ArgumentError("unknown adjoint solver option(s) $unknown; supported: $ADJOINT_SOLVER_OPTIONS")
    )
    return merge(forward, adjoint_kwargs)
end

function adjoint_penalty_factor(factor)
    factor isa Real && isfinite(factor) && factor > 0 ||
        throw(ArgumentError("penalty_factor must be finite and positive"))
    return factor
end

@parallel_indices (i, j) function local_adjoint_penalty!(Γ, η, ηb, ϕ, factor)
    @inbounds begin
        weight = isvalid_c(ϕ, i, j) ? ϕ.center[i, j] : 0.0
        if iszero(weight)
            Γ[i, j] = 0.0
        else
            numerical = factor * η[i, j]
            physical = isinf(ηb[i, j]) ? numerical : ηb[i, j]
            # Harmonic combination, without multiplying dimensional viscosities together.
            lo, hi = minmax(physical, numerical)
            Γ[i, j] = lo / (1 + lo / hi) / weight
        end
    end
    return nothing
end

function configure_adjoint_penalty!(dyrel, stokes, rock, factor)
    @parallel (@idx size(stokes.P)) local_adjoint_penalty!(
        dyrel.γ_eff, stokes.viscosity.η, dyrel.ηb, rock, factor,
    )
    sum_mpi(x -> !(isfinite(x) && x ≥ 0), dyrel.γ_eff) == 0 ||
        throw(ArgumentError("local adjoint penalty must be finite and nonnegative"))
    return nothing
end

"""
    adjoint_dyrel!(stokes_ad, dyrel)

Return the adjoint's own `DYREL` state, kept in `stokes_ad` between adjoint solves, so that the
forward `dyrel` is never modified. It takes the bulk viscosity and the scalar parameters of the
forward `dyrel`; the adjoint solve sets its own penalty, diagonal, eigenvalue bound and
pseudo-time steps (`configure_adjoint_penalty!`, `probed_step!`). The damping carries over from
the previous adjoint solve; the first solve starts from the forward damping. The
pseudo-velocity history starts at zero.
"""
function adjoint_dyrel!(stokes_ad, dyrel::JustRelax.DYREL)
    names = fieldnames(JustRelax.DYREL)
    previous = stokes_ad.solver.dyrel
    reuse = typeof(previous) === typeof(dyrel) && all(names) do name
        A = getfield(dyrel, name)
        !(A isa AbstractArray) || size(A) == size(getfield(previous, name))
    end
    fields = map(names) do name
        A = getfield(dyrel, name)
        A isa AbstractArray || return A
        reuse || return copy(A)
        B = getfield(previous, name)
        name === :ηb && copyto!(B, A)
        return B
    end
    adjoint = JustRelax.DYREL(fields...)
    fill!(adjoint.dVxdτ, 0)
    fill!(adjoint.dVydτ, 0)
    stokes_ad.solver.dyrel = adjoint
    return adjoint
end

# A pressure objective seeds only the continuity adjoint, so its momentum residual at λ = 0 is
# zero. Measure it instead against the momentum residual of a first pressure estimate: λV = 0
# and λP = γ times the pressure seed, which `stokes_ad.P` holds on entry. Expects λ = 0 and leaves it so.
# `evaluate_residual!()` returns the momentum residual norms of the current λ.
function pressure_objective_reference!(evaluate_residual!, stokes_ad, dyrel, pressure_relaxation)
    @. stokes_ad.λP = pressure_relaxation * dyrel.γ_eff * stokes_ad.P
    errV = evaluate_residual!()
    fill!(stokes_ad.λP, 0)
    return errV
end

# Per-iteration reset. Enzyme zeroes the shadow of every output it propagates, so one reverse
# sweep consumes the stress, strain-rate and residual seeds; only the accumulated residuals P and
# V need zeroing. `initialize_adjoint_iteration!` clears everything, at the start of a solve.
# `λV` and `λP` are the point the residual is evaluated at: the adjoint unknowns, a Krylov
# vector of the FGMRES, or a probe direction.
function reset_adjoint_residuals!(
        adjoint, ni, λV = (adjoint.λV.Vx, adjoint.λV.Vy), λP = adjoint.λP,
    )
    @parallel (@idx ni .+ 2) _reset_adjoint_residuals!(
        adjoint.P,
        (adjoint.V.Vx, adjoint.V.Vy),
        (adjoint.R.Rx, adjoint.R.Ry, adjoint.R.RP),
        λV,
        λP,
    )
    return nothing
end

@parallel_indices (i, j) function _reset_adjoint_residuals!(P, V, R, λV, λP)
    if i ≤ size(P, 1) && j ≤ size(P, 2)
        @inbounds begin
            P[i, j] = 0.0
            R[3][i, j] = λP[i, j]
        end
    end
    if i ≤ size(V[1], 1) && j ≤ size(V[1], 2)
        @inbounds V[1][i, j] = 0.0
    end
    if i ≤ size(V[2], 1) && j ≤ size(V[2], 2)
        @inbounds V[2][i, j] = 0.0
    end
    if i ≤ size(R[1], 1) && j ≤ size(R[1], 2)
        @inbounds R[1][i, j] = λV[1][i + 1, j + 1]
    end
    if i ≤ size(R[2], 1) && j ≤ size(R[2], 2)
        @inbounds R[2][i, j] = λV[2][i + 1, j + 1]
    end
    return nothing
end
