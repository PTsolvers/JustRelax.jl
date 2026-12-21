# The pressure passes that precondition the adjoint FGMRES, and the FGMRES itself.
#
# Each pass fixes λP and iterates on the Schur-corrected momentum system M λV = f for λV, where
# M = A_vvᵀ + A_pvᵀ γ A_vpᵀ is applied by one reverse sweep:
#
#   inner_solve!(solver, problem, sweeps)
#
# `problem` holds `residual!` (the `AdjointOperator`), the unknowns `λVi`, the residual `R`
# (interior rows), the diagonal `D` and `nout`.

# The Schur-complement (penalty) term of the adjoint momentum residual: r_V += A_pvᵀ γ r_P, with
# A_pv = −ϕ div the derivative of the continuity residual, so A_pvᵀ is the ϕ-weighted gradient.
# It is the transpose of the forward penalty; rows eliminated by `ϕ` are set to zero.
@parallel_indices (i, j) function adjoint_schur_correction!(
        Rx, Ry, P, γ_eff, Dx, Dy, ϕ::JustRelax.RockRatio, _di_center,
    )
    @inbounds begin
        if i ≤ size(Dx, 1) && j ≤ size(Dx, 2)
            if isvalid_vx(ϕ, i + 1, j)
                iE = wrap_next(i, size(γ_eff, 1))
                Rx[i + 1, j + 1] -= (
                    ϕ.center[i, j] * γ_eff[i, j] * P[i, j] -
                        ϕ.center[iE, j] * γ_eff[iE, j] * P[iE, j]
                ) * @dx(_di_center, i)
            else
                Rx[i + 1, j + 1] = 0.0
            end
        end
        if i ≤ size(Dy, 1) && j ≤ size(Dy, 2)
            if isvalid_vy(ϕ, i, j + 1)
                jN = wrap_next(j, size(γ_eff, 2))
                Ry[i + 1, j + 1] -= (
                    ϕ.center[i, j] * γ_eff[i, j] * P[i, j] -
                        ϕ.center[i, jN] * γ_eff[i, jN] * P[i, jN]
                ) * @dy(_di_center, j)
            else
                Ry[i + 1, j + 1] = 0.0
            end
        end
    end
    return nothing
end

#### Damped dynamic relaxation

"""
    AdjointDR

Damped dynamic relaxation of the adjoint velocity, the iteration of the forward solver on the
adjoint operator. It is scaled by the diagonal of the adjoint operator and takes its step from
λmax of the scaled operator ([`probed_step!`](@ref)); the damping is re-estimated from the
adjoint operator as the forward solver does (`update_adjoint_damping!`).
"""
struct AdjointDR{V, R, D, M, P, N}
    λV::V                       # adjoint velocity arrays, ghost rows included
    R::R                        # adjoint momentum residual arrays, ghost rows included
    dyrel::D                    # the adjoint's own DYREL state
    masks::M                    # momentum rows of the damping estimate
    stored::Base.RefValue{Int}  # iteration of the stored step, 0 if none
    ϕ::P
    ni::N
end

function AdjointDR(stokes_ad, dyrel, maskV, maskRi, periodic, ϕ, ni)
    # the norm rows, on arrays of the full momentum-row size
    masks = map(maskV, maskRi) do mask, trimmed
        rows = fill!(similar(mask), false)
        norm_rows(rows, periodic) .= trimmed
        rows
    end
    return AdjointDR(
        (stokes_ad.λV.Vx, stokes_ad.λV.Vy), (stokes_ad.V.Vx, stokes_ad.V.Vy), dyrel, masks,
        Ref(0), ϕ, ni,
    )
end

# One pass of `sweeps` sweeps on a new right-hand side, from λV = 0 and from rest: the momentum
# and the stored step of the previous pass belong to another right-hand side.
function inner_solve!(dr::AdjointDR, problem, sweeps)
    (; λV, R, dyrel, ϕ, ni) = dr
    dr.stored[] = 0
    fill!(dyrel.dVxdτ, 0)
    fill!(dyrel.dVydτ, 0)
    for iter in 1:sweeps
        problem.residual!()
        @parallel (@idx ni) adjoint_damped_update!(
            λV..., dyrel.dVxdτ, dyrel.dVydτ, R..., dyrel.Dx, dyrel.Dy,
            dyrel.αVx, dyrel.αVy, dyrel.βVx, dyrel.βVy, dyrel.dτVx, dyrel.dτVy, ϕ,
        )
        update_adjoint_damping!(dr, problem.R, iter, problem.nout)
    end
    return nothing
end

# One damped pseudo-time step of the adjoint velocity from the Schur-corrected residual. Rows
# eliminated by `ϕ` are held at zero, as in the forward `compute_DR_residual_update_V!`.
@parallel_indices (i, j) function adjoint_damped_update!(
        Vx, Vy, dVxdτ, dVydτ, Rx, Ry, Dx, Dy, αVx, αVy, βVx, βVy, dτVx, dτVy,
        ϕ::JustRelax.RockRatio,
    )
    @inbounds begin
        if i ≤ size(Dx, 1) && j ≤ size(Dx, 2)
            if isvalid_vx(ϕ, i + 1, j)
                dVx_new, ΔVx = damped_update_V(dVxdτ[i, j], Rx[i + 1, j + 1] / Dx[i, j], αVx[i, j], βVx[i, j], dτVx[i, j])
                dVxdτ[i, j] = dVx_new
                Vx[i + 1, j + 1] += ΔVx
            else
                dVxdτ[i, j] = 0.0
                Vx[i + 1, j + 1] = 0.0
            end
        end
        if i ≤ size(Dy, 1) && j ≤ size(Dy, 2)
            if isvalid_vy(ϕ, i, j + 1)
                dVy_new, ΔVy = damped_update_V(dVydτ[i, j], Ry[i + 1, j + 1] / Dy[i, j], αVy[i, j], βVy[i, j], dτVy[i, j])
                dVydτ[i, j] = dVy_new
                Vy[i + 1, j + 1] += ΔVy
            else
                dVydτ[i, j] = 0.0
                Vy[i + 1, j + 1] = 0.0
            end
        end
    end
    return nothing
end

@inline preconditioned_residual(R, D) = iszero(D) ? zero(R) : R / D

# The adjoint iterates on the consistent tangent of the converged forward state, whose smallest
# eigenvalue can lie far from the one the forward damping was tuned to (a yielding plastic
# tangent is much softer). Re-estimate the damping every `nout` iterations as the forward solver
# does: λmin is the Rayleigh quotient of the last velocity step against the change of the
# preconditioned residual it caused. The residual of a step only exists in the next iteration,
# so the step and its residual are stored one iteration before each estimate. `residuals` are
# the adjoint momentum residuals of the current iterate.
function update_adjoint_damping!(dr::AdjointDR, residuals, iter, nout)
    (; dyrel, masks, stored, ni) = dr
    if iszero((iter + 1) % nout)
        @parallel (@idx ni) compute_dV!(
            (dyrel.dVx, dyrel.dVy), (dyrel.dVxdτ, dyrel.dVydτ),
            (dyrel.βVx, dyrel.βVy), (dyrel.dτVx, dyrel.dτVy),
        )
        @. dyrel.Rx0 = preconditioned_residual(residuals[1], dyrel.Dx)
        @. dyrel.Ry0 = preconditioned_residual(residuals[2], dyrel.Dy)
        stored[] = iter
    elseif iszero(iter % nout) && stored[] == iter - 1
        λminV = adjoint_λminV(
            (dyrel.dVx, dyrel.dVy), residuals, (dyrel.Dx, dyrel.Dy), (dyrel.Rx0, dyrel.Ry0), masks,
        )
        @parallel (@idx ni) update_cV!((dyrel.cVx, dyrel.cVy), 2 * √(λminV) * dyrel.c_fact)
        update_dτV_α_β!(dyrel)
    end
    return nothing
end

function adjoint_λminV(dV, residuals, D, residuals0, masks)
    numerator = sum(
        ntuple(Val(2)) do d
            sum_mpi(
                (m, dv, r, Dd, r0) -> m ? dv * (preconditioned_residual(r, Dd) - r0) : zero(dv),
                masks[d], dV[d], residuals[d], D[d], residuals0[d],
            )
        end
    )
    denominator = sum(
        ntuple(d -> sum_mpi((m, dv) -> m ? abs2(dv) : zero(abs2(dv)), masks[d], dV[d]), Val(2))
    )
    return rayleigh_quotient(numerator, denominator)
end

#### Flexible GMRES on the full adjoint system

# Krylov acceleration of the pressure passes: restarted FGMRES on the full system
# A (λV, λP) = b, right-preconditioned by one pass (`inner_solve!` for `sweeps` sweeps, then the
# λP update) applied to the Krylov vector. The λP update scales r_P by harm(η, ηb) + γ, the
# cellwise inverse Schur complement of the penalized system, so that γ only has to condition the inner
# solve and the pressure step is right for any penalty. The inner product
# is weighted by `error_weights(measure)` (momentum components, pressure) at the start of each cycle,
# so that the norm GMRES minimizes follows the convergence measure. `verbose` prints, per
# restart cycle, its Krylov steps and sweeps, the pass length and the reduction of the Krylov
# residual estimate. Returns
# `(err, iter, converged)` with the seeded residual of the final λ in place.
function adjoint_fgmres!(
        measure, inner, problem, P, λP, dyrel, maskP, η,
        pressure_relaxation, ϵ, sweeps, total_iterMax; restart = 200,
        stall_ratio = 0.5, max_sweeps = 16 * sweeps, verbose = false,
    )
    (; residual!, λVi, R, D) = problem
    # with a physical bulk viscosity ηb the Schur complement is softened to harm(η, ηb)
    schur = ifelse.(maskP, inv.(inv.(η) .+ inv.(dyrel.ηb)) .+ dyrel.γ_eff, 0.0)
    newvec() = (map(zero, D)..., zero(λP))
    masks = (map(D -> D .> 0, D)..., maskP)
    weights = newvec()
    wdot(a, b) = sum(map((a, b, w) -> sum_mpi((x, y, w) -> x * y * w, a, b, w), a, b, weights))
    axpy!(y, α, x) = foreach((y, x) -> y .+= α .* x, y, x)
    # A z, from the unseeded residual R = −A z of the point z (zero ghost rows)
    direction = map(A -> zero(parent(A)), λVi)
    direction_i = map((A, D) -> @view(A[2:(size(D, 1) + 1), 2:(size(D, 2) + 1)]), direction, D)
    function apply!(out, z)
        foreach(copyto!, direction_i, z[1:2])
        residual!(direction, z[3]; seed = false, schur = false)
        foreach((o, r) -> o .= .-r, out, (R..., P))
        return nothing
    end
    # z ≈ A⁻¹ v: one pass from λ = 0 on the right-hand side v, in the storage of λ.
    # The pass length grows when a restart cycle stalls (see below), which FGMRES allows.
    pass_sweeps = Ref(sweeps)
    function precondition!(z, v)
        set_rhs!(residual!, v)
        foreach(A -> fill!(A, 0), (λVi..., λP))
        inner_solve!(inner, problem, pass_sweeps[])
        @. λP += pressure_relaxation * schur * P
        foreach(copyto!, z, (λVi..., λP))
        clear_rhs!(residual!)
        return pass_sweeps[]
    end

    x = newvec()
    # the Krylov vectors of a step are allocated when a cycle first reaches it
    V = [newvec()]
    Z = empty(V)
    H = zeros(restart + 1, restart)
    cs, sn, g = zeros(restart), zeros(restart), zeros(restart + 1)
    # start from one pass, so that λV has a scale for the continuity weight
    foreach(A -> fill!(A, 0), (λVi..., λP))
    outer_error!(measure, residual!, 1, 0)
    foreach(copyto!, V[1], (R..., P))
    iter = 1 + precondition!(x, V[1])
    cycle = 1
    err, converged = Inf, false
    while true
        cycle += 1
        err_prev = err
        # true residual b − A x of the iterate, which is then also λ
        foreach(copyto!, (λVi..., λP), x)
        err = outer_error!(measure, residual!, cycle, iter)
        iter += 1
        err < ϵ && (converged = true; break)
        iter ≥ total_iterMax && break
        # a cycle that did not halve the error: the pass is too short to carry the correction
        # across the grid (large grids), so double it. Solves that converge are never affected.
        cycle > 2 && err > stall_ratio * err_prev && (pass_sweeps[] = min(2 * pass_sweeps[], max_sweeps))
        foreach((W, m, w) -> W .= ifelse.(m, isfinite(w) ? w : 0.0, 0.0), weights, masks, error_weights(measure))
        foreach(copyto!, V[1], (R..., P))
        β = sqrt(wdot(V[1], V[1]))
        iszero(β) && (converged = true; break)
        foreach(A -> A ./= β, V[1])
        fill!(g, 0)
        g[1] = β
        k = 0
        iter_cycle = iter
        for j in 1:restart
            k = j
            j > length(Z) && (push!(Z, newvec()); push!(V, newvec()))
            iter += precondition!(Z[j], V[j])
            apply!(V[j + 1], Z[j])
            iter += 1
            for i in 1:j
                H[i, j] = wdot(V[j + 1], V[i])
                axpy!(V[j + 1], -H[i, j], V[i])
            end
            H[j + 1, j] = sqrt(wdot(V[j + 1], V[j + 1]))
            H[j + 1, j] > 0 && foreach(A -> A ./= H[j + 1, j], V[j + 1])
            for i in 1:(j - 1)
                H[i, j], H[i + 1, j] = cs[i] * H[i, j] + sn[i] * H[i + 1, j], -sn[i] * H[i, j] + cs[i] * H[i + 1, j]
            end
            r = hypot(H[j, j], H[j + 1, j])
            cs[j], sn[j] = H[j, j] / r, H[j + 1, j] / r
            H[j, j], H[j + 1, j] = r, 0.0
            g[j], g[j + 1] = cs[j] * g[j], -sn[j] * g[j]
            # the weighted norm is a mean, err a maximum: stop below ϵ and let the true check decide
            (abs(g[j + 1]) < 0.5 * ϵ || iter ≥ total_iterMax) && break
        end
        verbose && @printf(
            "cycle %d: %d Krylov steps, %d sweeps, pass %d sweeps, Krylov residual / %.2f\n",
            cycle, k, iter - iter_cycle, pass_sweeps[], β / abs(g[k + 1]),
        )
        y = UpperTriangular(H[1:k, 1:k]) \ g[1:k]
        for j in 1:k
            axpy!(x, y[j], Z[j])
        end
    end
    return err, iter, converged
end

#### Probed diagonal

# Color of row `r` of `n` in one direction: rows `period` apart share a color. In a periodic
# direction whose `n` is not a multiple of `period`, the trailing rows get colors of their own, so
# that no two rows of a color are closer than `period` across the wrap.
@inline function probe_color(r, n, period, periodic)
    n ≤ period && return r - 1
    m = periodic && !iszero(n % period) ? period * (n ÷ period) : n
    return r ≤ m ? (r - 1) % period : period + r - m - 1
end
probe_colors(n, period, periodic) =
    n ≤ period ? n : (periodic && !iszero(n % period) ? period + n % period : period)

# unit vectors of the rows of color (c1, c2); A is a full velocity array, its rows the interior
@parallel_indices (i, j) function set_probe!(A, n1, n2, c1, c2, period, periodic1, periodic2)
    @inbounds begin
        r1, r2 = i - 1, j - 1
        A[i, j] = 1 ≤ r1 ≤ n1 && 1 ≤ r2 ≤ n2 &&
            probe_color(r1, n1, period, periodic1) == c1 &&
            probe_color(r2, n2, period, periodic2) == c2 ? one(eltype(A)) : zero(eltype(A))
    end
    return nothing
end

"""
    probed_diagonal(residual!, λV, R, λP, periodic; period = 5) -> (diagonal, sweeps)

The magnitude of the diagonal of the Schur-corrected adjoint velocity operator `M`, probed by
reverse sweeps: each sweep applies `M` to the unit vectors of one velocity component and one
color, rows `period` apart in each direction (wrap-aware where `periodic`), so that no two of them
share a row of `M` and each probed row of `R = −M e` holds its diagonal entry. Takes
`2 period²` sweeps, plus a few colors at a periodic seam. Rows that are not unknowns come out
zero, and the FGMRES masks them. `R` holds the interior rows of the residual, `λV`
the full velocity arrays.
"""
function probed_diagonal(residual!, λV, R, λP, periodic; period = 5)
    diagonal = map(zero, R)
    direction = map(zero, λV)
    direction_i = map((A, R) -> @view(A[2:(size(R, 1) + 1), 2:(size(R, 2) + 1)]), direction, R)
    zeroP = zero(λP)
    sweeps = 0
    for d in eachindex(λV)
        n1, n2 = size(R[d])
        for c1 in 0:(probe_colors(n1, period, periodic[1]) - 1), c2 in 0:(probe_colors(n2, period, periodic[2]) - 1)
            foreach(A -> fill!(A, 0), direction)
            @parallel (1:size(λV[d], 1), 1:size(λV[d], 2)) set_probe!(
                direction[d], n1, n2, c1, c2, period, periodic[1], periodic[2],
            )
            residual!(direction, zeroP; seed = false)
            @. diagonal[d] = ifelse(direction_i[d] > 0, abs(R[d]), diagonal[d])
            sweeps += 1
        end
    end
    return diagonal, sweeps
end

# a deterministic, pseudo-random start for the power iteration, on rows with a diagonal
@parallel_indices (i, j) function set_power_start!(x, D)
    @inbounds x[i, j] = D[i, j] > 0 ? 1 + abs(sin(12.9898 * i + 78.233 * j)) : zero(eltype(x))
    return nothing
end

"""
    probed_λmax(residual!, D, λV, R, λP; iterations = 20) -> (λmax, sweeps)

Spectral radius of `D⁻¹ M`, with `M` the Schur-corrected adjoint velocity operator and `D` its
probed diagonal, estimated by `iterations` power iterations (one reverse sweep each). The
estimate approaches λmax from below.
"""
function probed_λmax(residual!, D, λV, R, λP; iterations = 20)
    direction = map(zero, λV)
    direction_i = map((A, R) -> @view(A[2:(size(R, 1) + 1), 2:(size(R, 2) + 1)]), direction, R)
    x = map(similar, R)
    foreach((x, D) -> @parallel((1:size(x, 1), 1:size(x, 2)), set_power_start!(x, D)), x, D)
    zeroP = zero(λP)
    norm_x() = sqrt(sum(map(x -> sum_mpi(abs2, x), x)))
    λmax = zero(eltype(D[1]))
    for _ in 1:iterations
        λmax = norm_x()
        foreach((d, x) -> d .= x ./ λmax, direction_i, x)
        residual!(direction, zeroP; seed = false)
        foreach((x, R, D) -> x .= ifelse.(D .> 0, .-R ./ D, zero(eltype(x))), x, R, D)
    end
    return norm_x(), iterations
end

"""
    probed_step!(dr::AdjointDR, residual!, D, λV, R, λP; safety = 1.1) -> sweeps

Scale `dr` by the probed diagonal `D` and take its step from λmax(D⁻¹M) of the adjoint operator
itself ([`probed_λmax`](@ref), `safety` for its underestimate). Returns the sweeps it took.
"""
function probed_step!(dr::AdjointDR, residual!, D, λV, R, λP; safety = 1.1)
    λmax, sweeps = probed_λmax(residual!, D, λV, R, λP)
    (; dyrel) = dr
    foreach((Dd, P) -> Dd .= ifelse.(P .> 0, P, one(eltype(P))), (dyrel.Dx, dyrel.Dy), D)
    foreach(A -> fill!(A, safety * λmax), (dyrel.λmaxVx, dyrel.λmaxVy))
    update_dτV_α_β!(dyrel)
    return sweeps
end
