# Factorized sparse approximate inverse (FSAI) of the 2D momentum operator A, `M = GᵀG S ≈ A⁻¹`. A row
# of `G` holds a velocity node and its west and south neighbors of the same component. The factor is
# the closed form for that pattern, from the diagonal and couplings of the Gershgorin kernel.
#
# On a stretched grid only `S A` is symmetric, with `S` the control volume of the node, so `G`
# factors `S A` and acts on `S R`. `GᵀG` is symmetric positive definite for any subset of couplings.
#
# Along a periodic axis the pattern wraps: the first row takes the last one as its west or south
# neighbor, so that `G` is translation invariant.

function preconditioner_state(::FSAI, ni::NTuple{N, Integer}, periodic) where {N}
    # with fewer cells the west and east neighbors of a row coincide, and the closed form is not the
    # FSAI row of the matrix
    for d in 1:N
        periodic[d] && ni[d] < 3 && throw(ArgumentError("the `FSAI` preconditioner needs at least 3 cells along a periodic direction; direction $d has $(ni[d])"))
    end
    face_arrays() = ntuple(d -> @zeros(ntuple(c -> ni[c] + 2 - (c == d), Val(N))...), Val(N))
    η_build = (@zeros(ni...), @zeros((ni .+ 1)...))
    iteration = AcceleratedIteration{eltype(η_build[1])}()
    g, gW, gS, R = ntuple(_ -> face_arrays(), Val(4))
    gB, W = N == 3 ? (face_arrays(), face_arrays()) : ((), ())
    return FSAIState(g, gW, gS, gB, W, R, η_build, iteration)
end

preconditioner_name(::FSAIState) = "FSAI"
rebuild_factor(::FSAIState) = 1.1

function build!(state::FSAIState, ctx)
    (; stokes) = ctx
    η = (stokes.viscosity.η, stokes.viscosity.ηv)
    momentum_diagonal!(ctx)
    # `R` is free until the next residual: it holds the diagonal S D, which a row next to a rank
    # interface reads from the neighboring rank. An infinite diagonal removes a row and the couplings
    # to it from the factor: prescribed velocities, eliminated rows and what lies outside the domain.
    foreach(A -> fill!(A, Inf), state.R)
    build_factor!(state, ctx)
    # the residual leaves the outermost entries on the domain boundary alone, and `update!` reads them
    foreach(A -> fill!(A, 0), state.R)
    # a global count of the owned rows, so that every rank throws
    invalid = sum(A -> sum_mpi(x -> isfinite(x) ? 0 : 1, view(A, owned_ranges(A)...)), state.g)
    iszero(invalid) || error("the FSAI factor of $invalid velocity rows has a pivot that is not positive. A free-surface stabilization or viscosity that is not finite and positive causes this, and so does a cut cell without a connection to the rest of the rock, where the momentum operator is singular; use `preconditioner = Jacobi()`")
    update_halo_synced!(state.g..., state.gW..., state.gS..., state.gB...)
    foreach(copyto!, state.η_build, η)
    return fsai_bound(state)
end

# λmax(M A) ≤ 4 is a proven bound in 2D: `FSAIBound.eigenvalue_le_four` in verification/JustRelax/. It covers
# variable viscosity and spacing, the penalty, free-slip, no-slip and prescribed velocities, rock
# fractions, eliminated rows and the vertical part of the free-surface stabilization, for positive
# diagonals and pivots. The horizontal part of the stabilization is not covered. On periodic axes
# `FSAIBound3D.eigenvalue_le_four_planar` and `FSAIPeriodic.eigenvalue_le_four` give the same bound
# for the wrapped pattern.
fsai_bound(::FSAIState{2}) = 4

# S D in `R`, then the factor
function build_factor!(state::FSAIState{2}, ctx)
    (; stokes, ϕ, air_phase, dyrel, fields, rheology, phase_ratios, grid, dt, dirichlet) = ctx
    (; g, gW, gS, R) = state
    (; di) = grid
    ni = size(stokes.P)
    nblocks, nthreads = thread_blocks(ni)
    @parallel (@idx ni) nblocks nthreads fsai_diagonal!(R, fields.D, fields.λmaxV, ϕ, di.center, di.vertex, dirichlet)
    update_halo_synced!(R...)
    @parallel (@idx ni) nblocks nthreads fsai_factor!(
        g, gW, gS, R, stokes.viscosity.η, stokes.viscosity.ηv, dyrel.γ_eff, ϕ, air_phase, di.center, di.vertex, di.velocity,
        phase_ratios.vertex, phase_ratios.center, rheology, dt, periodic_rows(fields.D, ni),
    )
    return nothing
end

function update!(state::FSAIState{2}, V, dVdτ, m, β, dirichlet)
    (; g, gW, gS, R) = state
    ni = size(state.η_build[1])
    @parallel_async (@idx ni) fsai_update_V!(V, dVdτ, R, g, gW, gS, m, β, dirichlet, ni, periodic_rows(dVdτ, ni))
    return nothing
end

# Periodic directions of momentum-row arrays shaped like the residuals: one row per cell
periodic_rows(A, ni::NTuple{N, Integer}) where {N} = ntuple(d -> size(A[d], d) == ni[d], Val(N))

# Storage index of the previous and next momentum row along an axis of `n` cells. On a periodic
# axis the rows are stored at 2:n+1, and the first and the last are neighbors across the seam.
@inline prev_row(I, n, periodic) = ifelse(periodic & (I == 2), n + 1, I - 1)
@inline next_row(I, n, periodic) = ifelse(periodic, wrap_next(I - 1, n) + 1, I + 1)

# S D, infinite in rows without an unknown
@parallel_indices (i, j) function fsai_diagonal!(SD, D, λmaxV, ϕ, di_center, di_vertex, dirichlet)
    I, J = i + 1, j + 1
    @inbounds begin
        if i ≤ size(D[1], 1) && j ≤ size(D[1], 2) && active_row(ϕ, Val(1), i, j) && has_coefficients(D[1], λmaxV[1], i, j) && !isdirichlet(dirichlet.Vx, I, J)
            SD[1][I, J] = @dx(di_center, i) * @dy(di_vertex, j) * D[1][i, j]
        end
        if i ≤ size(D[2], 1) && j ≤ size(D[2], 2) && active_row(ϕ, Val(2), i, j) && has_coefficients(D[2], λmaxV[2], i, j) && !isdirichlet(dirichlet.Vy, I, J)
            SD[2][I, J] = @dx(di_vertex, i) * @dy(di_center, j) * D[2][i, j]
        end
    end
    return nothing
end

@inline active_row(::Nothing, ::Val, i, j) = true
Base.@propagate_inbounds @inline active_row(ϕ::JustRelax.RockRatio, ::Val{1}, i, j) = isvalid_vx(ϕ, i + 1, j)
Base.@propagate_inbounds @inline active_row(ϕ::JustRelax.RockRatio, ::Val{2}, i, j) = isvalid_vy(ϕ, i, j + 1)

# A row of a cut cell whose cells and vertices all lie in the air has no matrix entries. The Gershgorin
# kernel stores a unit diagonal and bound for it (`set_preconditioner!`); the bound of a row with
# viscous entries is at least 2.
Base.@propagate_inbounds @inline has_coefficients(D, λmaxV, i, j) = !(isone(D[i, j]) && isone(λmaxV[i, j]))

# Row of G for the diagonal `d`, the couplings `aW`, `aS` ≥ 0 (minus the matrix entries) and the
# diagonals of the neighbors. The pivot is at least `d - aW - aS ≥ 0`, because `aW ≤ dW` and `aS ≤ dS`.
# It is zero, up to round-off, exactly where the node and the west and south neighbors it couples to
# have no other matrix entry, as in an isolated cut cell (`FSAIPivot.lean` in verification/JustRelax/).
# The operator is then singular. The pivots of a larger isolated patch are positive, although the
# operator is singular there too.
@inline function fsai_row(d, aW, aS, dW, dS)
    fW, fS = aW / dW, aS / dS
    pivot = d - aW * fW - aS * fS
    # written so that an infinite `d` passes and NaN does not
    g = pivot ≥ 10 * eps(typeof(d)) * d ? inv(sqrt(pivot)) : oftype(d, NaN)
    return g, fW * g, fS * g
end

@inline penalty(γ_eff, ::Nothing, i, j) = γ_eff[i, j]
Base.@propagate_inbounds @inline penalty(γ_eff, ϕ, i, j) = γ_eff[i, j] * ϕ.center[i, j]
vertex_fraction(::Nothing) = nothing
vertex_fraction(ϕ) = ϕ.vertex
cell_fraction(::Nothing) = nothing
cell_fraction(ϕ) = ϕ.center

@parallel_indices (i, j) function fsai_factor!(
        g, gW, gS, SD, η::AbstractArray{T, 2}, ηv, γ_eff, ϕ, air_phase, di_center, di_vertex, di_velocity,
        phase_vertex, phase_center, rheology, dt, periodic
    ) where {T}
    SDx, SDy = SD
    nx, ny = size(η)
    I, J = i + 1, j + 1
    IW, JS = prev_row(I, nx, periodic[1]), prev_row(J, ny, periodic[2])
    @inbounds begin
        normal = penalty(γ_eff, ϕ, i, j) + T(4) / T(3) * weighted_viscosity(cell_fraction(ϕ), η, phase_center, air_phase, rheology, dt, i, j)

        # a periodic axis carries the seam row of its own component
        if I < size(SDx, 1) + periodic[1] && J < size(SDx, 2)
            shear = weighted_viscosity(vertex_fraction(ϕ), ηv, phase_vertex, air_phase, rheology, dt, i + 1, j)
            aW = normal * @dy(di_vertex, j) / @dx(di_vertex, i)
            aS = shear * @dx(di_center, i) / @dy(di_velocity[1], j)
            g[1][I, J], gW[1][I, J], gS[1][I, J] = fsai_row(SDx[I, J], aW, aS, SDx[IW, J], SDx[I, JS])
        end

        if I < size(SDy, 1) && J < size(SDy, 2) + periodic[2]
            shear = weighted_viscosity(vertex_fraction(ϕ), ηv, phase_vertex, air_phase, rheology, dt, i, j + 1)
            aW = shear * @dy(di_center, j) / @dx(di_velocity[2], i)
            aS = normal * @dx(di_vertex, i) / @dy(di_vertex, j)
            g[2][I, J], gW[2][I, J], gS[2][I, J] = fsai_row(SDy[I, J], aW, aS, SDy[IW, J], SDy[I, JS])
        end
    end
    return nothing
end

# (G R)[I, J], with the control volume already in `R` and `IW`, `JS` the previous rows
Base.@propagate_inbounds @inline fsai_forward(R, g, gW, gS, I, J, IW, JS) =
    g[I, J] * R[I, J] + gW[I, J] * R[IW, J] + gS[I, J] * R[I, JS]

# (GᵀG R)[I, J], with `G R` evaluated at the row and at its next rows `IE` and `JN`, whose previous
# rows are `I` and `J`. At the last rows these are the outermost entries on the high sides, and the
# reads reach the diagonal neighbors (IE, JS) and (IW, JN); the halos of `R` and of the factor supply
# them at a rank interface.
Base.@propagate_inbounds @inline function fsai_apply(R, g, gW, gS, I, J, IW, JS, IE, JN)
    w = fsai_forward(R, g, gW, gS, I, J, IW, JS)
    wE = fsai_forward(R, g, gW, gS, IE, J, I, JS)
    wN = fsai_forward(R, g, gW, gS, I, JN, IW, J)
    return g[I, J] * w + gW[IE, J] * wE + gS[I, JN] * wN
end

# dVdτ = m dVdτ + GᵀG R, V += β dVdτ
@parallel_indices (i, j) function fsai_update_V!(V, dVdτ, R, g, gW, gS, m, β, dirichlet, ni, periodic)
    I, J = i + 1, j + 1
    IW, JS = prev_row(I, ni[1], periodic[1]), prev_row(J, ni[2], periodic[2])
    IE, JN = next_row(I, ni[1], periodic[1]), next_row(J, ni[2], periodic[2])
    ntuple(Val(2)) do d
        @inline
        @inbounds if i ≤ size(dVdτ[d], 1) && j ≤ size(dVdτ[d], 2)
            if isdirichlet(dirichlet[d], I, J)
                apply_dirichlet!(V[d], dirichlet[d], I, J)
                dVdτ[d][i, j] = zero(eltype(dVdτ[d]))
            else
                v = m * dVdτ[d][i, j] + fsai_apply(R[d], g[d], gW[d], gS[d], I, J, IW, JS, IE, JN)
                dVdτ[d][i, j] = v
                V[d][I, J] += β * v
            end
        end
    end
    return nothing
end
