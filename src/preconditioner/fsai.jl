# Factorized sparse approximate inverse (FSAI) of the 2D momentum operator A, `M = GᵀG S ≈ A⁻¹`. A row
# of `G` holds a velocity node and its west and south neighbors of the same component. The factor is
# the closed form for that pattern, from the diagonal and couplings of the Gershgorin kernel.
#
# On a stretched grid only `S A` is symmetric, with `S` the control volume of the node, so `G`
# factors `S A` and acts on `S R`. `GᵀG` is symmetric positive definite for any subset of couplings.

function preconditioner_state(::FSAI, ni::NTuple{2, Integer}, periodic)
    reject_periodic_preconditioner("FSAI", periodic)
    nx, ny = ni
    face_arrays() = (@zeros(nx + 1, ny + 2), @zeros(nx + 2, ny + 1))
    η_build = (@zeros(nx, ny), @zeros(nx + 1, ny + 1))
    iteration = AcceleratedIteration{eltype(η_build[1])}()
    return FSAIState(ntuple(_ -> face_arrays(), Val(5))..., η_build, iteration)
end

preconditioner_name(::FSAIState) = "FSAI"
rebuild_factor(::FSAIState) = 1.1

# λmax(M A) ≤ 4 is a proven bound in 2D: `FSAIBound.eigenvalue_le_four` in verification/JustRelax/. It covers
# variable viscosity and spacing, the penalty, free-slip, no-slip and prescribed velocities, rock
# fractions, eliminated rows and the vertical part of the free-surface stabilization, for positive
# diagonals and pivots. The horizontal part of the stabilization is not covered.
function build!(state::FSAIState, ctx)
    (; stokes, ϕ, air_phase, dyrel, fields, rheology, phase_ratios, grid, dt, dirichlet) = ctx
    (; g, gW, gS, W, η_build) = state
    (; di) = grid
    ni = size(stokes.P)
    η = (stokes.viscosity.η, stokes.viscosity.ηv)
    momentum_diagonal!(ctx)
    # `W` is free until the next update: it holds the diagonal S D, which a row next to a rank
    # interface reads from the neighboring rank. An infinite diagonal removes a row and the couplings
    # to it from the factor: prescribed velocities, eliminated rows and what lies outside the domain.
    foreach(A -> fill!(A, Inf), W)
    nblocks, nthreads = thread_blocks(ni)
    @parallel (@idx ni) nblocks nthreads fsai_diagonal!(W, fields.D, fields.λmaxV, ϕ, di.center, di.vertex, dirichlet)
    update_halo_synced!(W...)
    @parallel (@idx ni) nblocks nthreads fsai_factor!(
        g, gW, gS, W, η..., dyrel.γ_eff, ϕ, air_phase, di.center, di.vertex, di.velocity,
        phase_ratios.vertex, phase_ratios.center, rheology, dt,
    )
    # a global count of the owned rows, so that every rank throws
    invalid = sum(A -> sum_mpi(x -> isfinite(x) ? 0 : 1, view(A, owned_ranges(A)...)), g)
    iszero(invalid) || error("the FSAI factor of $invalid velocity rows has a pivot that is not positive. A free-surface stabilization or viscosity that is not finite and positive causes this, and so does a cut cell without a connection to the rest of the rock, where the momentum operator is singular; use `preconditioner = Jacobi()`")
    update_halo_synced!(g..., gW..., gS...)
    foreach(copyto!, η_build, η)
    return 4
end

function update!(state::FSAIState, V, dVdτ, m, β, dirichlet)
    (; g, gW, gS, W, R) = state
    ni = size(state.η_build[1])
    @parallel_async (@idx ni .+ 1) fsai_forward!(W, R, g, gW, gS)
    @parallel_async (@idx ni) fsai_update_V!(V, dVdτ, W, g, gW, gS, m, β, dirichlet)
    return nothing
end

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
        phase_vertex, phase_center, rheology, dt
    ) where {T}
    SDx, SDy = SD
    I, J = i + 1, j + 1
    @inbounds begin
        normal = penalty(γ_eff, ϕ, i, j) + T(4) / T(3) * weighted_viscosity(cell_fraction(ϕ), η, phase_center, air_phase, rheology, dt, i, j)

        if I < size(SDx, 1) && J < size(SDx, 2)
            shear = weighted_viscosity(vertex_fraction(ϕ), ηv, phase_vertex, air_phase, rheology, dt, i + 1, j)
            aW = normal * @dy(di_vertex, j) / @dx(di_vertex, i)
            aS = shear * @dx(di_center, i) / @dy(di_velocity[1], j)
            g[1][I, J], gW[1][I, J], gS[1][I, J] = fsai_row(SDx[I, J], aW, aS, SDx[I - 1, J], SDx[I, J - 1])
        end

        if I < size(SDy, 1) && J < size(SDy, 2)
            shear = weighted_viscosity(vertex_fraction(ϕ), ηv, phase_vertex, air_phase, rheology, dt, i, j + 1)
            aW = shear * @dy(di_center, j) / @dx(di_velocity[2], i)
            aS = normal * @dx(di_vertex, i) / @dy(di_vertex, j)
            g[2][I, J], gW[2][I, J], gS[2][I, J] = fsai_row(SDy[I, J], aW, aS, SDy[I - 1, J], SDy[I, J - 1])
        end
    end
    return nothing
end

# W = G R, with the control volume already in `R`. The range includes the outermost entries on the
# high sides, which `Gᵀ` reads; the halos of `R` and of the factor supply them at a rank interface.
@parallel_indices (i, j) function fsai_forward!(W, R, g, gW, gS)
    I, J = i + 1, j + 1
    ntuple(Val(2)) do d
        @inline
        @inbounds if I ≤ size(W[d], 1) && J ≤ size(W[d], 2)
            W[d][I, J] = g[d][I, J] * R[d][I, J] + gW[d][I, J] * R[d][I - 1, J] + gS[d][I, J] * R[d][I, J - 1]
        end
    end
    return nothing
end

# (Gᵀ W)[I, J]
Base.@propagate_inbounds @inline fsai_transpose(W, g, gW, gS, I, J) =
    g[I, J] * W[I, J] + gW[I + 1, J] * W[I + 1, J] + gS[I, J + 1] * W[I, J + 1]

# dVdτ = m dVdτ + Gᵀ W, V += β dVdτ
@parallel_indices (i, j) function fsai_update_V!(V, dVdτ, W, g, gW, gS, m, β, dirichlet)
    I, J = i + 1, j + 1
    ntuple(Val(2)) do d
        @inline
        @inbounds if i ≤ size(dVdτ[d], 1) && j ≤ size(dVdτ[d], 2)
            if isdirichlet(dirichlet[d], I, J)
                apply_dirichlet!(V[d], dirichlet[d], I, J)
                dVdτ[d][i, j] = zero(eltype(dVdτ[d]))
            else
                v = m * dVdτ[d][i, j] + fsai_transpose(W[d], g[d], gW[d], gS[d], I, J)
                dVdτ[d][i, j] = v
                V[d][I, J] += β * v
            end
        end
    end
    return nothing
end
