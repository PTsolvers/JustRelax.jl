# FSAI of the 3D momentum operator. A row of `G` holds a velocity node and its west, south and bottom
# neighbors of the same component; fsai.jl describes the scaling by the control volumes and the
# periodic wrap, which carry over unchanged.

# λmax(M A) ≤ 6 is a proven bound in 3D: `FSAIBound3D.eigenvalue_le_six` in verification/JustRelax/, on
# wrapped and bounded grids. It covers the same cases as the 2D bound: variable viscosity and spacing,
# the penalty, free-slip and no-slip walls, rock fractions, eliminated rows and the vertical part of the
# free-surface stabilization, for positive diagonals and pivots. The horizontal part is not covered.
fsai_bound(::FSAIState{3}) = 6

function build_factor!(state::FSAIState{3}, ctx)
    (; stokes, ϕ, air_phase, dyrel, fields, rheology, phase_ratios, grid, dt, dirichlet) = ctx
    (; g, gW, gS, gB, R) = state
    (; di) = grid
    ni = size(stokes.P)
    nblocks, nthreads = thread_blocks(ni)
    @parallel (@idx ni) nblocks nthreads fsai_diagonal3D!(R, fields.D, fields.λmaxV, ϕ, di.center, di.vertex, values(dirichlet))
    update_halo_synced!(R...)
    @parallel (@idx ni) nblocks nthreads fsai_factor3D!(
        g, gW, gS, gB, R, stokes.viscosity.η, dyrel.γ_eff, ϕ, air_phase, di.center, di.vertex, di.velocity,
        phase_ratios.center, phase_ratios.yz, phase_ratios.xz, phase_ratios.xy, rheology, dt, periodic_rows(fields.D, ni),
    )
    return nothing
end

# Two passes with `G S R` stored in between: on CPU, evaluating it on the fly at the four rows that
# `Gᵀ` reads, as the 2D pass does at three, is slower than storing it.
function update!(state::FSAIState{3}, V, dVdτ, m, β, dirichlet)
    (; g, gW, gS, gB, W, R) = state
    ni = size(state.η_build[1])
    periodic = periodic_rows(dVdτ, ni)
    @parallel_async (@idx ni .+ 1) fsai_forward3D!(W, R, g, gW, gS, gB, ni, periodic)
    @parallel_async (@idx ni) fsai_update_V3D!(V, dVdτ, W, g, gW, gS, gB, m, β, dirichlet, ni, periodic)
    return nothing
end

# Control volume of momentum row (i, j, k) of component `d`
Base.@propagate_inbounds @inline control_volume3D(d, dc, dv, i, j, k) =
    (d == 1 ? @dx(dc, i) : @dx(dv, i)) * (d == 2 ? @dy(dc, j) : @dy(dv, j)) * (d == 3 ? @dz(dc, k) : @dz(dv, k))

@inline active_row(::Nothing, d, i, j, k) = true
Base.@propagate_inbounds @inline active_row(ϕ::JustRelax.RockRatio, d, i, j, k) = valid_momentum3(ϕ, d, i, j, k)
Base.@propagate_inbounds @inline has_coefficients(D, λmaxV, i, j, k) = !(isone(D[i, j, k]) && isone(λmaxV[i, j, k]))

# S D, infinite in rows without an unknown
@parallel_indices (i, j, k) function fsai_diagonal3D!(SD, D, λmaxV, ϕ, di_center, di_vertex, dirichlet)
    I, J, K = i + 1, j + 1, k + 1
    ntuple(Val(3)) do d
        @inline
        @inbounds if i ≤ size(D[d], 1) && j ≤ size(D[d], 2) && k ≤ size(D[d], 3) &&
                active_row(ϕ, d, i, j, k) && has_coefficients(D[d], λmaxV[d], i, j, k) && !isdirichlet(dirichlet[d], I, J, K)
            SD[d][I, J, K] = control_volume3D(d, di_center, di_vertex, i, j, k) * D[d][i, j, k]
        end
    end
    return nothing
end

# Row of G for the pattern west, south, bottom (`FSAIBound3D.pivotP_three`). As in 2D, the pivot is at
# least `d - aW - aS - aB ≥ 0`, and zero exactly where the operator is singular (`pivot_eq_zero_iff`).
@inline function fsai_row(d, aW, aS, aB, dW, dS, dB)
    fW, fS, fB = aW / dW, aS / dS, aB / dB
    pivot = d - aW * fW - aS * fS - aB * fB
    # written so that an infinite `d` passes and NaN does not
    g = pivot ≥ 10 * eps(typeof(d)) * d ? inv(sqrt(pivot)) : oftype(d, NaN)
    return g, fW * g, fS * g, fB * g
end

# The couplings are those of `_Gershgorin_Stokes3D_SchurComplement!` times the control volume
@parallel_indices (i, j, k) function fsai_factor3D!(
        g, gW, gS, gB, SD, η, γ_eff, ϕ, air_phase, di_center, di_vertex, di_velocity,
        phase_center, phase_yz, phase_xz, phase_xy, rheology, dt, periodic
    )
    SDx, SDy, SDz = SD
    ni = size(η)
    I, J, K = i + 1, j + 1, k + 1
    IW, JS, KB = prev_row(I, ni[1], periodic[1]), prev_row(J, ni[2], periodic[2]), prev_row(K, ni[3], periodic[3])
    @inbounds begin
        normal = _weighted_penalty(γ_eff, ϕ, i, j, k) + 4 / 3 * _weighted_ηve_center(ϕ, η, phase_center, air_phase, rheology, dt, i, j, k)

        # a periodic axis carries the seam row of its own component
        if I < size(SDx, 1) + periodic[1] && J < size(SDx, 2) && K < size(SDx, 3)
            ηS = _weighted_ηve_xy(ϕ, η, phase_xy, air_phase, rheology, dt, ni, periodic, i + 1, j, k)
            ηB = _weighted_ηve_xz(ϕ, η, phase_xz, air_phase, rheology, dt, ni, periodic, i + 1, j, k)
            aW = normal * @dy(di_vertex, j) * @dz(di_vertex, k) / @dx(di_vertex, i)
            aS = ηS * @dx(di_center, i) * @dz(di_vertex, k) / @dy(di_velocity[1], j)
            aB = ηB * @dx(di_center, i) * @dy(di_vertex, j) / @dz(di_velocity[1], k)
            g[1][I, J, K], gW[1][I, J, K], gS[1][I, J, K], gB[1][I, J, K] =
                fsai_row(SDx[I, J, K], aW, aS, aB, SDx[IW, J, K], SDx[I, JS, K], SDx[I, J, KB])
        end

        if I < size(SDy, 1) && J < size(SDy, 2) + periodic[2] && K < size(SDy, 3)
            ηW = _weighted_ηve_xy(ϕ, η, phase_xy, air_phase, rheology, dt, ni, periodic, i, j + 1, k)
            ηB = _weighted_ηve_yz(ϕ, η, phase_yz, air_phase, rheology, dt, ni, periodic, i, j + 1, k)
            aW = ηW * @dy(di_center, j) * @dz(di_vertex, k) / @dx(di_velocity[2], i)
            aS = normal * @dx(di_vertex, i) * @dz(di_vertex, k) / @dy(di_vertex, j)
            aB = ηB * @dx(di_vertex, i) * @dy(di_center, j) / @dz(di_velocity[2], k)
            g[2][I, J, K], gW[2][I, J, K], gS[2][I, J, K], gB[2][I, J, K] =
                fsai_row(SDy[I, J, K], aW, aS, aB, SDy[IW, J, K], SDy[I, JS, K], SDy[I, J, KB])
        end

        if I < size(SDz, 1) && J < size(SDz, 2) && K < size(SDz, 3) + periodic[3]
            ηW = _weighted_ηve_xz(ϕ, η, phase_xz, air_phase, rheology, dt, ni, periodic, i, j, k + 1)
            ηS = _weighted_ηve_yz(ϕ, η, phase_yz, air_phase, rheology, dt, ni, periodic, i, j, k + 1)
            aW = ηW * @dy(di_vertex, j) * @dz(di_center, k) / @dx(di_velocity[3], i)
            aS = ηS * @dx(di_vertex, i) * @dz(di_center, k) / @dy(di_velocity[3], j)
            aB = normal * @dx(di_vertex, i) * @dy(di_vertex, j) / @dz(di_vertex, k)
            g[3][I, J, K], gW[3][I, J, K], gS[3][I, J, K], gB[3][I, J, K] =
                fsai_row(SDz[I, J, K], aW, aS, aB, SDz[IW, J, K], SDz[I, JS, K], SDz[I, J, KB])
        end
    end
    return nothing
end

# W = G R, over the same range as in 2D
@parallel_indices (i, j, k) function fsai_forward3D!(W, R, g, gW, gS, gB, ni, periodic)
    I, J, K = i + 1, j + 1, k + 1
    IW, JS, KB = prev_row(I, ni[1], periodic[1]), prev_row(J, ni[2], periodic[2]), prev_row(K, ni[3], periodic[3])
    ntuple(Val(3)) do d
        @inline
        @inbounds if I ≤ size(W[d], 1) && J ≤ size(W[d], 2) && K ≤ size(W[d], 3)
            W[d][I, J, K] = g[d][I, J, K] * R[d][I, J, K] + gW[d][I, J, K] * R[d][IW, J, K] +
                gS[d][I, J, K] * R[d][I, JS, K] + gB[d][I, J, K] * R[d][I, J, KB]
        end
    end
    return nothing
end

# dVdτ = m dVdτ + Gᵀ W, V += β dVdτ
@parallel_indices (i, j, k) function fsai_update_V3D!(V, dVdτ, W, g, gW, gS, gB, m, β, dirichlet, ni, periodic)
    I, J, K = i + 1, j + 1, k + 1
    IE, JN, KF = next_row(I, ni[1], periodic[1]), next_row(J, ni[2], periodic[2]), next_row(K, ni[3], periodic[3])
    ntuple(Val(3)) do d
        @inline
        @inbounds if i ≤ size(dVdτ[d], 1) && j ≤ size(dVdτ[d], 2) && k ≤ size(dVdτ[d], 3)
            if isdirichlet(dirichlet[d], I, J, K)
                apply_dirichlet!(V[d], dirichlet[d], I, J, K)
                dVdτ[d][i, j, k] = zero(eltype(dVdτ[d]))
            else
                Wd = W[d]
                v = m * dVdτ[d][i, j, k] + g[d][I, J, K] * Wd[I, J, K] + gW[d][IE, J, K] * Wd[IE, J, K] +
                    gS[d][I, JN, K] * Wd[I, JN, K] + gB[d][I, J, KF] * Wd[I, J, KF]
                dVdτ[d][i, j, k] = v
                V[d][I, J, K] += β * v
            end
        end
    end
    return nothing
end

# Momentum residual times the control volume in `R`, and if `raw` the residual itself in `Rx`, `Ry`, `Rz`
@parallel_indices (i, j, k) function compute_volume_residual_V!(
        R, raw, Rx::AbstractArray{T, 3}, Ry, Rz, Vx, Vy, Vz, P, θc, τxx, τyy, τzz, τyz, τxz, τxy, ρgx, ρgy, ρgz,
        ϕ, _di_center, _di_vertex, di_center, di_vertex, dt, dirichlet
    ) where {T}
    # `dirichlet` is always empty in 3D; see `check_velocity_dirichlet`
    Rs, V, τ, ρg = (Rx, Ry, Rz), (Vx, Vy, Vz), (τxx, τyy, τzz, τyz, τxz, τxy), (ρgx, ρgy, ρgz)
    periodic = (size(Rx, 1) == size(ρgz, 1), size(Ry, 2) == size(ρgz, 2), false)
    Base.Cartesian.@nexprs 3 d -> begin
        if i ≤ size(Rs[d], 1) && j ≤ size(Rs[d], 2) && k ≤ size(Rs[d], 3)
            r = volume_momentum3D(ϕ, Val(d), V, P, θc, τ, ρg, _di_center, _di_vertex, dt, periodic, i, j, k)
            raw && (Rs[d][i, j, k] = r)
            R[d][i, j, k] = control_volume3D(d, di_center, di_vertex, i, j, k) * r
        end
    end
    return nothing
end

Base.@propagate_inbounds @inline volume_momentum3D(::Nothing, d::Val, args...) = momentum_residual3D(d, args...)
Base.@propagate_inbounds @inline function volume_momentum3D(ϕ::JustRelax.RockRatio, ::Val{d}, V, P, θ, τ, ρg, dc, dv, dt, periodic, i, j, k) where {d}
    return valid_momentum3(ϕ, d, i, j, k) ? variational_momentum3D(d, V, P, θ, τ, ρg, ϕ, dc, dv, dt, i, j, k) : zero(eltype(V[d]))
end
