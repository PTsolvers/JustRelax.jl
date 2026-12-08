"""
    regularize_strain!(A, ℓ, grid, igg; ϕ = nothing, rtol = 1e-6, maxiter = 100_000)

Overwrite the cell-centered field `A` with its implicit-gradient average `Ā`, the solution of

    Ā - ℓ² ∇⋅(w ∇Ā) = A

with zero flux across the domain boundary, after Peerlings et al. (1996). Applied to the
accumulated plastic strain `stokes.EII_pl` before the Stokes solve, it gives strain
softening an internal length scale: a softened band is about `4ℓ` wide whatever the cell
size, provided `ℓ` spans at least one cell.

The average is meant for a field reloaded from a local source before each call, such as
`particle2centroid!` from the particle plastic strain. Calling it twice on the same field
averages twice and widens the effective length.

The system is solved by a second-order Richardson iteration whose fixed coefficients follow
from bounds on the spectrum of the operator. See the manual sections "Nonlocal
regularization" and "Regularizing strain softening".

# Arguments
- `A`: cell-centered field, `size == grid.ni` (e.g. `stokes.EII_pl`). Overwritten.
- `ℓ`: regularization length, in the units of `grid`. `ℓ = 0` leaves `A` unchanged.
- `grid`: [`Geometry`](@ref); uniform or stretched spacing.
- `igg`: `IGG` of the initialized global grid, used for halo exchange and reductions.

# Keyword Arguments
- `ϕ`: [`RockRatio`](@ref) whose face fractions are the weights `w`, so rock–air faces carry
  no flux and air cells keep their value. `nothing` sets `w = 1`. Default: `nothing`.
- `rtol`: the iteration stops when `maximum(abs, residual) ≤ rtol * maximum(abs, A)`.
  Default: `1e-6`.
- `maxiter`: an error is thrown if `rtol` is not reached within this many iterations.
  Default: `100_000`.
"""
function regularize_strain!(A::AbstractArray, ℓ, grid, igg; kwargs...)
    return regularize_strain!(backend(A), A, ℓ, grid, igg; kwargs...)
end

function regularize_strain!(::CPUBackendTrait, A, ℓ, grid, igg; kwargs...)
    return _regularize_strain!(A, ℓ, grid, igg; kwargs...)
end

function _regularize_strain!(A, ℓ, grid, igg; ϕ = nothing, rtol = 1.0e-6, maxiter = 100_000)
    ℓ ≥ 0 || throw(ArgumentError("regularization length ℓ must be non-negative, got $ℓ"))
    iszero(ℓ) && return nothing
    faces = rock_faces(ϕ)
    check_rock_faces(faces, A)

    update_halo!(A)
    scale = maximum_mpi(abs, A)
    iszero(scale) && return nothing

    # Gershgorin bound on the largest eigenvalue; the smallest is ≥ 1 because w ≥ 0.
    _di = grid._di
    λmax_local = 1 + 4 * ℓ^2 * sum(ntuple(d -> maximum(_di.center[d]) * maximum(_di.vertex[d]), Val(ndims(A))))
    λmax = MPI.Allreduce(λmax_local, MPI.MAX, MPI.COMM_WORLD)
    sqλ = √λmax
    α = 4 / (sqλ + 1)^2
    β = ((sqλ - 1) / (sqλ + 1))^2

    f = copy(A)
    R = similar(A)
    x, xp = A, copy(A)
    ni = size(A)
    tol = rtol * scale
    err = typemax(scale)
    for iter in 1:maxiter
        @parallel (@idx ni) helmholtz_richardson!(xp, R, x, f, faces, ℓ^2, α, β, _di.center, _di.vertex)
        x, xp = xp, x
        update_halo!(x)
        if iter % 10 == 0 || iter == maxiter
            err = maximum_mpi(abs, R)
            if err ≤ tol
                x === A || copyto!(A, x)
                return nothing
            end
        end
    end
    error("regularize_strain!: residual $err > $tol after $maxiter iterations (ℓ = $ℓ)")
end

rock_faces(::Nothing) = nothing
rock_faces(ϕ::JustRelax.RockRatio{T, 2}) where {T} = (ϕ.Vx, ϕ.Vy)
rock_faces(ϕ::JustRelax.RockRatio{T, 3}) where {T} = (ϕ.Vx, ϕ.Vy, ϕ.Vz)

check_rock_faces(::Nothing, A) = nothing
function check_rock_faces(faces, A)
    for d in eachindex(faces)
        expected = size(A) .+ ntuple(k -> Int(k == d), Val(ndims(A)))
        size(faces[d]) == expected ||
            throw(DimensionMismatch("rock fraction on faces normal to dimension $d has size $(size(faces[d])), expected $expected"))
    end
    return nothing
end

# One step `x⁺ = x + α r + β (x - x⁻)` with `r = f - x + ℓ² ∇⋅(w ∇x)`. `xp` holds `x⁻` on
# entry and `x⁺` on exit: each entry is read once before it is written.
@parallel_indices (I...) function helmholtz_richardson!(xp, R, x, f, faces, ℓ2, α, β, _dc, _dv)
    xc = x[I...]
    r = f[I...] - xc + ℓ2 * sum(ntuple(d -> flux_difference(x, faces, _dc[d], _dv[d], I, d), Val(length(I))))
    R[I...] = r
    xp[I...] = xc + α * r + β * (xc - xp[I...])
    return nothing
end

# `∂/∂x_d (w ∂x/∂x_d)` at cell `I`; boundary faces carry no flux.
Base.@propagate_inbounds @inline function flux_difference(x, faces, _dc, _dv, I::NTuple{N, Integer}, d) where {N}
    e = ntuple(k -> Int(k == d), Val(N))
    i = I[d]
    xc = x[I...]
    IR = I .+ e
    IL = I .- e
    qR = i < size(x, d) ? face_weight(faces, d, IR) * (x[IR...] - xc) * JustRelax.getindex_dxi(_dc, i) : zero(xc)
    qL = i > 1 ? face_weight(faces, d, I) * (xc - x[IL...]) * JustRelax.getindex_dxi(_dc, i - 1) : zero(xc)
    return (qR - qL) * JustRelax.getindex_dxi(_dv, i)
end

# The face between cells `I - e_d` and `I` has index `I` in the face array of dimension `d`.
@inline face_weight(::Nothing, d, I) = true
Base.@propagate_inbounds @inline face_weight(faces, d, I) = faces[d][I...]
