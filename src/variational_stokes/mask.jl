"""
    RockRatio(backend, ni)
    RockRatio(backend, ni...)

Allocate a `RockRatio` on `backend` for a staggered grid of `ni` cells, with every volume
fraction initialized to zero.

`backend` is the same backend type passed to the other allocators (`CPUBackend`,
`CUDABackend`, `AMDGPUBackend`), and `ni` is `(nx, ny)` in 2D or `(nx, ny, nz)` in 3D. Fill
the fractions with `update_rock_ratio!`, or with `JustPIC.compute_rock_fraction!` when the
liquid domain is bounded by a marker chain.
"""
function RockRatio(::Type{CPUBackend}, ni::NTuple{N, Integer}) where {N}
    return RockRatio(ni...)
end

function RockRatio(::Type{CPUBackend}, ni::Vararg{Integer, N}) where {N}
    return RockRatio(ni...)
end

"""
    RockRatio(nx, ny)

Create a `RockRatio` object for a 2D grid with dimensions `nx` x `ny` on a staggered grid.

"""
function RockRatio(nx, ny)
    # The four fields below are liquid-volume fractions, not material
    # properties. Their staggered locations are:
    #
    #                  Vy (nx, ny+1)
    #         Vx       center       Vx
    #                  vertex (nx+1, ny+1)
    ni = nx, ny
    center = @zeros(ni...)
    vertex = @zeros(ni .+ 1...)
    Vx = @zeros(nx + 1, ny) # no ghost nodes!
    Vy = @zeros(nx, ny + 1) # no ghost nodes!
    dummy = @zeros(1, 1) # because it cant be a Union{T, Nothing} type on the GPU....
    return JustRelax.RockRatio(center, vertex, Vx, Vy, dummy, dummy, dummy, dummy)
end

"""
    RockRatio(nx, ny, nz)

Create a `RockRatio` object for a 3D grid with dimensions `nx` x `ny` x `nz` on a staggered grid.
"""
function RockRatio(nx, ny, nz)
    ni = nx, ny, nz
    center = @zeros(ni...)
    vertex = @zeros(ni .+ 1...)
    Vx = @zeros(nx + 1, ny, nz) # no ghost nodes!
    Vy = @zeros(nx, ny + 1, nz) # no ghost nodes!
    Vz = @zeros(nx, ny, nz + 1) # no ghost nodes!
    yz = @zeros(nx, ny + 1, nz + 1)
    xz = @zeros(nx + 1, ny, nz + 1)
    xy = @zeros(nx + 1, ny + 1, nz)

    return JustRelax.RockRatio(center, vertex, Vx, Vy, Vz, yz, xz, xy)
end

@inline size_c(x::JustRelax.AbstractMask) = size(x.center)
@inline size_v(x::JustRelax.AbstractMask) = size(x.vertex)
@inline size_vx(x::JustRelax.AbstractMask) = size(x.Vx)
@inline size_vy(x::JustRelax.AbstractMask) = size(x.Vy)
@inline size_vz(x::JustRelax.AbstractMask) = size(x.Vz)
@inline size_yz(x::JustRelax.AbstractMask) = size(x.yz)
@inline size_xz(x::JustRelax.AbstractMask) = size(x.xz)
@inline size_xy(x::JustRelax.AbstractMask) = size(x.xy)

# A rock-ratio entry is active when it carries any liquid volume.  Keep this
# policy in one place: all staggered-grid null-space checks below use it, so a
# positive sub-cell fraction is not silently treated as an inactive DOF by one
# operator and active by another.
@inline variational_active(x) = x > zero(x)

# Bounded approximation of the inverse liquid face mass.  The positive floor
# keeps partially filled velocity rows finite; fully filled rows remain exact.
@inline variational_face_mass(x) = max(x, oftype(x, 0.1))

# Weight of a continuity row. Every additive term of the residual — the divergence,
# the compressibility term and the volumetric sources — carries the rock fraction
# exactly once, matching the momentum rows, where it arrives through
# `d_xa(P, ϕ.center)`, `av_xa(ρgx, ϕ.center)` and the stress divergence. Weighting
# the assembled residual keeps that true term by term, and keeps the Powell-Hestenes
# penalty `Bᵀ γ B` quadratic in the rock fraction rather than cubic.
@inline variational_continuity_residual(RP, center_fraction) = RP * center_fraction

"""
    update_rock_ratio!(ϕ::JustRelax.RockRatio, phase_ratios, air_phase)

Update the rock ratio `ϕ` based on the provided `phase_ratios` and `air_phase`.

# Arguments
- `ϕ::JustRelax.RockRatio`: The rock ratio object to be updated.
- `phase_ratios`: The ratios of different phases present.
- `air_phase`: The phase representing air.
"""
function update_rock_ratio!(ϕ::JustRelax.RockRatio{T, 2}, phase_ratios, air_phase) where {T}
    nvi = size_v(ϕ)
    @parallel (@idx nvi) update_rock_ratio_cv!(
        ϕ, phase_ratios.center, phase_ratios.vertex, air_phase
    )

    dst = ϕ.Vx, ϕ.Vy
    src = phase_ratios.Vx, phase_ratios.Vy

    for (dstᵢ, srcᵢ) in zip(dst, src)
        @parallel (@idx size(dstᵢ)) _update_rock_ratio!(dstᵢ, srcᵢ, air_phase)
    end

    return nothing
end

"""
    update_rock_ratio!(ϕ::JustRelax.RockRatio, phase_ratios, air_phase)

Update the rock ratio `ϕ` for a 3D grid based on the provided `phase_ratios` and `air_phase`.

# Arguments
- `ϕ::JustRelax.RockRatio`: The rock ratio object to be updated.
- `phase_ratios`: The ratios of different phases present.
- `air_phase`: The phase representing air.
"""
function update_rock_ratio!(ϕ::JustRelax.RockRatio{T, 3}, phase_ratios, air_phase) where {T}
    nvi = size_v(ϕ)
    @parallel (@idx nvi) update_rock_ratio_cv!(
        ϕ, phase_ratios.center, phase_ratios.vertex, air_phase
    )

    dst = ϕ.Vx, ϕ.Vy, ϕ.Vz, ϕ.xy, ϕ.yz, ϕ.xz
    src = phase_ratios.Vx,
        phase_ratios.Vy, phase_ratios.Vz, phase_ratios.xy, phase_ratios.yz,
        phase_ratios.xz

    for (dstᵢ, srcᵢ) in zip(dst, src)
        @parallel (@idx size(dstᵢ)) _update_rock_ratio!(dstᵢ, srcᵢ, air_phase)
    end

    return nothing
end

"""
    compute_rock_ratio(phase_ratio, air_phase, inds...)

Compute the rock ratio at the given indices based on the `phase_ratio` and `air_phase`.
"""
@inline function compute_rock_ratio(
        phase_ratio::CellArray, air_phase, I::Vararg{Integer, N}
    ) where {N}
    1 ≤ air_phase ≤ numphases(phase_ratio) || return 1.0e0
    x = 1 - @index phase_ratio[air_phase, I...]
    x *= x > 1.0e-5
    return x
end

"""
    compute_air_ratio(phase_ratio, air_phase, inds...)

Compute the air ratio at the given indices based on the `phase_ratio` and `air_phase`.
"""
@inline function compute_air_ratio(
        phase_ratio::CellArray, air_phase, I::Vararg{Integer, N}
    ) where {N}
    1 ≤ air_phase ≤ numphases(phase_ratio) || return 1.0e0
    return @index phase_ratio[air_phase, I...]
end

"""
    update_rock_ratio_cv!(ϕ, ratio_center, ratio_vertex, air_phase)

Update the rock ratio for both center and vertex values based on the provided `ratio_center`, `ratio_vertex`, and `air_phase`.
"""
@parallel_indices (I...) function update_rock_ratio_cv!(
        ϕ, ratio_center, ratio_vertex, air_phase
    )
    if all(I .≤ size(ratio_center))
        ϕ.center[I...] = compute_rock_ratio(ratio_center, air_phase, I...)
    end
    ϕ.vertex[I...] = compute_rock_ratio(ratio_vertex, air_phase, I...)
    return nothing
end

"""
    _update_rock_ratio!(ϕ, ratio, air_phase)

Inner kernel of `update_rock_ratio` that clamps the computed rock ratio to the range [0, 1] for the given `ratio` and `air_phase`.
"""
@parallel_indices (I...) function _update_rock_ratio!(ϕ, ratio, air_phase)
    # ϕ[I...] = Float64(Float16(compute_rock_ratio(ratio, air_phase, I...)))
    ϕ[I...] = clamp(compute_rock_ratio(ratio, air_phase, I...), 0, 1)
    return nothing
end

"""
    isvalid_c(ϕ::JustRelax.RockRatio, inds...)

Check whether the 2D pressure degree of freedom is connected to liquid.

The cell-centred pressure row is retained when `ϕ.center[i,j]` carries liquid
and *all four* adjacent velocity faces are active:

                 Vy[i, j+1]
                       o
                       |
        Vx[i, j]  o--- p[i,j] ---o  Vx[i+1, j]
                       |
                       o
                 Vy[i, j]

This is the local null-space elimination of the matrix-free reduced system.
`∇V` is built from these four faces, and the pressure of the cell acts back on
them through the weighted gradient, so a row that keeps an inactive face is a
row whose divergence no free velocity can relieve: the Powell-Hestenes penalty
then drives its pressure without bound.

# Arguments
- `ϕ::JustRelax.RockRatio`: The `RockRatio` object to check against.
- `inds`: Cartesian indices to check.
"""
Base.@propagate_inbounds @inline function isvalid_c(ϕ::JustRelax.RockRatio, i, j)
    isvalid(ϕ.center, i, j) || return false
    vx = isvalid(ϕ.Vx, i, j) & isvalid(ϕ.Vx, i + 1, j)
    vy = isvalid(ϕ.Vy, i, j) & isvalid(ϕ.Vy, i, j + 1)
    return vx & vy
end

@parallel_indices (i, j) function update_valid_c_mask!(mask::AbstractArray{T, 2}, ϕ::JustRelax.RockRatio) where {T}
    mask[i, j] = isvalid_c(ϕ, i, j)
    return nothing
end

"""
    isvalid_c(ϕ::JustRelax.RockRatio, inds...)

Check whether the 3D pressure degree of freedom is connected to liquid. As in
2D, the row is retained when the centre carries liquid and all six adjacent
velocity faces are active.
"""
Base.@propagate_inbounds @inline function isvalid_c(ϕ::JustRelax.RockRatio, i, j, k)
    isvalid(ϕ.center, i, j, k) || return false
    vx = isvalid(ϕ.Vx, i, j, k) & isvalid(ϕ.Vx, i + 1, j, k)
    vy = isvalid(ϕ.Vy, i, j, k) & isvalid(ϕ.Vy, i, j + 1, k)
    vz = isvalid(ϕ.Vz, i, j, k) & isvalid(ϕ.Vz, i, j, k + 1)
    return vx & vy & vz
end

"""
    isvalid_v(ϕ::JustRelax.RockRatio, inds...)

Check if  `ϕ.vertex[inds...]` is a not a nullspace 2D.

# Arguments
- `ϕ::JustRelax.RockRatio`: The `RockRatio` object to check against.
- `inds`: Cartesian indices to check.
"""
Base.@propagate_inbounds @inline function isvalid_v(ϕ::JustRelax.RockRatio, i, j)
    nx, ny = size(ϕ.Vx)
    j_bot = max(j - 1, 1)
    j0 = min(j, ny)
    vx = isvalid(ϕ.Vx, i, j0) * isvalid(ϕ.Vx, i, j_bot)

    nx, ny = size(ϕ.Vy)
    i_left = max(i - 1, 1)
    i0 = min(i, nx)
    vy = isvalid(ϕ.Vy, i0, j) * isvalid(ϕ.Vy, i_left, j)
    v = vx * vy
    return v * isvalid(ϕ.vertex, i, j)
end

"""
    isvalid_vx(ϕ::JustRelax.RockRatio, inds...)

Check whether the x-velocity degree of freedom at `inds` is not a nullspace.

The face is retained when its own control volume carries liquid, `ϕ.Vx > 0`. A
`Vx`/`Vy` control volume straddles two cell halves, so it runs dry before the
cells it separates do; the face is then a rigid lid on the cut cell behind it.
That is what pairs with [`isvalid_c`](@ref): a face with no liquid contributes
to the divergence of both cells it separates without being able to relieve it,
so the two rules have to draw the boundary in the same place.

# Arguments
- `ϕ::JustRelax.RockRatio`: The `RockRatio` object to check against.
- `inds`: Cartesian indices to check.
"""
Base.@propagate_inbounds @inline function isvalid_vx(ϕ::JustRelax.RockRatio, i, j)
    return isvalid(ϕ.Vx, i, j)
end

Base.@propagate_inbounds @inline function isvalid_vx(ϕ::JustRelax.RockRatio, i, j, k)
    return isvalid(ϕ.Vx, i, j, k)
end

"""
    isvalid_vy(ϕ::JustRelax.RockRatio, inds...)

Check whether the y-velocity degree of freedom at `inds` is not a nullspace.
Retained when `ϕ.Vy > 0`; see [`isvalid_vx`](@ref).

# Arguments
- `ϕ::JustRelax.RockRatio`: The `RockRatio` object to check against.
- `inds`: Cartesian indices to check.
"""
Base.@propagate_inbounds @inline function isvalid_vy(ϕ::JustRelax.RockRatio, i, j)
    return isvalid(ϕ.Vy, i, j)
end

Base.@propagate_inbounds @inline function isvalid_vy(ϕ::JustRelax.RockRatio, i, j, k)
    return isvalid(ϕ.Vy, i, j, k)
end

@parallel_indices (i, j) function update_valid_v_masks!(maskVx, maskVy, ϕ::JustRelax.RockRatio)
    if i ≤ size(maskVx, 1) && j ≤ size(maskVx, 2)
        maskVx[i, j] = isvalid_vx(ϕ, i + 1, j)
    end
    if i ≤ size(maskVy, 1) && j ≤ size(maskVy, 2)
        maskVy[i, j] = isvalid_vy(ϕ, i, j + 1)
    end
    return nothing
end

@parallel_indices (i, j) function project_reduced_state!(P, P0, ΔPψ, λ, Vx, Vy, ϕ::JustRelax.RockRatio, maskVx, maskVy)
    if i ≤ size(P, 1) && j ≤ size(P, 2) && !isvalid_c(ϕ, i, j)
        P[i, j] = zero(eltype(P))
        P0[i, j] = zero(eltype(P0))
        ΔPψ[i, j] = zero(eltype(ΔPψ))
        λ[i, j] = zero(eltype(λ))
    end
    # The velocity masks are shaped like the momentum residual and already hold
    # `isvalid_vx(ϕ, i + 1, j)` / `isvalid_vy(ϕ, i, j + 1)`, so they give both the row bound and
    # the validity. Deriving the bound from `size(Vx)` instead would miss the seam row of a
    # periodic direction, which is an unknown and so has to be projected like any other.
    if i ≤ size(maskVx, 1) && j ≤ size(maskVx, 2) && !maskVx[i, j]
        Vx[i + 1, j + 1] = zero(eltype(Vx))
    end
    if i ≤ size(maskVy, 1) && j ≤ size(maskVy, 2) && !maskVy[i, j]
        Vy[i + 1, j + 1] = zero(eltype(Vy))
    end
    return nothing
end

"""
    extend_velocity_into_air!(stokes, ϕ::JustRelax.RockRatio, flow_bcs)

Fill every inactive velocity unknown that borders an active face of the same component
with the mean of those active neighbours, then reapply `flow_bcs` and the halo exchange.
Neighbours wrap across periodic seams. With `DisplacementBoundaryConditions` the
displacement gets the same extension, because the next solve rebuilds the velocity from it.

Inactive faces take no part in the reduced operator, so the extension leaves the
converged solution unchanged. It gives a face that the marker chain activates in the
next time step the value of its neighbours as initial guess instead of zero. Faces with
no active neighbour are left unchanged, and without any inactive face the call does
nothing. Particle and marker-chain advection after the solve see the extended values in
the first air layer.
"""
function extend_velocity_into_air!(stokes, ϕ::JustRelax.RockRatio, flow_bcs)
    V = @velocity(stokes)
    ϕV = ntuple(d -> (ϕ.Vx, ϕ.Vy, ϕ.Vz)[d], Val(length(V)))
    has_inactive_face(ϕV) || return nothing
    periodic = periodic_dims(stokes)
    extend_into_air!(V, ϕV, periodic, flow_bcs)
    extend_displacement_into_air!(stokes, ϕV, periodic, flow_bcs)
    return nothing
end

# Global, so that every rank takes the same branch: the halo exchange is collective.
function has_inactive_face(ϕV)
    n = sum(A -> count(!variational_active, A), ϕV)
    return MPI.Allreduce(n, MPI.SUM, MPI.COMM_WORLD) > 0
end

extend_displacement_into_air!(stokes, ϕV, periodic, ::VelocityBoundaryConditions) = nothing
function extend_displacement_into_air!(stokes, ϕV, periodic, flow_bcs::DisplacementBoundaryConditions)
    return extend_into_air!(@displacement(stokes), ϕV, periodic, flow_bcs)
end

function extend_into_air!(V, ϕV, periodic, flow_bcs)
    for (d, Vd) in enumerate(V)
        @parallel (@idx size(ϕV[d])) _extend_velocity_into_air!(Vd, ϕV[d], d, periodic)
    end
    flow_bcs!(flow_bcs, V...)
    update_halo!(V...)
    return nothing
end

# Map index `K` along an axis of length `n` whose unknowns are `lo:n` back into that range when
# the axis is periodic. The face-normal axis of a periodic direction has `lo = 2`: face 1 is the
# copy of seam face `n`.
@inline function wrap_index(K, n, lo, periodic)
    periodic || return K
    p = n - lo + 1
    return K < lo ? K + p : (K > n ? K - p : K)
end

# Reads only active faces and writes only inactive ones, so the threads do not race.
@parallel_indices (I...) function _extend_velocity_into_air!(V, ϕV, d, periodic)
    N = Val(length(I))
    n = size(ϕV)
    # V carries a ghost layer along every axis except its own: ϕV[I...] sits at V[I .+ offset...]
    offset = ntuple(k -> Int(k != d), N)
    lo = ntuple(k -> 1 + (k == d && periodic[k]), N)
    # Boundary faces along `d` are excluded, except the periodic seam face `n[d]`, an unknown
    if 1 < I[d] ≤ n[d] - !periodic[d] && !isvalid(ϕV, I...)
        s = zero(eltype(V))
        m = 0
        for k in 1:length(I), o in (-1, 1)
            K = ntuple(j -> wrap_index(I[j] + (j == k) * o, n[j], lo[j], periodic[j]), N)
            if all(1 .≤ K .≤ n) && isvalid(ϕV, K...)
                s += V[(K .+ offset)...]
                m += 1
            end
        end
        if m > 0
            V[(I .+ offset)...] = s / m
        end
    end
    return nothing
end

"""
    isvalid_vz(ϕ::JustRelax.RockRatio, inds...)

Check whether the z-velocity degree of freedom at `inds` is not a nullspace.
Retained when `ϕ.Vz > 0`; see [`isvalid_vx`](@ref).

# Arguments
- `ϕ::JustRelax.RockRatio`: The `RockRatio` object to check against.
- `inds`: Cartesian indices to check.
"""
Base.@propagate_inbounds @inline function isvalid_vz(ϕ::JustRelax.RockRatio, i, j, k)
    return isvalid(ϕ.Vz, i, j, k)
end

"""
    isvalid_velocity(ϕ::JustRelax.RockRatio, inds...)

Check if the velocity components at the given indices are not nullspaces in 2D.
"""
Base.@propagate_inbounds @inline function isvalid_velocity(ϕ::JustRelax.RockRatio, i, j)
    return isvalid(ϕ.Vx, i, j) * isvalid(ϕ.Vy, i, j)
end

"""
    isvalid_velocity(ϕ::JustRelax.RockRatio, inds...)

Check if the velocity components at the given indices are not nullspaces in 3D.
"""
Base.@propagate_inbounds @inline function isvalid_velocity(ϕ::JustRelax.RockRatio, i, j, k)
    return isvalid(ϕ.Vx, i, j, k) * isvalid(ϕ.Vy, i, j, k) * isvalid(ϕ.Vz, i, j, k)
end

"""
    isvalid_v(ϕ::JustRelax.RockRatio, inds...)

Check if `ϕ.vertex[inds...]` is a not a nullspace in 3D.
"""
Base.@propagate_inbounds @inline function isvalid_v(ϕ::JustRelax.RockRatio, i, j, k)
    # yz
    nx, ny, nz = size(ϕ.yz)
    i_left = max(i - 1, 1)
    i_right = min(i, nx)
    yz = isvalid(ϕ.yz, i_left, j, k) * isvalid(ϕ.yz, i_right, j, k)

    # xz
    nx, ny, nz = size(ϕ.xz)
    j_front = max(j - 1, 1)
    j_back = min(j, ny)
    xz = isvalid(ϕ.xz, i, j_front, k) * isvalid(ϕ.xz, i, j_back, k)

    # xy
    nx, ny, nz = size(ϕ.xy)
    k_top = max(k - 1, 1)
    k_bot = min(k, nz)
    xy = isvalid(ϕ.xy, i, j, k_top) * isvalid(ϕ.xy, i, j, k_bot)

    # V
    v = yz * xz * xy

    return v * isvalid(ϕ.vertex, i, j, k)
end

"""
    isvalid_xz(ϕ, inds...)

Check if the xz shear component at the given indices is not a nullspace.
"""
Base.@propagate_inbounds @inline function isvalid_xz(ϕ::JustRelax.RockRatio, i, j, k)

    # check vertices
    v = isvalid(ϕ.vertex, i, j, k) * isvalid(ϕ.vertex, i, j + 1, k)

    # check vz
    nx, ny, nz = size(ϕ.Vz)
    i_left = max(i - 1, 1)
    i_right = min(i, nx)
    vz = isvalid(ϕ.Vz, i_left, j, k) * isvalid(ϕ.Vz, i_right, j, k)

    # check vx
    nx, ny, nz = size(ϕ.Vx)
    k_top = max(k - 1, 1)
    k_bot = min(k, nz)
    vx = isvalid(ϕ.Vx, i, j, k_top) * isvalid(ϕ.Vx, i, j, k_bot)

    return v * vx * vz * isvalid(ϕ.vertex, i, j, k)
end

"""
    isvalid_xy(ϕ, inds...)

Check if the xy shear component at the given indices is not a nullspace.
"""
Base.@propagate_inbounds @inline function isvalid_xy(ϕ::JustRelax.RockRatio, i, j, k)

    # check vertices
    v = isvalid(ϕ.vertex, i, j, k) * isvalid(ϕ.vertex, i, j, k + 1)

    # check vx
    nx, ny, nz = size(ϕ.Vx)
    j_front = max(j - 1, 1)
    j_back = min(j, ny)
    vx = isvalid(ϕ.Vx, i, j_front, k) * isvalid(ϕ.Vx, i, j_back, k)

    # check vy
    nx, ny, nz = size(ϕ.Vy)
    i_left = max(i - 1, 1)
    i_right = min(i, nx)
    vy = isvalid(ϕ.Vy, i_left, j, k) * isvalid(ϕ.Vy, i_right, j, k)

    return v * vx * vy * isvalid(ϕ.vertex, i, j, k)
end

"""
    isvalid_yz(ϕ, inds...)

Check if the yz shear component at the given indices is not a nullspace.
"""
Base.@propagate_inbounds @inline function isvalid_yz(ϕ::JustRelax.RockRatio, i, j, k)

    # check vertices
    v = isvalid(ϕ.vertex, i, j, k) * isvalid(ϕ.vertex, i + 1, j, k)

    # check vz
    nx, ny, nz = size(ϕ.Vz)
    j_front = max(j - 1, 1)
    j_back = min(j, ny)
    vz = isvalid(ϕ.Vz, i, j_front, k) * isvalid(ϕ.Vz, i, j_back, k)

    # check vy
    nx, ny, nz = size(ϕ.Vy)
    k_top = max(k - 1, 1)
    k_bot = min(k, nz)
    vy = isvalid(ϕ.Vy, i, j, k_top) * isvalid(ϕ.Vy, i, j, k_bot)

    return v * vy * vz * isvalid(ϕ.vertex, i, j, k)
end

Base.@propagate_inbounds @inline isvalid(ϕ, I::Vararg{Integer, N}) where {N} =
    variational_active(ϕ[I...])

######

# """
#     isvalid_c(ϕ::JustRelax.RockRatio, inds...)

# Check if  `ϕ.center[inds...]` is a not a nullspace.

# # Arguments
# - `ϕ::JustRelax.RockRatio`: The `RockRatio` object to check against.
# - `inds`: Cartesian indices to check.
# """
# Base.@propagate_inbounds @inline function isvalid_c(ϕ::JustRelax.RockRatio, i, j)
#     return isvalid(ϕ.center, i, j)
# end

# """
#     isvalid_v(ϕ::JustRelax.RockRatio, inds...)

# Check if  `ϕ.vertex[inds...]` is a not a nullspace.

# # Arguments
# - `ϕ::JustRelax.RockRatio`: The `RockRatio` object to check against.
# - `inds`: Cartesian indices to check.
# """
# Base.@propagate_inbounds @inline function isvalid_v(ϕ::JustRelax.RockRatio, i, j)
#     return isvalid(ϕ.vertex, i, j)
# end

# """
#     isvalid_vx(ϕ::JustRelax.RockRatio, inds...)

# Check if  `ϕ.Vx[inds...]` is a not a nullspace.

# # Arguments
# - `ϕ::JustRelax.RockRatio`: The `RockRatio` object to check against.
# - `inds`: Cartesian indices to check.
# """
# Base.@propagate_inbounds @inline function isvalid_vx(ϕ::JustRelax.RockRatio, i, j)
#     c = isvalid(ϕ.center, i, j) || isvalid(ϕ.center, i - 1, j)
#     v = isvalid(ϕ.vertex, i, j) || isvalid(ϕ.vertex, i, j + 1)
#     cv = c || v
#     return cv || isvalid(ϕ.Vx, i, j)
# end

# """
#     isvalid_vy(ϕ::JustRelax.RockRatio, inds...)

# Check if  `ϕ.Vy[inds...]` is a not a nullspace.

# # Arguments
# - `ϕ::JustRelax.RockRatio`: The `RockRatio` object to check against.
# - `inds`: Cartesian indices to check.
# """
# Base.@propagate_inbounds @inline function isvalid_vy(ϕ::JustRelax.RockRatio, i, j)
#     c = isvalid(ϕ.center, i, j) || isvalid(ϕ.center, i, j - 1)
#     v = isvalid(ϕ.vertex, i, j) || isvalid(ϕ.vertex, i + 1, j)
#     cv = c || v
#     return cv || isvalid(ϕ.Vy, i, j)
# end
