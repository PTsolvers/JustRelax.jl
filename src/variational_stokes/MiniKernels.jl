# masked versions
for fn in (:center, :next, :left, :right, :back, :front, :top, :bot)
    @eval begin
        Base.@propagate_inbounds @inline ($fn)(
            A::T, ϕ::T, inds::Vararg{Integer, N}
        ) where {T <: AbstractArray, N} = ($fn)(A, inds...) * ($fn)(ϕ, inds...)
    end
end

# finite differences
Base.@propagate_inbounds @inline _d_xa(A::T, ϕ::T, _dx, I::Vararg{Integer, N}) where {N, T} =
    (-center(A, ϕ, I...) + right(A, ϕ, I...)) * _dx

Base.@propagate_inbounds @inline _d_ya(A::T, ϕ::T, _dy, I::Vararg{Integer, N}) where {N, T} =
    (-center(A, ϕ, I...) + front(A, ϕ, I...)) * _dy

Base.@propagate_inbounds @inline _d_za(A::T, ϕ::T, _dz, I::Vararg{Integer, N}) where {N, T} =
    (-center(A, ϕ, I...) + top(A, ϕ, I...)) * _dz

Base.@propagate_inbounds @inline _d_xi(A::T, ϕ::T, _dx, I::Vararg{Integer, 2}) where {T} =
    (-front(A, ϕ, I...) + next(A, ϕ, I...)) * _dx

Base.@propagate_inbounds @inline _d_yi(A::T, ϕ::T, _dy, I::Vararg{Integer, 2}) where {T} =
    (-right(A, ϕ, I...) + next(A, ϕ, I...)) * _dy

# In 3D the forward neighbour of a `_d_xi`/`_d_yi`/`_d_zi` stencil is the diagonal corner
# `next`, and the near point is offset in the other two directions, as in the unmasked 3D
# methods in `src/MiniKernels.jl`.
Base.@propagate_inbounds @inline _d_xi(A::T, ϕ::T, _dx, i::I, j::I, k::I) where {T, I <: Integer} =
    (-center(A, ϕ, i, j + 1, k + 1) + next(A, ϕ, i, j, k)) * _dx

Base.@propagate_inbounds @inline _d_yi(A::T, ϕ::T, _dy, i::I, j::I, k::I) where {T, I <: Integer} =
    (-center(A, ϕ, i + 1, j, k + 1) + next(A, ϕ, i, j, k)) * _dy

Base.@propagate_inbounds @inline _d_zi(A::T, ϕ::T, _dz, i::I, j::I, k::I) where {T, I <: Integer} =
    (-center(A, ϕ, i + 1, j + 1, k) + next(A, ϕ, i, j, k)) * _dz

# Masked counterparts of `_d_xa_wrap` / `_av_xa_wrap` and friends: the forward neighbour along a
# direction that may wrap, with both the field and its volume fraction taken at that neighbour.
# `A` and `ϕ` are the same shape here (both cell-centred), so they wrap together. They agree with
# the unwrapped versions wherever the forward neighbour is in range.
Base.@propagate_inbounds @inline _masked_next_wrap(
    A::T, ϕ::T, ::Val{d}, I::NTuple{N, Integer}
) where {T, N, d} = _next_wrap(A, Val(d), I) * _next_wrap(ϕ, Val(d), I)

Base.@propagate_inbounds @inline _d_xa_wrap(A::T, ϕ::T, _dx, I::Vararg{Integer, N}) where {N, T} =
    (-center(A, ϕ, I...) + _masked_next_wrap(A, ϕ, Val(1), I)) * _dx

Base.@propagate_inbounds @inline _d_ya_wrap(A::T, ϕ::T, _dy, I::Vararg{Integer, N}) where {N, T} =
    (-center(A, ϕ, I...) + _masked_next_wrap(A, ϕ, Val(2), I)) * _dy

Base.@propagate_inbounds @inline _av_xa_wrap(A::T, ϕ::T, I::Vararg{Integer, N}) where {N, T} =
    (center(A, ϕ, I...) + _masked_next_wrap(A, ϕ, Val(1), I)) * 0.5

Base.@propagate_inbounds @inline _av_ya_wrap(A::T, ϕ::T, I::Vararg{Integer, N}) where {N, T} =
    (center(A, ϕ, I...) + _masked_next_wrap(A, ϕ, Val(2), I)) * 0.5

# Body force on a velocity face: the face's liquid fraction `ϕface` times the
# fraction-weighted density of the two cells it joins. Weighting by the face fraction,
# rather than averaging the cell fractions, keeps a column under a flat free surface in
# exact hydrostatic balance whether or not the cut cell's pressure is active.
Base.@propagate_inbounds @inline function _face_body_force(
        ρg::T, ϕ::T, ϕface, d::Val, I::Vararg{Integer, N}
    ) where {T, N}
    w = center(ϕ, I...) + _next_wrap(ϕ, d, I)
    m = center(ρg, ϕ, I...) + _masked_next_wrap(ρg, ϕ, d, I)
    return ifelse(iszero(w), zero(m), ϕface * m / w)
end

# averages 2D
Base.@propagate_inbounds @inline _av(A::T, ϕ::T, i, j) where {T <: T2} =
    0.25 * mymaskedsum(A, ϕ, (i + 1):(i + 2), (j + 1):(j + 2))

Base.@propagate_inbounds @inline _av_a(A::T, ϕ::T, i, j) where {T <: T2} =
    0.25 * mymaskedsum(A, ϕ, (i):(i + 1), (j):(j + 1))

Base.@propagate_inbounds @inline _av_xa(A::T, ϕ::T, I::Vararg{Integer, 2}) where {T <: T2} =
    (center(A, ϕ, I...) + right(A, ϕ, I...)) * 0.5

Base.@propagate_inbounds @inline _av_ya(A::T, ϕ::T, I::Vararg{Integer, 2}) where {T <: T2} =
    (center(A, ϕ, I...) + front(A, ϕ, I...)) * 0.5

Base.@propagate_inbounds @inline _av_xi(A::T, ϕ::T, I::Vararg{Integer, 2}) where {T <: T2} =
    (front(A, ϕ, I...) + next(A, ϕ, I...)) * 0.5

Base.@propagate_inbounds @inline _av_yi(A::T, ϕ::T, I::Vararg{Integer, 2}) where {T <: T2} =
    (right(A, ϕ, I...) + next(A, ϕ, I...)) * 0.5

# averages 3D
Base.@propagate_inbounds @inline _av_xa(A::T, ϕ::T, I::Vararg{Integer, 3}) where {T <: T3} =
    (center(A, ϕ, I...) + right(A, ϕ, I...)) * 0.5

Base.@propagate_inbounds @inline _av_ya(A::T, ϕ::T, I::Vararg{Integer, 3}) where {T <: T3} =
    (center(A, ϕ, I...) + front(A, ϕ, I...)) * 0.5

Base.@propagate_inbounds @inline _av_za(A::T, ϕ::T, I::Vararg{Integer, 3}) where {T <: T3} =
    (center(A, ϕ, I...) + top(A, ϕ, I...)) * 0.5


## Because mymaskedsum(::generator) does not work inside CUDA kernels...
Base.@propagate_inbounds @inline mymaskedsum(A::AbstractArray, ϕ::AbstractArray, ranges::Vararg{T, N}) where {T, N} =
    mymaskedsum(identity, A, ϕ, ranges...)

Base.@propagate_inbounds @inline function mymaskedsum(
        f::F, A::AbstractArray, ϕ::AbstractArray, ranges_i
    ) where {F <: Function}
    s = 0.0
    for i in ranges_i
        s += f(A[i]) * ϕ[i]
    end
    return s
end

Base.@propagate_inbounds @inline function mymaskedsum(
        f::F, A::AbstractArray, ϕ::AbstractArray, ranges_i, ranges_j
    ) where {F <: Function}
    s = 0.0
    for i in ranges_i, j in ranges_j
        s += f(A[i, j]) * ϕ[i, j]
    end
    return s
end

Base.@propagate_inbounds @inline function mymaskedsum(
        f::F, A::AbstractArray, ϕ::AbstractArray, ranges_i, ranges_j, ranges_k
    ) where {F <: Function}
    s = 0.0
    for i in ranges_i, j in ranges_j, k in ranges_k
        s += f(A[i, j, k]) * ϕ[i, j, k]
    end
    return s
end
