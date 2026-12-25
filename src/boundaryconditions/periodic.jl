# Periodic conditions, one direction per kernel launch. A pass over direction `d` reads only planes
# inside the domain along `d` and writes the boundary planes of `d` in full, the ghost entries of
# the other directions included. Launched in the order x, y[, z] on one stream, each pass sees the
# planes the previous ones wrote, so the corner and edge ghosts of a doubly or triply periodic grid
# take the wrapped values. Applying all directions in one pass races on those entries.
function periodic_boundaries!(T::AbstractArray{<:Any, N}, bc) where {N}
    n = bc_index(T)
    ntuple(d -> (@parallel_async (@idx n) periodic_boundary!(T, bc, Val(d))), Val(N))
    @synchronize
    return nothing
end

# Velocities or displacements; the caller synchronizes
function periodic_boundaries!(V::NTuple{N, AbstractArray}, bc) where {N}
    n = bc_index(V)
    ntuple(d -> (@parallel_async (@idx n) periodic_boundary!(V..., bc, Val(d))), Val(N))
    return nothing
end

## 2D

@parallel_indices (i) function periodic_boundary!(T::AbstractArray{<:Any, 2}, bc, ::Val{1})
    @inbounds if i ≤ size(T, 2)
        bc.left && (T[1, i] = T[end - 1, i])
        bc.right && (T[end, i] = T[2, i])
    end
    return nothing
end

@parallel_indices (i) function periodic_boundary!(T::AbstractArray{<:Any, 2}, bc, ::Val{2})
    @inbounds if i ≤ size(T, 1)
        bc.bot && (T[i, 1] = T[i, end - 1])
        bc.top && (T[i, end] = T[i, 2])
    end
    return nothing
end

@parallel_indices (i) function periodic_boundary!(Vx, Vy, bc, dir::Val)
    periodic_boundary_point!(Vx, Vy, bc, dir, i)
    return nothing
end

# Body of `periodic_boundary!` at boundary index `i`. It is a separate function so the
# boundary update can be evaluated, or differentiated, one point at a time.
@inline function periodic_boundary_point!(Vx, Vy, bc, ::Val{1}, i)
    @inbounds begin
        if i ≤ size(Vx, 2)
            # Normal component: paired faces represent the same physical plane.
            bc.left && (Vx[1, i] = Vx[end, i])
        end
        if i ≤ size(Vy, 2)
            bc.left && (Vy[1, i] = Vy[end - 1, i])
            bc.right && (Vy[end, i] = Vy[2, i])
        end
    end
    return nothing
end

@inline function periodic_boundary_point!(Vx, Vy, bc, ::Val{2}, i)
    @inbounds begin
        if i ≤ size(Vx, 1)
            bc.bot && (Vx[i, 1] = Vx[i, end - 1])
            bc.top && (Vx[i, end] = Vx[i, 2])
        end
        if i ≤ size(Vy, 1)
            # Normal component: paired faces represent the same physical plane.
            bc.bot && (Vy[i, 1] = Vy[i, end])
        end
    end
    return nothing
end

## 3D

@parallel_indices (i, j) function periodic_boundary!(T::AbstractArray{<:Any, 3}, bc, ::Val{1})
    @inbounds if i ≤ size(T, 2) && j ≤ size(T, 3)
        bc.left && (T[1, i, j] = T[end - 1, i, j])
        bc.right && (T[end, i, j] = T[2, i, j])
    end
    return nothing
end

@parallel_indices (i, j) function periodic_boundary!(T::AbstractArray{<:Any, 3}, bc, ::Val{2})
    @inbounds if i ≤ size(T, 1) && j ≤ size(T, 3)
        bc.front && (T[i, 1, j] = T[i, end - 1, j])
        bc.back && (T[i, end, j] = T[i, 2, j])
    end
    return nothing
end

@parallel_indices (i, j) function periodic_boundary!(T::AbstractArray{<:Any, 3}, bc, ::Val{3})
    @inbounds if i ≤ size(T, 1) && j ≤ size(T, 2)
        bc.bot && (T[i, j, 1] = T[i, j, end - 1])
        bc.top && (T[i, j, end] = T[i, j, 2])
    end
    return nothing
end

@parallel_indices (i, j) function periodic_boundary!(Vx, Vy, Vz, bc, ::Val{1})
    @inbounds begin
        if i ≤ size(Vx, 2) && j ≤ size(Vx, 3)
            # Normal component: paired faces represent the same physical plane.
            bc.left && (Vx[1, i, j] = Vx[end, i, j])
        end
        if i ≤ size(Vy, 2) && j ≤ size(Vy, 3)
            bc.left && (Vy[1, i, j] = Vy[end - 1, i, j])
            bc.right && (Vy[end, i, j] = Vy[2, i, j])
        end
        if i ≤ size(Vz, 2) && j ≤ size(Vz, 3)
            bc.left && (Vz[1, i, j] = Vz[end - 1, i, j])
            bc.right && (Vz[end, i, j] = Vz[2, i, j])
        end
    end
    return nothing
end

@parallel_indices (i, j) function periodic_boundary!(Vx, Vy, Vz, bc, ::Val{2})
    @inbounds begin
        if i ≤ size(Vx, 1) && j ≤ size(Vx, 3)
            bc.front && (Vx[i, 1, j] = Vx[i, end - 1, j])
            bc.back && (Vx[i, end, j] = Vx[i, 2, j])
        end
        if i ≤ size(Vy, 1) && j ≤ size(Vy, 3)
            # Normal component: paired faces represent the same physical plane.
            bc.front && (Vy[i, 1, j] = Vy[i, end, j])
        end
        if i ≤ size(Vz, 1) && j ≤ size(Vz, 3)
            bc.front && (Vz[i, 1, j] = Vz[i, end - 1, j])
            bc.back && (Vz[i, end, j] = Vz[i, 2, j])
        end
    end
    return nothing
end

@parallel_indices (i, j) function periodic_boundary!(Vx, Vy, Vz, bc, ::Val{3})
    @inbounds begin
        if i ≤ size(Vx, 1) && j ≤ size(Vx, 2)
            bc.bot && (Vx[i, j, 1] = Vx[i, j, end - 1])
            bc.top && (Vx[i, j, end] = Vx[i, j, 2])
        end
        if i ≤ size(Vy, 1) && j ≤ size(Vy, 2)
            bc.bot && (Vy[i, j, 1] = Vy[i, j, end - 1])
            bc.top && (Vy[i, j, end] = Vy[i, j, 2])
        end
        if i ≤ size(Vz, 1) && j ≤ size(Vz, 2)
            # Normal component: paired faces represent the same physical plane.
            bc.bot && (Vz[i, j, 1] = Vz[i, j, end])
        end
    end
    return nothing
end
