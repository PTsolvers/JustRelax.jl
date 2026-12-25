@parallel_indices (i) function free_slip!(Ax, Ay, bc)
    free_slip_point!(Ax, Ay, bc, i)
    return nothing
end

# Body of `free_slip!` at boundary index `i`. It is a separate function so the
# boundary update can be evaluated, or differentiated, one point at a time.
@inline function free_slip_point!(Ax, Ay, bc, i)
    @inbounds begin
        if i ≤ size(Ax, 1)
            bc.bot && (Ax[i, 1] = Ax[i, 2])
            bc.top && (Ax[i, end] = Ax[i, end - 1])
        end
        if i ≤ size(Ay, 2)
            bc.left && (Ay[1, i] = Ay[2, i])
            bc.right && (Ay[end, i] = Ay[end - 1, i])
        end
    end
    return nothing
end

# Free slip, one direction per kernel launch. A pass over direction `d` reads only planes inside
# the domain along `d` and writes the boundary planes of `d` in full, the ghost entries of the other
# directions included. Launched in the order x, y[, z] on one stream, the last pass writes each edge
# and corner ghost from planes the earlier passes completed. Applying all directions in one pass
# races on those entries. In 2D the velocity components share no boundary entries and one pass
# suffices.
free_slip_boundaries!(V::NTuple{2, AbstractArray}, bc) = (@parallel_async (@idx bc_index(V)) free_slip!(V..., bc); nothing)

# Velocities or displacements in 3D; the caller synchronizes
function free_slip_boundaries!(V::NTuple{3, AbstractArray}, bc)
    n = bc_index(V)
    ntuple(d -> (@parallel_async (@idx n) free_slip!(V..., bc, Val(d))), Val(3))
    return nothing
end

function free_slip_boundaries!(T::AbstractArray{<:Any, N}, bc) where {N}
    n = bc_index(T)
    ntuple(d -> (@parallel_async (@idx n) free_slip!(T, bc, Val(d))), Val(N))
    @synchronize
    return nothing
end

# left and right YZ planes
@parallel_indices (i, j) function free_slip!(Ax, Ay, Az, bc, ::Val{1})
    @inbounds begin
        if i ≤ size(Ay, 2) && j ≤ size(Ay, 3)
            bc.left && (Ay[1, i, j] = Ay[2, i, j])
            bc.right && (Ay[end, i, j] = Ay[end - 1, i, j])
        end
        if i ≤ size(Az, 2) && j ≤ size(Az, 3)
            bc.left && (Az[1, i, j] = Az[2, i, j])
            bc.right && (Az[end, i, j] = Az[end - 1, i, j])
        end
    end
    return nothing
end

# front and back XZ planes
@parallel_indices (i, j) function free_slip!(Ax, Ay, Az, bc, ::Val{2})
    @inbounds begin
        if i ≤ size(Ax, 1) && j ≤ size(Ax, 3)
            bc.front && (Ax[i, 1, j] = Ax[i, 2, j])
            bc.back && (Ax[i, end, j] = Ax[i, end - 1, j])
        end
        if i ≤ size(Az, 1) && j ≤ size(Az, 3)
            bc.front && (Az[i, 1, j] = Az[i, 2, j])
            bc.back && (Az[i, end, j] = Az[i, end - 1, j])
        end
    end
    return nothing
end

# bottom and top XY planes
@parallel_indices (i, j) function free_slip!(Ax, Ay, Az, bc, ::Val{3})
    @inbounds begin
        if i ≤ size(Ax, 1) && j ≤ size(Ax, 2)
            bc.bot && (Ax[i, j, 1] = Ax[i, j, 2])
            bc.top && (Ax[i, j, end] = Ax[i, j, end - 1])
        end
        if i ≤ size(Ay, 1) && j ≤ size(Ay, 2)
            bc.bot && (Ay[i, j, 1] = Ay[i, j, 2])
            bc.top && (Ay[i, j, end] = Ay[i, j, end - 1])
        end
    end
    return nothing
end

@parallel_indices (i) function free_slip!(T::AbstractArray{<:Any, 2}, bc, ::Val{1})
    @inbounds if i ≤ size(T, 2)
        bc.left && (T[1, i] = T[2, i])
        bc.right && (T[end, i] = T[end - 1, i])
    end
    return nothing
end

@parallel_indices (i) function free_slip!(T::AbstractArray{<:Any, 2}, bc, ::Val{2})
    @inbounds if i ≤ size(T, 1)
        bc.bot && (T[i, 1] = T[i, 2])
        bc.top && (T[i, end] = T[i, end - 1])
    end
    return nothing
end

@parallel_indices (i, j) function free_slip!(T::AbstractArray{<:Any, 3}, bc, ::Val{1})
    @inbounds if i ≤ size(T, 2) && j ≤ size(T, 3)
        bc.left && (T[1, i, j] = T[2, i, j])
        bc.right && (T[end, i, j] = T[end - 1, i, j])
    end
    return nothing
end

@parallel_indices (i, j) function free_slip!(T::AbstractArray{<:Any, 3}, bc, ::Val{2})
    @inbounds if i ≤ size(T, 1) && j ≤ size(T, 3)
        bc.front && (T[i, 1, j] = T[i, 2, j])
        bc.back && (T[i, end, j] = T[i, end - 1, j])
    end
    return nothing
end

@parallel_indices (i, j) function free_slip!(T::AbstractArray{<:Any, 3}, bc, ::Val{3})
    @inbounds if i ≤ size(T, 1) && j ≤ size(T, 2)
        bc.bot && (T[i, j, 1] = T[i, j, 2])
        bc.top && (T[i, j, end] = T[i, j, end - 1])
    end
    return nothing
end

# Shear stress vanishes on free-slip walls.
@parallel_indices (i) function free_slip_shear_stress!(τxy::AbstractArray{<:Any, 2}, bc)
    nx, ny = size(τxy)
    if i ≤ ny
        bc.left && (τxy[1, i] = zero(eltype(τxy)))
        bc.right && (τxy[nx, i] = zero(eltype(τxy)))
    end
    if i ≤ nx
        bc.bot && (τxy[i, 1] = zero(eltype(τxy)))
        bc.top && (τxy[i, ny] = zero(eltype(τxy)))
    end
    return nothing
end
