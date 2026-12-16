# MACROS
"""
    @idx(args...)

Make a linear range from `1` to `args[i]`, with `i ∈ [1, ..., n]`
"""
macro idx(args...)
    return quote
        _idx($(esc.(args)...))
    end
end

@inline _idx(args::NTuple{N, Int}) where {N} = ntuple(i -> 1:args[i], Val(N))
@inline _idx(args::Vararg{Int, N}) where {N} = ntuple(i -> 1:args[i], Val(N))

"""
    getindex_NamedTuple(args::NamedTuple, [sz_min::NTuple], I...)

Sample every array in `args` at `I`, offsetting entries larger than `sz_min` by one to
skip their ghost nodes. `sz_min` is the size of the grid `I` indexes over; pass it
whenever it is known, as inferring it from `args` reads the ghost node as a cell center
when `args` carries no cell-sized entry.
"""
@inline function getindex_NamedTuple(args::NamedTuple, I::Vararg{Integer, N}) where {N}
    sz_min = reduce((a, b) -> min.(a, b), filter(!isempty, size.(values(args))))
    return getindex_NamedTuple(args, sz_min, I...)
end

@inline function getindex_NamedTuple(
        args::NamedTuple, sz_min::NTuple{N, Int}, I::Vararg{Integer, N}
    ) where {N}
    k = keys(args)
    v = values(args)
    sz = size.(v)

    vᵢⱼₖ = ntuple(Val(length(v))) do i
        if v[i] isa AbstractArray
            offsets = sz[i] .> sz_min
            getindex(v[i], I .+ offsets...)
        else
            v[i]
        end
    end
    return (; zip(k, vᵢⱼₖ)...)
end

"""
    copy(B, A)

convenience macro to copy data from the array `A` into array `B`
"""
macro copy(B, A)
    return quote
        multi_copyto!($(esc(B)), $(esc(A)))
    end
end

multi_copyto!(B::AbstractArray, A::AbstractArray) = copyto!(B, A)

function detect_args_size(A::NTuple{N, AbstractArray{T, Dims}}) where {N, T, Dims}
    return ntuple(Val(Dims)) do i
        Base.@_inline_meta
        s = ntuple(Val(N)) do j
            Base.@_inline_meta
            return size(A[j], i)
        end
        return maximum(s)
    end
end
"""
    multi_copy!(dst::NTuple{N, T}, src::NTuple{N, T}) where {N, T}

Copy data from the tuple of arrays `src` into the tuple of arrays `dst` in parallel.
"""
@parallel_indices (I...) function multi_copy!(
        dst::NTuple{N, T}, src::NTuple{N, T}
    ) where {N, T}
    ntuple(Val(N)) do k
        Base.@_inline_meta
        if all(I .≤ size(dst[k]))
            @inbounds dst[k][I...] = src[k][I...]
        end
    end
    return nothing
end

"""
    @add(I, args...)

Add `I` to the scalars in `args`
"""
macro add(I, args...)
    return quote
        Base.@_inline_meta
        v = (; $(esc.(args)...))
        values(v) .+ $(esc(I))
    end
end

"""
    @tuple(A)

Convenience maktro to unpack the fields of the struct `A` into a tuple.
Works with Velocity and SymmetricTensor structs.
"""
macro tuple(A)
    return quote
        _tuple($(esc(A)))
    end
end

@inline _tuple(V::JustRelax.Velocity{<:AbstractArray{T, 2}}) where {T} = V.Vx, V.Vy
@inline _tuple(V::JustRelax.Velocity{<:AbstractArray{T, 3}}) where {T} = V.Vx, V.Vy, V.Vz
@inline _tuple(A::JustRelax.SymmetricTensor{<:AbstractArray{T, 2}}) where {T} =
    A.xx, A.yy, A.xy_c
@inline function _tuple(A::JustRelax.SymmetricTensor{<:AbstractArray{T, 3}}) where {T}
    return A.xx, A.yy, A.zz, A.yz_c, A.xz_c, A.xy_c
end

"""
    @velocity(V)

Unpacks the velocity arrays `V` from the StokesArrays `A`.
"""
macro velocity(A)
    return quote
        unpack_velocity(($(esc(A))).V)
    end
end

@inline unpack_velocity(V::JustRelax.Velocity{<:AbstractArray{T, 2}}) where {T} = V.Vx, V.Vy
@inline unpack_velocity(V::JustRelax.Velocity{<:AbstractArray{T, 3}}) where {T} =
    V.Vx, V.Vy, V.Vz

"""
    @displacement(U)

Unpacks the displacement arrays `U` from the StokesArrays `A`.
"""
macro displacement(A)
    return quote
        unpack_displacement(($(esc(A))).U)
    end
end

@inline unpack_displacement(U::JustRelax.Displacement{<:AbstractArray{T, 2}}) where {T} =
    U.Ux, U.Uy
@inline unpack_displacement(U::JustRelax.Displacement{<:AbstractArray{T, 3}}) where {T} =
    U.Ux, U.Uy, U.Uz

"""
    @qT(V)

Unpacks the flux arrays `qT_i` from the ThermalArrays `A`.
"""
macro qT(A)
    return quote
        unpack_qT(($(esc(A))))
    end
end

@inline unpack_qT(A::JustRelax.ThermalArrays{<:AbstractArray{T, 2}}) where {T} = A.qTx, A.qTy
@inline unpack_qT(A::JustRelax.ThermalArrays{<:AbstractArray{T, 3}}) where {T} =
    A.qTx, A.qTy, A.qTz

"""
    @qT2(V)

Unpacks the flux arrays `qT2_i` from the ThermalArrays `A`.
"""
macro qT2(A)
    return quote
        unpack_qT2(($(esc(A))))
    end
end

@inline unpack_qT2(A::JustRelax.ThermalArrays{<:AbstractArray{T, 2}}) where {T} =
    A.qTx2, A.qTy2
@inline function unpack_qT2(A::JustRelax.ThermalArrays{<:AbstractArray{T, 3}}) where {T}
    return A.qTx2, A.qTy2, A.qTz2
end

"""
    @strain(A)

Unpacks the strain rate tensor `ε` from the StokesArrays `A`, where its components are defined in the staggered grid.
Shear components are unpack following Voigt's notation.
"""
macro strain(A)
    return quote
        unpack_tensor_stag(($(esc(A))).ε)
    end
end

"""
    @strain_increment(A)

Unpacks the strain rate tensor `ε` from the StokesArrays `A`, where its components are defined in the staggered grid.
Shear components are unpack following Voigt's notation.
"""
macro strain_increment(A)
    return quote
        unpack_tensor_stag(($(esc(A))).Δε)
    end
end

"""
    @plastic_strain(A)

Unpacks the plastic strain rate tensor `ε_pl` from the StokesArrays `A`, where its components are defined in the staggered grid.
Shear components are unpack following Voigt's notation.
"""
macro plastic_strain(A)
    return quote
        unpack_tensor_stag(($(esc(A))).ε_pl)
    end
end

"""
    @stress(A)

Unpacks the deviatoric stress tensor `τ` from the StokesArrays `A`, where its components are defined in the staggered grid.
Shear components are unpack following Voigt's notation.
"""
macro stress(A)
    return quote
        unpack_tensor_stag(($(esc(A))).τ)
    end
end

"""
    @tensor(A)

Unpacks the symmetric tensor `A`, where its components are defined in the staggered grid.
Shear components are unpack following Voigt's notation.
"""
macro tensor(A)
    return quote
        unpack_tensor_stag(($(esc(A))))
    end
end

@inline function unpack_tensor_stag(
        A::JustRelax.SymmetricTensor{<:AbstractArray{T, 2}}
    ) where {T}
    return A.xx, A.yy, A.xy
end
@inline function unpack_tensor_stag(
        A::JustRelax.SymmetricTensor{<:AbstractArray{T, 3}}
    ) where {T}
    return A.xx, A.yy, A.zz, A.yz, A.xz, A.xy
end

"""
    @shear(A)

Unpacks the shear components of the symmetric tensor `A`, where its components are defined in the staggered grid.
Shear components are unpack following Voigt's notation.
"""
macro shear(A)
    return quote
        unpack_shear_components_stag(($(esc(A))))
    end
end

@inline function unpack_shear_components_stag(
        A::JustRelax.SymmetricTensor{<:AbstractArray{T, 2}}
    ) where {T}
    return A.xy
end
@inline function unpack_shear_components_stag(
        A::JustRelax.SymmetricTensor{<:AbstractArray{T, 3}}
    ) where {T}
    return A.yz, A.xz, A.xy
end

@inline shear_components(A::JustRelax.SymmetricTensor{<:AbstractArray{T, 2}}) where {T} = (A.xy,)
@inline shear_components(A::JustRelax.SymmetricTensor{<:AbstractArray{T, 3}}) where {T} = (A.yz, A.xz, A.xy)

# The staggered shear components on the outermost vertices (2D) or edges (3D) of a rank are
# one-sided until exchanged; `shear2center!` reads them for the cells next to the rank boundary.
function update_shear_halo!(A::Vararg{JustRelax.SymmetricTensor, N}) where {N}
    update_halo!(mapreduce(shear_components, (a, b) -> (a..., b...), A)...)
    return nothing
end

"""
    @shear_center(A)

Unpacks the shear components of the symmetric tensor `A`, where its components are defined in the center of the grid cells.
Shear components are unpack following Voigt's notation.
"""
macro shear_center(A)
    return quote
        unpack_shear_center(($(esc(A))))
    end
end

@inline function unpack_shear_center(
        A::JustRelax.SymmetricTensor{<:AbstractArray{T, 2}}
    ) where {T}
    return A.xy_c
end
@inline function unpack_shear_center(
        A::JustRelax.SymmetricTensor{<:AbstractArray{T, 3}}
    ) where {T}
    return A.yz_c, A.xz_c, A.xy_c
end

"""
    @normal(A)

Unpacks the normal components of the symmetric tensor `A`, where its components are defined in the staggered grid.
Shear components are unpack following Voigt's notation.
"""
macro normal(A)
    return quote
        unpack_normal_components_stag(($(esc(A))))
    end
end

@generated function unpack_normal_components_stag(
        A::JustRelax.SymmetricTensor{<:AbstractArray{T, N}}
    ) where {T, N}
    syms = (:xx, :yy, :zz)
    return quote
        Base.@_inline_meta
        Base.@nexprs $N i -> f_i = getfield(A, $syms[i])
        Base.@ncall $N tuple f
    end
end

"""
    @strain_center(A)

Unpacks the strain rate tensor `ε` from the StokesArrays `A`, where its components are defined in the center of the grid cells.
Shear components are unpack following Voigt's notation.
"""
macro strain_center(A)
    return quote
        unpack_tensor_center(($(esc(A))).ε)
    end
end

"""
    @stress_center(A)

Unpacks the deviatoric stress tensor `τ` from the StokesArrays `A`, where its components are defined in the center of the grid cells.
Shear components are unpack following Voigt's notation.
"""
macro stress_center(A)
    return quote
        unpack_tensor_center(($(esc(A))).τ)
    end
end

"""
    @tensor_center(A)

Unpacks the symmetric tensor `A`, where its components are defined in the center of the grid cells.
Shear components are unpack following Voigt's notation.
"""
macro tensor_center(A)
    return quote
        unpack_tensor_center(($(esc(A))))
    end
end

@inline function unpack_tensor_center(
        A::JustRelax.SymmetricTensor{<:AbstractArray{T, 2}}
    ) where {T}
    return A.xx, A.yy, A.xy_c
end
@inline function unpack_tensor_center(
        A::JustRelax.SymmetricTensor{<:AbstractArray{T, 3}}
    ) where {T}
    return A.xx, A.yy, A.zz, A.yz_c, A.xz_c, A.xy_c
end

"""
    tensor_vertex(A)

Unpacks the symmetric tensor `A`, where its components are defined in the vertices of the grid cells.
Shear components are unpack following Voigt's notation.
"""
macro tensor_vertex(A)
    return quote
        unpack_tensor_vertex(($(esc(A))))
    end
end

@inline function unpack_tensor_vertex(
        A::JustRelax.SymmetricTensor{<:AbstractArray{T, 2}}
    ) where {T}
    return A.xx_v, A.yy_v, A.xy
end

"""
    @residuals(A)

Unpacks the momentum residuals from `A`.
"""
macro residuals(A)
    return quote
        unpack_residuals(($(esc(A))))
    end
end

@inline function unpack_residuals(A::JustRelax.Residual{<:AbstractArray{T, 2}}) where {T}
    return A.Rx, A.Ry
end
@inline function unpack_residuals(A::JustRelax.Residual{<:AbstractArray{T, 3}}) where {T}
    return A.Rx, A.Ry, A.Rz
end

## Memory allocators

"""
    @allocate(ni...)

Convenience macro to allocate a `PTArray` of size `ni...` with `undef` values.
"""
macro allocate(ni...)
    return esc(:(PTArray(undef, $(ni...))))
end

"""
    compute_maxloc!(B, A; window)

Compute the maximum value of `A` in the `window = (width_x, width_y, width_z)` and store the result in `B`.
"""
function compute_maxloc!(B, A; window = (1, 1, 1))
    ni = size(A)

    @parallel_indices (I...) function _maxloc!(B, A, window)
        @inbounds B[I...] = _maxloc_window_clamped(A, I..., window...)
        return nothing
    end

    @parallel (@idx ni) _maxloc!(B, A, window)
    return nothing
end

Base.@propagate_inbounds @inline function _maxloc_window_clamped(A, I, J, width_x, width_y)
    nx, ny = size(A)
    I_range = (I - width_x):(I + width_x)
    J_range = (J - width_y):(J + width_y)
    x = -Inf

    for j in J_range
        jj = clamp(j, 1, ny) # handle boundary cells
        for i in I_range
            ii = clamp(i, 1, nx) # handle boundary cells
            Aij = A[ii, jj]
            if Aij > x
                x = Aij
            end
        end
    end
    return x
end

Base.@propagate_inbounds @inline function _maxloc_window_clamped(A, I, J, K, width_x, width_y, width_z)
    nx, ny, nz = size(A)
    I_range = (I - width_x):(I + width_x)
    J_range = (J - width_y):(J + width_y)
    K_range = (K - width_z):(K + width_z)
    x = -Inf

    for k in K_range
        kk = clamp(k, 1, nz) # handle boundary cells
        for j in J_range
            jj = clamp(j, 1, ny) # handle boundary cells
            for i in I_range
                ii = clamp(i, 1, nx) # handle boundary cells
                Aijk = A[ii, jj, kk]
                if Aijk > x
                    x = Aijk
                end
            end
        end
    end
    return x
end

"""
    unpack(x::T)

Generated function to unpack the fields of the struct `x` into a tuple.
"""
@generated function unpack(x::T) where {T}
    return quote
        Base.@_inline_meta
        tuple(_unpack(x, fieldnames($T))...)
    end
end
_unpack(a, fields) = (getfield(a, fi) for fi in fields)

"""
    @unpack(x)

Convenience macro to unpack the fields of the struct `x` into a tuple.
"""
macro unpack(x)
    return quote
        unpack($(esc(x)))
    end
end

"""
    compute_dt(S::JustRelax.StokesArrays, args...)

Compute the time step `dt` for the simulation.
"""
function compute_dt(S::JustRelax.StokesArrays, args...)
    return compute_dt(backend(S), S, args...)
end

function compute_dt(::CPUBackendTrait, S::JustRelax.StokesArrays, args...)
    return _compute_dt(S, args...)
end

@inline _compute_dt(S::JustRelax.StokesArrays, di) =
    _compute_dt(@velocity(S), di, Inf, maximum)

@inline _compute_dt(S::JustRelax.StokesArrays, di, dt_diff) =
    _compute_dt(@velocity(S), di, dt_diff, maximum)

# The spacing `di` may differ between ranks (e.g. on a refined grid), so the time step is
# reduced across ranks as well.
@inline _compute_dt(S::JustRelax.StokesArrays, di, dt_diff, ::IGG) =
    minimum_mpi(_compute_dt(@velocity(S), di, dt_diff, maximum_mpi))

@inline _compute_dt(S::JustRelax.StokesArrays, di, ::IGG) =
    minimum_mpi(_compute_dt(@velocity(S), di, Inf, maximum_mpi))

@inline function _compute_dt(V::NTuple, di, dt_diff, max_fun::F) where {F <: Function}
    dt_adv = mapreduce(x -> x[1] * inv(max_fun(abs.(x[2]))), min, zip(di, V)) * 0.9

    return min(dt_diff, dt_adv)
end

"""
    compute_lithostatic_pressure!(P, ρg, dz)
    compute_lithostatic_pressure!(P, ρg, dz, igg::IGG)

Integrate the vertical component of the buoyancy force `ρg` down the columns of the
cell-centered pressure `P`. The vertical direction is the last dimension of `P` and points
upwards, so the last entry of a column is the shallowest cell.

`dz` is either a constant cell height or a vector holding the height of every cell along the
vertical direction. Since `P` is cell-centered, cell `j` carries the weight of all the cells
above it plus half of its own,

    P[j] = Σ_{k>j} ρg[k] * dz[k] + ρg[j] * dz[j] / 2

The three-argument method integrates each column within the local subdomain, and throws if
the vertical direction is split across MPI ranks. Pass the MPI topology `igg` to also
collect the weight of the cells held by the ranks stacked above the local subdomain; `ρg`
must then be up to date on the halo cells, and the resulting `P` agrees on the cells that
neighboring ranks share.
"""
function compute_lithostatic_pressure!(P::AbstractArray{<:Any, N}, ρg::AbstractArray, dz) where {N}
    if _vertical_ranks(Val(N)) > 1
        throw(
            ArgumentError(
                "the vertical direction is split across MPI ranks; pass the `IGG` topology as fourth argument to integrate the columns across ranks"
            )
        )
    end
    return _integrate_column!(P, _cell_weights(P, ρg, dz))
end

function compute_lithostatic_pressure!(
        P::AbstractArray{<:Any, N}, ρg::AbstractArray, dz, igg::IGG
    ) where {N}
    w = _cell_weights(P, ρg, dz)
    _integrate_column!(P, w)
    P .+= _weight_above(w, igg) # weight of the cells held by the ranks above
    return P
end

@inline function _cell_weights(P::AbstractArray{<:Any, N}, ρg::AbstractArray, dz) where {N}
    axes(P) == axes(ρg) || throw(
        DimensionMismatch(
            "`P` and `ρg` must span the same cells, got axes $(axes(P)) and $(axes(ρg))"
        )
    )
    return ρg .* _cell_heights(dz, size(P, N), Val(N))
end

@inline function _integrate_column!(P::AbstractArray{<:Any, N}, w) where {N}
    P .= reverse(cumsum(reverse(w, dims = N), dims = N), dims = N) .- w ./ 2
    return P
end

# number of MPI ranks stacked along the vertical direction of an `N`-dimensional grid
@inline function _vertical_ranks(::Val{N}) where {N}
    ImplicitGlobalGrid.grid_is_initialized() || return 1
    return ImplicitGlobalGrid.global_grid().dims[N]
end

# total weight of the cells sitting above the local subdomain, one value per column
function _weight_above(w::AbstractArray{T, N}, igg::IGG) where {T, N}
    nranks = igg.dims[N]
    nranks == 1 && return zero(T)

    grid = ImplicitGlobalGrid.global_grid()
    iszero(grid.periods[N]) || error(
        "the lithostatic pressure of a column that is periodic along the vertical direction is undefined"
    )
    # cells at the bottom of the local column that the rank below also holds
    nshared = size(w, N) - grid.nxyz[N] + grid.overlaps[N]
    0 ≤ nshared < size(w, N) || error(
        "a local column of $(size(w, N)) cells cannot share $nshared cells with the rank below; `P` must be a field of the global grid"
    )
    # the ranks above hold the cells the rank below them does not, so their contributions
    # tile the column above the local subdomain exactly once
    contribution = sum(selectdim(w, N, (nshared + 1):size(w, N)), dims = N)

    comm = MPI.Cart_sub(igg.comm_cart, ntuple(i -> i == N, length(igg.dims)))
    # ranks of a Cartesian sub-communicator are ordered by their vertical coordinate
    columns = reshape(MPI.Allgather(vec(Array(contribution)), comm), :, nranks)
    above = sum(view(columns, :, (igg.coords[N] + 2):nranks), dims = 2)

    offset = similar(w, ntuple(i -> i == N ? 1 : size(w, i), Val(N)))
    return copyto!(offset, reshape(above, size(offset)))
end

@inline _cell_heights(dz::Number, ::Int, ::Val) = dz

@inline function _cell_heights(dz::AbstractVector, nz::Int, ::Val{N}) where {N}
    length(dz) == nz || throw(
        DimensionMismatch(
            "`dz` must hold one height per cell, got $(length(dz)) heights for $nz cells"
        )
    )
    return reshape(dz, ntuple(i -> i == N ? nz : 1, Val(N)))
end

@inline tupleize(v) = (v,)
@inline tupleize(v::Tuple) = v

"""
    allzero(x::Vararg{T,N}) where {T,N}

Check if all elements in `x` are zero.

# Arguments
- `x::Vararg{T,N}`: The input array.

# Returns
- `Bool`: `true` if all elements in `x` are zero, `false` otherwise.
"""
@inline allzero(x::Vararg{T, N}) where {T, N} = all(x -> x == 0, x)

"""
    take(fldr::String)

Create folder `fldr` if it does not exist.
"""
take(fldr::String) = !isdir(fldr) && mkpath(fldr)

"""
    continuation_log(x_new, x_old, ν)

Do a continuation step `exp((1-ν)*log(x_old) + ν*log(x_new))` with damping parameter `ν`;
`ν = 1` returns `x_new` exactly.
"""
@inline continuation_log(x_new, x_old, ν) =
    isone(ν) ? x_new : @fastmath exp((1 - ν) * log(x_old) + ν * log(x_new))

"""
    continuation_linear(x_new, x_old, ν)

Do a continuation step `(1-ν)*x_old + ν*x_new` with damping parameter `ν`
"""
@inline continuation_linear(x_new, x_old, ν) = (1 - ν) * x_old + ν * x_new
# @inline continuation_linear(x_new, x_old, ν) = muladd((1 - ν), x_old, ν * x_new) # (1 - ν) * x_old + ν * x_new

# Others

"""
    assign!(B::AbstractArray{T,N}, A::AbstractArray{T,N}) where {T,N}

Assigns the values of array `A` to array `B` in parallel.

# Arguments
- `B::AbstractArray{T,N}`: The destination array.
- `A::AbstractArray{T,N}`: The source array.
"""
@parallel function assign!(B::AbstractArray{T, N}, A::AbstractArray{T, N}) where {T, N}
    @all(B) = @all(A)
    return nothing
end

# MPI reductions

"""
    mean_mpi(A)

Compute the mean of array `A` over the global grid, counting every cell once.
"""
function mean_mpi(A)
    owned = view(A, owned_ranges(A)...)
    # `sum` over a strided view does not vectorize; reducing the contiguous first dimension first does.
    s = size(owned) == size(A) ? sum(A) : sum(sum(owned; dims = 1))
    return MPI.Allreduce(s, MPI.SUM, MPI.COMM_WORLD) / MPI.Allreduce(length(owned), MPI.SUM, MPI.COMM_WORLD)
end

"""
    norm_mpi(A)
    norm_mpi(A, B)

Compute the L2 norm of array `A`, or of the elementwise product `A .* B`, across all MPI
processes.
"""
norm_mpi(A) = sqrt(sum_mpi(abs2, A))
norm_mpi(A, B) = sqrt(sum_mpi((a, b) -> abs2(a * b), A, B))

"""
    dot_mpi(A, B, weight)

Compute the dot product of arrays `A` and `B` over the cells where `weight` is `true`, across
all MPI processes. With `weight = owned_cells(A)` every cell of the global grid counts once.
"""
dot_mpi(A, B, weight) = sum_mpi((a, b, w) -> w * a * b, A, B, weight)

"""
    owned_cells(A)

Boolean array shaped like `A` that is `true` on the cells of `A` this rank owns. Neighboring
ranks share the overlap layers of a field of the global grid; each shared layer is owned by
exactly one of them, so a reduction weighted by `owned_cells(A)` counts every global cell once.
Without an initialized global grid every cell is owned.
"""
function owned_cells(A::AbstractArray{<:Any, N}) where {N}
    owned = similar(A, Bool)
    fill!(owned, false)
    view(owned, owned_ranges(A)...) .= true
    return owned
end

# Index ranges, one per dimension, of the block of `A` this rank owns (see `owned_cells`).
function owned_ranges(A::AbstractArray{<:Any, N}) where {N}
    ImplicitGlobalGrid.grid_is_initialized() || return map(UnitRange, axes(A))
    grid = ImplicitGlobalGrid.global_grid()
    owned_range(d) = begin
        has_lo = grid.neighbors[1, d] != MPI.PROC_NULL
        has_hi = grid.neighbors[2, d] != MPI.PROC_NULL
        ax = axes(A, d)
        (has_lo || has_hi) || return UnitRange(ax)
        # number of layers this array shares with each neighbor along `d`
        nshared = grid.overlaps[d] + size(A, d) - grid.nxyz[d]
        0 ≤ nshared < size(A, d) || error(
            "an array of size $(size(A, d)) along dimension $d cannot share $nshared layers with its neighbors; `A` must be a field of the global grid"
        )
        # of the layers shared across an interface, the lower rank owns nshared - nshared ÷ 2
        # and the upper rank the remaining nshared ÷ 2
        lo = has_lo ? nshared - nshared ÷ 2 : 0
        hi = has_hi ? nshared ÷ 2 : 0
        return (first(ax) + lo):(last(ax) - hi)
    end
    return ntuple(owned_range, Val(N))
end

# Exchange the whole overlap of every array, so that each entry two ranks hold comes from its
# owner. The default halo width refreshes only the outermost layer, which leaves the two inner
# shared layers of a ghosted array (one ghost per side, e.g. `thermal.T`) to be computed by both
# ranks, each with a one-sided stencil at its own edge.
function update_overlap_halo!(A::Vararg{AbstractArray, N}) where {N}
    grid = ImplicitGlobalGrid.global_grid()
    halowidths(B) = ntuple(Val(3)) do d
        nshared = grid.overlaps[d] + (d ≤ ndims(B) ? size(B, d) : 1) - grid.nxyz[d]
        max(1, nshared ÷ 2)
    end
    update_halo!(map(B -> (A = B, halowidths = halowidths(B)), A)...)
    return nothing
end

# Velocity halo exchange of a Stokes iteration whose free-surface stabilization factor is `θdt`.
# `fssa_residual` differences `ρg` across the horizontal faces on both sides of its row, so a rank
# evaluates it one-sided in the rows at its own edge, which belong to the neighbor; with the
# stabilization on, every shared velocity is therefore taken from its owner.
function update_velocity_halo!(stokes, θdt)
    V = @velocity(stokes)
    iszero(θdt) ? update_halo!(V...) : update_overlap_halo!(V...)
    return nothing
end

"""
    owned_cells(A, trim)

Like `owned_cells(A)`, and also `false` on the outermost `trim[d]` entries of `A` along each
direction `d` where this rank lies on the boundary of the global domain. A reduction weighted by
it covers, on any number of ranks, the entries of the serial slice
`A[(1 + trim[1]):(end - trim[1]), (1 + trim[2]):(end - trim[2]), …]`.
"""
function owned_cells(A::AbstractArray{<:Any, N}, trim::NTuple{N, Integer}) where {N}
    owned = owned_cells(A)
    initialized = ImplicitGlobalGrid.grid_is_initialized()
    grid = initialized ? ImplicitGlobalGrid.global_grid() : nothing
    for d in 1:N
        iszero(trim[d]) && continue
        ax = axes(A, d)
        if !initialized || grid.neighbors[1, d] == MPI.PROC_NULL
            selectdim(owned, d, first(ax):(first(ax) + trim[d] - 1)) .= false
        end
        if !initialized || grid.neighbors[2, d] == MPI.PROC_NULL
            selectdim(owned, d, (last(ax) - trim[d] + 1):last(ax)) .= false
        end
    end
    return owned
end

"""
    sum_mpi(A)

Compute the sum of array `A` across all MPI processes.
"""
function sum_mpi(A)
    return MPI.Allreduce(_sum(A), MPI.SUM, MPI.COMM_WORLD)
end

function sum_mpi(f::F, A, Bs...) where {F <: Function}
    # a lazy broadcast: Base's `mapreduce` over several arrays materializes `map(f, A, Bs...)`
    return MPI.Allreduce(sum(Broadcast.instantiate(Broadcast.broadcasted(f, A, Bs...))), MPI.SUM, MPI.COMM_WORLD)
end

"""
    minimum_mpi(A)

Compute the minimum value of array `A` across all MPI processes.
"""
function minimum_mpi(A)
    min_l = _minimum(A)
    return MPI.Allreduce(min_l, MPI.MIN, MPI.COMM_WORLD)
end

"""
    maximum_mpi(A)

Compute the maximum value of array `A` across all MPI processes.
"""
function maximum_mpi(A)
    max_l = _maximum(A)
    return MPI.Allreduce(max_l, MPI.MAX, MPI.COMM_WORLD)
end

function maximum_mpi(f::F, A, Bs...) where {F <: Function}
    return MPI.Allreduce(maximum(Broadcast.instantiate(Broadcast.broadcasted(f, A, Bs...))), MPI.MAX, MPI.COMM_WORLD)
end

@inline global_grid_size(::Val{2}) = nx_g(), ny_g()
@inline global_grid_size(::Val{3}) = nx_g(), ny_g(), nz_g()
@inline global_grid_size(::Val{N}) where {N} = error("Unsupported dimension $N")

for (f1, f2) in zip(
        (:_minimum, :_maximum, :_sum), (:minimum, :maximum, :sum)
    )
    @eval begin
        # $f1(A::AbstractArray) = $f2(Array(A))
        $f1(A) = $f2(A)
    end
end
masked_norm_mpi(mask, A) = sqrt(sum_mpi((m, a) -> m ? abs2(a) : zero(abs2(a)), mask, A))
masked_norm_mpi(mask, A, B) = sqrt(sum_mpi((m, a, b) -> m ? abs2(a * b) : zero(abs2(a * b)), mask, A, B))

"""
    masked_count_mpi(mask, name)

Number of `true` entries of `mask` across all MPI processes. Throws an `ArgumentError` that
names the residual `name` when the mask selects no entry, since a norm over no entries cannot
measure convergence.
"""
function masked_count_mpi(mask, name)
    n = sum_mpi(mask)
    iszero(n) && throw(ArgumentError("the norm of $name includes no entries: its mask is false everywhere in the global domain"))
    return n
end

# Count of `free`, the mask `full` without its prescribed velocities. A component whose every row is
# prescribed has a zero norm, so its count is clamped to one; only an empty `full` is an error.
function free_count_mpi(full, free, name)
    masked_count_mpi(full, name)
    return max(sum_mpi(free), 1)
end

"""
    masked_rms_mpi(mask, A, n)
    masked_rms_mpi(mask, A, B, n)

Root-mean-square value of the entries of `A`, or of `A .* B`, that `mask` selects across all MPI
processes: the masked L2 norm divided by `√n`, where `n = masked_count_mpi(mask, name)` is the
number of selected entries. A residual of magnitude `a` at every selected entry has the value `a`,
independent of the dimension, the resolution, and the number of processes.
"""
masked_rms_mpi(mask, A, n) = masked_norm_mpi(mask, A) / √n
masked_rms_mpi(mask, A, B, n) = masked_norm_mpi(mask, A, B) / √n
masked_maximum_mpi(mask, A) = maximum_mpi((m, a) -> m ? a : zero(a), mask, A)

@inline function masked_extrema(mask, A)
    lo = mapreduce((m, a) -> m ? a : typemax(a), min, mask, A)
    hi = mapreduce((m, a) -> m ? a : typemin(a), max, mask, A)
    if MPI.Initialized()
        lo = MPI.Allreduce(lo, MPI.MIN, MPI.COMM_WORLD)
        hi = MPI.Allreduce(hi, MPI.MAX, MPI.COMM_WORLD)
    end
    return lo, hi
end

@inline function masked_value_span(mask, A)
    lo, hi = masked_extrema(mask, A)
    return hi > lo ? hi - lo : zero(eltype(A))
end

@inline function masked_value_scale(mask, A)
    lo, hi = masked_extrema(mask, A)
    return hi ≥ lo ? max(hi - lo, abs(hi), abs(lo)) : zero(eltype(A))
end

# Views of the velocity unknowns, shaped like `shapes[d]`: momentum row `i` along `d` drives
# `V[d][i + 1]`, so ghost values are excluded and a periodic seam face is included. The views alias
# the velocity arrays and stay current for a whole solve.
velocity_unknowns(V, shapes, dim) = ntuple(
    d -> @views(V[d][ntuple(k -> k == d ? (2:(1 + size(shapes[d], k))) : (2:(size(V[d], k) - 1)), dim)...]), dim
)

# Stress the momentum residuals are measured against, over the domain length: the deviatoric
# stress, not the pressure span, which is lithostatic under gravity and would loosen ϵ by
# Pspan/τ_max. The floor is set by `σ_ref`, the largest stress of the solve: a field at rest has
# τ_max = 0 and a residual of hydrostatic roundoff, `≈ eps·Pspan/dx`, which the floor reads as `≈ 0.1ϵ`.
@inline function stress_scale(τ_max, σ_ref, lx_dx, ϵ)
    σ = max(τ_max, min(one(ϵ), 10 * eps(typeof(ϵ)) / ϵ * lx_dx) * σ_ref)
    isfinite(σ) || error("the stress scale of the residual check is $σ: τ or P is not finite")
    return iszero(σ) ? one(σ) : σ
end

# Velocity the continuity residual is measured against. A field at rest has no velocity scale;
# the floor is the velocity a stress of `10eps/ϵ · lx/dx · σ_ref` drives through the stiffest
# material. Pressure updates below half an ulp of `P` are lost, so ∇V stalls at up to
# `≈ eps·P/η · lx/dx`, which the floor reads as a fraction of `ϵ` at every resolution.
@inline function continuity_velocity_scale(Vscale, σ_ref, lx, lx_dx, η_max, ϵ)
    V = max(Vscale, min(one(Vscale), 10 * eps(typeof(Vscale)) / ϵ * lx_dx) * σ_ref * lx / η_max)
    isfinite(V) || error("the velocity scale of the residual check is $V: V, P, or η is not finite")
    return iszero(V) ? one(V) : V
end

# Deviatoric stress components as the momentum residual reads them: normal components at the
# cells, shear components at the vertices (2D) or on the edges (3D).
normal_and_shear_stress(τ::JustRelax.SymmetricTensor{<:AbstractArray{T, 2}}) where {T} = (τ.xx, τ.yy), (τ.xy,)
normal_and_shear_stress(τ::JustRelax.SymmetricTensor{A}) where {A <: AbstractArray{<:Any, 3}} = (τ.xx, τ.yy, τ.zz::A), (τ.yz::A, τ.xz::A, τ.xy)

# Rock fractions on the shear-stress nodes; `nothing` keeps every node.
shear_stress_fractions(::Nothing, shear) = map(_ -> nothing, shear)
shear_stress_fractions(ϕ::JustRelax.RockRatio{T, 2}, _) where {T} = (ϕ.vertex,)
shear_stress_fractions(ϕ::JustRelax.RockRatio{T, 3}, _) where {T} = (ϕ.yz, ϕ.xz, ϕ.xy)

shear_stress_maximum(::Nothing, τ) = maximum_mpi(abs, τ)
shear_stress_maximum(ϕ, τ) = maximum_mpi((f, a) -> f > 0 ? abs(a) : zero(a), ϕ, τ)

# Largest stored deviatoric stress component, each taken on the nodes the momentum residual reads
# it from: normal components on the cells `weightP` selects, shear components on their vertices or
# edges, in rock (`ϕ > 0`) when a `RockRatio` is given. The center invariant τII is not an operand
# of the residual: next to a viscosity jump on the vertices it carries the center viscosity times
# the interpolated vertex shear strain rate and exceeds every stress the residual balances.
function stress_component_maximum(τ, weightP, ϕ)
    normal, shear = normal_and_shear_stress(τ)
    τ_normal = maximum(map(A -> maximum_mpi((m, a) -> m ? abs(a) : zero(a), weightP, A), normal))
    τ_shear = maximum(map(shear_stress_maximum, shear_stress_fractions(ϕ, shear), shear))
    return max(τ_normal, τ_shear)
end

# Largest `η·|V|` over the cells `weightP` selects, with `|V|` the larger speed on the two faces
# of the cell normal to each direction.
function masked_viscous_velocity(η, V, weightP)
    return maximum(map((Vd, d) -> masked_viscous_velocity(η, Vd, weightP, d), V, ntuple(identity, Val(ndims(η)))))
end

function masked_viscous_velocity(η, Vd::AbstractArray, weightP, d)
    face(o) = view(Vd, ntuple(k -> k == d ? ((1 + o):(size(η, k) + o)) : (2:(size(η, k) + 1)), Val(ndims(η)))...)
    return maximum_mpi((m, e, a, b) -> m ? e * max(abs(a), abs(b)) : zero(e), weightP, η, face(0), face(1))
end

# Stress and velocity scales of the dimensionless Stokes errors: a momentum residual times
# `lx / σ` and a continuity residual times `lx / V`. `weightP` selects the cells and `weightV[d]`
# the velocity unknowns `Vi[d]`; `ϕ` restricts the shear stresses of a variational solve to rock.
# Also returns the floor reference `σ_ref`, updated to the largest stress component or pressure
# span the solve has met; unlike the current stress, it does not vanish with an iterate that
# decays to a zero solution. The stress floor also covers the viscous stress `η·|V|/dx` of the
# current iterate: a stress-free rigid motion has τ = 0 and a momentum residual of roundoff
# `≈ eps·η|V|/dx²`.
function residual_scales(stokes, Vi, weightP, weightV, lx, lx_dx, ϵ, σ_ref = zero(ϵ); ϕ = nothing)
    τ_max = stress_component_maximum(stokes.τ, weightP, ϕ)
    σ_ref = max(σ_ref, τ_max, masked_value_span(weightP, stokes.P))
    σ_visc = masked_viscous_velocity(stokes.viscosity.η, @velocity(stokes), weightP) * lx_dx / lx
    σ = stress_scale(τ_max, max(σ_ref, σ_visc), lx_dx, ϵ)
    V = continuity_velocity_scale(
        maximum(map(masked_value_scale, weightV, Vi)), σ_ref, lx, lx_dx, masked_maximum_mpi(weightP, stokes.viscosity.η), ϵ
    )
    return σ, V, σ_ref
end

# Domain length and its ratio to the smallest grid spacing, which the dimensionless errors use.
residual_lengths(grid) = (grid.max_li, grid.max_li / minimum(minimum_mpi, grid.di.vertex))

# Dimensionless error of a Stokes check from the RMS residuals `(R1, …, R_dim, RP)`.
stokes_error(norms, lx, scales) = max(maximum(Base.front(norms)) * lx / scales[1], last(norms) * lx / scales[2])
