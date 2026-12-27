# Additive multilevel (BPX) preconditioner of the momentum operator A,
# `M = (D⁻¹ S⁻¹ + Σ_ℓ P_ℓ C_ℓ P_ℓᵀ) S ≈ A⁻¹`, with `S` the control volumes. `P_ℓ` interpolates linearly from
# level ℓ to the fine grid and `C_ℓ` is diagonal, so `M S⁻¹` is symmetric positive definite.
#
# A level has half the cells of the level above along each axis; the last coarse cell holds three cells
# where the count is odd. Every stencil is a product of 1D tables of (index, weight) pairs, computed on
# the host from the vertex coordinates. They contain the spacing, the walls and the merged cell.
#
# Along a periodic axis the tables wrap: the first and the last face are one unknown, stored at the last
# face on every grid, and the cells before the first and after the last are the last and the first. Such
# an axis is coarsened only while its cell count is even, so no coarse cell spans the seam.
#
# On several ranks, every level is a global grid with overlap 2 and the process layout of the fine one.
# Local index `i` of a rank with `n` cells and coordinate `c` along an axis is the global index `c (n - 2) + i`,
# so the overlap regions of two levels nest if `n` is even. With odd global counts, the last rank holds one
# or two cells beyond the domain, whose stencils are empty. A rank computes all rows whose stencils it holds;
# the exchange of the whole overlap supplies the others. Each application exchanges the residual of every level
# once on the way down and nothing on the way up, because the interpolation covers the halo
# (`bpx_overlap_independent` in verification/JustRelax/Decomposition.lean).

# `C = 1 / max(D, 1.25 G)`, with `D` the diagonal of the operator discretized on the level and `G` the
# diagonal of `Pᵀ A P` for the operator `A` of the level above. `D` alone can be much smaller than `G`
# where the viscosity jumps, which makes λmax(M A) large.
const GALERKIN_CAP = 1.25
const LANCZOS_STEPS = 10
# Largest admitted bound of the eigenvalue shift by the horizontal part of the free-surface stabilization,
# over the estimate of λmax. Eigenvalues with an imaginary part make the iteration diverge as its momentum
# approaches one, so no value ensures convergence. With a linear viscosity, a smooth surface converges up to
# 0.1 and a stepped one can diverge from 0.02; the check of the residual growth stops those solves.
const SURFACE_SHIFT_LIMIT = 0.1

function preconditioner_state(option::BPX, ni::NTuple{N, Integer}, periodic) where {N}
    grid = rank_grid()
    any(periodic) && !isnothing(grid) && throw(ArgumentError("the `BPX` preconditioner supports periodic boundaries on one MPI rank only"))
    η_build = @zeros(ni...), @zeros((ni .+ 1)...)
    iteration = AcceleratedIteration{eltype(η_build[1])}()
    R, d, z = ntuple(_ -> velocity_arrays(ni), Val(3))
    sizes = coarse_sizes(ni, option.nlevels, grid, periodic)
    validate_depth(grid, ni, option.nlevels, sizes)
    extents = (map(size, R), map(n -> map(size, face_arrays(n, periodic)), sizes)...)
    levels = ntuple(length(sizes)) do l
        n = sizes[l]
        BPXLevel(face_arrays(n, periodic), face_arrays(n, periodic), coefficients(n)..., bpx_tables(η_build[1], n, extents[l], periodic), coarse_grid(grid, n))
    end
    return BPXState(R, d, z, fine_coefficients(ni)..., @zeros((ni .+ 2 .* coefficient_layers(Val(N)))...), levels, η_build, iteration, grid, periodic)
end

preconditioner_name(::BPXState) = "BPX"
rebuild_factor(::BPXState) = 1.5

velocity_arrays((nx, ny)::NTuple{2, Integer}) = (@zeros(nx + 1, ny + 2), @zeros(nx + 2, ny + 1))
# Without the last face along a nonperiodic axis, which is a wall or lies beyond the overlap. Two ranks then
# share an even number of entries, all of which the exchange covers. Along a periodic axis the last face is
# the seam, and the first is not used.
face_arrays((nx, ny)::NTuple{2, Integer}, (px, py)) = (@zeros(nx + px, ny + 2), @zeros(nx + 2, ny + py))
# Cell and vertex arrays with one layer more on each side
coefficients(ni::NTuple{2, Integer}) = (@zeros((ni .+ 2)...), @zeros((ni .+ 3)...))
fine_coefficients(ni::NTuple{2, Integer}) = coefficients(ni)
# Layers of the coefficient arrays on each side of the cells
@inline coefficient_layers(::Val{2}) = 1
# Number of cells of a coefficient array
@inline cell_counts(A::AbstractArray{<:Any, N}) where {N} = size(A) .- 2 * coefficient_layers(Val(N))

## Coarse grids

# The global grid if several ranks share it, else `nothing`
function rank_grid()
    ImplicitGlobalGrid.grid_is_initialized() || return nothing
    grid = ImplicitGlobalGrid.global_grid()
    return grid.nprocs > 1 ? grid : nothing
end

rank_dims(::Nothing, dim::Val) = ntuple(_ -> 1, dim)
rank_dims(grid, dim::Val) = ntuple(d -> grid.dims[d], dim)
# global index of a local one minus the latter
rank_offset(::Nothing, dim::Val) = ntuple(_ -> 0, dim)
rank_offset(grid, dim::Val) = ntuple(d -> grid.coords[d] * (grid.nxyz[d] - grid.overlaps[d]), dim)
has_lower_neighbor(::Nothing, dim::Val) = ntuple(_ -> false, dim)
has_lower_neighbor(grid, dim::Val) = ntuple(d -> grid.neighbors[1, d] != MPI.PROC_NULL, dim)
has_upper_neighbor(::Nothing, dim::Val) = ntuple(_ -> false, dim)
has_upper_neighbor(grid, dim::Val) = ntuple(d -> grid.neighbors[2, d] != MPI.PROC_NULL, dim)

# Halves `n` local cells on `D` ranks, the overlap excluded
coarse_size(n, D) = D == 1 ? n ÷ 2 : (n - 2) ÷ 2 + 2
# Whether `n` local cells of `n_g` global ones can be halved. The rank before the last one computes stencils
# that contain the merged cell, and holds their entries if it has five coarse cells. Without a merged cell,
# four suffice for the overlap entries to come from the adjacent ranks. A periodic axis, which lies on one
# rank, has no merged cell.
has_coarser(n, n_g, D, periodic) = periodic ? iseven(n) && n ≥ 8 : D == 1 ? n ≥ 8 : iseven(n) && coarse_size(n, D) ≥ (isodd(n_g) ? 5 : 4)

# Local cell counts of the coarser grids, for at most `nlevels` grids
function coarse_sizes(ni::NTuple{N, Integer}, nlevels, grid, periodic) where {N}
    dims = rank_dims(grid, Val(N))
    sizes = typeof(ni)[]
    n_g = @. dims * (ni - 2) + 2
    while length(sizes) + 1 < nlevels && all(map(has_coarser, ni, n_g, dims, periodic))
        ni, n_g = map(coarse_size, ni, dims), n_g .÷ 2
        push!(sizes, ni)
    end
    return sizes
end

validate_depth(::Nothing, ni, nlevels, sizes) = nothing
function validate_depth(grid, ni, nlevels, sizes)
    N = length(ni)
    all(==(2), grid.overlaps[1:N]) || throw(ArgumentError("the `BPX` preconditioner requires an ImplicitGlobalGrid overlap of 2 on several ranks; got $(grid.overlaps[1:N])"))
    ni == Tuple(grid.nxyz[1:N]) || throw(DimensionMismatch("the `BPX` preconditioner is built for $ni cells, but the global grid has $(Tuple(grid.nxyz[1:N])) local ones"))
    isempty(sizes) && nlevels > 1 && throw(
        ArgumentError(
            "the `BPX` preconditioner finds no coarser grid for $ni local cells on $(rank_dims(grid, Val(N))) ranks. An axis divided among ranks needs an even number of at least 6 local cells, the overlap of 2 included, and an undivided one at least 8. Each further level halves the local cells minus 2, so use local sizes `m * 2^k + 2` with a small `m`"
        )
    )
    return nothing
end

coarse_grid(::Nothing, N) = nothing
coarse_grid(grid, N) = create_global_grid(
    ntuple(d -> get(N, d, 1), Val(3))...; dimx = grid.dims[1], dimy = grid.dims[2], dimz = grid.dims[3], overlaps = (2, 2, 2), halowidths = (1, 1, 1), reorder = 0, grid.comm, quiet = true,
)

# The arrays of a preconditioner built without the ranks lack the coarse global grids
function validate_ranks(state::BPXState)
    isnothing(state.grid) == isnothing(rank_grid()) ||
        throw(ArgumentError("the `BPX` preconditioner was created for another global grid; call `DYREL` after `init_global_grid`"))
    return nothing
end

exchange_level!(::BPXLevel{<:Any, <:Any, <:Any, Nothing}, A...) = nothing
function exchange_level!(level::BPXLevel, A...)
    @synchronize
    update_overlap_halo!(A...; level.grid)
    return nothing
end

# λmax(M A) grows at most by the largest viscosity ratio
function limit_step!(state::BPXState, ctx, growth)
    (; iteration) = state
    iteration.dτ² = 4 * ctx.dyrel.CFL^2 / (iteration.λmax * max(growth, 1))
    return nothing
end

## 1D tables

# Tables between a grid with `N` local cells per axis and the one above, whose face arrays have the sizes
# `extents`. Entry `c` of a pair belongs to velocity component `c` and holds the tables along each axis. A
# component sits on faces along its own axis and on cells along the others. Row `i` of a table belongs to face,
# cell or vertex `i`, but to array index `i` in `prolongation`, which also interpolates to the halo. A
# periodic axis has `N` faces with an unknown, a nonperiodic one `N - 1`.
function bpx_tables(A, N::NTuple{D, Integer}, extents, periodic) where {D}
    T = eltype(A)
    table(W, m) = similar(A, NTuple{W, Tuple{Int, T}}, m)
    faces = N .- 1 .+ periodic
    components(face, cell) = ntuple(c -> ntuple(d -> d == c ? table(face, faces[d]) : table(cell, N[d]), Val(D)), Val(D))
    energies(face, cell) = (; normal = components(face[1], cell[1]), shear = components(face[2], cell[2]))
    return (;
        restriction = components(4, 5),
        prolongation = map(extent -> map(m -> table(2, m), extent), extents),
        cell_mean = table.(3, N),
        vertex_mean = table.(4, N .+ 1),
        diagonal = energies((2, 1), (1, 2)),
        galerkin = energies((5, 4), (5, 6)),
    )
end

# Sides at the lower and the upper end of each axis
wall_sides(::Val{2}) = (:left, :right), (:bot, :top)
wall_sides(::Val{3}) = (:left, :right), (:front, :back), (:bot, :top)

function set_tables!(state::BPXState{N}, grid, flow_bcs) where {N}
    (; free_slip, no_slip) = flow_bcs
    # ghost value of a tangential velocity over its neighbor
    ghost(side) = Int(free_slip[side]) - Int(no_slip[side])
    ghosts = map(sides -> map(ghost, sides), wall_sides(Val(N)))
    xvi = ntuple(d -> global_vertices(state.grid, grid.xvi[d], d), Val(N))
    fine = (; state.R, state.normal, offset = rank_offset(state.grid, Val(N)))
    for level in state.levels
        offset = rank_offset(level.grid, Val(N))
        set_level_tables!(level, fine, map(axis_rows, xvi, ghosts, state.periodic), offset)
        fine = (; R = level.r, level.normal, offset)
        xvi = map(coarse_vertices, xvi)
    end
    return nothing
end

# Vertices of the global grid along axis `d`, from those of the ranks
global_vertices(::Nothing, x, d) = collect(Array(x))
function global_vertices(grid, x, d)
    x_g = fill(typemin(eltype(x)), grid.nxyz_g[d] + 1)
    x_g[rank_offset(grid, Val(3))[d] .+ eachindex(x)] .= Array(x)
    return MPI.Allreduce!(x_g, MPI.MAX, grid.comm)
end

# `fine` holds the arrays of the grid above
function set_level_tables!(level::BPXLevel{N}, fine, rows, offset) where {N}
    (; r, normal, tables) = level
    # the rows of `axis_rows` assume one layer in front of the first cell
    extra = coefficient_layers(Val(N)) - 1
    for axis in 1:N
        x, at, above, remote = rows[axis], offset[axis], fine.offset[axis], has_upper_neighbor(level.grid, Val(N))[axis]
        from_fine!(table, rows, width) = set_table!(table, rows, at, above - extra, width, remote)
        from_level!(table, rows, width) = set_table!(table, rows, at, at - extra, width, remote)
        fine_cells, cells = size(fine.normal, axis), size(normal, axis)
        # vertices 0 to n + 2 for n cells
        fine_vertices, vertices = fine_cells + 1 - extra, cells + 1 - extra
        from_fine!(tables.cell_mean[axis], x.cell_mean, fine_cells)
        from_fine!(tables.vertex_mean[axis], x.vertex_mean, fine_vertices)
        for c in 1:N
            face = c == axis
            set_table!(tables.prolongation[c][axis], face ? x.face_parents : x.cell_parents, above - 1, at, size(r[c], axis), false)
            set_table!(tables.restriction[c][axis], face ? x.face_children : x.cell_children, at, above, size(fine.R[c], axis), remote)
            from_level!(tables.diagonal.normal[c][axis], face ? x.face_stiffness : x.cell_mass, cells)
            from_level!(tables.diagonal.shear[c][axis], face ? x.face_mass : x.cell_stiffness, vertices)
            from_fine!(tables.galerkin.normal[c][axis], face ? x.face_galerkin_stiffness : x.cell_galerkin_mass, fine_cells)
            from_fine!(tables.galerkin.shear[c][axis], face ? x.face_galerkin_mass : x.cell_galerkin_stiffness, fine_vertices)
        end
    end
    return nothing
end

# Copies the global rows `offset + i` to the rows `i` of `table`, padded with zero weights. The rows index
# the global array; a rank holds its entries `above + 1` to `above + width`. Rows outside the domain are empty.
# The last row of a rank can need more entries if there is a rank above (`remote`), which then supplies it.
function set_table!(table::AbstractVector{NTuple{W, P}}, rows, offset, above, width, remote) where {W, P}
    local_rows = map(eachindex(table)) do i
        row = map(((k, w),) -> (k - above, w), get(rows, offset + i, eltype(rows)()))
        length(row) ≤ W || error("a transfer stencil of the `BPX` preconditioner has more than $W entries")
        held = all(((k, _),) -> 1 ≤ k ≤ width, row)
        held || (remote && i == lastindex(table)) || error("a stencil of the `BPX` preconditioner reads entries that no exchange supplies")
        ntuple(k -> P(held && k ≤ length(row) ? row[k] : (1, 0)), Val(W))
    end
    copyto!(table, local_rows)
    return nothing
end

centers(x) = (x[1:(end - 1)] .+ x[2:end]) ./ 2
# distances between neighboring centers, with the ghost cells mirrored at the walls
dual_widths(x) = [x[2] - x[1]; diff(centers(x)); x[end] - x[end - 1]]
coarse_vertices(x) = [x[1:2:(end - 2)]; x[end]]

axis_rows(x, ghost, periodic::Bool) = periodic ? periodic_axis_rows(x) : axis_rows(x, ghost)

unit_rows(x, m) = [[(i, one(eltype(x)))] for i in 1:m]
shift_rows(rows) = map(row -> map(((i, w),) -> (i + 1, w), row), rows)
mass_rows(rows, width) = shift_rows(map(row -> map(((i, w),) -> (i, w^2 * width[i]), row), rows))

# Rows of all tables along an axis with the global vertices `x`. Face, cell and vertex `i` have the index
# `i + 1` in the arrays, which start one layer outside the domain. Vertex `i + 1` lies on interior face `i`.
function axis_rows(x, ghost)
    X = coarse_vertices(x)
    n, N = length(x) - 1, length(X) - 1
    wall = (0, 0)
    face_parents = drop_walls(interpolate(x[2:n], X), 2:N)
    C = centers(X)
    cell_parents = fold_ghosts(interpolate(centers(x), [2X[1] - C[1]; C; 2X[end] - C[end]]), N, ghost)
    face_children, cell_children = transpose_rows(face_parents, N - 1), transpose_rows(cell_parents, N)
    unit(m) = unit_rows(x, m)
    shift, mass = shift_rows, mass_rows
    stiffness(rows, width, ghost) = shift(map(row -> gradient_energy(row, width, ghost), rows))
    return (;
        face_parents = shift(face_parents), cell_parents = shift(cell_parents),
        face_children = shift(face_children), cell_children = shift(cell_children),
        cell_mean = shift(overlaps(x, X)), vertex_mean = shift(overlaps([x[1]; centers(x); x[end]], [X[1]; C; X[end]])),
        face_mass = mass(shift(unit(N - 1)), dual_widths(X)), cell_mass = mass(unit(N), diff(X)),
        face_stiffness = stiffness(unit(N - 1), diff(X), wall), cell_stiffness = stiffness(unit(N), dual_widths(X), ghost),
        face_galerkin_mass = mass(shift(face_children), dual_widths(x)), cell_galerkin_mass = mass(cell_children, diff(x)),
        face_galerkin_stiffness = stiffness(face_children, diff(x), wall), cell_galerkin_stiffness = stiffness(cell_children, dual_widths(x), ghost),
    )
end

# Rows of all tables along a periodic axis, indexed as in `axis_rows`. Face `i` lies on vertex `i + 1`; the
# last face is the seam, which is also vertex 1. Gaps between nodes wrap across the seam.
function periodic_axis_rows(x)
    X = coarse_vertices(x)
    n, N = length(x) - 1, length(X) - 1
    L = x[end] - x[1]
    C = centers(X)
    # coarse vertex 1 is the seam face `N`; interpolation node 1 is cell `N` and node `N + 2` cell 1
    face_parents = map(row -> [(K == 1 ? N : K - 1, w) for (K, w) in row if !iszero(w)], interpolate(x[2:end], X))
    cell_parents = map(row -> [(K == 1 ? N : K == N + 2 ? 1 : K - 1, w) for (K, w) in row if !iszero(w)], interpolate(centers(x), [C[end] - L; C; C[1] + L]))
    face_children, cell_children = transpose_rows(face_parents, N), transpose_rows(cell_parents, N)
    unit(m) = unit_rows(x, m)
    shift, mass = shift_rows, mass_rows
    # a face gap is the cell between two faces; a cell gap is the vertex between two cells, the seam vertex last
    face_gap(s, m) = s
    cell_gap(s, m) = s == 1 ? m + 1 : s
    # `m` nodes carry the values of the rows
    stiffness(rows, width, gap, m) = shift(map(row -> periodic_gradient_energy(row, width, gap, m), rows))
    return (;
        face_parents = shift(face_parents), cell_parents = shift(cell_parents),
        face_children = shift(face_children), cell_children = shift(cell_children),
        cell_mean = shift(overlaps(x, X)), vertex_mean = shift(periodic_vertex_mean(x, X)),
        face_mass = mass(shift(unit(N)), periodic_dual_widths(X)), cell_mass = mass(unit(N), diff(X)),
        face_stiffness = stiffness(unit(N), diff(X), face_gap, N), cell_stiffness = stiffness(unit(N), periodic_dual_widths(X), cell_gap, N),
        face_galerkin_mass = mass(shift(face_children), periodic_dual_widths(x)), cell_galerkin_mass = mass(cell_children, diff(x)),
        face_galerkin_stiffness = stiffness(face_children, diff(x), face_gap, n), cell_galerkin_stiffness = stiffness(cell_children, periodic_dual_widths(x), cell_gap, n),
    )
end

# distances between neighboring centers along a periodic axis; the first and the last span the seam
periodic_dual_widths(x) = (seam = (x[2] - x[1] + x[end] - x[end - 1]) / 2; [seam; diff(centers(x)); seam])

# `overlaps` for the control volumes of the vertices, the two halves at the seam joined into the volume of
# the seam vertex, which is the first and the last vertex on every grid
function periodic_vertex_mean(x, X)
    rows = overlaps([x[1]; centers(x); x[end]], [X[1]; centers(X); X[end]])
    n = length(x) - 1
    first_half, last_half = (X[2] - X[1]) / 2, (X[end] - X[end - 1]) / 2
    seam = Dict{Int, eltype(x)}()
    for (row, width) in ((rows[1], first_half), (rows[end], last_half)), (i, w) in row
        k = i == 1 ? n + 1 : i
        seam[k] = get(seam, k, zero(w)) + w * width / (first_half + last_half)
    end
    rows[1] = rows[end] = sort!([(k, w) for (k, w) in seam])
    return rows
end

# `gradient_energy` on the `m` nodes of a periodic axis. Gap `s` lies between the nodes `s - 1` and `s`, gap 1
# between node `m` and node 1; `gap(s, m)` is its index in `width` and in the result.
function periodic_gradient_energy(row, width, gap, m)
    value(i) = sum(w for (k, w) in row if k == i; init = zero(eltype(width)))
    gaps = sort!(unique!([s for (k, _) in row for s in (k, k == m ? 1 : k + 1)]))
    return map(gaps) do s
        g = gap(s, m)
        (g, (value(s) - value(s == 1 ? m : s - 1))^2 / width[g])
    end
end

# Weights of linear interpolation from the nodes `X` to the points `y`
function interpolate(y, X)
    return map(y) do p
        K = clamp(searchsortedlast(X, p), 1, length(X) - 1)
        w = (p - X[K]) / (X[K + 1] - X[K])
        [(K, 1 - w), (K + 1, w)]
    end
end

# Keeps the nodes in `inner`, renumbered from 1: the velocity vanishes on the walls
drop_walls(rows, inner) = map(row -> [(K - first(inner) + 1, w) for (K, w) in row if K in inner && !iszero(w)], rows)

# Nodes 1 and N + 2 are the ghosts of the coarse cells 1 and N
function fold_ghosts(rows, N, ghost)
    return map(rows) do row
        folded = eltype(row)[]
        for (K, w) in row
            I = clamp(K - 1, 1, N)
            weight = K == 1 ? ghost[1] * w : K == N + 2 ? ghost[2] * w : w
            if !isempty(folded) && first(last(folded)) == I
                folded[end] = (I, last(last(folded)) + weight)
            elseif !iszero(weight)
                push!(folded, (I, weight))
            end
        end
        folded
    end
end

function transpose_rows(rows, N)
    columns = [eltype(eltype(rows))[] for _ in 1:N]
    for (i, row) in enumerate(rows), (K, w) in row
        push!(columns[K], (i, w))
    end
    return columns
end

# Mean over the intervals between the coarse edges `E` of values on the intervals between `e`
function overlaps(e, E)
    return map(1:(length(E) - 1)) do K
        candidates = max(searchsortedlast(e, E[K]), 1):(min(searchsortedfirst(e, E[K + 1]), length(e)) - 1)
        [(i, (min(e[i + 1], E[K + 1]) - max(e[i], E[K])) / (E[K + 1] - E[K])) for i in candidates if min(e[i + 1], E[K + 1]) > max(e[i], E[K])]
    end
end

# Squared jumps of the nodal values `row` over the gaps between nodes, divided by the gap width. Gap `s`
# lies between the nodes `s - 1` and `s`. `ghost` is the value behind a wall over that before it.
function gradient_energy(row, width, ghost)
    value(i) = sum(w for (k, w) in row if k == i; init = zero(eltype(width)))
    return map(first(first(row)):(first(last(row)) + 1)) do s
        jump² = s == 1 ? (1 - ghost[1]) * value(1)^2 : s == length(width) ? (1 - ghost[2]) * value(s - 1)^2 : (value(s) - value(s - 1))^2
        (s, jump² / width[s])
    end
end

# Σ wx wy A[i, j] over the pairs (i, wx) and (j, wy)
Base.@propagate_inbounds @inline table_sum(A, x, y) = weighted_sum((i, j) -> A[i, j], eltype(A), x, y)
Base.@propagate_inbounds @inline function weighted_sum(f::F, ::Type{T}, x, y) where {F, T}
    total = zero(T)
    for (j, wy) in y
        row = zero(T)
        for (i, wx) in x
            row = muladd(wx, f(i, j), row)
        end
        total = muladd(wy, row, total)
    end
    return total
end

## Build

function build!(state::BPXState{2}, ctx)
    (; stokes, ϕ, air_phase, dyrel, fields, rheology, phase_ratios, grid, flow_bcs, dt, dirichlet) = ctx
    (; R, d, normal, shear, coupling, levels, η_build) = state
    (; di) = grid
    ni = size(stokes.P)
    η = (stokes.viscosity.η, stokes.viscosity.ηv)
    set_tables!(state, grid, flow_bcs)
    momentum_diagonal!(ctx)
    nblocks, nthreads = thread_blocks(ni)
    # rows without an unknown keep an infinite diagonal, hence a zero inverse
    foreach(A -> fill!(A, Inf), d)
    @parallel (@idx ni) nblocks nthreads fsai_diagonal!(d, fields.D, fields.λmaxV, ϕ, di.center, di.vertex, dirichlet)
    foreach(A -> A .= inv.(A), d)
    # cut cells and vertices in the outermost layers of a rank depend on fractions that only its neighbor holds
    update_overlap_halo_synced!(d...)
    nblocks, nthreads = thread_blocks(ni .+ 1)
    @parallel (@idx ni .+ 1) nblocks nthreads bpx_coefficients!(
        normal, coupling, shear, η..., dyrel.γ_eff, ϕ, air_phase, phase_ratios.center, phase_ratios.vertex, rheology, dt,
    )
    update_overlap_halo_synced!(normal, coupling, shear)
    fractions = active_fractions(ϕ, ni)
    # `R` and the arrays `r` of the levels are free: they hold the part of the diagonal that the coefficients miss
    foreach(A -> fill!(A, 0), R)
    @parallel (@idx ni) bpx_extra_diagonal!(
        R, d, normal, shear, stabilization(ctx)..., ϕ, di.center, di.vertex, di.velocity,
        has_lower_neighbor(state.grid, Val(2)) .| state.periodic, has_upper_neighbor(state.grid, Val(2)) .| state.periodic, state.periodic,
    )
    update_overlap_halo_synced!(R...)
    for level in levels
        n = size(level.normal) .- 2
        (; cell_mean, vertex_mean, diagonal, galerkin) = level.tables
        nblocks, nthreads = thread_blocks(n .+ 1)
        @parallel (@idx n .+ 1) nblocks nthreads bpx_coarsen!(level.normal, level.shear, normal, shear, fractions, cell_mean, vertex_mean)
        exchange_level!(level, level.normal, level.shear)
        nblocks, nthreads = thread_blocks(n)
        @parallel (@idx n) nblocks nthreads bpx_diagonal!(level.d, level.r, level.normal, level.shear, diagonal, R, normal, shear, galerkin, level.tables.restriction)
        exchange_level!(level, level.d..., level.r...)
        (; normal, shear) = level
        R = level.r
        # the coarse coefficients are averages over the rock
        fractions = nothing
    end
    foreach(copyto!, η_build, η)
    return add_surface_shift!(state, ctx, largest_eigenvalue!(state, ctx))
end

@inline cell_part(::Nothing, i, j) = true
Base.@propagate_inbounds @inline cell_part(ϕ, i, j) = isvalid_c(ϕ, i, j) * ϕ.center[i, j]
@inline vertex_part(::Nothing, i, j) = true
Base.@propagate_inbounds @inline vertex_part(ϕ, i, j) = isvalid_v(ϕ, i, j) * ϕ.vertex[i, j]

# Coefficients of the normal stress, `σxx = normal ∂x(Vx) + coupling ∂y(Vy)`, and of the shear stress,
# times the rock fraction. The penalty carries the fraction twice, as in the solver.
@parallel_indices (i, j) function bpx_coefficients!(
        normal::AbstractArray{T, 2}, coupling, shear, η, ηv, γ_eff, ϕ, air_phase, phase_center, phase_vertex, rheology, dt
    ) where {T}
    @inbounds begin
        if i ≤ size(η, 1) && j ≤ size(η, 2)
            part = cell_part(ϕ, i, j)
            ηve = part * weighted_viscosity(nothing, η, phase_center, air_phase, rheology, dt, i, j)
            γ = part * penalty(γ_eff, ϕ, i, j)
            normal[i + 1, j + 1] = γ + T(4) / T(3) * ηve
            coupling[i + 1, j + 1] = γ - T(2) / T(3) * ηve
        end
        shear[i + 1, j + 1] = vertex_part(ϕ, i, j) * weighted_viscosity(nothing, ηv, phase_vertex, air_phase, rheology, dt, i, j)
    end
    return nothing
end

# Volume in which a coefficient acts: the rock on the fine grid, whole active cells on a coarse one
Base.@propagate_inbounds @inline active_cell_part(::Nothing, normal, i, j) = !iszero(normal[i, j])
Base.@propagate_inbounds @inline active_cell_part(fractions, normal, i, j) = fractions[1][i, j]
Base.@propagate_inbounds @inline active_vertex_part(::Nothing, shear, i, j) = !iszero(shear[i, j])
Base.@propagate_inbounds @inline active_vertex_part(fractions, shear, i, j) = fractions[2][i, j]

# Rock fractions of the active cells and vertices, stored like the coefficients
active_fractions(::Nothing, ::NTuple{2, Integer}) = nothing
function active_fractions(ϕ, ni::NTuple{2, Integer})
    fractions = coefficients(ni)
    @parallel (@idx ni .+ 1) bpx_fractions!(fractions..., ϕ)
    update_overlap_halo_synced!(fractions...)
    return fractions
end

@parallel_indices (i, j) function bpx_fractions!(center, vertex, ϕ)
    @inbounds begin
        if i ≤ size(ϕ.center, 1) && j ≤ size(ϕ.center, 2)
            center[i + 1, j + 1] = cell_part(ϕ, i, j)
        end
        vertex[i + 1, j + 1] = vertex_part(ϕ, i, j)
    end
    return nothing
end

# Arithmetic means over the active part of a coarse cell and of the control volume of a coarse vertex
@parallel_indices (i, j) function bpx_coarsen!(normal_c::AbstractArray{T, 2}, shear_c, normal, shear, fractions, cell_mean, vertex_mean) where {T}
    @inbounds begin
        if i ≤ length(cell_mean[1]) && j ≤ length(cell_mean[2])
            x, y = cell_mean[1][i], cell_mean[2][j]
            part = weighted_sum((a, b) -> active_cell_part(fractions, normal, a, b), T, x, y)
            normal_c[i + 1, j + 1] = iszero(part) ? zero(T) : table_sum(normal, x, y) / part
        end
        x, y = vertex_mean[1][i], vertex_mean[2][j]
        part = weighted_sum((a, b) -> active_vertex_part(fractions, shear, a, b), T, x, y)
        shear_c[i + 1, j + 1] = iszero(part) ? zero(T) : table_sum(shear, x, y) / part
    end
    return nothing
end

# Energy of the velocity whose squared values and jumps are in `tables`
Base.@propagate_inbounds @inline energy(normal, shear, tables, c, i, j) =
    table_sum(normal, tables.normal[c][1][i], tables.normal[c][2][j]) + table_sum(shear, tables.shear[c][1][i], tables.shear[c][2][j])

# Density and time step of the free-surface stabilization
stabilization(ctx) = (iszero(ctx.free_surface) ? nothing : last(ctx.ρg), ctx.dt * ctx.free_surface)

# Part of the diagonal of `S A` that the coefficients of a level miss: the vertical part of the stabilization,
# and the links to rows without an unknown inside the domain, e.g. those of an interior Dirichlet condition.
# The velocity vanishes there, but the interpolation from a coarse grid does not. Cutting it off adds at most
# the stiffness `k` of a link times the squared velocity on its other end to the energy. `lower` and `upper`
# mark the sides with entries beyond them: a neighboring rank or the wrap of a periodic axis.
@parallel_indices (i, j) function bpx_extra_diagonal!(
        extra::NTuple{2, AbstractArray{T, 2}}, d, normal, shear, ρgy, θdt, ϕ, di_center, di_vertex, di_velocity, lower, upper, periodic
    ) where {T}
    I, J = i + 1, j + 1
    nx, ny = size(normal) .- 2
    IW, IE = prev_row(I, nx, periodic[1]), next_row(I, nx, periodic[1])
    JS, JN = prev_row(J, ny, periodic[2]), next_row(J, ny, periodic[2])
    # the walls are part of the coarse grids
    Base.@propagate_inbounds @inline function link(k, c, I, J)
        inside = all(map((K, n, low, up) -> (low ? 1 : 2) ≤ K ≤ (up ? n : n - 1), (I, J), size(d[c]), lower, upper))
        return inside && iszero(d[c][I, J]) ? k : zero(T)
    end
    @inbounds begin
        if holds_row(d[1], 1, periodic, I, J) && !iszero(d[1][I, J])
            dx, dy = @dx(di_center, i), @dy(di_vertex, j)
            extra[1][I, J] =
                link(normal[I, J] * dy / @dx(di_vertex, i), 1, IW, J) + link(normal[IE, J] * dy / @dx(di_vertex, IE - 1), 1, IE, J) +
                link(shear[I + 1, J] * dx / @dy(di_velocity[1], j), 1, I, JS) + link(shear[I + 1, J + 1] * dx / @dy(di_velocity[1], j + 1), 1, I, JN)
        end
        if holds_row(d[2], 2, periodic, I, J) && !iszero(d[2][I, J])
            dx, dy = @dx(di_vertex, i), @dy(di_center, j)
            extra[2][I, J] = dx * dy * fssa_diagonal_y(ρgy, i, j, inv(dy), θdt, ϕ) +
                link(shear[I, J + 1] * dy / @dx(di_velocity[2], i), 2, IW, J) + link(shear[I + 1, J + 1] * dy / @dx(di_velocity[2], i + 1), 2, IE, J) +
                link(normal[I, J] * dx / @dy(di_vertex, j), 2, I, JS) + link(normal[I, JN] * dx / @dy(di_vertex, JN - 1), 2, I, JN)
        end
    end
    return nothing
end

# Whether entry (I, J) of the velocity-shaped array `A` of component `c` holds a momentum row: not on the
# outermost entries, except for the seam, which is the last face along a periodic axis
Base.@propagate_inbounds @inline holds_row(A, c, periodic, I, J) =
    I < size(A, 1) + (c == 1 && periodic[1]) && J < size(A, 2) + (c == 2 && periodic[2])

# Inverse diagonal of a level, and in `extra_c` its part `Σ P extra` that the coefficients miss. The weights are
# not squared: `Σ P extra` bounds the energy `Σ extra (P e)²` of a coarse basis vector `e` on every level, as
# `v² ≤ Σ w V²` for an interpolated `v = Σ w V`. With `P²`, repeated coarsening loses most of it. The bound
# needs `extra ≥ 0`, which holds because `fssa_gradient` clips the density gradient to the stabilizing sign.
# A row between two cells without rock gets no correction. Its interpolation can still reach active rows of the
# fine grid, but the coefficients of the level and of the one above miss part of their stiffness, so the
# diagonal, `D_extra` included, could be far below that of `Pᵀ A P` and λmax(M A) unbounded.
@parallel_indices (i, j) function bpx_diagonal!(
        d::NTuple{2, AbstractArray{T, 2}}, extra_c, normal_c, shear_c, diagonal, extra, normal, shear, galerkin, restriction
    ) where {T}
    ntuple(Val(2)) do c
        @inline
        @inbounds if i ≤ length(restriction[c][1]) && j ≤ length(restriction[c][2])
            x, y = map(row -> map(((k, w),) -> (k, w^2), row), (restriction[c][1][i], restriction[c][2][j]))
            D_extra = table_sum(extra[c], restriction[c][1][i], restriction[c][2][j])
            extra_c[c][i + 1, j + 1] = D_extra
            D = max(
                D_extra + energy(normal_c, shear_c, diagonal, c, i, j),
                T(GALERKIN_CAP) * (D_extra + energy(normal, shear, galerkin, c, i, j)),
            )
            in_rock = !iszero(table_sum(normal_c, diagonal.normal[c][1][i], diagonal.normal[c][2][j]))
            d[c][i + 1, j + 1] = in_rock ? inv(D) : zero(T)
        end
    end
    return nothing
end

## Application

# `Σ_ℓ P_ℓ C_ℓ P_ℓᵀ R` without its last prolongation: the coarse velocity and the tables that
# interpolate it to the fine grid. Overwrites the arrays `r` of the levels.
coarse_correction!(state::BPXState{<:Any, <:Any, <:Any, <:Any, Tuple{}}) = nothing, nothing
function coarse_correction!(state::BPXState)
    (; levels, R) = state
    for level in levels
        restrict_residual!(level, R)
        R = level.r
    end
    prolong_correction!(last(levels), nothing, nothing)
    for l in (length(levels) - 1):-1:1
        prolong_correction!(levels[l], levels[l + 1].r, levels[l + 1].tables.prolongation)
    end
    return first(levels).r, first(levels).tables.prolongation
end

# r = Pᵀ R, with `R` the residual of the level above. It must vanish in rows without an unknown, as the
# residual kernels of the solvers ensure.
function restrict_residual!(level::BPXLevel, R)
    @parallel_async (@idx cell_counts(level.normal)) bpx_restrict!(level.r, R, level.tables.restriction)
    exchange_level!(level, level.r...)
    return nothing
end

# r = C r + P z on all entries, halo included, with `z` the velocity of the level below
function prolong_correction!(level::BPXLevel, z, prolongation)
    @parallel_async (@idx cell_counts(level.normal) .+ 2) bpx_prolong!(level.r, level.d, z, prolongation)
    return nothing
end

@parallel_indices (i, j) function bpx_restrict!(r::NTuple{2, Any}, R, restriction)
    ntuple(Val(2)) do c
        @inline
        x, y = restriction[c]
        @inbounds if i ≤ length(x) && j ≤ length(y)
            r[c][i + 1, j + 1] = table_sum(R[c], x[i], y[j])
        end
    end
    return nothing
end

@inline interpolated(::Nothing, prolongation, c, i, j) = false
Base.@propagate_inbounds @inline interpolated(z, prolongation, c, i, j) = table_sum(z[c], prolongation[c][1][i], prolongation[c][2][j])

@parallel_indices (i, j) function bpx_prolong!(r::NTuple{2, Any}, d, z, prolongation)
    ntuple(Val(2)) do c
        @inline
        @inbounds if i ≤ size(r[c], 1) && j ≤ size(r[c], 2)
            r[c][i, j] = d[c][i, j] * r[c][i, j] + interpolated(z, prolongation, c, i, j)
        end
    end
    return nothing
end

function update!(state::BPXState, V, dVdτ, m, β, dirichlet)
    (; R, d, η_build) = state
    z, prolongation = coarse_correction!(state)
    @parallel_async (@idx size(η_build[1])) bpx_update_V!(V, dVdτ, R, d, z, prolongation, m, β, dirichlet)
    return nothing
end

# dVdτ = m dVdτ + d R + P z, V += β dVdτ. Rows without an unknown have `d = 0`.
@parallel_indices (i, j) function bpx_update_V!(V::NTuple{2, Any}, dVdτ, R, d, z, prolongation, m, β, dirichlet)
    I, J = i + 1, j + 1
    ntuple(Val(2)) do c
        @inline
        @inbounds if i ≤ size(dVdτ[c], 1) && j ≤ size(dVdτ[c], 2)
            if iszero(d[c][I, J])
                isdirichlet(dirichlet[c], I, J) && apply_dirichlet!(V[c], dirichlet[c], I, J)
                dVdτ[c][i, j] = zero(eltype(dVdτ[c]))
            else
                v = m * dVdτ[c][i, j] + d[c][I, J] * R[c][I, J] + interpolated(z, prolongation, c, I, J)
                dVdτ[c][i, j] = v
                V[c][I, J] += β * v
            end
        end
    end
    return nothing
end

## Largest eigenvalue

# Upper estimate of λmax(M A) from Lanczos steps in the inner product of `M S⁻¹`: the largest Ritz value
# plus the last off-diagonal entry. Overwrites `state.R` and scratch arrays of the Jacobi iteration.
function largest_eigenvalue!(state::BPXState{N}, ctx) where {N}
    (; R, d, z, periodic) = state
    (; fields) = ctx
    r, y = momentum_views(R, periodic), momentum_views(z, periodic)
    # nodes in the overlap count once
    owned = map(owned_cells, r)
    inner(a, b) = sum(map(dot_mpi, a, b, owned))
    q, q_old = fields.dτV, fields.dV
    foreach(A -> fill!(A, 0), (R..., q...))
    # a rough vector: the largest eigenvalues belong to oscillating velocities
    @parallel (@idx size(ctx.stokes.P)) bpx_start_vector!(R, d, rank_offset(state.grid, Val(N)), periodic)
    apply_preconditioner!(z, state)
    β = sqrt(inner(r, y))
    a, b = typeof(β)[], typeof(β)[]
    for _ in 1:LANCZOS_STEPS
        foreach(copyto!, q_old, q)
        foreach((q, r) -> (@. q = r / β), q, r)
        foreach(y -> (@. y /= β), y)
        apply_operator!(R, state, ctx, z)
        α = inner(r, y)
        foreach((r, q, q_old) -> (@. r -= α * q + β * q_old), r, q, q_old)
        apply_preconditioner!(z, state)
        β = sqrt(inner(r, y))
        push!(a, α)
        push!(b, β)
        # the Krylov space is complete
        iszero(β) && break
    end
    λ = all(isfinite, a) && all(isfinite, b) ? maximum(eigvals(SymTridiagonal(a, b[1:(end - 1)]))) + last(b) : oftype(β, NaN)
    λ > 0 || error("invalid largest eigenvalue $λ of the momentum operator with the `BPX` preconditioner; the viscosity must be finite and positive")
    return λ
end

# Momentum rows of velocity-shaped arrays, the seam of a periodic axis included
momentum_views(A::NTuple{N, Any}, periodic) where {N} = ntuple(Val(N)) do c
    view(A[c], ntuple(d -> 2:(size(A[c], d) - 1 + (c == d && periodic[d])), Val(N))...)
end

# The values follow the global index, so they do not depend on the ranks
@parallel_indices (i, j) function bpx_start_vector!(R::NTuple{2, AbstractArray{T}}, d, offset, periodic) where {T}
    I, J = i + 1, j + 1
    ntuple(Val(2)) do c
        @inline
        @inbounds if holds_row(d[c], c, periodic, I, J) && !iszero(d[c][I, J])
            x = sin(T(12.9898) * (i + offset[1]) + T(78.233) * (j + offset[2]) + T(37.719) * c) * T(43758.5453)
            R[c][I, J] = (x - floor(x) - T(0.5)) / sqrt(d[c][I, J])
        end
    end
    return nothing
end

# z = M S⁻¹ R. Overwrites the halo of `R`.
function apply_preconditioner!(z, state::BPXState)
    (; R, d, η_build, periodic) = state
    update_overlap_halo_synced!(R...)
    zc, prolongation = coarse_correction!(state)
    @parallel (@idx size(η_build[1])) bpx_apply!(z, R, d, zc, prolongation, periodic)
    return nothing
end

@parallel_indices (i, j) function bpx_apply!(z::NTuple{2, AbstractArray{T}}, R, d, zc, prolongation, periodic) where {T}
    I, J = i + 1, j + 1
    ntuple(Val(2)) do c
        @inline
        @inbounds if holds_row(d[c], c, periodic, I, J)
            z[c][I, J] = iszero(d[c][I, J]) ? zero(T) : d[c][I, J] * R[c][I, J] + interpolated(zc, prolongation, c, I, J)
        end
    end
    return nothing
end

# R = S A V for the viscoelastic operator without plasticity and without the horizontal part of the
# free-surface stabilization, which `add_surface_shift!` bounds. Overwrites the ghost and halo values of `V`.
function apply_operator!(R, state::BPXState{2}, ctx, V)
    (; d, normal, coupling, shear) = state
    (; ϕ, flow_bcs) = ctx
    (; di) = ctx.grid
    _flow_bcs!(flow_bcs, V)
    update_overlap_halo_synced!(V...)
    @parallel (@idx size(ctx.stokes.P)) bpx_operator!(R, V..., d, normal, coupling, shear, stabilization(ctx)..., ϕ, di.center, di.vertex, di.velocity, state.periodic)
    return nothing
end

@parallel_indices (i, j) function bpx_operator!(
        R::NTuple{2, AbstractArray{T}}, Vx, Vy, d, normal, coupling, shear, ρgy, θdt, ϕ, di_center, di_vertex, di_velocity, periodic
    ) where {T}
    Base.@propagate_inbounds @inline εxx(i, j) = (Vx[i + 1, j + 1] - Vx[i, j + 1]) / @dx(di_vertex, i)
    Base.@propagate_inbounds @inline εyy(i, j) = (Vy[i + 1, j + 1] - Vy[i + 1, j]) / @dy(di_vertex, j)
    Base.@propagate_inbounds @inline σxx(i, j) = normal[i + 1, j + 1] * εxx(i, j) + coupling[i + 1, j + 1] * εyy(i, j)
    Base.@propagate_inbounds @inline σyy(i, j) = coupling[i + 1, j + 1] * εxx(i, j) + normal[i + 1, j + 1] * εyy(i, j)
    Base.@propagate_inbounds @inline σxy(i, j) = shear[i + 1, j + 1] *
        ((Vx[i, j + 1] - Vx[i, j]) / @dy(di_velocity[1], j) + (Vy[i + 1, j] - Vy[i, j]) / @dx(di_velocity[2], i))

    I, J = i + 1, j + 1
    # cells after the face of the row, wrapped across a periodic seam; `_flow_bcs!` wraps the ghost values
    iE = next_row(I, size(normal, 1) - 2, periodic[1]) - 1
    jN = next_row(J, size(normal, 2) - 2, periodic[2]) - 1
    @inbounds begin
        if holds_row(Vx, 1, periodic, I, J)
            R[1][I, J] = iszero(d[1][I, J]) ? zero(T) :
                @dy(di_vertex, j) * (σxx(i, j) - σxx(iE, j)) + @dx(di_center, i) * (σxy(i + 1, j) - σxy(i + 1, j + 1))
        end
        if holds_row(Vy, 2, periodic, I, J)
            dx, dy = @dx(di_vertex, i), @dy(di_center, j)
            R[2][I, J] = iszero(d[2][I, J]) ? zero(T) :
                dx * (σyy(i, j) - σyy(i, jN)) + dy * (σxy(i, j + 1) - σxy(i + 1, j + 1)) +
                dx * dy * fssa_diagonal_y(ρgy, i, j, inv(dy), θdt, ϕ) * Vy[I, J]
        end
    end
    return nothing
end

## Horizontal part of the free-surface stabilization

# The operator is `A - E`, with `E` the horizontal part of the stabilization, which `λ` leaves out. Its
# eigenvalues `p + i q` satisfy `p ≤ λmax(M A) + δ` and `|q| ≤ δ`, with `δ = √(max(N k) max(N r)) / 2`,
# `N = M S⁻¹`, and `r` and `k` the absolute row and column sums of `S E`: `r` belongs to the rows of
# the vertical velocity and `k` to the columns of the horizontal ones. The bound needs an `N` that is symmetric, has no negative entries and does not
# couple the velocity components. Returns `λ + δ`. Overwrites `state.R` and `state.z`.
function add_surface_shift!(state::BPXState, ctx, λ)
    iszero(ctx.free_surface) && return λ
    (; R, d, z, periodic) = state
    (; di) = ctx.grid
    foreach(A -> fill!(A, 0), R)
    @parallel (@idx size(ctx.stokes.P)) bpx_surface_sums!(R, d, stabilization(ctx)..., ctx.ϕ, di.center, di.vertex, periodic)
    apply_preconditioner!(z, state)
    maxima = map(maximum_mpi, momentum_views(z, periodic))
    δ = sqrt(maximum(Base.front(maxima)) * last(maxima)) / 2
    δ ≤ SURFACE_SHIFT_LIMIT * λ || error("the horizontal part of the free-surface stabilization can shift the eigenvalues of the momentum operator by $δ with the `BPX` preconditioner, more than $SURFACE_SHIFT_LIMIT times the largest one, $λ; use a smaller time step `dt` or a smaller `free_surface`")
    return λ + δ
end

@parallel_indices (i, j) function bpx_surface_sums!(R::NTuple{2, Any}, d, ρgy, θdt, ϕ, di_center, di_vertex, periodic)
    I, J = i + 1, j + 1
    ny = size(ρgy, 2)
    @inbounds begin
        if holds_row(d[1], 1, periodic, I, J) && !iszero(d[1][I, J])
            ∂ρg = _fssa_face_gradient(ρgy, ϕ, di_center, inv, periodic[1], 1, (I, j))
            # the walls below the first and above the last cell row have no `Vy` row; a periodic seam has one
            below = j == 1 && !periodic[2] ? zero(∂ρg) : oftype(∂ρg, @dy(di_center, prev_row(J, ny, periodic[2]) - 1))
            above = j == ny && !periodic[2] ? zero(∂ρg) : oftype(∂ρg, @dy(di_center, j))
            R[1][I, J] = θdt * abs(∂ρg) * @dx(di_center, i) * (below + above) / 2
        end
        if holds_row(d[2], 2, periodic, I, J) && !iszero(d[2][I, J])
            R[2][I, J] = @dx(di_vertex, i) * @dy(di_center, j) * fssa_row_sum(θdt, ρgy, ϕ, di_center, (periodic[1],), (i, j))
        end
    end
    return nothing
end
