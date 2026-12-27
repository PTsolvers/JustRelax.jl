# BPX preconditioner of the 3D momentum operator; bpx.jl describes the levels, the tables and the drivers,
# which carry over with a third factor in every stencil.
#
# No shear viscosity is stored at the edges. The fine diagonal and the operator of the eigenvalue estimate
# evaluate that of the solver, `edge_viscosity`. The coarse diagonals take the harmonic mean of the four cells
# around an edge, `mean_viscosity`, on the fine grid too: a coarse row next to a rank boundary needs edges two
# layers beyond the cells of the rank, where the solver viscosity cannot be evaluated.
#
# The coefficient arrays have two layers more on each side, so that they hold the cells around those edges:
# cell (i, j, k) has the index (i + 2, j + 2, k + 2), and so has the vertex before it. The exchange fills the
# layers beyond a rank boundary and `extend_coefficients!` those beyond the domain.

velocity_arrays((nx, ny, nz)::NTuple{3, Integer}) =
    (@zeros(nx + 1, ny + 2, nz + 2), @zeros(nx + 2, ny + 1, nz + 2), @zeros(nx + 2, ny + 2, nz + 1))
face_arrays((nx, ny, nz)::NTuple{3, Integer}, (px, py, pz)) =
    (@zeros(nx + px, ny + 2, nz + 2), @zeros(nx + 2, ny + py, nz + 2), @zeros(nx + 2, ny + 2, nz + pz))
coefficients(ni::NTuple{3, Integer}) = (@zeros((ni .+ 4)...), @zeros((ni .+ 4)...))
fine_coefficients(ni::NTuple{3, Integer}) = (@zeros((ni .+ 4)...), nothing)
@inline coefficient_layers(::Val{3}) = 2

# Σ wx wy wz A[i, j, k] over the pairs (i, wx), (j, wy) and (k, wz)
Base.@propagate_inbounds @inline table_sum(A, x, y, z) = weighted_sum((i, j, k) -> A[i, j, k], eltype(A), x, y, z)
Base.@propagate_inbounds @inline function weighted_sum(f::F, ::Type{T}, x, y, z) where {F, T}
    total = zero(T)
    # pairs with a zero weight pad the tables, and their index is not valid for every `f`
    for (k, wz) in z
        iszero(wz) && continue
        for (j, wy) in y
            iszero(wy) && continue
            for (i, wx) in x
                iszero(wx) && continue
                total = muladd(wx * wy * wz, f(i, j, k), total)
            end
        end
    end
    return total
end

## Shear viscosity at the edges

# Shear viscosity of the solver times the rock fraction at an edge parallel to the axis of the `Val`: 1 for yz,
# 2 for xz and 3 for xy edges. Indices count one layer outside the domain. `s` holds the arguments of
# `_weighted_ηve_*`.
Base.@propagate_inbounds @inline edge_viscosity(s, periodic, ::Val{1}, i, j, k) =
    _weighted_ηve_yz(s.ϕ, s.η, s.phase_yz, s.air_phase, s.rheology, s.dt, size(s.η), periodic, i - 1, j - 1, k - 1)
Base.@propagate_inbounds @inline edge_viscosity(s, periodic, ::Val{2}, i, j, k) =
    _weighted_ηve_xz(s.ϕ, s.η, s.phase_xz, s.air_phase, s.rheology, s.dt, size(s.η), periodic, i - 1, j - 1, k - 1)
Base.@propagate_inbounds @inline edge_viscosity(s, periodic, ::Val{3}, i, j, k) =
    _weighted_ηve_xy(s.ϕ, s.η, s.phase_xy, s.air_phase, s.rheology, s.dt, size(s.η), periodic, i - 1, j - 1, k - 1)

fine_shear(ctx) = (;
    ctx.stokes.viscosity.η, ctx.ϕ, ctx.air_phase, phase_yz = ctx.phase_ratios.yz, phase_xz = ctx.phase_ratios.xz,
    phase_xy = ctx.phase_ratios.xy, ctx.rheology, ctx.dt,
)

# Shear viscosity of a cell: stored on a coarse grid, from the coefficients of the normal stress on the fine one
Base.@propagate_inbounds @inline cell_viscosity(shear, i, j, k) = shear[i, j, k]
Base.@propagate_inbounds @inline cell_viscosity((normal, coupling)::Tuple, i, j, k) = (normal[i, j, k] - coupling[i, j, k]) / 2

# Harmonic mean over the four cells around an edge, zero if one of them has no rock. Indices are those of the
# coefficient arrays.
Base.@propagate_inbounds @inline mean_viscosity(shear, ::Val{1}, i, j, k) =
    4 / (inv(cell_viscosity(shear, i, j - 1, k - 1)) + inv(cell_viscosity(shear, i, j, k - 1)) + inv(cell_viscosity(shear, i, j - 1, k)) + inv(cell_viscosity(shear, i, j, k)))
Base.@propagate_inbounds @inline mean_viscosity(shear, ::Val{2}, i, j, k) =
    4 / (inv(cell_viscosity(shear, i - 1, j, k - 1)) + inv(cell_viscosity(shear, i, j, k - 1)) + inv(cell_viscosity(shear, i - 1, j, k)) + inv(cell_viscosity(shear, i, j, k)))
Base.@propagate_inbounds @inline mean_viscosity(shear, ::Val{3}, i, j, k) =
    4 / (inv(cell_viscosity(shear, i - 1, j - 1, k)) + inv(cell_viscosity(shear, i, j - 1, k)) + inv(cell_viscosity(shear, i - 1, j, k)) + inv(cell_viscosity(shear, i, j, k)))

# Cells of the domain, all ranks included
global_cells(::Nothing, ni::NTuple{3, Integer}) = ni
global_cells(grid, ::NTuple{3, Integer}) = ntuple(d -> Int(grid.nxyz_g[d]), Val(3))

# Fills the entries of the coefficient arrays beyond the domain of `cells` global cells with those of the
# closest cell, or of the wrapped one along a periodic axis
function extend_coefficients!(A, B, offset, cells, periodic)
    @parallel (@idx size(A)) bpx_extend!(A, B, offset .- coefficient_layers(Val(3)), cells, periodic)
    return nothing
end

@parallel_indices (i, j, k) function bpx_extend!(A::AbstractArray{T, 3}, B, offset, cells, periodic) where {T}
    I = (i, j, k)
    source = map(_clamped_index, I .+ offset, cells, periodic) .- offset
    @inbounds if source != I
        A[i, j, k] = A[source...]
        B[i, j, k] = B[source...]
    end
    return nothing
end

## Build

function build!(state::BPXState{3}, ctx)
    (; stokes, ϕ, air_phase, dyrel, fields, rheology, phase_ratios, grid, flow_bcs, dt, dirichlet) = ctx
    (; R, d, normal, coupling, levels, η_build, periodic) = state
    (; di) = grid
    ni = size(stokes.P)
    nblocks, nthreads = thread_blocks(ni)
    set_tables!(state, grid, flow_bcs)
    momentum_diagonal!(ctx)
    # rows without an unknown keep an infinite diagonal, hence a zero inverse
    foreach(A -> fill!(A, Inf), d)
    @parallel (@idx ni) nblocks nthreads fsai_diagonal3D!(d, fields.D, fields.λmaxV, ϕ, di.center, di.vertex, values(dirichlet))
    foreach(A -> A .= inv.(A), d)
    # the edges on the outermost planes of a rank see the cells on one side only
    update_overlap_halo_synced!(d...)
    @parallel (@idx ni) nblocks nthreads bpx_coefficients!(normal, coupling, stokes.viscosity.η, dyrel.γ_eff, ϕ, air_phase, phase_ratios.center, rheology, dt)
    update_overlap_halo_synced!(normal, coupling)
    cells = global_cells(state.grid, ni)
    extend_coefficients!(normal, coupling, rank_offset(state.grid, Val(3)), cells, periodic)
    fractions = active_fractions(ϕ, ni)
    # `R` and the arrays `r` of the levels are free: they hold the part of the diagonal that the coefficients miss
    foreach(A -> fill!(A, 0), R)
    @parallel (@idx ni) nblocks nthreads bpx_extra_diagonal!(
        R, d, normal, fine_shear(ctx), stabilization(ctx)..., ϕ, di.center, di.vertex, di.velocity,
        has_lower_neighbor(state.grid, Val(3)) .| periodic, has_upper_neighbor(state.grid, Val(3)) .| periodic, periodic,
    )
    update_overlap_halo_synced!(R...)
    shear = (normal, coupling)
    for level in levels
        n = cell_counts(level.normal)
        (; cell_mean, diagonal, galerkin, restriction) = level.tables
        nblocks, nthreads = thread_blocks(n)
        @parallel (@idx n) nblocks nthreads bpx_coarsen!(level.normal, level.shear, normal, shear, fractions, cell_mean)
        exchange_level!(level, level.normal, level.shear)
        cells = cells .÷ 2
        extend_coefficients!(level.normal, level.shear, rank_offset(level.grid, Val(3)), cells, periodic)
        @parallel (@idx n) nblocks nthreads bpx_diagonal!(level.d, level.r, level.normal, level.shear, diagonal, R, normal, shear, galerkin, restriction)
        exchange_level!(level, level.d..., level.r...)
        (; normal, shear) = level
        R = level.r
        # the coarse coefficients are averages over the rock
        fractions = nothing
    end
    foreach(copyto!, η_build, (stokes.viscosity.η, stokes.viscosity.ηv))
    return add_surface_shift!(state, ctx, largest_eigenvalue!(state, ctx))
end

# Coefficients of the normal stress, `σxx = normal ∂x(Vx) + coupling (∂y(Vy) + ∂z(Vz))`, times the rock fraction
@parallel_indices (i, j, k) function bpx_coefficients!(
        normal::AbstractArray{T, 3}, coupling, η, γ_eff, ϕ, air_phase, phase_center, rheology, dt
    ) where {T}
    @inbounds begin
        ηve = _weighted_ηve_center(ϕ, η, phase_center, air_phase, rheology, dt, i, j, k)
        γ = _weighted_penalty(γ_eff, ϕ, i, j, k)
        normal[i + 2, j + 2, k + 2] = γ + T(4) / T(3) * ηve
        coupling[i + 2, j + 2, k + 2] = γ - T(2) / T(3) * ηve
    end
    return nothing
end

Base.@propagate_inbounds @inline active_cell_part(::Nothing, normal, i, j, k) = !iszero(normal[i, j, k])
Base.@propagate_inbounds @inline active_cell_part(fraction, normal, i, j, k) = fraction[i, j, k]

# Rock fraction of the active cells, stored like the coefficients
active_fractions(::Nothing, ::NTuple{3, Integer}) = nothing
function active_fractions(ϕ, ni::NTuple{3, Integer})
    fraction = @zeros((ni .+ 4)...)
    @parallel (@idx ni) bpx_fraction!(fraction, ϕ)
    update_overlap_halo_synced!(fraction)
    return fraction
end

@parallel_indices (i, j, k) function bpx_fraction!(fraction, ϕ)
    @inbounds fraction[i + 2, j + 2, k + 2] = isvalid_c(ϕ, i, j, k) * ϕ.center[i, j, k]
    return nothing
end

# Arithmetic means over the active part of a coarse cell
@parallel_indices (i, j, k) function bpx_coarsen!(normal_c::AbstractArray{T, 3}, shear_c, normal, shear, fractions, cell_mean) where {T}
    @inbounds begin
        x, y, z = cell_mean[1][i], cell_mean[2][j], cell_mean[3][k]
        part = weighted_sum((a, b, c) -> active_cell_part(fractions, normal, a, b, c), T, x, y, z)
        active = !iszero(part)
        normal_c[i + 2, j + 2, k + 2] = active ? table_sum(normal, x, y, z) / part : zero(T)
        shear_c[i + 2, j + 2, k + 2] = active ? weighted_sum((a, b, c) -> cell_viscosity(shear, a, b, c), T, x, y, z) / part : zero(T)
    end
    return nothing
end

# Stencil of the edges parallel to an axis: cell masses along it, and the tables of the shear stress across
@inline edge_tables(normal, shear, ::Val{1}) = normal[1], shear[2], shear[3]
@inline edge_tables(normal, shear, ::Val{2}) = shear[1], normal[2], shear[3]
@inline edge_tables(normal, shear, ::Val{3}) = shear[1], shear[2], normal[3]
# The edges on which the shear stress of a velocity component acts
@inline shear_edges(::Val{1}) = Val(2), Val(3)
@inline shear_edges(::Val{2}) = Val(1), Val(3)
@inline shear_edges(::Val{3}) = Val(1), Val(2)

# Energy of the velocity whose squared values and jumps are in `tables`
Base.@propagate_inbounds @inline function energy(normal, shear, tables, component::Val{C}, i, j, k) where {C}
    N, E = tables.normal[C], tables.shear[C]
    Base.@propagate_inbounds @inline function shear_energy(edge)
        x, y, z = edge_tables(N, E, edge)
        return weighted_sum((a, b, c) -> mean_viscosity(shear, edge, a, b, c), eltype(normal), x[i], y[j], z[k])
    end
    edge1, edge2 = shear_edges(component)
    return table_sum(normal, N[1][i], N[2][j], N[3][k]) + shear_energy(edge1) + shear_energy(edge2)
end

@inline fssa_diagonal_z(::Nothing, ϕ, di_center, θdt, i, j, k) = false
Base.@propagate_inbounds @inline fssa_diagonal_z(ρgz, ϕ, di_center, θdt, i, j, k) =
    -θdt * fssa_normal_gradient(ρgz, ϕ, inv(@dz(di_center, k)), (i, j, k))

# As in 2D: the vertical part of the stabilization and the links to rows without an unknown inside the domain
@parallel_indices (i, j, k) function bpx_extra_diagonal!(
        extra::NTuple{3, AbstractArray{T, 3}}, d, normal, shear, ρgz, θdt, ϕ, di_center, di_vertex, di_velocity, lower, upper, periodic
    ) where {T}
    I, J, K = i + 1, j + 1, k + 1
    nx, ny, nz = cell_counts(normal)
    IW, IE = prev_row(I, nx, periodic[1]), next_row(I, nx, periodic[1])
    JS, JN = prev_row(J, ny, periodic[2]), next_row(J, ny, periodic[2])
    KB, KF = prev_row(K, nz, periodic[3]), next_row(K, nz, periodic[3])
    # the walls are part of the coarse grids
    Base.@propagate_inbounds @inline function link(stiffness, c, I...)
        inside = all(map((m, n, low, up) -> (low ? 1 : 2) ≤ m ≤ (up ? n : n - 1), I, size(d[c]), lower, upper))
        return inside && iszero(d[c][I...]) ? stiffness : zero(T)
    end
    Base.@propagate_inbounds @inline ηyz(j, k) = edge_viscosity(shear, periodic, Val(1), I, j, k)
    Base.@propagate_inbounds @inline ηxz(i, k) = edge_viscosity(shear, periodic, Val(2), i, J, k)
    Base.@propagate_inbounds @inline ηxy(i, j) = edge_viscosity(shear, periodic, Val(3), i, j, K)
    @inbounds begin
        if holds_row(d[1], 1, periodic, I, J, K) && !iszero(d[1][I, J, K])
            dx, dy, dz = @dx(di_center, i), @dy(di_vertex, j), @dz(di_vertex, k)
            extra[1][I, J, K] =
                link(normal[I + 1, J + 1, K + 1] * dy * dz / @dx(di_vertex, i), 1, IW, J, K) + link(normal[IE + 1, J + 1, K + 1] * dy * dz / @dx(di_vertex, IE - 1), 1, IE, J, K) +
                link(ηxy(I + 1, J) * dx * dz / @dy(di_velocity[1], j), 1, I, JS, K) + link(ηxy(I + 1, J + 1) * dx * dz / @dy(di_velocity[1], j + 1), 1, I, JN, K) +
                link(ηxz(I + 1, K) * dx * dy / @dz(di_velocity[1], k), 1, I, J, KB) + link(ηxz(I + 1, K + 1) * dx * dy / @dz(di_velocity[1], k + 1), 1, I, J, KF)
        end
        if holds_row(d[2], 2, periodic, I, J, K) && !iszero(d[2][I, J, K])
            dx, dy, dz = @dx(di_vertex, i), @dy(di_center, j), @dz(di_vertex, k)
            extra[2][I, J, K] =
                link(ηxy(I, J + 1) * dy * dz / @dx(di_velocity[2], i), 2, IW, J, K) + link(ηxy(I + 1, J + 1) * dy * dz / @dx(di_velocity[2], i + 1), 2, IE, J, K) +
                link(normal[I + 1, J + 1, K + 1] * dx * dz / @dy(di_vertex, j), 2, I, JS, K) + link(normal[I + 1, JN + 1, K + 1] * dx * dz / @dy(di_vertex, JN - 1), 2, I, JN, K) +
                link(ηyz(J + 1, K) * dx * dy / @dz(di_velocity[2], k), 2, I, J, KB) + link(ηyz(J + 1, K + 1) * dx * dy / @dz(di_velocity[2], k + 1), 2, I, J, KF)
        end
        if holds_row(d[3], 3, periodic, I, J, K) && !iszero(d[3][I, J, K])
            dx, dy, dz = @dx(di_vertex, i), @dy(di_vertex, j), @dz(di_center, k)
            extra[3][I, J, K] = dx * dy * dz * fssa_diagonal_z(ρgz, ϕ, di_center, θdt, i, j, k) +
                link(ηxz(I, K + 1) * dy * dz / @dx(di_velocity[3], i), 3, IW, J, K) + link(ηxz(I + 1, K + 1) * dy * dz / @dx(di_velocity[3], i + 1), 3, IE, J, K) +
                link(ηyz(J, K + 1) * dx * dz / @dy(di_velocity[3], j), 3, I, JS, K) + link(ηyz(J + 1, K + 1) * dx * dz / @dy(di_velocity[3], j + 1), 3, I, JN, K) +
                link(normal[I + 1, J + 1, K + 1] * dx * dy / @dz(di_vertex, k), 3, I, J, KB) + link(normal[I + 1, J + 1, KF + 1] * dx * dy / @dz(di_vertex, KF - 1), 3, I, J, KF)
        end
    end
    return nothing
end

Base.@propagate_inbounds @inline holds_row(A, c, periodic, I, J, K) =
    holds_row(A, c, periodic, I, J) && K < size(A, 3) + (c == 3 && periodic[3])

# The 2D kernel explains the terms. The components are unrolled: their tables differ in type.
@parallel_indices (i, j, k) function bpx_diagonal!(
        d::NTuple{3, AbstractArray{T, 3}}, extra_c, normal_c, shear_c, diagonal, extra, normal, shear, galerkin, restriction
    ) where {T}
    @inbounds Base.Cartesian.@nexprs 3 m -> begin
        tx, ty, tz = restriction[m]
        if i ≤ length(tx) && j ≤ length(ty) && k ≤ length(tz)
            D_extra = table_sum(extra[m], tx[i], ty[j], tz[k])
            extra_c[m][i + 1, j + 1, k + 1] = D_extra
            nx, ny, nz = diagonal.normal[m]
            in_rock = !iszero(table_sum(normal_c, nx[i], ny[j], nz[k]))
            D = max(
                D_extra + energy(normal_c, shear_c, diagonal, Val(m), i, j, k),
                T(GALERKIN_CAP) * (D_extra + energy(normal, shear, galerkin, Val(m), i, j, k)),
            )
            d[m][i + 1, j + 1, k + 1] = in_rock ? inv(D) : zero(T)
        end
    end
    return nothing
end

## Application

@parallel_indices (i, j, k) function bpx_restrict!(r::NTuple{3, Any}, R, restriction)
    ntuple(Val(3)) do c
        @inline
        x, y, z = restriction[c]
        @inbounds if i ≤ length(x) && j ≤ length(y) && k ≤ length(z)
            r[c][i + 1, j + 1, k + 1] = table_sum(R[c], x[i], y[j], z[k])
        end
    end
    return nothing
end

@inline interpolated(::Nothing, prolongation, c, i, j, k) = false
Base.@propagate_inbounds @inline interpolated(z, prolongation, c, i, j, k) =
    table_sum(z[c], prolongation[c][1][i], prolongation[c][2][j], prolongation[c][3][k])

@parallel_indices (i, j, k) function bpx_prolong!(r::NTuple{3, Any}, d, z, prolongation)
    ntuple(Val(3)) do c
        @inline
        @inbounds if i ≤ size(r[c], 1) && j ≤ size(r[c], 2) && k ≤ size(r[c], 3)
            r[c][i, j, k] = d[c][i, j, k] * r[c][i, j, k] + interpolated(z, prolongation, c, i, j, k)
        end
    end
    return nothing
end

@parallel_indices (i, j, k) function bpx_update_V!(V::NTuple{3, Any}, dVdτ, R, d, z, prolongation, m, β, dirichlet)
    I, J, K = i + 1, j + 1, k + 1
    ntuple(Val(3)) do c
        @inline
        @inbounds if i ≤ size(dVdτ[c], 1) && j ≤ size(dVdτ[c], 2) && k ≤ size(dVdτ[c], 3)
            if iszero(d[c][I, J, K])
                isdirichlet(dirichlet[c], I, J, K) && apply_dirichlet!(V[c], dirichlet[c], I, J, K)
                dVdτ[c][i, j, k] = zero(eltype(dVdτ[c]))
            else
                v = m * dVdτ[c][i, j, k] + d[c][I, J, K] * R[c][I, J, K] + interpolated(z, prolongation, c, I, J, K)
                dVdτ[c][i, j, k] = v
                V[c][I, J, K] += β * v
            end
        end
    end
    return nothing
end

## Largest eigenvalue

@parallel_indices (i, j, k) function bpx_start_vector!(R::NTuple{3, AbstractArray{T}}, d, offset, periodic) where {T}
    I, J, K = i + 1, j + 1, k + 1
    ntuple(Val(3)) do c
        @inline
        @inbounds if holds_row(d[c], c, periodic, I, J, K) && !iszero(d[c][I, J, K])
            x = sin(T(12.9898) * (i + offset[1]) + T(78.233) * (j + offset[2]) + T(151.7182) * (k + offset[3]) + T(37.719) * c) * T(43758.5453)
            R[c][I, J, K] = (x - floor(x) - T(0.5)) / sqrt(d[c][I, J, K])
        end
    end
    return nothing
end

@parallel_indices (i, j, k) function bpx_apply!(z::NTuple{3, AbstractArray{T}}, R, d, zc, prolongation, periodic) where {T}
    I, J, K = i + 1, j + 1, k + 1
    ntuple(Val(3)) do c
        @inline
        @inbounds if holds_row(d[c], c, periodic, I, J, K)
            z[c][I, J, K] = iszero(d[c][I, J, K]) ? zero(T) : d[c][I, J, K] * R[c][I, J, K] + interpolated(zc, prolongation, c, I, J, K)
        end
    end
    return nothing
end

function apply_operator!(R, state::BPXState{3}, ctx, V)
    (; d, normal, coupling, periodic) = state
    (; ϕ, flow_bcs) = ctx
    (; di) = ctx.grid
    _flow_bcs!(flow_bcs, V)
    update_overlap_halo_synced!(V...)
    ni = size(ctx.stokes.P)
    nblocks, nthreads = thread_blocks(ni)
    @parallel (@idx ni) nblocks nthreads bpx_operator!(R, V..., d, normal, coupling, fine_shear(ctx), stabilization(ctx)..., ϕ, di.center, di.vertex, di.velocity, periodic)
    return nothing
end

@parallel_indices (i, j, k) function bpx_operator!(
        R::NTuple{3, AbstractArray{T}}, Vx, Vy, Vz, d, normal, coupling, shear, ρgz, θdt, ϕ, di_center, di_vertex, di_velocity, periodic
    ) where {T}
    # normal stress along axis `a` in cell (i, j, k)
    Base.@propagate_inbounds @inline function σ(a, i, j, k)
        ε = (
            (Vx[i + 1, j + 1, k + 1] - Vx[i, j + 1, k + 1]) / @dx(di_vertex, i),
            (Vy[i + 1, j + 1, k + 1] - Vy[i + 1, j, k + 1]) / @dy(di_vertex, j),
            (Vz[i + 1, j + 1, k + 1] - Vz[i + 1, j + 1, k]) / @dz(di_vertex, k),
        )
        c = coupling[i + 2, j + 2, k + 2]
        return (normal[i + 2, j + 2, k + 2] - c) * ε[a] + c * sum(ε)
    end
    Base.@propagate_inbounds @inline σyz(i, j, k) = edge_viscosity(shear, periodic, Val(1), i + 1, j + 1, k + 1) *
        ((Vy[i + 1, j, k + 1] - Vy[i + 1, j, k]) / @dz(di_velocity[2], k) + (Vz[i + 1, j + 1, k] - Vz[i + 1, j, k]) / @dy(di_velocity[3], j))
    Base.@propagate_inbounds @inline σxz(i, j, k) = edge_viscosity(shear, periodic, Val(2), i + 1, j + 1, k + 1) *
        ((Vx[i, j + 1, k + 1] - Vx[i, j + 1, k]) / @dz(di_velocity[1], k) + (Vz[i + 1, j + 1, k] - Vz[i, j + 1, k]) / @dx(di_velocity[3], i))
    Base.@propagate_inbounds @inline σxy(i, j, k) = edge_viscosity(shear, periodic, Val(3), i + 1, j + 1, k + 1) *
        ((Vx[i, j + 1, k + 1] - Vx[i, j, k + 1]) / @dy(di_velocity[1], j) + (Vy[i + 1, j, k + 1] - Vy[i, j, k + 1]) / @dx(di_velocity[2], i))

    I, J, K = i + 1, j + 1, k + 1
    nx, ny, nz = cell_counts(normal)
    # cells after the face of the row, wrapped across a periodic seam; `_flow_bcs!` wraps the ghost values
    iE, jN, kF = next_row(I, nx, periodic[1]) - 1, next_row(J, ny, periodic[2]) - 1, next_row(K, nz, periodic[3]) - 1
    @inbounds begin
        if holds_row(Vx, 1, periodic, I, J, K)
            dx, dy, dz = @dx(di_center, i), @dy(di_vertex, j), @dz(di_vertex, k)
            R[1][I, J, K] = iszero(d[1][I, J, K]) ? zero(T) :
                dy * dz * (σ(1, i, j, k) - σ(1, iE, j, k)) +
                dx * dz * (σxy(i + 1, j, k) - σxy(i + 1, j + 1, k)) +
                dx * dy * (σxz(i + 1, j, k) - σxz(i + 1, j, k + 1))
        end
        if holds_row(Vy, 2, periodic, I, J, K)
            dx, dy, dz = @dx(di_vertex, i), @dy(di_center, j), @dz(di_vertex, k)
            R[2][I, J, K] = iszero(d[2][I, J, K]) ? zero(T) :
                dx * dz * (σ(2, i, j, k) - σ(2, i, jN, k)) +
                dy * dz * (σxy(i, j + 1, k) - σxy(i + 1, j + 1, k)) +
                dx * dy * (σyz(i, j + 1, k) - σyz(i, j + 1, k + 1))
        end
        if holds_row(Vz, 3, periodic, I, J, K)
            dx, dy, dz = @dx(di_vertex, i), @dy(di_vertex, j), @dz(di_center, k)
            R[3][I, J, K] = iszero(d[3][I, J, K]) ? zero(T) :
                dx * dy * (σ(3, i, j, k) - σ(3, i, j, kF)) +
                dy * dz * (σxz(i, j, k + 1) - σxz(i + 1, j, k + 1)) +
                dx * dz * (σyz(i, j, k + 1) - σyz(i, j + 1, k + 1)) +
                dx * dy * dz * fssa_diagonal_z(ρgz, ϕ, di_center, θdt, i, j, k) * Vz[I, J, K]
        end
    end
    return nothing
end

# Absolute row sums of the horizontal part of the stabilization in the `Vz` rows, and column sums in the others
@parallel_indices (i, j, k) function bpx_surface_sums!(R::NTuple{3, Any}, d, ρgz, θdt, ϕ, di_center, di_vertex, periodic)
    I, J, K = i + 1, j + 1, k + 1
    @inbounds begin
        # the walls below the first and above the last cell layer have no `Vz` row
        dz = zero(eltype(ρgz))
        k > 1 && (dz += @dz(di_center, k - 1))
        k < size(ρgz, 3) && (dz += @dz(di_center, k))
        if holds_row(d[1], 1, periodic, I, J, K) && !iszero(d[1][I, J, K])
            ∂ρg = _fssa_face_gradient(ρgz, ϕ, di_center, inv, periodic[1], 1, (I, j, k))
            R[1][I, J, K] = θdt * abs(∂ρg) * @dx(di_center, i) * @dy(di_vertex, j) * dz / 2
        end
        if holds_row(d[2], 2, periodic, I, J, K) && !iszero(d[2][I, J, K])
            ∂ρg = _fssa_face_gradient(ρgz, ϕ, di_center, inv, periodic[2], 2, (i, J, k))
            R[2][I, J, K] = θdt * abs(∂ρg) * @dx(di_vertex, i) * @dy(di_center, j) * dz / 2
        end
        if holds_row(d[3], 3, periodic, I, J, K) && !iszero(d[3][I, J, K])
            R[3][I, J, K] = @dx(di_vertex, i) * @dy(di_vertex, j) * @dz(di_center, k) * fssa_row_sum(θdt, ρgz, ϕ, di_center, periodic, (i, j, k))
        end
    end
    return nothing
end
