"""
    update_phases_given_markerchain!(phase, chain::MarkerChain, particles::Particles, origin, di, air_phase, args = ())

Deactivate the particles that end up on the wrong side of the free surface tracked by
`chain`: air-phase particles below it and rock particles above it. The topography is
linearly interpolated between `chain.cell_vertices` and `chain.h_vertices`. Their coordinates and
every field in `args` are set to `NaN` and their index entry to `false`, so that particle
injection re-seeds those cells from their neighbours.

`origin` and `di` are the origin and grid spacing of the particle grid, and `air_phase`
the phase index standing for air.
"""
function update_phases_given_markerchain!(
        phase, chain::MarkerChain{backend}, particles::Particles{backend}, origin, di, air_phase
    ) where {backend}
    return update_phases_given_markerchain!(phase, chain, particles, origin, di, air_phase, ())
end

function update_phases_given_markerchain!(
        phase, chain::MarkerChain{backend}, particles::Particles{backend}, origin, di, air_phase, args::NTuple{N, Any}
    ) where {backend, N}
    (; coords, index) = particles
    return @parallel (1:(size(index, 1) - 2), 1:(size(index, 2) - 2)) _update_phases_given_markerchain!(
        phase,
        coords,
        index,
        chain.cell_vertices,
        chain.h_vertices,
        air_phase,
        args,
    )
end

@parallel_indices (icell, jcell) function _update_phases_given_markerchain!(
        phase, coords, index, cell_vertices, h_vertices, air_phase, args::NTuple{N, Any}
    ) where {N}
    particle_i, particle_j = icell + 1, jcell + 1
    for ip in cellaxes(index)
        (@index index[ip, particle_i, particle_j]) || continue

        xq = @index coords[1][ip, particle_i, particle_j]
        yq = @index coords[2][ip, particle_i, particle_j]
        phaseq = @index phase[ip, particle_i, particle_j]

        above = _is_above_chain(xq, yq, h_vertices, cell_vertices, icell)
        wrong_side = (above && phaseq != air_phase) || (!above && phaseq == air_phase)
        wrong_side || continue

        @index phase[ip, particle_i, particle_j] = NaN
        @index coords[1][ip, particle_i, particle_j] = NaN
        @index coords[2][ip, particle_i, particle_j] = NaN
        @index index[ip, particle_i, particle_j] = false

        for argᵢ in args
            @index argᵢ[ip, particle_i, particle_j] = NaN
        end
    end
    return nothing
end

@inline function _is_above_chain(xq, yq, h_vertices, cell_vertices, i::Integer)
    x0, x1 = cell_vertices[i], cell_vertices[i + 1]
    y0, y1 = h_vertices[i], h_vertices[i + 1]
    ychain = muladd((xq - x0) / (x1 - x0), y1 - y0, y0)
    return yq > ychain
end

"""
    update_phases_given_markersurface!(phase, surf::MarkerSurface, particles::Particles, air_phase, args = ())

Deactivate the particles on the wrong side of the 3D free surface tracked by `surf`.

Air-phase particles below the surface and rock particles above it get `NaN` in their
coordinates, in `phase` and in every field of `args`, and `false` in their index entry, so
that particle injection re-seeds those cells from their neighbors. Inside each horizontal
cell the surface is the one `JustPIC.compute_rock_fraction!` integrates: eight planar
triangles that meet at the cell center, so particles and cut cells see the same surface.
This is the 3D counterpart of [`update_phases_given_markerchain!`](@ref).

# Arguments
- `phase`: particle phases, a `CellArray` on the particle grid.
- `surf`: JustPIC `MarkerSurface` on the horizontal vertices of the particle grid, so
  `size(surf.topo) == (nx + 1, ny + 1)`; other sizes throw a `DimensionMismatch`.
- `particles`: JustPIC `Particles`.
- `air_phase`: phase index of air.
- `args`: tuple of particle `CellArray`s that receive `NaN` with the deactivated particles.
  Default: `()`.
"""
function update_phases_given_markersurface!(
        phase, surf::MarkerSurface{backend}, particles::Particles{backend}, air_phase
    ) where {backend}
    return update_phases_given_markersurface!(phase, surf, particles, air_phase, ())
end

function update_phases_given_markersurface!(
        phase, surf::MarkerSurface{backend}, particles::Particles{backend}, air_phase, args::NTuple{N, Any}
    ) where {backend, N}
    (; coords, index) = particles
    # particle cell arrays carry one ghost cell per side
    ni = size(index) .- 2
    ni[1:2] == size(surf.topo) .- 1 || throw(
        DimensionMismatch(
            "the marker surface has $(size(surf.topo)) vertices but the particle grid has $(ni[1:2]) cells in x and y"
        )
    )
    return @parallel (@idx ni) _update_phases_given_markersurface!(
        phase, coords, index, surf.topo, surf.xv, surf.yv, air_phase, args
    )
end

@parallel_indices (icell, jcell, kcell) function _update_phases_given_markersurface!(
        phase, coords, index, topo, xv, yv, air_phase, args::NTuple{N, Any}
    ) where {N}
    Ip = icell + 1, jcell + 1, kcell + 1
    cell = _surface_cell(topo, xv, yv, icell, jcell)
    for ip in cellaxes(index)
        (@index index[ip, Ip...]) || continue

        xq = @index coords[1][ip, Ip...]
        yq = @index coords[2][ip, Ip...]
        zq = @index coords[3][ip, Ip...]
        phaseq = @index phase[ip, Ip...]

        above = _is_above_surface(xq, yq, zq, cell)
        wrong_side = (above && phaseq != air_phase) || (!above && phaseq == air_phase)
        wrong_side || continue

        @index phase[ip, Ip...] = NaN
        @index coords[1][ip, Ip...] = NaN
        @index coords[2][ip, Ip...] = NaN
        @index coords[3][ip, Ip...] = NaN
        @index index[ip, Ip...] = false

        for argᵢ in args
            @index argᵢ[ip, Ip...] = NaN
        end
    end
    return nothing
end

# Surface over horizontal cell (i, j), as `compute_rock_fraction!` integrates it
# (`JustPIC._quadrant_rock_fraction`): eight planar triangles meeting at the cell center,
# which carries the mean of the four corners. Built once per cell, outside the particle loop.
@inline function _surface_cell(topo, xv, yv, i::Integer, j::Integer)
    x0, x1 = xv[i], xv[i + 1]
    y0, y1 = yv[j], yv[j + 1]
    z00, z10 = topo[i, j], topo[i + 1, j]
    z01, z11 = topo[i, j + 1], topo[i + 1, j + 1]
    return (;
        xc = (x0 + x1) / 2, yc = (y0 + y1) / 2, _hx = 2 / (x1 - x0), _hy = 2 / (y1 - y0),
        z00, z10, z01, z11, zc = (z00 + z10 + z01 + z11) / 4,
    )
end

# Whether (xq, yq, zq) lies above the surface of `cell`. Along each ray from the center the
# surface is linear, ending on the bilinear interpolant of the corners at the cell boundary.
@inline function _is_above_surface(xq, yq, zq, cell)
    # position relative to the cell center, scaled to [-1, 1]
    u = (xq - cell.xc) * cell._hx
    v = (yq - cell.yc) * cell._hy
    s = max(abs(u), abs(v))
    iszero(s) && return zq > cell.zc
    # where the ray from the center through (u, v) meets the cell boundary
    ξ, η = (1 + u / s) / 2, (1 + v / s) / 2
    zb = (1 - ξ) * ((1 - η) * cell.z00 + η * cell.z01) + ξ * ((1 - η) * cell.z10 + η * cell.z11)
    return zq > muladd(s, zb - cell.zc, cell.zc)
end
