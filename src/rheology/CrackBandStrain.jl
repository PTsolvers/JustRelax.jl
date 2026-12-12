"""
    crack_band_strain!(A, h_ref, grid)

Scale the cell-centered field `A` by `h / h_ref`, with `h` the cell size (the geometric mean
of the cell widths), after the crack-band model of Bažant & Oh (1983). Applied to the
accumulated plastic strain `stokes.EII_pl` before the Stokes solve, softening reads the
slip `A h` across a band one cell wide, in units of `h_ref`, so the slip needed to soften a
band no longer changes with the cell size. The band itself stays one cell wide; see
[`regularize_strain!`](@ref) for a band of fixed width.

As for [`regularize_strain!`](@ref), reload `A` from a local source before each call.

# Arguments
- `A`: cell-centered field, `size == grid.ni` (e.g. `stokes.EII_pl`). Overwritten.
- `h_ref`: cell size at which the strain bounds of the softening law hold, in the units of
  `grid`.
- `grid`: [`Geometry`](@ref); uniform or stretched spacing.
"""
function crack_band_strain!(A::AbstractArray{T, N}, h_ref, grid) where {T, N}
    h_ref > 0 || throw(ArgumentError("reference cell size h_ref must be positive, got $h_ref"))
    widths = ntuple(d -> along_dimension(grid.di.vertex[d], d, Val(N)), Val(N))
    A .*= cell_size.(widths...) .* T(inv(h_ref))
    return nothing
end

along_dimension(dx::Number, _, ::Val) = dx
along_dimension(dx::AbstractVector, d, ::Val{N}) where {N} = reshape(dx, ntuple(k -> k == d ? length(dx) : 1, Val(N)))

@inline cell_size(dx, dy) = √(dx * dy)
@inline cell_size(dx, dy, dz) = cbrt(dx * dy * dz)
