"""
    plastic_strain2particles!(pEII, pΔEII, EII_pl, EII_old, particles)

Add the plastic strain accumulated on the grid during the last solve to the particle field
`pEII`. The increment is `EII_pl - EII_old`, with `EII_old` the cell-centered plastic strain
before the solve; `EII_old` is overwritten with the increment and `pΔEII` with its value at
the particles. Particles that receive a non-finite increment keep their strain.

Only the increment reaches the particles, so `EII_pl` may hold a nonlocal average (see
[`regularize_strain!`](@ref)) while the particles keep the local strain history.
"""
function plastic_strain2particles!(pEII, pΔEII, EII_pl, EII_old, particles)
    EII_old .= EII_pl .- EII_old
    centroid2particle!(pΔEII, EII_old, particles; ghosted = false)
    @. pEII.data += ifelse(isfinite(pΔEII.data), pΔEII.data, zero(eltype(pEII.data)))
    return nothing
end
