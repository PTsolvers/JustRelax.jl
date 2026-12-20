"""
    compute_shear_heating!(thermal, stokes, rheology, dt)

Populate `thermal.shear_heating` from the current deviatoric stress and strain-rate
fields stored in `stokes`.

The heating of a cell is the dissipation `τ:(ε - ε_el)`, with the elastic strain rate
`ε_el = (τ - τ_o) / (2 G dt)`, scaled by the shear-heating efficiency of `rheology`
(GeoParams). The normal components are taken at the cell center; each shear component is
the mean over its four owners (vertices in 2D, edges in 3D) of the owner's own dissipation
`2 τ (ε - ε_el)`, so a cell never multiplies a mean stress by a mean strain rate.

When phase ratios are passed as an extra positional argument, `G` is the phase-ratio
weighted shear modulus of each location and the efficiency is phase-weighted at the center.
"""
function compute_shear_heating!(thermal, args...)
    return compute_shear_heating!(backend(thermal), thermal, args...)
end

function compute_shear_heating!(::ModuleTrait, thermal, stokes, rheology, dt)
    ni = size(thermal.shear_heating)
    @parallel (@idx ni) compute_shear_heating_kernel!(
        thermal.shear_heating, @tensor(stokes.τ), @tensor(stokes.τ_o), @strain(stokes), nothing, rheology, dt,
    )
    return nothing
end

function compute_shear_heating!(
        ::ModuleTrait, thermal, stokes, phase_ratios::JustPIC.PhaseRatios, rheology, dt
    )
    ni = size(thermal.shear_heating)
    @parallel (@idx ni) compute_shear_heating_kernel!(
        thermal.shear_heating, @tensor(stokes.τ), @tensor(stokes.τ_o), @strain(stokes),
        shear_heating_ratios(phase_ratios, Val(length(ni))), rheology, dt,
    )
    return nothing
end

# phase ratios of the center and of the shear owners, in the component order of `@tensor`
shear_heating_ratios(phase_ratios, ::Val{2}) = (phase_ratios.center, phase_ratios.vertex)
shear_heating_ratios(phase_ratios, ::Val{3}) =
    (phase_ratios.center, phase_ratios.yz, phase_ratios.xz, phase_ratios.xy)

@inline shear_heating_modulus(rheology, ::Nothing, k, I...) = get_shear_modulus(rheology)
@inline shear_heating_modulus(rheology, ratios, k, I...) =
    fn_ratio(get_shear_modulus, rheology, ratios[k][I...])

# GeoParams scales the dissipation `D` by the shear-heating efficiency.
@inline shear_heating_efficiency(rheology, ::Nothing, D, I...) =
    compute_shearheating(rheology, (D,), (one(D),), (zero(D),))
@inline shear_heating_efficiency(rheology, ratios, D, I...) =
    compute_shearheating(rheology, ratios[1][I...], (D,), (one(D),), (zero(D),))

# `τ (ε - (τ - τ_o) / (2 G dt))` of component `n` at `I`, with the modulus of ratio set `k`
@inline function dissipation(τ, τ_o, ε, rheology, ratios, dt, n, k, I...)
    τ_I = τ[n][I...]
    _Gdt = inv(shear_heating_modulus(rheology, ratios, k, I...) * dt)
    return τ_I * (ε[n][I...] - (τ_I - τ_o[n][I...]) * _Gdt / 2)
end

# twice the mean dissipation of shear component `n` over its four owners `o`
@inline shear_dissipation(τ, τ_o, ε, rheology, ratios, dt, n, k, o) = (
    dissipation(τ, τ_o, ε, rheology, ratios, dt, n, k, o[1]...) +
        dissipation(τ, τ_o, ε, rheology, ratios, dt, n, k, o[2]...) +
        dissipation(τ, τ_o, ε, rheology, ratios, dt, n, k, o[3]...) +
        dissipation(τ, τ_o, ε, rheology, ratios, dt, n, k, o[4]...)
) / 2

@parallel_indices (i, j) function compute_shear_heating_kernel!(
        shear_heating, τ::NTuple{3}, τ_old::NTuple{3}, ε::NTuple{3}, ratios, rheology, dt
    )
    I = i, j
    D = dissipation(τ, τ_old, ε, rheology, ratios, dt, 1, 1, I...) +
        dissipation(τ, τ_old, ε, rheology, ratios, dt, 2, 1, I...) +
        shear_dissipation(τ, τ_old, ε, rheology, ratios, dt, 3, 2, ((i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1)))
    H = shear_heating_efficiency(rheology, ratios, D, I...)
    # Each term is nonnegative for a stress that satisfies its constitutive update; the clamp
    # removes the round-off and convergence-tolerance part of a stress that does so only
    # approximately. NaN passes through.
    shear_heating[I...] = max(zero(H), H)
    return nothing
end

@parallel_indices (i, j, k) function compute_shear_heating_kernel!(
        shear_heating, τ::NTuple{6}, τ_old::NTuple{6}, ε::NTuple{6}, ratios, rheology, dt
    )
    I = i, j, k
    D = dissipation(τ, τ_old, ε, rheology, ratios, dt, 1, 1, I...) +
        dissipation(τ, τ_old, ε, rheology, ratios, dt, 2, 1, I...) +
        dissipation(τ, τ_old, ε, rheology, ratios, dt, 3, 1, I...) +
        shear_dissipation(τ, τ_old, ε, rheology, ratios, dt, 4, 2, ((i, j, k), (i, j + 1, k), (i, j, k + 1), (i, j + 1, k + 1))) +
        shear_dissipation(τ, τ_old, ε, rheology, ratios, dt, 5, 3, ((i, j, k), (i + 1, j, k), (i, j, k + 1), (i + 1, j, k + 1))) +
        shear_dissipation(τ, τ_old, ε, rheology, ratios, dt, 6, 4, ((i, j, k), (i + 1, j, k), (i, j + 1, k), (i + 1, j + 1, k)))
    H = shear_heating_efficiency(rheology, ratios, D, I...)
    # See the 2D kernel.
    shear_heating[I...] = max(zero(H), H)
    return nothing
end
