## Phases

@inline get_phase(x::JustPIC.PhaseRatios) = x.center
@inline get_phase(x) = x

@inline get_phase_fluxes(x::JustPIC.PhaseRatios, ::NTuple{2}) = x.Vx, x.Vy
@inline get_phase_fluxes(x, ::NTuple{2}) = x, x
@inline get_phase_fluxes(x::JustPIC.PhaseRatios, ::NTuple{3}) = x.Vx, x.Vy, x.Vz
@inline get_phase_fluxes(x, ::NTuple{3}) = x, x, x

"""
    update_pt_thermal_arrays!(pt_thermal, phase_ratios, rheology, args, _dt)

Recompute the pseudo-transient thermal coefficient arrays stored in
`pt_thermal` from phase-weighted material properties.

This helper is used by the pseudo-transient thermal solver when the local phase
mixture changes over time.
"""
function update_pt_thermal_arrays!(
        pt_thermal, phase_ratios::JustPIC.PhaseRatios, rheology, args, _dt
    )
    ni = size(phase_ratios.center)

    @parallel (@idx ni) compute_pt_thermal_arrays!(
        pt_thermal.θr_dτ,
        pt_thermal.dτ_ρ,
        rheology,
        phase_ratios.center,
        args,
        pt_thermal.max_lxyz,
        pt_thermal.Vpdτ,
        _dt,
    )

    return nothing
end

"""
    update_pt_thermal_arrays!(pt_thermal, formulation, thermal, phase, rheology, args, _dt)

Recompute the pseudo-transient coefficient arrays for the given thermal formulation.

In the temperature formulation the arrays are rebuilt from `ρCp` only when `phase` is
given. In the enthalpy formulation they are rebuilt on every call, with or without `phase`:
the kernel writes the enthalpy change between `thermal.Told` and the current `thermal.T` to
`thermal.ΔE` and the capacity of `enthalpy_change_and_capacity` to `thermal.capacity`, never
lowering a value already there, and builds the pseudo-time step from that capacity.
"""
function update_pt_thermal_arrays!(
        pt_thermal, ::Val{false}, thermal, phase, rheology, args, _dt
    )
    !isnothing(phase) && update_pt_thermal_arrays!(pt_thermal, phase, rheology, args, _dt)
    return nothing
end

function update_pt_thermal_arrays!(
        pt_thermal, formulation::Val{true}, thermal, phase, rheology, args, _dt
    )
    ni = size(pt_thermal.dτ_ρ)
    @parallel (@idx ni) compute_pt_thermal_arrays!(
        pt_thermal.θr_dτ,
        pt_thermal.dτ_ρ,
        thermal.ΔE,
        thermal.capacity,
        thermal.T,
        thermal.Told,
        rheology,
        get_phase(phase),
        args,
        pt_thermal.max_lxyz,
        pt_thermal.Vpdτ,
        _dt,
        formulation,
    )
    return nothing
end

@inline function compute_phase(fn::F, rheology, phase::Int, args) where {F}
    return fn(rheology, phase, args)
end

@inline function compute_phase(fn::F, rheology, phase::Int) where {F}
    return fn(rheology[phase])
end

@inline function compute_phase(fn::F, rheology, phase::SVector, args) where {F}
    return fn_ratio(fn, rheology, phase, args)
end

@inline function compute_phase(fn::F, rheology, phase::SVector) where {F}
    return fn_ratio(fn, rheology, phase)
end

@inline compute_phase(fn::F, rheology, ::Nothing, args) where {F} = fn(rheology, args)
@inline compute_phase(fn::F, rheology, ::Nothing) where {F} = fn(rheology)

@inline Base.@propagate_inbounds function getindex_phase(
        phase::AbstractArray, I::Vararg{Int, N}
    ) where {N}
    return phase[I...]
end

@inline getindex_phase(::Nothing, I::Vararg{Int, N}) where {N} = nothing

"""
    phase_at_face(phase_ratios, n_cells, dim, i_face, i_L, i_R)

Read the phase ratio(s) to combine with the two states bracketing a conductive
flux face at `i_face`, which lies between the cell-centered indices `i_L` and
`i_R` along dimension `dim`.

`phase_ratios` is either sized like the flux array along `dim` (`n_cells + 1`
entries, one per face — such as `PhaseRatios.Vx/Vy/Vz`) or like the cell-center
grid along `dim` (`n_cells` entries, shared between the two bracketing cells).
A face-sized array is read once at `i_face` and that value is reused for both
states; any other size is read as cell-centered at `i_L` and `i_R`.
"""
@inline function phase_at_face(
        phase_ratios::AbstractArray, n_cells::Int, dim::Int,
        i_face::NTuple{N, Int}, i_L::NTuple{N, Int}, i_R::NTuple{N, Int}
    ) where {N}
    if size(phase_ratios, dim) == n_cells + 1
        phase_face = getindex_phase(phase_ratios, i_face...)
        return phase_face, phase_face
    end
    return getindex_phase(phase_ratios, i_L...), getindex_phase(phase_ratios, i_R...)
end

@inline function phase_at_face(
        ::Nothing, ::Int, ::Int, ::NTuple{N, Int}, ::NTuple{N, Int}, ::NTuple{N, Int}
    ) where {N}
    return nothing, nothing
end

# Diffusivity

@inline function compute_diffusivity(rheology, args)
    return compute_conductivity(rheology, args) *
        inv(compute_heatcapacity(rheology, args) * compute_density(rheology, args))
end

@inline function compute_diffusivity(rheology, phase::Union{Nothing, Int}, args)
    return compute_conductivity(rheology, phase, args) * inv(
        compute_heatcapacity(rheology, phase, args) * compute_density(rheology, phase, args)
    )
end

@inline function compute_diffusivity(rheology, ρ, args)
    return compute_conductivity(rheology, args) *
        inv(compute_heatcapacity(rheology, args) * ρ)
end

@inline function compute_diffusivity(rheology, ρ, phase::Union{Nothing, Int}, args)
    return compute_conductivity(rheology, phase, args) *
        inv(compute_heatcapacity(rheology, phase, args) * ρ)
end

@inline function compute_diffusivity(
        rheology::NTuple{N, AbstractMaterialParamsStruct}, phase_ratios::SArray, args
    ) where {N}
    return fn_ratio(compute_diffusivity, rheology, phase_ratios, args)
end

# ρ*Cp

@inline function compute_ρCp(rheology, args)
    return compute_heatcapacity(rheology, args) * compute_density(rheology, args)
end

@inline function compute_ρCp(rheology, phase::Union{Nothing, Int}, args)
    return compute_phase(compute_heatcapacity, rheology, phase, args) *
        compute_phase(compute_density, rheology, phase, args)
end

@inline function compute_ρCp(rheology, ρ, args)
    return compute_heatcapacity(rheology, args) * ρ
end

@inline function compute_ρCp(rheology, ρ, phase::Union{Nothing, Int}, args)
    return compute_phase(compute_heatcapacity, rheology, phase, args) * ρ
end

@inline function compute_ρCp(rheology, phase_ratios::SArray, args)
    return fn_ratio(compute_ρCp, rheology, phase_ratios, args)
end

@inline function compute_ρCp(rheology, ρ, phase_ratios::SArray, args)
    return fn_ratio(compute_heatcapacity, rheology, phase_ratios, args) * ρ
end

# α

"""
    compute_α(rheology, phase)

Return the thermal expansivity `α` used by the adiabatic heating kernels.

`phase` can be a single phase index, `nothing`, or a phase-ratio vector. In the
latter case the result is phase-weighted.
"""
function compute_α(rheology, phase::SArray)
    return fn_ratio(get_α, rheology, phase)
end

function compute_α(rheology, phase::Union{Int, Nothing})
    return compute_phase(get_α, rheology, phase)
end

function compute_radioactive_heating(rheology, phase::SArray)
    return fn_ratio(compute_radioactive_heat, rheology, phase)
end

compute_radioactive_heating(rheology, phase::Int) = compute_radioactive_heating(rheology[phase], nothing)

function compute_radioactive_heating(rheology, phase::Nothing)
    if isempty(rheology.RadioactiveHeat)
        return 0.0e0
    else
        compute_phase(compute_radioactive_heat, rheology, phase)
    end
end

# Enthalpy formulation

"""
    latent_heat_from_Cp(phase)

Return the latent heat `Q_L` of a phase whose heat capacity is `Latent_HeatCapacity`,
and zero for any other heat-capacity law.
"""
@inline latent_heat_from_Cp(mp::AbstractMaterialParamsStruct) =
    isempty(mp.HeatCapacity) ? 0 : latent_heat_from_Cp(mp.HeatCapacity[1])
@inline latent_heat_from_Cp(Cp::Latent_HeatCapacity) = NumValue(Cp.Q_L)
# Integer zero, so the product takes the element type of the other factor (e.g. Float32).
@inline latent_heat_from_Cp(::Any) = 0

@inline clamped_meltfraction(mp, args) = clamp(compute_meltfraction(mp, args), 0, 1)

"""
    enthalpy_change(phase, args)

Return the enthalpy change per unit volume of one phase between `args.Told` and `args.T`:
`ρ(Told, P) · [h(T) - h(Told) + Q_L (ϕ(T) - ϕ(Told))]`, with the specific enthalpy `h` of the heat
capacity law from GeoParams' `compute_enthalpy` and `ϕ` clamped to [0, 1]. Every property is evaluated at
the pressure in `args`, so a change of `ϕ` with pressure at constant temperature contributes no latent heat.
"""
@inline function enthalpy_change(mp::AbstractMaterialParamsStruct, args)
    (; Told) = args
    ρ = compute_density(mp, (; args..., T = Told))
    Δh = compute_enthalpy(mp, args) - compute_enthalpy(mp, (; args..., T = Told))
    Δϕ = clamped_meltfraction(mp, args) - clamped_meltfraction(mp, (; args..., T = Told))
    return ρ * (Δh + latent_heat_from_Cp(mp) * Δϕ)
end

"""
    enthalpy_tangent_capacity(phase, args)

Return `∂E/∂T` of one phase at `args.T`, with the density held at `args.Told`.
"""
@inline function enthalpy_tangent_capacity(mp::AbstractMaterialParamsStruct, args)
    (; T, Told) = args
    ρ = compute_density(mp, (; args..., T = Told))
    Cp = compute_heatcapacity(mp, (; args..., dϕdT = zero(T)))
    ϕ = compute_meltfraction(mp, args)
    dϕdT = 0 ≤ ϕ ≤ 1 ? compute_dϕdT(mp, args) : zero(ϕ)
    return ρ * (Cp + latent_heat_from_Cp(mp) * dϕdT)
end

# Unrolled over the phases so the lookup stays type-stable on a heterogeneous tuple, as in
# GeoParams; an unknown phase id gives NaN, since a kernel cannot throw.
@generated function phase_value(
        fn::F, rheology::NTuple{N, AbstractMaterialParamsStruct}, phase::Int, args
    ) where {F, N}
    return quote
        Base.@_inline_meta
        Base.@nexprs $N i -> (rheology[i].Phase == phase) && return fn(rheology[i], args)
        return oftype(fn(rheology[1], args), NaN)
    end
end

@inline enthalpy_change(rheology::NTuple{N, AbstractMaterialParamsStruct}, phase::Int, args) where {N} =
    phase_value(enthalpy_change, rheology, phase, args)
@inline enthalpy_tangent_capacity(rheology::NTuple{N, AbstractMaterialParamsStruct}, phase::Int, args) where {N} =
    phase_value(enthalpy_tangent_capacity, rheology, phase, args)

# Volumetric heat capacity of the subgrid relaxation time: ρCp, or in the enthalpy formulation
# ∂E/∂T at the grid temperature, because the relaxation acts on a particle anomaly around it.
# The density is also taken at the grid temperature (`Told = T`).
@inline subgrid_heat_capacity(::Val{false}, rheology, phase, args) =
    compute_ρCp(rheology, phase, args)
@inline subgrid_heat_capacity(::Val{true}, rheology, phase, args) =
    compute_phase(enthalpy_tangent_capacity, rheology, phase, (; args..., Told = args.T))

"""
    enthalpy_change_and_capacity(rheology, phase, args)

Return the enthalpy change per unit volume `ΔE` between `args.Told` and `args.T`,
averaged over `phase` (an index, phase ratios, or `nothing`), and the capacity
`c = max(ΔE / (T - Told), ∂E/∂T)`. The pseudo-transient update contracts only if
`c > ∂E/∂T / 2`, and the secant alone falls below that in a cell that has just entered the
melting interval. Below a relative temperature change of `√eps` the secant quotient loses
its accuracy, so `c = ∂E/∂T`.
"""
@inline function enthalpy_change_and_capacity(rheology, phase, args)
    (; T, Told) = args
    ΔE = compute_phase(enthalpy_change, rheology, phase, args)
    ΔT = T - Told
    c_tangent = compute_phase(enthalpy_tangent_capacity, rheology, phase, args)
    c = if abs(ΔT) > sqrt(eps(typeof(ΔT))) * max(abs(T), abs(Told))
        max(ΔE / ΔT, c_tangent)
    else
        c_tangent
    end
    return ΔE, c
end

# Within one solve the capacity of a cell never decreases: once c bounds the slope of E over
# the iterates visited, the update cannot step back across a kink of E(T) at the solidus or
# the liquidus.
@inline ratchet_capacity(c, c_previous) = max(c, c_previous)

# Energy change per unit volume of the storage term in each formulation.
@inline energy_change(::Val{false}, rheology, phase, args, Told) =
    compute_ρCp(rheology, phase, args) * (args.T - Told)
@inline energy_change(::Val{true}, rheology, phase, args, Told) =
    compute_phase(enthalpy_change, rheology, phase, (; args..., Told))
