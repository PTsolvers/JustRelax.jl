"""
    PTThermalCoeffs(K, ρCp, dt, di, li; ϵ = 1.0e-8, CFL = 0.9 / √3)

Construct pseudo-transient thermal coefficients from conductivity and volumetric
heat-capacity arrays.

`di` and `li` are the grid spacing and domain-length tuples used to estimate the
local pseudo-time step and relaxation factor stored in the returned
`JustRelax.PTThermalCoeffs`. `ϵ` is the tolerance of `heatdiffusion_PT!` on the
residual relative to the heating rate of the time step, so it has no units.
"""
function PTThermalCoeffs(
        ::Type{ModuleBackend}, K, ρCp, dt, di::NTuple, li::NTuple; ϵ = 1.0e-8, CFL = 0.9 / √3
    )
    return PTThermalCoeffs(K, ρCp, dt, di, li; ϵ = ϵ, CFL = CFL)
end

function PTThermalCoeffs(K, ρCp, dt, di, li::NTuple; ϵ = 1.0e-8, CFL = 0.9 / √3)
    Vpdτ = pt_min_spacing(di) * CFL
    max_lxyz = max(li...)
    max_lxyz2 = max_lxyz^2
    Re = @. π + √(π * π + ρCp * max_lxyz2 / K / dt) # Numerical Reynolds number
    θr_dτ = @. max_lxyz / Vpdτ / Re
    dτ_ρ = @. Vpdτ * max_lxyz / K / Re

    return JustRelax.PTThermalCoeffs(CFL, ϵ, max_lxyz, max_lxyz2, Vpdτ, θr_dτ, dτ_ρ)
end

# The spacing can differ between ranks (e.g. on a refined grid); the pseudo-time step takes the
# smallest one of all ranks, so it does not depend on the domain decomposition.
@inline function pt_min_spacing(di)
    di_min = min(di...)
    (di_min isa Number && ImplicitGlobalGrid.grid_is_initialized()) || return di_min
    return minimum_mpi(di_min)
end

# with phase ratios
"""
    PTThermalCoeffs(rheology, phase_ratios, args, dt, ni, di, li; ϵ = 1.0e-8, CFL = 0.9 / √3)

Construct pseudo-transient thermal coefficients from a multi-phase rheology.

The coefficient arrays are evaluated on the thermal grid of size `ni` using the
phase ratios in `phase_ratios.center` together with the thermodynamic state
stored in `args`.
"""
function PTThermalCoeffs(
        ::Type{ModuleBackend},
        rheology,
        phase_ratios,
        args,
        dt,
        ni,
        di::NTuple,
        li::NTuple;
        ϵ = 1.0e-8,
        CFL = 0.9 / √3,
    )
    return PTThermalCoeffs(rheology, phase_ratios, args, dt, ni, di, li; ϵ = ϵ, CFL = CFL)
end

function PTThermalCoeffs(
        rheology, phase_ratios, args, dt, ni, di::NTuple, li::NTuple; ϵ = 1.0e-8, CFL = 0.9 / √3
    )
    Vpdτ = pt_min_spacing(di) * CFL
    max_lxyz = max(li...)
    θr_dτ, dτ_ρ = @zeros(ni...), @zeros(ni...)

    @parallel (@idx ni) compute_pt_thermal_arrays!(
        θr_dτ, dτ_ρ, rheology, phase_ratios.center, args, max_lxyz, Vpdτ, inv(dt)
    )

    return JustRelax.PTThermalCoeffs(CFL, ϵ, max_lxyz, max_lxyz^2, Vpdτ, θr_dτ, dτ_ρ)
end

# without phase ratios
"""
    PTThermalCoeffs(rheology, args, dt, ni, di, li; ϵ = 1.0e-8, CFL = 0.9 / √3)

Construct pseudo-transient thermal coefficients from a single rheology state.

This method evaluates conductivity and `ρCp` from `rheology` and the cellwise
fields in `args`, then stores the resulting relaxation arrays in a
`JustRelax.PTThermalCoeffs` object.
"""
function PTThermalCoeffs(
        ::Type{ModuleBackend},
        rheology::MaterialParams,
        args,
        dt,
        ni,
        di::NTuple,
        li::NTuple;
        ϵ = 1.0e-8,
        CFL = 0.9 / √3,
    )
    return PTThermalCoeffs(rheology, args, dt, ni, di, li; ϵ = ϵ, CFL = CFL)
end

function PTThermalCoeffs(
        rheology::MaterialParams, args, dt, ni, di::NTuple, li::NTuple; ϵ = 1.0e-8, CFL = 0.9 / √3
    )
    Vpdτ = pt_min_spacing(di) * CFL
    max_lxyz = max(li...)
    θr_dτ, dτ_ρ = @zeros(ni...), @zeros(ni...)

    @parallel (@idx ni) compute_pt_thermal_arrays!(
        θr_dτ, dτ_ρ, rheology, args, max_lxyz, Vpdτ, inv(dt)
    )

    return JustRelax.PTThermalCoeffs(CFL, ϵ, max_lxyz, max_lxyz^2, Vpdτ, θr_dτ, dτ_ρ)
end

# Pseudo-time steps `θr_dτ` and `dτ_ρ` of a cell from its capacity and inverse conductivity.
@inline function pt_thermal_steps(capacity, _K, max_lxyz, Vpdτ, _dt)
    _Re = inv(π + √(π * π + capacity * max_lxyz^2 * _K * _dt)) # Numerical Reynolds number
    return max_lxyz / Vpdτ * _Re, Vpdτ * max_lxyz * _K * _Re
end

@parallel_indices (I...) function compute_pt_thermal_arrays!(
        θr_dτ::AbstractArray, dτ_ρ, rheology, phase, args, max_lxyz, Vpdτ, _dt
    )
    _compute_pt_thermal_arrays!(
        θr_dτ, dτ_ρ, rheology, phase, args, max_lxyz, Vpdτ, _dt, I...
    )

    return nothing
end

@parallel_indices (I...) function compute_pt_thermal_arrays!(
        θr_dτ::AbstractArray, dτ_ρ, rheology, args, max_lxyz, Vpdτ, _dt
    )
    _compute_pt_thermal_arrays!(θr_dτ, dτ_ρ, rheology, args, max_lxyz, Vpdτ, _dt, I...)

    return nothing
end

@inline function _compute_pt_thermal_arrays!(
        θr_dτ, dτ_ρ, rheology, phase, args, max_lxyz, Vpdτ, _dt, Idx::Vararg{Int, N}
    ) where {N}
    args_ij = getindex_NamedTuple(args, size(dτ_ρ), Idx...)
    phase_ij = phase[Idx...]
    ρCp = compute_ρCp(rheology, phase_ij, args_ij)
    _K = inv(fn_ratio(compute_conductivity, rheology, phase_ij, args_ij))

    θr_dτ[Idx...], dτ_ρ[Idx...] = pt_thermal_steps(ρCp, _K, max_lxyz, Vpdτ, _dt)

    return nothing
end

@inline function _compute_pt_thermal_arrays!(
        θr_dτ, dτ_ρ, rheology, args, max_lxyz, Vpdτ, _dt, Idx::Vararg{Int, N}
    ) where {N}
    args_ij = getindex_NamedTuple(args, size(dτ_ρ), Idx...)

    ρCp = compute_ρCp(rheology, args_ij)
    _K = inv(compute_conductivity(rheology, args_ij))

    θr_dτ[Idx...], dτ_ρ[Idx...] = pt_thermal_steps(ρCp, _K, max_lxyz, Vpdτ, _dt)

    return nothing
end

"""
    update_thermal_coeffs!(pt_thermal, rheology, phase_ratios, args, dt)
    update_thermal_coeffs!(pt_thermal, rheology, args, dt)

Refresh the pseudo-transient coefficient arrays stored in `pt_thermal`.

Use this when conductivity or volumetric heat capacity changes during the solve,
for example because temperature, pressure, or phase ratios evolve. The update is
performed in place on `pt_thermal.θr_dτ` and `pt_thermal.dτ_ρ`.
"""
function update_thermal_coeffs!(
        pt_thermal::JustRelax.PTThermalCoeffs, rheology, phase_ratios, args, dt
    )
    ni = size(pt_thermal.dτ_ρ)
    @parallel (@idx ni) compute_pt_thermal_arrays!(
        pt_thermal.θr_dτ,
        pt_thermal.dτ_ρ,
        rheology,
        phase_ratios.center,
        args,
        pt_thermal.max_lxyz,
        pt_thermal.Vpdτ,
        inv(dt),
    )
    return nothing
end

function update_thermal_coeffs!(pt_thermal::JustRelax.PTThermalCoeffs, rheology, args, dt)
    ni = size(pt_thermal.dτ_ρ)
    @parallel (@idx ni) compute_pt_thermal_arrays!(
        pt_thermal.θr_dτ,
        pt_thermal.dτ_ρ,
        rheology,
        args,
        pt_thermal.max_lxyz,
        pt_thermal.Vpdτ,
        inv(dt),
    )
    return nothing
end

function update_thermal_coeffs!(
        pt_thermal::JustRelax.PTThermalCoeffs, rheology, ::Nothing, args, dt
    )
    ni = size(pt_thermal.dτ_ρ)
    @parallel (@idx ni) compute_pt_thermal_arrays!(
        pt_thermal.θr_dτ,
        pt_thermal.dτ_ρ,
        rheology,
        args,
        pt_thermal.max_lxyz,
        pt_thermal.Vpdτ,
        inv(dt),
    )
    return nothing
end

# Enthalpy formulation: stores ΔE and the capacity c at the current iterate for the update
# kernel, and builds the pseudo-time step from the same c. c never decreases within a solve.
@parallel_indices (I...) function compute_pt_thermal_arrays!(
        θr_dτ::AbstractArray, dτ_ρ, ΔE, c, T, Told, rheology, phase, args, max_lxyz, Vpdτ, _dt
    )
    I1 = I .+ 1
    args_I = (; getindex_NamedTuple(args, size(dτ_ρ), I...)..., T = T[I1...], Told = Told[I1...])
    phase_I = getindex_phase(phase, I...)
    ΔE_I, c_I = enthalpy_change_and_capacity(rheology, phase_I, args_I)
    # Within one solve the capacity of a cell never decreases: once c bounds the slope of E over
    # the iterates visited, the update cannot step back across a kink of E(T) at the solidus or
    # the liquidus.
    c_I = max(c_I, c[I...])
    ΔE[I...] = ΔE_I
    c[I...] = c_I
    _K = inv(compute_phase(compute_conductivity, rheology, phase_I, args_I))

    θr_dτ[I...], dτ_ρ[I...] = pt_thermal_steps(c_I, _K, max_lxyz, Vpdτ, _dt)

    return nothing
end
