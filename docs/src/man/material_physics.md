# Material physics

[JustRelax.jl](https://github.com/PTsolvers/JustRelax.jl) delegates every
material-property computation to
[GeoParams.jl](https://github.com/JuliaGeodynamics/GeoParams.jl). A model
describes its materials once, as a tuple of `MaterialParams`, and passes that
tuple — conventionally called `rheology` — to the solvers, which evaluate the
properties they need on the fly.

## The rheology tuple

One `SetMaterialParams` entry per phase, with `Phase` matching the phase index
carried by the particles:

```julia
rheology = (
    SetMaterialParams(;
        Phase             = 1,
        Density           = ConstantDensity(; ρ = 2700),
        HeatCapacity      = ConstantHeatCapacity(; Cp = 1050.0),
        Conductivity      = ConstantConductivity(; k = 3.0),
        ShearHeat         = ConstantShearheating(1.0NoUnits),
        CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0e22),)),
        Gravity           = ConstantGravity(; g = 9.81),
    ),
    SetMaterialParams(;
        Phase             = 2,
        Density           = ConstantDensity(; ρ = 3300),
        HeatCapacity      = ConstantHeatCapacity(; Cp = 1050.0),
        Conductivity      = ConstantConductivity(; k = 3.0),
        CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0e21),)),
    ),
)
```

Each field accepts any GeoParams law of the corresponding kind, from constant
values to pressure- and temperature-dependent laws; see
[Constitutive equations](@ref) for the deformation laws in
`CompositeRheology`, and the
[GeoParams documentation](https://juliageodynamics.github.io/GeoParams.jl/dev/)
for the full catalogue.

## Evaluating properties

Laws that depend on the model state are evaluated from an `args` named tuple
holding the fields they read — temperature, pressure, and the time step:

```julia
args = (; T = thermal.T, P = stokes.P, dt = dt)
```

The routines that consume `rheology` and `args` are:

| Routine | Property read | Written to |
|---------|---------------|------------|
| `compute_viscosity!` | `CompositeRheology` | `stokes.viscosity.η`, `η_vep` |
| `compute_ρg!` | `Density`, `Gravity` | `ρg` |
| `heatdiffusion_PT!`, `PTThermalCoeffs` | `Conductivity`, `HeatCapacity`, `Density`, `RadioactiveHeat` | `thermal.T`, PT coefficients |
| `compute_shear_heating!` | `ShearHeat` | `thermal.shear_heating` |
| `compute_melt_fraction!` | `Melting` | melt fraction field |

The Stokes and thermal solvers call the first three internally when they are
given `rheology`; calling them directly is useful to initialize a model or to
diagnose a state between time steps.

## Latent heat and the thermal formulation

`heatdiffusion_PT!` stores energy in one of two ways, chosen with the
`enthalpy` keyword. Both solve for temperature and accept the same `rheology`,
`args` and boundary conditions.

- `enthalpy = false` (the default), the temperature formulation, stores `ρCp (T - Told) / Δt`.
  Latent heat enters through an apparent heat capacity: a
  `Latent_HeatCapacity` phase adds `Q_L dϕ/dT`, read from a `dϕdT` field in
  `args` that is computed before the solve (`compute_melt_fraction_derivative!`)
  and held fixed during it. A cell that crosses part of the melting interval in
  one step therefore absorbs the latent heat of the old temperature. Energy is
  conserved only for constant `ρCp`.
- `enthalpy = true`, the enthalpy formulation, stores the enthalpy change over the step,
  `ρ(Told) [h(T) - h(Told) + Q_L (ϕ(T) - ϕ(Told))]`, with the melt fraction at
  the current iterate, clamped to [0, 1]. Here `h` is the specific enthalpy of the heat-capacity
  law, the integral of `Cp` over temperature returned by GeoParams' `compute_enthalpy`. The
  latent heat follows the converged temperature, and a converged step conserves
  sensible plus latent energy to the solver tolerance for any heat-capacity law
  with an enthalpy. Every phase therefore needs a heat-capacity law with a
  `compute_enthalpy` method. The formulation takes `Q_L` from `Latent_HeatCapacity`
  and needs the `rheology` method of the solver. It ignores `dϕdT`, so scripts may
  keep or drop it.

A phase diagram from MAGEMin tabulates a heat capacity that already contains the
latent heat of melting, and its enthalpy is built from that heat capacity. Give
such a phase its `Cp` from the phase diagram alone, never wrapped in
`Latent_HeatCapacity`, or the latent heat is counted twice.

In the enthalpy formulation, the density is evaluated at `Told` and the current
pressure, and held fixed during the solve. Both melt fractions, `ϕ(T)` and
`ϕ(Told)`, are also evaluated at the current pressure, so melting driven by a
pressure change at constant temperature, such as decompression melting, adds no
latent heat. The temperature formulation has the same limitation.

Use the enthalpy formulation for models with latent heat, especially when a time
step can move cells across a large part of the melting interval:

```julia
heatdiffusion_PT!(
    thermal, pt_thermal, thermal_bc, rheology, args, dt, grid;
    kwargs = (; phase = phase_ratios, enthalpy = true),
)
```

The enthalpy update and its pseudo-time step use a capacity per cell, rebuilt in every
iteration with or without phase ratios: the largest of the secant `ΔE / (T - Told)`, the
tangent `∂E/∂T`, and the capacity of the previous iteration of the same solve. Keeping it
from decreasing stops the iteration from oscillating across the solidus or the liquidus;
in narrow melting intervals it can cost iterations.

After such a solve, `thermal.ΔE` holds the enthalpy change per unit volume between
`Told` and the returned `T` at cell centers, for diagnostics and plots, and
`thermal.capacity` the last capacity. The temperature formulation writes neither.

Without latent heat and with constant `ρ` and `Cp` the two formulations give
the same temperature.

## Tensile cap plasticity

`DruckerPragerCap` uses a local damped Newton return map in the PT and DYREL
stress updates, including their variational forms. It solves the stress invariant,
physical pressure and plastic multiplier together, including tensile opening at
zero deviatoric stress. The Jacobian is computed with ForwardDiff on StaticArrays.
Active cap plasticity requires a finite, positive bulk modulus and timestep;
the Stokes solvers throw before iterating when a phase combines
`DruckerPragerCap` with an incompressible elasticity.
Ordinary Drucker–Prager materials retain their analytical correction. After each
solve, the plastic multiplier is available in `stokes.λ` (and `stokes.λv` at
vertices in 2D). Both the cone and the cap are evaluated at the effective pressure
`P - Pf` when a fluid pressure is passed; see
[Fluid pressure](@ref "Fluid pressure").

Viscosity remains fixed within each local return map and is updated by the existing
outer rheology iteration. Softening history is fixed during the solve and accumulated
after the physical timestep. An unsuccessful local solve propagates nonfinite
stresses to the solver's residual checks; it is not accepted as an elastic state.
See [Constitutive equations](@ref) for the material laws.

## Multiple phases per cell

With particles, a cell rarely holds a single phase. `PhaseRatios` stores the
volume fraction of each phase at cell centers, vertices, and velocity nodes,
and every routine above has a method taking it:

```julia
compute_ρg!(ρg, phase_ratios, rheology, args)
compute_viscosity!(stokes, phase_ratios, args, rheology, viscosity_cutoff)
```

The property is evaluated per phase and averaged with those fractions as
weights, so a partly filled cell gets an intermediate value rather than the
property of its dominant phase.

Models with a sticky-air layer pass the index of the air phase as `air_phase`.
That phase is then dropped from the average and the remaining fractions are
renormalized, which yields the property of the rock alone — what the
free-surface and variational solvers expect, since they weight the result by a
rock volume fraction of their own.
