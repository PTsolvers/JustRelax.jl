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

## Regularizing strain softening

Local strain softening makes the solution depend on the mesh. [`regularize_strain!`](@ref JustRelax.JustRelax2D.regularize_strain!)
replaces the accumulated plastic strain read by the softening law with its
implicit-gradient average over a length `ℓ`; see
[Nonlocal regularization](@ref "Nonlocal regularization") for the equations.

```julia
regularize_strain!(stokes.EII_pl, ℓ, grid, igg; ϕ = nothing, rtol = 1e-6, maxiter = 100_000)
```

`stokes.EII_pl` is overwritten. `ℓ` is in the units of `grid`, so nondimensionalize it
together with the coordinates; `ℓ = 0` leaves the field unchanged. Pass the model's
[`RockRatio`](@ref JustRelax.JustRelax2D.RockRatio) as `ϕ` to keep strain from leaking into the sticky air.

### With particles

Call it once per time step, right after the plastic strain is interpolated from the
particles, and send only the strain increment of the step back to the particles:

```julia
particle2centroid!(stokes.EII_pl, pEII, particles)
regularize_strain!(stokes.EII_pl, ℓ, grid, igg; ϕ)

EII_old .= stokes.EII_pl
solve_DYREL!(stokes, ...)                   # accumulates the local plastic strain increment
EII_old .= stokes.EII_pl .- EII_old
centroid2particle!(pΔEII, EII_old, particles)
pEII.data .+= pΔEII.data
```

The particles keep the local strain history; only the grid field that softening reads is
averaged. Averaging a field that is not reloaded between calls averages it again at every
call, and the effective length grows with time.

### Choosing `ℓ`

- A regularized band is about `4ℓ` wide.
- `ℓ` must span at least one cell in the coarsest direction crossed by the bands, so
  that a band covers 4 or more cells.
- Keep `ℓ` fixed in physical units when changing resolution: band width should then
  converge as the mesh is refined. A band that narrows with the cell size indicates that
  `ℓ` is not resolved.
- The cost per call grows with `ℓ / Δx` (about 50 iterations for `ℓ` of a few cells),
  and is small compared with a Stokes solve.

An error is thrown when the residual does not reach `rtol * maximum(abs, EII_pl)` within
`maxiter` iterations.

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
