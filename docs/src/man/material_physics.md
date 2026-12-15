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
`enthalpy` keyword. Both solve for the temperature $T$ at the end of a time step
$\Delta t$ that starts from $T^{\text{old}}$ (`Told`), and accept the same
`rheology`, `args` and boundary conditions. They differ only in the storage
term of the backward-Euler energy balance

```math
\frac{\Delta E}{\Delta t} = \nabla\cdot(\kappa\nabla T) + S,
\qquad
S = H_r + H + \boldsymbol{\tau}:\boldsymbol{\dot\varepsilon} + \alpha T \frac{DP}{Dt},
```

where $\kappa$ is the thermal conductivity, $H_r$ the radioactive heat
production of the `rheology`, $H$ the source field `thermal.H`, and the last two
terms are the shear and adiabatic heating of the
[heat-diffusion equation](./equations_basic.md#Heat-diffusion).

- `enthalpy = false` (the default), the temperature formulation, stores

  ```math
  \Delta E = \rho C_p^{\text{app}} \left(T - T^{\text{old}}\right),
  \qquad
  C_p^{\text{app}} = C_p + Q_L \frac{\partial\phi}{\partial T},
  ```

  with $\rho$ and $C_p$ evaluated at the current iterate. Latent heat enters
  through the apparent heat capacity $C_p^{\text{app}}$: a
  `Latent_HeatCapacity` phase adds $Q_L\,\partial\phi/\partial T$, with the
  latent heat $Q_L$ and the derivative of the melt fraction $\phi$ read from a
  `dϕdT` field in `args` that is computed before the solve
  (`compute_melt_fraction_derivative!`) and held fixed during it. A cell that
  crosses part of the melting interval in one step therefore absorbs the latent
  heat of the old temperature. Energy is conserved only for constant $\rho C_p$.
- `enthalpy = true`, the enthalpy formulation, stores the enthalpy change over the step,

  ```math
  \Delta E(T) = \rho\left(T^{\text{old}}, P\right)
  \left[h(T) - h\left(T^{\text{old}}\right)
  + Q_L\left(\phi(T) - \phi\left(T^{\text{old}}\right)\right)\right],
  \qquad
  h(T) = \int^{T} C_p\left(T'\right)\,\mathrm{d}T',
  ```

  with the melt fraction at the current iterate, clamped to $[0, 1]$. Here $h$
  is the specific enthalpy of the heat-capacity law, returned by GeoParams'
  `compute_enthalpy`. The latent heat follows the converged temperature, and a
  converged step conserves sensible plus latent energy to the solver tolerance
  for any heat-capacity law with an enthalpy. Every phase therefore needs a
  heat-capacity law with a `compute_enthalpy` method. The formulation takes
  $Q_L$ from `Latent_HeatCapacity` and needs the `rheology` method of the
  solver. It ignores `dϕdT`, so scripts may keep or drop it.

A phase diagram from MAGEMin tabulates a heat capacity that already contains the
latent heat of melting, and its enthalpy is built from that heat capacity. Give
such a phase its `Cp` from the phase diagram alone, never wrapped in
`Latent_HeatCapacity`, or the latent heat is counted twice.

In the enthalpy formulation, the density is evaluated at $T^{\text{old}}$ and the current
pressure $P$, and held fixed during the solve. Both melt fractions, $\phi(T)$ and
$\phi(T^{\text{old}})$, are also evaluated at the current pressure, so melting driven by a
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

In pseudo-iteration $k$, the enthalpy formulation updates the temperature of each
cell from the residual of the energy balance,

```math
R^k = -\frac{\Delta E\left(T^k\right)}{\Delta t} - \nabla\cdot\boldsymbol{q}^k + S,
\qquad
T^{k+1} = T^k + \frac{\Delta\tau_\rho\, R^k}{1 + \Delta\tau_\rho\, c^k / \Delta t},
```

where $\boldsymbol{q}$ is the relaxed diffusive flux and $\Delta\tau_\rho$ the
pseudo-time step. The capacity $c^k$ of the cell is rebuilt in every iteration,
with or without phase ratios, as the largest of the secant, the tangent, and the
capacity of the previous iteration of the same solve:

```math
c^k = \max\left(\frac{\Delta E\left(T^k\right)}{T^k - T^{\text{old}}},\;
\frac{\partial E}{\partial T}\left(T^k\right),\; c^{k-1}\right),
\qquad
\frac{\partial E}{\partial T} = \rho\left(T^{\text{old}}, P\right)
\left[C_p(T) + Q_L \frac{\partial\phi}{\partial T}\right],
```

with $c^{-1} = 0$ at the start of each solve and $\partial\phi/\partial T = 0$
outside the melting interval. The secant is omitted when
$|T^k - T^{\text{old}}| \le \sqrt{\epsilon}\,\max(|T^k|, |T^{\text{old}}|)$,
where $\epsilon$ is the machine epsilon, because the quotient loses its
accuracy there. The pseudo-time step uses $c^k$ in place of $\rho C_p$. Keeping
$c$ from decreasing stops the iteration from oscillating across the solidus or
the liquidus; in narrow melting intervals it can cost iterations.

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

## Regularizing strain softening

Local strain softening makes the solution depend on the mesh. [`regularize_strain!`](@ref JustRelax.JustRelax2D.regularize_strain!)
replaces the accumulated plastic strain read by the softening law with its
implicit-gradient average over a length `ℓ`; see
[Nonlocal regularization](@ref "Nonlocal regularization") for the equations.

```julia
regularize_strain!(stokes.EII_pl, ℓ, grid, igg; ϕ = nothing, m = 1, rtol = 1e-6, maxiter = 100_000)
```

`stokes.EII_pl` is overwritten. `ℓ` is in the units of `grid`, so nondimensionalize it
together with the coordinates; `ℓ = 0` leaves the field unchanged. Pass the model's
[`RockRatio`](@ref JustRelax.JustRelax2D.RockRatio) as `ϕ` to keep strain from leaking into the sticky air.
Set `m > 1` (e.g. `m = 2`) for the over-nonlocal variant, which also keeps the plastic
strain itself from collapsing into one cell; see
[Nonlocal regularization](@ref "Nonlocal regularization").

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
- With `m = 1`, check the width of the local strain carried by the particles as well: if
  it still narrows with the cell size, use `m > 1`.
- `ℓ` must span at least one cell in the coarsest direction crossed by the bands, so
  that a band covers 4 or more cells.
- Keep `ℓ` fixed in physical units when changing resolution: band width should then
  converge as the mesh is refined. A band that narrows with the cell size indicates that
  `ℓ` is not resolved.
- The cost per call grows with `ℓ / Δx` (about 50 iterations for `ℓ` of a few cells),
  and is small compared with a Stokes solve.

An error is thrown when the residual does not reach `rtol * maximum(abs, EII_pl)` within
`maxiter` iterations.

### Crack-band scaling

Where the cells are too coarse for `ℓ` to span one, [`crack_band_strain!`](@ref JustRelax.JustRelax2D.crack_band_strain!)
is the alternative ([Bažant & Oh, 1983](https://doi.org/10.1007/BF02486267)). It takes the
same place in the time step and needs no solve:

```julia
particle2centroid!(stokes.EII_pl, pEII, particles)
crack_band_strain!(stokes.EII_pl, h_ref, grid)
```

The strain is multiplied by `h / h_ref`, with `h` the geometric mean of the cell widths, so
the strain bounds of the softening law hold in cells of size `h_ref` and the slip `E h`
that softens a band is the same at every resolution. Bands stay one cell wide: their
width, spacing and orientation still depend on the mesh.

## Multiple phases per cell

With particles, a cell rarely holds a single phase. `PhaseRatios` stores the
volume fraction of each phase at cell centers (`center`), vertices (`vertex`),
velocity nodes (`Vx`, `Vy`, `Vz`) and, in 3D, edge midpoints (`xy`, `yz`, `xz`).
`update_phase_ratios!` computes each fraction from the particles within half a
cell of the node, weighted by their bilinear distance to it:

![Two-phase particles on a grid of 3 by 2 cells, with the phase-ratio nodes at cell centers, vertices and velocity faces, and the sampling region of one center, one vertex and one Vx node](../assets/phase_ratios.svg)

*Phase-ratio nodes of a 2D grid and the particles sampled by one center, one vertex and one `Vx` node.*

Every routine above has a method taking `PhaseRatios`:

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
