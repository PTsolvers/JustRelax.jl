# Latent heat: cooling of a sill (1D)

## Problem and reference

A partially molten sill cools by conduction into colder rock. Crystallization releases
latent heat, which delays cooling. The setup is that of K. Stüwe, *Thermal buffering
effects at the solidus. Implications for the equilibration of partially melted
metamorphic rocks*, Tectonophysics 248 (1995), 39–51,
[doi:10.1016/0040-1951(94)00282-E](https://doi.org/10.1016/0040-1951(94)00282-E).

Without latent heat, the temperature at distance ``z`` from the middle of a sill of
thickness ``d`` has the analytical solution

```math
T(z, t) = T_b + \frac{T_i - T_b}{2}\left[
\operatorname{erf}\left(\frac{d/2 + z}{2\sqrt{\kappa t}}\right) +
\operatorname{erf}\left(\frac{d/2 - z}{2\sqrt{\kappa t}}\right)\right].
```

With latent heat there is no closed solution. That case is checked by comparing two
independent formulations of the energy equation, temperature and enthalpy, over a range
of time steps.

## Setup

| Item | Value |
|---|---|
| Domain | 300 km from the middle of the sill upward, 120 cells; 4 identical columns |
| Sill | ``d`` = 50 km, initially at ``T_i`` = 1000 °C |
| Host rock | ``T_b`` = 400 °C |
| Material | ``\rho`` = 2800 kg/m³, ``k`` = 2.5 W/m/K, ``c_p`` = 1100 J/kg/K |
| Latent heat | 320 kJ/kg |
| Melting | Between 600 °C and 1200 °C, melt fraction exponential in temperature |
| Boundary conditions | No flux at the sill centre and the sides, 400 °C at the top |
| Time | 250 Myr; steps of 0.5, 1 and 2 Myr |

## How to run

```sh
julia --project=miniapps --startup-file=no miniapps/benchmarks/thermal_diffusion/latent_heat/CoolingSill_Stuewe1995.jl
```

## Results

![Temperature profile at 250 Myr and centre temperature against time for the enthalpy formulation: with latent heat the sill centre stays hotter than the analytical solution without latent heat](../../assets/benchmark_latent_heat.png)

Time at which the centre of the sill cools to the solidus (600 °C):

| Case | ``\Delta t`` = 0.5 Myr | ``\Delta t`` = 1 Myr | ``\Delta t`` = 2 Myr |
|---|---|---|---|
| No latent heat, analytical | 65.7 Myr | | |
| No latent heat, numerical | | 66.5 Myr | |
| Latent heat, enthalpy formulation | 202.0 Myr | 202.2 Myr | 202.5 Myr |
| Latent heat, temperature formulation | 200.4 Myr | 204.4 Myr | 205.4 Myr |

Without latent heat, the centre temperature stays within 6.8 K of the analytical solution
at a step of 1 Myr. Latent heat delays the solidus by a factor of three. The two
formulations agree within 1.5 %, and the enthalpy formulation depends much less on the
time step.

## Notes

Pseudo-transient thermal diffusion solver, relative tolerance ``10^{-8}``, CPU backend, single
process.
