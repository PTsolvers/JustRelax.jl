# Benchmarks

Benchmarks compare JustRelax.jl solutions against analytical solutions,
manufactured solutions, or published community results. The selection follows the
[ASPECT benchmark chapter](https://aspect-documentation.readthedocs.io/en/latest/user/benchmarks/index.html),
restricted to the problems JustRelax.jl can run. Solvers are the accelerated
pseudo-transient Stokes solver (APT), the self-tuned dynamic relaxation solver
([DYREL](../DYREL.md)), and [variational Stokes](../variational_stokes.md).

Scripts are in [`miniapps/`](https://github.com/PTsolvers/JustRelax.jl/tree/main/miniapps);
run them from the repository root with
`julia --project=miniapps --startup-file=no <script>`.

| Benchmark | Dim. | Solver(s) | Compared | Status |
|---|---|---|---|---|
| [SolCx](SolCx.md) | 2D | APT, DYREL | L2 velocity/pressure error vs resolution | Page available |
| [SolKz](SolKz.md) | 2D | APT, DYREL | L2 velocity/pressure error vs resolution | Page available |
| [Inclusion (SolVi)](SolVi.md) | 2D, 3D | APT, DYREL | L2 error vs analytical inclusion solution | Page available |
| [Burstedde](Burstedde.md) | 3D | APT, DYREL | L2 error vs manufactured solution | Page available |
| [Taylor-Green](TaylorGreen.md) | 3D | APT, DYREL | L2 velocity/pressure error vs resolution | Page available |
| [Blankenbach](Blankenbach.md) | 2D | APT, DYREL | Nusselt number and Vrms vs published values | Page available |
| [van Keken thermochemical](VanKeken.md) | 2D | DYREL | First Vrms peak vs published range | Page available |
| [Rayleigh-Taylor, free surface](RayleighTaylorFreeSurface.md) | 2D | Variational | Drunken-sailor instability with and without stabilization | Page available |
| [Crameri et al., case 1](Crameri.md) | 2D | Variational | Topography relaxation vs analytical decay | Page available |
| Crameri et al., case 2 | 2D | Variational | Dynamic topography vs published range | Planned |
| [Sinking block](SinkingBlock.md) | 2D | APT, DYREL | Sinking velocity vs viscosity contrast | Page available |
| [Viscoelastic stress build-up](StressBuildUp.md) | 2D | APT, DYREL | Stress vs analytical Maxwell curve | Page available |
| [Viscoelastic-plastic shear bands](ShearBand2D.md) | 2D | APT, DYREL, variational | Shear-band pattern, stress vs Maxwell curve | Page available |
| [Viscoelastoplastic simple shear](SimpleShear.md) | 2D | DYREL | Stress vs analytical solution | Page available |
| [Latent heat (cooling sill)](LatentHeat.md) | 1D | Thermal diffusion | Temperature vs analytical solution; enthalpy vs temperature formulation | Page available |
| [Onset of convection](OnsetOfConvection.md) | 2D | DYREL | Growth rate and critical Rayleigh number vs linear stability | Page available |
| Tosi et al. (2015) | 2D | APT | Nusselt number, Vrms, viscosity range | Planned |
| [Rayleigh-Taylor instability](RayleighTaylor.md) | 2D | DYREL | Growth rate vs Ramberg (1968) | Page available |
| Polydiapirism | 2D | APT | Qualitative, Weinberg & Schmeling (1992) | Planned |
| Stokes' law | 3D | APT | Terminal velocity vs Stokes' law | Planned |
| NSinker | 3D | APT | Iteration count vs viscosity contrast | Planned |
| Slab detachment | 2D | APT | Necking width vs time, Schmalholz (2011) | Planned |
| [Power-law channel flow](ChannelFlow.md) | 2D | DYREL | L2 velocity error vs resolution | Page available |
| Spiegelman et al. (2016) | 2D | APT | Nonlinear convergence, shear-band angle | Planned |
| [Layered flow](LayeredFlow.md) | 2D | DYREL | L2 velocity error vs resolution | Page available |
| [Donea & Huerta](DoneaHuerta.md) | 2D | DYREL | L2 velocity/pressure error vs resolution | Page available |
| [Viscosity grooves](ViscosityGrooves.md) | 2D | DYREL | L2 velocity/pressure error vs resolution | Page available |
| [Viscoelastic relaxation](ViscoelasticRelaxation.md) | 2D | DYREL | Stress decay vs analytical Maxwell curve | Page available |
| Viscoelastic sheared torsion | 2D | APT | Analytical solution | Planned |
| Bending beam | 2D | APT | Beam-tip recovery, Gerya (2010) | Planned |
| Brittle wedges, Buiter et al. | 2D | APT | Wedge taper, shear-band angles | Planned |

Script paths are relative to `miniapps/`. "Planned" entries list the intended
solver; it may change when the script is written.
