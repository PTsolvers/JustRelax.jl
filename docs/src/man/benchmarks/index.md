# Benchmarks

Benchmarks compare JustRelax.jl solutions against analytical solutions,
manufactured solutions, or published community results. The selection follows the
[ASPECT benchmark chapter](https://aspect-documentation.readthedocs.io/en/latest/user/benchmarks/index.html),
restricted to the problems JustRelax.jl can run. Every benchmark is solved with the
self-tuned dynamic relaxation solver ([DYREL](../DYREL.md)) or its
[variational](../variational_stokes.md) version.

Scripts are in [`miniapps/`](https://github.com/PTsolvers/JustRelax.jl/tree/main/miniapps);
run them from the repository root with
`julia --project=miniapps --startup-file=no <script>`.

| Benchmark | Dim. | Solver(s) | Compared | Status |
|---|---|---|---|---|
| [SolCx](SolCx.md) | 2D | DYREL | L1 velocity/pressure error vs resolution | Page available |
| [SolKz](SolKz.md) | 2D | DYREL | L1 velocity/pressure error vs resolution | Page available |
| [Inclusion (SolVi)](SolVi.md) | 2D, 3D | DYREL | L1 error vs analytical inclusion solution | Page available |
| [Burstedde](Burstedde.md) | 3D | DYREL | L2 error vs manufactured solution | Page available |
| [Taylor-Green](TaylorGreen.md) | 3D | DYREL | L2 velocity/pressure error vs resolution | Page available |
| [Blankenbach](Blankenbach.md) | 2D | DYREL | Nusselt number and Vrms vs published values | Page available |
| [van Keken thermochemical](VanKeken.md) | 2D | DYREL | First Vrms peak vs published range | Page available |
| [Rayleigh-Taylor, free surface](RayleighTaylorFreeSurface.md) | 2D | Variational | Drunken-sailor instability with and without stabilization | Page available |
| [Crameri et al., case 1](Crameri.md) | 2D | Variational | Topography relaxation vs analytical decay | Page available |
| [Crameri et al., case 2](Crameri.md) | 2D | Variational | Dynamic topography vs published curves | Page available |
| [Sinking block](SinkingBlock.md) | 2D | DYREL | Sinking velocity vs viscosity contrast | Page available |
| [Viscoelastic stress build-up](StressBuildUp.md) | 2D | DYREL | Stress vs analytical Maxwell curve | Page available |
| [Viscoelastic-plastic shear bands](ShearBand2D.md) | 2D | DYREL | Shear-band pattern, stress vs Maxwell curve | Page available |
| [Viscoelastoplastic simple shear](SimpleShear.md) | 2D | DYREL | Stress vs analytical solution | Page available |
| [Latent heat (cooling sill)](LatentHeat.md) | 1D | Thermal diffusion | Temperature vs analytical solution; enthalpy vs temperature formulation | Page available |
| [Onset of convection](OnsetOfConvection.md) | 2D | DYREL | Growth rate and critical Rayleigh number vs linear stability | Page available |
| [Tosi et al. (2015), cases 1-2](Tosi.md) | 2D | DYREL | Nusselt number, Vrms, viscosity range vs published values | Page available |
| [Rayleigh-Taylor instability](RayleighTaylor.md) | 2D | DYREL | Growth rate vs Ramberg (1968) | Page available |
| [Polydiapirism](Polydiapirism.md) | 2D | DYREL | Density snapshots and Vrms vs ASPECT, qualitative | Page available |
| [Stokes' law](StokesLaw.md) | 3D | DYREL | Sinking velocity vs Stokes' law with wall correction | Page available |
| [NSinker](NSinker.md) | 3D | DYREL | Iteration count vs viscosity contrast | Page available |
| [Slab detachment](SlabDetachment.md) | 2D | DYREL | Necking width vs time, Schmalholz (2011) | Page available |
| [Power-law channel flow](ChannelFlow.md) | 2D | DYREL | L2 velocity error vs resolution | Page available |
| [Layered flow](LayeredFlow.md) | 2D | DYREL | L2 velocity error vs resolution | Page available |
| [Donea & Huerta](DoneaHuerta.md) | 2D | DYREL | L2 velocity/pressure error vs resolution | Page available |
| [Manufactured solution](ManufacturedSolution.md) | 2D | DYREL | L2 velocity/pressure error vs resolution with variable viscosity and nonzero divergence | Page available |
| [Viscosity grooves](ViscosityGrooves.md) | 2D | DYREL | L2 velocity/pressure error vs resolution | Page available |
| [Viscoelastic relaxation](ViscoelasticRelaxation.md) | 2D | DYREL | Stress decay vs analytical Maxwell curve | Page available |
| Viscoelastic sheared torsion | 2D | DYREL | Analytical solution | Planned |
| [Bending beam](BendingBeam.md) | 2D | DYREL | Beam-tip deflection and recovery, Keller et al. (2013) | Page available |
| Brittle wedges, Buiter et al. | 2D | DYREL | Wedge taper, shear-band angles | Planned |

The SolCx, SolKz, and SolVi pages report L1 errors, the norm for which T. Duretz et al. (2011),
[doi:10.1029/2011GC003567](https://doi.org/10.1029/2011GC003567), give the expected orders.

Script paths are relative to `miniapps/`. "Planned" entries list the intended
solver; it may change when the script is written.
