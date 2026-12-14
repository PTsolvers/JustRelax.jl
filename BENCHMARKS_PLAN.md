# Benchmark section plan

Goal: add a "Benchmarks" section to the JustRelax.jl manual, modelled on the
[ASPECT benchmark chapter](https://aspect-documentation.readthedocs.io/en/latest/user/benchmarks/index.html),
reproducing every ASPECT benchmark that JustRelax can run with no or minimal
changes to `src/`.

**Solvers.** Every benchmark is run with DYREL (`solve_DYREL!`) or its
variational version (`solve_VariationalDYREL!`) only. The accelerated
pseudo-transient (APT) solvers are not benchmarked: no APT runs, figures,
tables, or comparison curves on the benchmark pages, and no new APT miniapps.
Where only an APT script exists (paths under `miniapps/benchmarks/` in the
tables below), it is a starting point for a DYREL script, not the benchmark.

Feasibility below comes from the ASPECT index, the miniapp and test file names,
and the exported boundary conditions. Items marked **verify** were not run or
read in detail; confirm them before starting that page.

## 1. Feasibility of the ASPECT benchmarks

### Tier A: script already exists (docs page and figures only)

| ASPECT benchmark | JustRelax script | Existing test | Notes |
|---|---|---|---|
| SolCx | `miniapps/benchmarks/stokes2D/solcx/SolCx.jl`, `miniapps/DYREL2D/solcx/SolCx_DYREL.jl` | `test_SolBenchmarks_DYREL.jl` | L1 error vs resolution via `RunStokesBench2D.jl` (`runtype = :multiple`) |
| SolKz | `stokes2D/solkz/SolKz.jl`, `DYREL2D/solkz/SolKz_DYREL.jl` | same | `SolKz_DYREL_VS_convergence.jl` already does a convergence study |
| "Inclusion" (SolVi) | `stokes2D/solvi/SolVi.jl`, `stokes3D/solvi/SolVi3D.jl`, DYREL variants | same | Also `SolViEl.jl` (viscoelastic inclusion, not in ASPECT) |
| Burstedde | `stokes3D/burstedde/Burstedde.jl`, `DYREL3D/benchmarks/burstedde/` | **verify** | 3D |
| Blankenbach | `stokes2D/Blankenbach2D/Benchmark2D_sgd.jl` (+ scaled, WENO5, DYREL) | `test_Blankenbach.jl` | Page `man/Blankenbach.md` exists; move it into the new section and add the Nu/Vrms table for cases 1a-1c, 2a |
| van Keken thermochemical | `stokes2D/VanKeken/VanKeken.jl`, `DYREL2D/VanKeken/` | `test_VanKeken.jl` | Plot Vrms(t) against the published curve |
| Rayleigh-Taylor with free surface | `stokes2D/free_surface_stabilization/RayleighTaylor2D.jl` (+ variational, DYREL, 3D) | **verify** | Kaus et al. (2010) setup; show drunken-sailor instability with and without stabilization |
| Crameri et al. | `stokes2D/free_surface_stabilization/Crameri2D.jl` | **verify** | **Verify** which case it implements (1: topography relaxation, 2: dynamic topography); add the other |
| Sinking block | `stokes2D/sinking_block/SinkingBlock2D.jl` (+ WENO5, DYREL) | **verify** | Velocity vs viscosity contrast curve (Gerya 2010) |
| Viscoelastic stress build-up | `stokes2D/elastic_buildup/Elastic_BuildUp.jl` (+ DYREL) | **verify** | Analytical Maxwell curve |
| Viscoelastic-plastic shear bands | `stokes2D/shear_band/ShearBand2D.jl` and variants | **verify** | Page `man/ShearBand2D.md` exists; compare against the Kaus (2010) and Gerya (2019) setups, adjust parameters if they differ |
| Viscoelastoplastic simple shear | `DYREL2D/shear_band/ShearBand2D_DYREL_SimpleShearPeriodic.jl` | `test_dyrel_periodic_2D.jl` | **Verify** it matches the ASPECT 0D setup; may need a homogeneous variant |
| Latent heat | `thermal_diffusion/latent_heat/CoolingSill_Stuewe1995.jl` | **verify** | Different problem from the ASPECT cookbook (cooling sill, not flow through a phase transition); present it as the JustRelax latent-heat benchmark |

Already in JustRelax but not in ASPECT, worth a page: Taylor-Green 3D
(`stokes3D/taylor_green/`), thermal diffusion analytical solutions
(`thermal_diffusion/diffusion/`), shear heating, thermal stress around a magma
chamber.

### Tier B: new miniapp, no `src/` change expected

| ASPECT benchmark | What is needed | Reference quantity |
|---|---|---|
| Onset of convection | Blankenbach script with a small sinusoidal perturbation, short run, scan Ra | Critical Ra from the sign of the Vrms growth rate: 8π⁴ ≈ 779.27 for a unit-aspect cell, 27π⁴/4 ≈ 657.51 for a √2 cell (free slip) |
| Tosi et al. (2015), cases 1-2 (and 3-5 if cheap) | Blankenbach script plus a custom temperature/depth-dependent viscosity with a plastic stress limiter | Nu, Vrms, min/max viscosity tables |
| Newton set: Tosi et al. | Same as above | Reuse page |
| Rayleigh-Taylor instability (free slip) | Two-layer setup from the van Keken script | Analytical growth rate (Ramberg 1968) |
| Polydiapirism | Three-layer Rayleigh-Taylor with particles | Qualitative, Weinberg & Schmeling (1992) |
| Stokes' law | `miniapps/convection/RisingBlob3D/Blob3D.jl` with a rigid sphere and large box | Terminal velocity vs Stokes law with wall correction |
| NSinker | `stokes3D/shear_band/MultipleInclusions3D.jl` as a starting point | Iteration count vs viscosity contrast (solver robustness, no analytical solution) |
| Slab detachment | Power-law slab hanging in a linear mantle, free slip | Necking width vs time, Schmalholz (2011) |
| Newton set: nonlinear channel flow | Power-law channel, Dirichlet inflow/outflow profile | Analytical velocity profile |
| Layered flow with viscosity contrast | Two-layer flow with analytical solution | L2 velocity error |
| Donea & Huerta | Manufactured body force written into the `ρg` arrays, no slip | L2 velocity/pressure convergence |
| Viscosity grooves | Manufactured solution, same approach | L2 convergence |
| Viscoelastic relaxation | Elastic build-up script, load then hold | Analytical Maxwell decay |
| Viscoelastic sheared torsion | **Verify** the ASPECT setup first | Analytical |
| Bending beam | Viscoelastic beam with particles in a weak medium, Gerya (2010) | Beam tip recovery curve |
| Buiter et al. (2008, 2016) brittle wedges | Sticky air, frictional basal layer, moving wall | Stretch goal; wedge taper and shear-band angles |

### Tier C: blocked on a small `src/` feature

| ASPECT benchmark | Missing feature |
|---|---|
| Viscous half-space loading | Surface traction (load) boundary condition |
| Viscoelastic half-space loading | Same |
| 2D elastic line loading | Same |
| Viscoelastic plate flexure, lithosphere flexure with infill | Same; a dense block under sticky air is a possible approximation without `src/` changes |

All five unlock together once a surface-load boundary condition exists.

### Not feasible

| Reason | ASPECT benchmarks |
|---|---|
| Spherical, cylindrical, or annulus Stokes (`GeometryAnnulus` exists in `src/grid/`; **verify** solver support before ruling out) | Bunge et al., hollow sphere, 2D annulus, time-dependent annulus, advection in annulus, Davies et al., Zhong et al. (1993), spherical NSinker |
| Gravity/geoid postprocessing | Thin shell gravity, thick shell gravity, gravity from mantle density, geoid spectral comparison |
| Anelastic compressible convection | King et al., compressibility formulations, entropy adiabat, Tan & Gurnis |
| Two-phase flow, melt, reactions | Solitary wave, magmatic shear bands, water solubility, operator splitting |
| Grain size, anelasticity | Grain size pinned state, Yamauchi & Takei |
| Surface processes | Diffusion of hill |
| Method-specific to ASPECT | van Keken with VOF, van Keken adaptive smoothing |
| DYREL does not converge (Drucker-Prager cases at 5 and 12.5 mm/yr stall at order-one residuals) | Newton set: Spiegelman et al. (2016) |
| Belongs in JustPIC docs | Particle distribution, particle integration scheme, advection stabilization, finite strain, rigid shear |

## 2. Docs structure

- New top-level `"Benchmarks"` entry in the `pages` list of `docs/make.jl`,
  between "User guide" and "Examples".
- Pages in `docs/src/man/benchmarks/`, grouped as ASPECT readers expect:
  - Overview (`index.md`): table of all benchmarks with dimension, solver, what is compared, status.
  - Stokes, analytical: SolCx, SolKz, SolVi, Burstedde, Taylor-Green, Donea & Huerta, viscosity grooves, layered flow, Stokes' law.
  - Stokes, buoyancy-driven: sinking block, Rayleigh-Taylor, polydiapirism, NSinker, slab detachment.
  - Free surface: Rayleigh-Taylor with free surface, Crameri cases 1-2.
  - Thermal convection: onset of convection, Blankenbach, van Keken, Tosi et al.
  - Rheology: stress build-up, relaxation, simple shear, bending beam, shear bands, nonlinear channel flow.
  - Thermal: diffusion, latent heat.
- Move `man/Blankenbach.md` and `man/ShearBand2D.md` from "Examples" into the
  new section. Both are Literate-generated; change only the output path in
  `docs/make.jl`.
- Hand-written Markdown pages with committed figures. Do not execute solvers in
  the docs build.

Page template (one per benchmark, short):

1. Problem and reference (paper, DOI).
2. Setup: domain, boundary conditions, material parameters (one table).
3. How to run: path to the miniapp and the one-line command.
4. Results: one field figure and one quantitative figure or table (error
   convergence, or diagnostic vs published value).
5. Notes: solver used (DYREL or variational DYREL), resolution, backend.

## 3. Work order

Status on 2026-12-14:

| Step | Done | Open |
|---|---|---|
| 1 | Section, overview page, moved pages | |
| 2 | SolCx, SolKz, SolVi, Burstedde, Taylor-Green | |
| 3 | Sinking block, viscoelastic stress build-up, latent heat, van Keken, Crameri cases 1-2, simple shear, shear-band parameters (setup differs from ASPECT, stated on the page), Rayleigh-Taylor with free surface | |
| 4 | Rayleigh-Taylor growth rate, viscoelastic relaxation, Donea & Huerta, power-law channel flow, layered flow, viscosity grooves, onset of convection, Stokes' law, regression tests (`test_dyrel_analytical2D.jl`, `test_dyrel_analytical3D.jl`) | The rest |
| 5 | Tosi cases 1-2, slab detachment, polydiapirism, NSinker, bending beam | Tosi cases 3-5 |
| 6-7 | | All |
| 8 | | All (last) |

1. **Skeleton.** Add the section, overview page, and template; move the two
   existing pages. Build docs.
2. **Tier A, analytical Stokes** (SolCx, SolKz, SolVi, Burstedde, Taylor-Green).
   Run the existing convergence drivers, save figures, write pages.
3. **Tier A, the rest.** Resolve each **verify** item, then write the page.
4. **Tier B, cheap** (onset of convection, Rayleigh-Taylor growth rate,
   viscoelastic relaxation, Donea & Huerta, viscosity grooves, layered flow,
   Stokes' law, nonlinear channel flow).
5. **Tier B, expensive** (Tosi, slab detachment, NSinker,
   polydiapirism, bending beam). One PR each.
6. **Tier C** after the surface-load boundary condition lands.
7. **Buiter et al. (2016) wedges.** Variational DYREL for the free surface;
   sand as regularized visco-elasto-plastic Drucker-Prager with strain
   softening (the rigid-plastic limit does not converge); moving wall as an
   interior Dirichlet velocity region; frictional base and walls as thin
   low-friction layers. Order: experiment 1 (stable wedge, surface slope stays
   at 20°), experiment 2 (unstable wedge, thrust angles) at coarse resolution,
   then decide on full-resolution runs from the measured cost. Experiment 3
   only if 2 works.
8. **Final rerun.** Once every other step is done, rerun all benchmarks on the
   final code and regenerate every figure, table, and quoted number. The pages
   written in steps 2-4 predate the residual-based stopping test of
   `solve_DYREL!` and the `γfact = 50` setting of the Rayleigh-Taylor
   free-surface script.

Per benchmark, the deliverable is: miniapp under `miniapps/benchmarks/` (new
ones only) listed in `miniapps/README.md`, docs page, figures, and a
low-resolution regression test in `test/` where none exists and the run takes
under about a minute on CPU.

## 4. Open decisions

- Figure storage: follow the convention set by the recent docs-figures PR
  (#632).
- Whether to deduplicate `miniapps/benchmarks/` and `miniapps/DYREL2D/` copies
  of the same benchmark. Out of scope here.
