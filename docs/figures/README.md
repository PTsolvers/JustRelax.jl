# Documentation figures

Sources for the schematic and plot figures of the manual. Generated SVGs are
committed to `docs/src/assets/`; regenerate them after editing a source.

- `tikz/<name>.tex`: one standalone TikZ figure each, sharing `tikz/jrstyle.tex`.
  Build with `make` in this directory (needs `lualatex` and `dvisvgm`); it
  writes `../src/assets/<name>.svg`. `make clean` removes LaTeX intermediates.
- `makie/<name>.jl`: CairoMakie scripts using the shared theme in
  `makie/style.jl` (`set_theme!(JR_THEME)`, then `save_asset(name, fig)`).
  Run with `julia --project=docs --startup-file=no docs/figures/makie/<name>.jl`
  from the repository root.

Figures use a transparent background and the colors in `tikz/jrstyle.tex`, so
they read on both the light and the dark site theme.

## Figures

| Source | Output | Used in |
|---|---|---|
| `tikz/staggered_grid_stencil.tex` | `assets/staggered_grid_stencil.svg` | `man/core_objects.md`, `man/equations_discretization.md` |
| `makie/residual_convergence.jl` | `assets/residual_convergence.svg` | `man/equations_APT.md`, `man/DYREL.md` |
| `tikz/core_objects_map.tex` | `assets/core_objects_map.svg` | `man/core_objects.md` |
| `tikz/backend_selection.tex` | `assets/backend_selection.svg` | `man/backend.md` |
| `tikz/checkpoint_restart.tex` | `assets/checkpoint_restart.svg` | `man/checkpointing.md`, `man/restart.md` |
| `miniapps/DYREL2D/shear_band/ShearBand2D_DYREL.jl`, final-step figure `20.png` | `assets/benchmark_shear_band.png` | `man/benchmarks/ShearBand2D.md` |
| strain-rate panel of `assets/benchmark_shear_band.png` (crop, resize to 600 px with `sips`) | `assets/ShearBand2D_thumbnail.png` | `index.md` |
| `makie/blankenbach.jl` on the outputs of `miniapps/DYREL2D/Blankenbach2D/Benchmark2D_DYREL.jl <n> snapshots` for n = 32, 48 and 64 (run with `--project=miniapps`) | `assets/Blankenbach_resolution_study.png` | `man/benchmarks/Blankenbach.md` |
| `miniapps/DYREL2D/VanKeken/VanKeken_DYREL.jl` (no argument, 64²), figure `50.png` (resize to 900 px with `sips`) | `assets/benchmark_van_keken_field.png` | `man/benchmarks/VanKeken.md` |
| `main(igg, 64, 64; nsteps = 50, dt = 10 kyr, fixed_dt = true, free_surface = true)` of `miniapps/DYREL2D/free_surface_stabilization/RayleighTaylor2D_VariationalDYREL.jl`, figure `50.png` (resize to 900 px with `sips`) | `assets/benchmark_rayleigh_taylor_free_surface_field.png` | `man/benchmarks/RayleighTaylorFreeSurface.md` |
| `miniapps/benchmarks/stokes2D/slab_detachment/SlabDetachment2D_DYREL.jl` (argument `66`, seed 1), figure `fields.png` (resize to 1200 px with `sips`) | `assets/benchmark_slab_detachment_fields.png` | `man/benchmarks/SlabDetachment.md` |
| same run, figure `width.png` (resize to 900 px with `sips`) | `assets/benchmark_slab_detachment_width.png` | `man/benchmarks/SlabDetachment.md` |
| `miniapps/benchmarks/stokes2D/polydiapirs/Polydiapirs_DYREL.jl 128 140`, figure `polydiapirs_128x64_density.png` (resize to 900 px with `sips`) | `assets/benchmark_polydiapirism_density.png` | `man/benchmarks/Polydiapirism.md` |
| `plot_vrms` of the same miniapp on the `vrms_*.txt` files of that run and of `polydiapirs(igg; nx = 64, tmax = 140.0, seed)` for seeds 1234, 1 and 2 (resize to 900 px with `sips`) | `assets/benchmark_polydiapirism_vrms.png` | `man/benchmarks/Polydiapirism.md` |
| `miniapps/benchmarks/stokes2D/tosi/Tosi2D_DYREL.jl 64 1 2`, figure `Tosi_fields.png` | `assets/benchmark_tosi_fields.png` | `man/benchmarks/Tosi.md` |
| `miniapps/benchmarks/stokes2D/tosi/Tosi2D_DYREL.jl 64 1 2`, figure `Tosi_diagnostics.png` | `assets/benchmark_tosi_diagnostics.png` | `man/benchmarks/Tosi.md` |
| `miniapps/benchmarks/stokes3D/nsinker/NSinker_DYREL.jl` (no argument), figure `NSinker_DYREL_R1e+04.png` (resize to 1200 px with `sips`) | `assets/benchmark_nsinker_fields.png` | `man/benchmarks/NSinker.md` |
| `nsinker_study()` of the same miniapp, figure `NSinker_DYREL_iterations.png` (resize to 900 px with `sips`) | `assets/benchmark_nsinker_iterations.png` | `man/benchmarks/NSinker.md` |
| `miniapps/benchmarks/stokes2D/bending_beam/BendingBeam2D_DYREL.jl` (no argument, 75 × 50, seed 1), figure `fields.png` (resize to 1200 px with `sips`) | `assets/benchmark_bending_beam_fields.png` | `man/benchmarks/BendingBeam.md` |
| same run, figure `tip.png` (resize to 900 px with `sips`) | `assets/benchmark_bending_beam_tip.png` | `man/benchmarks/BendingBeam.md` |
| `makie/sol_benchmarks.jl` with the argument `solcx 16 32 64 128 256 512`, `solkz 16 32 64 128 256 512 1024`, or `solvi 16 32 64 128 256 512 1024` (run with `--project=miniapps`) | `assets/benchmark_<argument>_fields.png`, `assets/benchmark_<argument>_convergence.png` | `man/benchmarks/SolCx.md`, `man/benchmarks/SolKz.md`, `man/benchmarks/SolVi.md` |
| `makie/manufactured3D.jl` with the argument `burstedde` or `taylor_green` (run with `--project=miniapps`) | `assets/benchmark_<argument>_fields.png`, `assets/benchmark_<argument>_convergence.png` | `man/benchmarks/Burstedde.md`, `man/benchmarks/TaylorGreen.md` |
| `makie/stokes_benchmarks.jl` with the argument `channel_flow`, `layered_flow`, `viscosity_grooves`, `simple_shear` or `rayleigh_taylor_free_surface` (run with `--project=miniapps`) | `assets/benchmark_<argument>.png` | page of the same benchmark in `man/benchmarks/` |
| `makie/stokes_benchmarks.jl sinking_block` (run with `--project=miniapps`) | `assets/benchmark_sinking_block_velocity.png` | `man/benchmarks/SinkingBlock.md` |
| `miniapps/DYREL2D/sinking_block/SinkingBlock2D.jl` (no argument), figure `SinkingBlock2D_DYREL.png` | `assets/benchmark_sinking_block_fields.png` | `man/benchmarks/SinkingBlock.md` |
| `stokes_law_DYREL()` and `stokes_law_sweep()` of `miniapps/benchmarks/stokes3D/stokes_law/StokesLaw_DYREL.jl` | `assets/benchmark_stokes_law_fields.png`, `assets/benchmark_stokes_law_walls.png` | `man/benchmarks/StokesLaw.md` |
| `rayleigh_taylor_DYREL()` and `rayleigh_taylor_sweep(; nx = 256)` of `miniapps/DYREL2D/rayleigh_taylor/RayleighTaylorRamberg_DYREL.jl` | `assets/benchmark_rayleigh_taylor_fields.png`, `assets/benchmark_rayleigh_taylor_growth.png` | `man/benchmarks/RayleighTaylor.md` |
| `donea_huerta_DYREL(; nx = 64)` and `donea_huerta_convergence()` of `miniapps/DYREL2D/donea_huerta/DoneaHuerta_DYREL.jl` | `assets/benchmark_donea_huerta_fields.png`, `assets/benchmark_donea_huerta_convergence.png` | `man/benchmarks/DoneaHuerta.md` |
| `miniapps/DYREL2D/elastic_buildup/Elastic_BuildUp_DYREL.jl` (no argument) | `assets/benchmark_stress_buildup.png` | `man/benchmarks/StressBuildUp.md` |
| `main(igg; dt_kyr = 1.0)` of `miniapps/DYREL2D/viscoelastic_relaxation/ViscoelasticRelaxation_DYREL.jl` | `assets/benchmark_viscoelastic_relaxation.png` | `man/benchmarks/ViscoelasticRelaxation.md` |
| `makie/stokes_benchmarks.jl van_keken` on the `final_*.jld2` files of `miniapps/DYREL2D/VanKeken/VanKeken_DYREL.jl <n>` for n = 32, 64 and 128 (run with `--project=miniapps`) | `assets/benchmark_van_keken.png` | `man/benchmarks/VanKeken.md` |
| `tikz/pic_cycle.tex` | `assets/pic_cycle.svg` | `man/advection.md` |
| `tikz/marker_chain.tex` | `assets/marker_chain.svg` | `man/advection.md` |
| `tikz/rheology_series.tex` | `assets/rheology_series.svg` | `man/constitutive_equations.md` |
| `makie/yield_surface.jl` | `assets/yield_surface.svg` | `man/constitutive_equations.md` |
| `tikz/phase_ratios.tex` | `assets/phase_ratios.svg` | `man/material_physics.md` |
| `tikz/mpi_grid_halo.tex` | `assets/mpi_grid_halo.svg` | `man/grid_generation.md` |
| `@example spacing` block, theme from `makie/style.jl` | rendered at docs build | `man/grid_generation.md` |
| `tikz/bc_faces.tex` | `assets/bc_faces.svg` | `man/boundary_conditions.md` |
| `tikz/bc_ghost_nodes.tex` | `assets/bc_ghost_nodes.svg` | `man/boundary_conditions.md` |
| `tikz/bc_periodic.tex` | `assets/bc_periodic.svg` | `man/boundary_conditions.md` |
| `tikz/bc_free_surface.tex` | `assets/bc_free_surface.svg` | `man/boundary_conditions.md` |
| `tikz/rock_ratio_locations.tex` | `assets/rock_ratio_locations.svg` | `man/variational_stokes.md` |
| `tikz/variational_surface_elimination.tex` | `assets/variational_surface_elimination.svg` | `man/variational_stokes.md` |
