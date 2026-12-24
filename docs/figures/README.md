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
| last frame of `assets/movies/DP_nx2058_2D.gif`, strain-rate panel (`convert 'DP_nx2058_2D.gif' -coalesce`, crop, resize to 480 px) | `assets/ShearBand2D_thumbnail.png` | `index.md` |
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
| `makie/field_interpolations.jl` | `assets/field_interpolations_*.svg` | `man/field_interpolations.md` |
| `makie/preconditioners.jl` | `assets/preconditioner_*.svg` | `man/preconditioners.md` |
