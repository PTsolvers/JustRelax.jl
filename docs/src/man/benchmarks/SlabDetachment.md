# Slab detachment (2D)

## Problem and reference

A vertical slab of power-law lithosphere hangs from a plate in a linear viscous mantle and
necks under its own weight until it detaches. The lithosphere viscosity is
``\eta = \eta_0\,\dot\varepsilon_{II}^{1/n - 1}``; time is scaled by
``t_c = (4\eta_0/(\Delta\rho\,g\,L))^n = 7.1158 \times 10^{14}`` s (22.5 Myr), with ``L`` the
initial slab length, and the necking width by the initial slab width.

The setup is that of S. M. Schmalholz, *A simple analytical solution for slab detachment*,
Earth and Planetary Science Letters 304 (2011), 45–54,
[doi:10.1016/j.epsl.2011.01.011](https://doi.org/10.1016/j.epsl.2011.01.011), in the form
of the [ASPECT slab detachment benchmark](https://aspect-documentation.readthedocs.io/en/latest/user/benchmarks/benchmarks/slab_detachment/doc/slab_detachment.html)
of A. Glerum et al., *Nonlinear viscoplasticity in ASPECT: benchmarking and applications
to subduction*, Solid Earth 9 (2018), 267–294,
[doi:10.5194/se-9-267-2018](https://doi.org/10.5194/se-9-267-2018). The reference curve is
the numerical necking width of Schmalholz (2011), digitized from Fig. 13 of Glerum et al.
(2018) to about ±0.005.

## Setup

| Item | Value |
|---|---|
| Domain | 1000 km × 660 km |
| Lithosphere | Plate 80 km thick along the top; slab 80 km wide, hanging 250 km below the plate at the center |
| Density | Lithosphere 3300 kg/m³, mantle 3150 kg/m³; ``g`` = 9.81 m/s² |
| Viscosity | Lithosphere ``\eta_0 = 4.75 \times 10^{11}`` Pa s``^{1/n}``, ``n = 4``; mantle ``10^{21}`` Pa s; limited to ``[10^{21}, 10^{25}]`` Pa s |
| Boundary conditions | No slip on the sides, free slip at the top and bottom (as in ASPECT and Glerum et al., 2018) |

The lithosphere is a `DislocationCreep` law with ``A = (2\eta_0)^{-n}``, no activation
energy, and the `Invariant` apparatus. Particles carry the two phases. The necking width is
the smallest lithosphere width, ``\sum_i f_{ij}\,\Delta x`` with ``f`` the lithosphere
fraction of each cell, over the cell rows between the plate base and 30 km above the
initial slab tip, divided by its initial value.

## How to run

```sh
julia --project=miniapps --startup-file=no miniapps/benchmarks/stokes2D/slab_detachment/SlabDetachment2D_DYREL.jl
```

The script runs a 100 × 66 model to ``t/t_c = 1`` and writes the necking width and the two
figures below; each argument is one vertical resolution, e.g. `... SlabDetachment2D_DYREL.jl 44 66`.

## Results

![Viscosity at t/t_c = 0, 0.50 and 0.81 on 100 × 66 cells, with the lithosphere outline in white: the slab thins below the plate and has detached by t/t_c = 0.81](../../assets/benchmark_slab_detachment_fields.png)

![Necking width against t/t_c: the 100 × 66 model necks earlier than Schmalholz (2011)](../../assets/benchmark_slab_detachment_width.png)

Time ``t/t_c`` at which the necking width reaches 0.5, 0.2 and 0.1:

| Width | This model, 100 × 66 | Schmalholz (2011) | Difference | ASPECT, harmonic averaging of compositions (Glerum et al., 2018) |
|---|---|---|---|---|
| 0.5 | 0.446 | 0.668 | −33 % | 0.458 |
| 0.2 | 0.573 | 0.802 | −29 % | 0.565 |
| 0.1 | 0.602 | 0.839 | −28 % | 0.617 |

The slab necks about 30 % earlier than in the reference. ASPECT reproduces the reference
when a cell takes the viscosity of its dominant composition; when it instead averages the
viscosities of the compositions harmonically, it necks earlier, at the times in the last
column, which are within 3 % of the times here (both digitized from Fig. 13 of Glerum et
al., 2018). JustRelax.jl averages the phase viscosities of mixed cells harmonically, so
this is the likely cause, but it is not established: the averaging cannot be changed here
without changing the solver, and the grid (10 km cells), the time step (at most
``0.02\,t_c``) and the random particle positions also differ from the ASPECT runs. The
harmonic average also makes the row of mixed cells at the plate base weak (visible in the
figure). After detachment a thin lithosphere filament of about 2 % of the initial width
remains in the mixed cells.

## Notes

DYREL solver, tolerance ``10^{-6}``, local penalty (`DYREL(...; global_penalty = false)`),
Anderson acceleration of the pressure update (`anderson_PH = 3`), CPU backend with 3
threads, single process. With the default global penalty, which scales with the mean
viscosity, the pressure does not converge at this viscosity contrast. The 100 × 66 run
takes 101 time steps and 77 minutes; each step takes 10 400–221 400 DYREL iterations
(median 27 100), most around detachment. All solves converge; the script stops if one does
not.

The particles start at random positions, fixed by the `seed` keyword. At 50 × 33 two
seeds gave widths of 0.987 and 0.943 at ``t/t_c = 0.05``, so coarse runs scatter by
several percent; the scatter at 100 × 66 was not measured.
