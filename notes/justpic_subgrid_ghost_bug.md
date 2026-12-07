# Andes crash in `PTThermalCoeffs`: JustPIC subgrid-diffusion ghost-cell bug

Status (2026-11-28): cause found, not yet fixed or verified by a rerun.

## Symptom

The Andes run on daint (`SubductionVEP/AndesDeepSlab.jl`, 4 km, GH200) crashed twice in the same way:

| Job | Settings | Crashed at |
|---|---|---|
| 5461234 | before the 1 % threshold and the FGMRES default | step 1866 (18.4 Myr) |
| 5475865 | JustRelax `d658bab4`, adjoint cap 2e5 | step 1953 (19.3 Myr) |

The error:

```
ERROR: a DomainError was thrown during kernel execution ...
This operation requires a complex input to return a complex result
  [5] PTThermalCoeffs(...)  src/thermal_diffusion/DiffusionPT_coefficients.jl:60
  [9] thermal_coeffs  AndesDeepSlab.jl:543   (called at AndesDeepSlab.jl:637)
```

The new solver settings are not involved. In 5475865 all 42 adjoint solves converged in 16k–37k iterations, and 6 of 1954 forward steps did not converge (all at t < 0.82 Myr).

## Why the kernel throws

In this model conductivity and Cp are constant (`ZeroSizeConductivity`, `ZeroSizeHeatCapacity`), and ρ = ρ0 (1 − α (T − T0)) (`LaMEMDensity`).

The only `sqrt` in `_compute_pt_thermal_arrays!` is `√(π² + ρCp L² / (K dt))`. It fails only if ρ < 0, which needs T − T0 > 1/α ≈ 33 000 K. So T has blown up somewhere.

## Where T blows up

The VTK output of job 5475865 is in `SubductionVEP/AndesDeepSlab_4km_2026-11-27/vtk/`. Some values, in °C:

| Step | Cell (880, 252), right wall | Max \|T\| in the wall columns |
|---|---|---|
| 1000 | 132 (neighbours 185 / 210) | normal |
| 1600 | −18 390 | 3 486 |
| 1880 | −286 462 | 50 669 |
| 1920 | −441 318 | 73 461 |

- The bad cells are only in the wall columns (1, 879, 880), in the air just above the surface: rows 250–256, z ≈ 0–24 km. Both crashed GPU threads map to row 250, one at each wall.
- The defect is already visible at step 1000. It then alternates in sign from row to row and grows by about ×1.5 every 40 steps.
- Adiabatic heating is ruled out: P = 0 and constant in those air cells.
- The thermal grid solve is ruled out: it converged at every step, with no residual reports.

## Cause: JustPIC 0.7.14 `subgrid_diffusion_centroid!`

The function is in `src/Physics/subgrid_diffusion.jl`:

```julia
particle2centroid!(subgrid_arrays.ΔT_subgrid, pΔT, particles)   # writes INTERIOR cells only
launch!(..., update_ΔT_subgrid_kernel!, size(ΔT_grid), ...)     # FULL array, ghosts included:
#   ΔTsubgrid[I] = ΔT[I] - ΔTsubgrid[I]
centroid2particle!(pΔT, subgrid_arrays.ΔT_subgrid, particles)   # wall particles read the ghosts
```

- `particle2centroid!` never writes the ghost ring.
- So each ghost cell is updated as g_n = ΔT_n − g_{n−1}: an alternating sum over every past step that is never reset.
- `centroid2particle!` then uses these ghost values for the particles in the wall cells.
- Particle T feeds back into ΔT, so the alternating sum builds up, which fits the sign flips and the restriction to the walls.

### CPU reproduction (confirmed)

With a constant ΔT = 1, the ghost value goes 1, 0, 1, 0, …, while the interior is correct. Run with `julia --project=.` from the JustRelax.jl root:

```julia
using JustPIC
const backend = JustPIC.CPU
ni = (6, 6); li = (1.0, 1.0); di = li ./ ni
xvi = ntuple(d -> range(0, li[d], length = ni[d] + 1), 2)
xcg = ntuple(d -> range(-di[d] / 2, li[d] + di[d] / 2, length = ni[d] + 2), 2)
particles = init_particles(backend, 16, 24, 8, (xvi[1], xcg[2]), (xcg[1], xvi[2]))
pT, = init_cell_arrays(particles, Val(1))
sub = SubgridDiffusionCellArrays(particles; loc = :center)
T = zeros(ni .+ 2); ΔT = ones(ni .+ 2)
for n in 1:5
    subgrid_diffusion_centroid!(pT, T, ΔT, sub, particles, 1.0)
    println("step $n: ghost (1,4) = ", sub.ΔT_subgrid[1, 4], "  interior (2,4) = ", sub.ΔT_subgrid[2, 4])
end
```

Output:

```
step 1: ghost (1,4) = 1.0  interior (2,4) = 1.0
step 2: ghost (1,4) = 0.0  interior (2,4) = 2.0
step 3: ghost (1,4) = 1.0  interior (2,4) = 2.772
step 4: ghost (1,4) = 0.0  interior (2,4) = 3.602
step 5: ghost (1,4) = 1.0  interior (2,4) = 4.242
```

## Fix options

1. **Script workaround (one line):** in `AndesDeepSlab.jl`, before `subgrid_diffusion_centroid!`, add
   ```julia
   subgrid_arrays.ΔT_subgrid .= 0
   ```
   The ghosts then take the current ΔT with no memory. This is slightly inconsistent right at the wall, but it stays bounded.
2. **Proper fix (JustPIC PR):** after `particle2centroid!`, copy each ghost cell of `ΔT_subgrid` from its interior neighbour, or restrict `update_ΔT_subgrid_kernel!` to the interior.
   - Check whether `subgrid_diffusion!` (the vertex variant) has the same problem.
   - Check other scripts that use `subgrid_diffusion_centroid!`, for example the JustRelax miniapps and `test_Blankenbach`.

## Open points

- Verify on daint: apply the workaround, resubmit, and check that columns 1 and 880 stay clean past step 1953.
- It is unexplained why the defect starts at row 252 (second air row above the initial surface) and not elsewhere along the wall.
