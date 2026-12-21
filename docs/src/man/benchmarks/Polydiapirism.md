# Polydiapirism (2D)

## Problem and reference

Two light, weak layers lie under a dense, viscous one. Both interfaces are unstable: the
lower one overturns first into small diapirs, which are then carried into the larger
diapirs rising from the upper interface. The setup is case II of R. F. Weinberg and
H. Schmeling, *Polydiapirs: multiwavelength gravity structures*, Journal of Structural
Geology 14 (1992), 425–436,
[doi:10.1016/0191-8141(92)90103-4](https://doi.org/10.1016/0191-8141(92)90103-4), with
the parameters of the
[ASPECT `polydiapirs` benchmark](https://aspect-documentation.readthedocs.io/en/latest/user/benchmarks/benchmarks/polydiapirs/doc/polydiapirs.html).

There is no reference solution: the interfaces start from random noise, so the comparison
with the ASPECT density snapshots and root-mean-square velocity is qualitative.

## Setup

| Item | Value |
|---|---|
| Domain | ``[0, 2.24] \times [0, 1]`` |
| Fluid 1 (top) | ``0.25 \le y \le 1``, ``\rho = 100``, ``\eta = 100`` |
| Fluid 2 (middle) | ``0.125 \le y < 0.25``, ``\rho = 90``, ``\eta = 1`` |
| Fluid 3 (bottom) | ``0 \le y < 0.125``, ``\rho = 89``, ``\eta = 1`` |
| Gravity | ``g = 9.81`` |
| Perturbation | Each interface shifted by a random offset, uniform in ``[-3, 3] \times 10^{-3}``, constant within each column of cells |
| Boundary conditions | Free slip on the sides and top, no slip at the bottom |
| Time | 0 to 140, ``\Delta t \le 0.25`` and 0.8 of the Courant step |

ASPECT adds noise of amplitude ``10^{-4}`` at every point where the initial composition is
evaluated. The interfaces of its mesh lie on nodes, so the noise switches nodes between
fluids and acts as a perturbation of the order of the cell size. Point-wise noise on the
particles averages out within a cell, so the miniapp perturbs each column of cells instead,
with an amplitude chosen so that the root-mean-square velocity at ``t = 0`` matches the
ASPECT value of about ``5 \times 10^{-5}``.

## How to run

```sh
julia --project=miniapps --startup-file=no miniapps/benchmarks/stokes2D/polydiapirs/Polydiapirs_DYREL.jl 128 140
```

The arguments are the number of cells along ``x`` (``n_y = n_x/2``) and the end time.

## Results

![Density at 128 × 64 cells and t = 0, 25, 50, 75, 100 and 125: the lower interface forms small domes by t = 50, which are swept into a single large diapir rising from the upper interface](../../assets/benchmark_polydiapirism_density.png)

![Root-mean-square velocity against time at 128 × 64 cells and at 64 × 32 cells with three random seeds, with the ASPECT curve](../../assets/benchmark_polydiapirism_vrms.png)

The sequence matches the ASPECT snapshots at t = 25, 50 and 75: the lower interface
deforms first into domes about 0.1–0.2 wide, the upper interface then bulges at the
longest wavelength the box allows, and the domes are entrained into the rising diapir,
where they are folded into the layered interior seen in ASPECT. The 128 × 64 run grows one
diapir in the middle of the box; ASPECT grows two half-diapirs at the side walls, i.e. the
same wavelength with the opposite sign, which the random perturbation decides.

Root-mean-square velocity at 128 × 64 cells; the ASPECT values are digitized from the
figure of its documentation (`aspect_vrms.dat` next to the miniapp):

| | JustRelax 128 × 64 | ASPECT |
|---|---|---|
| ``V_{rms}`` at t = 0 | ``4.7 \times 10^{-5}`` | ``5.2 \times 10^{-5}`` |
| Growth rate, t = 10–40 | 0.102 | 0.105 |
| Shoulder after the first overturn | 0.016–0.017 at t ≈ 64–68 | 0.016 at t ≈ 57 |
| Peak | 0.027 at t = 84 | 0.023 at t = 77 |
| ``V_{rms}`` at t = 100 / 135 | 0.0100 / 0.0031 | 0.0093 / 0.0030 |

The growth rate and the late decay agree; the overturn comes about 5 time units later
than in ASPECT. Timing and pattern depend on the random perturbation. At 64 × 32 cells,
seed 1234 gives two half-diapirs at the walls as in ASPECT, with the overturn about
3 time units earlier than ASPECT; seed 1 gives one central diapir; seed 2 gives two
diapirs at a shorter wavelength (about 1.5), with a slower overturn and a peak of 0.022
at t = 99.

## Notes

DYREL solver, tolerance ``10^{-8}``; every solve converged, with on average 7160
iterations per time step at 128 × 64 cells (3830 at 64 × 32) and 602 time steps to
t = 140. The 128 × 64 run took 92 minutes on three CPU threads, a 64 × 32 run about
6 minutes. Viscosity is averaged harmonically over the phase fractions of a cell,
particles are advected with a second-order Runge-Kutta scheme, CPU backend, single
process. Particle positions and interface offsets are random; the `seed` keyword of
`polydiapirs` fixes them.
