# Viscoplastic thermal convection, Tosi et al. (2015)

## Problem and reference

Steady thermal convection in a square box heated from below, with a viscosity that
depends strongly on temperature and, in case 2, on the strain rate through a yield stress.
The reference is N. Tosi, C. Stein, L. Noack, C. Hüttig, P. Maierová, H. Samuel,
D. R. Davies, C. R. Wilson, S. C. Kramer, C. Thieulot, A. Glerum, M. Fraters, W. Spakman,
A. Rozel, P. J. Tackley, *A community benchmark for viscoplastic thermal convection in a
2-D square box*, Geochemistry, Geophysics, Geosystems 16 (2015), 2175–2196,
[doi:10.1002/2015GC005807](https://doi.org/10.1002/2015GC005807). Cases 1 and 2 are
reproduced here; the [ASPECT benchmark](https://aspect-documentation.readthedocs.io/en/latest/user/benchmarks/benchmarks/tosi_et_al_2015_gcubed/doc/tosi_et_al_2015_gcubed.html)
covers the same setup.

The nondimensional equations are those of Boussinesq convection with the buoyancy
``\mathrm{Ra}\,T\,\mathbf{e}_y``. The viscosity is

```math
\eta_\mathrm{lin} = \exp(-\gamma_T T + \gamma_z z), \qquad
\eta_\mathrm{plast} = \eta^* + \frac{\sigma_Y}{\sqrt{\dot\varepsilon : \dot\varepsilon}}, \qquad
\eta = 2\left(\frac{1}{\eta_\mathrm{lin}} + \frac{1}{\eta_\mathrm{plast}}\right)^{-1},
```

with ``z = 1 - y`` the depth. Case 1 uses ``\eta = \eta_\mathrm{lin}`` and develops a
stagnant lid; case 2 uses the viscoplastic ``\eta`` and develops a mobile lid.

## Setup

| Item | Value |
|---|---|
| Domain | Unit square |
| Boundary conditions | Free slip on all walls; ``T = 1`` at the bottom, ``T = 0`` at the top, insulating sides |
| Initial temperature | ``T = (1 - y) + 0.01\cos(\pi x)\sin(\pi y)`` |
| Rayleigh number | ``\mathrm{Ra} = 10^2`` at the surface (``\eta = 1``) |
| Viscosity, case 1 | ``\gamma_T = \ln 10^5``, ``\gamma_z = 0`` |
| Viscosity, case 2 | ``\gamma_T = \ln 10^5``, ``\gamma_z = 0``, ``\eta^* = 10^{-3}``, ``\sigma_Y = 1`` |

The viscosity law is a GeoParams `CustomRheology`: `tosi_τII` gives the stress from the
strain rate, and `tosi_εII` is its closed-form inverse, which DYREL uses to update the
viscosity from the stress during the iterations. Temperature is advected with WENO5 and
diffused with the pseudo-transient solver. To reach steady state cheaply, each Stokes
solve is followed by ``5n/8`` thermal steps (CFL number 0.5) with the velocity held
fixed: the transient is not time-accurate, but the steady state is the same. Each case
first reaches steady state on a 32² grid, which then initializes the run on the finer
grid. A run stops when ``\mathrm{Nu}_\mathrm{top}``, ``\mathrm{Nu}_\mathrm{bot}`` and
``V_\mathrm{rms}`` change by less than ``10^{-4}`` (relative) over a time of 0.01.

The diagnostics follow section 3 of the paper. The Nusselt numbers use a second-order
one-sided temperature gradient at the wall, the surface velocity is the top row of
``v_x``, and ``\eta_\mathrm{min}``, ``\eta_\mathrm{max}`` are taken over cell centers and
vertices.

## How to run

```sh
julia --project=miniapps --startup-file=no miniapps/benchmarks/stokes2D/tosi/Tosi2D_DYREL.jl 64 1 2
```

The first argument is the final resolution, the others the cases. The script prints the
comparison with the published values, saves the results as JLD2 files, and writes both
figures to `Tosi_DYREL/`.

## Results

![Steady temperature with velocity arrows and logarithm of the viscosity for case 1 (stagnant lid) and case 2 (mobile lid) on the 64² grid](../../assets/benchmark_tosi_fields.png)

![Difference of each steady-state diagnostic from the mean of the published codes, for the 32² and 64² grids, with the range of the published codes as gray bars](../../assets/benchmark_tosi_diagnostics.png)

Steady state on the 64² grid against Table 2 of the paper. "Mean" and "range" are over the
ten finite-volume and finite-element codes; the spectral code MC3D, which averages the
viscosity laterally, is left out.

| Case 1 | JustRelax 64² | Mean | Range | Difference |
|---|---|---|---|---|
| ``\langle T\rangle`` | 0.7793 | 0.7761 | 0.7758–0.7768 | +0.42 % |
| ``\mathrm{Nu}_\mathrm{top}`` | 3.467 | 3.439 | 3.409–3.589 | +0.82 % |
| ``\mathrm{Nu}_\mathrm{bot}`` | 3.511 | 3.394 | 3.313–3.426 | +3.46 % |
| ``V_\mathrm{rms}`` | 256.77 | 250.13 | 248.93–252.09 | +2.66 % |
| ``V_\mathrm{rms}^\mathrm{surf}`` | 1.942 | 1.870 | 1.830–1.900 | +3.84 % |
| ``V_\mathrm{max}^\mathrm{surf}`` | 2.705 | 2.609 | 2.552–2.648 | +3.66 % |
| ``\langle W\rangle`` | 2.505 | 2.420 | 2.369–2.458 | +3.52 % |
| ``\langle\Phi\rangle/\mathrm{Ra}`` | 2.493 | 2.419 | 2.392–2.433 | +3.08 % |

| Case 2 | JustRelax 64² | Mean | Range | Difference |
|---|---|---|---|---|
| ``\langle T\rangle`` | 0.6058 | 0.6044 | 0.6027–0.6071 | +0.23 % |
| ``\mathrm{Nu}_\mathrm{top}`` | 8.710 | 8.575 | 8.512–8.748 | +1.57 % |
| ``\mathrm{Nu}_\mathrm{bot}`` | 8.711 | 8.540 | 8.399–8.649 | +2.00 % |
| ``V_\mathrm{rms}`` | 142.53 | 141.17 | 140.19–143.85 | +0.97 % |
| ``V_\mathrm{rms}^\mathrm{surf}`` | 106.10 | 104.51 | 102.85–105.18 | +1.52 % |
| ``V_\mathrm{max}^\mathrm{surf}`` | 123.34 | 121.70 | 119.41–122.98 | +1.34 % |
| ``\eta_\mathrm{min}`` | ``1.985 \times 10^{-5}`` | ``2.003 \times 10^{-5}`` | ``(1.961–2.080) \times 10^{-5}`` | −0.91 % |
| ``\eta_\mathrm{max}`` | 1.988 | 1.701 | 1.040–1.942 | +16.9 % |
| ``\langle W\rangle`` | 7.670 | 7.568 | 7.520–7.640 | +1.36 % |
| ``\langle\Phi\rangle/\mathrm{Ra}`` | 7.655 | 7.559 | 7.469–7.642 | +1.27 % |

The energy-balance error ``\delta = |\langle W\rangle - \langle\Phi\rangle/\mathrm{Ra}| / \max(\cdot)``
is 0.47 % (case 1) and 0.19 % (case 2), and ``\mathrm{Nu}_\mathrm{top}`` and
``\mathrm{Nu}_\mathrm{bot}`` agree within 1.3 % and 0.01 %. Over the last 0.01 time
units ``\mathrm{Nu}`` and ``V_\mathrm{rms}`` changed by less than ``10^{-4}`` (relative).

All diagnostics converge toward the published values with resolution: from 32² to 64²
the ``V_\mathrm{rms}`` difference drops from +6.6 % to +2.7 % in case 1 and from +9.2 % to
+1.0 % in case 2. Case 2 at 64² lies within or just above the published range. Case 1,
whose hot interior has a viscosity of about ``10^{-5}`` and an effective Rayleigh number
near ``10^7``, needs a finer grid: at 64² ``\mathrm{Nu}_\mathrm{top}`` is within the published range,
but the velocities, ``\mathrm{Nu}_\mathrm{bot}``, ``\langle W\rangle`` and
``\langle\Phi\rangle`` remain 2.7 to 3.8 % above the mean and outside the range, which
comes from grids of 64² to 128², some of them refined at the boundaries.
``\eta_\mathrm{max}`` in case 2 is close to 2, the value of the harmonic average for
``\eta_\mathrm{lin} = 1`` at low strain rate: the vertices on the top wall carry the
boundary temperature ``T = 0`` exactly, while the published codes evaluate the viscosity
at nodes or elements where it is above zero. The paper notes that where the extreme
viscosities are evaluated contributes to their spread.

## Notes

DYREL solver for Stokes with tolerance ``10^{-6}``; every solve converged (the script
stops otherwise). CPU backend, one thread, single process, on a shared machine. Wall
times: 11 min (32²) and 21 min (64²) for case 1, 11 min and 36 min for case 2; the 64²
runs took 406 and 360 Stokes solves. A 128² run would take several hours at this rate
and was not done.
