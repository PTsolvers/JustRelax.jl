# Onset of convection (2D)

## Problem and reference

An isoviscous fluid layer of depth ``h`` is heated from below. The conductive state is
unstable above a critical Rayleigh number. A small temperature perturbation
``T' \propto \cos(kx)\sin(\pi y/h)`` on the conductive profile is a linear eigenmode
whose amplitude, and that of the flow it drives, changes as ``e^{\sigma t}``. With free-slip
top and bottom, linear stability (D. L. Turcotte and G. Schubert, *Geodynamics*, 3rd
edition, Cambridge University Press, 2014, section 6.19,
[doi:10.1017/CBO9780511843877](https://doi.org/10.1017/CBO9780511843877)) gives

```math
\sigma = \frac{\kappa}{h^2}\left(k^2 h^2 + \pi^2\right)
\left(\frac{\mathrm{Ra}}{\mathrm{Ra}_c} - 1\right),
\qquad
\mathrm{Ra}_c = \frac{\left(k^2 h^2 + \pi^2\right)^3}{k^2 h^2}.
```

The free-slip side walls of a box of width ``a h`` are symmetry planes of a mode with
wavelength ``\lambda = 2 a h``, so ``k = \pi / (a h)``. The minimum,
``\mathrm{Ra}_c = 27\pi^4/4 \approx 657.51``, is at ``a = \sqrt{2}``; a square box,
``a = 1``, gives ``\mathrm{Ra}_c = 8\pi^4 \approx 779.27``. Both boxes are compared below.

The [ASPECT onset-of-convection benchmark](https://aspect-documentation.readthedocs.io/en/latest/user/benchmarks/benchmarks/onset-of-convection/doc/onset-of-convection.html)
tests the same relation, with one full wavelength across the box, by bisecting on the
wavelength for the sign of the velocity change over one time step.

## Setup

| Item | Value |
|---|---|
| Domain | ``a h`` × ``h``, ``h`` = 1000 km, ``a = 1`` (32 × 32 cells) and ``a = \sqrt{2}`` (45 × 32 cells) |
| Material | ``\rho_0`` = 4000 kg/m³, ``\alpha = 2.5 \times 10^{-5}`` K⁻¹, ``C_p`` = 1250 J/(kg K), ``k`` = 5 W/(m K), ``g`` = 10 m/s² |
| Temperature | 273 K at the top, ``\Delta T`` = 1000 K across the layer, insulating side walls |
| Perturbation | ``0.01\,\Delta T \cos(\pi x / (a h)) \sin(\pi y / h)`` on the linear conductive profile |
| Viscosity | Constant, set from ``\mathrm{Ra} = \rho_0 g \alpha \Delta T h^3 / (\eta \kappa)`` |
| Rayleigh numbers | 0.8, 0.9, 1.1 and 1.2 × the analytical ``\mathrm{Ra}_c`` of each box |
| Boundary conditions | Free slip on all four walls |
| Time | 40 steps of ``2.5 \times 10^{-4}\,h^2/\kappa`` |

Each step solves Stokes, then diffuses heat and advects the temperature (WENO5). Only the
buoyancy uses the temperature-dependent density; the heat equation uses ``\rho_0``
(Boussinesq approximation). The growth
rate is the slope of ``\log V_{\mathrm{rms}}`` over the second half of the run; the
critical Rayleigh number is the zero crossing of the growth rate, interpolated linearly
between the two bracketing runs.

## How to run

```sh
julia --project=miniapps --startup-file=no miniapps/DYREL2D/convection_onset/ConvectionOnset_DYREL.jl
```

The script saves both figures and prints the growth rates and critical Rayleigh numbers.

## Results

![Temperature perturbation and velocity in the box of aspect ratio √2 at 1.2 times the critical Rayleigh number: one convection cell, rising on the left and sinking on the right](../../assets/benchmark_convection_onset_field.png)

![Left: growth rate against Rayleigh number for both boxes, numerical values on the analytical lines. Right: critical Rayleigh number against wavelength, numerical values on the analytical curve](../../assets/benchmark_convection_onset.png)

Growth rate ``\sigma`` in units of ``\kappa/h^2``:

| ``\mathrm{Ra}/\mathrm{Ra}_c`` | ``a = 1`` | analytical | ``a = \sqrt{2}`` | analytical |
|---|---|---|---|---|
| 0.8 | -3.856 | -3.948 | -2.910 | -2.961 |
| 0.9 | -1.884 | -1.974 | -1.431 | -1.480 |
| 1.1 | 2.059 | 1.974 | 1.527 | 1.480 |
| 1.2 | 4.029 | 3.948 | 3.005 | 2.961 |

Critical Rayleigh number:

| Box | Numerical | Analytical | Difference |
|---|---|---|---|
| ``a = 1`` | 775.80 | ``8\pi^4`` = 779.27 | −0.45 % |
| ``a = \sqrt{2}`` | 655.37 | ``27\pi^4/4`` = 657.51 | −0.32 % |

The growth rates are shifted up by about ``0.04`` to ``0.09\,\kappa/h^2``, which
moves the zero crossing to slightly smaller Rayleigh numbers. This is the first-order error
of the time step: for ``a = 1``, halving the step reduces the difference in
``\mathrm{Ra}_c`` from −0.45 % to −0.20 %, whereas it stays between −0.45 % and −0.50 %
on grids of 16², 32² and 64² cells.

## Notes

DYREL solver for Stokes with tolerance ``10^{-8}``. Pseudo-transient heat diffusion, whose
tolerance is an absolute residual in W/m³: it is set to ``10^{-8}\,k\,\Delta T / h^2``,
because the residual of an unconverged step is only about ``10^{-9}`` W/m³ in these units.
CPU backend, single process. Each run takes under a minute on a laptop CPU.
