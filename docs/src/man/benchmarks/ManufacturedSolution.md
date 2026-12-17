# Method of manufactured solutions (2D)

## Problem and reference

The method of manufactured solutions chooses the velocity, pressure, and viscosity first and
derives the body force and volumetric source that make them an exact solution of the
discretized equations. Comparing the numerical solution with the chosen fields on a sequence
of grids then measures the convergence order of every term of the operator. Here the
viscosity varies smoothly by a factor of 19 and the velocity field is not divergence-free, so
the test covers the variable-viscosity stress divergence and the volumetric source of the
continuity equation. References: P. J. Roache, Code verification by the method of manufactured
solutions, *J. Fluids Eng.* 124, 4–10 (2002),
[doi:10.1115/1.1436090](https://doi.org/10.1115/1.1436090); the method was first proposed by
S. Steinberg and P. J. Roache, Symbolic manipulation and computational fluid dynamics,
*J. Comput. Phys.* 57, 251–284 (1985),
[doi:10.1016/0021-9991(85)90045-2](https://doi.org/10.1016/0021-9991(85)90045-2).

With ``k = 4\pi/L``:

```math
\begin{aligned}
v_x &= 4\times10^{-5} \sin(kx)\cos(ky), \\
v_y &= 5\times10^{-5} \cos(kx)\sin(ky), \\
P &= -3\times10^{3} \cos(kx)\cos(ky), \\
\eta &= 10^{3} - 9\times10^{2} \cos(kx)\sin(ky).
\end{aligned}
```

The solver balances ``\nabla\cdot\boldsymbol{\tau} - \nabla P = \rho\mathbf{g}`` and
``\nabla\cdot\mathbf{v} = Q/\Delta t``, with ``\boldsymbol{\tau} = 2\eta\dot{\boldsymbol{\varepsilon}}``
and the deviatoric strain rate ``\dot\varepsilon_{xx} = \partial_x v_x - \nabla\cdot\mathbf{v}/3``.
The body force ``\rho\mathbf{g}`` and the source ``Q/\Delta t = \nabla\cdot\mathbf{v}`` are
evaluated analytically from the fields above.

## Setup

| Item | Value |
|---|---|
| Domain | ``[0, 10]^2`` |
| Viscosity | ``\eta(x, y)`` above, set at cell centers and vertices |
| Body force | ``\nabla\cdot(2\eta\dot{\boldsymbol{\varepsilon}}) - \nabla P``, evaluated at cell centers |
| Volumetric source | ``Q = \Delta t\,\nabla\cdot\mathbf{v}``, with ``\Delta t = 1`` and an incompressible viscous material |
| Boundary conditions | Free slip on all four walls, which the exact solution satisfies |
| Pressure | Defined up to a constant; compared after removing the mean difference |

## How to run

```sh
julia --project=miniapps --startup-file=no miniapps/DYREL2D/mms/MMS_DYREL.jl
```

The script runs one 64² model. The resolution sweep below comes from

```sh
julia --project=miniapps --startup-file=no docs/figures/makie/stokes_benchmarks.jl mms
```

## Results

![Manufactured solution at 64 × 64 cells: numerical horizontal velocity, vertical velocity, pressure, and the prescribed viscosity](../../assets/benchmark_mms_fields.png)

![Manufactured solution, relative L2 error against grid spacing, from 16 to 1024 cells per side, for pressure and both velocity components: all decrease at second order](../../assets/benchmark_mms_convergence.png)

Relative L2 errors ``\lVert e\rVert_2 / \lVert u\rVert_2`` on the staggered nodes.

| Cells | ``v_x`` | ``v_y`` | ``P`` | DYREL iterations |
|---|---|---|---|---|
| 16² | 3.42e-2 | 3.90e-2 | 5.19e-2 | 3900 |
| 32² | 8.37e-3 | 9.09e-3 | 1.29e-2 | 5400 |
| 64² | 2.08e-3 | 2.23e-3 | 3.22e-3 | 8500 |
| 128² | 5.19e-4 | 5.55e-4 | 8.03e-4 | 13100 |
| 256² | 1.30e-4 | 1.39e-4 | 2.01e-4 | 24900 |
| 512² | 3.24e-5 | 3.46e-5 | 5.02e-5 | 43400 |
| 1024² | 8.13e-6 | 8.66e-6 | 1.26e-5 | 83100 |

Measured order between 512² and 1024²: 2.00 for ``v_x``, ``v_y``, and ``P``.

## Notes

DYREL solver, tolerance ``10^{-9}``, CPU backend, single process. The pressure gradient is
about ``10^4`` times larger than the viscous forces, so the velocity error depends on the
small viscous part of the body force; an error in that part leaves the pressure converging
while the velocity error stalls.
