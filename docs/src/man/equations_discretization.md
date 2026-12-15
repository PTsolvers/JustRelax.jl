# Discretization

## Spatial discretization

We discretize both the Stokes and heat diffusion equations using a Finite Differences approach on a staggered grid (see Taras Gerya, [*Introduction to Numerical Geodynamic Modelling*, 2nd ed., Cambridge University Press, 2019](https://doi.org/10.1017/9781316534243)). Pressure, temperature and the diagonal stress/strain-rate components (`Cᵢᵢ`) live at cell centers, the off-diagonal components (`Cᵢⱼ`) at cell vertices in 2D and on cell edges in 3D, and velocity/flux components on the cell faces they cross:

![Staggered-grid cell in 2D and 3D: pressure, temperature and normal stress at the cell center, shear stress at vertices (2D) or edge midpoints (3D), and each velocity component on the faces normal to it](../assets/staggered_grid_stencil.svg)

*Staggered-grid layout of a 2D and a 3D cell.*

### Viscosity at the shear-stress nodes

The shear stress needs the viscosity at the cell vertices in 2D and on the cell edges in 3D:

| Solver | Viscosity at the shear-stress nodes |
|---|---|
| DYREL, 2D | Rheology evaluated at the vertices, with the vertex phase ratios |
| DYREL, 3D | Harmonic mean of the four surrounding cells |
| APT, with phase ratios | Harmonic mean of the four surrounding cells |
| APT, with bulk and shear moduli `K, G` | Arithmetic mean of the four surrounding cells |

The APT method for a single `MaterialParams` computes the shear stress at the cell centers and
interpolates it to the nodes instead. The variational versions use the same averages.

A node on a wall has cells on one side only. Their
viscosity is first extrapolated to the wall, linearly in ``\log\eta`` over half a cell,
with the smaller of the slopes between the two nearest pairs of cells. If those slopes differ
in sign, or one is zero as next to a material boundary, the cell value is used unchanged.
Taking the cell value everywhere would make the wall shear stress first-order accurate
wherever the viscosity varies along the wall normal. The extrapolation assumes equal spacing
of the cells next to the wall, so it is approximate on a grid that is refined there.
Periodic boundaries average across the seam.

## Time and pseudo-time discretization of the APT equations

### Heat diffusion
$\begin{align}
\widetilde{\theta}\frac{q^{n+1}_{x} - q^{n}_{x}}{\Delta \psi} + q^{n+1}_{x} &= -\kappa\frac{\partial T^{n}}{\partial x} \\
\widetilde{\theta}\frac{q^{n+1}_{y} - q^{n}_{y}}{\Delta \psi} + q^{n+1}_{y} &= -\kappa\frac{\partial T^{n}}{\partial y} \\
\widetilde{\rho}\frac{T^{n+1} - T^n}{\Delta \psi} + \rho C_p \frac{ T^{n+1} - T^t}{\Delta t} &=
-\left(\frac{\partial q^{n+1}_{x}}{\partial x} + \frac{\partial q^{n+1}_{y}}{\partial y}\right)
\end{align}$

Upon convergence we recover

$\begin{align}
T^{t+\Delta t}     = T^{n+1}      \\
q^{t+\Delta t}_{x} = q^{n+1}_{x}  \\
q^{t+\Delta t}_{y} = q^{n+1}_{y}  \\
\end{align}$

### Stokes equations

#### Conservation of momentum

$\begin{align}
\widetilde{\rho}\frac{u^{n+1}_x - u^n_x}{\Delta\psi} =
(\nabla\cdot\boldsymbol{\tau}^{n+1})_x - \frac{\partial p^{n+1}}{\partial x} - \rho g_x \\
\end{align}$

$\begin{align}
\widetilde{\rho}\frac{u^{n+1}_y - u^n_y}{\Delta\psi} =
(\nabla\cdot\boldsymbol{\tau}^{n+1})_y - \frac{\partial p^{n+1}}{\partial y} - \rho g_y \\
\end{align}$

#### Conservation of mass

$\begin{align}
\frac{1}{\widetilde{K}}\frac{p^{n+1} - p^{n}}{\Delta\psi} +
\left(\frac{\partial u^{n}_x}{\partial x} + \frac{\partial u^{n}_y}{\partial y} \right) =
\frac{1}{\Delta t} \left( -\beta (p^{n+1} - p^{t}) + \alpha (T^{t+\Delta t} - T^{t}) \right) \\
\end{align}$

#### Constitutive equation

$\begin{align}
\frac{1}{2\widetilde{G}} \frac{\boldsymbol{\tau}^{n+1} - \boldsymbol{\tau}^n}{\Delta\psi} +
\frac{1}{2G}\frac{\boldsymbol{\tau}^{n+1} - \boldsymbol{\tau}^t}{\Delta t} +
\frac{\boldsymbol{\tau^{n+1}}}{2\eta} =
\dot{\boldsymbol{\varepsilon}}
\end{align}$
