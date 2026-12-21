# Discretization

## Spatial discretization

We discretize both the Stokes and heat diffusion equations using a Finite Differences approach on a staggered grid (see Taras Gerya, [*Introduction to Numerical Geodynamic Modelling*, 2nd ed., Cambridge University Press, 2019](https://doi.org/10.1017/9781316534243)). Pressure, temperature and the diagonal stress/strain-rate components (`Cᵢᵢ`) live at cell centers, the off-diagonal components (`Cᵢⱼ`) at cell vertices in 2D and on cell edges in 3D, and velocity/flux components on the cell faces they cross:

![Staggered-grid cell in 2D and 3D: pressure, temperature and normal stress at the cell center, shear stress at vertices (2D) or edge midpoints (3D), and each velocity component on the faces normal to it](../assets/staggered_grid_stencil.svg)

*Staggered-grid layout of a 2D and a 3D cell.*

### Stress components away from their owner

How each location obtains the tensor components, viscosities and history it does not own is described in [Field interpolations](@ref).

## Time and pseudo-time discretization of the APT equations

### Heat diffusion
$\begin{align}
\widetilde{\theta}\frac{q^{n+1}_{x} - q^{n}_{x}}{\Delta \psi} + q^{n+1}_{x} &= -\kappa\frac{T^n_{i+1,j} - T^n_{i,j}}{\Delta x} \\
\widetilde{\theta}\frac{q^{n+1}_{y} - q^{n}_{y}}{\Delta \psi} + q^{n+1}_{y} &= -\kappa\frac{T^n_{i,j+1} - T^n_{i,j}}{\Delta y} \\
\widetilde{\rho}\frac{T^{n+1} - T^n}{\Delta \psi} + \rho C_p \frac{ T^{n+1} - T^t}{\Delta t} &=
-\left(\frac{\partial q_{x}}{\partial x} + \frac{\partial q_{y}}{\partial y}\right) + H
\end{align}$

where $\kappa$ is the thermal conductivity and $H$ the sum of the enabled heat sources.

Upon convergence we recover

$\begin{align}
T^{t+\Delta t}     = T^{n+1}      \\
q^{t+\Delta t}_{x} = q^{n+1}_{x}  \\
q^{t+\Delta t}_{y} = q^{n+1}_{y}  \\
\end{align}$

### Stokes equations

#### Conservation of momentum

$\begin{align}
\widetilde{\rho}\frac{u^{n+1}_{x,i+1/2,j} - u^n_{x,i+1/2,j}}{\Delta\psi} =
\left(\nabla\cdot\boldsymbol{\tau}^{n+1}\right)_x - \frac{p^{n+1}_{i+1,j} - p^{n+1}_{i,j}}{\Delta x} - \rho g_x \\
\end{align}$

$\begin{align}
\widetilde{\rho}\frac{u^{n+1}_{y,i,j+1/2} - u^n_{y,i,j+1/2}}{\Delta\psi} =
\left(\nabla\cdot\boldsymbol{\tau}^{n+1}\right)_y - \frac{p^{n+1}_{i,j+1} - p^{n+1}_{i,j}}{\Delta y} - \rho g_y \\
\end{align}$

#### Conservation of mass

$\begin{align}
\frac{1}{\widetilde{K}}\frac{p^{n+1}_{i,j} - p^{n}_{i,j}}{\Delta\psi} +
\frac{u^n_{x,i+1/2,j} - u^n_{x,i-1/2,j}}{\Delta x} + \frac{u^n_{y,i,j+1/2} - u^n_{y,i,j-1/2}}{\Delta y} =
\frac{1}{\Delta t} \left( -\beta (p^{n+1}_{i,j} - p^{t}_{i,j}) + \alpha (T^{t+\Delta t}_{i,j} - T^{t}_{i,j}) \right) \\
\end{align}$

Each iteration updates the pressure first and then the velocity, so the momentum update reads the new pressure and stress.

#### Constitutive equation

$\begin{align}
\frac{1}{2\widetilde{G}} \frac{\boldsymbol{\tau}^{n+1} - \boldsymbol{\tau}^n}{\Delta\psi} +
\frac{1}{2G}\frac{\boldsymbol{\tau}^{n+1} - \boldsymbol{\tau}^t}{\Delta t} +
\frac{\boldsymbol{\tau^{n+1}}}{2\eta} =
\dot{\boldsymbol{\varepsilon}}
\end{align}$
