# Governing equations

## Stokes equations

Deformation of compressible viscous flow is described by the equations of conservation of momentum and mass:

$\begin{align}
\nabla\cdot\boldsymbol{\tau} - \nabla p = \boldsymbol{f}
\end{align}$

$\begin{align}
\nabla\cdot\boldsymbol{v} = - \beta \frac{\partial p}{\partial t} + \alpha \frac{\partial T}{\partial t}
\end{align}$

where $\boldsymbol{\tau}$ is the deviatoric stress tensor, $p$ is pressure, $f$ is the external forces vector, $\boldsymbol{v}$ is the velocity vector, $\beta$ is the compressibility coefficient, $\alpha$ is the thermal expansivity coefficient and $T$ is temperature.

The `ρg` argument of `solve!` is $\boldsymbol{f}$, one array per dimension on the cell centers. For a body force that is a gravitational acceleration $\boldsymbol{g}$ this is $\rho\boldsymbol{g}$, hence the name.

## Constitutive equation

To close the system of equations (1)-(2), we further need the constitutive relationship between stress and deformation. In its simplest linear form this is:

$\begin{align}
\boldsymbol{\tau} = 2 \eta \boldsymbol{\dot\varepsilon}
\end{align}$

where $\eta$ is the shear viscosity and  $\boldsymbol{\dot\varepsilon}$ is the deviatoric strain tensor.
## Heat diffusion
The pseudo-transient heat-diffusion equation is:

$\begin{align}
\rho C_p \frac{\partial T}{\partial t} = \nabla \cdot (\kappa\nabla T) + \boldsymbol{\tau}:\boldsymbol{\dot\varepsilon} + \alpha T \frac{DP}{Dt} + H
\end{align}$

where $\rho$ is density, $C_p$ is specific heat capacity, $\kappa$ is thermal conductivity, $T$ is temperature, $\boldsymbol{\tau}:\boldsymbol{\dot\varepsilon}$ is the energy dissipated by viscous deformation (shear heating), $\alpha T \, DP/Dt$ is adiabatic heating with thermal expansivity $\alpha$, and $H$ is the sum of any other source terms, such as radiogenic heat production.

The adiabatic term is included when the Stokes arrays are passed to `heatdiffusion_PT!` (`stokes` in `kwargs`). The material derivative is evaluated at the cell centers as

$\begin{align}
\frac{DP}{Dt} \approx \frac{P - P^{\text{old}}}{\Delta t} + \boldsymbol{v} \cdot \nabla P,
\end{align}$

where $P^{\text{old}}$ is the pressure of the previous time step in the same cell (`stokes.P0`), the velocity is the mean of the two faces of the cell, and $\nabla P$ uses three-point differences, which are exact for a quadratic pressure on a nonuniform grid, and one-sided differences, exact only for a linear pressure, at the domain boundary. Across a periodic seam the differences wrap to the opposite boundary cell. Periodic thermal boundary conditions in the vertical direction are rejected when `stokes` is passed, because the pressure is not periodic under gravity. The pressure must therefore not also be advected by the script, which would count $\boldsymbol{v} \cdot \nabla P$ twice. The pressure must also be initialized, for example to the lithostatic pressure: a pressure that jumps from zero in the first time step produces strong spurious heating.
