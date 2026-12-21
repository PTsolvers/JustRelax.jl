The Accelerated Pseudo-Transient (APT) method consists in augmenting the
right-hand-side of the target PDE with a pseudo-time derivative (where $\psi$ is
the pseudo-time) of the primary variables. We then solve the resulting system of
equations with an iterative method. The pseudo-time derivative is then gradually
reduced, until the original PDE is solved and the changes in the primary
variables are below a preset tolerance. Räss et al. (2022) describe the method
and derive its iteration parameters in [*Assessing the robustness and scalability
of the accelerated pseudo-transient method*](https://doi.org/10.5194/gmd-15-5757-2022).

## Heat diffusion
The APT heat-diffusion equation is:

$\begin{align}
\widetilde{\rho}\frac{\partial T}{\partial \psi} + \rho C_p \frac{\partial T}{\partial t} = \nabla \cdot (\kappa\nabla T) = -\nabla q
\end{align}$

We use a second order APT scheme were continuation is also done on the flux, so that:

$\begin{align}
\widetilde{\theta}\frac{\partial q}{\partial \psi} + q  = -\kappa\nabla T
\end{align}$

## Stokes equations

For example, the APT formulation of the Stokes equations yields:

$\begin{align}
\widetilde{\rho}\frac{\partial \boldsymbol{u}}{\partial \psi} = \nabla\cdot\boldsymbol{\tau} - \nabla p - \boldsymbol{f}
\end{align}$

$\begin{align}
\frac{1}{\widetilde{K}}\frac{\partial p}{\partial \psi} + \nabla\cdot\boldsymbol{v} = - \beta \frac{\partial p}{\partial t} + \alpha \frac{\partial T}{\partial t}
\end{align}$

## Constitutive equations
A APT continuation is also done on the constitutive law:

$\begin{align}
\frac{1}{2\widetilde{G}} \frac{\partial\boldsymbol{\tau}}{\partial\psi}+ \frac{1}{2G}\frac{D\boldsymbol{\tau}}{Dt} + \frac{\boldsymbol{\tau}}{2\eta} = \dot{\boldsymbol{\varepsilon}}
\end{align}$

where the wide tile denotes the effective damping coefficients and $\psi$ is the pseudo-time step. These are defined as in [Räss et al. (2022)](https://gmd.copernicus.org/articles/15/5757/2022/):

$\begin{align}
\widetilde{\rho} = Re\frac{\eta}{\widetilde{V}L}, \qquad \widetilde{G} = \frac{\widetilde{\rho} \widetilde{V}^2}{r+2}, \qquad \widetilde{K} = r \widetilde{G}
\end{align}$

and

$\begin{align}
\widetilde{V} = \sqrt{ \frac{\widetilde{K} +2\widetilde{G}}{\widetilde{\rho}}}, \qquad r = \frac{\widetilde{K}}{\widetilde{G}}, \qquad Re = \frac{\widetilde{\rho}\widetilde{V}L}{\eta}
\end{align}$

where the P-wave $\widetilde{V}=V_p$ is the characteristic velocity scale for Stokes, and $Re$ is the Reynolds number.

### Free-surface stabilization

The free-surface stabilization of the Stokes solvers, enabled with the keyword `free_surface`,
adds

$\begin{align}
R_n^{FS} = R_n + \theta\Delta t\left[v_n\min\!\left(\frac{\partial(\rho g_n)}{\partial n}, 0\right) + \boldsymbol{v}_h\cdot\nabla_h(\rho g_n)\right]
\end{align}$

to the vertical momentum residual, where $n$ is the vertical direction and $h$ the horizontal
ones. Only the stabilizing sign of the vertical gradient enters. `free_surface = true` sets
$\theta = 1$, which is first order in time and monotone; a number in $[1/2, 1]$ sets $\theta$
itself. $\theta = 1/2$ is second order, but the topography alternates in sign when $\Delta t$
exceeds twice the relaxation time of the surface. The term contributes the local operator diagonal

$\begin{align}
c_{FS} = -\theta\Delta t\min\!\left(\frac{\partial(\rho g_n)}{\partial n}, 0\right) \ge 0.
\end{align}$

The standard APT update uses
$\eta_{d\tau}/(\eta_\tau + \eta_{d\tau}c_{FS})$ for the stabilized vertical
pseudo-time step. DYREL adds the same $c_{FS}$ to its vertical diagonal
preconditioner and Gershgorin eigenvalue bound, and the horizontal couplings to the bound.
This keeps the iterative coefficients consistent with the stabilized residual.

<!--
### Physical parameters

| Symbol                           | Parameter              |
| :------------------------------- | :--------------------: |
| $T$                              | Temperature            |
| $q$                              | Flux                   |
| $\boldsymbol{\tau}$              | Deviatoric stress      |
| $\dot{\boldsymbol{\varepsilon}}$ | Deviatoric strain rate |
| $\boldsymbol{u}$                 | Velocity               |
| $\boldsymbol{f}$                 | External forces        |
| $P$                              | Pressure               |
| $\eta$                           | Viscosity              |
| $\rho$                           | Density                |
| $\beta$                          | Compressibility        |
| $G$                              | Shear modulus          |
| $\alpha$                         | Thermal expansivity    |
| $C_p$                            | Heat capacity          |
| $\kappa$                         | Heat conductivity      |
-->

### Pseudo-transient parameters

| Symbol               | Parameter                     |
| :------------------- | :---------------------------: |
| $\psi$                | Pseudo time step              |
| $\widetilde{K}$      | Pseudo bulk modulus           |
| $\widetilde{G}$      | Pseudo shear modulus          |
| $\widetilde{V}$      | Characteristic velocity scale |
| $\widetilde{\rho}$   | Pseudo density                |
| $\widetilde{\theta}$ | Relaxation time               |
| $Re$                 | Reynolds number               |

## Convergence

`solve!` evaluates the residuals every `nout` iterations and stops once the
largest of the momentum and continuity errors falls below `ϵ_abs`, or
below `ϵ_rel` relative to its first evaluation. The errors are dimensionless: the residuals
are scaled by the domain length and by the current largest deviatoric stress or velocity, as in
[DYREL](./DYREL.md). The damping coefficients stay
fixed during the solve, so the error decays at a rate set by the `CFL` and `Re`
choices; the [self-tuned DYREL solver](@ref "Using the APT method with auto tuned damping coefficients")
recomputes them from the current viscosity instead.

![Error against iteration count for one plastic time step of the shear-band benchmark: the accelerated pseudo-transient solver decays steadily and reaches the tolerance after about 1500 iterations, DYREL after about 1300 with a sawtooth from its Powell–Hestenes pressure updates, and DYREL with Anderson acceleration after about 900](../assets/residual_convergence.svg)

*Error history of one plastic time step of the 32 × 32 shear-band benchmark, each solver measured by its own convergence criterion against the tolerance 10⁻⁶ (dashed).*

### Unconverged solves

The keyword `allow_unconverged` sets what a Stokes solver does when it stops at its iteration
limit without reaching the tolerance. It applies to `solve!`, `solve_VariationalStokes!`,
`solve_DYREL!`, and `solve_VariationalDYREL!`:

| Value | Behavior |
|---|---|
| `true` (default) | Warns with the final residuals and returns; `stokes` holds the unconverged solution. |
| `false` | Throws an error with the final residuals. |

In MPI runs the warning is printed on rank 0 only, and the error is thrown on every rank.

In both cases the solver has already updated `stokes`. With the default, a time loop continues
from the unconverged solution, so check the `converged` field of the returned `NamedTuple`
where accuracy matters, or stop the run at the first failed solve:

```julia
out = solve!(
    stokes, pt_stokes, grid, flow_bcs, ρg, phase_ratios, rheology, args, dt, igg;
    kwargs = (; iterMax = 50.0e3, nout = 500, allow_unconverged = false)
)
```

## Reference

Räss, L., Utkin, I., Duretz, T., Omlin, S., and Podladchikov, Y. Y. (2022).
Assessing the robustness and scalability of the accelerated pseudo-transient
method. *Geoscientific Model Development*, 15, 5757–5786.
[https://doi.org/10.5194/gmd-15-5757-2022](https://doi.org/10.5194/gmd-15-5757-2022).
