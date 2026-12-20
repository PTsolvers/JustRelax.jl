# Constitutive equation

In the most general case, JustRelax.jl implements a visco-elasto-plastic rheology: viscous, elastic and plastic elements act in series, so their strain rates add:

$\begin{align}
\boldsymbol{\dot\varepsilon} =
\boldsymbol{\dot\varepsilon}^{\text{viscous}} +
\boldsymbol{\dot\varepsilon}^{\text{elastic}} +
\boldsymbol{\dot\varepsilon}^{\text{plastic}}
\end{align}$

or

$\begin{align}
\boldsymbol{\dot\varepsilon} =
\frac{1}{2\eta_{\text{eff}}}\boldsymbol{\tau} +
\frac{1}{2G} \frac{D\boldsymbol{\tau}}{Dt}  + \dot\lambda\frac{\partial Q}{\partial \boldsymbol{\tau}_{II}}
\end{align}$

![Viscous dashpot with effective viscosity eta_eff, elastic spring with shear modulus G, and plastic slider with yield function F and plastic multiplier lambda-dot in parallel with a regularization dashpot eta_reg, all in series under the deviatoric stress tau](../assets/rheology_series.svg)

*Visco-elasto-plastic rheology as viscous, elastic and plastic elements in series.*

where $\eta_{\text{eff}}$ is the effective viscosity, $G$ is the elastic shear modulus, $\dot\lambda$ is the plastic multiplier, and $Q$ is the plastic flow potential:

$\begin{align}
Q = \boldsymbol{\tau}_{II} - p\sin{\psi}
\end{align}$

where $\psi$ is the dilation angle.

## Effective viscosity

The effective viscosity of a non-Newtonian Maxwell body is defined as:

$\begin{align}
\eta_{\text{eff}} = \frac{1}{\frac{1}{\eta^{\text{diff}}} + \frac{1}{\eta^{\text{disl}}}}
\end{align}$

where $\eta^{\text{diff}}$ and $\eta^{\text{disl}}$ are the diffusion and dislocation creep viscosities. These are computed from their respective strain rate equations:

$\begin{align}
\dot{ε}_{II}^{\text{diff}} = A^{\text{diff}} τ_{II}^{n^{\text{diff}}} d^{p} f_{H_2O}^{r^{\text{diff}}} \exp \left(- {{E^{\text{diff}} + PV^{\text{diff}}} \over RT} \right) \\
\dot{ε}_{II}^{\text{disl}} = A^{\text{disl}} τ_{II}^{n^{\text{disl}}} f_{H_2O}^{r^{\text{disl}}} \exp \left(- {{E^{\text{disl}} + PV^{\text{disl}}} \over RT} \right)
\end{align}$

where $A$ material specific parameter, $n$ is the stress powerlaw exponent, $p$ is the negative defined grain size exponent, $f$ is the water fugacity, $r$ is the water fugacity exponent, $E$ is the activation energy, $PV$ is the activation volume, and $R$ is the universal gas constant.

## Elastic stress

The elastic stress is rotated on the particles with the vorticity $\boldsymbol{\omega} = \nabla \times \boldsymbol{v}$ of the current velocity field (GeoParams.jl `rotate_elastic_stress2D` and `rotate_elastic_stress3D`). `stokes.ω` stores half the curl: `yz` holds $\frac{1}{2}\left(\partial v_z/\partial y - \partial v_y/\partial z\right)$, `xz` holds $\frac{1}{2}\left(\partial v_x/\partial z - \partial v_z/\partial x\right)$ and `xy` holds $\frac{1}{2}\left(\partial v_y/\partial x - \partial v_x/\partial y\right)$. Over a time step the material rotates by the angle $\theta$ about the unit axis $\boldsymbol{n}$:

$\begin{align}
    \theta = \frac{\Delta t \, \lVert\boldsymbol{\omega}\rVert}{2}, \qquad
    \boldsymbol{n} = \frac{\boldsymbol{\omega}}{\lVert\boldsymbol{\omega}\rVert}
\end{align}$

In 3D, the Euler–Rodrigues rotation matrix is

$\begin{align}
    \boldsymbol{R} = \cos{\theta}\,\boldsymbol{I} + \sin{\theta}
    \begin{bmatrix}
        0 & -n_3 & n_2 \\
        n_3 & 0 & -n_1 \\
       -n_2 & n_1 & 0 \\
    \end{bmatrix}
    + (1-\cos{\theta})\, \boldsymbol{n} \boldsymbol{n}^T
\end{align}$

and the stress is left unchanged where $\boldsymbol{\omega} = 0$. In 2D the rotation is about the out-of-plane axis, with $\theta = \frac{\Delta t}{2}\left(\frac{\partial v_y}{\partial x} - \frac{\partial v_x}{\partial y}\right)$ and

$\begin{align}
    \boldsymbol{R} =
    \begin{bmatrix}
        \cos{\theta} & -\sin{\theta} \\
        \sin{\theta} & \cos{\theta} \\
    \end{bmatrix}
\end{align}$

In both cases the rotated stress is

$\begin{align}
    \boldsymbol{\tau}^{\star}=\boldsymbol{R}\boldsymbol{\tau}\boldsymbol{R}^T
\end{align}$

## Plastic formulation

JustRelax.jl implements the regularized plasticity model from [Duretz et al 2021](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2021GC009675). In this formulation, the yield function is given by

$\begin{align}
F = \tau_{II} - \left( P \sin{\phi} + C \cos{\phi} + \dot\lambda \eta_{\text{reg}}\right) \geq 0
\end{align}$

where $\eta_{\text{reg}}$ is a regularization term and

$\begin{align}
\dot\lambda = \frac{F^{\text{trial}}}{\eta_{ve} + \eta_{\text{reg}} + K \Delta t \sin{\psi}\sin{\phi}}, \qquad
\eta_{ve} = \frac{\eta}{1 + \eta/(G\Delta t)}
\end{align}$

where $F^{\text{trial}}$ is the yield function of the visco-elastic trial stress, $\eta_{ve}$ the visco-elastic viscosity and $K$ the bulk modulus; the volumetric term vanishes for incompressible materials.

For this yield function, the pseudo-transient iterations resolve the non-linearity of $\dot\lambda$, so no local Newton solve with $\frac{\partial F}{\partial \dot\lambda}$ is needed.

### Tensile cap

`DruckerPragerCap` (Popov et al., 2025) bounds the Drucker–Prager cone on its tensile side with a circular cap through the tensile strength $p_T < 0$:

$\begin{align}
F =
\begin{cases}
\tau_{II} - P \sin{\phi} - C \cos{\phi} & \text{shear branch} \\
a \left( \sqrt{\tau_{II}^2 + (P - p_y)^2} - R_y \right) & \text{tensile cap}
\end{cases}
\end{align}$

where $a = \sqrt{1 + \sin^2{\phi}}$, and the center $p_y$ and radius $R_y = p_y - p_T$ make the cap meet the cone tangentially at $(p_d, \tau_d)$. The cap applies to stress states on the tensile side of the line from $(p_y, 0)$ through $(p_d, \tau_d)$. Its local Newton return map is described in [Tensile cap plasticity](@ref).

![Yield surface in the pressure and second stress invariant plane: the Drucker-Prager shear branch for pressures above p_d, a circular tensile cap from the tensile strength p_T at zero stress to the delimiter point (p_d, tau_d), and the dashed cone that the cap replaces](../assets/yield_surface.svg)

*Drucker–Prager yield surface with tensile cap for $\phi = 30^\circ$, $C = 10$ MPa and $p_T = -4$ MPa.*

### Fluid pressure

A prescribed fluid (pore) pressure $P_f$ lowers the pressure seen by the yield function and the flow potential to the effective pressure $P - P_f$, for example $F = \tau_{II} - \left( (P - P_f) \sin{\phi} + C \cos{\phi} \right)$. Pass it as a cell-centered field `Pf` in the `args` NamedTuple given to the solver:

```julia
Pf = @zeros(ni...)   # same size as stokes.P
args = (; T = thermal.Tc, P = stokes.P, dt, Pf)
```

All Stokes solvers (`solve!`, `solve_VariationalStokes!`, `solve_DYREL!`, `solve_VariationalDYREL!`) read it. Momentum and continuity use the total pressure $P$. Without a `Pf` entry, $P_f = 0$.

## Selecting the constitutive model in JustRelax.jl

All the local calculations corresponding to the effective rheology are implemented in GeoParams.jl. The composite rheology is implemented using the `CompositeRheology` object. An example of how to set up a visco-elasto-viscoplastic rheology is shown below:

```julia
# elasticity
el    = ConstantElasticity(;
    G = 40e9, # shear modulus [Pa]
    ν = 0.45, # Poisson coefficient
)
# Olivine dislocation law from Hirth and Kohlstedt 2003
disl_wet_olivine  = SetDislocationCreep(Dislocation.wet_olivine1_Hirth_2003)
# Olivine diffusion law from Hirth and Kohlstedt 2003
diff_wet_olivine  = SetDiffusionCreep(Diffusion.wet_olivine_Hirth_2003)
# plasticity
ϕ     = 30   # friction angle
Ψ     = 5    # dilation angle
C     = 1e6  # cohesion [Pa]
η_reg = 1e16 # viscosity regularization term [Pa s]
pl    = DruckerPrager_regularised(; C = C, ϕ = ϕ, η_vp=η_reg, Ψ=Ψ)
# composite rheology
rheology = CompositeRheology(
    (el, disl_wet_olivine, diff_wet_olivine, pl)
)
```

`rheology` then needs to be passed into a `MaterialParams` object with the help of `SetMaterialParams`:

```julia
rheology = (
    SetMaterialParams(;
        Phase             = 1,
        CompositeRheology = rheology,
        # other material properties here
    ),
)
```

### Multiple rheology phases

It is common in geodynamic models to have multiple rheology phases. In this case, we just need to build a tuple containing every single material phase properties:
```julia
rheology = (
    SetMaterialParams(;
        Phase             = 1,
        CompositeRheology = rheology_one,
        # other material properties here
    ),
        SetMaterialParams(;
        Phase             = 2,
        CompositeRheology = rheology_two,
        # other material properties here
    ),
)
```

Where several phases share a cell, vertex or edge, the viscosity is the harmonic mean of the phase viscosities weighted by their phase ratios $r_p$; every other material parameter (shear modulus, thermal expansivity, density, shear-heating efficiency) is the arithmetic mean $\sum_p r_p\, x_p$. The visco-elastic trial stress therefore uses $G = \sum_p r_p G_p$, which is infinite as soon as a phase without elasticity is present. The APT and DYREL solvers apply the plastic return once per phase to that common trial stress, each phase with its own plastic law and bulk modulus, and weight the results (plastic multiplier, plastic strain rate, pressure correction) by $r_p$.

### Computing the effective viscosity

The effective viscosity is computed internally during the Stokes solver. However, it can also be computed externally with the `compute_viscosity!` function as follows:

```julia
# Rheology
args             = (T=T, P=P, dt = dt)
viscosity_cutoff = (1e18, 1e23)
compute_viscosity!(stokes, phase_ratios, args, rheology, viscosity_cutoff)
```

where `T` and `P` are the temperature and pressure fields defined at the **cell centers**, `dt` is the time step, and `phase_ratios` is an object containing the phase ratios corresponding to each material phase, of each cell.

### Elastic stress rotation

The elastic stress rotation is done on the particles.

1. Allocate stress tensor on the particles:
```julia
pτ = StressParticles(particles)
```

2. Since JustPIC.jl requires the fields to be defined at the cell vertices, we need to allocate a couple of buffer arrays where we will interpolate the normal components of the stress tensor:
```julia
τxx_v = @zeros(ni.+1...)
τyy_v = @zeros(ni.+1...)
```

3. During time stepping:
```julia
# 1. interpolate stress back to the grid (variational runs pass the RockRatio: stress2grid!(stokes, pτ, particles, ϕ))
stress2grid!(stokes, pτ, particles)
# 2. solve Stokes equations....
#
# 3. rotate stresses
rotate_stress!(pτ, stokes, particles, dt)
# 4. advection step
    # advect particles in space
advection!(particles, RungeKutta2(), @velocity(stokes), dt)
    # advect particles in memory
move_particles!(particles, particle_args)
    # check if we need to inject particles
    # need stresses on the vertices for injection purposes
center2vertex!(τxx_v, stokes.τ.xx)
center2vertex!(τyy_v, stokes.τ.yy)
inject_particles_phase!(
        particles,
        pPhases,
        pτ,
        (τxx_v, τyy_v, stokes.τ.xy, stokes.ω.xy)
)
```

`rotate_stress!` adds to each particle the change of the grid stress since `stress2grid!`, then rotates it as described in [Elastic stress](@ref).
