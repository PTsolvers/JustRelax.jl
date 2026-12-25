# Mathematical conventions and numerical changes

Read before changing equations, rheology, discrete operators, boundary/load terms,
iteration coefficients, or residual definitions. This is an equation-to-code map
and a guide to what a change must preserve, not a proof that every implementation
is mathematically correct. Check the exact method, dimension, and options in use.

Use [solvers.md](solvers.md) for iteration order and calling conventions,
[grid.md](grid.md) for storage/spacing, and [mpi.md](mpi.md) for distributed
ownership and reductions. Longer derivations belong in the manual pages linked
below. Update this reference when a mathematical convention or assumption changes.

## Notation, units, and signs

For dimensional models, use a consistent unit system. Typical SI dimensions are:

| Quantity | Meaning | Units |
|---|---|---|
| `P`, `τ`, bulk/shear moduli | Pressure, deviatoric stress, elastic moduli | Pa |
| `V`, `U` | Velocity, displacement | m/s, m |
| `ε`, `Δε`, `∇V` | Deviatoric strain rate, strain increment, velocity divergence | 1/s, dimensionless, 1/s |
| `η`, physical `dt` | Viscosity, elapsed physical time | Pa s, s |
| `ρg` | Supplied momentum forcing, not acceleration alone | Pa/m |
| Thermal conductivity, `ρCp` | Conductivity, volumetric heat capacity | W/(m K), J/(m³ K) |
| Volumetric heating | Power per volume | W/m³ |

`K` means bulk modulus in pressure kernels but conductivity in thermal kernels;
`Q` is a volumetric source in continuity but also denotes a plastic flow potential
in mathematical descriptions. Resolve symbols from the function being changed.
For nondimensional models, record characteristic scales and convert all coupled
fields, constitutive parameters, forcing, time steps, and tolerances consistently.
There is no universal unit conversion implied by an array's element type.

The pressure/stress split is `σ = τ - P I`. In the standard Cartesian momentum
kernels, the unstabilized residual is

```text
Rᵤ = div(τ) - grad(P) - ρg.
```

Verify this sign against `compute_V!` and `compute_Res!` in
[VelocityKernels.jl](../src/stokes/VelocityKernels.jl). The vertical coordinate is
the last dimension and increases upwards; that does not alone determine the sign
of the supplied forcing. Trace [BuoyancyForces.jl](../src/rheology/BuoyancyForces.jl)
and the model's gravity definition before changing a sign. In particular,
`compute_lithostatic_pressure!` in [Utils.jl](../src/Utils.jl) integrates the supplied
column weight downward; check that its input balances the momentum residual.
See [governing equations](../docs/src/man/equations_basic.md), but do not equate
all manuals' external-force symbols without checking their equation orientation.

## Strain, stress, and invariants

The standard strain-rate kernels implement

```text
D = (grad(v) + grad(v)ᵀ)/2,
ε = D - div(v) I/3,
εxy = (∂y vx + ∂x vy)/2.
```

The subtraction is **one third even in 2D**; do not replace it with `1/nDim`.
Two stored in-plane normal components do not define a purely two-dimensional
trace subtraction. Plane-strain deviatoric invariant evaluations reconstruct the
out-of-plane component. For co-located components, the convention tested in
[rheology kernels 2D](../test/test_rheology_kernels2D.jl) is

```text
AII² = (Axx² + Ayy² + (Axx + Ayy)²)/2 + Axy².
```

In 3D the symmetric-tensor contraction gives
`AII² = (Axx² + Ayy² + Azz²)/2 + Ayz² + Axz² + Axy²`.
Follow the actual invariant helper and component order, including GeoParams
methods imported into the dimension module. Do not apply a co-located formula
to staggered fields without their gathering rule: averaging shear squares and
squaring an averaged shear are different nonlinear operations.

Sources: strain kernels in [VelocityKernels.jl](../src/stokes/VelocityKernels.jl),
invariant launchers in [StressKernels.jl](../src/stokes/StressKernels.jl), and
rheology evaluation in [Viscosity.jl](../src/rheology/Viscosity.jl).
Stored shear strain rates are tensor components, not engineering shear rates.
[StressUpdate.jl](../src/rheology/StressUpdate.jl)'s `_plastic_grad_primitive`
adapts GeoParams gradients to that convention and has specialized Drucker–Prager
and cap paths. Do not halve a shear gradient twice or replace those paths blindly.

## Governing balances and constitutive state

For the standard `_compute_P!` overload with finite bulk modulus and optional
thermal expansion, the physical continuity residual has the form

```text
RP = -(P - P0)/(K dt) - div(v) + Q/dt [+ α ΔT/dt].
```

The incompressible overload omits the pressure-storage term. `Q` is a per-step
volumetric fraction source here, not already a rate. See
[PressureKernels.jl](../src/stokes/PressureKernels.jl) for actual overloads, the
ghosted `ΔT` contract, material lookup, and pseudo-transient update. Do not reuse
this expression unchanged for plastic/variational DYREL pressure corrections.

The viscous relation is `τ = 2η ε`. Viscoelastic stress increments additionally
use old stress and `1/(G dt)`; increment-based branches use `Δε` with different
time factors. Keep physical old state fixed during the intended inner iteration.
Trace [StressKernels.jl](../src/stokes/StressKernels.jl),
[StressUpdate.jl](../src/rheology/StressUpdate.jl), and
[CapReturnMapping.jl](../src/rheology/CapReturnMapping.jl) for the selected law.
`Pf` changes effective pressure in plastic evaluation; total pressure still
appears in momentum. Yield function, flow potential, dilation, regularization,
and cap branches are not interchangeable; verify their gradients and supported
compressibility limits rather than treating every law as Drucker–Prager.

Every staggered location needs the full stress tensor (yield function, plastic
multiplier, τII viscosity), but owns only some components: centers own the normal
ones, vertices (2D) or edges (3D) the shear ones. A location forms the visco-elastic
trial stress of the components it owns, with its own viscosity and phase-mean modulus:

```text
T = 2 η_ve (ε + τ_o/(2 Ḡ dt)),   η_ve = η/(1 + η/(Ḡ dt)),   Ḡ = Σ_p r_p G_p.
```

A component it does not own is the arithmetic mean of the four nearest owners' `T`
(edges → edge for the other shear components in 3D); the return mapping then acts on
that trial tensor with `η_ve`, in APT and DYREL alike: once per phase (that phase's plastic law,
`η_vp` and `K_p dt`; `phase_plastic_return`), weighting λ, `λ ∂Q/∂τ`, the volumetric rate and
the pressure correction by `r_p`. APT relaxes the summed λ of the phases without a tensile cap
and scales their terms by the relaxed share, so its fixed point is DYREL's
(`plastic_return_APT`). **Never multiply an averaged strain rate by the
viscosity or modulus of another location**: next to weak neighbors a stiff location
then carries about `2 η_ve av(ε)` (`≈ 2 G dt av(ε)` when `η ≫ G dt`) that no owner carries, and yields falsely. Strain rates
are averaged across locations only for `η_vep` (`cache_tensors`) and the
strain-rate viscosity of `compute_viscosity!` (shear components at centers; in 2D, normal
components at vertices).
The shear location uses `ηv` in 2D and the harmonic mean of the four cells around an
edge in 3D. With a `RockRatio`, a masked shear owner contributes zero (divisor stays 4)
and masked centers are left out of the normal mean (`av_valid`). Helpers: `trial_stress`,
`trial_viscosity` (the `η_ve` of the APT relaxation), `with_trial`, `av_valid`, `trial_buffers` in [StressUpdate.jl](../src/rheology/StressUpdate.jl).
User-facing summary and interpolation table: [field interpolations](../docs/src/man/field_interpolations.md).

The old stress follows the same ownership: the cell-centered shear components of
`τ_o` are the mean of the vertex or edge old stress (`shear2center!`, called by
`stress2grid!` and after the copy into `τ_o` of every solve but the single-`MaterialParams`
`solve!` methods, whose centers compute their own shear stress), so `τ - τ_o` pairs like with
like in shear heating and the particle stress update. 3D boundary edges of `τ_o` keep
their own value; do not fill them from the interior (free slip would gain a wall stress).

**Mixture rule at a point with several phases: only the viscosity is a harmonic mean over the
phases (`compute_phase_viscosity`); every other material parameter is the arithmetic mean
weighted by the phase ratios (`fn_ratio`)** — shear modulus, thermal expansivity, density,
shear-heating efficiency. The plastic return is per phase instead (above); only the older
single-location paths (`compute_τ_nonlinear!`) average bulk modulus and plastic parameters. A phase with `G = Inf` (no elasticity)
makes `Ḡ` infinite. Location averaging of a viscosity (3D edges, Gershgorin) is a separate rule.
Phase/property mixing is otherwise quantity- and location-specific. Inspect
[Viscosity.jl](../src/rheology/Viscosity.jl),
[Viscosity_VS.jl](../src/rheology/Viscosity_VS.jl), and
[BuoyancyForces.jl](../src/rheology/BuoyancyForces.jl) before replacing arithmetic,
harmonic, or nonlinear evaluation. Excluding the air phase renormalizes material
fractions; a subsequent rock-volume weight must not count that fraction twice.
Background: [constitutive equations](../docs/src/man/constitutive_equations.md).

## Thermal balance and physical time

The conduction target is `q = -k grad(T)` and
`ρCp (T - Told)/dt = -div(q) + S`, with `S` the sources actually enabled by the
selected method. Conductivity is not diffusivity: for constant properties the
latter is `k/ρCp`. Physical `dt` remains in the converged equation; pseudo-time
coefficients control iteration toward that equation.

[DiffusionPT_kernels.jl](../src/thermal_diffusion/DiffusionPT_kernels.jl) owns
flux signs, face conductivity sampling, fixed-flux boundary branches, source
terms, and temperature updates/residuals. Inspect both update and residual paths:
precomputed-property and rheology-based overloads need not accept identical
sources. `qT*2` fields and damped `qT*` fields have different roles; trace which
ones each residual uses before changing convergence checks. Thermal storage has
a ghost ring; compare the interior with physical reference coordinates.

[ShearHeating.jl](../src/thermal_diffusion/ShearHeating.jl) heats a cell with the
dissipation `τ:(ε - ε_el)`, `ε_el = (τ - τ_old)/(2 Ḡ dt)`: normal components at the center,
each shear component as the mean over its four owners (vertices, edges) of the owner's own
`2 τ (ε - ε_el)` with the owner's `Ḡ`, never a product of means (which is negative across a
viscosity contrast). GeoParams applies the efficiency. Each term is `τ²/η + τ ε_pl ≥ 0` for a
stress satisfying its constitutive update with the same `dt`; the clamp to nonnegative only
removes round-off and convergence-tolerance residue. Do not replace it with an unqualified
`τ:ε` expression. Adiabatic and other sources require matching units
and signs. Background: [APT equations](../docs/src/man/equations_APT.md).

## Spatial discretization

The Cartesian Stokes and conduction kernels use staggered finite differences.
Pressure and primary normal stress/strain-rate components are cell-centred; velocity
components are on their normal faces. Shear components are at vertices in 2D
and the corresponding edges in 3D. Temperature is cell-centred with ghost nodes;
heat fluxes cross cell faces. See [grid.md](grid.md) for actual array dimensions
and ghost offsets: geometric half-indices below are **not** Julia array indices.

For a 2D cell `(i,j)`, write `u = vx`, `v = vy`, cell widths as `hxᵢ`, `hyⱼ`,
and centre-to-centre distances as `δxᵢ₊½`, `δyⱼ₊½`. The interior operators are

```text
(div V)ᵢⱼ = (uᵢ₊½,ⱼ - uᵢ₋½,ⱼ)/hxᵢ
           + (vᵢ,ⱼ₊½ - vᵢ,ⱼ₋½)/hyⱼ,
(grad P)x,ᵢ₊½,ⱼ = (Pᵢ₊₁,ⱼ - Pᵢ,ⱼ)/δxᵢ₊½,
(grad P)y,ᵢ,ⱼ₊½ = (Pᵢ,ⱼ₊₁ - Pᵢ,ⱼ)/δyⱼ₊½.
```

Normal strain rates use the same face differences as divergence, followed by
the one-third trace subtraction described above. Vertex shear uses half the
sum of the transverse velocity differences, divided by their own sample
distances. The x-momentum stress divergence at an x-face combines an x-difference
of centre `τxx` with a y-difference of vertex `τxy`; y-momentum uses the matching
`τyy` and `τxy` differences. Pressure gradients, stress divergence, and sampled
body force must all land on the velocity row being updated. Extend this by
direction in 3D, retaining edge locations for each shear component.

The raw 2D array-index helpers in [MiniKernels.jl](../src/MiniKernels.jl) are:

```text
_d_xa(A, _dx, i,j) = (A[i+1,j]   - A[i,j])   * _dx
_d_ya(A, _dy, i,j) = (A[i,j+1]   - A[i,j])   * _dy
_d_xi(A, _dx, i,j) = (A[i+1,j+1] - A[i,j+1]) * _dx
_d_yi(A, _dy, i,j) = (A[i+1,j+1] - A[i+1,j]) * _dy
```

They are adjacent-sample differences at staggered locations, not a reason to
replace them by collocated `(A[i+1]-A[i-1])/(2dx)`. Trace caller offsets in
[VelocityKernels.jl](../src/stokes/VelocityKernels.jl). The 3D `_d_*i` helpers
offset both transverse directions; do not extrapolate the 2D array indices.

For conduction, the same centre/face pairing gives

```text
qxᵢ₊½,ⱼ = -kxᵢ₊½,ⱼ (Tᵢ₊₁,ⱼ - Tᵢ,ⱼ)/δxᵢ₊½,
(-div q)ᵢⱼ = -(qxᵢ₊½,ⱼ - qxᵢ₋½,ⱼ)/hxᵢ
              -(qyᵢ,ⱼ₊½ - qyᵢ,ⱼ₋½)/hyⱼ.
```

For constant conductivity on a uniform Cartesian interior, this composition
reduces to the five-point Laplacian in 2D or seven-point Laplacian in 3D.
With variable conductivity, preserve the face coefficient in `div(k grad T)`;
`k div(grad T)` is generally a different operator. Current precomputed-conductivity
flux kernels use arithmetic adjacent-cell averages. Do not substitute harmonic
averaging without treating it as a change in interface discretization. Follow
the rheology-based overload separately for its material/phase sampling.

On grids built from vertices, [Cartesian.jl](../src/grid/Cartesian.jl) defines
`di.vertex = diff(xvi)`, `di.center = diff(xci)`, and component-specific velocity
spacings. Divergence uses cell widths (`vertex`); pressure/normal-stress gradients
between centres use `center`; transverse velocity derivatives use the appropriate
velocity-grid spacing. Thermal boundary-face branches select spacings separately
from interior faces. Follow the actual `_di` argument, not just the helper name.
Uniform smooth interior staggered differences are centred second-order formulas;
this does not establish global order on stretched grids, at material jumps,
cut cells, or boundaries. Establish accuracy there with the relevant geometry
and boundary closure, not with a uniform-grid claim.

Ghost/physical boundary conditions, periodic seam wrapping, clamped interpolation,
and MPI halos complete the stencil. A clamped material average is not a field
boundary condition. Masked differences in
[variational MiniKernels.jl](../src/variational_stokes/MiniKernels.jl) difference
the sampled products `ϕ A`, so in general `D(ϕ A) != ϕ D(A)`. Preserve both the
weight's location and active-row policy. WENO advection in
[weno5.jl](../src/advection/weno5.jl) uses separate nonlinear upwind reconstructions;
the centred Stokes/conduction stencils do not describe its order or boundary rules.

Check [Stokes kernel tests](../test/test_stokes_kernels2D.jl) for stretched-grid
kinematics and momentum, [diffusion tests](../test/test_diffusion2D.jl) for
nonuniform cell widths, and [interpolation tests](../test/test_Interpolations.jl)
for transfer conventions. Add accuracy/refinement evidence for any claimed order;
an exact linear-field test or matching array size alone cannot establish it.

## Discrete weights and boundary operators

Write down an operator's input/output locations, spacing, and boundary closure
before changing it. Centre/vertex/face interpolation changes the discrete
equation; on nonuniform grids a constant `dx` substitution is not algebraically
equivalent. Reuse [MiniKernels.jl](../src/MiniKernels.jl),
[grid spacing accessors](../src/grid/Utils.jl), and
[Interpolations.jl](../src/Interpolations.jl); see [grid.md](grid.md) for layout.
An annular grid requires the applicable metric terms; a grid type alone is not
proof that every Cartesian solver implements those terms.

For variational methods, inspect [mask.jl](../src/variational_stokes/mask.jl),
[pressure kernels](../src/variational_stokes/PressureKernels.jl),
[velocity kernels](../src/variational_stokes/VelocityKernels.jl), and
[SurfacePressure.jl](../src/variational_stokes/SurfacePressure.jl).
Active-row selection, volume weighting, and preconditioner floors are separate
operations. Current 2D strain kernels use fractions to select entries, not scale
their values; stress-divergence weighting supplies the fraction. Current pressure
kernels apply the generic material update on active cells, weight the reported
continuity residual, and zero both `P` and `RP` on eliminated cells. Those zeros
are not physical air pressures. Do not substitute a fully weighted theoretical
continuity stencil without deriving and validating the coupled operator.

Prescribed interface pressure, physical boundary conditions, and a numerical
free-surface stabilization are distinct contributions. The stabilization adds
`θΔt (vn min(∂n(ρg), 0) + vh·∇h(ρg))` to the normal residual (`free_surface = θ`,
`true` = 1, 1/2 ≤ θ ≤ 1); the operator diagonal gains `c_fs = -θΔt min(∂n(ρg), 0) ≥ 0`
and the Gershgorin row sum also the absolute horizontal couplings. Match the sampling
in residual, pseudo-time update, diagonal, and eigenvalue bound through the shared
helpers `fssa_residual`, `fssa_normal_gradient`, `free_surface_diagonal`, and `fssa_row_sum`
([VelocityKernels.jl](../src/stokes/VelocityKernels.jl)). With a `RockRatio`, a normal face takes
over the gradient share of a face above it that is not a degree of freedom, so a column
carries the whole density jump of its surface. The stabilization stiffens the constant
pressure mode, so `free_surface ≠ 0` adds a secant correction of the mean pressure to each PH
pass (`correct_pressure_mean!` in `src/DYREL/solver.jl`).

Pressure gauge/null spaces depend on the boundary and constitutive problem.
Do not subtract a pressure mean when absolute pressure affects compressibility,
yield, or prescribed loads without checking the physical consequences. Likewise,
symmetry, adjointness, positive definiteness, exact conservation, or monotonicity
must be established for the actual discrete operator and inner product; do not
assume them for all solver branches or boundary closures.

## Iteration, residuals, and stopping

APT pseudo-time is an iterative device, distinct from physical time and its old
state. DYREL combines outer pressure/plastic updates with inner velocity
relaxation. Keep those iteration indices and their tolerances distinct.
[DYREL constructors](../src/DYREL/constructors.jl) define physical versus numerical
penalty scales; [Gershgorin.jl](../src/DYREL/Gershgorin.jl) and its variational
counterpart define bounds for the implemented preconditioned operator, not an
arbitrary continuum operator. Match viscosity averaging, masks, boundary
coefficients, and stabilization when changing any of them.
APT parameters such as `Re` tune the numerical continuation; their names do not
introduce physical inertia into the target creeping-flow problem. Check the
coefficient construction before interpreting a numerical wave speed or CFL
parameter as a physical model quantity.

Trace a stopping metric from residual assembly through masking, global reduction,
normalization, and the exact loop condition. A small iterate increment or inner
preconditioned residual is not by itself convergence of the physical equations.
Physical residuals, preconditioned residuals, relative drops, and constitutive
defects can have different units/scales. Iteration-budget exhaustion is not proof
of convergence. See [solvers.md](solvers.md) and the selected solver source.

[solver.jl](../src/DYREL/solver.jl)'s `nonzero_span` replaces a near-zero span by
one using an absolute `sqrt(eps)` threshold. Its own comment identifies a scaling
limitation for nondimensional problems with genuinely small spans. Check zero
pressure/velocity-span cases explicitly; do not present this fallback as
scale-invariant. Distributed metrics must use correct owned/active counts and
global reductions in the same collective order; see [mpi.md](mpi.md).

## Evidence and documentation gaps

The manual is useful derivation context, not a substitute for tracing the method.
Known examples to reconcile when working in those areas:

- [Variational Stokes](../docs/src/man/variational_stokes.md) distinguishes target
  and implemented operators, but its displayed fraction-weighted strains differ
  from the current 2D kernel and regression test requiring unscaled active strains.
  Its displayed finite-compressibility pressure residual also weights only the
  divergence, while the current pressure dispatch weights the full generic residual.
- The DYREL constructor docstring's bulk-viscosity description differs from the
  standard kernel, which stores `K dt`; inspect the infinity branch explicitly.

These are documentation discrepancies, not evidence that the numerical code is
correct. Resolve a relevant disagreement through the intended equations and
tests; document the decision before changing behavior. Do not silently implement
a displayed formula just to make prose and code agree.

## Verification map and change checklist

Existing checks are starting points, not proof of untested properties:
the hydrostatic cases in
[test_variational_free_surface.jl](../test/test_variational_free_surface.jl)
accept nonzero pressure offsets for some sub-cell surface heights. A passing
regression test must not be reported as exact hydrostatic pressure recovery.

| Change | Inspect first |
|---|---|
| Strain, invariants, material mixing | [rheology 2D](../test/test_rheology_kernels2D.jl), [rheology 3D](../test/test_rheology_kernels3D.jl) |
| Plastic gradients and cap behavior | [Utils](../test/test_Utils.jl), [cap shear band](../test/test_shearband2D_DPCap.jl), [DYREL cap](../test/test_shearband2D_DPCap_DYREL.jl) |
| Elastic memory or rotation | [elastic buildup](../test/test_stokes_elastic_buildup.jl), [rotation 2D](../test/test_stress_rotation2D.jl), [rotation 3D](../test/test_stress_rotation3D.jl) |
| Momentum/pressure accuracy | [SolCx](../test/test_stokes_solcx.jl), [SolKz](../test/test_stokes_solkz.jl), [SolVi 3D](../test/test_stokes_solvi3D.jl) |
| Masked operators, loads, stabilization | [2D operators](../test/test_variational_operators_2D.jl), [free surface](../test/test_variational_free_surface.jl), [DYREL kernels](../test/test_dyrel_kernels.jl) |
| Conduction and heating | [diffusion 2D](../test/test_diffusion2D.jl), [diffusion 3D](../test/test_diffusion3D.jl), [shear heating](../test/test_shearheating2D.jl), [thermal stresses](../test/test_thermalstresses.jl) |
| Interpolation/advection | [interpolation](../test/test_Interpolations.jl), [WENO](../test/test_WENO5.jl) |
| Distributed correctness | [halo consistency](../test/test_halo_consistency_MPI.jl), [lithostatic MPI](../test/test_lithostatic_pressure3D_MPI.jl), affected solver MPI tests |

For each mathematical change:

1. State the target equation, method/dimension, assumptions, units, and signs.
2. Trace all corresponding update, residual, constitutive, preconditioner, load,
   and boundary paths; justify each affected discrete coefficient.
3. Check applicable limiting cases: zero forcing, rigid motion, constant fields,
   viscous/incompressible limits, full/zero rock fraction, zero pressure span.
   Select only cases meaningful for the chosen constitutive law and boundaries.
   To distinguish 2D trace conventions, include nonzero divergence: for
   `v = (a x, a y, 0)`, the current deviatoric normals are
   `(a/3, a/3, -2a/3)`. An incompressible case cannot expose a changed trace factor.
4. Choose independent numerical evidence: an analytic/manufactured solution,
   operator identity, existing benchmark, or resolution study. Check convergence
   separately from accuracy; do not retune reference values to hide disagreement.
5. Follow [testing.md](testing.md) for test environments and real CPU/GPU/MPI
   coverage. Update relevant manual/reference content and `HANDOFF.md`; report
   checks actually run and unresolved assumptions. Instruction-only edits need
   source/link checks, not simulation runs.
