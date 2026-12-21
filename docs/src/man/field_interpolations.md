# Field interpolations

The stress update, the viscosity, shear heating and the stress history need quantities at staggered locations where they are not stored. This page lists where every field lives, which location owns which tensor component, and the fixed rules by which a quantity is carried from one location to another.

## Where fields live

![2D staggered grid of 3 × 3 cells: pressure, normal stress and strain rate and viscosity at the cell centers, shear stress, shear strain rate and vertex viscosity at the vertices, Vx on the x-faces and Vy on the y-faces, with one row of ghost velocities outside the domain](../assets/field_interpolations_layout2D.svg)

*2D layout for `nx = ny = 3`, with the array size of each location.*

| Location | 2D array size | 3D array size | Fields |
|---|---|---|---|
| cell centers | `(nx, ny)` | `(nx, ny, nz)` | `P`, `τ.xx`, `τ.yy` (`τ.zz`), the matching `ε`, `η`, `η_vep`, `ητ` |
| vertices (2D) | `(nx+1, ny+1)` | — | `τ.xy`, `ε.xy`, `ηv`; `τ.xx_v`, `τ.yy_v` hold the full vertex tensor |
| yz edges (along x) | — | `(nx, ny+1, nz+1)` | `τ.yz`, `ε.yz` |
| xz edges (along y) | — | `(nx+1, ny, nz+1)` | `τ.xz`, `ε.xz` |
| xy edges (along z) | — | `(nx+1, ny+1, nz)` | `τ.xy`, `ε.xy` |
| x-faces | `(nx+1, ny+2)` | `(nx+1, ny+2, nz+2)` | `Vx` (one ghost layer in the transverse directions) |
| y-faces | `(nx+2, ny+1)` | `(nx+2, ny+1, nz+2)` | `Vy` |
| z-faces | — | `(nx+2, ny+2, nz+1)` | `Vz` |

A location **owns** the tensor components that the velocity differences place there: centers own the normal components, vertices (2D) or edges (3D) the shear components. The shear components at the centers (`τ.xy_c`, and `τ.yz_c`, `τ.xz_c` in 3D) are derived quantities.

## Components away from their owner

The yield function, the plastic multiplier and stress-dependent viscosities need the full tensor at every center and every shear location. Each owner forms the visco-elastic trial stress of its own components, with its own viscosity:

$\begin{align}
T_{ij} = 2\eta_{ve}\left(\dot\varepsilon_{ij} + \frac{\tau^{o}_{ij}}{2\bar G\Delta t}\right), \qquad
\eta_{ve} = \frac{\eta}{1 + \eta/(\bar G\Delta t)}, \qquad \bar G = \sum_p r_p G_p
\end{align}$

A location takes every component it does not own as the **arithmetic mean of the trial stresses of its four nearest owners**, and the return mapping acts on that trial tensor, in the APT and DYREL solvers alike.

![Left: a cell center receives the shear trial stress as the mean of its four vertices. Right: a vertex receives the normal trial stresses as the mean of its four cells](../assets/field_interpolations_stencils2D.svg)

*2D stencils. Circles: vertices; squares: centers; the target is ringed.*

In 3D a center takes each shear component from the four edges of that family around it, and an edge takes the normal components from the four cells around it and each other shear component from the four nearest edges of that family:

![Left: a 3D cell with its twelve edges colored by family; the center takes the yz trial stress from the four yz edges. Right: a yz edge shared by four cells takes the normal trial stresses from those cells and the xz trial stress from the four nearest xz edges](../assets/field_interpolations_stencils3D.svg)

*3D stencils. The xy component of a yz edge comes from the four nearest xy edges in the same way.*

Strain rates are not interpolated and multiplied by the local viscosity. That product gives a stiff location next to weak owners a stress of about $2\eta_{ve}\,\overline{\dot\varepsilon}$ (about $2G\Delta t\,\overline{\dot\varepsilon}$ when $\eta \gg G\Delta t$) that no owner carries, and the location yields where the material does not. For a cell with $\eta = 10^{23}$ Pa s whose four vertices have $\eta_v = 5\cdot 10^{18}$ Pa s and $\dot\varepsilon_{xy} = 10^{-14}$ s⁻¹, with $G\Delta t = 10^{21}$ Pa s and no old stress, the interpolated strain rate gives 19.8 MPa at the center; the mean of the vertex trial stresses is 0.0995 MPa, what the vertices actually carry, 199 times less:

![Left: a stiff cell with weak vertices. Right: shear trial stress at the center on a log scale, 19.8 MPa from the interpolated strain rate times the center viscosity, 0.0995 MPa from the mean of the vertex trial stresses](../assets/field_interpolations_stiff_cell.svg)

## Interpolation table

Unless noted, a 2D vertex stencil is the four cells around the vertex, a 3D edge stencil the four cells around the edge, and indices that fall off the grid are clamped onto the nearest cell (`clamped_indices`), so a boundary stencil becomes the one-sided mean of the cells that exist. The DYREL kernels and the 3D trial-stress kernel wrap the stencil across periodic seams instead; the APT stress kernels clamp.

| Quantity | From → to | Mean | Helper |
|---|---|---|---|
| normal trial stress | centers → 2D vertices | arithmetic, 4 cells | `av_clamped`; `av_valid` (DYREL, variational) |
| normal trial stress | centers → 3D edges | arithmetic, 4 cells | `av_clamped_yz`/`_xz`/`_xy`; `av_valid_yz`/`_xz`/`_xy` |
| shear trial stress | vertices → centers (2D) | arithmetic, 4 vertices | `_gather` / 4 |
| shear trial stress | edges → centers (3D) | arithmetic, 4 edges | `_av_yz`, `_av_xz`, `_av_xy` |
| shear trial stress | edges → edges of another family (3D) | arithmetic, 4 nearest edges | `av_clamped_yz_y`, `av_clamped_yz_z`, `av_clamped_xz_x`, `av_clamped_xz_z`, `av_clamped_xy_x`, `av_clamped_xy_y` |
| viscosity at 2D vertices | — | evaluated at the vertex: `ηv` | `compute_viscosity!` (APT), the stress kernel (DYREL) |
| viscosity at 3D edges | centers → edges | harmonic, 4 cells | `harm_clamped_yz`/`_xz`/`_xy`, `harm_inv_clamped_*` |
| pseudo-time viscosity `ητ` | centers (+ 2D corners) → centers | maximum over the 3 × 3 (3 × 3 × 3) window; 2D APT with phase ratios also the four corner `ηv` | `compute_maxloc!` |
| `P`, fluid pressure, accumulated plastic strain `EII_pl` | centers → vertices/edges | arithmetic, 4 cells | `av_clamped*`; `av_valid*` |
| `P`, `T` for the vertex viscosity | centers → 2D vertices | arithmetic, 4 cells | `local_viscosity_args_vertex` |
| normal strain rate for the vertex viscosity (εII law) | centers → 2D vertices | arithmetic, valid cells | `vertex_normals` → `av_valid` |
| shear strain rate for the center viscosity and `η_vep` | vertices/edges → centers | arithmetic, 4 owners | `_gather` / 4, `_av_yz`… |
| old shear stress | vertices/edges → centers | arithmetic, 4 owners | [`shear2center!`](@ref JustRelax.JustRelax2D.shear2center!) |
| shear dissipation | vertices/edges → centers | arithmetic of the owners' dissipation | [`compute_shear_heating!`](@ref JustRelax.JustRelax2D.compute_shear_heating!) |

The 2D vertex has its own viscosity: `ηv` is evaluated at the vertex with the vertex phase ratios, from the vertex stress tensor (`τ.xx_v`, `τ.yy_v`, `τ.xy`) for stress-based laws or from the vertex shear strain rate and the mean of the center normal strain rates for strain-rate laws. In 3D there is no edge viscosity array, and an edge uses the harmonic mean of its four cells. The harmonic mean follows the weakest cell, so a weak layer one cell thick still shears along the edges that bound it; an arithmetic mean would let one stiff cell stiffen all twelve of its edges. The DYREL Gershgorin bound samples the same `η`, `ηv` and harmonic edge viscosities as the stress update.

Strain rates are averaged across locations in two places only: as an argument of a creep law (the invariant that selects a viscosity) and in the diagnostic `η_vep = τII/(2 ε̇II)`. Neither multiplies a neighbor's strain rate by a local viscosity to produce stress, so neither creates the stress of the previous section.

## Phase mixing at a point

Where several phases share a location, the viscosity is the harmonic mean over the phases and every other material parameter the arithmetic mean $\sum_p r_p x_p$ (`fn_ratio`), as described under [Multiple rheology phases](@ref). Each location forms one trial stress with these means; the plastic return then acts on that common trial once per phase, with the phase's own plastic law and bulk modulus, and the results are summed weighted by $r_p$.

## Free surface

With a `RockRatio` (variational solvers), masked points carry no stress. A masked shear owner has zero trial stress and still counts in the divisor 4; a masked center is left out of the normal mean, which divides by the number of valid cells (`av_valid`; zero if none is valid).

![A stair-stepped free surface over 5 × 3 cells with air cells shaded and masked centers and vertices hollow. Left: a center below the surface whose two upper vertices are masked receives the shear trial (T1 + T2 + 0 + 0)/4. Right: a vertex at the step receives the normal trials of its three rock cells divided by 3](../assets/field_interpolations_free_surface.svg)

A center just below a flat surface therefore receives half the shear trial stress of its two valid vertices. The rule is first order at stair-stepped surfaces.

## Stress history and particles

The old stress follows the same ownership: the cell-centered shear components of `τ_o` are the mean of the old stress at the owning vertices or edges ([`shear2center!`](@ref JustRelax.JustRelax2D.shear2center!)). [`stress2grid!`](@ref JustRelax.JustRelax2D.stress2grid!) sets them after interpolating the particle stress (zeroing masked owners first when given a `RockRatio`), and so does every Stokes solve after copying `τ` into `τ_o`, except the `solve!` methods that take a single `MaterialParams`, which copy the center shear stress they compute. In 3D, `stress2grid!` interpolates the particle shear stress to the centers and averages it onto the interior edges; boundary edges keep their own value.

With the center old stress built from the owners, the grid increment $\tau - \tau^o$ that `rotate_stress!` hands to the particles compares like with like and contains only the constitutive update.

## Shear heating

A cell's heating is the dissipation $\tau_{ij}(\dot\varepsilon_{ij} - \dot\varepsilon^{el}_{ij})$ with $\dot\varepsilon^{el}_{ij} = (\tau_{ij} - \tau^{o}_{ij})/(2\bar G\Delta t)$: normal components at the center, and each shear component as the mean over its four owners of the owner's own $2\tau_{xy}(\dot\varepsilon_{xy} - \dot\varepsilon^{el}_{xy})$, with the owner's $\bar G$. GeoParams.jl applies the shear-heating efficiency, and the result is clamped at zero, which only removes round-off and convergence residue. Each owner's term is non-negative; a product of means is not. With owner viscosities $(1, 1, 100, 100)$ and strain rates $(1, 1, -0.03, -0.03)$ (viscous, $\tau = 2\eta\dot\varepsilon$), the owner mean is $2.18$ and $2\,\overline{\tau}\,\overline{\dot\varepsilon} = -1.94$:

![Shear dissipation of the example: 2.18 for the mean over the owners, −1.94 for the product of means](../assets/field_interpolations_shear_heating.svg)

## Accuracy

On a uniform grid every four-point mean lies at the midpoint of its stencil and is second order. All means are unweighted, so where the grid spacing changes they are first order. On distributed runs the trial stress of the shear owners is exchanged between ranks after it is formed and before the stress kernel reads it.
