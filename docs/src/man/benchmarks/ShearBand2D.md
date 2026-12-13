# Shear-band localization

This two-dimensional visco-elasto-plastic model localizes deformation around
a circular inclusion with lower elastic shear modulus than the background.
It uses a Drucker-Prager material model, solves each time step with the
DYREL solver, and compares the simulated stress evolution with the
analytical response of a Maxwell material.

The setup is non-dimensional, with pure shear, no
gravity, and an elastic inclusion as the seed. It differs from the ASPECT shear-band
benchmarks after Kaus (2010) and Gerya (2019), which use dimensional parameters and a
weak viscous inclusion, so the results are not directly comparable.

The figure shows the final (20th) time step of a run with the resolution
set at the end of the script, 128 × 256 cells:

![Stress invariant, plastic strain and strain rate at the final time step, with conjugate shear bands crossing the domain from the inclusion, and the mean normal stress against time, slightly below the analytical Maxwell curve until the material yields and leveling off afterwards](../../assets/benchmark_shear_band.png)

Until the material first yields, between t = 5/6 and t = 1, the mean stress
lies 6–9 % below the analytical curve. The difference comes from the time step
Δt = η/(6G): the backward-Euler stress update gives
2ηε̇[1 − (1 + GΔt/η)⁻ⁿ] after n steps. Without the inclusion (`Gi = G0`) the
solver reproduces this discrete response to within 10⁻⁶; with the inclusion
the mean stress stays within 2 % of it. Once shear bands form, the stress
levels off below the Maxwell curve.

Run this miniapp from the repository root with

```sh
julia --project=miniapps --startup-file=no miniapps/DYREL2D/shear_band/ShearBand2D_DYREL.jl
```

The simulation writes one figure per time step to `ShearBands2D_DYREL/`.

## Imports and backends

The model uses the threaded CPU backend for both JustRelax and JustPIC.
`ParallelStencil` supplies the device-agnostic phase-initialization kernel,
`GeoParams` defines the material behavior, and CairoMakie writes the figures.

````julia
const isCUDA = false

@static if isCUDA
    using CUDA
end

using JustRelax, JustRelax.JustRelax2D
using Pkg; Pkg.activate("miniapps")

const backend = @static if isCUDA
    JustRelax.CUDABackend # Options: CPUBackend, CUDABackend, AMDGPUBackend
else
    JustRelax.CPUBackend # Options: CPUBackend, CUDABackend, AMDGPUBackend
end

using ParallelStencil, ParallelStencil.FiniteDifferences2D

@static if isCUDA
    @init_parallel_stencil(CUDA, Float64, 2)
else
    @init_parallel_stencil(Threads, Float64, 2)
end

using JustPIC
const backend_JP = @static if isCUDA
    CUDA.CUDABackend # Options: JustPIC.CPU, CUDA.CUDABackend, AMDGPU.ROCBackend
else
    JustPIC.CPU # Options: JustPIC.CPU, CUDA.CUDABackend, AMDGPU.ROCBackend
end
````

Load script dependencies

````julia
using GeoParams, CairoMakie


import JustPIC.GridGeometryUtils as GGU
````

## Helper functions

`solution` is the analytical normal-stress response of a Maxwell material
under a constant strain rate, used for comparison in the time-history panel.

````julia
solution(ε, t, G, η) = 2 * ε * η * (1 - exp(-G * t / η))
````

Initialize the phase ratios from a circular inclusion. The kernel fills
the phase-ratio fields at both cell centers and vertices.

````julia
function init_phases!(phase_ratios, xci, xvi, circle)
    ni = size(phase_ratios.center)

    @parallel_indices (i, j) function init_phases!(phases, xc, yc, circle)
        x, y = xc[i], yc[j]
        p = GGU.Point(x, y)
        if GGU.inside(p, circle)
            @index phases[1, i, j] = 0.0
            @index phases[2, i, j] = 1.0

        else
            @index phases[1, i, j] = 1.0
            @index phases[2, i, j] = 0.0

        end
        return nothing
    end

    @parallel (@idx ni) init_phases!(phase_ratios.center, xci..., circle)
    @parallel (@idx ni .+ 1) init_phases!(phase_ratios.vertex, xvi..., circle)
    return nothing
end
````

## Model setup and solution

````julia
function main(igg; nx = 64, ny = 64, figdir = "model_figs")
````

### Model domain

The unit-square domain is discretized with `nx × ny` cells. `Geometry`
provides the staggered center and vertex coordinates used below.

````julia
    ly = 1.0e0          # domain length in y
    lx = ly             # domain length in x
    ni = nx, ny         # number of cells
    li = lx, ly         # domain length in x- and y-
    di = @. li / ni     # grid step in x- and -y
    origin = 0.0, 0.0       # origin coordinates
    grid = Geometry(ni, li; origin = origin)
    (; xci, xvi) = grid           # nodes at the center and vertices of the cells
````

### Material properties

The background and inclusion use the same viscous and plastic laws, but
the inclusion has half the elastic shear modulus. The material model is a
linear viscosity, elasticity, and regularized Drucker-Prager plasticity.

````julia
    τ_y = 1.6            # yield stress at zero pressure, c·cos(ϕ)
    ϕ = 30             # friction angle
    C = τ_y            # Cohesion
    η0 = 1.0            # viscosity
    G0 = 1.0            # elastic shear modulus
    Gi = G0 / 2         # elastic shear modulus perturbation
    εbg = 1.0            # background strain-rate
    η_reg = 1.0e-2         # regularization viscosity
    dt = η0 / G0 / 6.0  # one sixth of the Maxwell time η0 / G0
    el_bg = ConstantElasticity(; G = G0, Kb = 5)
    el_inc = ConstantElasticity(; G = Gi, Kb = 5)
    visc = LinearViscous(; η = η0)
    pl = DruckerPrager_regularised(;
        C = C / cosd(ϕ),
        ϕ = ϕ,
        η_vp = η_reg,
        Ψ = 0
    )

    rheology = (
        # Background
        SetMaterialParams(;
            Phase = 1,
            Density = ConstantDensity(; ρ = 0.0),
            Gravity = ConstantGravity(; g = 0.0),
            CompositeRheology = CompositeRheology((visc, el_bg, pl)),
            Elasticity = el_bg,

        ),
        # Inclusion
        SetMaterialParams(;
            Phase = 2,
            Density = ConstantDensity(; ρ = 0.0),
            Gravity = ConstantGravity(; g = 0.0),
            CompositeRheology = CompositeRheology((visc, el_inc, pl)),
            Elasticity = el_inc,
        ),
    )
````

### Phase anomaly

`PhaseRatios` carries phase fractions on the staggered grid; the circle
occupies phase 2 and the background is phase 1.

````julia
    phase_ratios = PhaseRatios(backend_JP, length(rheology), ni)
    radius = 0.1
    origin = 0.5, 0.5
    circle = GGU.Circle(origin, radius)
    init_phases!(phase_ratios, xci, xvi, circle)
````

### Stokes state and boundary conditions

`StokesArrays` stores the velocity, pressure, stress, and strain-rate
fields.

````julia
    stokes = StokesArrays(backend, ni)
````

The phases have zero density, so buoyancy is zero in this benchmark.

````julia
    ρg = @zeros(ni...), @zeros(ni...)
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt = dt)
````

Initialize the viscosity from the phase ratios and material parameters.

````julia
    compute_viscosity!(
        stokes, phase_ratios, args, rheology, (-Inf, Inf)
    )
````

The boundary velocities impose extension in `x` and compression in `y`;
all boundaries are free slip and the interior velocity starts at zero.
Halo updates make the fields consistent when the model is distributed
across MPI ranks.

````julia
    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = true, right = true, top = true, bot = true),
        no_slip = (left = false, right = false, top = false, bot = false),
    )
    stokes.V.Vx .= PTArray(backend)([ x * εbg for x in xvi[1], _ in 1:(ny + 2)])
    stokes.V.Vy .= PTArray(backend)([-y * εbg for _ in 1:(nx + 2), y in xvi[2]])
    @views stokes.V.Vx[2:(end - 1), 2:(end - 1)] .= 0.0e0
    @views stokes.V.Vy[2:(end - 1), 2:(end - 1)] .= 0.0e0
    flow_bcs!(stokes, flow_bcs) # apply boundary conditions
    update_halo!(@velocity(stokes)...)
````

`DYREL` allocates the dynamic-relaxation state and estimates its
damping and penalty parameters from the rheology and grid spacing;
`ϵ` is the convergence tolerance on the dimensionless residuals.

````julia
    dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, dt; ϵ = 1.0e-6)
````

### Time integration and visualization

Each time step solves Stokes with `solve_DYREL!`: outer Powell-Hestenes
pressure passes (Anderson-accelerated with depth `anderson_PH = 3`)
around inner dynamic-relaxation velocity solves, each of which ends once
the momentum error drops by `rel_drop`. `linear_viscosity = true` keeps
the viscosity field fixed during the solve; the plastic correction enters
through the stress update. The step then records the domain-mean
normal stress `τxx` with the analytical Maxwell response. The four-panel figure shows
stress, plastic strain, strain rate, and the stress history, and is
written to `figdir`.

````julia
    take(figdir)

    t, it = 0.0, 0
    τxx = [0.0e0]
    sol = [0.0e0]
    ttot = [0.0e0]

    for _ in 1:20

        iters = solve_DYREL!(
            stokes,
            ρg,
            dyrel,
            flow_bcs,
            phase_ratios,
            rheology,
            args,
            grid,
            dt,
            igg;
            kwargs = (;
                anderson_PH = 3,
                verbose_PH = true,
                verbose_DR = false,
                iterMax = 50.0e3,
                nout = 10,
                rel_drop = 1.0e-2,
                λ_relaxation_PH = 1,
                λ_relaxation_DR = 1,
                viscosity_relaxation = 1,
                linear_viscosity = true,
                viscosity_cutoff = (-Inf, Inf),
            )
        )
        tensor_invariant!(stokes.τ)
        tensor_invariant!(stokes.ε)
        tensor_invariant!(stokes.ε_pl)

        it += 1
        t += dt

        push!(τxx, sum(stokes.τ.xx) / length(stokes.τ.xx))
        push!(sol, solution(εbg, t, G0, η0))
        push!(ttot, t)

        println("it = $it; t = $t; mean τxx = $(τxx[end]); Maxwell = $(sol[end])")
````

::: details Visualization

````julia
        th = 0:(pi / 50):(3 * pi)
        xunit = @. radius * cos(th) + 0.5
        yunit = @. radius * sin(th) + 0.5
        fig = Figure(size = (1200, 1200), title = "t = $t")
        ax1 = Axis(fig[1, 1], aspect = 1, title = L"\tau_{II}", titlesize = 35)
        ax2 = Axis(fig[2, 1], aspect = 1, title = L"E_{II}", titlesize = 35)
        ax3 = Axis(fig[1, 2], aspect = 1, title = L"\log_{10}(\varepsilon_{II})", titlesize = 35)
        ax4 = Axis(fig[2, 2], xlabel = "t", ylabel = L"\overline{\tau_{xx}}")
        heatmap!(ax1, xci..., Array(stokes.τ.II), colormap = :batlow)
        heatmap!(ax2, xci..., Array(stokes.EII_pl), colormap = :batlow)
        heatmap!(ax3, xci..., Array(log10.(stokes.ε.II)), colormap = :batlow)
        lines!(ax2, xunit, yunit, color = :black, linewidth = 5)
        lines!(ax4, ttot, τxx, color = :black, label = "DYREL")
        lines!(ax4, ttot, sol, color = :red, label = "Maxwell")
        axislegend(ax4, position = :rb)
        hidexdecorations!(ax1)
        hidexdecorations!(ax3)
        save(joinpath(figdir, "$(it).png"), fig)
````

:::

````julia
    end

    return nothing
end

nx = 128
ny = 128 * 2
figdir = "ShearBands2D_DYREL"
igg = if !(JustRelax.MPI.Initialized())
    IGG(init_global_grid(nx, ny, 1; init_MPI = true)...)
else
    igg
end
@time main(igg; figdir = figdir, nx = nx, ny = ny);
````

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

