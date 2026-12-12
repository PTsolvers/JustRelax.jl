```@raw html
---
# https://vitepress.dev/reference/default-theme-home-page
layout: home

hero:
  name: JustRelax.jl
  text: Solving multi-physical geodynamic problems
  tagline: A collection of iterative accelerated pseudo-transient solvers using MPI for distributed computing on GPUs and CPUs.
  actions:
    - theme: brand
      text: Getting Started
      link: /man/diffusion2D_periodic
    - theme: alt
      text: API Reference 📚
      link: /man/listfunctions
    - theme: alt
      text: View on GitHub
      link: https://github.com/PTsolvers/JustRelax.jl
    - theme: alt
      text: Cite
      link: /man/citing
  image:
    src: /logo.png
    alt: JustRelax.jl

features:
  - icon: 🚀
    title: Backend Agnostic
    details: Effortlessly execute your code on GPUs and CPUs with ParallelStencils.jl.
    link: /man/backend

  - icon: 🛠️
    title: Governing equations
    details: Governing equations of the solvers using the accelerated pseudo-transient method.
    link: /man/equations_basic

  - icon: ⚡
    title: Examples
    details: An overview of available examples from shear bands to 2D subduction.
    link: /man/subduction2D/setup

  - icon: 🧩
    title: Extensibility/Community
    details: Provides a natural repository for contributions of new solvers for use by the larger community.
    link: /man/contributing
---
```

## What is JustRelax.jl?

[JustRelax.jl](https://github.com/PTsolvers/JustRelax.jl) is **a collection of accelerated iterative pseudo-transient solvers** using MPI for distributed memory parallelisation  and running on GPUs or CPUs.

The package relies on other packages as building blocks and parallelisation tools:

* [ParallelStencil.jl](https://github.com/omlins/ParallelStencil.jl) - device agnostic parallel kernels
* [ImplicitGlobalGrid.jl](https://github.com/omlins/ImplicitGlobalGrid.jl) - (GPU-aware) distributed parallelisation (MPI)
* [GeoParams.jl](https://github.com/JuliaGeodynamics/GeoParams.jl) - Material physics
* [JustPIC.jl](https://github.com/JuliaGeodynamics/JustPIC.jl) - Particle-in-cell advection

Current publications, outreach and news can be found on the [GPU4GEO website](https://GPU4GEO.org).

## Examples

```@raw html
<div class="jr-gallery">
  <a href="man/subduction2D/subduction2D"><img src="./assets/Subduction2D_990.png" alt="Temperature, phase, strain rate and viscosity fields of the 2D subduction model"><span>Subduction 2D</span></a>
  <a href="man/plume3D/plume3D"><img src="./assets/Plume3D.png" alt="Rising mantle plume in the 3D plume model"><span>Plume 3D</span></a>
  <a href="man/benchmarks/ShearBand2D"><img src="./assets/ShearBand2D_thumbnail.png" alt="Conjugate shear bands in the second invariant of the strain rate, 2D visco-elasto-plastic shear-band model"><span>Shear bands</span></a>
  <a href="man/benchmarks/Blankenbach"><img src="./assets/Blankenbach_resolution_study.png" alt="Resolution study of the Blankenbach thermal convection benchmark"><span>Blankenbach benchmark</span></a>
</div>
<style>
.jr-gallery { display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap: 16px; margin: 16px 0; }
.jr-gallery a { display: block; border: 1px solid var(--vp-c-divider); border-radius: 8px; overflow: hidden; text-decoration: none; }
.jr-gallery a:hover { border-color: var(--vp-c-brand); }
.jr-gallery img { width: 100%; height: 160px; object-fit: cover; display: block; }
.jr-gallery span { display: block; padding: 8px 12px; color: var(--vp-c-text-1); font-weight: 500; }
</style>
```

## Which solver?

| Solver | Entry point | Use it for |
|---|---|---|
| Stokes | `solve!` | Visco-elasto-plastic Stokes flow with the accelerated pseudo-transient method and constant damping coefficients ([equations](man/equations_APT.md), [API](man/api/stokes.md)). |
| Variational Stokes | `solve_VariationalStokes!` | Free surfaces tracked by a marker chain, with partly filled cells weighted by their rock ratio ([Variational Stokes](man/variational_stokes.md)). |
| DYREL | `solve_DYREL!`, `solve_VariationalDYREL!` | Stokes flow with self-tuning damping coefficients; experimental ([DYREL](man/DYREL.md)). |
| Thermal diffusion | `heatdiffusion_PT!` | Heat diffusion with radiogenic, shear and adiabatic heating sources ([equations](man/equations_basic.md), [API](man/api/thermal.md)). |

## How to Install JustRelax.jl?

To install JustRelax.jl, one can simply add it using the Julia package manager by running the following command in the Julia REPL:

```julia
julia> using Pkg

julia> Pkg.add("JustRelax")
```

After the package is installed, one can load the package by using:

```julia
julia> using JustRelax
```

If you want to use the latest unreleased version of JustRelax.jl, you can run the following command:

```julia
julia> using Pkg

julia> Pkg.add(url="https://github.com/PTsolvers/JustRelax.jl")
```

## Example miniapps

Example and benchmark miniapps solving a variety of geodynamic-related problems can be readily run from the [miniapps](https://github.com/PTsolvers/JustRelax.jl/tree/main/miniapps) folder. To get started, instantiate the miniapps environment and run your favourite one:

```shell
cd miniapps

julia --project=.
```

```julia
julia> import Pkg

julia> Pkg.instantiate()
```

## Funding

The development of this package is supported by the [GPU4GEO](https://pasc-ch.org/projects/2021-2024/gpu4geo/index.html) and [∂GPU4GEO](https://pasc-ch.org/projects/2025-2028/gpu4geo-differentiable-multi-physics-solvers-for-extreme-scale-geophysics-simulations-on-gpus/index.html) PASC projects. More information about the GPU4GEO project can be found on the [GPU4GEO website](https://GPU4GEO.org/).
