# Selecting the backend

[JustRelax.jl](https://github.com/PTsolvers/JustRelax.jl) supports three backends: the default CPU backend, and two GPU backends for Nvidia and AMD GPUs. The default CPU backend is selected upon loading JustRelax:

```julia
using JustRelax
```

The GPU backends are implemented as extensions, and can be selected upon loading the appropriate GPU package before loading JustRelax. If running on Nvidia or AMD GPUs, use the [CUDA.jl](https://github.com/JuliaGPU/CUDA.jl) or the [AMDGPU.jl](https://github.com/JuliaGPU/AMDGPU.jl) package, respectively:

:::code-group

```julia [Nvidia GPUs]
using CUDA, JustRelax
```

```julia [AMD GPUs]
using AMDGPU, JustRelax
```

:::

Two and three dimensional solvers are implemented in different submodules, which also need to be loaded:

:::code-group

```julia [2D module]
using JustRelax.JustRelax2D
```

```julia [3D module]
using JustRelax.JustRelax3D
```

:::

Each submodule initializes its own ParallelStencil environment. A script that defines its own
`@parallel` kernels calls `@init_parallel_stencil` with the matching backend and dimension, as in the
miniapps.

![Decision table: for CPU, Nvidia and AMD GPUs, the packages to load, the JustRelax and JustPIC backend tags, and for 2D and 3D the JustRelax submodule and the @init_parallel_stencil call with Threads, CUDA or AMDGPU and dimension 2 or 3](../assets/backend_selection.svg)

*Packages, backend tags, submodule and ParallelStencil initialization for each backend and dimension.*

## Particle backend

Particle advection is delegated to [JustPIC.jl](https://github.com/JuliaGeodynamics/JustPIC.jl), which dispatches on [KernelAbstractions.jl](https://github.com/JuliaGPU/KernelAbstractions.jl) backends. JustPIC binds no vendor tag of its own: `JustPIC.CPU` is KernelAbstractions' `CPU`, and the GPU tags come from CUDA.jl and AMDGPU.jl. Scripts therefore keep the JustRelax and the JustPIC backend in two separate constants:

:::code-group

```julia [CPU]
using JustRelax, JustPIC
const backend_JR = CPUBackend
const backend_JP = JustPIC.CPU
```

```julia [Nvidia GPUs]
using CUDA, JustRelax, JustPIC
const backend_JR = JustRelax.CUDABackend
const backend_JP = CUDA.CUDABackend
```

```julia [AMD GPUs]
using AMDGPU, JustRelax, JustPIC
const backend_JR = AMDGPUBackend
const backend_JP = AMDGPU.ROCBackend
```

:::

`backend_JR` goes to the JustRelax allocators (`StokesArrays`, `ThermalArrays`, ...), `backend_JP` to the JustPIC ones (`init_particles`, `PhaseRatios`, ...). The two are always distinct types. On Nvidia GPUs they also share a name: JustRelax and CUDA.jl both export a `CUDABackend`, and `using` both makes the bare name ambiguous, so write the JustRelax tag as `JustRelax.CUDABackend` and the JustPIC one as `CUDA.CUDABackend`.

## Indexing cell arrays

Particle fields and phase ratios are stored as cell arrays, whose entries are read and written with `@index`:

```julia
phase = @index pPhases[ip, i, j]
@index pPhases[ip, i, j] = 2.0
```

`JustRelax2D` and `JustRelax3D` re-export this macro from [CellArraysIndexing.jl](https://github.com/albert-de-montserrat/CellArraysIndexing.jl). KernelAbstractions exports an unrelated macro of the same name, so a script that loads it directly (`using KernelAbstractions`) has to qualify the one it means, e.g. `JustRelax2D.@index`.
