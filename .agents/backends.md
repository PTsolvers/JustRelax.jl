# Backends and kernels

Read before editing modules, kernels, allocation, or device access. Sources:
[`src/JustRelax_CPU.jl`](../src/JustRelax_CPU.jl),
[`src/module_imports.jl`](../src/module_imports.jl),
[`src/ext/forwarding.jl`](../src/ext/forwarding.jl), [`ext/`](../ext/), and
[`src/MiniKernels.jl`](../src/MiniKernels.jl).

Shared numerical code and new or modified numerical tests must remain compatible
with CPU, CUDA, and AMDGPU for the supported dimension and solver. Existing
miniapps vary in backend selection; inspect their headers before running them. GPU compatibility is mandatory, including setup, diagnostics, assertions, and output; a passing CPU run alone is insufficient. Host-only plotting, I/O, and reference calculations must receive explicit host copies, never scalar-index device arrays.
Prioritize CUDA when designing and validating GPU paths while preserving AMDGPU
compatibility. Missing local GPU hardware does not relax the compatibility rule;
report unavailable checks rather than claiming accelerator correctness.

Solver code is written once and compiled for CPU, CUDA and AMDGPU, in 2D and 3D.

## Module structure

- `src/JustRelax.jl` — root module: types, backend traits (`BackendTrait`, `CPUBackendTrait`, …), backend tags (`CPUBackend`, `CUDABackend`, `AMDGPUBackend`), `PTArray`.
- `src/JustRelax_CPU.jl` — the CPU `JustRelax2D` / `JustRelax3D` modules; each `__init__` calls `@init_parallel_stencil(Threads, Float64, N)`.
- `ext/JustRelaxCUDAExt.jl`, `ext/JustRelaxAMDGPUExt.jl` (weakdeps in `Project.toml`) — map `PTArray(::Type{CUDABackend}) = CuArray`, define the traits, and define a second `JustRelax2D`/`JustRelax3D` per vendor. Each of these initializes ParallelStencil for the device, `include`s the shared sources, and last `src/ext/forwarding.jl`, which extends the public functions of the CPU module (`JR`) with methods for its backend that call the module's own methods.
- `ext/JustRelaxMakieExt.jl` — plotting.

## Six module headers

The shared sources are included by six modules: CPU 2D/3D (`src/JustRelax_CPU.jl`) and CUDA/AMDGPU 2D/3D (`ext/JustRelax{CUDA,AMDGPU}Ext.jl`).

- **All six include `src/module_imports.jl`**, which holds their common `using`/`import` lines. A name defined in the root module (or imported from JustPIC) and used in shared code must be imported there, or in **each module that includes that shared code**. Module-specific lines (the vendor package, the FiniteDifferences submodule, `export @index`) stay in each module. A missing name is an `UndefVarError` at run time on that backend only: CPU tests cannot see it, and it costs a full GPU CI round trip. `rg -n <name> src/module_imports.jl src/JustRelax_CPU.jl ext/` locates the import sites.
- Each module defines `ModuleBackend` and `ModuleTrait`, its backend tag and trait (`CPUBackend`/`CPUBackendTrait` on the CPU). Backend-dispatched methods in shared code take `::ModuleTrait` or `::Type{ModuleBackend}`, never the CPU types, so every module gets its own branch. A GPU module calls them through `src/ext/forwarding.jl`: add the function to the matching loop there, or, if a vararg method would be ambiguous with a generic method of the CPU module, an explicit method.
- A new source file must be `include`d by every module that needs it. What a module provides is what its `include` lines say — check them instead of assuming symmetry. For example `DYREL/variational3D.jl` is included by the 3D modules only.
- Never include a 2D kernel file from a 3D module or the reverse.

## ParallelStencil initialization

`@init_parallel_stencil` runs **once per module per Julia session**. Use a fresh
process for scripts/tests that change backend or dimension in the same calling
module; do not re-initialize a loaded module. The package itself defines separate
2D and 3D modules. A script or test defining its own `@parallel` kernels initializes
its calling module with the matching backend and dimension before parsing kernels.

## Selecting and dispatching on a backend

- Tests and newer scripts select through `ENV["JULIA_JUSTRELAX_BACKEND"]`
  (`CPU`/`CUDA`/`AMDGPU`) and pass a tag (`JustRelax.CPUBackend`, …) to constructors:
  `StokesArrays(backend, ni)`. Some legacy miniapps use constants or flags; inspect
  their headers rather than assuming an environment variable controls them.
- JustPIC has its own backend types (`JustPIC.CPU`, `CUDA.CUDABackend`, `AMDGPU.ROCBackend`). They are not JustRelax's tags — do not mix them (see the comment in `ext/JustRelaxCUDAExt.jl`); a GPU module names the JustPIC one `ParticleBackend`.
- Use multiple dispatch for type-dependent selection; avoid `isa` branches where
  methods suffice. Dispatch on the device through traits (`backend(x)`), never
  `isa CuArray`. In backend-generic code allocate through the backend
  (`PTArray(backend)`, `@zeros`), never a plain `Array`.
- Internal kernel launchers without backend-trait dispatch must be called from the selected extension module (`Base.get_extension(JustRelax, :JustRelaxCUDAExt).JustRelax2D`, or the matching AMDGPU/3D module), not the CPU module. Public entry points with GPU dispatch should keep using that dispatch.
- For host access to a GPU-backed `CellArray`, use `CellArrays.CPUCellArray(A)`, which copies its backing storage. `Array(A)` can scalar-index the device and is not a safe substitute.
- For scripts, load CUDA/AMDGPU before JustRelax, matching the test headers.
  Julia activates extensions once parent and required weak dependencies are loaded;
  that order is a script convention, not an extension requirement.
- Halo exchange and MPI go through ImplicitGlobalGrid. CUDA-aware MPI is enabled in CI with `IGG_CUDAAWARE_MPI=1`.

## What can be verified where

- CPU (Threads) is the baseline, given a working Julia environment. Check accelerators at run time (`CUDA.functional()`, `AMDGPU.functional()`); never infer from the OS.
- CI covers the rest: Buildkite CUDA (Julia 1.10 and 1) and AMDGPU jobs (`.buildkite/run_tests.yml`), and the CSCS GH200 CUDA + MPI pipeline (`ci/cscs-gh200.yml`).
- When no GPU is available, still write GPU-safe code ([kernel constraints](#kernel-constraints)) and say plainly that GPU correctness was not verified locally.

## Kernel constraints

- Pure stencil updates: `@parallel function f!(A, B, …)` with the FiniteDifferences macros (`@all`, `@inn`, `@av`, `@d_xa`, …).
- Explicit indexing (per-cell branching, CellArray access, staggered offsets): `@parallel_indices (I...) function f!(…)`. `I...` keeps the kernel dimension-agnostic; use `i, j` / `i, j, k` only when the kernel is inherently 2D/3D. End with `return nothing`.
- Launch with `@parallel (@idx ni) f!(…)`, where `@idx` builds the ranges from the cell counts. Never hard-code `1:nx`. Launch over the extent of the array being written: `thermal.T` carries a ghost ring, so its interior is `@idx size(T) .- 2`.
- Reuse `src/MiniKernels.jl` (`center`, `left`, `right`, `next`, `back`, `front`, averaging helpers) instead of writing new index arithmetic.
- Match the neighbouring kernels: `@muladd` (MuladdMacro), `@inbounds` on indexing in kernel bodies, inline small helpers where needed for device compilation; follow neighbouring code.

## GPU compatibility

- Type-stable and allocation-free. Use `StaticArrays` for small local vectors and tensors.
- No dynamic dispatch, `try/catch`, printing, `error`/`throw`/`@assert` inside a kernel. Validate arguments in the launching function.
- Rheology arrives as GeoParams `NTuple{N, MaterialParams}` and phase ratios as CellArrays. Calls such as `compute_viscosity` and `compute_ρg` must be type-stable and inlined. Read cell arrays with `@index`.
- `@index` is CellArraysIndexing's macro (re-exported by `JustRelax2D`/`JustRelax3D`). KernelAbstractions has an unrelated macro of the same name — do not `using KernelAbstractions` in a file that indexes cell arrays.
- No scalar indexing of device arrays outside kernels, and no bare `for` over cells in solver code: use a kernel or a broadcast. To fill a device array from host data, build it on the host and assign whole: `A .= PTArray(backend)(host)`.
- Do not hard-code `Float64` in kernels; the element type comes from the arrays.
- Fused kernels are register-heavy and have a launch-size limit on GPU (`ERROR_LAUNCH_OUT_OF_RESOURCES`). Keep block sizes within the compiled kernel limit; automatic launch heuristics can round above 256 threads on small or irregular grids. Fix the launcher, not the test resolution (see [testing](testing.md)).


## Grid layout

Read [grid.md](grid.md) for staggered sizes, ghost nodes, and spacing accessors.
Use the extent of the field being written and preserve dimension-specific includes.

## Julia execution

A Julia REPL tool may help inspect types or small expressions when available and
its project/backend state is known. Otherwise use a fresh process with
`julia --project=. --startup-file=no`. Run test files, MPI tests, and miniapps in
fresh processes; do not include multiple scripts that reinitialize ParallelStencil
in the same module. Tool availability and preloaded packages are not guaranteed.
