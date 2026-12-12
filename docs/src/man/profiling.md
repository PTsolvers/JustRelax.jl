# Profiling solves

The production solvers accept an optional `timer` keyword that records the time to solution of
each call and, optionally, the time spent in each part of the solve. The time to solution is the
wall time of one solver call (one time step) that converges to its tolerance. With the default
`timer = nothing`, the solvers run exactly as without the keyword.

Timing is supported by `solve_DYREL!`, `solve_VariationalDYREL!`, the `solve!` methods that take
phase ratios (see the [Stokes API](api/stokes.md)), and the `heatdiffusion_PT!` method that takes
`rheology` and `args`. Every other method of these entry points throws an `ArgumentError` when given a timer.

## Creating a timer

[`SolverTimer`](@ref) records the time to solution without any extra package:

```julia
timer = SolverTimer()
```

To also record a section breakdown, wrap a `TimerOutput` from TimerOutputs.jl, which loads the
package extension:

```julia
using TimerOutputs
timer = SolverTimer(TimerOutput())
```

Pass the same timer to the solver in every time step and print the report at the end:

```julia
solve_DYREL!(stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, dt, igg; kwargs...)  # warm-up
for it in 1:nt
    solve_DYREL!(stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, dt, igg; kwargs..., timer)
    # advection, output, ...
end
print_log(timer)
```

`solve!` and `heatdiffusion_PT!` take their options bundled, as in
`kwargs = (; iterMax, nout, timer)`.

The first call of a session includes compilation. Run one solve before creating the timer, as
above, or discard the first record. `timer.calls` holds one record per call, in call order: the
wall time on this rank, its maximum, minimum and sum over ranks, whether the call converged, and
its iteration count. [`time_to_solution`](@ref) returns the statistics that the report prints.

## Synchronization modes

On a GPU, kernels run asynchronously, so a host timer measures launches unless it waits for the
device. The `mode` keyword of `SolverTimer` chooses where the timer waits:

- `mode = :solve` (default) waits only at entry to and exit from the solver call. The time to
  solution then equals that of a run without a timer. Inner sections measure host time. A
  kernel launched with `@parallel` waits for the device, so its section includes its execution;
  the time of a kernel launched with `@parallel_async` (most of the DYREL loop) or of a
  broadcast falls into the next section that waits. The report says so on a GPU.
- `mode = :sections` waits at the start and end of every section. Each section then includes
  the execution of its kernels, and the synchronization inflates the total.

On the CPU backend both modes give the same times.

## Reading the report

The report of three 2D DYREL solves (64 × 64 cells, CPU, four threads) after a warm-up call:

```
SolverTimer: 1 MPI ranks, CPU backend, mode :solve
Time to solution: 1.6856e-02 s (min 7.5027e-03, max 3.5324e-02) over 3 converged calls; max/min over ranks 1.000, rank average 1.6856e-02 s, 116.7 iterations per call
Unconverged calls: 0
Section                                              Calls  Max time [s]  Max/min   Share    Max alloc
solve_DYREL!                                             3    5.0561e-02    1.000  100.0%      35.9MiB
  material update                                        3    1.6762e-04    1.000    0.3%      24.6KiB
  pseudo-time-step update                                3    2.3100e-04    1.000    0.5%       134KiB
  PH iteration                                           6    4.9643e-02    1.000   98.2%      35.1MiB
    ...
    DR iteration                                       350    4.8138e-02    1.000   95.2%      32.5MiB
      strain rate and pressure residual                350    4.3770e-03    1.000    8.7%       815KiB
      stress                                           350    2.8429e-02    1.000   56.2%      1.39MiB
      ...
Max/min: slowest over fastest rank in a section; about 1 means balanced. A fast rank's wait appears in the next section that synchronizes the ranks, such as a halo exchange or convergence check.
```

The time-to-solution line averages, over converged calls, the time of each call taken as its
maximum over ranks; it also gives the smallest and largest call, the mean max/min ratio over
ranks, the mean of the rank-averaged time, and the mean iteration count. Calls that stop
without reaching their tolerance are counted and listed on the next line and never enter these
statistics. In the section table, each row gives the call count, the maximum time over ranks,
the max/min ratio over ranks (the slowest over the fastest rank's time in that section, about 1
when the ranks are balanced), the share of the total time, and the host memory allocated
inside the section over all its calls (children included, maximum over ranks). Device
allocations on CUDA and AMDGPU do not appear in this column. A section that appears twice in
one iteration, such as the stress and velocity halo exchanges, is one row with twice the calls.
A rank that finishes a section early waits for the others in the next section that synchronizes
the ranks, such as a halo exchange or a convergence check, so a high ratio in a compute section
usually comes with a high ratio in the halo exchange that follows it. The report ends with a
one-line legend for this column.
[`reduce_ranks`](@ref) returns the same rows as a vector of named tuples, which any Tables.jl
sink accepts on rank 0; on every other rank it returns `nothing`:

```julia
rows = reduce_ranks(timer)   # on every rank
rows === nothing || CSV.write("timing.csv", rows)
```

## MPI

Each solver call starts with a barrier over all ranks and ends with one `Allgather` of the
rank times, so every rank holds the same record. `print_log` writes on rank 0 only, and with a
section timer it must be called on every rank, because it gathers the section trees to rank 0.
It throws if the ranks recorded different sections, naming the paths missing on some ranks.

## Failed solves

A solve that throws an exception leaves the timer with an open section, and the next solver call
it is passed to throws an error before doing any work. A driver that catches solver errors and
continues should pass a new `SolverTimer` to the next solve.

## Section names

The section names are fixed and do not depend on how the kernels are split.

`solve_DYREL!` and `solve_VariationalDYREL!` record:

```
solve_DYREL!                        (solve_VariationalDYREL!)
├── material update
├── pseudo-time-step update
└── PH iteration
    ├── material update
    ├── strain rate and pressure residual
    ├── stress
    ├── halo exchange                   (not in 2D solve_VariationalDYREL! with linear_viscosity = true)
    ├── boundary conditions             (solve_DYREL! only)
    ├── pseudo-time-step update         (solve_VariationalDYREL! only)
    ├── PH residual
    ├── convergence check
    ├── DR iteration
    │   ├── strain rate and pressure residual
    │   ├── stress
    │   ├── halo exchange
    │   ├── boundary conditions
    │   ├── pseudo-time-step update
    │   ├── momentum residual and velocity update
    │   └── convergence check
    └── pressure update
```

With `update_material = false`, `solve_DYREL!` records no material update section.

The `solve!` methods with phase ratios record:

```
solve!
├── material update
└── PT iteration
    ├── pseudo-time-step update
    ├── pressure update
    ├── material update
    ├── strain rate
    ├── stress
    ├── halo exchange
    ├── boundary conditions             (2D only)
    ├── velocity update
    └── convergence check
```

The velocity update includes the velocity boundary conditions and halo exchange, which overlap
with the computation.

`heatdiffusion_PT!` records:

```
heatdiffusion_PT!
├── adiabatic heating
└── PT iteration
    ├── pseudo-time-step update
    ├── heat flux
    ├── temperature update
    ├── boundary conditions
    ├── halo exchange
    └── convergence check
```
