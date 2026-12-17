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
A Stokes solve that stops at its iteration limit without converging is recorded as unconverged,
also when [`allow_unconverged = false`](@ref "Unconverged solves") makes it throw an error.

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

The report of three 2D DYREL solves of a visco-plastic pure-shear test (64 × 64 cells, CPU, four
threads), recorded with a section timer after a warm-up call:

```
SolverTimer: 1 MPI ranks, CPU backend, mode :solve  ①
Time to solution: 3.3807e-01 s (min 3.2246e-01, max 3.5216e-01) over 3 converged calls; max/min over ranks 1.000, rank average 3.3807e-01 s, 1780.0 iterations per call  ②
Unconverged calls: 0  ③
Section                                              Calls  Max time [s]  Max/min   Share    Max alloc  ④
solve_DYREL!                                             3    1.0142e+00    1.000  100.0%      53.5MiB
  material update                                        3    1.0273e-04    1.000    0.0%      16.6KiB
  pseudo-time-step update                                3    2.1991e-04    1.000    0.0%      30.6KiB
  PH iteration                                          66    1.0132e+00    1.000   99.9%      52.9MiB  ⑤
    material update                                     66    1.7020e-06    1.000    0.0%        0.00B
    strain rate and pressure residual                   66    7.4518e-04    1.000    0.1%       126KiB
    stress                                              66    1.3646e-02    1.000    1.3%       140KiB
    halo exchange                                       66    7.7740e-06    1.000    0.0%        0.00B
    boundary conditions                                 66    1.9150e-06    1.000    0.0%        0.00B
    PH residual                                         66    1.2777e-03    1.000    0.1%       109KiB
    convergence check                                   66    6.5837e-03    1.000    0.6%      12.3MiB
    DR iteration                                      5340    9.8921e-01    1.000   97.5%      40.0MiB
      strain rate and pressure residual               5340    5.4859e-02    1.000    5.4%      9.94MiB
      stress                                          5340    6.9411e-01    1.000   68.4%      11.1MiB
      halo exchange                                  10680    5.9204e-04    1.000    0.1%        0.00B  ⑥
      boundary conditions                            10680    1.9986e-02    1.000    2.0%      7.90MiB
      pseudo-time-step update                         5607    1.0058e-01    1.000    9.9%      1.87MiB
      momentum residual and velocity update           5340    1.0859e-01    1.000   10.7%      9.13MiB
      convergence check                                267    4.9754e-03    1.000    0.5%       123KiB  ⑦
    pressure update                                     63    7.8471e-04    1.000    0.1%       120KiB
Max/min: slowest over fastest rank in a section; about 1 means balanced. A fast rank's wait appears in the next section that synchronizes the ranks, such as a halo exchange or convergence check.  ⑧
```

1. Number of MPI ranks, backend, and synchronization mode.
2. Time to solution, averaged over converged calls, each call taken as its maximum over ranks;
   then the smallest and largest call, the mean max/min ratio over ranks, the mean rank-averaged
   time, and the mean iteration count.
3. Calls that stopped without reaching their tolerance. They never enter the statistics of ②.
4. Section table: calls, maximum time over ranks, max/min ratio over ranks, share of the total
   time, and the host memory allocated inside the section over all its calls (children included,
   maximum over ranks). Device allocations on CUDA and AMDGPU do not appear in this column.
5. Calls count every entry over all solves: 66 PH iterations in three solves, and below them
   5340 DR iterations, the 1780 per call of ②.
6. A section entered twice per iteration, such as the stress and velocity halo exchanges, is one
   row with twice the calls.
7. Convergence is checked every `nout` iterations (here 20), hence 267 checks for 5340 iterations.
8. The ratio is about 1 when the ranks are balanced. A rank that finishes a section early waits in
   the next section that synchronizes the ranks, so a high ratio in a compute section usually
   comes with a high ratio in the halo exchange that follows it.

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
