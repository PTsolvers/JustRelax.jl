const SolveRecord = @NamedTuple{
    time::Float64, max::Float64, min::Float64, sum::Float64, converged::Bool, iter::Int,
}

"""
    SolverTimer(sections = nothing; mode = :solve)

Timer passed to an instrumented solver as `timer = SolverTimer(...)`. Every solver call
appends a record to `timer.calls`: its wall time on this rank (`time`, in seconds), the
maximum, minimum and sum of that time over all MPI ranks, whether it converged, and its
iteration count. A call spans from a barrier over all ranks at solver entry to the
completion of all device work at exit.

`sections` is an optional section timer. Pass a `TimerOutputs.TimerOutput` (with
TimerOutputs.jl loaded) to also record the time spent in each section of the solve.

`mode` selects where the device is synchronized:
- `:solve`: only at entry to and exit from the solver call, so the recorded time equals that
  of a run without a timer. On a GPU, inner sections then include the kernels launched with
  `@parallel`, which wait for the device; the time of `@parallel_async` kernels (most of the
  DYREL loop) and of broadcasts falls into the next section that waits.
- `:sections`: around every section, so each section includes the execution of its kernels.
  The synchronization inflates the total.

A timer whose solve threw an exception keeps an open section, and the next solve it is passed
to throws. Use [`time_to_solution`](@ref) for statistics and [`print_log`](@ref) for the report.
"""
mutable struct SolverTimer{S, T}
    const sections::T
    const calls::Vector{SolveRecord}
    depth::Int
    t0::UInt64
    backend::String
end

function SolverTimer(sections = nothing; mode::Symbol = :solve)
    mode in (:solve, :sections) ||
        throw(ArgumentError("unknown SolverTimer mode :$mode; valid modes are :solve and :sections"))
    return SolverTimer{mode, typeof(sections)}(sections, SolveRecord[], 0, UInt64(0), "unknown")
end

"""
    @timed_section timer name expr

Evaluate `expr` as the section `name` of `timer`. Compiles to `expr` alone when `timer` is
`nothing`. Used inside solvers: the device synchronization expands to the calling module's
ParallelStencil `@synchronize`. Sections must enclose the same code on every MPI rank, and
`expr` must not contain `break`, `continue` or `return`, which would leave the section open.
"""
macro timed_section(timer, name, ex)
    section, val = gensym(:section), gensym(:val)
    return esc(
        quote
            $section = $section_begin!($timer, $name, () -> @synchronize)
            $val = $ex
            $section_end!($timer, $section, () -> @synchronize)
            $val
        end
    )
end

# `sync` is a zero-argument function that waits for the device; the extension adds methods for
# timers that hold a `TimerOutput`.
section_begin!(::Union{Nothing, SolverTimer{S, Nothing} where {S}}, name, sync) = nothing
section_end!(::Union{Nothing, SolverTimer{S, Nothing} where {S}}, section, sync) = nothing

sync_section(::SolverTimer{:sections}, sync) = sync()
sync_section(::SolverTimer, sync) = nothing

# Solver methods without sections reject a timer rather than ignore it.
reject_timer(::Nothing, method) = nothing
reject_timer(_, method) = throw(ArgumentError("$method does not support timing; pass `timer = nothing`"))

solve_begin!(::Nothing, name, sync, x) = nothing
solve_end!(::Nothing, section, sync, converged, iter) = nothing

# Outermost section of an instrumented solver; `x` is any object `backend` accepts.
function solve_begin!(timer::SolverTimer, name, sync, x)
    MPI.Initialized() || error("a SolverTimer needs MPI: call `init_global_grid` or `MPI.Init()` first")
    timer.depth == 0 || error(
        "the SolverTimer has an open section, left by a solve that threw an exception; " *
            "pass a new SolverTimer"
    )
    timer.depth += 1
    timer.backend = replace(string(nameof(typeof(backend(x)))), "BackendTrait" => "")
    # Wait for the device before the barrier, so that no rank starts its clock late.
    sync()
    MPI.Barrier(MPI.COMM_WORLD)
    timer.t0 = time_ns()
    return section_begin!(timer, name, sync)
end

function solve_end!(timer::SolverTimer, section, sync, converged, iter)
    sync()
    t = (time_ns() - timer.t0) / 1.0e9
    section_end!(timer, section, sync)
    ts = MPI.Allgather(t, MPI.COMM_WORLD)
    push!(timer.calls, (; time = t, max = maximum(ts), min = minimum(ts), sum = sum(ts), converged, iter = Int(iter)))
    timer.depth -= 1
    return nothing
end

"""
    time_to_solution(timer::SolverTimer)

Statistics of the recorded solver calls. The time of a call is its maximum over ranks. Returns
a `NamedTuple` with the number of converged calls `n`, the `mean`, `min` and `max` time over
converged calls, the mean max/min ratio over ranks `imbalance`, the mean time averaged over
ranks `rank_mean`, the mean iteration count `iter`, and `unconverged`, the indices in
`timer.calls` of the calls that did not converge. Statistics of zero converged calls are `NaN`.
"""
function time_to_solution(timer::SolverTimer)
    nranks = MPI.Comm_size(MPI.COMM_WORLD)
    conv = filter(c -> c.converged, timer.calls)
    over(f, g = mean) = isempty(conv) ? NaN : g(map(f, conv))
    return (;
        n = length(conv),
        mean = over(c -> c.max),
        min = over(c -> c.max, minimum),
        max = over(c -> c.max, maximum),
        imbalance = over(c -> c.max / c.min),
        rank_mean = over(c -> c.sum / nranks),
        iter = over(c -> c.iter),
        unconverged = findall(c -> !c.converged, timer.calls),
    )
end

"""
    print_log([io::IO = stdout], timer::SolverTimer)

Print the timing report on rank 0: rank count, backend and mode, the time to solution over
converged calls (see [`time_to_solution`](@ref)), and the unconverged calls. With a section
timer and TimerOutputs.jl loaded, the report ends with the section table of [`reduce_ranks`](@ref).
Collective over `MPI.COMM_WORLD` when a section timer is present.
"""
print_log(timer::SolverTimer) = print_log(stdout, timer)

function print_log(io::IO, timer::SolverTimer{S}) where {S}
    rows = section_rows(timer)
    MPI.Comm_rank(MPI.COMM_WORLD) == 0 || return nothing
    s = time_to_solution(timer)
    @printf(io, "SolverTimer: %d MPI ranks, %s backend, mode :%s\n", MPI.Comm_size(MPI.COMM_WORLD), timer.backend, S)
    @printf(
        io, "Time to solution: %.4e s (min %.4e, max %.4e) over %d converged calls; max/min over ranks %.3f, rank average %.4e s, %.1f iterations per call\n",
        s.mean, s.min, s.max, s.n, s.imbalance, s.rank_mean, s.iter
    )
    @printf(io, "Unconverged calls: %d%s\n", length(s.unconverged), isempty(s.unconverged) ? "" : " (calls $(join(s.unconverged, ", ")))")
    print_sections(io, timer, rows)
    return nothing
end

section_rows(::SolverTimer{S, Nothing}) where {S} = nothing
print_sections(io, ::SolverTimer, ::Nothing) = nothing

"""
    reduce_ranks(timer::SolverTimer)

Section table of a timer that holds a `TimerOutputs.TimerOutput`, reduced over all MPI ranks.
Collective over `MPI.COMM_WORLD`. Returns, on rank 0, a vector of `NamedTuple` rows (a
Tables.jl source), one per section path: `path`, `ncalls`, `time` (maximum over ranks, in
seconds), `imbalance` (max/min over ranks, `1` for a section that took no time), `share`
(fraction of the total of the top-level sections) and `allocated_bytes` (host bytes allocated
inside the section, children included, maximum over ranks); returns `nothing` on other ranks. Throws if the ranks recorded different sections.
Requires TimerOutputs.jl.
"""
function reduce_ranks end
