module JustRelaxTimerOutputsExt

using JustRelax, MPI, Printf
using TimerOutputs: TimerOutputs, TimerOutput, begin_timed_section!, end_timed_section!
import JustRelax: SolverTimer, section_begin!, section_end!, sync_section, reduce_ranks,
    section_rows, print_sections

# A section carries its nesting depth: `end_timed_section!` closes the innermost open section,
# whichever it is, so a section left open by a jump would otherwise go unnoticed.
function section_begin!(timer::SolverTimer{S, <:TimerOutput}, name, sync) where {S}
    sync_section(timer, sync)
    timer.depth += 1
    return (begin_timed_section!(timer.sections, name), timer.depth, name)
end

function section_end!(timer::SolverTimer{S, <:TimerOutput}, (section, depth, name), sync) where {S}
    sync_section(timer, sync)
    timer.depth == depth ||
        error("timed section \"$name\" closed while an inner section was open; @timed_section must not contain break, continue or return")
    timer.depth -= 1
    end_timed_section!(timer.sections, section)
    return nothing
end

function reduce_ranks(timer::SolverTimer{S, <:TimerOutput}) where {S}
    comm = MPI.COMM_WORLD
    # A `TimerOutput` is a Tables.jl table with one row per section path, in depth-first order.
    ranks = MPI.gather(TimerOutputs.Tables.rows(timer.sections), comm)
    isroot = MPI.Comm_rank(comm) == 0
    missing_paths = if isroot
        sets = [Set(r.path for r in rows) for rows in ranks]
        sort!(collect(setdiff(union(sets...), intersect(sets...))))
    end
    missing_paths = MPI.bcast(missing_paths, comm)
    isempty(missing_paths) ||
        error("MPI ranks recorded different timer sections; missing on some ranks: $(join(missing_paths, ", "))")
    isroot || return nothing

    bypath = [Dict(r.path => r for r in rows) for rows in ranks]
    rows = map(first(ranks)) do r
        t = [d[r.path].time_ns for d in bypath] ./ 1.0e9
        (;
            r.path, ncalls = maximum(d[r.path].ncalls for d in bypath), time = maximum(t),
            imbalance = iszero(maximum(t)) ? 1.0 : maximum(t) / minimum(t),
            allocated_bytes = maximum(d[r.path].allocated_bytes for d in bypath),
        )
    end
    total = sum(r.time for (r, s) in zip(rows, first(ranks)) if s.depth == 0; init = 0.0)
    return [(; r..., share = r.time / total) for r in rows]
end

section_rows(timer::SolverTimer{S, <:TimerOutput}) where {S} = reduce_ranks(timer)

function print_sections(io, timer::SolverTimer{S}, rows) where {S}
    if S === :sections
        println(io, "Every section synchronizes the device, which inflates the total.")
    elseif timer.backend != "CPU"
        println(io, "Inner sections measure host time: on this backend the time of @parallel_async kernels (most of the DYREL loop) and of broadcasts falls into the next section that waits for the device. Use mode = :sections for a kernel breakdown.")
    end
    @printf(io, "%-48s %9s %13s %8s %7s %12s\n", "Section", "Calls", "Max time [s]", "Max/min", "Share", "Max alloc")
    for r in rows
        depth = count('/', r.path)
        name = "  "^depth * last(split(r.path, '/'))
        @printf(io, "%-48s %9d %13.4e %8.3f %6.1f%% %12s\n", name, r.ncalls, r.time, r.imbalance, 100 * r.share, TimerOutputs.prettymemory(r.allocated_bytes))
    end
    println(io, "Max/min: slowest over fastest rank in a section; about 1 means balanced. A fast rank's wait appears in the next section that synchronizes the ranks, such as a halo exchange or convergence check.")
    return nothing
end

end
