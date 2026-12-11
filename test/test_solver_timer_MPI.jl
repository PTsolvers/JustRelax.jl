push!(LOAD_PATH, "..")

using Test
using JustRelax
using MPI, TimerOutputs
using ParallelStencil
@init_parallel_stencil(Threads, Float64, 2)

import JustRelax: solve_begin!, solve_end!, @timed_section

MPI.Initialized() || MPI.Init()
comm = MPI.COMM_WORLD
me = MPI.Comm_rank(comm)

function mock_solve!(A, timer; extra = false)
    s = solve_begin!(timer, "solve", () -> @synchronize, A)
    @timed_section timer "work" begin
        # rank-dependent load, so the ranks' times differ
        Libc.systemsleep(1.0e-3 * (1 + me))
    end
    extra && @timed_section timer "extra" fill!(A, 1.0)
    solve_end!(timer, s, () -> @synchronize, true, 10)
    return A
end

@testset "SolverTimer on $(MPI.Comm_size(comm)) ranks" begin
    timer = SolverTimer()
    for _ in 1:3
        mock_solve!(zeros(4), timer)
    end
    for c in timer.calls
        stats = MPI.Allgather([c.max, c.min, c.sum], comm)
        @test all(==(stats[1:3]), Iterators.partition(stats, 3))
        @test c.max >= c.time >= c.min
        @test MPI.Allreduce(c.time, MPI.MAX, comm) == c.max
    end

    timer = SolverTimer(TimerOutput())
    mock_solve!(zeros(4), timer)
    rows = reduce_ranks(timer)
    if me == 0
        @test [r.path for r in rows] == ["solve", "solve/work"]
        @test rows[2].imbalance > 1
    else
        @test rows === nothing
    end

    timer = SolverTimer(TimerOutput())
    mock_solve!(zeros(4), timer; extra = me == 1)
    @test_throws "missing on some ranks: solve/extra" reduce_ranks(timer)
end
