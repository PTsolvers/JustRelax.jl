push!(LOAD_PATH, "..")

using Test, Printf
using InteractiveUtils: code_llvm
using JustRelax
using MPI, TimerOutputs
using ParallelStencil
@init_parallel_stencil(Threads, Float64, 2)

import JustRelax: solve_begin!, solve_end!, @timed_section

MPI.Initialized() || MPI.Init()

# Mimics an instrumented solver: equal labels under different parents.
function mock_solve!(A, timer; converged = true, iter = 10, fail = false)
    s = solve_begin!(timer, "solve", () -> @synchronize, A)
    @timed_section timer "outer" begin
        @timed_section timer "inner" fill!(A, 1.0)
    end
    @timed_section timer "other" begin
        @timed_section timer "inner" (fail ? error("mock failure") : fill!(A, 2.0))
    end
    solve_end!(timer, s, () -> @synchronize, converged, iter)
    return A
end

function alloc_solve!(timer)
    s = solve_begin!(timer, "solve", () -> @synchronize, zeros(1))
    x = @timed_section timer "alloc" zeros(1000)
    solve_end!(timer, s, () -> @synchronize, true, 1)
    return x
end

function break_solve!(timer)
    s = solve_begin!(timer, "solve", () -> @synchronize, zeros(1))
    @timed_section timer "loop" for _ in 1:2
        @timed_section timer "body" break
    end
    solve_end!(timer, s, () -> @synchronize, true, 1)
    return nothing
end

timed_fill!(A, timer) = (@timed_section timer "fill" fill!(A, 1.0); A)
plain_fill!(A, timer) = (fill!(A, 1.0); A)

function llvm_body(f, types)
    ir = sprint((io, f, t) -> code_llvm(io, f, t; debuginfo = :none), f, types)
    lines = filter(l -> !startswith(lstrip(l), ";"), split(ir, '\n'))
    return replace(join(lines, '\n'), r"@\"?julia_[^(\s\"]*\"?" => "@f")
end

@testset "SolverTimer" begin
    @test_throws "valid modes are :solve and :sections" SolverTimer(; mode = :foo)
    @test SolverTimer() isa SolverTimer{:solve, Nothing}
    @test SolverTimer(TimerOutput(); mode = :sections) isa SolverTimer{:sections, TimerOutput}

    @testset "timer = nothing compiles away" begin
        A = zeros(4)
        @test timed_fill!(A, nothing) == plain_fill!(zeros(4), nothing)
        # coverage instrumentation adds a counter per source line, so the IR differs by construction
        @test llvm_body(timed_fill!, (Vector{Float64}, Nothing)) == llvm_body(plain_fill!, (Vector{Float64}, Nothing)) skip = Base.JLOptions().code_coverage != 0
        @test mock_solve!(zeros(4), nothing) == fill(2.0, 4)
    end

    @testset "per-call record without TimerOutputs" begin
        timer = SolverTimer()
        for k in 1:5
            mock_solve!(zeros(4), timer; iter = k)
        end
        @test length(timer.calls) == 5
        @test [c.iter for c in timer.calls] == 1:5
        @test all(c -> c.converged && c.max == c.min == c.sum == c.time >= 0, timer.calls)
        @test timer.depth == 0
        @test timer.backend == "CPU"
    end

    @testset "time to solution excludes unconverged calls" begin
        timer = SolverTimer()
        rec(t, converged, iter) = (; time = t, max = t, min = t / 2, sum = 1.5t, converged, iter)
        append!(timer.calls, [rec(1.0, true, 10), rec(9.0, false, 100), rec(3.0, true, 30), rec(8.0, false, 100)])
        s = time_to_solution(timer)
        @test (s.n, s.mean, s.min, s.max, s.iter) == (2, 2.0, 1.0, 3.0, 20.0)
        @test s.imbalance == 2.0
        @test s.rank_mean == 3.0
        @test s.unconverged == [2, 4]

        out = sprint(print_log, timer)
        @test occursin("SolverTimer: 1 MPI ranks, unknown backend, mode :solve", out)
        @test occursin(@sprintf("Time to solution: %.4e s", 2.0), out)
        @test occursin("over 2 converged calls", out)
        @test occursin("Unconverged calls: 2 (calls 2, 4)", out)
        @test !occursin("Section", out)

        @test isnan(time_to_solution(SolverTimer()).mean)
    end

    @testset "open section after an exception" begin
        timer = SolverTimer()
        @test_throws "mock failure" mock_solve!(zeros(4), timer; fail = true)
        @test_throws "open section" mock_solve!(zeros(4), timer)
        @test_throws "must not contain break" break_solve!(SolverTimer(TimerOutput()))
    end

    @testset "section breakdown with TimerOutputs" begin
        for mode in (:solve, :sections)
            timer = SolverTimer(TimerOutput(); mode)
            for _ in 1:3
                mock_solve!(zeros(4), timer)
            end
            rows = reduce_ranks(timer)
            @test [r.path for r in rows] == ["solve", "solve/outer", "solve/outer/inner", "solve/other", "solve/other/inner"]
            @test all(r -> r.ncalls == 3 && r.imbalance == 1, rows)
            @test rows[1].share == 1
            @test rows[1].time <= sum(c.time for c in timer.calls)

            out = sprint(print_log, timer)
            @test occursin("mode :$mode", out)
            @test occursin("synchronizes the device", out) == (mode === :sections)
            @test occursin("Max/min: slowest over fastest rank", out)
            cols = TimerOutputs.Tables.columntable(rows)
            @test cols.time == [r.time for r in rows]
            for r in rows
                @test occursin(@sprintf("%9d %13.4e %8.3f %6.1f%% %12s", r.ncalls, r.time, r.imbalance, 100 * r.share, TimerOutputs.prettymemory(r.allocated_bytes)), out)
            end
            # `fill!` allocates nothing; a parent's bytes include its children's.
            @test rows[3].allocated_bytes == rows[5].allocated_bytes == 0
            @test rows[1].allocated_bytes >= rows[2].allocated_bytes + rows[4].allocated_bytes
        end
        timer = SolverTimer(TimerOutput())
        alloc_solve!(timer)
        alloc_solve!(timer)
        @test reduce_ranks(timer)[2].allocated_bytes >= 2 * sizeof(zeros(1000))
    end
end
