# Benchmarks a base revision and the working tree on this machine in alternating rounds and
# prints the candidate-to-baseline ratios. The base revision runs the working tree's benchmark
# harness, so both sides execute identical cases. `--rounds=N` (default 3) sets the number of
# runs of each side; every round runs both sides, in the order baseline, candidate in odd
# rounds and candidate, baseline in even rounds, so that drift of the machine's speed affects
# both sides alike. The samples of all rounds of a side are pooled. Other arguments are passed
# to `run_benchmarks.jl` for every run.
using JSON: JSON
using JustRelaxBenchmarks

function flag_value(prefix, default)
    flags = filter(startswith(prefix), ARGS)
    return isempty(flags) ? default : split(only(flags), '='; limit = 2)[2]
end

const REV = flag_value("--rev=", "main")
const ROUNDS = parse(Int, flag_value("--rounds=", "3"))
ROUNDS > 0 || error("--rounds must be positive")
any(startswith("--output="), ARGS) &&
    error("compare.jl does not write result files; drop --output")
const RUN_ARGS = filter(arg -> !startswith(arg, "--rev=") && !startswith(arg, "--rounds="), ARGS)

const ROOT = JustRelaxBenchmarks.REPOSITORY_ROOT
const JULIA = `$(Base.julia_cmd()) --threads=$(Threads.nthreads())`

mktempdir() do dir
    worktree = joinpath(dir, "baseline")
    run(`git -C $ROOT worktree add --detach --quiet $worktree $REV`)
    try
        harness = joinpath(worktree, "benchmarking")
        rm(harness; force = true, recursive = true)
        cp(joinpath(ROOT, "benchmarking"), harness)
        run(pipeline(`$JULIA --project=$harness $harness/setup.jl`; stdout = stderr))

        function run_suite(project, name)
            output = joinpath(dir, "$name.json")
            # Solver output goes to stderr so stdout carries only the comparison table.
            run(pipeline(`$JULIA --project=$project $project/run_benchmarks.jl $RUN_ARGS --output=$output`; stdout = stderr))
            return JSON.parsefile(output)
        end
        sides = [(harness, "baseline"), (joinpath(ROOT, "benchmarking"), "candidate")]
        runs = Dict("baseline" => [], "candidate" => [])
        for round in 1:ROUNDS, (project, name) in (isodd(round) ? sides : reverse(sides))
            push!(runs[name], run_suite(project, "$(name)_$round"))
        end
        print_comparison(stdout, pool_rounds(runs["baseline"]), pool_rounds(runs["candidate"]))
    finally
        run(`git -C $ROOT worktree remove --force $worktree`)
    end
end
