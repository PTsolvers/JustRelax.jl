# Compare the stencil averages of `src/MiniKernels.jl` with the exact arithmetic and harmonic
# means of `verification/JustRelax/Averages.lean`. Each stencil is tiled periodically, with
# period 2 along every direction the helper averages over and constant along the others, so
# every helper stencil holds the fixture values exactly once wherever it is evaluated.
# `operator_rationals` comes from `helpers_lean_operators.jl`, included first.

@testset "Lean stencil averages reference cases" begin
    lines = filter(l -> !startswith(l, '#'), readlines(joinpath(@__DIR__, "fixtures", "lean_averages.tsv")))
    @test length(lines) == 7
    M2, M3 = JustRelax.JustRelax2D, JustRelax.JustRelax3D
    for T in (Float32, Float64), line in lines
        name, vs, arith_s, harm_s = split(line, '\t')
        v = T.(operator_rationals(vs))
        arith = only(operator_rationals(arith_s))
        harm = only(operator_rationals(harm_s))
        n = length(v)
        # Both means are sums of positive terms, so rounding the inputs and every operation by a
        # relative eps(T) moves the result by a relative error of order n * eps(T), whatever
        # the contrast between the values.
        tol(expected) = 4n * BigFloat(eps(T)) * abs(expected)
        close(actual, expected) = abs(BigFloat(actual) - expected) ≤ tol(expected)
        # value at offset (a, b, c) ∈ {0, 1}³ of the stencil, in the order the fixture lists it
        tile(dims...) = (I...) -> v[1 + sum((mod(I[d], 2)) << (k - 1) for (k, d) in enumerate(dims); init = 0)]
        @testset "$T $name" begin
            if n == 2
                Ax = [tile(1)(i, j) for i in 1:4, j in 1:4]
                Ay = permutedims(Ax)
                @test close(M2._harm_xa(Ax, 2, 2), harm) && close(M2._av_xa(Ax, 2, 2), arith)
                @test close(M2._harm_ya(Ay, 2, 2), harm) && close(M2._av_ya(Ay, 2, 2), arith)
                @test close(M2._av_xi(Ax, 1, 1), arith) && close(M2._av_yi(Ay, 1, 1), arith)
                for (d, h, a) in ((1, M3._harm_x, M3._av_x), (2, M3._harm_y, M3._av_y), (3, M3._harm_z, M3._av_z))
                    A = [tile(d)(i, j, k) for i in 1:4, j in 1:4, k in 1:4]
                    @test close(h(A, 2, 2, 2), harm) && close(a(A, 2, 2, 2), arith)
                end
            elseif n == 4
                A = [tile(1, 2)(i, j) for i in 1:4, j in 1:4]
                @test close(M2._harm(A, 1, 1), harm) && close(M2._harm_a(A, 2, 2), harm)
                @test close(M2._av(A, 1, 1), arith) && close(M2._av_a(A, 2, 2), arith)
                planes = (
                    ((1, 2), M3._harm_xy, M3._harm_xyi, M3._av_xy, M3._av_xyi),
                    ((1, 3), M3._harm_xz, M3._harm_xzi, M3._av_xz, M3._av_xzi),
                    ((2, 3), M3._harm_yz, M3._harm_yzi, M3._av_yz, M3._av_yzi),
                )
                for (dims, h, hi, a, ai) in planes
                    A3 = [tile(dims...)(i, j, k) for i in 1:4, j in 1:4, k in 1:4]
                    @test close(h(A3, 2, 2, 2), harm) && close(hi(A3, 2, 2, 2), harm)
                    @test close(a(A3, 2, 2, 2), arith) && close(ai(A3, 2, 2, 2), arith)
                end
            else
                A3 = [tile(1, 2, 3)(i, j, k) for i in 1:4, j in 1:4, k in 1:4]
                @test close(M3._av(A3, 2, 2, 2), arith)
            end
        end
    end
end
