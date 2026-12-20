# Compare the stencil averages of `src/MiniKernels.jl` with the exact arithmetic and harmonic
# means of `verification/JustRelax/Averages.lean`. Each stencil is tiled periodically, with
# period 2 along every direction the helper averages over and constant along the others, so
# every helper stencil holds the fixture values exactly once wherever it is evaluated.
# The `valid-*` rows check the masked means `av_valid` and `av_valid_yz`, `_xz`, `_xy` of
# `src/rheology/StressUpdate.jl` against `avValid` of `verification/JustRelax/TrialStress.lean`.
# `operator_rationals` comes from `helpers_lean_operators.jl`, included first.

lean_average_lines = filter(l -> !startswith(l, '#'), readlines(joinpath(@__DIR__, "fixtures", "lean_averages.tsv")))

@testset "Lean stencil averages reference cases" begin
    lines = filter(l -> !startswith(l, "valid-"), lean_average_lines)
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
                # edge viscosity of the stress kernels: from the values and from stored reciprocals,
                # which `harm_inv_clamped_*` documents as bitwise equal
                @test close(M2.harm_clamped(A, 1, 1, 2, 2), harm)
                edges = (
                    ((2, 3), M3.harm_clamped_yz, M3.harm_inv_clamped_yz),
                    ((1, 3), M3.harm_clamped_xz, M3.harm_inv_clamped_xz),
                    ((1, 2), M3.harm_clamped_xy, M3.harm_inv_clamped_xy),
                )
                for (dims, h, hi) in edges
                    A3 = [tile(dims...)(i, j, k) for i in 1:4, j in 1:4, k in 1:4]
                    Ic = (1, 1, 1, 2, 2, 2)
                    @test close(h(A3, Ic...), harm)
                    @test hi(inv.(A3), Ic...) === h(A3, Ic...)
                end
            else
                A3 = [tile(1, 2, 3)(i, j, k) for i in 1:4, j in 1:4, k in 1:4]
                @test close(M3._av(A3, 2, 2, 2), arith)
            end
        end
    end
end

@testset "Lean valid-cell averages reference cases" begin
    lines = filter(l -> startswith(l, "valid-"), lean_average_lines)
    @test length(lines) == 5
    M2, M3 = JustRelax.JustRelax2D, JustRelax.JustRelax3D
    # cells of each stencil in the order of `_av_valid`, with i0 = j0 = k0 = 1 and ic = jc = kc = 2
    cells2 = ((1, 1), (2, 2), (1, 2), (2, 1))
    edges = (
        (M3.av_valid_yz, M3.av_clamped_yz, ((2, 1, 1), (2, 2, 1), (2, 1, 2), (2, 2, 2))),
        (M3.av_valid_xz, M3.av_clamped_xz, ((1, 2, 1), (2, 2, 1), (1, 2, 2), (2, 2, 2))),
        (M3.av_valid_xy, M3.av_clamped_xy, ((1, 1, 2), (2, 1, 2), (1, 2, 2), (2, 2, 2))),
    )
    Ic3 = (1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1)
    function rock_ratio(M, ni, cells, valid)
        ϕ = M.RockRatio(ni...)
        foreach(A -> fill!(A, 1), (ϕ.center, ϕ.vertex, ϕ.Vx, ϕ.Vy, ϕ.Vz, ϕ.yz, ϕ.xz, ϕ.xy))
        foreach((c, ok) -> ok || (ϕ.center[c...] = 0), cells, valid)
        return ϕ
    end
    function stencil(T, ni, cells, v)
        A = zeros(T, ni)
        foreach((c, x) -> A[c...] = x, cells, v)
        return A
    end
    for T in (Float32, Float64), line in lines
        name, vs, valid_s, expected_s = split(line, '\t')
        v = T.(operator_rationals(vs))
        valid = split(valid_s, ',') .== "1"
        expected = only(operator_rationals(expected_s))
        # a sum of at most four positive values over a count: a relative error of a few eps(T)
        close(actual) = abs(BigFloat(actual) - expected) ≤ 16 * BigFloat(eps(T)) * abs(expected)
        @testset "$T $name" begin
            A2 = stencil(T, (2, 2), cells2, v)
            ϕ2 = rock_ratio(M2, (2, 2), cells2, valid)
            @test close(M2.av_valid(A2, ϕ2, 1, 1, 2, 2))
            # all valid: exactly the unmasked mean `av_clamped` of `ϕ = nothing`, which multiplies
            # by the Float64 literal 0.25 and so returns that value as a Float64 for Float32 input
            all(valid) && @test M2.av_valid(A2, ϕ2, 1, 1, 2, 2) == M2.av_valid(A2, nothing, 1, 1, 2, 2)
            for (f, f_clamped, cells) in edges
                A3 = stencil(T, (2, 2, 2), cells, v)
                ϕ3 = rock_ratio(M3, (2, 2, 2), cells, valid)
                @test close(f(A3, ϕ3, Ic3...))
                all(valid) && @test f(A3, ϕ3, Ic3...) == f(A3, nothing, Ic3...) == f_clamped(A3, Ic3...)
            end
        end
    end
end
