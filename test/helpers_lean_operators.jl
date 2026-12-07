# Compare `_d_xi`/`_d_yi` and `_d_xa`/`_d_ya` on nonuniform grids with the exact values of the
# Lean model in `verification/JustRelax/Grid.lean` (see `verification/README.md`). Spacings
# come from the production `Geometry` and are indexed as the Stokes kernels index them:
# `_di.vertex` per cell for `_d_*i`, `_di.center` per interior node for `_d_*a`, and
# `_di.center` per face, including the periodic seam, for `_d_*a_wrap`.

function operator_rationals(s)
    return map(split(s, ',')) do q
        n, d = split(q, '/')
        parse(BigInt, n) // parse(BigInt, d)
    end
end

@testset "Lean nonuniform derivative reference cases" begin
    lines = filter(l -> !startswith(l, '#'), readlines(joinpath(@__DIR__, "fixtures", "lean_operators.tsv")))
    @test length(lines) == 12
    for T in (Float32, Float64), line in lines
        name, nodes, vs, ps, dxis, dxas, pdists, dxaws = split(line, '\t')
        x, v, p = operator_rationals(nodes), operator_rationals(vs), operator_rationals(ps)
        expected_i, expected_a = operator_rationals(dxis), operator_rationals(dxas)
        expected_pdist, expected_w = operator_rationals(pdists), operator_rationals(dxaws)
        n = length(x) - 1
        xv = T.(x)
        grid = Geometry(Array, xv, xv; distributed = false)
        _di_vertex, _di_center = grid._di.vertex, grid._di.center
        # Absolute tolerance from rounding of the inputs, amplified by the smallest spacing.
        hmin = minimum(diff(BigFloat.(x))) / 2
        xmax = maximum(abs, BigFloat.(x))
        tolerance(expected, values) = 64 * BigFloat(eps(T)) * (maximum(abs, BigFloat.(values)) + abs(expected) * xmax) / hmin
        # node values along x (rows) and y (columns), with a second index to offset
        Vx = repeat(T.(v), 1, 3)
        Vy = permutedims(Vx)
        Px = repeat(T.(p), 1, 2)
        Py = permutedims(Px)
        @testset "$T $name" begin
            for i in 1:n
                dx_i = JustRelax2D.@dx(_di_vertex, i)
                dy_i = JustRelax2D.@dy(_di_vertex, i)
                atol = tolerance(expected_i[i], v)
                @test abs(BigFloat(JustRelax2D._d_xi(Vx, dx_i, i, 1)) - expected_i[i]) ≤ atol
                @test abs(BigFloat(JustRelax2D._d_yi(Vy, dy_i, 1, i)) - expected_i[i]) ≤ atol
            end
            for j in 1:(n - 1)
                dx_j = JustRelax2D.@dx(_di_center, j)
                dy_j = JustRelax2D.@dy(_di_center, j)
                atol = tolerance(expected_a[j], p)
                @test abs(BigFloat(JustRelax2D._d_xa(Px, dx_j, j, 1)) - expected_a[j]) ≤ atol
                @test abs(BigFloat(JustRelax2D._d_ya(Py, dy_j, 1, j)) - expected_a[j]) ≤ atol
            end

            @test length(grid.di.center[1]) == n
            for j in 1:n
                @test abs(BigFloat(grid.di.center[1][j]) - expected_pdist[j]) ≤ 4 * BigFloat(eps(T)) * xmax
                dx_j = JustRelax2D.@dx(_di_center, j)
                dy_j = JustRelax2D.@dy(_di_center, j)
                atol = tolerance(expected_w[j], p)
                @test abs(BigFloat(JustRelax2D._d_xa_wrap(Px, dx_j, j, 1)) - expected_w[j]) ≤ atol
                @test abs(BigFloat(JustRelax2D._d_ya_wrap(Py, dy_j, 1, j)) - expected_w[j]) ≤ atol
            end

            # Affine face velocities give constant divergence on every cell.
            U = [T(2 / 3 - 5 / 4 * xv[i] + 2 / 3 * xv[j]) for i in 1:(n + 1), j in 1:(n + 1)]
            V = [T(1 / 3 + 3 / 4 * xv[i] + 7 / 5 * xv[j]) for i in 1:(n + 1), j in 1:(n + 1)]
            expected_div = BigFloat(-5 / 4 + 7 / 5)
            for j in 1:n, i in 1:n
                dx, dy = JustRelax2D.@dx(_di_vertex, i), JustRelax2D.@dy(_di_vertex, j)
                actual = JustRelax2D.div(U, V, dx, dy, i, j)
                @test abs(BigFloat(actual) - expected_div) ≤ tolerance(expected_div, U) + tolerance(expected_div, V)
            end
        end
    end
end
