# Reference edge and vertex means of a cell-centered viscosity. `I` holds the edge indices,
# `offsets` the cells around it. Along each direction in which the edge lies on a wall, a cell
# value is extrapolated by half a cell in log(A), with the smaller of the two nearest slopes, or
# none if they differ in sign.
function wall_value(A, c, I, dims)
    logA = log(A[c...])
    for d in dims
        n = size(A, d)
        (n > 2 && I[d] in (1, n + 1)) || continue
        step = ntuple(m -> m == d ? (I[d] == 1 ? 1 : -1) : 0, ndims(A))
        s1 = log(A[c...]) - log(A[(c .+ step)...])
        s2 = log(A[(c .+ step)...]) - log(A[(c .+ 2 .* step)...])
        s1 * s2 > 0 && (logA += sign(s1) * min(abs(s1), abs(s2)) / 2)
    end
    return exp(logA)
end

function wall_values(A, offsets, I)
    dims = [d for d in 1:ndims(A) if any(o -> o[d] != 0, offsets)]
    cells = [I .+ o for o in offsets]
    return [wall_value(A, c, I, dims) for c in cells if all(1 .≤ c .≤ size(A))]
end
wall_mean(A, offsets, I) = (v = wall_values(A, offsets, I); sum(v) / length(v))
wall_harm(A, offsets, I) = (v = wall_values(A, offsets, I); length(v) / sum(inv, v))
