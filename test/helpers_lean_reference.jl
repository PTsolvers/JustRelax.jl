# Exact values of the Lean models in `verification/`, shared by test_preconditioner_reference.jl and
# test_preconditioner_reference_3D.jl

function reference_value(q)
    n, d = split(q, '/')
    return Float64(parse(BigInt, n) // parse(BigInt, d))
end

# case => (quantity => values), for the cases whose name satisfies `keep`
function read_reference(file; keep = Returns(true))
    cases = Pair{String, Dict{String, Vector{Float64}}}[]
    for line in eachline(file)
        startswith(line, '#') && continue
        name, key, list = split(line, '\t')
        keep(name) || continue
        isempty(cases) || first(last(cases)) == name || @assert all(c -> first(c) != name, cases)
        (isempty(cases) || first(last(cases)) != name) && push!(cases, name => Dict{String, Vector{Float64}}())
        last(last(cases))[key] = map(reference_value, split(list, ','))
    end
    return cases
end

# Largest error over the entries, relative to `scale`, which bounds the sum of the absolute values of the
# terms that make up an entry
function relative_error(actual, expected, scale)
    return maximum(zip(actual, expected, scale)) do (a, e, s)
        maximum(((a, e, s),) -> a == e ? 0.0 : abs(a - e) / s, zip(a, e, s))
    end
end
relative_error(actual, expected) = relative_error(actual, expected, map(e -> abs.(e), expected))
