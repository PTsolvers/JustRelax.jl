# Tools to test a preconditioner `M` apart from the solvers, shared by test_preconditioners.jl,
# test_preconditioners_MPI.jl and test_preconditioner_reference.jl: `M r`, the momentum operator `A` and
# the largest eigenvalue of `M A`. All vectors are shaped like the velocity.
using LinearAlgebra: SymTridiagonal, eigen

# momentum rows of a velocity-shaped array
momentum_view(A) = @view A[2:(end - 1), 2:(end - 1)]

const unconstrained = values(JustRelax.velocity_dirichlet(VelocityBoundaryConditions(; free_slip = (left = true, right = true, top = true, bot = true))))

# z = M r, as the velocity update of the solver from zero velocity. Overwrites `state.R`.
function apply!(z, state, r, di)
    scale_by_volume!(state.R, map(momentum_view, r), di)
    JR2D.update_halo_synced!(state.R...)
    foreach(A -> fill!(A, 0), z)
    dVdτ = map(A -> fill!(similar(momentum_view(A)), 0), z)
    JR2D.update!(state, z, dVdτ, 0.0, 1.0, unconstrained)
    @synchronize
    return nothing
end

# B = S A for a momentum-shaped `A` and a velocity-shaped `B`, with `S` the control volumes
function scale_by_volume!(B, A, di)
    @parallel (@idx size(B[1]) .- (1, 2)) _scale_by_volume!(B, A, di.center, di.vertex)
    return nothing
end

@parallel_indices (i, j) function _scale_by_volume!(B, A, di_center, di_vertex)
    if i ≤ size(A[1], 1) && j ≤ size(A[1], 2)
        B[1][i + 1, j + 1] = JustRelax.@dx(di_center, i) * JustRelax.@dy(di_vertex, j) * A[1][i, j]
    end
    if i ≤ size(A[2], 1) && j ≤ size(A[2], 2)
        B[2][i + 1, j + 1] = JustRelax.@dx(di_vertex, i) * JustRelax.@dy(di_center, j) * A[2][i, j]
    end
    return nothing
end

# Function `A!(R, V)` that writes `-A V` on the momentum rows of `R`, with `A` the momentum operator the
# Gershgorin bound describes: viscoelastic stress at the current viscosity, without plasticity or
# free-surface stabilization. It overwrites the ghost and halo values of `V`. `rows(R)` gives the
# residual-shaped momentum rows of `R`.
function frozen_operator(ctx; rows = R -> map(momentum_view, R))
    (; stokes, ϕ, air_phase, dyrel, flow_bcs, grid, rheology, phase_ratios, dt, dirichlet) = ctx
    (; _di) = grid
    ni = size(stokes.P)
    ∇V, εxx, εyy, Pγ, no_load, η = ntuple(_ -> @zeros(ni...), Val(6))
    εxy, ηv = ntuple(_ -> @zeros((ni .+ 1)...), Val(2))
    @parallel (@idx ni) viscoelastic_viscosity!(η, stokes.viscosity.η, phase_ratios.center, air_phase, rheology, dt)
    @parallel (@idx ni .+ 1) viscoelastic_viscosity!(ηv, stokes.viscosity.ηv, phase_ratios.vertex, air_phase, rheology, dt)
    fractions = isnothing(ϕ) ? () : (ϕ,)
    return function (R, V)
        JR2D._flow_bcs!(flow_bcs, V)
        JR2D.update_halo_synced!(V...)
        if isnothing(ϕ)
            @parallel (@idx ni .+ 1) JR2D.compute_∇V_strain_rate!(∇V, εxx, εyy, εxy, V..., _di.vertex, _di.velocity...)
        else
            @parallel (@idx ni) JR2D.compute_∇V!(∇V, V, ϕ, _di.vertex)
            @parallel (@idx ni .+ 1) JR2D.compute_strain_rate!(εxx, εyy, εxy, ∇V, V..., ϕ, _di.vertex, _di.velocity...)
        end
        @. εxx *= 2 * η
        @. εyy *= 2 * η
        @. εxy *= 2 * ηv
        @. Pγ = -dyrel.γ_eff * ∇V
        isnothing(ϕ) || (Pγ .*= ϕ.center)
        @parallel (@idx ni) JR2D.compute_PH_residual_V!(
            rows(R)..., V..., no_load, Pγ, εxx, εyy, εxy, no_load, no_load,
            fractions..., _di.center, _di.vertex, zero(dt), dirichlet,
        )
        return nothing
    end
end

@parallel_indices (i, j) function viscoelastic_viscosity!(ηve, η, ratios, air_phase, rheology, dt)
    ηve[i, j] = JR2D.weighted_viscosity(nothing, η, ratios, air_phase, rheology, dt, i, j)
    return nothing
end

# Largest eigenvalue of `M A` from `steps` Lanczos steps in the `M` inner product: the largest Ritz value
# plus its residual norm. `A!(R, V)` writes `-A V`. `S` holds the control volumes, for which `S A` is
# symmetric, and is zero on the outermost entries and on entries another rank owns. The start vector `r`
# is overwritten.
function lanczos_λmax(A!, state, r, S, di; steps = 20)
    dot(a, b) = sum(map((s, x, y) -> JR2D.sum_mpi((sᵢ, xᵢ, yᵢ) -> sᵢ * xᵢ * yᵢ, s, x, y), S, a, b))
    q, q_old, z = ntuple(_ -> map(zero, r), Val(3))
    a, b = Float64[], Float64[]
    apply!(z, state, r, di)
    β = sqrt(dot(r, z))
    for _ in 1:steps
        foreach((x, y, w) -> (copyto!(y, x); @. x = w / β), q, q_old, r)
        foreach(x -> (@. x /= β), z)
        A!(r, z)
        α = -dot(r, z)
        foreach((w, x, y) -> (@. w = -w - α * x - β * y), r, q, q_old)
        apply!(z, state, r, di)
        β = sqrt(dot(r, z))
        push!(a, α)
        push!(b, β)
    end
    (; values, vectors) = eigen(SymTridiagonal(a, b[1:(end - 1)]))
    λ = values[end] + b[end] * abs(vectors[end, end])
    isfinite(λ) && λ > 0 || error("invalid largest eigenvalue $λ of the preconditioned operator")
    return λ
end

# Matrix of `apply!(z, x)` on the velocity-shaped entries selected by `unknown`
function dense_matrix(apply!, unknown)
    columns = map([(c, I) for c in 1:2 for I in findall(unknown[c])]) do (c, I)
        x = map(u -> zeros(size(u)), unknown)
        x[c][I] = 1
        z = map(device ∘ zero, x)
        apply!(z, map(device, x))
        reduce(vcat, map((z, u) -> Array(z)[u], z, unknown))
    end
    return reduce(hcat, columns)
end
