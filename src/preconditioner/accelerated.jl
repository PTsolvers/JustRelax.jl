# Velocity iteration of the preconditioners `M` with a global pseudo-time step dτ² = 4 CFL² / λmax(M A)
# and momentum m = (k - 1)/(k + 2), restarted when it points against the residual or the residual
# grows. `state` holds the preconditioner, which implements
#   build!(state, ctx) -> λmax                      refresh M from the current viscosity
#   update!(state, V, dVdτ, m, β, dirichlet)        dVdτ = m dVdτ + M R, V += β dVdτ
#   rebuild_factor(state)                           viscosity change that triggers a rebuild
#   preconditioner_name(state)                      name of its option type
#   limit_step!(state, ctx, growth)                 optional: step after the viscosity grew by `growth`
#   validate_ranks(state)                           optional: reject an unsupported global grid
# `state.R` holds the residual times the control volume. Its halo is exchanged before `update!`, so
# that a velocity node two ranks share gets the same update on both.

# iterations between two tests of the momentum
const MOMENTUM_TEST_INTERVAL = 10

# Growth of the squared residual norm since the last restart that restarts the momentum. Non-associated
# plasticity makes the operator nonsymmetric. The damping of the momentum falls as 3/k, and below
# |Im μ| / √(Re μ) a mode with a complex eigenvalue μ grows, however small the pseudo-time step is.
# The momentum may still point along the residual then.
const MOMENTUM_GROWTH_LIMIT = 2.0^2

# Constructor option -> state stored in `DYREL`
preconditioner_state(::Jacobi, ni, periodic) = Jacobi()
preconditioner_state(::BPX, ::NTuple{3, Integer}, periodic) = throw(ArgumentError("the `BPX` preconditioner supports 2D grids only"))

reject_periodic_preconditioner(name, periodic) =
    any(periodic) && throw(ArgumentError("the `$name` preconditioner does not support periodic boundaries"))

# Rejects unsupported problems. The solvers call it before they change any field. A free surface needs
# the `RockRatio` of the variational solver, which passes no `free_surface`.
validate(::Jacobi, stokes, flow_bcs, free_surface = false) = nothing
function validate(state, stokes, flow_bcs, free_surface = false)
    name = preconditioner_name(state)
    validate_ranks(state)
    iszero(free_surface) && !flow_bcs.free_surface ||
        throw(ArgumentError("`solve_DYREL!` with the `$name` preconditioner does not support a free surface; use `solve_VariationalDYREL!`"))
    return nothing
end

validate_ranks(state) = nothing

# Viscosities the Jacobi step bound refers to; the accelerated states carry their own
reference_viscosity(::Jacobi, viscosities) = map(copy, viscosities)
reference_viscosity(_, viscosities) = nothing

# `f` applied to the entries of `A` that the residual norms cover, component by component
interior(ctx, A) = ntuple(d -> ctx.trim(A[d], d), ctx.dim)

# Diagonal and Gershgorin bound of the momentum operator, with the rock fractions `ϕ` if there are any
momentum_diagonal!(ctx) = momentum_diagonal!(ctx, ctx.ϕ)
function momentum_diagonal!(ctx, ::Nothing)
    (; stokes, dyrel, fields, ρg, grid, rheology, phase_ratios, dt, free_surface, dim) = ctx
    Gershgorin_Stokes_SchurComplement!(dim, fields.D..., fields.λmaxV..., stokes.viscosity.η, stokes.viscosity.ηv, dyrel.γ_eff, phase_ratios, rheology, grid.di, dt)
    iszero(free_surface) || apply_free_surface_diagonal!(last(fields.D), last(fields.λmaxV), ρg[end], grid.di.center, dt * free_surface, periodic_dims(stokes))
    return nothing
end
function momentum_diagonal!(ctx, ϕ::JustRelax.RockRatio)
    (; stokes, dyrel, ρg, grid, rheology, phase_ratios, dt, free_surface, air_phase, dim) = ctx
    Gershgorin_variational!(dim, dyrel, stokes, phase_ratios, ϕ, rheology, grid.di, dt, iszero(free_surface) ? nothing : ρg[end], dt * free_surface; air_phase)
    return nothing
end

# Blocks of 256 threads: kernels that read the material model exceed the GPU limit for larger ones
thread_blocks(ni::NTuple{2, Integer}) = (cld(ni[1], 32), cld(ni[2], 8), 1), (32, 8, 1)
thread_blocks(ni::NTuple{3, Integer}) = cld.(ni, (32, 4, 1)), (32, 4, 1)

function setup!(state, ctx)
    (; stokes, timer) = ctx
    # the outermost vertices of a rank hold averages of the cells on one side only
    @timed_section timer "halo exchange" update_halo_synced!(stokes.viscosity.ηv)
    state.iteration.k = 0
    state.iteration.R² = Inf
    # with a free surface, `start_pass!` builds the preconditioner before each velocity solve
    iszero(ctx.free_surface) && @timed_section timer "pseudo-time-step update" rebuild!(state, ctx)
    return nothing
end

# The free-surface stabilization follows the density, which changes between velocity solves. Its
# vertical part is a nonnegative diagonal entry, which the preconditioners contain. Its horizontal
# part, proportional to the time step, makes the operator nonsymmetric. It does not enter them, and of
# the bounds of λmax only that of `BPX`.
start_pass!(state, ctx) = iszero(ctx.free_surface) ? nothing : rebuild!(state, ctx)

function rebuild!(state, ctx)
    (; iteration) = state
    iteration.λmax = build!(state, ctx)
    iteration.dτ² = 4 * ctx.dyrel.CFL^2 / iteration.λmax
    return nothing
end

limit_step!(state, ctx, growth) = nothing

function inner_step!(state, ctx, iter)
    (; stokes, momentum_pressure, ϕ, fields, residuals, θc, ρg, grid, dt, free_surface, dirichlet, weightR, linear_viscosity, nout, dim, timer) = ctx
    (; di, _di) = grid
    (; iteration) = state

    @timed_section timer "pseudo-time-step update" begin
        # a viscosity that grows raises the largest eigenvalue, so it cannot wait for the next check
        if !linear_viscosity
            growth = viscosity_change(/, stokes, state)
            growth > rebuild_factor(state) ? rebuild!(state, ctx) : limit_step!(state, ctx, growth)
        end
    end

    @timed_section timer "momentum residual and velocity update" begin
        ni = size(stokes.P)
        nblocks, nthreads = thread_blocks(ni)
        # the momentum test and `check!`, which the solvers call every `nout` iterations, read `residuals`
        raw = iszero(iter % MOMENTUM_TEST_INTERVAL) || iszero(iter % nout)
        @parallel_async (@idx ni) nblocks nthreads compute_volume_residual_V!(
            momentum_rows(state.R, residuals), raw, residuals..., @velocity(stokes)..., momentum_pressure, θc, @stress(stokes)..., ρg...,
            ϕ, _di.center, _di.vertex, di.center, di.vertex, dt * free_surface, dirichlet,
        )
    end
    # whole overlap: with the free-surface stabilization the residual of a rank's outermost rows is
    # one-sided, and `update!` spreads it to rows that no later exchange of the velocity corrects
    @timed_section timer "halo exchange" update_overlap_halo_synced!(state.R...)

    @timed_section timer "momentum residual and velocity update" begin
        if iszero(iter % MOMENTUM_TEST_INTERVAL)
            R, dVdτ = interior(ctx, residuals), interior(ctx, fields.dVdτ)
            descent = sum(ntuple(d -> sum_mpi((w, r, v) -> w ? r * v : zero(r), weightR[d], R[d], dVdτ[d]), dim))
            R² = sum(ntuple(d -> sum_mpi((w, r) -> w ? abs2(r) : zero(r), weightR[d], R[d]), dim))
            restart = descent < 0 || R² > MOMENTUM_GROWTH_LIMIT * iteration.R²
            restart && (iteration.k = 0)
            iteration.R² = restart ? oftype(R², Inf) : min(iteration.R², R²)
        end
        iteration.k += 1
        m = oftype(iteration.dτ², (iteration.k - 1) / (iteration.k + 2))
        # step at the stability limit for the momentum `m`
        update!(state, @velocity(stokes), fields.dVdτ, m, iteration.dτ² * (1 + m) / 2, values(dirichlet))
    end
    return nothing
end

function check!(state, ctx, σ_scale)
    (; stokes, residuals, weightR, nR, lx, linear_viscosity, dim, timer) = ctx
    (; iteration) = state

    R = interior(ctx, residuals)
    errV = @timed_section timer "convergence check" ntuple(d -> masked_rms_mpi(weightR[d], R[d], nR[d]) * lx / σ_scale, dim)

    @timed_section timer "pseudo-time-step update" begin
        if !linear_viscosity && viscosity_change((a, b) -> max(a / b, b / a), stokes, state) > rebuild_factor(state)
            rebuild!(state, ctx)
        end
    end
    return errV
end

# The kernels of the full-volume solver take no rock fractions
fraction_argument(::Nothing) = ()
fraction_argument(ϕ) = (ϕ,)

# Momentum rows of the velocity-shaped arrays `A`, shaped like the `residuals`
momentum_rows(A, residuals) = map((a, r) -> view(a, map(ax -> 1 .+ ax, axes(r))...), A, residuals)

# Momentum residual times the control volume in `R`, the momentum rows of `state.R`, and if `raw` the
# residual itself in `Rx`, `Ry`
@parallel_indices (i, j) function compute_volume_residual_V!(
        R, raw, Rx, Ry, Vx, Vy, P, θc, τxx, τyy, τxy, ρgx, ρgy, ϕ, _di_center, _di_vertex, di_center, di_vertex, dt, dirichlet
    )
    compute_PH_residual_V_point!(
        R..., Vx, Vy, P, θc, τxx, τyy, τxy, ρgx, ρgy, fraction_argument(ϕ)..., _di_center, _di_vertex, dt, dirichlet, i, j,
    )
    @inbounds begin
        if i ≤ size(Rx, 1) && j ≤ size(Rx, 2)
            r = R[1][i, j]
            raw && (Rx[i, j] = r)
            R[1][i, j] = @dx(di_center, i) * @dy(di_vertex, j) * r
        end
        if i ≤ size(Ry, 1) && j ≤ size(Ry, 2)
            r = R[2][i, j]
            raw && (Ry[i, j] = r)
            R[2][i, j] = @dx(di_vertex, i) * @dy(di_center, j) * r
        end
    end
    return nothing
end

# Largest `ratio(η, η_build)` over cells and vertices
viscosity_change(ratio::F, stokes, state) where {F} =
    maximum(map((a, b) -> maximum_mpi(ratio, a, b), (stokes.viscosity.η, stokes.viscosity.ηv), state.η_build))

# Viscoelastic viscosity at a cell or vertex, times its rock fraction if there is one
Base.@propagate_inbounds @inline function weighted_viscosity(fraction, η, ratios, air_phase, rheology, dt, i, j)
    G = fn_ratio(get_shear_modulus, rheology, viscosity_phase_ratio(air_phase, ratios[i, j]))
    return ϕ_weighted_harmonic(rock_fraction(fraction, i, j), η[i, j], G, dt)
end
rock_fraction(::Nothing, i, j) = true
Base.@propagate_inbounds @inline rock_fraction(ϕ, i, j) = ϕ[i, j]
