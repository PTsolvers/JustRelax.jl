# Velocity iteration of the `Jacobi` preconditioner: per-node pseudo-time steps from the Gershgorin
# bound of D⁻¹A, and damping from an estimate of its smallest eigenvalue.

setup!(::Jacobi, ctx) = nothing
start_pass!(::Jacobi, ctx) = iszero(ctx.free_surface) ? nothing : refresh_pseudo_time_steps!(ctx)

function inner_step!(::Jacobi, ctx, iter)
    (; fields, residuals, viscosities, linear_viscosity, η_bound, nout, timer) = ctx

    # the previous residual is only needed by the λmin estimate on residual-check iterations
    iszero(iter % nout) && foreach(copyto!, fields.R0, residuals)

    @timed_section timer "pseudo-time-step update" begin
        if !linear_viscosity && viscosity_outgrew_bound(viscosities, η_bound)
            refresh_pseudo_time_steps!(ctx)
        end
    end

    @timed_section timer "momentum residual and velocity update" begin
        update_velocity!(ctx, ctx.ϕ)
        update_horizontal_V!(@velocity(ctx.stokes), fields.dVdτ, fields.βV, fields.dτV, ctx.dt * ctx.free_surface)
    end
    return nothing
end

# Velocity residuals + damped pseudo-transient velocity update (fused; the small pressure correction
# θc = γ_eff·RP + ΔPψ is assembled before; P stays separate)
function update_velocity!(ctx, ::Nothing)
    (; stokes, momentum_pressure, fields, residuals, θc, ρg, grid, dt, dirichlet, free_surface) = ctx
    (; _di) = grid
    @parallel_async (@idx size(stokes.P)) compute_DR_residual_update_V!(
        residuals...,
        @velocity(stokes)...,
        fields.dVdτ...,
        momentum_pressure,
        θc,
        @stress(stokes)...,
        ρg...,
        fields.D...,
        fields.αV...,
        fields.βV...,
        fields.dτV...,
        _di.center,
        _di.vertex,
        dt * free_surface,
        dirichlet,
    )
    return nothing
end

# Masked by the rock fractions. The face fraction enters only through `variational_face_mass` inside
# `D`; the damping recurrence itself carries no ϕ factor.
function update_velocity!(ctx, ϕ::JustRelax.RockRatio)
    (; stokes, momentum_pressure, fields, residuals, θc, ρg, grid, dt, dirichlet, free_surface, nblocks, nthreads) = ctx
    (; _di) = grid
    @parallel_async (@idx size(stokes.P)) nblocks nthreads compute_DR_residual_update_V!(
        residuals...,
        @velocity(stokes)...,
        fields.dVdτ...,
        momentum_pressure,
        θc,
        @stress(stokes)...,
        ρg...,
        fields.D...,
        fields.αV...,
        fields.βV...,
        fields.dτV...,
        ϕ,
        _di.center,
        _di.vertex,
        dt * free_surface,
        dirichlet,
    )
    return nothing
end

function check!(::Jacobi, ctx, σ_scale)
    (; stokes, dyrel, fields, residuals, grid, weightR, nR, lx, dim, timer) = ctx
    D, R = interior(ctx, fields.D), interior(ctx, residuals)

    # D·(stored residual) is the raw momentum residual
    errV = @timed_section timer "convergence check" ntuple(d -> masked_rms_mpi(weightR[d], D[d], R[d], nR[d]) * lx / σ_scale, dim)

    @timed_section timer "pseudo-time-step update" begin
        ni = size(stokes.P)
        # The smallest eigenvalue is estimated on the entries the norm covers: the eliminated rows of a
        # cut cell are not part of the solve and would contaminate the Rayleigh quotient.
        @parallel (@idx ni) compute_dV!(fields.dV, fields.dVdτ, fields.βV, fields.dτV)
        # `cV` is free until it is refreshed below
        weight = interior(ctx, rayleigh_weight!(fields.cV, fields.D, grid.di))
        λminV = masked_λminV(interior(ctx, fields.dV), weight, R, interior(ctx, fields.R0), weightR)
        @parallel (@idx ni) update_cV!(fields.cV, 2 * √(λminV) * dyrel.c_fact)
        refresh_pseudo_time_steps!(ctx)
    end
    return errV
end

# Gershgorin bound of the current viscosity, and the pseudo-time steps and damping it sets
function refresh_pseudo_time_steps!(ctx)
    (; dyrel, viscosities, linear_viscosity, η_bound) = ctx
    momentum_diagonal!(ctx)
    linear_viscosity || foreach(copyto!, η_bound, viscosities)
    update_dτV_α_β!(dyrel)
    return nothing
end
