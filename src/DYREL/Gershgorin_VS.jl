# Diagonal contribution of the free-surface stabilization term (Kaus et al., 2010) to the Vy
# operator, `free_surface_diagonal` (≥ 0) with `dt = θΔt`. The residual kernels add
# `fssa_residual` to Ry, and Ry = b - A·V, so the term enters A's diagonal with the opposite sign.
# Passing a `RockRatio` selects the ϕ-masked ρg sampling those masked kernels use, so the
# preconditioner describes the same stabilized operator. Returns a Bool `false` (numeric zero)
# when no buoyancy field is supplied, so construction-time estimates and the FSSA-off path are
# byte-identical to the plain viscous diagonal.
@inline fssa_diagonal_y(::Nothing, i, j, _dy, dt, ϕ = nothing) = false
Base.@propagate_inbounds @inline function fssa_diagonal_y(ρgy, i, j, _dy, dt, ϕ = nothing)
    # the launch spans every center row, so the north neighbour of the top row does not exist
    j == lastindex(ρgy, 2) && return zero(eltype(ρgy))
    return -dt * fssa_normal_gradient(ρgy, ϕ, _dy, (i, j))
end

# Gershgorin row-sum increment of the horizontal couplings of the same term.
@inline fssa_row_sum_y(::Nothing, i, j, di_center, dt, ϕ, periodic) = false
Base.@propagate_inbounds @inline function fssa_row_sum_y(ρgy, i, j, di_center, dt, ϕ, periodic)
    j == lastindex(ρgy, 2) && return zero(eltype(ρgy))
    return fssa_row_sum(dt, ρgy, ϕ, di_center, periodic, (i, j))
end

# Store a preconditioner diagonal and its eigenvalue bound. The viscosity and penalty
# coefficients passed as `diagonal` already contain the volume-fraction weighting of the
# variational residual. Multiplying the complete diagonal by the face fraction here would
# apply that weighting a second time (`ϕ²`) for a uniform cut cell.
#
# A diagonal of exactly zero is a legitimate mask-boundary row that `isvalid_*` accepts but whose
# neighbouring stress weights all vanish; it carries no coupling, so the identity is the right
# preconditioner for it. A negative or non-finite diagonal is not legitimate — it means either a
# degenerate viscosity sample or an FSSA term large enough to invert the row — and is propagated as
# `NaN`, the same signal `free_surface_pseudotime` raises, rather than silently replaced by 1.
Base.@propagate_inbounds @inline function set_preconditioner!(D, λmaxV, diagonal, row_sum, i, j)
    if diagonal > zero(diagonal)
        D[i, j] = diagonal
        λmaxV[i, j] = row_sum / diagonal
    elseif iszero(diagonal)
        D[i, j] = one(eltype(D))
        λmaxV[i, j] = one(eltype(λmaxV))
    else
        D[i, j] = convert(eltype(D), NaN)
        λmaxV[i, j] = convert(eltype(λmaxV), NaN)
    end
    return nothing
end

# ϕ-weighted viscoelastic combine for the preconditioner row. Any G·dt that is not a positive
# modulus falls back to the elastic-free combine ϕ·η: a degenerate phase-ratio sample makes the
# shear-modulus lookup 0 or NaN at cells ϕ still marks valid, and the row must stay finite.
# G·dt = Inf (no elasticity) keeps its usual meaning through inv(Inf) = 0.
@inline function ϕ_weighted_harmonic(ϕij, ηij, Gij, dt)
    iszero(ϕij) && return zero(ηij)
    Gdt = Gij * dt
    invGdt = Gdt > 0 ? inv(Gdt) : zero(ηij)
    return ϕij / (inv(ηij) + invGdt)
end

# The vertex stress of `compute_stress_DYREL!` uses the vertex viscosity `ηv` evaluated at the
# vertices, so the bound samples `ηv` too for the preconditioner to describe the operator.
function Gershgorin_Stokes2D_SchurComplement!(Dx, Dy, λmaxVx, λmaxVy, η, ηv, γ_eff, phase_ratios, ϕ::JustRelax.RockRatio, rheology, di, dt, ρgy = nothing, θdt = dt; air_phase = 0)
    ni = size(η)
    # Fixed 256-thread blocks avoid heuristic rounding above the GPU kernel limit.
    @parallel (@idx ni) (cld(ni[1], 32), cld(ni[2], 8), 1) (32, 8, 1) _Gershgorin_Stokes2D_SchurComplement!(
        Dx,
        Dy,
        λmaxVx,
        λmaxVy,
        η,
        ηv,
        γ_eff,
        di.center,
        di.vertex,
        di.velocity,
        phase_ratios.vertex,
        phase_ratios.center,
        ϕ,
        air_phase,
        rheology,
        dt,
        ρgy,
        θdt,
    )
    return nothing
end

@parallel_indices (i, j) function _Gershgorin_Stokes2D_SchurComplement!(
        Dx, Dy, λmaxVx, λmaxVy, η, ηv, γ_eff, di_center, di_vertex, di_velocity,
        phase_vertex, phase_center, ϕ::JustRelax.RockRatio, air_phase, rheology, dt, ρgy, θdt
    )

    ni = size(η)

    phase = viscosity_phase_ratio(air_phase, phase_vertex[i + 1, j + 1])
    GN = fn_ratio(get_shear_modulus, rheology, phase)
    phase = viscosity_phase_ratio(air_phase, phase_vertex[i + 1, j])
    GS = fn_ratio(get_shear_modulus, rheology, phase)
    phase = viscosity_phase_ratio(air_phase, phase_center[i, j])
    GW = fn_ratio(get_shear_modulus, rheology, phase)


    ηN = ηv[i + 1, j + 1]
    ηS = ηv[i + 1, j]
    ηW = η[i, j]

    # Powell-Hestenes penalty coefficient using the same effective weighting as the
    # pressure update. `γ_eff` already compensates the center fraction in the weighted
    # continuity residual, so the preconditioner must not reintroduce a second fraction.
    γW = γ_eff[i, j] * ϕ.center[i, j]

    if i ≤ size(Dx, 1) && j ≤ size(Dx, 2)
        if isvalid_vx(ϕ, i + 1, j)
            # Hoist common parameters
            dx = @dx(di_center, i)
            dy = @dy(di_vertex, j)
            _dx = inv(dx)
            _dy = inv(dy)
            _dxdy = _dx * _dy
            c43 = 4 / 3
            c23 = 2 / 3

            # `Dx` reaches `i = ni[1]` only when x is periodic; that row is the seam face, whose
            # eastern cell is the first one. The vertex reads need no wrap -- `ni[1] + 1` is
            # already the seam plane of the vertex arrays.
            iE = wrap_next(i, ni[1])
            phase = viscosity_phase_ratio(air_phase, phase_center[iE, j])
            GE = fn_ratio(get_shear_modulus, rheology, phase)
            ηE = η[iE, j]
            γE = γ_eff[iE, j] * ϕ.center[iE, j]
            # effective viscoelastic viscosity, ϕ-weighted after the combine
            ηN = ϕ_weighted_harmonic(ϕ.vertex[i + 1, j + 1], ηN, GN, dt)
            ηS = ϕ_weighted_harmonic(ϕ.vertex[i + 1, j], ηS, GS, dt)
            ηW = ϕ_weighted_harmonic(ϕ.center[i, j], ηW, GW, dt)
            ηE = ϕ_weighted_harmonic(ϕ.center[iE, j], ηE, GE, dt)

            cN = ηN * _dy * inv(@dy(di_velocity[1], j + 1))
            cS = ηS * _dy * inv(@dy(di_velocity[1], j))
            cE = (γE + c43 * ηE) * _dx * inv(@dx(di_vertex, iE))
            cW = (γW + c43 * ηW) * _dx * inv(@dx(di_vertex, i))
            Dx_ij = cN + cS + cE + cW

            # compute Gershgorin entries
            Cxx = abs(cN) + abs(cS) + abs(cE) + abs(cW) + abs(Dx_ij)

            Cxy = abs((γE - c23 * ηE + ηN) * _dxdy) +
                abs((γE - c23 * ηE + ηS) * _dxdy) +
                abs((γW + ηN - c23 * ηW) * _dxdy) +
                abs((γW + ηS - c23 * ηW) * _dxdy)

            set_preconditioner!(Dx, λmaxVx, Dx_ij, Cxx + Cxy, i, j)
        else
            Dx[i, j] = one(eltype(Dx))
            λmaxVx[i, j] = one(eltype(λmaxVx))
        end
    end

    # ϕ-weighted viscosity coefficients at surrounding points
    GS = GW # reuse cached value
    phase = viscosity_phase_ratio(air_phase, phase_vertex[i, j + 1])
    GW = fn_ratio(get_shear_modulus, rheology, phase)
    GE = GN # reuse cached value

    ηS = η[i, j]
    ηW = ηv[i, j + 1]
    ηE = ηv[i + 1, j + 1]
    # Powell-Hestenes penalty coupling; γW already carries the ϕ.center[i, j] weights.
    γS = γW # reuse cached value

    if i ≤ size(Dy, 1) && j ≤ size(Dy, 2)
        if isvalid_vy(ϕ, i, j + 1)
            # Hoist common parameters
            dx = @dx(di_vertex, i)
            dy = @dy(di_center, j)
            _dx = inv(dx)
            _dy = inv(dy)
            _dxdy = _dx * _dy
            c43 = 4 / 3
            c23 = 2 / 3

            # Counterpart of `iE` in the Vx block: the northern cell of the y seam face is the
            # first one.
            jN = wrap_next(j, ni[2])
            phase = viscosity_phase_ratio(air_phase, phase_center[i, jN])
            GN = fn_ratio(get_shear_modulus, rheology, phase)

            ηN = η[i, jN]
            γN = γ_eff[i, jN] * ϕ.center[i, jN]
            # effective viscoelastic viscosity, ϕ-weighted after the combine (see Vx block)
            ηN = ϕ_weighted_harmonic(ϕ.center[i, jN], ηN, GN, dt)
            ηS = ϕ_weighted_harmonic(ϕ.center[i, j], ηS, GS, dt)
            ηW = ϕ_weighted_harmonic(ϕ.vertex[i, j + 1], ηW, GW, dt)
            ηE = ϕ_weighted_harmonic(ϕ.vertex[i + 1, j + 1], ηE, GE, dt)

            cE = ηE * _dx * inv(@dx(di_velocity[2], i + 1))
            cW = ηW * _dx * inv(@dx(di_velocity[2], i))
            cN = (γN + c43 * ηN) * _dy * inv(@dy(di_vertex, jN))
            cS = (γS + c43 * ηS) * _dy * inv(@dy(di_vertex, j))
            Dy_visc = cE + cW + cN + cS

            # Viscous+penalty diagonal augmented by the nonnegative ϕ-masked FSSA term, as above.
            Dy_ij = Dy_visc + fssa_diagonal_y(ρgy, i, j, _dy, θdt, ϕ)

            # compute Gershgorin entries
            Cyy = abs(cE) + abs(cW) + abs(cN) + abs(cS) +
                Dy_ij

            Cyx = abs((γN + ηE - c23 * ηN) * _dxdy) +
                abs((γN - c23 * ηN + ηW) * _dxdy) +
                abs((γS + ηE - c23 * ηS) * _dxdy) +
                abs((γS - c23 * ηS + ηW) * _dxdy)

            # `Dx` carries a row per cell exactly when x is periodic
            h_fs = fssa_row_sum_y(ρgy, i, j, di_center, θdt, ϕ, (size(Dx, 1) == ni[1], false))
            set_preconditioner!(Dy, λmaxVy, Dy_ij, Cyx + Cyy + h_fs, i, j)
        else
            Dy[i, j] = one(eltype(Dy))
            λmaxVy[i, j] = one(eltype(λmaxVy))
        end
    end

    return nothing
end

function Gershgorin_variational!(::Val{2}, dyrel, stokes, phases, ϕ, rheology, di, dt, ρg = nothing, θdt = dt; air_phase = 0)
    Gershgorin_Stokes2D_SchurComplement!(dyrel.Dx, dyrel.Dy, dyrel.λmaxVx, dyrel.λmaxVy, stokes.viscosity.η, stokes.viscosity.ηv, dyrel.γ_eff, phases, ϕ, rheology, di, dt, ρg, θdt; air_phase)
    # At a rank seam the outermost vertex viscosity is evaluated from the clamped local cells, so
    # the face rows next to it get a one-sided bound while the neighbor computes the same rows from the
    # full stencil. Take them from the neighbor; otherwise the two copies of a shared face relax
    # with different pseudo-time steps. Overlap-1 directions carry no halo and are skipped. A
    # single rank has no seam, and its arrays need not match the global grid it initialized.
    if ImplicitGlobalGrid.grid_is_initialized() && ImplicitGlobalGrid.global_grid().nprocs > 1 && !any(periodic_dims(stokes))
        update_halo!(dyrel.Dx, dyrel.Dy, dyrel.λmaxVx, dyrel.λmaxVy)
    end
    return nothing
end
