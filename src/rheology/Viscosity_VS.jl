## ϕ-aware (variational, DYREL) 2D KERNELS
#
# `η` and `ηv` are computed at every cell and vertex, including those a `ϕ::RockRatio` masks out
# of the momentum equations: the vertex stress interpolates the four surrounding centers with
# `harm_clamped`, and at a free surface a vertex `isvalid_v` accepts routinely has masked-out
# centers among them. A harmonic mean is set by its smallest entry, so a stale value at one of
# those centers would set the interface viscosity.
#
# The air correction therefore goes through `viscosity_phase_ratio`, not `correct_phase_ratio`: an
# all-air cell keeps its own ratio, because the harmonic phase mean over an empty ratio is not
# finite and DYREL's ϕ-aware Gershgorin preconditioner reads `η`/`ηv` before its own validity
# check, where a non-finite entry would spread across the whole preconditioner row.
function compute_viscosity!(
        stokes::JustRelax.StokesArrays,
        phase_ratios,
        ϕ::JustRelax.RockRatio,
        args,
        rheology,
        cutoff;
        air_phase::Integer = 0,
        relaxation = 1.0e0,
    )
    compute_viscosity!(
        backend(stokes), stokes, relaxation, phase_ratios, ϕ, args, rheology, air_phase, cutoff, compute_viscosity_εII
    )
    return nothing
end

function update_viscosity_τII!(
        stokes::JustRelax.StokesArrays,
        phase_ratios,
        ϕ::JustRelax.RockRatio,
        args,
        rheology,
        cutoff;
        air_phase::Integer = 0,
        relaxation = 1.0e0,
    )
    compute_viscosity!(
        backend(stokes), stokes, relaxation, phase_ratios, ϕ, args, rheology, air_phase, cutoff, compute_viscosity_τII
    )
    return nothing
end

function compute_viscosity!(
        ::CPUBackendTrait,
        stokes::JustRelax.StokesArrays,
        ν,
        phase_ratios,
        ϕ::JustRelax.RockRatio,
        args,
        rheology,
        air_phase,
        cutoff,
        fn_viscosity::F
    ) where {F}
    _compute_viscosity!(stokes, ν, phase_ratios, ϕ, args, rheology, air_phase, cutoff, fn_viscosity)
    return nothing
end

function _compute_viscosity!(
        stokes::JustRelax.StokesArrays,
        ν,
        phase_ratios::JustPIC.PhaseRatios,
        ϕ::JustRelax.RockRatio,
        args,
        rheology,
        air_phase,
        cutoff,
        fn_viscosity::F
    ) where {F}
    if ndims(stokes.P) == 3
        return _compute_viscosity!(stokes, ν, phase_ratios, args, rheology, air_phase, cutoff, fn_viscosity)
    end
    ni = size(stokes.viscosity.η)
    # centered viscosity
    @parallel (@idx ni) compute_viscosity_kernel!(
        stokes.viscosity.η,
        ν,
        phase_ratios.center,
        select_tensor_center(stokes, fn_viscosity)...,
        args,
        rheology,
        air_phase,
        cutoff,
        fn_viscosity,
        local_viscosity_args,
        ϕ,
    )
    # vertex viscosity (2D only; 3D returns early above)
    @parallel (@idx ni .+ 1) compute_viscosity_kernel!(
        stokes.viscosity.ηv,
        ν,
        phase_ratios.vertex,
        select_tensor_vertex(stokes, fn_viscosity)...,
        args,
        rheology,
        air_phase,
        cutoff,
        fn_viscosity,
        local_viscosity_args_vertex,
        ϕ,
    )
    return nothing
end

# `ϕ` selects this method over the unmasked kernel above; the value itself is not read, because
# the viscosity is needed at every DOF (see the note above this block).
@parallel_indices (I...) function compute_viscosity_kernel!(
        η, ν, ratios_center, Axx, Ayy, Axyv, args, rheology, air_phase::Integer, cutoff, fn_viscosity::F1, fn_args::F2,
        ϕ::JustRelax.RockRatio,
    ) where {F1, F2}

    @inbounds begin
        A = Axx[I...], Ayy[I...], Axyv[I...]

        # we need strain rate not to be zero, otherwise we get NaNs
        AII_0 = allzero(A...) * eps()

        # argument fields at local index
        args_ij = fn_args(args, I...)

        # local phase ratio, with air dropped and the remainder renormalized; a cell holding
        # nothing but air keeps its own ratio, because the harmonic phase mean over an empty
        # ratio is not finite
        ratio_ij = viscosity_phase_ratio(air_phase, @cell(ratios_center[I...]))

        # compute second invariant of strain rate tensor
        Aij = AII_0 + A[1], -AII_0 + A[2], A[3]
        AII = second_invariant(Aij...)

        # compute and update stress viscosity
        ηi = compute_phase_viscosity(rheology, ratio_ij, AII, fn_viscosity, args_ij)
        ηi = clamp(continuation_log(ηi, η[I...], ν), cutoff...)
        η[I...] = ηi
    end

    return nothing
end

## STRAIN-RATE-BASED VISCOSITY (variational DYREL, `viscosity_update = :strain_rate`)
#
# Creep viscosity from the strain rate, partitioned among the creep laws and elasticity of each
# phase by `partitioned_creep_viscosity`, at the same points and with the same air handling as
# `update_viscosity_τII!`: cell centers and vertices in 2D, cell centers in 3D.
function update_viscosity_partitioned!(
        stokes::JustRelax.StokesArrays,
        phase_ratios,
        ϕ::JustRelax.RockRatio,
        args,
        rheology,
        cutoff,
        dt;
        air_phase::Integer = 0,
        relaxation = 1.0e0,
    )
    ni = size(stokes.viscosity.η)
    if length(ni) == 2
        @parallel (@idx ni) partitioned_viscosity_kernel!(
            stokes.viscosity.η, relaxation, phase_ratios.center,
            @strain_center(stokes), @tensor_center(stokes.τ_o), dt,
            args, rheology, air_phase, cutoff, local_viscosity_args,
        )
        @parallel (@idx ni .+ 1) partitioned_viscosity_kernel!(
            stokes.viscosity.ηv, relaxation, phase_ratios.vertex,
            @tensor_vertex(stokes.ε), @tensor_vertex(stokes.τ_o), dt,
            args, rheology, air_phase, cutoff, local_viscosity_args_vertex,
        )
    else
        @parallel (@idx ni) partitioned_viscosity_kernel3D!(
            stokes.viscosity.η, relaxation, phase_ratios.center,
            @strain(stokes), @stress(stokes.τ_o), dt,
            args, rheology, air_phase, cutoff, local_viscosity_args,
        )
    end
    return nothing
end

@parallel_indices (I...) function partitioned_viscosity_kernel!(
        η, ν, ratios, ε, τ_o, dt, args, rheology, air_phase::Integer, cutoff, fn_args::F
    ) where {F}
    @inbounds begin
        εij = map(A -> A[I...], ε)
        τij_o = map(A -> A[I...], τ_o)
        ratio_ij = viscosity_phase_ratio(air_phase, @cell(ratios[I...]))
        ηi = compute_phase_viscosity(rheology, ratio_ij, (εij, τij_o, dt), partitioned_creep_viscosity, fn_args(args, I...))
        η[I...] = clamp(continuation_log(ηi, η[I...], ν), cutoff...)
    end
    return nothing
end

# 3D: normal components at the center; shear components averaged from the four edges around it
@parallel_indices (I...) function partitioned_viscosity_kernel3D!(
        η, ν, ratios, ε, τ_o, dt, args, rheology, air_phase::Integer, cutoff, fn_args::F
    ) where {F}
    Base.@propagate_inbounds @inline at_center(A, gather) = sum(gather(A, I...)) / 4
    Base.@propagate_inbounds @inline center_tensor(A) = (
        A[1][I...], A[2][I...], A[3][I...],
        at_center(A[4], _gather_yz), at_center(A[5], _gather_xz), at_center(A[6], _gather_xy),
    )
    @inbounds begin
        εij = center_tensor(ε)
        τij_o = center_tensor(τ_o)
        ratio_ij = viscosity_phase_ratio(air_phase, @cell(ratios[I...]))
        ηi = compute_phase_viscosity(rheology, ratio_ij, (εij, τij_o, dt), partitioned_creep_viscosity, fn_args(args, I...))
        η[I...] = clamp(continuation_log(ηi, η[I...], ν), cutoff...)
    end
    return nothing
end
