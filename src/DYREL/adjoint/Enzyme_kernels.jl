using Enzyme

## ENZYME WRAPPERS FOR THE VARIATIONAL (RockRatio ϕ) DYREL KERNELS
#
# Reverse-mode counterparts of the masked kernels used by `_solve_VariationalDYREL!`
# (solver_VS.jl). `ϕ::JustRelax.RockRatio` is always `Enzyme.Const`: the rock ratio, the
# validity masks derived from it and the marker chain are frozen during a step's adjoint.
# Rows and cells the forward kernels mask out write constants, so their reverse seeds are
# dropped by the differentiation itself; masking of the adjoint unknowns is left to the caller.
# 2D only, like the variational DYREL solver.

"""
    enzyme_compute_∇V_strain_rate_RP!(
        stokes, adjoint, dyrel, rheology, phase_ratios, ϕ::RockRatio, _di, ni, dt, args;
        do_strain_rate=true, air_phase=0,
    )

`adjoint.ε` and `adjoint.R.RP` seed the strain-rate and pressure-residual outputs of the masked
kernel. The resulting reverse-mode derivatives accumulate
in `adjoint.V` and `adjoint.P`. The rock-fraction scaling of the continuity residual is
differentiated along with it.
"""
function enzyme_compute_∇V_strain_rate_RP!(
        stokes,
        adjoint,
        dyrel,
        rheology,
        phase_ratios,
        ϕ::JustRelax.RockRatio,
        _di,
        ni,
        dt,
        args;
        do_strain_rate = true,
        air_phase::Integer = 0,
    )
    ΔT = haskey(args, :ΔT) ? args.ΔT : nothing
    melt_fraction = haskey(args, :melt_fraction) ? args.melt_fraction : nothing

    enzyme_reverse_pointwise!(
        compute_∇V_strain_rate_RP_point!,
        ni .+ 1,
        (
            stokes.ε.xx => adjoint.ε.xx,
            stokes.ε.yy => adjoint.ε.yy,
            stokes.ε.xy => adjoint.ε.xy,
            stokes.V.Vx => adjoint.V.Vx,
            stokes.V.Vy => adjoint.V.Vy,
            stokes.R.RP => adjoint.R.RP,
            stokes.P => adjoint.P,
            stokes.P0 => nothing,
            stokes.Q => nothing,
            dyrel.ηb => nothing,
            ϕ => nothing,
            _di.vertex => nothing,
            _di.velocity[1] => nothing,
            _di.velocity[2] => nothing,
            rheology => nothing,
            phase_ratios.center => nothing,
            air_phase => nothing,
            ΔT => nothing,
            melt_fraction => nothing,
            dt => nothing,
            do_strain_rate => nothing,
        ),
    )
    return nothing
end

"""
    enzyme_compute_PH_residual_V!(stokes, adjoint, ρg, ϕ::RockRatio, _di, ni; free_surface_dt=0)

Differentiate the masked Powell–Hestenes momentum residual, including the ϕ-weighted
free-surface stabilization term (`free_surface_dt = dt * free_surface`; `0` disables it).
`adjoint.R.Rx` and `adjoint.R.Ry` seed the residual outputs. The resulting reverse-mode
derivatives accumulate in `adjoint.V`, `adjoint.P`, `adjoint.τ`, `adjoint.dρgx`, and
`adjoint.ρ`.

Only this momentum-residual function is differentiated with Enzyme. The transpose of the
Schur-complement correction is applied separately by `adjoint_schur_correction!`.
enzyme_compute_PH_residual_V! is also used in the gradient calculation after the adjoint solve.
"""
function enzyme_compute_PH_residual_V!(
        stokes, adjoint, ρg, ϕ::JustRelax.RockRatio, _di, ni; free_surface_dt = 0
    )
    enzyme_reverse_pointwise!(
        compute_PH_residual_V_point!,
        ni,
        (
            stokes.R.Rx => adjoint.R.Rx,
            stokes.R.Ry => adjoint.R.Ry,
            stokes.V.Vx => adjoint.V.Vx,
            stokes.V.Vy => adjoint.V.Vy,
            stokes.P => adjoint.P,
            stokes.ΔPψ => adjoint.θ,
            stokes.τ.xx => adjoint.τ.xx,
            stokes.τ.yy => adjoint.τ.yy,
            stokes.τ.xy => adjoint.τ.xy,
            ρg[1] => adjoint.dρgx,
            ρg[2] => adjoint.ρ,
            ϕ => nothing,
            _di.center => nothing,
            _di.vertex => nothing,
            free_surface_dt => nothing,
            # no interior Dirichlet velocities in the adjoint (see `check_adjoint_support`)
            JustRelax.parse_velocity_dirichlet((;), Val(2)) => nothing,
        ),
    )
    return nothing
end

"""
    enzyme_compute_PH_residual_V!(
        stokes, adjoint, ρg, ϕ::RockRatio, _di, ni, rheology, phases, args;
        free_surface_dt=0, air_phase=0,
    )

`adjoint.R.Rx` and `adjoint.R.Ry` seed the masked momentum-residual outputs. The resulting
reverse-mode derivatives accumulate in `adjoint.V`, `adjoint.P`, `adjoint.τ`,
`adjoint.dρgx`, and `adjoint.ρ`; the buoyancy derivative is additionally propagated through
the pressure-dependent density into `adjoint.P`. `air_phase` must match the forward
`update_ρg!` call, which drops that phase from the density average. The adjoint solver requires
`args.P === stokes.P`.
"""
function enzyme_compute_PH_residual_V!(
        stokes, adjoint, ρg, ϕ::JustRelax.RockRatio, _di, ni, rheology, phases, args;
        free_surface_dt = 0, air_phase::Integer = 0,
        ρg_tangent = buoyancy_pressure_tangent(ρg, phases, rheology, args, ni; air_phase),
    )
    zero_buoyancy_adjoint!(adjoint)
    enzyme_compute_PH_residual_V!(stokes, adjoint, ρg, ϕ, _di, ni; free_surface_dt)
    apply_buoyancy_tangent!(adjoint, ρg_tangent)
    return nothing
end

"""
    enzyme_compute_stress_DYREL!(
        stokes, adjoint, rheology, phase_ratios, ϕ::RockRatio, λ_relaxation, dt, args,
    )

Differentiate the masked variational DYREL stress kernel. `adjoint.τ` and `adjoint.θ` seed the
stress and plastic-pressure-correction outputs; reverse-mode derivatives accumulate in
`adjoint.ε`, `adjoint.P`, and `adjoint.viscosity.η`.

A center stress reads the center viscosity `η`, a vertex stress the vertex viscosity `ηv`,
which the forward solver evaluates at the vertex. Reversing the stress kernel therefore fills
`adjoint.viscosity.η` and `adjoint.viscosity.ηv` independently.

For nonlinear viscosity, `enzyme_compute_variational_stress_DYREL!` first forms the implicit
viscosity seeds η̄ = (∂τ/∂η)ᵀ τ̄ / (1 − F) at centers and vertices and adds (∂η/∂τ)ᵀ η̄ to the
stress seeds, from local derivatives computed once per adjoint solve
(`implicit_viscosity_scratch`). It then reverses the stress kernel with the corrected stress
seeds.
"""
function enzyme_compute_stress_DYREL!(
        stokes, adjoint, rheology, phase_ratios, ϕ::JustRelax.RockRatio, λ_relaxation, dt,
        args = (;); air_phase::Integer = 0,
    )
    enzyme_reverse_stress_DYREL!(
        stokes, rheology, phase_ratios, ϕ, λ_relaxation, dt, args;
        τ_bar = (adjoint.τ.xx, adjoint.τ.yy, adjoint.τ.xy_c),
        τv_bar = (adjoint.τ.xx_v, adjoint.τ.yy_v, adjoint.τ.xy),
        τII_bar = adjoint.τ.II,
        ε_bar = (adjoint.ε.xx, adjoint.ε.yy, adjoint.ε.xy),
        P_bar = read_only(rheology, adjoint.P),
        η_bar = read_only(rheology, adjoint.viscosity.η),
        ηv_bar = read_only(rheology, adjoint.viscosity.ηv),
        θ_bar = adjoint.θ, air_phase,
    )
    return nothing
end

# Select the same linear or implicit nonlinear constitutive pullback as the forward solve.
# Nonlinear solves allocate `constitutive_scratch`; linear solves pass `nothing`.
function enzyme_compute_stress_DYREL!(
        stokes, adjoint, rheology, phase_ratios, ϕ::JustRelax.RockRatio, λ_relaxation, dt,
        args, viscosity_cutoff, constitutive_scratch; air_phase::Integer = 0,
        stress_law = rheology,
    )
    fill!(adjoint.viscosity.η, 0)
    fill!(adjoint.viscosity.ηv, 0)
    if isnothing(constitutive_scratch)
        enzyme_compute_stress_DYREL!(
            stokes, adjoint, stress_law, phase_ratios, ϕ, λ_relaxation, dt, args; air_phase,
        )
    else
        enzyme_compute_variational_stress_DYREL!(
            constitutive_scratch, stokes, adjoint, rheology, phase_ratios, ϕ,
            λ_relaxation, dt, args, viscosity_cutoff; air_phase, stress_law,
        )
    end
    return nothing
end

function enzyme_reverse_stress_DYREL!(
        stokes, rheology, phase_ratios, ϕ::JustRelax.RockRatio, λ_relaxation, dt, args;
        τ_bar = nothing, τv_bar = nothing, τII_bar = nothing, ε_bar = nothing,
        P_bar = nothing, η_bar = nothing, ηv_bar = nothing, θ_bar = nothing,
        air_phase::Integer = 0,
    )
    enzyme_reverse_pointwise!(
        compute_stress_DYREL_point!,
        size(phase_ratios.vertex),
        stress_point_args(
            stokes, rheology, phase_ratios, ϕ, λ_relaxation, dt, args;
            τ = τ_bar, τ_v = τv_bar, τII = τII_bar, ε = ε_bar, P = P_bar, η = η_bar,
            ηv = ηv_bar, ΔPψ = θ_bar, air_phase,
        ),
    )
    return nothing
end

# The arguments of `compute_stress_DYREL_point!` as `x => dx` pairs: `dx` is the given shadow
# or tangent of `x`, and `nothing` keeps `x` constant.
stress_point_args(
    stokes, rheology, phase_ratios, ϕ, λ_relaxation, dt, args;
    τ = nothing, τ_v = nothing, τII = nothing, ε = nothing, P = nothing, η = nothing,
    ηv = nothing, ΔPψ = nothing, rheology_bar = nothing, air_phase::Integer = 0,
) = (
    (stokes.τ.xx, stokes.τ.yy, stokes.τ.xy_c) => τ,
    (stokes.τ.xx_v, stokes.τ.yy_v, stokes.τ.xy) => τ_v,
    (stokes.τ_o.xx, stokes.τ_o.yy, stokes.τ_o.xy_c) => nothing,
    (stokes.τ_o.xx_v, stokes.τ_o.yy_v, stokes.τ_o.xy) => nothing,
    stokes.τ.II => τII,
    (stokes.ε.xx, stokes.ε.yy, stokes.ε.xy) => ε,
    (stokes.ε_pl.xx, stokes.ε_pl.yy, stokes.ε_pl.xy) => nothing,
    stokes.EII_pl => nothing,
    stokes.ε_vol_pl => nothing,
    stokes.P => P,
    fluid_pressure(args, stokes.P) => nothing,
    stokes.λ => nothing,
    stokes.λv => nothing,
    stokes.viscosity.η => η,
    stokes.viscosity.ηv => ηv,
    stokes.viscosity.η_vep => nothing,
    stokes.ΔPψ => ΔPψ,
    ϕ => nothing,
    air_phase => nothing,
    nothing => nothing, # viscosity_update: the stress pass updates no viscosity
    rheology => rheology_bar,
    phase_ratios.center => nothing,
    phase_ratios.vertex => nothing,
    λ_relaxation => nothing,
    dt => nothing,
    periodic_dims(stokes) => nothing,
    Val(true) => nothing, # diagnostics: the adjoint reads every output
)

"""
    LocalTangent(rheology, out_center, out_vertex, J_center, J_vertex)

The local stress update of the variational stress kernel (`local_stress`), linearized at the
frozen forward state and passed in place of the rheology. `J_center` and `J_vertex` hold the
Enzyme Jacobian of `compute_local_stress` with respect to (εxx, εyy, εxy, η, P), for the
outputs selected by `tangent_rows`. With a `rheology`, the local update records that Jacobian
(`local_tangent`); without one (`nothing`), it returns the stored outputs plus the Jacobian
times the input change, so reversing the stress kernel no longer reverses the return mapping.
Both return the stored outputs `out_center` and `out_vertex` (the forward fields), which the
stress kernel writes back unchanged.
"""
struct LocalTangent{R, C, V, A, B}
    rheology::R
    out_center::C
    out_vertex::V
    J_center::A
    J_vertex::B
end
Adapt.@adapt_structure LocalTangent

# Jacobian row of each of the 11 outputs of `compute_local_stress`; 0 for the outputs the
# adjoint holds constant. Centers: τxx, τyy, τxy, τII, ΔPψ; vertices: τxx, τyy, τxy.
@inline tangent_rows(::Val{:center}) = (1, 2, 3, 0, 0, 0, 4, 0, 5, 0, 0)
@inline tangent_rows(::Val{:vertex}) = (1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0)
@inline tangent_fields(t::LocalTangent, ::Val{:center}) = t.out_center, t.J_center
@inline tangent_fields(t::LocalTangent, ::Val{:vertex}) = t.out_vertex, t.J_vertex
@inline stored_output(A, I, z) = @inbounds A[I...]
@inline stored_output(::Nothing, I, z) = z

@inline local_stress_of(x, τij_o, λ, λ_relaxation, rheology, ratio, dt, EII, Pf) =
    compute_local_stress((x[1], x[2], x[3]), τij_o, x[4], x[5], λ, λ_relaxation, rheology, ratio, dt, EII, Pf)

@inline function local_stress(
        t::LocalTangent, location, I, εij, τij_o, η, P, λ, λ_relaxation, ratio, dt, EII, Pf,
    )
    out, J = tangent_fields(t, location)
    x = (εij..., η, P)
    # One seed per call: batched forward mode does not compile in CUDA kernels.
    dy = ntuple(
        k -> Enzyme.autodiff_deferred(
            Enzyme.Forward, Enzyme.Const(local_stress_of), Enzyme.Duplicated,
            Enzyme.Duplicated(x, ntuple(j -> oftype(η, j == k), Val(5))),
            map(Enzyme.Const, (τij_o, λ, λ_relaxation, t.rheology, ratio, dt, EII, Pf))...,
        )[1], Val(5)
    )
    rows = tangent_rows(location)
    Base.@nexprs 11 o -> if rows[o] > 0
        Base.@nexprs 5 k -> @inbounds J[5 * (rows[o] - 1) + k, I...] = dy[k][o]
    end
    return ntuple(o -> stored_output(out[o], I, zero(η)), Val(11))
end

@inline function local_stress(
        t::LocalTangent{Nothing}, location, I, εij, τij_o, η, P, λ, λ_relaxation, ratio, dt, EII, Pf,
    )
    out, J = tangent_fields(t, location)
    x = (εij..., η, P)
    δx = x .- frozen(x) # zero, with derivative one
    rows = tangent_rows(location)
    return Base.@ntuple 11 o -> linear_row(stored_output(out[o], I, zero(η)), J, I, δx, rows[o])
end

# `y` plus row `r` of the stored Jacobian times `δx`; `r = 0` keeps `y`.
@inline linear_row(y, J, I, δx, r) = iszero(r) ? y : @inbounds y +
    J[5r - 4, I...] * δx[1] + J[5r - 3, I...] * δx[2] + J[5r - 2, I...] * δx[3] +
    J[5r - 1, I...] * δx[4] + J[5r, I...] * δx[5]

# `x` without derivative. `detach` (`ignore_derivatives`) fails to compile in this pullback.
@noinline frozen(x) = x
EnzymeRules.inactive(::typeof(frozen), args...) = nothing

"""
    local_tangent(stokes, rheology, phase_ratios, ϕ, λ_relaxation, dt, args; air_phase = 0)

Record the Jacobian of the local stress update at the frozen forward state, once per adjoint
solve, and return the `LocalTangent` that the stress pullback of every sweep uses in place of
`rheology`. The forward fields are left unchanged.
"""
function local_tangent(stokes, rheology, phase_ratios, ϕ::JustRelax.RockRatio, λ_relaxation, dt, args; air_phase::Integer = 0)
    out_center = (
        stokes.τ.xx, stokes.τ.yy, stokes.τ.xy_c, stokes.ε_pl.xx, stokes.ε_pl.yy, nothing,
        stokes.τ.II, stokes.λ, stokes.ΔPψ, stokes.viscosity.η_vep, stokes.ε_vol_pl,
    )
    out_vertex = (
        stokes.τ.xx_v, stokes.τ.yy_v, stokes.τ.xy, nothing, nothing, stokes.ε_pl.xy,
        nothing, stokes.λv, nothing, nothing, nothing,
    )
    J_center = similar(stokes.P, 25, size(stokes.P)...)
    J_vertex = similar(stokes.τ.xx_v, 15, size(stokes.τ.xx_v)...)
    # The recorder writes zeros to the outputs, restored afterwards: passing the output arrays
    # into it as well exceeds the 4 KiB kernel parameter limit of older GPUs (sm_52).
    outputs = filter(!isnothing, (out_center..., out_vertex...))
    saved = map(copy, outputs)
    recorder = LocalTangent(rheology, map(_ -> nothing, out_center), map(_ -> nothing, out_vertex), J_center, J_vertex)
    primals = map(first, stress_point_args(stokes, recorder, phase_ratios, ϕ, λ_relaxation, dt, args; air_phase))
    compile_pullback_serially!(compute_stress_DYREL_point!, primals, nothing, nothing, (1, 1), call_point!)
    @parallel (@idx size(phase_ratios.vertex)) call_point_kernel!(compute_stress_DYREL_point!, primals)
    foreach(copyto!, outputs, saved)
    return LocalTangent(nothing, out_center, out_vertex, J_center, J_vertex)
end

# The frozen pullback crashes with the read-only inputs η and P as `DuplicatedNoNeed`.
@inline read_only(::LocalTangent, A) = ReadOnlyShadow(A)
@inline read_only(rheology, A) = A

@inline call_point!(f, primals, _, _, i, j) = f(primals..., i, j)

@parallel_indices (i, j) function call_point_kernel!(f, primals)
    f(primals..., i, j)
    return nothing
end

"""
    implicit_viscosity_scratch(stokes, ϕ::JustRelax.RockRatio)

Storage of the implicit viscosity pullback of the variational DYREL adjoint, computed once per
adjoint solve and stress relaxation (`ensure_constitutive_tangent!`). Centers and vertices each
iterate their own viscosity on their own stress, so each has its own implicit seed.

- `s`: ∂(τxx, τyy, τxy, τII, ΔPψ)/∂η at centers, `s_v`: ∂(τxx, τyy, τxy)/∂ηv at vertices;
- `v`: ∂η/∂(τxx, τyy, τxy), `vP`: ∂η/∂P at centers, `vP_v`: ∂ηv/∂P at vertices, with P the
  pressure interpolated to the vertex;
- `vertex_args`: the viscosity arguments sampled at the vertices (`sample_vertex_viscosity_args`);
- `feedback`, `feedback_v`: F = (∂η/∂τ)(∂τ/∂η) at centers and vertices.

`η` and `ηv` receive the implicit viscosity seeds, which the material gradients reuse.
"""
function implicit_viscosity_scratch(stokes, ::JustRelax.RockRatio)
    center() = similar(stokes.viscosity.η)
    vertex() = similar(stokes.viscosity.ηv)
    return (;
        η_target = copy(stokes.viscosity.η),
        ηv_target = copy(stokes.viscosity.ηv),
        η = center(),
        ηv = vertex(),
        ηv_seed = vertex(),
        vP_v = vertex(),
        Pv = vertex(),
        vertex_args = Ref{Any}(nothing),
        feedback = center(),
        feedback_v = vertex(),
        feedback_λ = Ref{Any}(nothing),
        s = ntuple(_ -> center(), 5),
        s_v = ntuple(_ -> vertex(), 3),
        v = ntuple(_ -> center(), 3),
        vP = center(),
    )
end

# The viscosity arguments at the vertices, sampled once with the interpolation of the forward
# vertex viscosity (`vertex_viscosity_args`). The vertex viscosity pullbacks then index them as
# the center ones do: Enzyme cannot prove the activity of the interpolating closure.
function sample_vertex_viscosity_args(args, stokes)
    names = Tuple(unique((filter(!=(:T), keys(args))..., :T, :dt, :τII_old)))
    out = NamedTuple{names}(ntuple(_ -> similar(stokes.viscosity.ηv), length(names)))
    @parallel (@idx size(stokes.viscosity.ηv)) sample_vertex_args!(out, args, periodic_dims(stokes))
    return out
end

@parallel_indices (I...) function sample_vertex_args!(out, args, periodic)
    sampled = NamedTuple{keys(out)}(local_viscosity_args_vertex(args, periodic, I...))
    foreach((A, x) -> (@inbounds A[I...] = x), values(out), values(sampled))
    return nothing
end

@inline sampled_args(args, I::Vararg{Integer, N}) where {N} = map(A -> @inbounds(A[I...]), args)

# The arguments of the vertex viscosity evaluation `compute_viscosity_kernel_point!` as
# `x => dx` pairs, with the shadows `τ̄` of the vertex stresses and the sampled arguments.
vertex_viscosity_point_args(scratch, stokes, phase_ratios, args, rheology, cutoff, τ̄, η̄; air_phase) = (
    scratch.ηv_target => η̄,
    one(eltype(stokes.P)) => nothing,
    phase_ratios.vertex => nothing,
    stokes.τ.xx_v => τ̄[1],
    stokes.τ.yy_v => τ̄[2],
    stokes.τ.xy => τ̄[3],
    args => nothing,
    rheology => nothing,
    air_phase => nothing,
    cutoff => nothing,
    compute_viscosity_τII => nothing,
    sampled_args => nothing,
)

function enzyme_compute_variational_stress_DYREL!(
        scratch, stokes, adjoint, rheology, phase_ratios,
        ϕ::JustRelax.RockRatio, λ_relaxation, dt, args, cutoff;
        air_phase::Integer = 0, stress_law = rheology,
    )
    enzyme_prepare_variational_implicit_viscosity_τII!(
        scratch, stokes, adjoint, rheology, phase_ratios, ϕ,
        λ_relaxation, dt, args, cutoff; air_phase,
    )
    enzyme_compute_stress_DYREL!(
        stokes, adjoint, stress_law, phase_ratios, ϕ, λ_relaxation, dt, args; air_phase,
    )
    return nothing
end

function compute_constitutive_tangent!(
        scratch, stokes, rheology, phase_ratios, ϕ::JustRelax.RockRatio,
        λ_relaxation, dt, args, cutoff; air_phase::Integer = 0,
    )
    # ∂τ/∂η and ∂τ/∂ηv with unit viscosity tangents: a point reads only its own viscosity
    fill!(scratch.η, 1)
    fill!(scratch.ηv, 1)
    enzyme_forward_pointwise!(
        compute_stress_DYREL_point!,
        size(phase_ratios.vertex),
        stress_point_args(
            stokes, rheology, phase_ratios, ϕ, λ_relaxation, dt, args;
            τ = scratch.s[1:3], τ_v = scratch.s_v, τII = scratch.s[4], η = scratch.η,
            ηv = scratch.ηv, ΔPψ = scratch.s[5], air_phase,
        ),
    )
    viscosity_tangent!(
        scratch.v, scratch.vP, scratch.η_target, phase_ratios.center,
        (stokes.τ.xx, stokes.τ.yy, stokes.τ.xy_c), stokes, args, rheology, cutoff,
        local_viscosity_args; air_phase,
    )
    compute_viscosity_feedback!(scratch.feedback, scratch.v, scratch.s)
    scratch.vertex_args[] = sample_vertex_viscosity_args(args, stokes)
    vertex_viscosity_tangent!(
        scratch, stokes, phase_ratios, scratch.vertex_args[], rheology, cutoff,
        !isnothing(viscosity_pressure_adjoint(args, stokes, true)); air_phase,
    )
    scratch.feedback_λ[] = λ_relaxation
    return nothing
end

# F at the vertices, the derivative of ηv along the stress tangent s_v, and ∂ηv/∂P.
function vertex_viscosity_tangent!(
        scratch, stokes, phase_ratios, args_v, rheology, cutoff, pressure; air_phase,
    )
    fill!(scratch.feedback_v, 0)
    enzyme_forward_pointwise!(
        compute_viscosity_kernel_point!, size(scratch.ηv),
        vertex_viscosity_point_args(
            scratch, stokes, phase_ratios, args_v, rheology, cutoff, scratch.s_v,
            scratch.feedback_v; air_phase,
        ),
    )
    fill!(scratch.vP_v, 0)
    if pressure
        unit, null = fill!(similar(scratch.ηv), 1), fill!(similar(scratch.ηv), 0)
        point_args = vertex_viscosity_point_args(
            scratch, stokes, phase_ratios, args_v, rheology, cutoff, (null, null, null),
            scratch.vP_v; air_phase,
        )
        enzyme_forward_pointwise!(
            compute_viscosity_pressure_point!, size(scratch.ηv),
            (point_args[1:6]..., args_v.P => unit, merge(args_v, (; P = nothing)) => nothing, point_args[8:end]...),
        )
    end
    return nothing
end

# The outer and inner iterations may use different stress relaxations; recompute only then.
function ensure_constitutive_tangent!(
        scratch, stokes, rheology, phase_ratios, ϕ::JustRelax.RockRatio,
        λ_relaxation, dt, args, cutoff; air_phase::Integer = 0,
    )
    isequal(scratch.feedback_λ[], λ_relaxation) || compute_constitutive_tangent!(
        scratch, stokes, rheology, phase_ratios, ϕ, λ_relaxation, dt, args, cutoff;
        air_phase,
    )
    return nothing
end

# The implicit viscosity seed divides by 1 − F, and the forward viscosity iteration converges
# only for F < 1: refuse a state where that fails anywhere.
function check_viscosity_feedback!(
        scratch, stokes, rheology, phase_ratios, ϕ::JustRelax.RockRatio,
        λ_relaxation, dt, args, cutoff; air_phase::Integer = 0,
    )
    ensure_constitutive_tangent!(
        scratch, stokes, rheology, phase_ratios, ϕ,
        λ_relaxation, dt, args, cutoff; air_phase,
    )
    feedback_max = max(maximum_mpi(scratch.feedback), maximum_mpi(scratch.feedback_v))
    isfinite(feedback_max) && feedback_max < 1 || error(
        "The nonlinear constitutive tangent is singular or unstable: maximum feedback = $feedback_max"
    )
    return nothing
end

# Form the corrected stress seeds and the implicit viscosity seeds, which the material
# gradients reuse. The final reverse through the stress kernel is done by the caller.
function enzyme_prepare_variational_implicit_viscosity_τII!(
        scratch, stokes, adjoint, rheology, phase_ratios,
        ϕ::JustRelax.RockRatio, λ_relaxation, dt, args, cutoff;
        air_phase::Integer = 0,
    )
    ensure_constitutive_tangent!(
        scratch, stokes, rheology, phase_ratios, ϕ,
        λ_relaxation, dt, args, cutoff; air_phase,
    )
    τ̄ = (adjoint.τ.xx, adjoint.τ.yy, adjoint.τ.xy_c, adjoint.τ.II, adjoint.θ)
    @parallel (@idx size(scratch.η)) implicit_viscosity_seed!(
        scratch.η, τ̄, scratch.s, scratch.v, adjoint.P, scratch.vP, scratch.feedback,
    )
    # vertices: η̄v = (∂τ/∂ηv)ᵀ τ̄ / (1 − F), then τ̄ += (∂ηv/∂τ)ᵀ η̄v by reversing the vertex
    # viscosity, and P̄ += (∂ηv/∂P)ᵀ η̄v by reversing the interpolation of P to the vertex
    τ̄_v = (adjoint.τ.xx_v, adjoint.τ.yy_v, adjoint.τ.xy)
    @parallel (@idx size(scratch.ηv)) implicit_vertex_viscosity_seed!(
        scratch.ηv, τ̄_v, scratch.s_v, scratch.feedback_v,
    )
    copyto!(scratch.ηv_seed, scratch.ηv)
    reverse_vertex_viscosity!(
        scratch, stokes, phase_ratios, scratch.vertex_args[], rheology, cutoff, τ̄_v; air_phase,
    )
    P̄ = viscosity_pressure_adjoint(args, stokes, adjoint.P)
    if !isnothing(P̄)
        @. scratch.ηv_seed = scratch.vP_v * scratch.ηv
        enzyme_reverse_pointwise!(
            vertex_pressure_point!, size(scratch.ηv),
            (scratch.Pv => scratch.ηv_seed, stokes.P => P̄, periodic_dims(stokes) => nothing),
        )
    end
    return nothing
end

# The buoyancy adjoints collect the residual's ρg seeds, so they start from zero on every pass.
zero_buoyancy_adjoint!(adjoint) = foreach(A -> fill!(A, 0.0), (adjoint.dρgx, adjoint.ρ))

"""
    enzyme_compute_ρg!(ρg, adjoint, phases, rheology, args, ni; air_phase=0)

Differentiate the same pointwise buoyancy function used by the forward solver.
`adjoint.dρgx` and `adjoint.ρ` seed the horizontal and vertical buoyancy outputs through
`DuplicatedNoNeed`. The resulting pressure derivative accumulates in `adjoint.P`, which is
annotated `Duplicated` as a temporary Enzyme workaround (see `ReadOnlyShadow`).
"""
function enzyme_compute_ρg!(
        ρg, adjoint, phases, rheology, args, ni; air_phase::Integer = 0
    )
    # the forward does not update ρg for a constant density (`update_ρg!`), so ρg(P) has no derivative
    isconstant(rheology) isa ConstantDensityTrait && return nothing
    args_without_P, P = split_pressure_arg(args)
    isnothing(P) && return nothing
    enzyme_reverse_pointwise!(
        compute_ρg_kernel_point!,
        ni,
        (
            ρg => (adjoint.dρgx, adjoint.ρ),
            phases.center => nothing,
            rheology => nothing,
            args_without_P => nothing,
            # Temporary: `Duplicated` instead of `DuplicatedNoNeed` (see `ReadOnlyShadow`).
            P => ReadOnlyShadow(adjoint.P),
            air_phase => nothing,
            ni => nothing,
        ),
    )
    return nothing
end

# ρg reads only the pressure of its own cell, so ∂ρg/∂P is diagonal, one value per cell and
# component, and fixed during an adjoint solve. Computed once by forward mode, a sweep applies
# it as P̄ += ∂ρg/∂P · ρ̄g instead of reversing the buoyancy kernel. `nothing` when ρg does not
# depend on P, as in `enzyme_compute_ρg!`.
function buoyancy_pressure_tangent(ρg, phases, rheology, args, ni; air_phase::Integer = 0)
    isconstant(rheology) isa ConstantDensityTrait && return nothing
    args_without_P, P = split_pressure_arg(args)
    isnothing(P) && return nothing
    tangent = map(A -> fill!(similar(A), 0), ρg)
    enzyme_forward_pointwise!(
        compute_ρg_kernel_point!,
        ni,
        (
            # a copy, so the forward ρg is not overwritten
            map(copy, ρg) => tangent,
            phases.center => nothing,
            rheology => nothing,
            args_without_P => nothing,
            P => fill!(similar(P), 1),
            air_phase => nothing,
            ni => nothing,
        ),
    )
    return tangent
end

apply_buoyancy_tangent!(adjoint, ::Nothing) = nothing
function apply_buoyancy_tangent!(adjoint, tangent)
    @. adjoint.P += tangent[1] * adjoint.dρgx + tangent[2] * adjoint.ρ
    return nothing
end

# The viscosity depends on the solved pressure only when `args.P` is `stokes.P`; any other
# pressure in `args` is a fixed input.
viscosity_pressure_adjoint(_, _, ::Nothing) = nothing
viscosity_pressure_adjoint(args, stokes, P_bar) =
    hasproperty(args, :P) && args.P === stokes.P ? P_bar : nothing

@inline function compute_viscosity_pressure_point!(
        η, ν, ratios, Axx, Ayy, Axyv, P, args, rheology, air_phase::Integer, cutoff,
        fn_viscosity::F1, fn_args::F2, I::Vararg{Integer, 2},
    ) where {F1, F2}
    compute_viscosity_kernel_point!(
        η, ν, ratios, Axx, Ayy, Axyv, merge(args, (; P)), rheology, air_phase, cutoff,
        fn_viscosity, fn_args, I...,
    )
    return nothing
end

# ∂η/∂τ and ∂η/∂P of one viscosity evaluation, by forward sweeps with unit tangents.
function viscosity_tangent!(
        v, vP, η_target, ratios, tensor, stokes, args, rheology, cutoff, fn_args;
        air_phase::Integer = 0,
    )
    unit, null = fill!(similar(tensor[1]), 1), fill!(similar(tensor[1]), 0)
    pressure = !isnothing(viscosity_pressure_adjoint(args, stokes, true))
    P_seed = fill!(similar(stokes.P), 0)
    for k in 1:4
        if k == 4
            fill!(vP, 0)
            pressure || break
            fill!(P_seed, 1)
        end
        tangent = k == 4 ? vP : v[k]
        # the point reads the previous viscosity, with a zero weight
        fill!(tangent, 0)
        seeds = ntuple(d -> d == k ? unit : null, 3)
        constant = (
            rheology => nothing, air_phase => nothing, cutoff => nothing,
            compute_viscosity_τII => nothing, fn_args => nothing,
        )
        point = (
            η_target => tangent, one(eltype(η_target)) => nothing, ratios => nothing,
            tensor[1] => seeds[1], tensor[2] => seeds[2], tensor[3] => seeds[3],
        )
        if pressure
            enzyme_forward_pointwise!(
                compute_viscosity_pressure_point!, size(η_target),
                (point..., args.P => P_seed, merge(args, (; P = nothing)) => nothing, constant...),
            )
        else
            enzyme_forward_pointwise!(
                compute_viscosity_kernel_point!, size(η_target),
                (point..., args => nothing, constant...),
            )
        end
    end
    return nothing
end

# F = (∂η/∂τ)(∂τ/∂η) through the stress components; τII and ΔPψ do not enter the viscosity.
function compute_viscosity_feedback!(F, v, s)
    @. F = v[1] * s[1] + v[2] * s[2] + v[3] * s[3]
    return nothing
end

# η̄ = (∂τ/∂η)ᵀ τ̄ / (1 − F), then τ̄ += (∂η/∂τ)ᵀ η̄ and P̄ += (∂η/∂P)ᵀ η̄, at one center.
@parallel_indices (I...) function implicit_viscosity_seed!(η̄, τ̄, s, v, P̄, vP, F)
    @inbounds begin
        seed = zero(eltype(η̄))
        for k in eachindex(s)
            seed += s[k][I...] * τ̄[k][I...]
        end
        seed /= 1 - F[I...]
        η̄[I...] = seed
        for k in eachindex(v)
            τ̄[k][I...] += v[k][I...] * seed
        end
        P̄[I...] += vP[I...] * seed
    end
    return nothing
end

function reverse_vertex_viscosity!(
        scratch, stokes, phase_ratios, args_v, rheology, cutoff, τ̄_v; air_phase,
    )
    enzyme_reverse_pointwise!(
        compute_viscosity_kernel_point!, size(scratch.ηv),
        vertex_viscosity_point_args(
            scratch, stokes, phase_ratios, args_v, rheology, cutoff, τ̄_v, scratch.ηv_seed;
            air_phase,
        ),
    )
    return nothing
end

# The pressure the vertex viscosity reads: P interpolated as in `vertex_viscosity_args`.
@inline function vertex_pressure_point!(Pv, P, periodic, I::Vararg{Integer, 2})
    @inbounds Pv[I...] = local_viscosity_args_vertex((; P), periodic, I...).P
    return nothing
end

# η̄v = (∂τ/∂ηv)ᵀ τ̄ / (1 − F) at one vertex.
@parallel_indices (I...) function implicit_vertex_viscosity_seed!(η̄, τ̄, s, F)
    @inbounds η̄[I...] = (s[1][I...] * τ̄[1][I...] + s[2][I...] * τ̄[2][I...] +
        s[3][I...] * τ̄[3][I...]) / (1 - F[I...])
    return nothing
end
