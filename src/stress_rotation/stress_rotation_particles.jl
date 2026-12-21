using StaticArrays

# Vorticity tensor

function compute_vorticity!(stokes::JustRelax.StokesArrays, _di, ni, ::Val{2})
    @parallel (@idx ni .+ 1) compute_vorticity!(
        stokes.ω.xy, @velocity(stokes)..., _di.velocity...
    )
    periodic = periodic_dims(stokes)
    vertex2center!(stokes.ω.xy_c, stokes.ω.xy; periodic_x = periodic[1], periodic_y = periodic[2])
    return nothing
end

function compute_vorticity!(stokes::JustRelax.StokesArrays, _di, ni, ::Val{3})
    @parallel (@idx ni .+ 1) compute_vorticity!(
        stokes.ω.yz, stokes.ω.xz, stokes.ω.xy, @velocity(stokes)..., _di.velocity...
    )
    # Cell-centered counterparts. The edge components each have their own shape, so anything
    # that needs the vorticity on one uniform layout — `rotate_stress!` interpolating onto
    # the particles, for one — reads these instead.
    @parallel (@idx ni) shear2center_kernel!(
        (stokes.ω.yz_c, stokes.ω.xz_c, stokes.ω.xy_c),
        (stokes.ω.yz, stokes.ω.xz, stokes.ω.xy),
    )
    return nothing
end

@parallel_indices (I...) function compute_vorticity!(ωxy, Vx, Vy, _di_vx, _di_vy)

    i, j = I
    _dx = @dx(_di_vy, i)
    _dy = @dy(_di_vx, j)

    Base.@propagate_inbounds @inline dx(A, I::Vararg{Int, 2}) = _d_xa(A, _dx, I...)
    Base.@propagate_inbounds @inline dy(A, I::Vararg{Int, 2}) = _d_ya(A, _dy, I...)

    @inbounds ωxy[I...] = 0.5 * (dx(Vy, I...) - dy(Vx, I...))

    return nothing
end

@parallel_indices (I...) function compute_vorticity!(
        ωyz, ωxz, ωxy, Vx, Vy, Vz, _di
    )
    _dx, _dy, _dz = @dxi(_di, I...)
    Base.@propagate_inbounds @inline dx(A) = _d_xa(A, _dx, I...)
    Base.@propagate_inbounds @inline dy(A) = _d_ya(A, _dy, I...)
    Base.@propagate_inbounds @inline dz(A) = _d_za(A, _dz, I...)

    if all(I .≤ size(ωyz))
        @inbounds ωyz[I...] = 0.5 * (dy(Vz) - dz(Vy))
    end
    if all(I .≤ size(ωxz))
        @inbounds ωxz[I...] = 0.5 * (dz(Vx) - dx(Vz))
    end
    if all(I .≤ size(ωxy))
        @inbounds ωxy[I...] = 0.5 * (dx(Vy) - dy(Vx))
    end

    return nothing
end

@parallel_indices (i, j, k) function compute_vorticity!(
        ωyz, ωxz, ωxy, Vx, Vy, Vz, _di_vx, _di_vy, _di_vz
    )
    I = (i, j, k)

    if all(I .≤ size(ωyz))
        _dy_vz = @dy(_di_vz, j)
        _dz_vy = @dz(_di_vy, k)
        ∂Vz∂y = _dy_vz * (Vz[i + 1, j + 1, k] - Vz[i + 1, j, k])
        ∂Vy∂z = _dz_vy * (Vy[i + 1, j, k + 1] - Vy[i + 1, j, k])
        @inbounds ωyz[I...] = 0.5 * (∂Vz∂y - ∂Vy∂z)
    end
    if all(I .≤ size(ωxz))
        _dz_vx = @dz(_di_vx, k)
        _dx_vz = @dx(_di_vz, i)
        ∂Vx∂z = _dz_vx * (Vx[i, j + 1, k + 1] - Vx[i, j + 1, k])
        ∂Vz∂x = _dx_vz * (Vz[i + 1, j + 1, k] - Vz[i, j + 1, k])
        @inbounds ωxz[I...] = 0.5 * (∂Vx∂z - ∂Vz∂x)
    end
    if all(I .≤ size(ωxy))
        _dx_vy = @dx(_di_vy, i)
        _dy_vx = @dy(_di_vx, j)
        ∂Vy∂x = _dx_vy * (Vy[i + 1, j, k + 1] - Vy[i, j, k + 1])
        ∂Vx∂y = _dy_vx * (Vx[i, j + 1, k + 1] - Vx[i, j, k + 1])
        @inbounds ωxy[I...] = 0.5 * (∂Vy∂x - ∂Vx∂y)
    end

    return nothing
end

## Stress Rotation on the particles

"""
    rotate_stress_particles!(τ::NTuple, ω::NTuple, particles::Particles, dt; method = :matrix)

Rotate the deviatoric stress carried by each active particle over `dt` with the local
vorticity, using GeoParams' elastic stress rotation. `τ` holds the stress components and
`ω` the vorticity components, as particle cell arrays. `method` is deprecated: it does not
select an algorithm and passing it emits a deprecation warning.
"""
function rotate_stress_particles!(
        τ::NTuple, ω::NTuple, particles::Particles, dt; method = nothing
    )
    warn_rotation_method(method)
    @parallel (@idx size(particles.index)) rotate_stress_particles_GeoParams!(
        τ..., ω..., particles.index, dt
    )
    return nothing
end

@parallel_indices (I...) function rotate_stress_particles_GeoParams!(
        xx, yy, xy, ω, index, dt
    )
    for ip in cellaxes(index)
        @index(index[ip, I...]) || continue # no particle in this location

        ω_xy = @inbounds @index ω[ip, I...]
        τ_xx = @inbounds @index xx[ip, I...]
        τ_yy = @inbounds @index yy[ip, I...]
        τ_xy = @inbounds @index xy[ip, I...]

        τ_rotated = GeoParams.rotate_elastic_stress2D(ω_xy, (τ_xx, τ_yy, τ_xy), dt)

        @inbounds @index xx[ip, I...] = τ_rotated[1]
        @inbounds @index yy[ip, I...] = τ_rotated[2]
        @inbounds @index xy[ip, I...] = τ_rotated[3]
    end

    return nothing
end

@parallel_indices (I...) function rotate_stress_particles_GeoParams!(
        xx, yy, zz, yz, xz, xy, ωyz, ωxz, ωxy, index, dt
    )
    for ip in cellaxes(index)
        @index(index[ip, I...]) || continue # no particle in this location

        ω_yz = @inbounds @index ωyz[ip, I...]
        ω_xz = @inbounds @index ωxz[ip, I...]
        ω_xy = @inbounds @index ωxy[ip, I...]
        τ_xx = @inbounds @index xx[ip, I...]
        τ_yy = @inbounds @index yy[ip, I...]
        τ_zz = @inbounds @index zz[ip, I...]
        τ_yz = @inbounds @index yz[ip, I...]
        τ_xz = @inbounds @index xz[ip, I...]
        τ_xy = @inbounds @index xy[ip, I...]

        # `rotate_elastic_stress3D` takes the full vorticity ∂vᵢ/∂xⱼ - ∂vⱼ/∂xᵢ, while the
        # particles carry the half components ½(∂vᵢ/∂xⱼ - ∂vⱼ/∂xᵢ)
        τ_rotated = GeoParams.rotate_elastic_stress3D(
            (2 * ω_yz, 2 * ω_xz, 2 * ω_xy), (τ_xx, τ_yy, τ_zz, τ_yz, τ_xz, τ_xy), dt
        )

        components = xx, yy, zz, yz, xz, xy
        Base.@nexprs 6 i -> begin
            @inline @inbounds @index components[i][ip, I...] = τ_rotated[i]
        end
    end

    return nothing
end

warn_rotation_method(::Nothing) = nothing
function warn_rotation_method(method)
    Base.depwarn(
        "the `method = $(repr(method))` keyword of `rotate_stress_particles!` is deprecated " *
            "and ignored: the GeoParams rotation is always used",
        :rotate_stress_particles!,
    )
    return nothing
end

# Interpolations between stress on the particles and the grid

"""
    stress2grid!(stokes, τ_particles::StressParticles, particles, ϕ = nothing)

Interpolate the particle stress in `τ_particles` back onto the old-stress fields
`stokes.τ_o`: normal components onto the cell centers, and shear components onto the
vertices in 2D or onto the cell centers and interior edges in 3D, matching where the stress
kernels read them from; 3D boundary edges keep their values. The cell-centered shear
components (`xy_c`, and `yz_c`, `xz_c` in 3D) are then set to the mean of the vertex or edge
old stress, as at the end of a Stokes solve; the `solve!` methods that take a single
`MaterialParams` instead copy the center shear stress they compute.
With a `ϕ::RockRatio`, the old shear stress at masked vertices or edges is set to zero first,
as the variational stress kernels take it.
Counterpart of [`rotate_stress!`](@ref), and the step that hands the rotated stress to the
next Stokes solve. The resulting grid stress is also kept in `τ_particles` as the reference
of the next FLIP update in `rotate_stress!`.
"""
function stress2grid!(
        stokes, τ_particles::JustRelax.StressParticles{backend}, particles, ϕ = nothing
    ) where {backend}
    stress2grid!(
        stokes,
        normal_stress(τ_particles)...,
        shear_stress(τ_particles)...,
        particles;
        ϕ,
    )
    # reference for the FLIP update in `rotate_stress!`
    foreach((ref, τ) -> ref .= τ, grid_stress(τ_particles), reference_stress(stokes.τ_o, τ_particles))
    return nothing
end

# Grid stress fields that `rotate_stress!` interpolates, in the order of `grid_stress`
@inline reference_stress(τ, ::JustRelax.StressParticles{B, 2}) where {B} = (τ.xx, τ.yy, τ.xy)
@inline reference_stress(τ, ::JustRelax.StressParticles{B, 3}) where {B} =
    (τ.xx, τ.yy, τ.zz, τ.yz_c, τ.xz_c, τ.xy_c)

function stress2grid!(stokes, pτxx, pτyy, pτxy, particles; ϕ = nothing)
    # normal components
    particle2centroid!(stokes.τ_o.xx, pτxx, particles; ghost_1 = false, ghost_2 = false, ghost_3 = false)
    particle2centroid!(stokes.τ_o.yy, pτyy, particles; ghost_1 = false, ghost_2 = false, ghost_3 = false)
    # shear components
    particle2grid!(stokes.τ_o.xy, pτxy, particles; ghost_1 = false, ghost_2 = false, ghost_3 = false)
    zero_masked_shear!(stokes.τ_o, ϕ)
    shear2center!(stokes.τ_o)

    return nothing
end

function stress2grid!(stokes, pτxx, pτyy, pτzz, pτyz, pτxz, pτxy, particles; ϕ = nothing)
    # normal components
    particle2centroid!(stokes.τ_o.xx, pτxx, particles; ghost_1 = false, ghost_2 = false, ghost_3 = false)
    particle2centroid!(stokes.τ_o.yy, pτyy, particles; ghost_1 = false, ghost_2 = false, ghost_3 = false)
    particle2centroid!(stokes.τ_o.zz, pτzz, particles; ghost_1 = false, ghost_2 = false, ghost_3 = false)
    # Shear components. Unlike 2D, where `τ.xy` sits on the vertices, the 3D shear
    # components are edge-centered and each carries its own shape — `yz` is
    # `(nx, ny + 1, nz + 1)`, `xz` is `(nx + 1, ny, nz + 1)`, `xy` is `(nx + 1, ny + 1, nz)`
    # — so `particle2grid!`, which writes a full `(nx + 1, ny + 1, nz + 1)` vertex array,
    # cannot fill them. Interpolate onto the cell centers, which the stress kernels read
    # through `@tensor_center(stokes.τ_o)`, and average those out onto the edges.
    particle2centroid!(stokes.τ_o.yz_c, pτyz, particles; ghost_1 = false, ghost_2 = false, ghost_3 = false)
    particle2centroid!(stokes.τ_o.xz_c, pτxz, particles; ghost_1 = false, ghost_2 = false, ghost_3 = false)
    particle2centroid!(stokes.τ_o.xy_c, pτxy, particles; ghost_1 = false, ghost_2 = false, ghost_3 = false)
    center2vertex!(
        stokes.τ_o.yz,
        stokes.τ_o.xz,
        stokes.τ_o.xy,
        stokes.τ_o.yz_c,
        stokes.τ_o.xz_c,
        stokes.τ_o.xy_c,
    )
    zero_masked_shear!(stokes.τ_o, ϕ)
    shear2center!(stokes.τ_o)

    return nothing
end

zero_masked_shear!(τ, ::Nothing) = nothing
function zero_masked_shear!(τ, ϕ::JustRelax.RockRatio)
    @parallel (@idx size(τ.xx) .+ 1) zero_masked_shear!(shear_components(τ), ϕ)
    return nothing
end

@parallel_indices (I...) function zero_masked_shear!(shear::NTuple{1}, ϕ)
    valid_stress(ϕ, Val(:vertex), I...) || (shear[1][I...] = zero(eltype(shear[1])))
    return nothing
end

@parallel_indices (I...) function zero_masked_shear!(shear::NTuple{3}, ϕ)
    yz, xz, xy = shear
    all(I .≤ size(yz)) && !valid_stress(ϕ, Val(:yz), I...) && (yz[I...] = zero(eltype(yz)))
    all(I .≤ size(xz)) && !valid_stress(ϕ, Val(:xz), I...) && (xz[I...] = zero(eltype(xz)))
    all(I .≤ size(xy)) && !valid_stress(ϕ, Val(:xy), I...) && (xy[I...] = zero(eltype(xy)))
    return nothing
end

"""
    rotate_stress!(τ_particles::StressParticles, stokes, particles, dt)

Update the particle stress with the change of the grid stress over the last Stokes solve,
then rotate it over `dt` with the vorticity of the current velocity field.

The update is FLIP: each particle receives `τ - τ_ref` interpolated to its position, where
`τ` is `stokes.τ` and `τ_ref` is the grid stress that [`stress2grid!`](@ref) last produced
from the particles. Stress variations below the grid scale stay on the particles instead of
being reset to the grid interpolant every step. `stokes.ω` must hold the vorticity of the
current velocity field. Use `stress2grid!` afterwards to map the rotated stress back onto
`stokes.τ_o`.
"""
function rotate_stress!(
        τ_particles::JustRelax.StressParticles{backend}, stokes, particles, dt
    ) where {backend}
    return rotate_stress!(
        unwrap(τ_particles)..., grid_stress(τ_particles), stokes, particles, dt
    )
end

function rotate_stress!(pτxx, pτyy, pτxy, pω, τ_ref::NTuple{3}, stokes, particles, dt)
    ref_xx, ref_yy, ref_xy = τ_ref
    # Stokes center fields have no particle ghost layers. `centroid2particle!` defaults to
    # ghosted fields in current JustPIC, which shifts the interpolation by one cell at the
    # physical boundaries (and reads past the upper edge). Keep stress and particle locations
    # aligned explicitly.
    centroid2particle_flip!(
        (pτxx, pτyy), (stokes.τ.xx, stokes.τ.yy), (ref_xx, ref_yy), particles; ghosted = false
    )
    grid2particle_flip!(pτxy, stokes.τ.xy, ref_xy, particles; ghost_1 = false, ghost_2 = false)
    # the vorticity is not history: take the current field
    grid2particle!(pω, stokes.ω.xy, particles; ghost_1 = false, ghost_2 = false)

    rotate_stress_particles!((pτxx, pτyy, pτxy), (pω,), particles, dt)

    return nothing
end

function rotate_stress!(
        pτxx, pτyy, pτzz, pτyz, pτxz, pτxy, pωyz, pωxz, pωxy, τ_ref::NTuple{6},
        stokes, particles, dt
    )
    # Shear components. `grid2particle!` indexes the field with the particle cell index and
    # reads both `F[i]` and `F[i+1]`, so it needs a full vertex extent in every dimension.
    # The 3D shear components are edge-centered and each is one element short in exactly one
    # dimension (`yz` in x, `xz` in y, `xy` in z), so they cannot be read that way. Use the
    # cell-centered counterparts, which the stress kernels keep up to date.
    centroid2particle_flip!(
        (pτxx, pτyy, pτzz, pτyz, pτxz, pτxy),
        (stokes.τ.xx, stokes.τ.yy, stokes.τ.zz, stokes.τ.yz_c, stokes.τ.xz_c, stokes.τ.xy_c),
        τ_ref,
        particles;
        ghosted = false,
    )
    # vorticity tensor, likewise edge-centered — `compute_vorticity!` fills these centers
    centroid2particle!(
        (pωyz, pωxz, pωxy), (stokes.ω.yz_c, stokes.ω.xz_c, stokes.ω.xy_c), particles;
        ghosted = false,
    )

    rotate_stress_particles!(
        (pτxx, pτyy, pτzz, pτyz, pτxz, pτxy), (pωyz, pωxz, pωxy), particles, dt
    )

    return nothing
end
