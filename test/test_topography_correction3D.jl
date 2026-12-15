push!(LOAD_PATH, "..")
@static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    using AMDGPU
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    using CUDA
end
using Test
using JustRelax, JustRelax.JustRelax3D

using ParallelStencil, ParallelStencil.FiniteDifferences3D
@static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    @init_parallel_stencil(AMDGPU, Float64, 3)
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    @init_parallel_stencil(CUDA, Float64, 3)
else
    @init_parallel_stencil(Threads, Float64, 3)
end

using JustPIC
const backend = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    AMDGPU.ROCBackend
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    CUDA.CUDABackend
else
    JustPIC.CPU
end

@parallel_indices (i, j, k) function init_phases!(phases, pz, index, z_surf, air_phase)
    for ip in cellaxes(phases)
        @index(index[ip, i, j, k]) || continue
        z = @index pz[ip, i, j, k]
        @index phases[ip, i, j, k] = z > z_surf ? Float64(air_phase) : 1.0
    end
    return nothing
end

@testset "update_phases_given_markersurface!" begin
    ni = 12, 10, 16
    li = 100.0e3, 80.0e3, 60.0e3
    origin = 0.0, 0.0, -li[3]
    grid = Geometry(ni, li; origin)
    xv, yv = Array(grid.xvi[1]), Array(grid.xvi[2])

    nxcell, max_xcell, min_xcell = 12, 24, 6
    xi_vel_cpu = map(x -> map(Array, x), grid.xi_vel)
    particles = init_particles(backend, nxcell, max_xcell, min_xcell, xi_vel_cpu...)
    pPhases, pT = init_cell_arrays(particles, Val(2))
    @views pT.data .= 1.0
    air_phase = 2

    z_surf = -0.2 * li[3]
    surf = init_marker_surface(backend, xv, yv, z_surf)
    @parallel (@idx size(particles.index)) init_phases!(
        pPhases, particles.coords[3], particles.index, z_surf, air_phase
    )

    # tilt the surface: rock ends up above it on one side and air below it on the other.
    # The surface interpolation reproduces a plane exactly.
    plane(x, y) = z_surf + 0.05 * (x - li[1] / 2) - 0.03 * (y - li[2] / 2)
    copyto!(surf.topo, [plane(x, y) for x in xv, y in yv])

    index0 = copy(to_cpu(particles.index))
    update_phases_given_markersurface!(
        pPhases, surf, particles, air_phase, (pT,)
    )

    index = to_cpu(particles.index)
    px, py, pz = to_cpu.(particles.coords)
    ph, T = to_cpu(pPhases), to_cpu(pT)
    stale, removed, removed_with_args = 0, 0, 0
    for k in 2:(size(index, 3) - 1), j in 2:(size(index, 2) - 1), i in 2:(size(index, 1) - 1)
        for ip in cellaxes(index)
            if @index(index[ip, i, j, k])
                above = @index(pz[ip, i, j, k]) > plane(@index(px[ip, i, j, k]), @index(py[ip, i, j, k]))
                ((@index(ph[ip, i, j, k]) == air_phase) != above) && (stale += 1)
            elseif @index(index0[ip, i, j, k])
                removed += 1
                isnan(@index(T[ip, i, j, k])) && (removed_with_args += 1)
            end
        end
    end
    @test stale == 0
    @test removed > 0
    @test removed_with_args == removed

    # a surface resolved differently from the particle grid is rejected
    coarse = init_marker_surface(backend, xv[1:2:end], yv[1:2:end], z_surf)
    @test_throws "the marker surface has" update_phases_given_markersurface!(
        pPhases, coarse, particles, air_phase
    )
end

@testset "surface matches JustPIC's cell triangulation" begin
    # one raised corner: from that corner to the cell center the triangulated surface is
    # linear, from 1 to 1/4, so it is 0.625 halfway (bilinear interpolation gives 0.5625)
    topo = [0.0 0.0; 0.0 1.0]
    xv = yv = [0.0, 1.0]
    cell = JustRelax.JustRelax3D._surface_cell(topo, xv, yv, 1, 1)
    @test JustRelax.JustRelax3D._is_above_surface(0.75, 0.75, 0.63, cell)
    @test !JustRelax.JustRelax3D._is_above_surface(0.75, 0.75, 0.62, cell)
    # the cell center carries the mean of the corners
    @test JustRelax.JustRelax3D._is_above_surface(0.5, 0.5, 0.26, cell)
    @test !JustRelax.JustRelax3D._is_above_surface(0.5, 0.5, 0.24, cell)
end
