@static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    using AMDGPU
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    import CUDA
end
using Test
using Statistics
using GeoParams
using JustRelax, JustRelax.JustRelax2D, JustRelax.DataIO
import ImplicitGlobalGrid
import JustRelax.JustRelax2D:
    detect_args_size,
    _tuple,
    continuation_linear,
    continuation_log,
    assign!,
    mean_mpi,
    sum_mpi,
    norm_mpi,
    minimum_mpi,
    maximum_mpi,
    masked_count_mpi,
    masked_rms_mpi,
    owned_cells,
    free_count_mpi,
    stress_scale,
    continuity_velocity_scale,
    dyrel_inner_tolerance,
    stokes_error,
    viscosity_residual,
    residual_scales,
    velocity_unknowns

using ParallelStencil, ParallelStencil.FiniteDifferences2D
const backend = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    @init_parallel_stencil(AMDGPU, Float64, 2)
    JustRelax.AMDGPUBackend
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    @init_parallel_stencil(CUDA, Float64, 2)
    JustRelax.CUDABackend
else
    @init_parallel_stencil(Threads, Float64, 2)
    JustRelax.CPUBackend
end

using JustPIC
# Threads is the default backend,
# to run on a CUDA GPU load CUDA.jl (i.e. "using CUDA") at the beginning of the script,
# and to run on an AMD GPU load AMDGPU.jl (i.e. "using AMDGPU") at the beginning of the script.
const backend_JP = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    AMDGPU.ROCBackend
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    CUDA.CUDABackend
else
    JustPIC.CPU
end

@testset "Utils" begin
    @testset "utils.jl" begin
        # Set up mock data
        # Physical domain ------------------------------------
        ly = 1.0       # domain length in y
        lx = 1.0       # domain length in x
        nx, ny, nz = 4, 4, 4   # number of cells
        ni = nx, ny     # number of cells
        init_mpi = JustRelax.MPI.Initialized() ? false : true
        igg = IGG(init_global_grid(nx, ny, 1; init_MPI = init_mpi)...)
        li = lx, ly     # domain length in x- and y-
        di = @. li / ni # grid step in x- and -y
        origin = 0.0, -ly   # origin coordinates (15km f sticky air layer)
        grid = Geometry(ni, li; origin = origin)
        (; xci, xvi) = grid

        # 2D case
        dst = "test_Utils"
        stokes = StokesArrays(backend, ni)
        thermal = ThermalArrays(backend, ni)
        take(dst)
        @test isdir(dst)
        rm(dst; recursive = true)

        nxcell, max_xcell, min_xcell = 20, 32, 12
        particles = init_particles(backend_JP, nxcell, max_xcell, min_xcell, grid.xi_vel...)
        # temperature
        pT, pPhases = init_cell_arrays(particles, Val(2))
        time = 1.0
        dt = 0.1

        stokes.viscosity.η .= @fill(1.0)
        stokes.V.Vy .= @fill(10)
        thermal.T .= @fill(100)
        stokes.P .= @fill(100.0)
        (@view thermal.T[2:(end - 1), 2:(end - 1)]) .= @fill(100.0)

        # Utils
        args = (P = stokes.P, T = thermal.T)
        tuple_args = (args.P, args.T)
        @test detect_args_size(tuple_args) == (6, 6)

        @test _tuple(stokes.τ) === (stokes.τ.xx, stokes.τ.yy, stokes.τ.xy_c)
        @test _tuple(stokes.V) === (stokes.V.Vx, stokes.V.Vy)

        # multi_copy!/assign! kernels — CPU-only (these tuple-of-arrays kernels are
        # known not to compile on GPU backends)
        if backend === CPUBackend
            A = @zeros(ni...)
            @parallel (@idx ni) JustRelax2D.multi_copy!((A,), (stokes.P,))
            @test A == stokes.P

            A .= 0.0e0
            @parallel JustRelax2D.assign!(A, stokes.P)
            @test A == stokes.P
        end

        @test JustRelax2D.tupleize(1) === (1,)
        @test JustRelax2D.tupleize((1, 2)) === (1, 2)

        # StressParticles accessors (2D)
        sp = StressParticles(particles)
        @test sp isa JustRelax.StressParticles
        nrm = JustRelax.normal_stress(sp)
        shr = JustRelax.shear_stress(sp)
        vorticity = JustRelax.shear_vorticity(sp)
        @test length(nrm) == 2
        @test length(shr) == 1
        @test length(vorticity) == 1
        flat = JustRelax.unwrap(sp)
        @test length(flat) == 4
        @test flat[1] === nrm[1] && flat[2] === nrm[2]
        @test flat[3] === shr[1]
        @test flat[4] === vorticity[1]

        # Stokes
        @test JustRelax2D.@unpack(stokes.V) === (stokes.V.Vx, stokes.V.Vy, stokes.V.Vz)
        @test @velocity(stokes) === (stokes.V.Vx, stokes.V.Vy)
        @test @displacement(stokes) === (stokes.U.Ux, stokes.U.Uy)

        @test @strain(stokes) === (stokes.ε.xx, stokes.ε.yy, stokes.ε.xy)
        @test @strain_center(stokes) === (stokes.ε.xx, stokes.ε.yy, stokes.ε.xy_c)
        @test @strain_increment(stokes) === (stokes.Δε.xx, stokes.Δε.yy, stokes.Δε.xy)
        @test @plastic_strain(stokes) === (stokes.ε_pl.xx, stokes.ε_pl.yy, stokes.ε_pl.xy)
        @test @stress(stokes) === (stokes.τ.xx, stokes.τ.yy, stokes.τ.xy)
        @test @stress_center(stokes) === (stokes.τ.xx, stokes.τ.yy, stokes.τ.xy_c)
        @test @tensor(stokes.τ_o) === (stokes.τ_o.xx, stokes.τ_o.yy, stokes.τ_o.xy)
        @test @tensor_center(stokes.τ) === (stokes.τ.xx, stokes.τ.yy, stokes.τ.xy_c)
        @test @tensor_vertex(stokes.τ) === (stokes.τ.xx_v, stokes.τ.yy_v, stokes.τ.xy)
        @test @shear(stokes.τ) === (stokes.τ.xy)
        @test @normal(stokes.τ) === (stokes.τ.xx, stokes.τ.yy)
        @test @residuals(stokes.R) === (stokes.R.Rx, stokes.R.Ry)

        # Thermal
        @test @qT(thermal) === (thermal.qTx, thermal.qTy)
        @test @qT2(thermal) === (thermal.qTx2, thermal.qTy2)

        # other functions
        dt_diff = 0.1
        @test compute_dt(stokes, di, dt_diff, igg) === 0.022500000000000003
        @test compute_dt(stokes, di, dt_diff) === 0.022500000000000003
        @test compute_dt(stokes, di) ≈ 0.022500000000000003
        @test continuation_log(1.0, 0.8, 0.05) ≈ 0.8089757207980266
        @test continuation_log(0.3, 0.8, 1) === 0.3
        @test continuation_linear(1.0, 0.8, 0.05) === 0.81

        @testset "spacing macros" begin
            di_scalar_2d = (2.0, 3.0)
            @test JustRelax.@dx(di_scalar_2d, 1) == 2.0
            @test JustRelax.@dy(di_scalar_2d, 1) == 3.0
            @test JustRelax.@dxi(di_scalar_2d, 4, 2) == (2.0, 3.0)

            di_vector_2d = ([1.0, 1.5, 2.0, 2.5], [4.0, 4.5, 5.0, 5.5])
            @test JustRelax.@dx(di_vector_2d, 3) == 2.0
            @test JustRelax.@dy(di_vector_2d, 2) == 4.5
            @test JustRelax.@dxi(di_vector_2d, 4, 1) == (2.5, 4.0)

            _di_scalar_2d = inv.(di_scalar_2d)
            @test JustRelax.@dx(_di_scalar_2d, 2) == 0.5
            @test JustRelax.@dy(_di_scalar_2d, 2) == inv(3.0)
            @test JustRelax.@dxi(_di_scalar_2d, 2, 3) == (0.5, inv(3.0))
        end

        #MPI
        @test sum_mpi(stokes.viscosity.η) === 16.0
        @test mean_mpi(stokes.viscosity.η) === 1.0
        @test norm_mpi(stokes.viscosity.η) === 4.0
        @test minimum_mpi(stokes.viscosity.η) === 1.0
        @test maximum_mpi(stokes.viscosity.η) === 1.0
        # several arrays are reduced without materializing the mapped array
        η = stokes.viscosity.η
        @test sum_mpi(*, η, η) === 16.0
        @test maximum_mpi(/, η, η) === 1.0
        if backend === CPUBackend
            ηl = rand(64, 64)
            maximum_mpi(/, ηl, ηl)
            @test @allocated(maximum_mpi(/, ηl, ηl)) < sizeof(ηl) ÷ 4
        end

        # a uniform residual has the root-mean-square value of each entry; the entry outside the
        # trimmed mask does not count
        for (dims, trim) in (((5, 4), (1, 1)), ((5, 4, 6), (1, 1, 1)))
            R = fill(3.0, dims)
            R[1] = 1.0e3
            R = PTArray(backend)(R)
            mask = owned_cells(R, trim)
            n = masked_count_mpi(mask, "R")
            @test n == prod(dims .- 2 .* trim)
            @test masked_rms_mpi(mask, R, n) ≈ 3.0
            @test masked_rms_mpi(mask, R, PTArray(backend)(fill(2.0, dims)), n) ≈ 6.0
        end
        @test_throws "the norm of Rx includes no entries" masked_count_mpi(
            PTArray(backend)(zeros(Bool, 4, 4)), "Rx"
        )
        # a component whose every row is prescribed counts as a zero norm; an empty mask still throws
        full, free = PTArray(backend)(ones(Bool, 4, 4)), PTArray(backend)(zeros(Bool, 4, 4))
        @test free_count_mpi(full, free, "Rx") == 1
        @test_throws "the norm of Rx includes no entries" free_count_mpi(free, free, "Rx")

        # a velocity of 1e-10 m/s sets the continuity scale; only a field at rest falls to the floor
        @test continuity_velocity_scale(1.0e-10, 1.0e8, 1.0e5, 10.0, 1.0e22, 1.0e-6) == 1.0e-10
        @test 0 < continuity_velocity_scale(0.0, 1.0e8, 1.0e5, 10.0, 1.0e22, 1.0e-6) < 1.0e-16
        # a pressure update of half an ulp, the smallest that changes P = 1, reads below ϵ at any resolution
        for n in (32, 64, 512, 4096)
            pt = PTStokesCoeffs((1.0, 1.0), (1 / n, 1 / n))
            ∇V = eps() / 2 * pt.θ_dτ / pt.r
            @test ∇V / continuity_velocity_scale(0.0, 1.0, 1.0, n, 1.0, 1.0e-11) < 1.0e-11
        end
        @test_throws "the velocity scale of the residual check is NaN" continuity_velocity_scale(NaN, 1.0, 1.0, 10.0, 1.0, 1.0e-6)
        @test_throws "the stress scale of the residual check is NaN" stress_scale(NaN, 1.0, 10.0, 1.0e-6)
        # the inner tolerance follows the momentum error alone, floored at ϵ
        @test dyrel_inner_tolerance((1.0e-3, 2.0e-3), 0.1, 1.0e-8) ≈ 2.0e-4
        @test dyrel_inner_tolerance((0.0, 0.0), 0.1, 1.0e-8) == 1.0e-8

        # The guarantees of verification/JustRelax/Residuals.lean, on the production functions.
        @testset "residual norms and stopping tests" begin
            R = reshape(collect(-6.0:5.0), 4, 3)
            mask = R .> -4
            n = masked_count_mpi(mask, "R")
            to_device(A) = PTArray(backend)(A)
            rms(A, m = mask, k = n) = masked_rms_mpi(to_device(m), to_device(A), k)
            # rms_eq_zero_iff, rms_congr: entries outside the mask are never read
            @test rms(ifelse.(mask, 0.0, NaN)) == 0
            @test rms(ifelse.(mask, R, Inf)) == rms(R) > 0
            # rms_single: one defect of size a reads a/√n; rms_smul: homogeneous of degree one
            @test rms(ifelse.(R .== 0, 5.0, 0.0)) ≈ 5 / sqrt(n)
            @test rms(-1.0e9 .* R) ≈ 1.0e9 * rms(R)
            # sumSq_union_zero: rows prescribed to zero add nothing to the sum, and free_count_mpi
            # counts only the free rows
            free = mask .& (R .!= 5)
            Rd = ifelse.(free, R, 0.0)
            @test rms(Rd, mask, 1) == rms(Rd, free, 1)
            @test rms(Rd, free, free_count_mpi(to_device(mask), to_device(free), "R")) ≈
                sqrt(sum(abs2, R[free]) / count(free))
            # stressScale_homogeneous, velocityScale_homogeneous: a change of units moves the scales
            # with the units of stress and velocity (stress 1e6, length 1e3, time 3e13)
            for τ in (0.0, 1.0e7), P in (1.0e-3, 1.0e9), ϵ in (1.0e-10, 1.0e-4)
                @test stress_scale(1.0e6 * τ, 1.0e6 * P, 512.0, ϵ) ≈ 1.0e6 * stress_scale(τ, P, 512.0, ϵ)
                @test continuity_velocity_scale(1.0e3 / 3.0e13 * τ, 1.0e6 * P, 1.0e3, 512.0, 1.0e6 * 3.0e13, ϵ) ≈
                    1.0e3 / 3.0e13 * continuity_velocity_scale(τ, P, 1.0, 512.0, 1.0, ϵ)
            end
            # dyrel_eq_stokesError: APT's error is DYREL's componentwise maximum
            for RP in (0.5, 2.0) # the momentum term wins, then the continuity term
                @test stokes_error((1.0, 3.0, RP), 4.0, (8.0, 2.0)) == max(1.0 * 4 / 8, 3.0 * 4 / 8, RP * 4 / 2)
            end
            # viscRes_relaxed, viscRes_invariant: errη is the RMS of the unrelaxed log-defect in any unit
            L, ν = R ./ 3, 0.3
            η_old = exp.(R)
            η_new = exp.(log.(η_old) .+ ν .* L)
            all_points = to_device(trues(size(R)))
            @test viscosity_residual(to_device(η_new), to_device(η_old), ν, all_points) ≈ sqrt(sum(abs2, L) / length(L))
            @test viscosity_residual(to_device(η_new), to_device(η_old), ν, to_device(mask)) ≈
                sqrt(sum(abs2, L[mask]) / n)
            @test viscosity_residual(to_device(1.0e21 .* η_new), to_device(1.0e21 .* η_old), ν, all_points) ≈
                viscosity_residual(to_device(η_new), to_device(η_old), ν, all_points)
            # stressScale_homogeneous_of_ref: a pressure span of any size moves the stress scale
            # with the stress unit
            st = StokesArrays(backend, (4, 4))
            Vi = velocity_unknowns(@velocity(st), @residuals(st.R), 2)
            wP, wV = owned_cells(st.P), map(owned_cells, @residuals(st.R))
            scales(k) = begin
                st.P .= to_device(k .* reshape(1.0e-10 .* (1:16), 4, 4))
                st.τ.xx .= k * 1.0e-12
                residual_scales(st, Vi, wP, wV, 1.0, 4.0, 1.0e-8)
            end
            @test first(scales(1.0e6)) ≈ 1.0e6 * first(scales(1.0))
            # the stress scale is the largest stored component on the nodes the momentum residual
            # reads; the center invariant τII is not one of them
            st.P .= 0.0
            st.τ.xx .= 0.0
            st.τ.xy .= to_device(reshape(-(1.0:25.0), 5, 5))
            st.τ.II .= 1.0e6
            @test first(residual_scales(st, Vi, wP, wV, 1.0, 4.0, 1.0e-8)) == 25.0
            ϕ = RockRatio(backend, (4, 4))
            ϕ.vertex .= to_device(ifelse.(reshape(1:25, 5, 5) .< 25, 1.0, 0.0))
            @test first(residual_scales(st, Vi, wP, wV, 1.0, 4.0, 1.0e-8; ϕ)) == 24.0
            st.τ.xy .= 0.0
            # valueScale_uniform: a rigid translation sets the velocity scale to its speed
            st.V.Vx .= 2.0
            @test scales(1.0)[2] == 2.0
            # stressScale_floor: a solve that decays to rest keeps the floor of its largest stress
            st.V.Vx .= 0.0
            st.P .= 0.0
            st.τ.xx .= 0.0
            σ, _, σ_ref = residual_scales(st, Vi, wP, wV, 1.0, 4.0, 1.0e-8, 3.0)
            @test σ_ref == 3.0
            @test σ == stress_scale(0.0, 3.0, 4.0, 1.0e-8) > 0
            # stressScale_viscous: a stress-free rigid translation floors the stress scale by
            # η|V|/dx, and leaves the floor reference and the velocity scale alone
            st.V.Vx .= 2.0
            st.viscosity.η .= 3.0
            σ, V, σ_ref = residual_scales(st, Vi, wP, wV, 1.0, 4.0, 1.0e-8)
            @test σ == stress_scale(0.0, 3.0 * 2.0 * 4.0, 4.0, 1.0e-8) > 0
            @test σ_ref == 0.0
            @test V == 2.0
        end

        # 3D case
        ni = nx, ny, nz
        stokes = StokesArrays(backend, ni)
        thermal = ThermalArrays(backend, ni)

        stokes.viscosity.η .= @fill(1.0)
        stokes.V.Vy .= @fill(10)
        thermal.T .= @fill(100)

        # Stokes
        @test _tuple(stokes.τ) === (stokes.τ.xx, stokes.τ.yy, stokes.τ.zz, stokes.τ.yz_c, stokes.τ.xz_c, stokes.τ.xy_c)
        @test _tuple(stokes.V) === (stokes.V.Vx, stokes.V.Vy, stokes.V.Vz)

        @test @velocity(stokes) === (stokes.V.Vx, stokes.V.Vy, stokes.V.Vz)
        @test @displacement(stokes) === (stokes.U.Ux, stokes.U.Uy, stokes.U.Uz)

        @test @strain(stokes) === (stokes.ε.xx, stokes.ε.yy, stokes.ε.zz, stokes.ε.yz, stokes.ε.xz, stokes.ε.xy)
        @test @strain_center(stokes) === (stokes.ε.xx, stokes.ε.yy, stokes.ε.zz, stokes.ε.yz_c, stokes.ε.xz_c, stokes.ε.xy_c)
        @test @strain_increment(stokes) === (stokes.Δε.xx, stokes.Δε.yy, stokes.Δε.zz, stokes.Δε.yz, stokes.Δε.xz, stokes.Δε.xy)
        @test @plastic_strain(stokes) === (stokes.ε_pl.xx, stokes.ε_pl.yy, stokes.ε_pl.zz, stokes.ε_pl.yz, stokes.ε_pl.xz, stokes.ε_pl.xy)
        @test @stress(stokes) === (stokes.τ.xx, stokes.τ.yy, stokes.τ.zz, stokes.τ.yz, stokes.τ.xz, stokes.τ.xy)
        @test @stress_center(stokes) === (stokes.τ.xx, stokes.τ.yy, stokes.τ.zz, stokes.τ.yz_c, stokes.τ.xz_c, stokes.τ.xy_c)
        @test @tensor(stokes.τ_o) === (stokes.τ_o.xx, stokes.τ_o.yy, stokes.τ_o.zz, stokes.τ_o.yz, stokes.τ_o.xz, stokes.τ_o.xy)
        @test @tensor_center(stokes.τ) === (stokes.τ.xx, stokes.τ.yy, stokes.τ.zz, stokes.τ.yz_c, stokes.τ.xz_c, stokes.τ.xy_c)
        @test @shear(stokes.τ) === (stokes.τ.yz, stokes.τ.xz, stokes.τ.xy)
        @test @normal(stokes.τ) === (stokes.τ.xx, stokes.τ.yy, stokes.τ.zz)
        @test @residuals(stokes.R) === (stokes.R.Rx, stokes.R.Ry, stokes.R.Rz)

        # Thermal
        @test @qT(thermal) === (thermal.qTx, thermal.qTy, thermal.qTz)
        @test @qT2(thermal) === (thermal.qTx2, thermal.qTy2, thermal.qTz2)

        # other functions
        dt_diff = 0.1
        @test compute_dt(stokes, di, dt_diff, igg) === 0.022500000000000003
        @test compute_dt(stokes, di, dt_diff) ≈ 0.022500000000000003
        @test compute_dt(stokes, di) ≈ 0.022500000000000003

        @testset "spacing macros 3D" begin
            di_scalar_3d = (2.0, 3.0, 4.0)
            @test JustRelax.@dx(di_scalar_3d, 1) == 2.0
            @test JustRelax.@dy(di_scalar_3d, 1) == 3.0
            @test JustRelax.@dz(di_scalar_3d, 1) == 4.0
            @test JustRelax.@dxi(di_scalar_3d, 2, 3, 4) == (2.0, 3.0, 4.0)

            di_vector_3d = (
                [1.0, 1.5, 2.0],
                [3.0, 3.5, 4.0],
                [5.0, 5.5, 6.0],
            )
            @test JustRelax.@dx(di_vector_3d, 2) == 1.5
            @test JustRelax.@dy(di_vector_3d, 3) == 4.0
            @test JustRelax.@dz(di_vector_3d, 1) == 5.0
            @test JustRelax.@dxi(di_vector_3d, 3, 2, 1) == (2.0, 3.5, 5.0)

            _di_scalar_3d = inv.(di_scalar_3d)
            @test JustRelax.@dxi(_di_scalar_3d, 1, 1, 1) == (0.5, inv(3.0), 0.25)
        end

        #MPI
        @test mean_mpi(stokes.viscosity.η) === 1.0
        @test norm_mpi(stokes.viscosity.η) === 8.0
        @test minimum_mpi(stokes.viscosity.η) === 1.0
        @test maximum_mpi(stokes.viscosity.η) === 1.0
    end
    @testset "MiniKernels" begin
        A2 = reshape(collect(1.0:16.0), 4, 4)
        A3 = reshape(collect(1.0:64.0), 4, 4, 4)
        i = 2
        j = 2
        k = 2

        @test JustRelax2D.center(A2, i, j) == 6.0
        @test JustRelax2D.next(A2, i, j) == 11.0
        @test JustRelax2D.left(A2, i, j) == 5.0
        @test JustRelax2D.right(A2, i, j) == 7.0
        @test JustRelax2D.back(A2, i, j) == 2.0
        @test JustRelax2D.front(A2, i, j) == 10.0

        @test JustRelax2D.left(A3, i, j, k) == 21.0
        @test JustRelax2D.right(A3, i, j, k) == 23.0
        @test JustRelax2D.back(A3, i, j, k) == 18.0
        @test JustRelax2D.front(A3, i, j, k) == 26.0
        @test JustRelax2D.bot(A3, i, j, k) == 6.0
        @test JustRelax2D.top(A3, i, j, k) == 38.0

        dx = 2.0
        dy = 3.0
        dz = 4.0

        @test JustRelax2D._d_xa(A2, dx, i, j) == 2.0
        @test JustRelax2D._d_ya(A2, dy, i, j) == 12.0
        @test JustRelax2D._d_za(A3, dz, i, j, k) == 64.0

        @test JustRelax2D._d_xi(A2, dx, i, j) == 2.0
        @test JustRelax2D._d_yi(A2, dy, i, j) == 12.0

        @test JustRelax2D._d_xi(A3, dx, i, j, k) == 2.0
        @test JustRelax2D._d_yi(A3, dy, i, j, k) == 12.0
        @test JustRelax2D._d_zi(A3, dz, i, j, k) == 64.0

        Ax = A2
        Ay = A2 .* 2.0
        @test JustRelax2D.div(Ax, Ay, dx, dy, i, j) == 26.0

        Ax3 = A3
        Ay3 = A3 .* 2.0
        Az3 = A3 .* 3.0
        @test JustRelax2D.div(Ax3, Ay3, Az3, dx, dy, dz, i, j, k) == 218.0

        @test JustRelax2D._av(A2, i, j) == 13.5
        @test JustRelax2D._av_a(A2, i, j) == 8.5
        @test JustRelax2D._av_xa(A2, i, j) == 6.5
        @test JustRelax2D._av_ya(A2, i, j) == 8.0
        @test JustRelax2D._av_xi(A2, i, j) == 10.5
        @test JustRelax2D._av_yi(A2, i, j) == 9.0

        # harmonic mean of the cells each stencil gathers
        harmonic(x...) = length(x) / sum(inv, x)

        @test JustRelax2D._harm(A2, i, j) ≈ harmonic(11.0, 12.0, 15.0, 16.0)
        @test JustRelax2D._harm_a(A2, i, j) ≈ harmonic(6.0, 7.0, 10.0, 11.0)
        @test JustRelax2D._harm_xa(A2, i, j) ≈ harmonic(6.0, 7.0)
        @test JustRelax2D._harm_ya(A2, i, j) ≈ harmonic(6.0, 10.0)

        @test JustRelax2D._gather(A2, i, j) == (6.0, 7.0, 10.0, 11.0)

        @test JustRelax2D._av(A3, i, j, k) == 32.5
        @test JustRelax2D._av_x(A3, i, j, k) == 22.5
        @test JustRelax2D._av_y(A3, i, j, k) == 24.0
        @test JustRelax2D._av_z(A3, i, j, k) == 30.0
        @test JustRelax2D._av_xy(A3, i, j, k) == 24.5
        @test JustRelax2D._av_xz(A3, i, j, k) == 30.5
        @test JustRelax2D._av_yz(A3, i, j, k) == 32.0
        @test JustRelax2D._av_xyi(A3, i, j, k) == 19.5
        @test JustRelax2D._av_xzi(A3, i, j, k) == 13.5
        @test JustRelax2D._av_yzi(A3, i, j, k) == 12.0

        @test JustRelax2D._harm_x(A3, i, j, k) ≈ harmonic(22.0, 23.0)
        @test JustRelax2D._harm_y(A3, i, j, k) ≈ harmonic(22.0, 26.0)
        @test JustRelax2D._harm_z(A3, i, j, k) ≈ harmonic(22.0, 38.0)
        @test JustRelax2D._harm_xy(A3, i, j, k) ≈ harmonic(22.0, 23.0, 26.0, 27.0)
        @test JustRelax2D._harm_xz(A3, i, j, k) ≈ harmonic(22.0, 23.0, 38.0, 39.0)
        @test JustRelax2D._harm_yz(A3, i, j, k) ≈ harmonic(22.0, 26.0, 38.0, 42.0)
        @test JustRelax2D._harm_xyi(A3, i, j, k) ≈ harmonic(17.0, 18.0, 21.0, 22.0)
        @test JustRelax2D._harm_xzi(A3, i, j, k) ≈ harmonic(5.0, 6.0, 21.0, 22.0)
        @test JustRelax2D._harm_yzi(A3, i, j, k) ≈ harmonic(2.0, 6.0, 18.0, 22.0)

        @test JustRelax2D._gather_yz(A3, i, j, k) == (22.0, 26.0, 38.0, 42.0)
        @test JustRelax2D._gather_xz(A3, i, j, k) == (22.0, 23.0, 38.0, 39.0)
        @test JustRelax2D._gather_xy(A3, i, j, k) == (22.0, 23.0, 26.0, 27.0)

        @test JustRelax2D._current(A3, i, j, k) == 22.0

        v = collect(1.0:5.0)
        @test JustRelax2D.mysum(v, 2:4) == 9.0
        @test JustRelax2D.mysum(inv, v, 2:4) == 1.0833333333333333
        @test JustRelax2D.mysum(A2, 2:3, 2:3) == 34.0
        @test JustRelax2D.mysum(inv, A2, 2:3, 2:3) == 0.5004329004329005
        @test JustRelax2D.mysum(A3, 2:3, 2:3, 2:3) == 260.0
        @test JustRelax2D.mysum(inv, A3, 2:3, 2:3, 2:3) == 0.2634535347004082
    end
    @testset "versioninfo" begin
        JustRelax.__init__(devnull)
        JustRelax.versioninfo(devnull)
        JustRelax.versioninfo(devnull; verbose = true)

        # exercise the banner path that __init__ skips on non-TTY stdout
        buf = IOBuffer()
        JustRelax._print_banner(buf)
        banner = String(take!(buf))
        @test occursin("Version:", banner)
        @test occursin("Latest commit:", banner)
        @test occursin("Commit date:", banner)

        # _installation_method branches via synthetic depots / dirs
        mktempdir() do tmp
            depot = tmp
            mkpath(joinpath(depot, "packages"))
            mkpath(joinpath(depot, "dev"))

            dev_pkg = joinpath(depot, "dev", "JustRelax")
            mkpath(dev_pkg)
            @test JustRelax._installation_method(dev_pkg, [depot]).label ==
                "Pkg.develop() or dev mode"

            registry_pkg = joinpath(depot, "packages", "JustRelax", "abc123")
            mkpath(registry_pkg)
            @test JustRelax._installation_method(registry_pkg, [depot]).label ==
                "Pkg.add() from registry"

            git_pkg = joinpath(tmp, "git_clone")
            mkpath(joinpath(git_pkg, ".git"))
            info = JustRelax._installation_method(git_pkg, [depot])
            @test info.label == "Git clone"
            @test info.is_git

            custom_pkg = joinpath(tmp, "custom")
            mkpath(custom_pkg)
            @test JustRelax._installation_method(custom_pkg, [depot]).label ==
                "Custom location"
        end
    end

    @testset "nothing conversions" begin
        # type_conversions.jl Nothing fallbacks
        @test Array(nothing) === nothing
        @test Base.copy(nothing) === nothing
        @test JustRelax._convert_to_backend(CPUBackend, nothing) === nothing
    end

    @testset "compute_maxloc!" begin
        # 2D: a 5×5 array with a hotspot at (3,3); window=(1,1) propagates the max
        # to a 3×3 neighborhood. (3D path is exercised via the 3D Stokes solvers.)
        A2 = zeros(5, 5)
        A2[3, 3] = 7.0
        B2 = similar(A2)
        JustRelax2D.compute_maxloc!(B2, A2; window = (1, 1))
        @test maximum(B2) == 7.0
        @test all(B2[i, j] == 7.0 for i in 2:4, j in 2:4)
        @test B2[1, 1] == 0.0 && B2[5, 5] == 0.0
    end

    @testset "yield function & plastic gradients" begin
        # Build a minimal regularised Drucker-Prager rheology and exercise the helpers
        pl = GeoParams.DruckerPrager_regularised(; C = 1.0, ϕ = 30.0, η_vp = 1.0e-3, Ψ = 0.0)
        elastic = GeoParams.ConstantElasticity(; G = 1.0, Kb = 1.0)
        visc = GeoParams.LinearViscous(; η = 1.0)
        mat = GeoParams.SetMaterialParams(;
            Phase = 1,
            Density = GeoParams.ConstantDensity(; ρ = 0.0),
            Gravity = GeoParams.ConstantGravity(; g = 0.0),
            CompositeRheology = GeoParams.CompositeRheology((visc, elastic, pl)),
            Elasticity = elastic,
        )
        rheology = (mat,)

        # Above the yield envelope: F > 0
        args = (; P = 0.0, τII = 5.0, EII = 0.0)
        F_above = JustRelax2D.compute_yieldfunction_phase(rheology, 1; args...)
        @test F_above > 0.0
        # Below the yield envelope: F < 0
        args_below = (; P = 0.0, τII = 0.1, EII = 0.0)
        F_below = JustRelax2D.compute_yieldfunction_phase(rheology, 1; args_below...)
        @test F_below < 0.0

        # Phase-weighted (NTuple ratio) matches single-phase value when ratio = (1,)
        F_ratio = JustRelax2D.compute_yieldfunction_phase(rheology, (1.0,); args...)
        @test F_ratio == F_above

        # plastic gradients: shear slots are halved relative to GeoParams convention
        τij2 = (1.0, -1.0, 0.5)            # 2D
        dQdτ, dQdP, dFdP = JustRelax2D.compute_plastic_gradients_phase(
            rheology, 1, τij2; args...,
        )
        @test length(dQdτ) == 3

        # 3D
        τij3 = (1.0, -1.0, 0.0, 0.5, 0.5, 0.5)
        dQdτ3, _, _ = JustRelax2D.compute_plastic_gradients_phase(
            rheology, 1, τij3; args...,
        )
        @test length(dQdτ3) == 6
    end

    @testset "compute_dτ_pl" begin
        # Directly exercise the plastic correction kernel
        τij = (1.0, 2.0, 0.5)        # τxx, τyy, τxy
        dτij = (0.1, 0.2, 0.05)
        τy = 1.0
        τII_trial = 2.5
        ηij = 1.0e21
        λ0 = 0.0
        η_reg = 1.0e18
        dτ_r = 1.0e-22
        volume = 0.0
        dτ_pl, λ, λdQdτ = JustRelax2D.compute_dτ_pl(
            τij, dτij, τy, τII_trial, ηij, λ0, η_reg, dτ_r, volume,
        )
        @test λ > 0.0
        @test length(λdQdτ) == 3
        @test length(dτ_pl) == 3
        # No-yield path: F < 0 ⇒ λ collapses to ν·λ0 = 0
        dτ_pl2, λ2, _ = JustRelax2D.compute_dτ_pl(
            τij, dτij, 10.0, 0.5, ηij, λ0, η_reg, dτ_r, volume,
        )
        @test λ2 == 0.0

        # isyielding flips when τII_trial crosses τy
        @test JustRelax2D.isyielding(1, 2.0, 1.0) == 1
        @test JustRelax2D.isyielding(1, 0.5, 1.0) == 0
        @test JustRelax2D.isyielding(0, 2.0, 1.0) == 0

        # compute_dτ_r
        @test JustRelax2D.compute_dτ_r(1.0, 1.0, 1.0) ≈ 1 / 3
    end

    @testset "geometry_nonMPI" begin
        # direct invocation of the non-MPI path; tests still run with IGG initialized,
        # but the helper itself does not consult the global grid.
        ni2 = (4, 4)
        li2 = (1.0, 1.0)
        Li, maxLi, di, xci, xvi, xi_vel = JustRelax.geometry_nonMPI(
            ni2, li2, (0.0, 0.0),
        )
        @test Li == (1.0, 1.0)
        @test maxLi == 1.0
        @test di == (0.25, 0.25)
        @test length(xci[1]) == 4 && length(xvi[1]) == 5
        @test length(xi_vel) == 2

        ni3 = (4, 4, 4)
        li3 = (1.0, 2.0, 3.0)
        Li, maxLi, di, xci, xvi, xi_vel = JustRelax.geometry_nonMPI(
            ni3, li3, (0.0, 0.0, 0.0),
        )
        @test Li == (1.0, 2.0, 3.0)
        @test maxLi == 3.0
        @test di == (0.25, 0.5, 0.75)
        @test length(xi_vel) == 3
    end

    @testset "compute_lithostatic_pressure!" begin
        nx, ny = 3, 4
        dz = 0.5

        # uniform column: cell j carries ny - j full cells plus half of its own
        ρg = @zeros(nx, ny)
        ρg .= 2.0
        P = @zeros(nx, ny)
        compute_lithostatic_pressure!(P, ρg, dz)
        @test Array(P)[1, :] ≈ [(ny - j + 0.5) * 2.0 * dz for j in 1:ny]
        @test all(Array(P) .== Array(P)[1:1, :])

        # the topmost cell carries half of its own weight, and nothing else
        @test Array(P)[1, end] ≈ 2.0 * dz / 2

        # variable density, checked against the definition
        ρg .= PTArray(backend)([Float64(i + 2j) for i in 1:nx, j in 1:ny])
        compute_lithostatic_pressure!(P, ρg, dz)
        ρg_cpu, P_cpu = Array(ρg), Array(P)
        for i in 1:nx, j in 1:ny
            @test P_cpu[i, j] ≈ sum(ρg_cpu[i, (j + 1):end]) * dz + ρg_cpu[i, j] * dz / 2
        end

        # non-uniform cell heights: each cell is weighted by its own height
        dzs = PTArray(backend)([0.25, 0.5, 1.0, 2.0])
        compute_lithostatic_pressure!(P, ρg, dzs)
        dzs_cpu, P_cpu = Array(dzs), Array(P)
        for i in 1:nx, j in 1:ny
            @test P_cpu[i, j] ≈
                sum(ρg_cpu[i, k] * dzs_cpu[k] for k in (j + 1):ny; init = 0.0) +
                ρg_cpu[i, j] * dzs_cpu[j] / 2
        end

        # a constant height reproduces the uniform case
        compute_lithostatic_pressure!(P, ρg, dz)
        P_uniform = copy(Array(P))
        compute_lithostatic_pressure!(P, ρg, PTArray(backend)(fill(dz, ny)))
        @test Array(P) ≈ P_uniform

        # a single rank holds the whole column, so the topology adds nothing to it
        gg = ImplicitGlobalGrid.global_grid()
        igg = IGG(gg.me, gg.dims, gg.nprocs, gg.coords, gg.comm)
        P_mpi = @zeros(nx, ny)
        compute_lithostatic_pressure!(P_mpi, ρg, dz, igg)
        @test Array(P_mpi) == P_uniform
        compute_lithostatic_pressure!(P_mpi, ρg, PTArray(backend)(fill(dz, ny)), igg)
        @test Array(P_mpi) ≈ P_uniform

        # a column carved out of a wider field is integrated in place
        wide = @zeros(nx + 2, ny)
        P_view = view(wide, 2:(nx + 1), 1:ny)
        compute_lithostatic_pressure!(P_view, ρg, dz)
        @test Array(P_view) ≈ P_uniform
        @test all(iszero, Array(wide)[1, :])

        # 3D integrates along the third dimension
        ρg3 = [Float64(i + j + k) for i in 1:2, j in 1:2, k in 1:3]
        P3 = similar(ρg3)
        JustRelax.JustRelax3D.compute_lithostatic_pressure!(P3, ρg3, dz)
        for i in 1:2, j in 1:2, k in 1:3
            @test P3[i, j, k] ≈ sum(ρg3[i, j, (k + 1):end]) * dz + ρg3[i, j, k] * dz / 2
        end
        P3_mpi = similar(ρg3)
        JustRelax.JustRelax3D.compute_lithostatic_pressure!(P3_mpi, ρg3, dz, igg)
        @test P3_mpi == P3

        @test_throws "must span the same cells" compute_lithostatic_pressure!(
            @zeros(nx, ny), @zeros(nx, ny + 1), dz
        )
        @test_throws "one height per cell" compute_lithostatic_pressure!(
            P, ρg, PTArray(backend)(fill(dz, ny + 1))
        )
    end
end

@testset "getindex_NamedTuple" begin
    # src/Utils.jl: sizes are compared per dimension. `min` on tuples is
    # lexicographic, so a mixed-stagger args would otherwise infer a sz_min that is
    # too large in one dimension and offset that dimension the wrong way.
    getidx = JustRelax.JustRelax2D.getindex_NamedTuple
    x_face = [10.0i + j for i in 1:5, j in 1:4]   # (nx+1, ny)
    y_face = [10.0i + j for i in 1:4, j in 1:5]   # (nx, ny+1)

    got = getidx((; x_face, y_face), 1, 1)
    @test got.x_face == x_face[2, 1]
    @test got.y_face == y_face[1, 2]

    # an explicit grid size wins over anything inferred from args
    ghosted = [10.0i + j for i in 1:6, j in 1:6]  # (nx+2, ny+2)
    @test getidx((; ghosted), (4, 4), 1, 1).ghosted == ghosted[2, 2]
end
