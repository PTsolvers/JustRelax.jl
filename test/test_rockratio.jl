@static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    using AMDGPU
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    import CUDA
end
using Test
using JustRelax, JustRelax.JustRelax2D
import JustRelax.JustRelax3D as JR3

using ParallelStencil, ParallelStencil.FiniteDifferences2D

const env_backend = ENV["JULIA_JUSTRELAX_BACKEND"]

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

const JR2K = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    Base.get_extension(JustRelax, :JustRelaxAMDGPUExt).JustRelax2D
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    Base.get_extension(JustRelax, :JustRelaxCUDAExt).JustRelax2D
else
    JustRelax.JustRelax2D
end

using JustPIC
const backend_JP = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    AMDGPU.ROCBackend
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    CUDA.CUDABackend
else
    JustPIC.CPU
end

@testset "RockRatio" begin
    @testset "RockRatio 2D constructor" begin
        nx, ny = 5, 4
        ϕ = JustRelax2D.RockRatio(backend, nx, ny)
        @test ϕ isa JustRelax.RockRatio
        @test size(ϕ.center) == (nx, ny)
        @test size(ϕ.vertex) == (nx + 1, ny + 1)
        @test size(ϕ.Vx) == (nx + 1, ny)
        @test size(ϕ.Vy) == (nx, ny + 1)
        # 2D RockRatio has dummy fields for Vz/yz/xz/xy (sized (1,1))
        @test size(ϕ.Vz) == (1, 1)
        @test size(ϕ.yz) == (1, 1)
        @test size(ϕ.xz) == (1, 1)
        @test size(ϕ.xy) == (1, 1)
        # zero-initialized
        @test all(iszero.(ϕ.center))
        @test all(iszero.(ϕ.vertex))
    end

    @testset "RockRatio 3D constructor" begin
        nx, ny, nz = 4, 3, 2
        ϕ = JR3.RockRatio(backend, nx, ny, nz)
        @test ϕ isa JustRelax.RockRatio
        @test size(ϕ.center) == (nx, ny, nz)
        @test size(ϕ.vertex) == (nx + 1, ny + 1, nz + 1)
        @test size(ϕ.Vx) == (nx + 1, ny, nz)
        @test size(ϕ.Vy) == (nx, ny + 1, nz)
        @test size(ϕ.Vz) == (nx, ny, nz + 1)
        @test size(ϕ.yz) == (nx, ny + 1, nz + 1)
        @test size(ϕ.xz) == (nx + 1, ny, nz + 1)
        @test size(ϕ.xy) == (nx + 1, ny + 1, nz)
    end

    @testset "size_* accessors" begin
        nx, ny = 5, 4
        ϕ = JustRelax2D.RockRatio(backend, nx, ny)
        @test JustRelax2D.size_c(ϕ) == size(ϕ.center)
        @test JustRelax2D.size_v(ϕ) == size(ϕ.vertex)
        @test JustRelax2D.size_vx(ϕ) == size(ϕ.Vx)
        @test JustRelax2D.size_vy(ϕ) == size(ϕ.Vy)
        @test JustRelax2D.size_vz(ϕ) == size(ϕ.Vz)
        @test JustRelax2D.size_yz(ϕ) == size(ϕ.yz)
        @test JustRelax2D.size_xz(ϕ) == size(ϕ.xz)
        @test JustRelax2D.size_xy(ϕ) == size(ϕ.xy)
    end

    @testset "isvalid / isvalid_vx / isvalid_vy" begin
        nx, ny = 4, 4
        if backend == CPUBackend
            ϕ = JustRelax2D.RockRatio(backend, nx, ny)

            # initially everything is zero ⇒ isvalid(ϕ, i, j) == false
            @test JustRelax2D.isvalid(ϕ.center, 1, 1) == false
            # set a non-zero value: isvalid returns true
            ϕ.center[2, 2] = 0.5
            @test JustRelax2D.isvalid(ϕ.center, 2, 2) == true
            @test JustRelax2D.isvalid(ϕ.center, 1, 1) == false

            # isvalid_vx / _vy / _vz are thin wrappers over isvalid
            ϕ.Vx[3, 1] = 0.4
            @test JustRelax2D.isvalid_vx(ϕ, 3, 1) == true
            @test JustRelax2D.isvalid_vx(ϕ, 1, 1) == false
            ϕ.Vy[1, 3] = 0.6
            @test JustRelax2D.isvalid_vy(ϕ, 1, 3) == true
            @test JustRelax2D.isvalid_vy(ϕ, 1, 1) == false

            # isvalid_v at (i, j) requires both Vx and Vy adjacencies AND a positive vertex
            ϕ.vertex[2, 2] = 0.3
            ϕ.Vx[2, 1] = 0.1; ϕ.Vx[2, 2] = 0.1     # ϕ.Vx[i, j_bot] and ϕ.Vx[i, j0]
            ϕ.Vy[1, 2] = 0.1; ϕ.Vy[2, 2] = 0.1     # ϕ.Vy[i_left, j] and ϕ.Vy[i0, j]
            @test JustRelax2D.isvalid_v(ϕ, 2, 2) == true
        else
            println("Skipping isvalid tests for backend $env_backend")
            @test true
        end
    end

    @testset "compute_rock_ratio / compute_air_ratio" begin
        # Build a 2-phase JustPIC.PhaseRatios where phase 2 is the "air" phase.
        # We can populate it via update_phase_ratios_2D! with synthetic phase arrays
        # so that compute_rock_ratio = 1 - air_phase_fraction (with threshold).
        nx, ny = 4, 4
        pr = JustPIC.PhaseRatios(backend_JP, 2, (nx, ny))
        xvi = (range(0.0, 1.0; length = nx + 1), range(0.0, 1.0; length = ny + 1))
        xci = (range(0.125, 0.875; length = nx), range(0.125, 0.875; length = ny))

        # phase 1 = rock (left half), phase 2 = air (right half)
        p_rock = @zeros(nx, ny); p_rock[1:2, :] .= 1.0
        p_air = @zeros(nx, ny); p_air[3:4, :] .= 1.0
        JustRelax2D.update_phase_ratios_2D!(pr, (p_rock, p_air), xci, xvi)

        air_phase = 2

        # rock-side cell: no air ⇒ rock-ratio = 1, air-ratio = 0
        if backend == CPUBackend
            @test JustRelax2D.compute_rock_ratio(pr.center, air_phase, 1, 1) ≈ 1.0
            @test JustRelax2D.compute_air_ratio(pr.center, air_phase, 1, 1) ≈ 0.0
            # air-side cell: pure air ⇒ rock-ratio = 0, air-ratio = 1
            @test JustRelax2D.compute_rock_ratio(pr.center, air_phase, 4, 1) ≈ 0.0
            @test JustRelax2D.compute_air_ratio(pr.center, air_phase, 4, 1) ≈ 1.0

            # out-of-range air_phase index → both helpers return 1.0 (fallback)
            @test JustRelax2D.compute_rock_ratio(pr.center, 0, 1, 1) == 1.0
            @test JustRelax2D.compute_rock_ratio(pr.center, 99, 1, 1) == 1.0
            @test JustRelax2D.compute_air_ratio(pr.center, 0, 1, 1) == 1.0
            @test JustRelax2D.compute_air_ratio(pr.center, 99, 1, 1) == 1.0
        else
            println("Skipping compute_rock_ratio / compute_air_ratio tests for backend $env_backend")
            @test true
        end
    end

    @testset "3D validity predicates" begin
        if backend == CPUBackend
            ϕ = JR3.RockRatio(backend, 3, 3, 3)
            for field in (ϕ.center, ϕ.vertex, ϕ.Vx, ϕ.Vy, ϕ.Vz, ϕ.yz, ϕ.xz, ϕ.xy)
                field .= 1.0
            end

            @test JR3.isvalid_c(ϕ, 2, 2, 2)
            @test JR3.isvalid_v(ϕ, 2, 2, 2)
            @test JR3.isvalid_vx(ϕ, 2, 2, 2)
            @test JR3.isvalid_vy(ϕ, 2, 2, 2)
            @test JR3.isvalid_vz(ϕ, 2, 2, 2)
            @test JR3.isvalid_velocity(ϕ, 2, 2, 2)
            @test JR3.isvalid_xy(ϕ, 2, 2, 2)
            @test JR3.isvalid_xz(ϕ, 2, 2, 2)
            @test JR3.isvalid_yz(ϕ, 2, 2, 2)

            # A pressure row needs its center and all six faces active.
            for (field, I) in (
                    (ϕ.center, (2, 2, 2)),
                    (ϕ.Vx, (2, 2, 2)), (ϕ.Vx, (3, 2, 2)),
                    (ϕ.Vy, (2, 2, 2)), (ϕ.Vy, (2, 3, 2)),
                    (ϕ.Vz, (2, 2, 2)), (ϕ.Vz, (2, 2, 3)),
                )
                field[I...] = 0.0
                @test !JR3.isvalid_c(ϕ, 2, 2, 2)
                field[I...] = 1.0
                @test JR3.isvalid_c(ϕ, 2, 2, 2)
            end
            # A face outside the six neighbors leaves the row active.
            ϕ.Vx[1, 2, 2] = 0.0
            @test JR3.isvalid_c(ϕ, 2, 2, 2)
            ϕ.Vx[1, 2, 2] = 1.0

            for (field, pred) in (
                    (ϕ.vertex, JR3.isvalid_v), (ϕ.Vx, JR3.isvalid_vx),
                    (ϕ.Vy, JR3.isvalid_vy), (ϕ.Vz, JR3.isvalid_vz),
                )
                field .= 0.0
                @test !pred(ϕ, 2, 2, 2)
                field .= 1.0
            end

            # A shear edge at (2, 2, 2) is active only when its two end vertices
            # and the four velocity faces around it are active.
            for (pred, deps) in (
                    (JR3.isvalid_xy, ((ϕ.vertex, (2, 2, 2)), (ϕ.vertex, (2, 2, 3)), (ϕ.Vx, (2, 1, 2)), (ϕ.Vx, (2, 2, 2)), (ϕ.Vy, (1, 2, 2)), (ϕ.Vy, (2, 2, 2)))),
                    (JR3.isvalid_xz, ((ϕ.vertex, (2, 2, 2)), (ϕ.vertex, (2, 3, 2)), (ϕ.Vx, (2, 2, 1)), (ϕ.Vx, (2, 2, 2)), (ϕ.Vz, (1, 2, 2)), (ϕ.Vz, (2, 2, 2)))),
                    (JR3.isvalid_yz, ((ϕ.vertex, (2, 2, 2)), (ϕ.vertex, (3, 2, 2)), (ϕ.Vy, (2, 2, 1)), (ϕ.Vy, (2, 2, 2)), (ϕ.Vz, (2, 1, 2)), (ϕ.Vz, (2, 2, 2)))),
                )
                @test pred(ϕ, 2, 2, 2)
                for (field, I) in deps
                    field[I...] = 0.0
                    @test !pred(ϕ, 2, 2, 2)
                    field[I...] = 1.0
                end
            end
        end
    end

    @testset "Variational MiniKernels (masked)" begin
        # src/variational_stokes/MiniKernels.jl — masked versions of the MiniKernels
        # accessors and finite-difference / averaging helpers. Each masked variant
        # returns the corresponding plain value multiplied by the mask `ϕ`.
        A = reshape(collect(1.0:16.0), 4, 4)
        ϕ = fill(0.5, 4, 4)

        # Masked accessors (generated by the @eval loop)
        @test JustRelax2D.center(A, ϕ, 2, 2) ≈ A[2, 2] * ϕ[2, 2]
        @test JustRelax2D.right(A, ϕ, 2, 2) ≈ A[3, 2] * ϕ[3, 2]
        @test JustRelax2D.left(A, ϕ, 2, 2) ≈ A[1, 2] * ϕ[1, 2]
        @test JustRelax2D.front(A, ϕ, 2, 2) ≈ A[2, 3] * ϕ[2, 3]
        @test JustRelax2D.back(A, ϕ, 2, 2) ≈ A[2, 1] * ϕ[2, 1]
        @test JustRelax2D.next(A, ϕ, 2, 2) ≈ A[3, 3] * ϕ[3, 3]

        # Finite differences (only the dimensions whose `top`/`bot` masked
        # accessors actually exist are testable — see notes below)
        @test JustRelax2D._d_xa(A, ϕ, 1.0, 2, 2) ≈
            -JustRelax2D.center(A, ϕ, 2, 2) + JustRelax2D.right(A, ϕ, 2, 2)
        @test JustRelax2D._d_ya(A, ϕ, 1.0, 2, 2) ≈
            -JustRelax2D.center(A, ϕ, 2, 2) + JustRelax2D.front(A, ϕ, 2, 2)
        @test JustRelax2D._d_xi(A, ϕ, 1.0, 2, 2) ≈
            -JustRelax2D.front(A, ϕ, 2, 2) + JustRelax2D.next(A, ϕ, 2, 2)
        @test JustRelax2D._d_yi(A, ϕ, 1.0, 2, 2) ≈
            -JustRelax2D.right(A, ϕ, 2, 2) + JustRelax2D.next(A, ϕ, 2, 2)
        # spacing factor is applied
        @test JustRelax2D._d_xa(A, ϕ, 2.0, 2, 2) ≈
            2.0 * (-JustRelax2D.center(A, ϕ, 2, 2) + JustRelax2D.right(A, ϕ, 2, 2))

        # Directional averages (xa, ya)
        @test JustRelax2D._av_xa(A, ϕ, 2, 2) ≈ 0.5 * (A[2, 2] + A[3, 2]) * 0.5
        @test JustRelax2D._av_ya(A, ϕ, 2, 2) ≈ 0.5 * (A[2, 2] + A[2, 3]) * 0.5

        # mymaskedsum: 1D, 2D, 3D
        @test JustRelax2D.mymaskedsum(A, ϕ, 2:3, 2:3) ≈
            sum(A[i, j] * ϕ[i, j] for i in 2:3, j in 2:3)
        v = collect(1.0:5.0)
        m = fill(0.25, 5)
        @test JustRelax2D.mymaskedsum(v, m, 2:4) ≈ sum(v[i] * m[i] for i in 2:4)
        A3 = reshape(collect(1.0:64.0), 4, 4, 4)
        ϕ3 = fill(0.5, 4, 4, 4)
        @test JustRelax2D.mymaskedsum(A3, ϕ3, 2:3, 2:3, 2:3) ≈
            sum(A3[i, j, k] * ϕ3[i, j, k] for i in 2:3, j in 2:3, k in 2:3)
        # with a transforming f
        @test JustRelax2D.mymaskedsum(inv, A, ϕ, 2:3, 2:3) ≈
            sum(inv(A[i, j]) * ϕ[i, j] for i in 2:3, j in 2:3)

        # 4-cell averages (these previously routed to `mysum` with a signature
        # mismatch — now corrected to `mymaskedsum`).
        @test JustRelax2D._av(A, ϕ, 1, 1) ≈
            0.25 * sum(A[i, j] * ϕ[i, j] for i in 2:3, j in 2:3)
        @test JustRelax2D._av_a(A, ϕ, 1, 1) ≈
            0.25 * sum(A[i, j] * ϕ[i, j] for i in 1:2, j in 1:2)

        # interface averages (previously built a 2-tuple with `,` instead of `+`)
        @test JustRelax2D._av_xi(A, ϕ, 1, 1) ≈
            0.5 * (JustRelax2D.front(A, ϕ, 1, 1) + JustRelax2D.next(A, ϕ, 1, 1))
        @test JustRelax2D._av_yi(A, ϕ, 1, 1) ≈
            0.5 * (JustRelax2D.right(A, ϕ, 1, 1) + JustRelax2D.next(A, ϕ, 1, 1))

        # 3D masked accessors for the z-direction (added via @eval loop)
        A3 = reshape(collect(1.0:64.0), 4, 4, 4)
        ϕ3 = fill(0.5, 4, 4, 4)
        @test JustRelax2D.top(A3, ϕ3, 2, 2, 2) ≈ A3[2, 2, 3] * ϕ3[2, 2, 3]
        @test JustRelax2D.bot(A3, ϕ3, 2, 2, 2) ≈ A3[2, 2, 1] * ϕ3[2, 2, 1]

        # 3D finite difference in z
        @test JustRelax2D._d_za(A3, ϕ3, 1.0, 2, 2, 2) ≈
            -JustRelax2D.center(A3, ϕ3, 2, 2, 2) + JustRelax2D.top(A3, ϕ3, 2, 2, 2)
        # `_d_zi` steps along z at the diagonally-opposite corner (i+1, j+1); compare
        # against the unmasked 3D method (uniform ϕ3 = 0.5 factors out) and raw indices
        @test JustRelax2D._d_zi(A3, ϕ3, 1.0, 2, 2, 2) ≈
            0.5 * JustRelax2D._d_zi(A3, 1.0, 2, 2, 2)
        @test JustRelax2D._d_zi(A3, ϕ3, 1.0, 2, 2, 2) ≈
            -A3[3, 3, 2] * ϕ3[3, 3, 2] + A3[3, 3, 3] * ϕ3[3, 3, 3]

        # 3D average along z
        @test JustRelax2D._av_za(A3, ϕ3, 2, 2, 2) ≈
            0.5 * (JustRelax2D.center(A3, ϕ3, 2, 2, 2) + JustRelax2D.top(A3, ϕ3, 2, 2, 2))
    end

    @testset "prune_orphan_faces!" begin
        nx, ny = 4, 3
        # row 1 is rock; cells (1, 2) and (2, 2) hold rock but their top faces are dry, so
        # they keep no pressure row; row 3 is air
        center = zeros(nx, ny); center[:, 1] .= 1; center[1:2, 2] .= 0.4
        Vx = zeros(nx + 1, ny); Vx[:, 1] .= 1; Vx[1:3, 2] .= 0.3
        Vy = zeros(nx, ny + 1); Vy[:, 1:2] .= 1
        ϕ = JustRelax2D.RockRatio(backend, nx, ny)
        ϕ.center .= PTArray(backend)(center)
        ϕ.Vx .= PTArray(backend)(Vx)
        ϕ.Vy .= PTArray(backend)(Vy)
        JustRelax2D.prune_orphan_faces!(ϕ)
        Vx_expected = copy(Vx); Vx_expected[1:3, 2] .= 0
        @test Array(ϕ.Vx) == Vx_expected  # faces between non-retained cells
        @test Array(ϕ.Vy) == Vy           # Vy[:, 2] borders the retained row 1
        @test Array(ϕ.center) == center

        ϕ3 = JR3.RockRatio(backend, 3, 3, 3)
        for A in (ϕ3.center, ϕ3.Vx, ϕ3.Vy, ϕ3.Vz)
            A .= 1
        end
        JR3.prune_orphan_faces!(ϕ3)
        @test all(isone, Array(ϕ3.Vx)) && all(isone, Array(ϕ3.Vz))
    end

    @testset "compute_lithostatic_pressure! with RockRatio" begin
        nx, ny = 3, 4
        igg = IGG(init_global_grid(nx, ny, 1; init_MPI = !JustRelax.MPI.Initialized())...)
        ϕ = JustRelax2D.RockRatio(backend, nx, ny)
        ϕ.center .= PTArray(backend)(repeat([1.0 1.0 0.5 0.0], nx))
        P = PTArray(backend)(zeros(nx, ny))
        compute_lithostatic_pressure!(P, PTArray(backend)(ones(nx, ny)), ϕ, 1.0, igg)
        # the cut cell holds ρg dz / 2, the cells below add the rock weight above them
        @test Array(P) ≈ repeat([2.0 1.0 0.5 0.0], nx)
        finalize_global_grid(; finalize_MPI = false)
    end

    @testset "update_rock_ratio! 2D" begin
        # End-to-end: PhaseRatios → update_rock_ratio! → ϕ.center matches the
        # expected formula `clamp(1 - air_fraction, 0, 1)`.
        nx, ny = 4, 4
        pr = JustPIC.PhaseRatios(backend_JP, 2, (nx, ny))
        xvi = (range(0.0, 1.0; length = nx + 1), range(0.0, 1.0; length = ny + 1))
        xci = (range(0.125, 0.875; length = nx), range(0.125, 0.875; length = ny))
        p_rock = @zeros(nx, ny); p_rock[1:2, :] .= 1.0
        p_air = @zeros(nx, ny); p_air[3:4, :] .= 1.0
        JustRelax2D.update_phase_ratios_2D!(pr, (p_rock, p_air), xci, xvi)

        ϕ = JustRelax2D.RockRatio(backend, nx, ny)
        JustRelax2D.update_rock_ratio!(ϕ, pr, 2)            # air_phase = 2

        center_h = Base.Array(ϕ.center)
        # rock side fully one, air side fully zero
        @test center_h[1, 1] ≈ 1.0
        @test center_h[2, 2] ≈ 1.0
        @test center_h[3, 1] ≈ 0.0
        @test center_h[4, 2] ≈ 0.0
        # vertex / Vx / Vy all populated (sum across rock/air half ≈ nx·ny/2)
        @test sum(Base.Array(ϕ.center)) ≈ (nx * ny) / 2
    end

    @testset "extend_velocity_into_air! 2D" begin
        # Rock fills cell rows 1:j0 and pure air lies above. Every face of the air cell
        # (i, j0 + 1) must carry a value, so that it does not start from zero once that
        # cell turns to rock; the faces one row higher stay at zero.
        nx, ny = 8, 8
        j0, i = 4, 4
        init_global_grid(nx, ny, 1; init_MPI = !JustRelax.MPI.Initialized())
        stokes = StokesArrays(backend, (nx, ny))
        ϕ = JustRelax2D.RockRatio(backend, nx, ny)
        ϕVx = zeros(nx + 1, ny)
        ϕVx[:, 1:j0] .= 1.0
        ϕVy = zeros(nx, ny + 1)
        ϕVy[:, 1:(j0 + 1)] .= 1.0 # row j0 + 1 is the top face of the last rock row
        ϕ.Vx .= PTArray(backend)(ϕVx)
        ϕ.Vy .= PTArray(backend)(ϕVy)

        # converged state: each active face holds its x-index, inactive faces hold zero
        Vx = zeros(size(stokes.V.Vx))
        Vx[:, 2:(end - 1)] .= (1:(nx + 1)) .* (ϕVx .> 0)
        Vy = zeros(size(stokes.V.Vy))
        Vy[2:(end - 1), :] .= (1:nx) .* (ϕVy .> 0)
        stokes.V.Vx .= PTArray(backend)(Vx)
        stokes.V.Vy .= PTArray(backend)(Vy)

        bcs = VelocityBoundaryConditions(; free_slip = (left = true, right = true, top = true, bot = true))
        JR2K.extend_velocity_into_air!(stokes, ϕ, bcs)
        Vx = Array(stokes.V.Vx)
        Vy = Array(stokes.V.Vy)

        # each dry face has a single active neighbour: the same face one row below
        @test Vx[i, j0 + 2] == i         # left face
        @test Vx[i + 1, j0 + 2] == i + 1 # right face
        @test Vy[i + 1, j0 + 1] == i     # bottom face, already active
        @test Vy[i + 1, j0 + 2] == i     # top face
        # the extension reaches one layer only
        @test Vx[i, j0 + 3] == 0
        @test Vy[i + 1, j0 + 3] == 0

        # without inactive faces the call is a no-op: the free-slip ghost column is not refreshed
        @test JR2K.has_inactive_face((ϕ.Vx, ϕ.Vy))
        ϕ.Vx .= 1.0
        ϕ.Vy .= 1.0
        @test !JR2K.has_inactive_face((ϕ.Vx, ϕ.Vy))
        Vy[1, :] .= -1.0
        stokes.V.Vy .= PTArray(backend)(Vy)
        JR2K.extend_velocity_into_air!(stokes, ϕ, bcs)
        @test Array(stokes.V.Vy) == Vy

        finalize_global_grid(; finalize_MPI = false)
    end

    @testset "extend_velocity_into_air! 2D periodic" begin
        # Rock fills cell rows 1:j0 and x is periodic. The Vy faces of the last column reach
        # one row higher, so that the dry face (1, j0 + 2) has an active neighbour across the seam.
        nx, ny = 8, 8
        j0 = 4
        init_global_grid(nx, ny, 1; init_MPI = !JustRelax.MPI.Initialized())
        bcs = VelocityBoundaryConditions(;
            free_slip = (left = false, right = false, top = true, bot = true),
            no_slip = (left = false, right = false, top = false, bot = false),
            periodic = (left = true, right = true, top = false, bot = false),
        )
        stokes = StokesArrays(backend, (nx, ny), bcs)
        ϕ = JustRelax2D.RockRatio(backend, nx, ny)
        ϕVx = zeros(nx + 1, ny)
        ϕVx[:, 1:j0] .= 1.0
        ϕVy = zeros(nx, ny + 1)
        ϕVy[:, 1:(j0 + 1)] .= 1.0
        ϕVy[nx, j0 + 2] = 1.0
        ϕ.Vx .= PTArray(backend)(ϕVx)
        ϕ.Vy .= PTArray(backend)(ϕVy)

        # active Vx faces hold their row index, active Vy faces their column index
        Vx = zeros(size(stokes.V.Vx))
        Vx[:, 2:(end - 1)] .= (1:ny)' .* (ϕVx .> 0)
        Vy = zeros(size(stokes.V.Vy))
        Vy[2:(end - 1), :] .= (1:nx) .* (ϕVy .> 0)
        stokes.V.Vx .= PTArray(backend)(Vx)
        stokes.V.Vy .= PTArray(backend)(Vy)

        JR2K.extend_velocity_into_air!(stokes, ϕ, bcs)
        Vx = Array(stokes.V.Vx)
        Vy = Array(stokes.V.Vy)

        # the seam face is an unknown and is extended; face 1 is its copy
        @test Vx[nx + 1, j0 + 2] == j0
        @test Vx[1, j0 + 2] == j0
        # neighbours wrap across the seam: face (1, j0 + 2) averages (1, j0 + 1) and (nx, j0 + 2)
        @test Vy[2, j0 + 2] == (1 + nx) / 2
        @test Vy[end, j0 + 2] == Vy[2, j0 + 2]

        finalize_global_grid(; finalize_MPI = false)
    end

    @testset "extend_velocity_into_air! 2D displacement" begin
        # Same layering as the velocity test; the displacement must carry the same extension,
        # and the velocity ghosts must follow the free-slip walls.
        nx, ny = 8, 8
        j0 = 4
        dt = 0.5
        init_global_grid(nx, ny, 1; init_MPI = !JustRelax.MPI.Initialized())
        stokes = StokesArrays(backend, (nx, ny))
        ϕ = JustRelax2D.RockRatio(backend, nx, ny)
        ϕVx = zeros(nx + 1, ny)
        ϕVx[:, 1:j0] .= 1.0
        ϕVy = zeros(nx, ny + 1)
        ϕVy[:, 1:(j0 + 1)] .= 1.0
        ϕ.Vx .= PTArray(backend)(ϕVx)
        ϕ.Vy .= PTArray(backend)(ϕVy)

        Vx = zeros(size(stokes.V.Vx))
        Vx[:, 2:(end - 1)] .= (1:(nx + 1)) .* (ϕVx .> 0)
        Vy = zeros(size(stokes.V.Vy))
        Vy[2:(end - 1), :] .= (1:nx) .* (ϕVy .> 0)
        stokes.V.Vx .= PTArray(backend)(Vx)
        stokes.V.Vy .= PTArray(backend)(Vy)
        stokes.U.Ux .= PTArray(backend)(Vx .* dt)
        stokes.U.Uy .= PTArray(backend)(Vy .* dt)

        bcs = DisplacementBoundaryConditions(; free_slip = (left = true, right = true, top = true, bot = true))
        JR2K.extend_velocity_into_air!(stokes, ϕ, bcs)
        Vx = Array(stokes.V.Vx)
        Vy = Array(stokes.V.Vy)

        @test Vy[2, j0 + 2] == 1
        @test Vy[1, j0 + 2] == Vy[2, j0 + 2] # free-slip ghost
        @test Array(stokes.U.Ux) ≈ Vx .* dt
        @test Array(stokes.U.Uy) ≈ Vy .* dt

        finalize_global_grid(; finalize_MPI = false)
    end
end
