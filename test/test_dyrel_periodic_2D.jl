push!(LOAD_PATH, "..")

@static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    using AMDGPU
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    import CUDA
end

using Test
using GeoParams
using JustRelax, JustRelax.JustRelax2D
using ParallelStencil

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
const backend_JP = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    AMDGPU.ROCBackend
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    CUDA.CUDABackend
else
    JustPIC.CPU
end

# phase-1 fraction as a function of the x index, one full period across the domain. Defining it on
# indices rather than coordinates is what makes a shift by `m` cells exact.
@inline _periodic_frac(ix, nx) = 0.5 * (1 + sinpi(2 * ix / nx))

@parallel_indices (i, j) function _init_x_center_phases_2D!(phases, nx, m)
    f = _periodic_frac(mod(i - 1 - m, nx) + 0.5, nx)
    @index phases[1, i, j] = f
    @index phases[2, i, j] = 1 - f
    return nothing
end

@parallel_indices (i, j) function _init_x_vertex_phases_2D!(phases, nx, m)
    f = _periodic_frac(mod(i - 1 - m, nx), nx)
    @index phases[1, i, j] = f
    @index phases[2, i, j] = 1 - f
    return nothing
end

_periodic_flow_bcs() = VelocityBoundaryConditions(;
    free_slip = (left = false, right = false, top = false, bot = false),
    no_slip = (left = false, right = false, top = false, bot = false),
    periodic = (left = true, right = true, top = false, bot = false),
)

# Cell widths of an irregular grid spanning `lx`, unequal at the two ends.
function _periodic_widths(n, lx)
    w = [1.0 + 0.8 * sinpi(2 * (i - 0.3) / n) + 0.3 * isodd(i) for i in 1:n]
    return w .* (lx / sum(w))
end

# Grid periodic in x whose cell widths are `widths` translated by `shift` cells.
function _shifted_periodic_grid(widths, shift, ny, ly)
    xv = cumsum([0.0; circshift(widths, shift)])
    yv = collect(range(0.0, ly; length = ny + 1))
    return Geometry(PTArray(backend), xv, yv; distributed = false, periodic = (true, false))
end

_linear_phase(η, phase = 1) = SetMaterialParams(;
    Phase = phase,
    Density = ConstantDensity(; ρ = 0.0),
    Gravity = ConstantGravity(; g = 0.0),
    CompositeRheology = CompositeRheology((LinearViscous(; η = η),)),
)

const total_iterMax = 50.0e3

# Simple shear driven by the two y-boundary planes, which carry no boundary condition and so keep
# whatever is written on them, through a material that varies in x, translated by `shift` cells.
function _solve_periodic_shear(grid, shift, rheology, igg; εbg = 1.0, dt = Inf)
    ni = grid.ni
    n = ni[1]
    phase_ratios = PhaseRatios(backend_JP, 2, ni)
    @parallel (@idx size(phase_ratios.center)) _init_x_center_phases_2D!(
        phase_ratios.center, n, shift
    )
    @parallel (@idx size(phase_ratios.vertex)) _init_x_vertex_phases_2D!(
        phase_ratios.vertex, n, shift
    )

    flow_bcs = _periodic_flow_bcs()
    stokes = StokesArrays(backend, ni, flow_bcs)
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt = dt)
    compute_viscosity!(stokes, phase_ratios, args, rheology, (-Inf, Inf))

    ymid = grid.origin[2] + grid.li[2] / 2
    yVx = Array(grid.xi_vel[1][2])
    stokes.V.Vx .= PTArray(backend)([2 * εbg * (y - ymid) for _i in 1:(n + 1), y in yVx])
    @views stokes.V.Vx[:, 2:(end - 1)] .= 0.0
    fill!(stokes.V.Vy, 0.0)
    flow_bcs!(stokes, flow_bcs)
    update_halo!(@velocity(stokes)...)

    ρg = @zeros(ni...), @zeros(ni...)
    dyrel = JustRelax2D.DYREL(
        backend, stokes, rheology, phase_ratios, grid.di, dt; ϵ = 1.0e-10, CFL = 0.99
    )
    out = solve_DYREL!(
        stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, dt, igg;
        kwargs = (;
            verbose_PH = false, verbose_DR = false, iterMax = 100.0e3, total_iterMax,
            nout = 50, rel_drop = 1.0e-3, linear_viscosity = true,
            viscosity_cutoff = (-Inf, Inf),
        )
    )
    return (
        Vx = Array(stokes.V.Vx), Vy = Array(stokes.V.Vy),
        η = Array(stokes.viscosity.η),
        τxy = Array(stokes.τ.xy), εxy = Array(stokes.ε.xy),
        iter = out.iter,
    )
end

# drop the duplicated seam plane / the ghost columns so a plain circshift is the comparison
_unwrap_vertex(A) = A[1:(end - 1), :]
_unwrap_ghosted(A) = A[2:(end - 1), :]

# largest deviation of `b` from `a` translated by `m` cells in x, relative to the Vx scale
function _shift_error(a, b, m)
    scale = maximum(abs, a.Vx)
    return max(
        maximum(abs, circshift(_unwrap_vertex(a.Vx), (m, 0)) .- _unwrap_vertex(b.Vx)),
        maximum(abs, circshift(_unwrap_ghosted(a.Vy), (m, 0)) .- _unwrap_ghosted(b.Vy)),
    ) / scale
end

@testset "DYREL 2D periodic" begin
    init_mpi = !JustRelax.MPI.Initialized()
    igg = IGG(init_global_grid(24, 24, 1; init_MPI = init_mpi)...)

    @testset "periodic directions get a momentum row" begin
        ni = (6, 5) .* 6
        nx, ny = ni
        bcs = _periodic_flow_bcs()
        @test JustRelax.periodic_dims(bcs) == (true, false)

        stokes = StokesArrays(backend, ni, bcs)
        # x carries one row per cell (the seam face is an extra unknown), y one per interior face
        @test size(stokes.R.Rx) == (nx, ny)
        @test size(stokes.R.Ry) == (nx, ny - 1)
        @test JustRelax.periodic_dims(stokes) == (true, false)

        dyrel = JustRelax2D.DYREL(backend, ni, JustRelax.periodic_dims(stokes))
        @test size(dyrel.Dx) == (nx, ny)
        @test size(dyrel.Dy) == (nx, ny - 1)

        # containers built without the boundary conditions leave the seam row out
        plain = StokesArrays(backend, ni)
        @test JustRelax.periodic_dims(plain) == (false, false)
        @test_throws "do not match the StokesArrays allocation" JustRelax.check_periodic_bcs(
            plain, bcs, igg, ntuple(_ -> 1.0, 2)
        )

        # a stretched grid must place its x ghost nodes across the seam
        xv = cumsum([0.0; 1.0:nx]) ./ (nx * (nx + 1) / 2)
        yv = collect(range(0.0, 1.0; length = ny + 1))
        mirrored = Geometry(Array, xv, yv; distributed = false)
        wrapped = Geometry(Array, xv, yv; distributed = false, periodic = (true, false))
        @test_throws "not the wrapped boundary cells" JustRelax.check_periodic_bcs(
            stokes, bcs, igg, mirrored.di
        )
        @test isnothing(JustRelax.check_periodic_bcs(stokes, bcs, igg, wrapped.di))
        @test wrapped.di.center[1][end] ≈ (xv[2] - xv[1] + xv[end] - xv[end - 1]) / 2
        @test wrapped.di.velocity[2][1][[1, end]] ≈ fill(wrapped.di.center[1][end], 2)
    end

    @testset "shift invariance across the seam, $(stretched ? "stretched" : "uniform") grid" for stretched in (false, true)
        # A material field that varies in x, translated by `m` cells, must translate the solution
        # by `m` cells. Any stencil that special-cases the seam instead of wrapping breaks this.
        # On the stretched grid the cell widths are translated with the material, so the seam
        # sits between cells of different widths.
        n, m = 32, 7
        widths = _periodic_widths(n, 1.0)
        shifted_grid(shift) = stretched ? _shifted_periodic_grid(widths, shift, n, 1.0) :
            Geometry((n, n), (1.0, 1.0); origin = (0.0, 0.0))
        rheology = (_linear_phase(1.0, 1), _linear_phase(100.0, 2))

        a = _solve_periodic_shear(shifted_grid(0), 0, rheology, igg)
        b = _solve_periodic_shear(shifted_grid(m), m, rheology, igg)

        # sanity: the input really is an exact translation
        @test circshift(a.η, (m, 0)) ≈ b.η
        @test _shift_error(a, b, m) < 1.0e-10

        # the two x-seam planes carry the same strain rate and the same stress
        @test a.εxy[1, :] ≈ a.εxy[end, :]
        @test a.τxy[1, :] ≈ a.τxy[end, :]
    end

    @testset "refined grid across the seam" begin
        n, m = 32, 7
        rheology = (_linear_phase(1.0, 1), _linear_phase(100.0, 2))
        vertices(widths) = vcat(0.0, cumsum(widths) ./ sum(widths))
        refined(xv, yv) = Geometry(PTArray(backend), xv, yv; distributed = false, periodic = (true, false))

        # A grid built from vertex vectors stores even uniform spacings as vectors, so the seam
        # face needs its own spacing; the same vertices as the scalar grid must give its solution.
        uniform = Geometry((n, n), (1.0, 1.0); origin = (0.0, 0.0))
        a = _solve_periodic_shear(uniform, m, rheology, igg)
        b = _solve_periodic_shear(refined(collect.(Array.(uniform.xvi))...), m, rheology, igg)
        @test a.iter < total_iterMax && b.iter < total_iterMax
        scale = maximum(abs, a.Vx)
        @test maximum(abs, a.Vx .- b.Vx) / scale < 1.0e-10
        @test maximum(abs, a.Vy .- b.Vy) / scale < 1.0e-10

        # Cell widths periodic in x, y stretched: shifting the widths together with the material
        # by `m` cells is the same discrete problem in index space only if the seam face sees the
        # spacing across the wrap like any interior face.
        widths = [1 + 0.3 * sinpi(2 * (i - 0.5) / n) for i in 1:n]
        yv = vertices([1 + 0.3 * cospi((j - 0.5) / n) for j in 1:n])
        c = _solve_periodic_shear(refined(vertices(widths), yv), 0, rheology, igg)
        d = _solve_periodic_shear(refined(vertices(circshift(widths, m)), yv), m, rheology, igg)
        @test c.iter < total_iterMax && d.iter < total_iterMax
        @test circshift(c.η, (m, 0)) ≈ d.η
        @test _shift_error(c, d, m) < 1.0e-10
        @test c.εxy[1, :] ≈ c.εxy[end, :]
        @test c.τxy[1, :] ≈ c.τxy[end, :]
    end

    @testset "variational solver" begin
        # Same two checks for `solve_VariationalDYREL!`, once with the domain fully rock and once
        # with a volume fraction that varies in x and wraps across the seam, which is what
        # exercises the ϕ-weighted wrapped stencils.
        n, m = 24, 7
        ni = n, n
        li = 1.0, 1.0
        εbg, ly = 1.0, li[2]
        grid = Geometry(ni, li; origin = (0.0, 0.0))
        dt = Inf

        # ϕ varying in x only and exactly periodic across the seam: on the x-vertex arrays index
        # 1 and index end are the same plane, so they must carry the same fraction. Bounded well
        # away from zero so every row stays in the reduced space and the comparison is not just
        # matching eliminated rows.
        function fill_phi!(ϕ, shift, cut)
            if !cut
                foreach(A -> fill!(A, 1.0), (ϕ.center, ϕ.vertex, ϕ.Vx, ϕ.Vy))
                return ϕ
            end
            f(ix) = 0.5 + 0.5 * _periodic_frac(mod(ix - shift, n), n)
            # Built on the host and assigned as a whole: writing a device array element by element
            # is scalar indexing, which the GPU backends disallow.
            function assign!(A, x0)
                A .= PTArray(backend)([f(i - x0) for i in axes(A, 1), _j in axes(A, 2)])
                return A
            end
            assign!(ϕ.center, 0.5)
            assign!(ϕ.vertex, 1)
            assign!(ϕ.Vx, 1)
            assign!(ϕ.Vy, 0.5)
            return ϕ
        end

        function solve_variational(shift; contrast = true, cut = false, geometry = grid)
            rheology = contrast ? (_linear_phase(1.0, 1), _linear_phase(100.0, 2)) :
                (_linear_phase(1.0, 1), _linear_phase(1.0, 2))
            phase_ratios = PhaseRatios(backend_JP, 2, ni)
            @parallel (@idx size(phase_ratios.center)) _init_x_center_phases_2D!(
                phase_ratios.center, n, shift
            )
            @parallel (@idx size(phase_ratios.vertex)) _init_x_vertex_phases_2D!(
                phase_ratios.vertex, n, shift
            )

            flow_bcs = _periodic_flow_bcs()
            stokes = StokesArrays(backend, ni, flow_bcs)
            args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt = dt)
            compute_viscosity!(stokes, phase_ratios, args, rheology, (-Inf, Inf))

            ϕ = RockRatio(backend, ni)
            fill_phi!(ϕ, shift, cut)

            yVx = geometry.xi_vel[1][2]
            stokes.V.Vx .= PTArray(backend)(
                [2 * εbg * (y - ly / 2) for _i in 1:(n + 1), y in Array(yVx)]
            )
            @views stokes.V.Vx[:, 2:(end - 1)] .= 0.0
            fill!(stokes.V.Vy, 0.0)
            flow_bcs!(stokes, flow_bcs)
            update_halo!(@velocity(stokes)...)

            ρg = @zeros(ni...), @zeros(ni...)
            dyrel = JustRelax2D.DYREL(
                backend, stokes, rheology, phase_ratios, ϕ, geometry.di, dt; ϵ = 1.0e-10
            )
            out = solve_VariationalDYREL!(
                stokes, ρg, dyrel, flow_bcs, phase_ratios, ϕ, rheology, args, geometry, dt, igg;
                kwargs = (;
                    verbose_PH = false, verbose_DR = false, iterMax = 100.0e3,
                    total_iterMax = 200.0e3, nout = 50, rel_drop = 1.0e-3,
                    linear_viscosity = true, viscosity_cutoff = (-Inf, Inf),
                )
            )
            return (
                Vx = Array(stokes.V.Vx), Vy = Array(stokes.V.Vy),
                η = Array(stokes.viscosity.η),
                τxy = Array(stokes.τ.xy), εxy = Array(stokes.ε.xy),
                converged = out.converged,
            )
        end

        # uniform viscosity over a full-rock domain reproduces the exact simple shear
        uniform = solve_variational(0; contrast = false)
        @test uniform.converged
        yVx = grid.xi_vel[1][2]
        exact = [2 * εbg * (y - ly / 2) for _i in 1:(n + 1), y in Array(yVx)]
        @test maximum(abs, uniform.Vx .- exact) / (εbg * ly) < 1.0e-6
        @test uniform.Vx[1, :] ≈ uniform.Vx[end, :]

        unwrap_vertex(A) = A[1:(end - 1), :]
        unwrap_ghosted(A) = A[2:(end - 1), :]

        for cut in (false, true)
            a = solve_variational(0; cut = cut)
            b = solve_variational(m; cut = cut)
            @test a.converged && b.converged
            @test circshift(a.η, (m, 0)) ≈ b.η

            scale = maximum(abs, a.Vx)
            @test maximum(
                abs, circshift(unwrap_vertex(a.Vx), (m, 0)) .- unwrap_vertex(b.Vx)
            ) / scale < 1.0e-10
            @test maximum(
                abs, circshift(unwrap_ghosted(a.Vy), (m, 0)) .- unwrap_ghosted(b.Vy)
            ) / scale < 1.0e-10
            @test a.εxy[1, :] ≈ a.εxy[end, :]
            @test a.τxy[1, :] ≈ a.τxy[end, :]
        end

        # cell widths translated with the material on a stretched grid
        widths = _periodic_widths(n, li[1])
        a = solve_variational(0; cut = true, geometry = _shifted_periodic_grid(widths, 0, n, li[2]))
        b = solve_variational(m; cut = true, geometry = _shifted_periodic_grid(widths, m, n, li[2]))
        @test a.converged && b.converged
        scale = maximum(abs, a.Vx)
        @test maximum(
            abs, circshift(unwrap_vertex(a.Vx), (m, 0)) .- unwrap_vertex(b.Vx)
        ) / scale < 1.0e-10
        @test maximum(
            abs, circshift(unwrap_ghosted(a.Vy), (m, 0)) .- unwrap_ghosted(b.Vy)
        ) / scale < 1.0e-10
        @test a.εxy[1, :] ≈ a.εxy[end, :]
    end
end

# the backend's own module, for the unexported DYREL kernels
const JR2K = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    Base.get_extension(JustRelax, :JustRelaxAMDGPUExt).JustRelax2D
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    Base.get_extension(JustRelax, :JustRelaxCUDAExt).JustRelax2D
else
    JustRelax.JustRelax2D
end

# Viscosity given directly by the field argument `η_target`, which has no ghost cells.
@inline _passthrough_εII(a::CustomRheology, TauII; η_target = 1.0, kwargs...) = TauII / η_target * 0.5
@inline _passthrough_τII(a::CustomRheology, EpsII; η_target = 1.0, kwargs...) = 2.0 * η_target * EpsII

@testset "vertex viscosity arguments wrap across the seam" begin
    # mean of the four cells around vertex (1, j) of a grid periodic in x, wrapped across the seam
    seam_mean(η, j) = (η[end, j - 1] + η[1, j - 1] + η[end, j] + η[1, j]) / 4

    @testset "local_viscosity_args_vertex" begin
        P = [10.0^i + j for i in 1:4, j in 1:3]
        wrapped = JustRelax2D.local_viscosity_args_vertex((; P), (true, false), 1, 2).P
        clamped = JustRelax2D.local_viscosity_args_vertex((; P), (false, false), 1, 2).P
        @test wrapped ≈ seam_mean(P, 2)
        @test clamped ≈ (P[1, 1] + P[1, 2]) / 2
        @test JustRelax2D.local_viscosity_args_vertex((; P), 1, 2).P == clamped
    end

    ni = nx, ny = 8, 4
    rheology = (
        SetMaterialParams(;
            Phase = 1,
            CompositeRheology = CompositeRheology((CustomRheology(_passthrough_εII, _passthrough_τII, NamedTuple()),)),
        ),
    )
    phase_ratios = PhaseRatios(backend_JP, 1, ni)
    phase_ratios.center.data .= 1.0
    phase_ratios.vertex.data .= 1.0
    # a different viscosity in every column, by orders of magnitude across the seam
    η_host = [10.0^i for i in 1:nx, _ in 1:ny]
    args = (; T = @zeros(ni .+ 2...), P = @zeros(ni...), η_target = PTArray(backend)(η_host))
    seam_expected = [seam_mean(η_host, j) for j in 2:ny]

    # both copies of every interior seam vertex hold the wrapped mean
    function seam_matches(ηv)
        ηv = Array(ηv)
        return ηv[1, 2:ny] ≈ seam_expected && ηv[end, 2:ny] ≈ seam_expected
    end

    @testset "compute_viscosity!" begin
        stokes = StokesArrays(backend, ni, _periodic_flow_bcs())
        @test JustRelax.periodic_dims(stokes) == (true, false)
        compute_viscosity!(stokes, phase_ratios, args, rheology, (-Inf, Inf))
        @test seam_matches(stokes.viscosity.ηv)
    end

    @testset "compute_viscosity! with a rock ratio" begin
        stokes = StokesArrays(backend, ni, _periodic_flow_bcs())
        ϕ = RockRatio(backend, ni)
        update_rock_ratio!(ϕ, phase_ratios, 0)
        compute_viscosity!(stokes, phase_ratios, ϕ, args, rheology, (-Inf, Inf))
        @test seam_matches(stokes.viscosity.ηv)
    end

    @testset "fused vertex viscosity update of the stress kernel" begin
        stokes = StokesArrays(backend, ni, _periodic_flow_bcs())
        stokes.viscosity.η .= args.η_target
        stokes.viscosity.ηv .= 1.0
        θc, γ_eff = @zeros(ni...), @zeros(ni...)
        JR2K.compute_stress_viscosity_DYREL!(
            stokes, θc, γ_eff, rheology, phase_ratios, 1.0, 1.0, 1.0, args, (-Inf, Inf), false
        )
        @test seam_matches(stokes.viscosity.ηv)
    end
end
