push!(LOAD_PATH, "..")

@static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    using AMDGPU
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    import CUDA
end

using Test, Suppressor, TimerOutputs
using JustRelax, JustRelax.JustRelax2D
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

using GeoParams

using JustPIC
const backend_JP = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    AMDGPU.ROCBackend
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    CUDA.CUDABackend
else
    JustPIC.CPU
end

const JR2K = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    Base.get_extension(JustRelax, :JustRelaxAMDGPUExt).JustRelax2D
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    Base.get_extension(JustRelax, :JustRelaxCUDAExt).JustRelax2D
else
    JustRelax.JustRelax2D
end

# HELPER FUNCTIONS ---------------------------------------------------------------
@parallel_indices (i, j) function init_T!(T, z)
    T[i, j + 1] = z[j] * (1900.0 - 1600.0) / minimum(z) + 1600.0
    return nothing
end

function elliptical_perturbation!(T, δT, xc, yc, r, xvi)

    @parallel_indices (i, j) function _elliptical_perturbation!(T, δT, xc, yc, r, x, y)
        if (((x[i] - xc))^2 + ((y[j] - yc))^2) ≤ r^2
            T[i + 1, j + 1] += δT
        end
        return nothing
    end

    ni = size(T) .- 2
    return @parallel (@idx ni) _elliptical_perturbation!(T, δT, xc, yc, r, xvi...)
end

# MAIN SCRIPT --------------------------------------------------------------------
function diffusion_2D(; nx = 32, ny = 32, lx = 100.0e3, ly = 100.0e3, ρ0 = 3.3e3, Cp0 = 1.2e3, K0 = 3.0)
    kyr = 1.0e3 * 3600 * 24 * 365.25
    Myr = 1.0e3 * kyr
    ttot = 1 * Myr # total simulation time
    dt = 50 * kyr # physical time step
    init_mpi = JustRelax.MPI.Initialized() ? false : true
    igg = IGG(init_global_grid(nx, ny, 1; init_MPI = init_mpi)...)

    # Physical domain
    ni = (nx, ny)
    li = (lx, ly)  # domain length in x- and y-
    di = @. li / ni # grid step in x- and -y
    origin = 0, -ly
    grid = Geometry(ni, li; origin = origin)
    (; xci, xvi) = grid # nodes at the center and vertices of the cells

    # Define the thermal parameters with GeoParams
    rheology = SetMaterialParams(;
        Phase = 1,
        Density = PT_Density(; ρ0 = 3.1e3, β = 0.0, T0 = 0.0, α = 1.5e-5),
        HeatCapacity = ConstantHeatCapacity(; Cp = Cp0),
        Conductivity = ConstantConductivity(; k = K0),
    )
    # fields needed to compute density on the fly
    P = @zeros(ni...)

    ## Allocate arrays needed for every Thermal Diffusion
    thermal = ThermalArrays(backend, ni)
    thermal.H .= 1.0e-6 # radiogenic heat production
    # physical parameters
    ρ = @fill(ρ0, ni...)
    Cp = @fill(Cp0, ni...)
    K = @fill(K0, ni...)
    ρCp = @. Cp * ρ

    Ttop = 300.0
    Tbot = 3500.0
    thermal_bc = TemperatureBoundaryConditions(;
        no_flux = (left = true, right = true, top = false, bot = false),
        constant_value = (left = true, right = true, top = Ttop, bot = Tbot),
    )
    @parallel (1:(nx + 2), 1:ny) init_T!(thermal.T, xci[2])
    thermal_bcs!(thermal, thermal_bc)

    pt_thermal = PTThermalCoeffs(backend, K, ρCp, dt, di, li; CFL = 0.95 / √2.1)

    # Add thermal perturbation
    δT = 100.0e0 # thermal perturbation
    r = 10.0e3 # thermal perturbation radius
    center_perturbation = lx / 2, -ly / 2
    elliptical_perturbation!(thermal.T, δT, center_perturbation..., r, xci)

    # Time loop
    t = 0.0
    it = 0
    nt = Int(ceil(ttot / dt))

    while it < nt
        args = (; P = P, T = thermal.T)

        heatdiffusion_PT!(
            thermal,
            pt_thermal,
            thermal_bc,
            rheology,
            args,
            dt,
            grid;
            kwargs = (;
                verbose = false,
            ),
        )

        t += dt
        it += 1
    end

    finalize_global_grid(; finalize_MPI = true)
    return thermal
end

@testset "heatdiffusion_PT! reports a NaN residual" begin
    # src/thermal_diffusion/DiffusionPT_solver.jl: NaN compares false against ϵ, so
    # the iteration loop exits at the first `nout` check. The convergence report must
    # not read that silence as success.
    nx = ny = 8
    li = lx, ly = 1.0e3, 1.0e3
    ni = nx, ny
    di = @. li / ni
    init_mpi = JustRelax.MPI.Initialized() ? false : true
    igg = IGG(init_global_grid(nx, ny, 1; init_MPI = init_mpi)...)
    grid = Geometry(ni, li; origin = (0.0, -ly))

    thermal = ThermalArrays(backend, ni)
    thermal.T .= 300.0
    thermal.H .= NaN # poisons the residual on the first update
    thermal_bc = TemperatureBoundaryConditions(;
        no_flux = (left = true, right = true, top = false, bot = false),
        constant_value = (left = true, right = true, top = 300.0, bot = 3500.0),
    )
    K = @fill(3.0, ni...)
    ρCp = @fill(3.1e3 * 1.2e3, ni...)
    dt = 1.0e3
    pt_thermal = PTThermalCoeffs(backend, K, ρCp, dt, di, li; CFL = 0.95 / √2.1)

    # not wrapped in @suppress: Suppressor swallows the log record @test_logs needs
    try
        @test_logs (:warn,) match_mode = :any heatdiffusion_PT!(
            thermal,
            pt_thermal,
            thermal_bc,
            K,
            ρCp,
            dt,
            grid;
            kwargs = (; igg = igg, nout = 1, iterMax = 10, verbose = false),
        )
    finally
        finalize_global_grid(; finalize_MPI = false)
    end
end

@testset "heatdiffusion_PT! rejects keywords that it does not read" begin
    ni = (4, 4)
    li = (1.0, 1.0)
    di = li ./ ni
    dt = 1.0
    igg = IGG(init_global_grid(ni..., 1; init_MPI = !JustRelax.MPI.Initialized(), quiet = true)...)
    thermal = ThermalArrays(backend, ni)
    bc = TemperatureBoundaryConditions(;
        no_flux = (left = true, right = true, top = true, bot = true),
    )
    K, ρCp = @ones(ni...), @ones(ni...)
    pt = PTThermalCoeffs(backend, K, ρCp, dt, di, li)
    rheology = SetMaterialParams(;
        Phase = 1,
        Density = ConstantDensity(; ρ = 1.0),
        HeatCapacity = ConstantHeatCapacity(; Cp = 1.0),
        Conductivity = ConstantConductivity(; k = 1.0),
    )
    args = (; P = @zeros(ni...), T = thermal.T)
    solve(properties, spacing; kwargs...) = heatdiffusion_PT!(
        thermal, pt, bc, properties..., dt, spacing;
        kwargs = (; igg, iterMax = 1, verbose = false, kwargs...),
    )
    for spacing in (Geometry(ni, li), di)
        @test_throws "entalphy" solve((K, ρCp), spacing; entalphy = true)
        @test_throws "entalphy" solve((rheology, args), spacing; entalphy = true)
        # keywords of the material-parameter method
        @test_throws "stokes" solve((K, ρCp), spacing; stokes = nothing)
        @test_throws "phase" solve((K, ρCp), spacing; phase = nothing)
    end
    # adiabatic heating wraps across a horizontal periodic seam; the pressure is not periodic vertically
    solve_periodic(periodic, no_flux) = heatdiffusion_PT!(
        thermal, pt, TemperatureBoundaryConditions(; no_flux, periodic), rheology, args, dt, Geometry(ni, li);
        kwargs = (; igg, stokes = StokesArrays(backend, ni), iterMax = 1, verbose = false),
    )
    @test @suppress(
        solve_periodic(
            (left = true, right = true, top = false, bot = false),
            (left = false, right = false, top = true, bot = true),
        )
    ) isa NamedTuple
    @test_throws "vertical" solve_periodic(
        (left = false, right = false, top = true, bot = true),
        (left = true, right = true, top = false, bot = false),
    )
    finalize_global_grid(; finalize_MPI = false)
end

@testset "heatdiffusion_PT! timer" begin
    ni = (4, 4)
    li = (1.0, 1.0)
    di = li ./ ni
    dt = 1.0
    igg = IGG(init_global_grid(ni..., 1; init_MPI = !JustRelax.MPI.Initialized(), quiet = true)...)
    bc = TemperatureBoundaryConditions(; no_flux = (left = true, right = true, top = true, bot = true))
    K, ρCp = @ones(ni...), @ones(ni...)
    rheology = SetMaterialParams(;
        Phase = 1,
        Density = ConstantDensity(; ρ = 1.0),
        HeatCapacity = ConstantHeatCapacity(; Cp = 1.0),
        Conductivity = ConstantConductivity(; k = 1.0),
    )
    function solve(properties; kwargs...)
        thermal = ThermalArrays(backend, ni)
        thermal.T .= PTArray(backend)([Float64(i + j) for i in 1:size(thermal.T, 1), j in 1:size(thermal.T, 2)])
        pt = PTThermalCoeffs(backend, K, ρCp, dt, di, li)
        props = properties === :rheology ? (rheology, (; P = @zeros(ni...), T = thermal.T)) : (K, ρCp)
        heatdiffusion_PT!(
            thermal, pt, bc, props..., dt, Geometry(ni, li);
            kwargs = (; igg, iterMax = 3, nout = 1, verbose = false, kwargs...),
        )
        return Array(thermal.T)
    end
    ref = @suppress solve(:rheology)
    @test @suppress(solve(:rheology; timer = nothing)) == ref
    timer = SolverTimer(TimerOutput())
    @test @suppress(solve(:rheology; timer)) == ref
    @test length(timer.calls) == 1 && 1 ≤ timer.calls[1].iter ≤ 3
    pt = ["pseudo-time-step update", "heat flux", "temperature update", "boundary conditions", "halo exchange", "convergence check"]
    paths = Set([["heatdiffusion_PT!", "heatdiffusion_PT!/adiabatic heating", "heatdiffusion_PT!/PT iteration"]; "heatdiffusion_PT!/PT iteration/" .* pt])
    @test Set(r.path for r in TimerOutputs.Tables.rows(timer.sections)) == paths
    @test_throws "precomputed `K` and `ρCp` arrays does not support timing" solve(:arrays; timer = SolverTimer())
    finalize_global_grid(; finalize_MPI = false)
end

@testset "heatdiffusion_PT! runs on a non-uniform grid" begin
    # src/thermal_diffusion/DiffusionPT_solver.jl: update_T!/check_res! must divide the
    # flux divergence by the thermal cell width, `grid._di.vertex` (one entry per cell),
    # not by the center-to-center distances in `grid._di.center`.
    xv = [0.0, 0.2, 0.5, 0.6, 1.0, 1.3, 1.45, 1.8] .* 1.0e3
    yv = [0.0, 0.1, 0.35, 0.45, 0.7, 0.8, 1.0] .* 1.0e3
    nx, ny = length(xv) - 1, length(yv) - 1
    ni = (nx, ny)
    li = (xv[end] - xv[1], yv[end] - yv[1])
    di = (minimum(diff(xv)), minimum(diff(yv)))
    init_mpi = JustRelax.MPI.Initialized() ? false : true
    igg = IGG(init_global_grid(nx, ny, 1; init_MPI = init_mpi)...)
    grid = Geometry(PTArray(backend), xv, yv)

    thermal = ThermalArrays(backend, ni)
    thermal.T .= 1000.0
    thermal_bc = TemperatureBoundaryConditions(; no_flux = (left = true, right = true, top = true, bot = true))
    K = @fill(3.0, ni...)
    ρCp = @fill(3.1e3 * 1.2e3, ni...)
    dt = 1.0e3
    pt_thermal = PTThermalCoeffs(backend, K, ρCp, dt, di, li; CFL = 0.95 / √2.1)

    try
        @suppress begin
            result = heatdiffusion_PT!(
                thermal,
                pt_thermal,
                thermal_bc,
                K,
                ρCp,
                dt,
                grid;
                kwargs = (; igg = igg, nout = 1, iterMax = 20, verbose = false),
            )
            @test !isempty(result.iter_count)
        end
    finally
        finalize_global_grid(; finalize_MPI = false)
    end
end

@testset "Prescribed flux enters the residual in 2D" begin
    ni = (4, 3)
    grid = Geometry(ni, (1.0, 1.0))
    thermal = ThermalArrays(backend, ni)
    thermal.qTx2 .= NaN
    thermal.qTy2 .= NaN
    K, θ, ρCp = @ones(ni...), @zeros(ni...), @ones(ni...)
    flux = (left = 1.25, right = -0.5, bot = 2.0, top = -3.0)
    @parallel (@idx (ni .+ 1)) JR2K.compute_flux!(
        thermal.qTx, thermal.qTy, thermal.qTx2, thermal.qTy2,
        thermal.T, K, θ, grid._di, flux, (left = false, right = false, top = false, bot = false),
    )
    qx, qy = Array(thermal.qTx2), Array(thermal.qTy2)
    @test all(==(flux.left), qx[1, :]) && all(==(flux.right), qx[end, :])
    @test all(==(flux.bot), qy[:, 1]) && all(==(flux.top), qy[:, end])
    dirichlet = (; mask = nothing)
    @parallel (@idx ni) JR2K.check_res!(
        thermal.ResT, thermal.T, thermal.Told, thermal.qTx2, thermal.qTy2,
        thermal.H, thermal.shear_heating, ρCp, dirichlet, 1.0, grid._di.vertex,
    )
    @test Array(thermal.ResT)[1, 1] ≈ flux.left * ni[1] + flux.bot * ni[2]
end

@testset "Periodic seam flux on a stretched grid in 2D" begin
    ni = (5, 3)
    xv = [0.0, 0.1, 0.3, 0.6, 1.0, 1.5]  # h1 = 0.1 ≠ hn = 0.5
    grid = Geometry(typeof(@zeros(1)), xv, collect(range(0.0, 1.0; length = ni[2] + 1)); distributed = false)
    thermal = ThermalArrays(backend, ni)
    T = zeros((ni .+ 2)...)
    T[2:(end - 1), 2:(end - 1)] .= [Float64(i^2 + 3j) for i in 1:ni[1], j in 1:ni[2]]
    thermal.T .= PTArray(backend)(T)
    periodic = (left = true, right = true, top = false, bot = false)
    @parallel (@idx maximum(size(thermal.T))) JR2K.periodic_boundary!(thermal.T, periodic)
    Kh = [1.0 + i for i in 1:ni[1], j in 1:ni[2]]
    @parallel (@idx (ni .+ 1)) JR2K.compute_flux!(
        thermal.qTx, thermal.qTy, thermal.qTx2, thermal.qTy2, thermal.T,
        PTArray(backend)(Kh), @zeros(ni...), grid._di,
        (left = false, right = false, top = false, bot = false), periodic,
    )
    qx = Array(thermal.qTx2)
    T = Array(thermal.T)
    # Both copies of the seam face carry the flux between the two boundary cells.
    q_seam = -(Kh[1, :] + Kh[end, :]) / 2 .* (T[2, 2:(end - 1)] - T[end - 1, 2:(end - 1)]) / 0.3
    @test qx[1, :] ≈ q_seam
    @test qx[end, :] ≈ q_seam
end

@testset "Precomputed diffusion uses nonuniform cell widths" begin
    ni = (8, 8)
    xv = collect(range(0.0, 1.0; length = ni[1] + 1)) .^ 2
    grid = Geometry(typeof(@zeros(1)), xv, xv)
    init_mpi = !JustRelax.MPI.Initialized()
    igg = IGG(init_global_grid(ni..., 1; init_MPI = init_mpi)...)
    try
        thermal = ThermalArrays(backend, ni)
        initial = zeros((ni .+ 2)...)
        xc = (xv[1:(end - 1)] + xv[2:end]) / 2
        initial[2:(end - 1), 2:(end - 1)] .= xc .^ 2 .+ (xc .^ 2)'
        thermal.T .= PTArray(backend)(initial)
        K = @fill(1.0, ni...)
        ρCp = @fill(1.0, ni...)
        dt = 0.1
        pt = PTThermalCoeffs(backend, K, ρCp, dt, (minimum(diff(xv)), minimum(diff(xv))), grid.li)
        bc = TemperatureBoundaryConditions(;
            no_flux = (left = true, right = true, top = true, bot = true),
        )
        @suppress heatdiffusion_PT!(
            thermal, pt, bc, K, ρCp, dt, grid;
            kwargs = (; igg, iterMax = 1, nout = 1, verbose = false),
        )
        T, R = Array(thermal.T), Array(thermal.ResT)
        qx, qy = Array(thermal.qTx), Array(thermal.qTy)
        qx2, qy2 = Array(thermal.qTx2), Array(thermal.qTy2)
        dτ = Array(pt.dτ_ρ)
        widths = diff(xv)
        for j in 2:(ni[2] - 1), i in 2:(ni[1] - 1)
            divq = (qx[i + 1, j] - qx[i, j]) / widths[i] + (qy[i, j + 1] - qy[i, j]) / widths[j]
            expected = (initial[i + 1, j + 1] + dτ[i, j] * (initial[i + 1, j + 1] / dt - divq)) / (1 + dτ[i, j] / dt)
            @test T[i + 1, j + 1] ≈ expected
            divq2 = (qx2[i + 1, j] - qx2[i, j]) / widths[i] + (qy2[i, j + 1] - qy2[i, j]) / widths[j]
            @test R[i, j] ≈ -(T[i + 1, j + 1] - initial[i + 1, j + 1]) / dt - divq2
        end
    finally
        finalize_global_grid(; finalize_MPI = false)
    end
end

const flux_faces = (:left, :right, :bot, :top)

# Boundary conditions with the given fluxes, and zero gradient on the other faces.
function flux_bcs(flux)
    no_flux = NamedTuple{flux_faces}(map(f -> !haskey(flux, f), flux_faces))
    return TemperatureBoundaryConditions(; no_flux, constant_flux = flux)
end

# One time step of a nondimensional box with ρ = Cp = k = 1, whose energy gain is the integral
# of ΔT. `prior_bc` selects boundary conditions of a preceding solve on the same thermal arrays.
function solve_flux_box(path, flux; prior_bc = nothing, ni = (8, 10), li = (1.0, 1.5), dt = 1.0e-2, ϵ = 1.0e-9)
    igg = IGG(init_global_grid(ni..., 1; init_MPI = !JustRelax.MPI.Initialized(), quiet = true)...)
    di = li ./ ni
    grid = Geometry(ni, li)
    thermal = ThermalArrays(backend, ni)
    thermal.T .= 1.0
    CFL = 0.95 / √2.1

    K, ρCp = @ones(ni...), @ones(ni...)
    args = (; P = @zeros(ni...), T = thermal.T)
    rheology = SetMaterialParams(;
        Phase = 1,
        Density = ConstantDensity(; ρ = 1.0),
        HeatCapacity = ConstantHeatCapacity(; Cp = 1.0),
        Conductivity = ConstantConductivity(; k = 1.0),
    )
    phase = nothing
    properties, pt = if path === :precomputed
        (K, ρCp), PTThermalCoeffs(backend, K, ρCp, dt, di, li; ϵ, CFL)
    elseif path === :single_material
        (rheology, args), PTThermalCoeffs(backend, rheology, args, dt, ni, di, li; ϵ, CFL)
    else
        phase_ratios = phase = PhaseRatios(backend_JP, 1, ni)
        for r in (phase_ratios.center, phase_ratios.Vx, phase_ratios.Vy)
            fill!(r.data, 1.0)
        end
        ((rheology,), args), PTThermalCoeffs(backend, (rheology,), phase, args, dt, ni, di, li; ϵ, CFL)
    end
    solver_kwargs = (; igg, iterMax = 5.0e3, nout = 10, verbose = false)
    solver_kwargs = path === :precomputed ? solver_kwargs : (; solver_kwargs..., phase)
    step!(bc) = heatdiffusion_PT!(thermal, pt, bc, properties..., dt, grid; kwargs = solver_kwargs)

    isnothing(prior_bc) || step!(prior_bc)
    T0 = Array(thermal.T)[2:(end - 1), 2:(end - 1)]
    out = step!(flux_bcs(flux))
    gain = sum(Array(thermal.T)[2:(end - 1), 2:(end - 1)] .- T0) * prod(di)
    finalize_global_grid(; finalize_MPI = false)

    # outward normal fluxes leave through the faces on the positive side of each axis
    inflow_area = (left = li[2], right = -li[2], bot = li[1], top = -li[1])
    inflow = dt * sum(flux[f] * inflow_area[f] for f in keys(flux))
    return (; converged = out.norm_ResT[end] ≤ ϵ, gain, inflow)
end

# One time step of 0.1 L²/κ in a box of size L between T = Ttop and Ttop + ΔT, starting from the
# conductive profile plus `amplitude * ΔT` times a decaying mode. Returns (T - Ttop) / ΔT.
function solve_decaying_mode(path; L, ΔT, Ttop, k, ρCp0, amplitude = 1.0e-2, n = 16, ϵ = 1.0e-8)
    ni = n, n
    li = L, L
    di = li ./ ni
    dt = 0.1 * L^2 * ρCp0 / k
    igg = IGG(init_global_grid(ni..., 1; init_MPI = !JustRelax.MPI.Initialized(), quiet = true)...)
    grid = Geometry(ni, li)
    thermal = ThermalArrays(backend, ni)
    xg = ((0:(n + 1)) .- 0.5) ./ n
    thermal.T .= PTArray(backend)([Ttop + ΔT * (1 - y + amplitude * cos(π * x) * sin(π * y)) for x in xg, y in xg])
    bc = TemperatureBoundaryConditions(;
        no_flux = (left = true, right = true, top = false, bot = false),
        constant_value = (left = false, right = false, top = Ttop, bot = Ttop + ΔT),
    )
    thermal_bcs!(thermal, bc)
    CFL = 0.95 / √2.1
    properties, pt = if path === :precomputed
        K, ρCp = @fill(k, ni...), @fill(ρCp0, ni...)
        (K, ρCp), PTThermalCoeffs(backend, K, ρCp, dt, di, li; ϵ, CFL)
    else
        rheology = SetMaterialParams(;
            Phase = 1,
            Density = ConstantDensity(; ρ = 1.0),
            HeatCapacity = ConstantHeatCapacity(; Cp = ρCp0),
            Conductivity = ConstantConductivity(; k),
        )
        args = (; P = @zeros(ni...), T = thermal.T)
        (rheology, args), PTThermalCoeffs(backend, rheology, args, dt, ni, di, li; ϵ, CFL)
    end
    out = heatdiffusion_PT!(
        thermal, pt, bc, properties..., dt, grid; kwargs = (; igg, iterMax = 5.0e3, nout = 10, verbose = false)
    )
    finalize_global_grid(; finalize_MPI = false)
    T = (Array(thermal.T)[2:(end - 1), 2:(end - 1)] .- Ttop) ./ ΔT
    return (; T, iters = out.iter_count[end], converged = out.norm_ResT[end] ≤ ϵ)
end

@testset "heatdiffusion_PT! tolerance is independent of the units" begin
    n, amplitude = 16, 1.0e-2
    x = ((1:n) .- 0.5) ./ n
    conductive = [1 - y for _ in x, y in x]
    # damping of the mode by one backward Euler step on the discrete Laplacian
    damping = 1 / (1 + 0.1 * 8n^2 * sin(π / 2n)^2)
    expected = conductive .+ amplitude * damping .* [cos(π * xi) * sin(π * y) for xi in x, y in x]
    nondimensional = (; L = 1.0, ΔT = 1.0, Ttop = 0.0, k = 1.0, ρCp0 = 1.0)
    SI = (; L = 1.0e6, ΔT = 1.0e3, Ttop = 273.0, k = 5.0, ρCp0 = 5.0e6)
    @testset "$path" for path in (:precomputed, :single_material)
        for units in (nondimensional, SI)
            (; T, converged) = @suppress solve_decaying_mode(path; units..., amplitude, n)
            @test converged
            @test T ≈ expected atol = 1.0e-9
            # the steady conductive profile leaves only round-off to solve for
            steady = @suppress solve_decaying_mode(path; units..., amplitude = 0.0, n)
            @test steady.converged
            @test steady.iters ≤ 500
            @test steady.T ≈ conductive atol = 1.0e-11
        end
    end
end

@testset "heatdiffusion_PT! converges with a prescribed boundary flux" begin
    @suppress for path in (:precomputed, :single_material, :phase_ratios)
        fluxes = (
            map(f -> NamedTuple{(f,)}((0.1,)), flux_faces)...,
            (left = 0.3, right = -0.2, bot = 0.15, top = 0.25),
        )
        @testset "$path, $flux" for flux in fluxes
            (; converged, gain, inflow) = solve_flux_box(path, flux)
            @test converged
            @test gain ≈ inflow rtol = 1.0e-6
        end

        # the prior solve leaves a nonzero undamped flux on the face
        prior_bc = TemperatureBoundaryConditions(;
            no_flux = merge(NamedTuple{flux_faces}(map(_ -> true, flux_faces)), (; left = false)),
            constant_value = (; left = 2.0),
        )
        @testset "$path, arrays reused with left = $left" for left in (0.0, 0.1)
            (; converged, gain, inflow) = solve_flux_box(path, (; left); prior_bc)
            @test converged
            @test gain ≈ inflow rtol = 1.0e-6 atol = 1.0e-9
        end
    end
end

@testset "Diffusion_2D" begin
    @suppress begin
        nx, ny = 32, 32
        thermal = diffusion_2D(; nx = nx, ny = ny)

        nx_T, ny_T = size(thermal.T)
        @test Array(thermal.T)[nx_T >>> 1 + 1, ny_T >>> 1 + 1] ≈ 1817.9448461176817 atol = 1.0e-1
        @test Array(thermal.T)[(nx >>> 1) + 1, (ny >>> 1) + 1] ≈ 1827.4674313638786 atol = 1.0e-1
    end
end
