push!(LOAD_PATH, "..")

@static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    using AMDGPU
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    import CUDA
end

const CSCS_CI = haskey(ENV, "JULIA_CSCS_CI") ? parse(Bool, ENV["JULIA_CSCS_CI"]) : false

using Test, Suppressor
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

const JR2K = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    Base.get_extension(JustRelax, :JustRelaxAMDGPUExt).JustRelax2D
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    Base.get_extension(JustRelax, :JustRelaxCUDAExt).JustRelax2D
else
    JustRelax.JustRelax2D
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

distance(p1, p2) = mapreduce(x -> (x[1] - x[2])^2, +, zip(p1, p2)) |> sqrt

@parallel_indices (i, j) function init_T!(T, z, ly)
    T[i, j + 1] = -z[j] * (1900.0 - 1600.0) / ly + 1600.0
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

function init_phases!(phases, particles, xc, yc, r)
    ni = size(phases)
    center = xc, yc

    @parallel_indices (i, j) function init_phases!(phases, px, py, index, center, r)
        @inbounds for ip in cellaxes(phases)
            # quick escape
            @index(index[ip, i, j]) == 0 && continue

            x = @index px[ip, i, j]
            y = @index py[ip, i, j]

            # plume - rectangular
            if (((x - center[1]))^2 + ((y - center[2]))^2) ≤ r^2
                @index phases[ip, i, j] = 2.0
            else
                @index phases[ip, i, j] = 1.0
            end
        end
        return nothing
    end

    return @parallel (@idx ni) init_phases!(phases, particles.coords..., particles.index, center, r)
end

function diffusion_2D(igg, figdir; nx = 32, ny = 32, lx = 100.0e3, ly = 100.0e3, Cp0 = 1.2e3, K0 = 3.0)
    kyr = 1.0e3 * 3600 * 24 * 365.25
    Myr = 1.0e3 * kyr
    ttot = 1 * Myr # total simulation time
    dt = 50 * kyr # physical time step

    # Physical domain
    ni = nx, ny
    li = lx, ly  # domain length in x- and y-
    origin = 0.0, -ly
    di = @. li / (nx_g(), ny_g()) # grid step in x- and -y
    grid = Geometry(ni, li; origin = origin)
    (; xci, xvi) = grid # nodes at the center and vertices of the cells

    # Define the thermal parameters with GeoParams
    rheology = (
        SetMaterialParams(;
            Phase = 1,
            Density = PT_Density(; ρ0 = 3.0e3, β = 0.0, T0 = 0.0, α = 1.5e-5),
            HeatCapacity = ConstantHeatCapacity(; Cp = Cp0),
            Conductivity = ConstantConductivity(; k = K0),
            RadioactiveHeat = ConstantRadioactiveHeat(1.0e-6),
        ),
        SetMaterialParams(;
            Phase = 2,
            Density = PT_Density(; ρ0 = 3.3e3, β = 0.0, T0 = 0.0, α = 1.5e-5),
            HeatCapacity = ConstantHeatCapacity(; Cp = Cp0),
            Conductivity = ConstantConductivity(; k = K0),
            RadioactiveHeat = ConstantRadioactiveHeat(1.0e-7),
        ),
    )

    # fields needed to compute density on the fly
    P = @zeros(ni...)
    args = (; P = P)

    # Allocate arrays needed for every Thermal Diffusion
    thermal = ThermalArrays(backend, ni)
    Ttop = 300.0
    Tbot = 3500.0
    thermal_bc = TemperatureBoundaryConditions(;
        no_flux = (left = true, right = true, top = false, bot = false),
        constant_value = (left = true, right = true, top = Ttop, bot = Tbot),
    )
    @parallel (1:(nx + 2), 1:ny) init_T!(thermal.T, xci[2], ly)
    thermal_bcs!(thermal, thermal_bc)
    update_halo!(thermal.T)

    # Add thermal perturbation
    δT = 100.0e0 # thermal perturbation
    r = 10.0e3 # thermal perturbation radius
    center_perturbation = lx / 2, -ly / 2
    elliptical_perturbation!(thermal.T, δT, center_perturbation..., r, xci)

    update_halo!(thermal.T)
    thermal_bcs!(thermal, thermal_bc)

    # Initialize particles -------------------------------
    nxcell, max_xcell, min_xcell = 24, 40, 1
    particles = init_particles(
        backend_JP, nxcell, max_xcell, min_xcell, grid.xi_vel...
    )
    pPhases, = init_cell_arrays(particles, Val(1))
    phase_ratios = PhaseRatios(backend_JP, length(rheology), ni)
    init_phases!(pPhases, particles, center_perturbation..., r)
    update_phase_ratios!(phase_ratios, particles, pPhases)
    # ----------------------------------------------------

    # PT coefficients for thermal diffusion
    args = (; P = P, T = thermal.T)
    pt_thermal = PTThermalCoeffs(
        backend, rheology, phase_ratios, args, dt, ni, di, li; ϵ = 1.0e-5, CFL = 0.65 / √2
    )

    # Time loop
    t = 0.0
    it = 0
    nt = Int(ceil(ttot / dt))

    # global array
    nx_v = nx * igg.dims[1]
    ny_v = ny * igg.dims[2]
    T_v = zeros(nx_v, ny_v)
    # local array without halo
    T_nohalo = zeros(nx, ny)

    # Time loop
    ## IO -----------------------------------------------
    take(figdir)
    # ---------------------------------------------------

    while it < nt
        heatdiffusion_PT!(
            thermal,
            pt_thermal,
            thermal_bc,
            rheology,
            args,
            dt,
            grid;
            kwargs = (;
                igg = igg,
                phase = phase_ratios,
                iterMax = 1.0e3,
                nout = 1.0e2,
            )
        )

        it += 1
        t += dt

        @views T_nohalo .= Array(thermal.T[2:(end - 1), 2:(end - 1)]) # Copy data to CPU removing the halo
        gather!(T_nohalo, T_v)
    end

    return (ni = ni, xci = xci, xvi = xvi, li = li, di = di), thermal
end

function run_diffusion2D_multiphase_MPI()
    if CSCS_CI != true
        @suppress begin
            if backend == CPUBackend
                figdir = "MPI_Diffusion2D"
                n = 32
                igg = IGG(init_global_grid((n, n)..., 1; init_MPI = true, select_device = false)...) #init MPI
                diffusion_2D(igg, figdir; nx = n, ny = n)
            else
                println("This test is only for CPU CI yet")
            end
        end
    else
        n = 32
        igg = IGG(init_global_grid((n, n)..., 1; init_MPI = true, select_device = false)...) #init MPI
        diffusion_2D(igg, "MPI_Diffusion2D"; nx = n, ny = n)
    end
    JustRelax.ImplicitGlobalGrid.grid_is_initialized() && finalize_global_grid(; finalize_MPI = false)
    return nothing
end

run_diffusion2D_multiphase_MPI()

# A prescribed flux on every face of a fixed global grid of 34 × 34 cells, split over however
# many ranks are running. Returns whether the solver converged, the energy gain, the net
# inflow, the temperature without the outermost cell layer (32 × 32) gathered on rank 0, and
# the rank id.
function prescribed_flux_MPI(; n_g = 34, dt = 1.0e-2, ϵ = 1.0e-9)
    JustRelax.ImplicitGlobalGrid.grid_is_initialized() && finalize_global_grid(; finalize_MPI = false)
    # the test above skips itself on GPU backends without initializing MPI
    JustRelax.MPI.Initialized() || JustRelax.MPI.Init()
    nprocs = JustRelax.MPI.Comm_size(JustRelax.MPI.COMM_WORLD)
    dims = JustRelax.MPI.Dims_create(nprocs, [0, 0, 1])
    all(iszero, (n_g - 2) .% dims[1:2]) ||
        error("$(n_g - 2) interior cells per direction do not split evenly over dims = $dims")
    # an overlap of 2 cells: n_g = dims (n_local - 2) + 2
    ni = ((n_g - 2) ÷ dims[1] + 2, (n_g - 2) ÷ dims[2] + 2)
    igg = IGG(
        init_global_grid(
            ni..., 1; dimx = dims[1], dimy = dims[2],
            init_MPI = false, select_device = false, quiet = true,
        )...,
    )
    li = (1.0, 1.0)
    grid = Geometry(ni, li)
    xc, yc = collect.(grid.xci)

    rheology = (
        SetMaterialParams(;
            Phase = 1,
            Density = ConstantDensity(; ρ = 1.0),
            HeatCapacity = ConstantHeatCapacity(; Cp = 1.0),
            Conductivity = ConstantConductivity(; k = 1.0),
        ),
    )
    flux = (left = 0.3, right = -0.2, bot = 0.15, top = 0.25)
    thermal_bc = TemperatureBoundaryConditions(;
        no_flux = (left = false, right = false, top = false, bot = false),
        constant_flux = flux,
    )
    thermal = ThermalArrays(backend, ni)
    T_host = zeros(ni .+ 2)
    T_host[2:(end - 1), 2:(end - 1)] .= [0.3 + 0.1 * sin(2π * x) * y for x in xc, y in yc]
    thermal.T .= PTArray(backend)(T_host)
    update_halo!(thermal.T)

    phase_ratios = PhaseRatios(backend_JP, 1, ni)
    for r in (phase_ratios.center, phase_ratios.Vx, phase_ratios.Vy)
        fill!(r.data, 1.0)
    end
    args = (; P = @zeros(ni...), T = thermal.T)
    pt_thermal = PTThermalCoeffs(
        backend, rheology, phase_ratios, args, dt, ni, li ./ n_g, li; ϵ, CFL = 0.95 / √2
    )
    out = heatdiffusion_PT!(
        thermal, pt_thermal, thermal_bc, rheology, args, dt, grid;
        kwargs = (; igg, phase = phase_ratios, iterMax = 1.0e4, nout = 10, verbose = false),
    )

    # prescribed fluxes survive on physical boundaries only
    neighbors = JustRelax.ImplicitGlobalGrid.global_grid().neighbors
    active = JustRelax2D.physical_boundary_flux(thermal_bc.constant_flux, Val(2))
    filtered_ok = all(
        (getproperty(active, k) === false) == (neighbors[s, d] != JustRelax.MPI.PROC_NULL)
            for (k, s, d) in ((:left, 1, 1), (:right, 2, 1), (:bot, 1, 2), (:top, 2, 2))
    )

    ΔT = Array(thermal.T .- thermal.Told)[2:(end - 1), 2:(end - 1)]
    gain_local = sum(ΔT .* JustRelax2D.owned_cells(ΔT)) / n_g^2
    gain = JustRelax.MPI.Allreduce(gain_local, +, JustRelax.MPI.COMM_WORLD)
    inflow = dt * (flux.left - flux.right + flux.bot - flux.top)

    # the inner block of each rank tiles the global interior exactly once
    T_local = Array(thermal.T)[3:(end - 2), 3:(end - 2)]
    T_global = zeros(dims[1] * size(T_local, 1), dims[2] * size(T_local, 2))
    gather!(T_local, T_global)
    me = igg.me
    finalize_global_grid(; finalize_MPI = false)
    return (; converged = out.norm_ResT[end] ≤ ϵ, gain, inflow, T_global, me, filtered_ok)
end

@testset "Prescribed flux is independent of the rank count" begin
    (; converged, gain, inflow, T_global, me, filtered_ok) = @suppress prescribed_flux_MPI()
    @test filtered_ok
    @test converged
    @test gain ≈ inflow rtol = 1.0e-6
    if me == 0
        # single-rank reference
        @test sum(T_global) / length(T_global) ≈ 0.3031702604899868 rtol = 1.0e-7
        @test T_global[1, 4] ≈ 0.33129908583383794 rtol = 1.0e-7
        @test T_global[16, 32] ≈ 0.29031808105661666 rtol = 1.0e-7
    end
end

# The adiabatic term α ((P - P0) / Δt + u·∇P) from the heat solver, on a fixed global grid of
# 34 × 34 cells split over however many ranks are running, against the serial term on the
# global grid. Returns the largest difference over every local cell, halo cells included.
function adiabatic_MPI(; n_g = 34, dt = 1.0e-2)
    JustRelax.ImplicitGlobalGrid.grid_is_initialized() && finalize_global_grid(; finalize_MPI = false)
    li = (1.0, 1.0)
    rheology = SetMaterialParams(;
        Phase = 1,
        Density = PT_Density(; ρ0 = 1.0, α = 0.1, β = 0.0, T0 = 0.0),
        HeatCapacity = ConstantHeatCapacity(; Cp = 1.0),
        Conductivity = ConstantConductivity(; k = 1.0),
    )
    # P is not linear, so a one-sided difference at a rank edge differs from the centered one
    fP(x, y) = 1 + x^2 - 2y^3 + 0.3 * sin(3x * y)
    fP0(x, y) = fP(x, y) - 0.1 * cos(x + y)
    fVx(x, y) = 0.4 + sin(2x) * y
    fVy(x, y) = -0.9 + cos(x) * y^2
    function fill_stokes!(stokes, grid)
        xc, yc = grid.xci
        stokes.P .= PTArray(backend)([fP(x, y) for x in xc, y in yc])
        stokes.P0 .= PTArray(backend)([fP0(x, y) for x in xc, y in yc])
        stokes.V.Vx .= PTArray(backend)([fVx(x, y) for x in grid.xi_vel[1][1], y in grid.xi_vel[1][2]])
        stokes.V.Vy .= PTArray(backend)([fVy(x, y) for x in grid.xi_vel[2][1], y in grid.xi_vel[2][2]])
        return nothing
    end

    ni_g = (n_g, n_g)
    grid_g = Geometry(ni_g, li)
    stokes_g = StokesArrays(backend, ni_g)
    fill_stokes!(stokes_g, grid_g)
    thermal_g = ThermalArrays(backend, ni_g)
    JR2K.adiabatic_heating!(thermal_g, stokes_g, rheology, nothing, inv(dt), grid_g.di.center, (false, false))
    A_g = Array(thermal_g.adiabatic)

    # the test above skips itself on GPU backends without initializing MPI
    JustRelax.MPI.Initialized() || JustRelax.MPI.Init()
    nprocs = JustRelax.MPI.Comm_size(JustRelax.MPI.COMM_WORLD)
    dims = JustRelax.MPI.Dims_create(nprocs, [0, 0, 1])
    all(iszero, (n_g - 2) .% dims[1:2]) ||
        error("$(n_g - 2) interior cells per direction do not split evenly over dims = $dims")
    # an overlap of 2 cells: n_g = dims (n_local - 2) + 2
    ni = ((n_g - 2) ÷ dims[1] + 2, (n_g - 2) ÷ dims[2] + 2)
    igg = IGG(
        init_global_grid(
            ni..., 1; dimx = dims[1], dimy = dims[2],
            init_MPI = false, select_device = false, quiet = true,
        )...,
    )
    grid = Geometry(ni, li)
    stokes = StokesArrays(backend, ni)
    fill_stokes!(stokes, grid)
    thermal = ThermalArrays(backend, ni)
    thermal.T .= 1.0
    thermal_bc = TemperatureBoundaryConditions(;
        no_flux = (left = true, right = true, top = true, bot = true),
    )
    args = (; P = stokes.P, T = thermal.T)
    pt_thermal = PTThermalCoeffs(backend, rheology, args, dt, ni, li ./ n_g, li; CFL = 0.95 / √2)
    heatdiffusion_PT!(
        thermal, pt_thermal, thermal_bc, rheology, args, dt, grid;
        kwargs = (; igg, stokes, iterMax = 1.0e3, nout = 10, verbose = false),
    )

    # local index i of the rank at Cartesian coordinate c is global index c (n - 2) + i
    offset = ntuple(d -> igg.coords[d] * (ni[d] - 2), 2)
    A_ref = A_g[(offset[1] + 1):(offset[1] + ni[1]), (offset[2] + 1):(offset[2] + ni[2])]
    err_local = maximum(abs.(Array(thermal.adiabatic) .- A_ref))
    err = JustRelax.MPI.Allreduce(err_local, max, JustRelax.MPI.COMM_WORLD)
    finalize_global_grid(; finalize_MPI = false)
    return (; err, scale = maximum(abs, A_g))
end

@testset "Adiabatic heating is independent of the rank count" begin
    (; err, scale) = @suppress adiabatic_MPI()
    @test err ≤ 1.0e-12 * scale
end

# Enthalpy formulation on a fixed global grid of 34 × 34 cells, split over however many
# ranks are running. Returns the temperature without the outermost cell layer (32 × 32),
# gathered on rank 0, and the rank id.
function enthalpy_column_MPI(; n_g = 34, nt = 3, dt = 1.0e-2)
    nprocs = JustRelax.MPI.Comm_size(JustRelax.MPI.COMM_WORLD)
    dims = JustRelax.MPI.Dims_create(nprocs, [0, 0, 1])
    all(iszero, (n_g - 2) .% dims[1:2]) ||
        error("$(n_g - 2) interior cells per direction do not split evenly over dims = $dims")
    # an overlap of 2 cells: n_g = dims (n_local - 2) + 2
    ni = ((n_g - 2) ÷ dims[1] + 2, (n_g - 2) ÷ dims[2] + 2)
    igg = IGG(
        init_global_grid(
            ni..., 1; dimx = dims[1], dimy = dims[2],
            init_MPI = !JustRelax.MPI.Initialized(), select_device = false, quiet = true,
        )...,
    )
    li = (1.0, 1.0)
    grid = Geometry(ni, li)
    xc, yc = collect.(grid.xci)

    rheology = (
        SetMaterialParams(;
            Phase = 1,
            Density = ConstantDensity(; ρ = 1.0),
            HeatCapacity = Latent_HeatCapacity(; Cp = ConstantHeatCapacity(; Cp = 1.0), Q_L = 0.5),
            Conductivity = ConstantConductivity(; k = 1.0),
            Melting = MeltingParam_Quadratic(; T_s = 0.4, T_l = 0.6),
        ),
    )
    thermal_bc = TemperatureBoundaryConditions(;
        no_flux = (left = true, right = true, top = false, bot = false),
        constant_value = (top = 0.2, bot = 0.9),
    )
    thermal = ThermalArrays(backend, ni)
    T_host = zeros(ni .+ 2)
    T_host[2:(end - 1), 2:(end - 1)] .= [0.3 + 0.1 * sin(2π * x) * y for x in xc, y in yc]
    thermal.T .= PTArray(backend)(T_host)
    thermal_bcs!(thermal, thermal_bc)
    update_halo!(thermal.T)

    phase_ratios = PhaseRatios(backend_JP, 1, ni)
    for r in (phase_ratios.center, phase_ratios.Vx, phase_ratios.Vy)
        fill!(r.data, 1.0)
    end
    args = (; P = @zeros(ni...), T = thermal.T)
    pt_thermal = PTThermalCoeffs(
        backend, rheology, phase_ratios, args, dt, ni, li ./ n_g, li; ϵ = 1.0e-9, CFL = 0.95 / √2
    )
    for _ in 1:nt
        heatdiffusion_PT!(
            thermal, pt_thermal, thermal_bc, rheology, args, dt, grid;
            kwargs = (;
                igg, phase = phase_ratios, iterMax = 1.0e5, nout = 10, verbose = false,
                enthalpy = true,
            ),
        )
    end

    # the inner block of each rank tiles the global interior exactly once
    T_local = Array(thermal.T)[3:(end - 2), 3:(end - 2)]
    T_global = zeros(dims[1] * size(T_local, 1), dims[2] * size(T_local, 2))
    gather!(T_local, T_global)
    me = igg.me
    finalize_global_grid(; finalize_MPI = false)
    return T_global, me
end

@testset "Enthalpy formulation is independent of the rank count" begin
    T_global, me = @suppress enthalpy_column_MPI()
    if me == 0
        # single-rank reference
        @test sum(T_global) / length(T_global) ≈ 0.3519909351631434 rtol = 1.0e-7
        @test T_global[16, 4] ≈ 0.5122474504506869 rtol = 1.0e-7
        @test T_global[5, 29] ≈ 0.26565311350595966 rtol = 1.0e-7
    end
end
